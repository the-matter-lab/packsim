use crate::gamma;
use crate::linalg::{self, M3, V3};
use crate::score::{Environment, Settings, Task};
use crate::shell;

pub(crate) struct PoseTolerance {
    angle: f64,
    angle_cos: f64,
    trans: f64,
}

impl PoseTolerance {
    pub(crate) fn new(settings: &Settings) -> Self {
        let angle = settings.pose_dedup_angle;
        Self {
            angle,
            angle_cos: angle.to_radians().cos(),
            trans: settings.pose_dedup_trans,
        }
    }

    /// Compare handedness, angle and translation. Reduce the translation by rounding its
    /// fractional coordinates in the target lattice.
    pub(crate) fn close(&self, r: &M3, t: &V3, r2: &M3, t2: &V3, tgt: &Environment) -> bool {
        if r.determinant() * r2.determinant() < 0.0 {
            return false;
        }
        if linalg::rotation_exceeds(r, r2, self.angle, self.angle_cos) {
            return false;
        }
        let dt = t - t2;
        let z = tgt.linv * dt;
        let rounded = V3::new(z[0].round(), z[1].round(), z[2].round());
        (dt - tgt.l * rounded).norm() <= self.trans
    }
}

fn dedup_push(
    seeds: &mut Vec<(M3, V3)>,
    r: M3,
    t: V3,
    tgt: &Environment,
    tolerance: &PoseTolerance,
) {
    let duplicate = seeds
        .iter()
        .any(|(r2, t2)| tolerance.close(&r, &t, r2, t2, tgt));
    if !duplicate {
        seeds.push((r, t));
    }
}

/// Seed the anchor against each target copy in its verified class. Start from the WL singletons
/// when at least three are available and otherwise from a deterministic WL map. At each starting
/// rotation, find a WL correspondence, then fit all atoms for each distinct correspondence.
///
/// The base start is always included. Up to seed_num_wl evenly spread restarts sample
/// other maps for symmetric molecules. Prior measurements found no improvement from
/// explicitly enumerating graph isomorphisms to seed the poses.
pub(crate) fn wl_base_poses(task: &Task<'_>, settings: &Settings) -> Vec<(M3, V3)> {
    let (mol, tgt) = (&task.shell[0], task.tgt);
    let tolerance = PoseTolerance::new(settings);
    let mut bases = Vec::new();
    let mut corrs: Vec<Vec<usize>> = Vec::new();
    let tsrc = &task.src.templates[mol.template];
    // The product of the WL-block factorials bounds the number of distinct maps. Stop
    // restarting if all of them have appeared.
    let mut permutation_count = 1usize;
    'blocks: for block in &tsrc.wl_multi {
        for factor in 2..=block.len() {
            permutation_count = permutation_count.saturating_mul(factor);
            if permutation_count > settings.seed_num_wl + 1 {
                permutation_count = usize::MAX;
                break 'blocks;
            }
        }
    }
    for &j in &task.copies[mol.template] {
        let target = &tgt.templates[j];
        corrs.clear();
        let r0 = if tsrc.wl_singletons.len() >= 3 {
            let ps: Vec<V3> = tsrc.wl_singletons.iter().map(|&i| mol.coords[i]).collect();
            let qs: Vec<V3> = target
                .wl_singletons
                .iter()
                .map(|&k| target.coords[k])
                .collect();
            linalg::kabsch(&ps, &qs, settings.allow_inversion, &M3::identity()).0
        } else {
            let Some(corr) = gamma::wl_correspondence(&tsrc.wl, &target.wl) else {
                continue;
            };
            let mapped: Vec<V3> = corr.iter().map(|&k| target.coords[k]).collect();
            linalg::kabsch(
                &mol.coords,
                &mapped,
                settings.allow_inversion,
                &M3::identity(),
            )
            .0
        };
        for restart in 0..=settings.seed_num_wl {
            if corrs.len() == permutation_count {
                break;
            }
            let rs = if restart == 0 {
                r0
            } else {
                super_fibonacci(restart - 1, settings.seed_num_wl) * r0
            };
            let corr = gamma::correspondence_at_rotation(&rs, tsrc, target);
            if !corrs.contains(&corr) {
                corrs.push(corr);
            }
        }
        for corr in &corrs {
            let mapped: Vec<V3> = corr.iter().map(|&k| target.coords[k]).collect();
            // A linear molecule leaves its spin free, which the fit takes from the base start.
            let (r, t) = linalg::kabsch(&mol.coords, &mapped, settings.allow_inversion, &r0);
            dedup_push(&mut bases, r, t, tgt, &tolerance);
        }
    }
    bases
}

/// Use Shoemake's method to sample a uniform SO(3) rotation from three draws on [0, 1).
fn rand_rotation(next: &mut impl FnMut() -> f64) -> M3 {
    let (u1, u2, u3) = (next(), next(), next());
    let (s1, s2) = ((1.0 - u1).sqrt(), u1.sqrt());
    let (a2, a3) = (std::f64::consts::TAU * u2, std::f64::consts::TAU * u3);
    linalg::quaternion_matrix(s2 * a3.cos(), s1 * a2.sin(), s1 * a2.cos(), s2 * a3.sin())
}

/// Start each seed from the anchor and its two selected neighbours. Use the nearest neighbour
/// and the nearest remaining neighbour for which the angle at the anchor has an absolute cosine
/// below 0.94. For each anchor copy, find target triangles that match by verified graph class
/// at each vertex and have all three side lengths within tol of the source triangle's.
///
/// Add the remaining neighbours by distance, fitting again after each match within tol.
/// Rank by the capped centroid residual and keep up to seed_num_triangle distinct poses.
pub(crate) fn triangle_seeds(
    task: &Task<'_>,
    settings: &Settings,
) -> Result<Vec<(M3, V3)>, String> {
    let (shell, tgt, copies) = (&task.shell[..], task.tgt, task.copies);
    let (n, tol, allow_improper) = (settings.seed_num_triangle, 0.5, settings.allow_inversion);
    if n == 0 || shell.len() < 3 {
        return Ok(Vec::new());
    }
    let c0 = shell[0].centroid;
    let mut order: Vec<usize> = (1..shell.len()).collect();
    order.sort_by(|&a, &b| {
        (shell[a].centroid - c0)
            .norm()
            .total_cmp(&(shell[b].centroid - c0).norm())
    });
    let i1 = order[0];
    let u1 = shell[i1].centroid - c0;
    let Some(&i2) = order[1..].iter().find(|&&i| {
        let u = shell[i].centroid - c0;
        (u.dot(&u1) / (u.norm() * u1.norm())).abs() < 0.94
    }) else {
        return Ok(Vec::new());
    };
    let u2 = shell[i2].centroid - c0;
    let radius =
        (shell[*order.last().expect("triangle seed requires two neighbours")].centroid - c0).norm()
            + 2.0 * tol;
    let fits = |i: usize, k: usize| copies[shell[i].template].contains(&k);
    let mut hyps: Vec<(f64, M3, V3)> = Vec::new();
    for &j in &copies[shell[0].template] {
        let cj = tgt.templates[j].centroid;
        let near: Vec<(usize, V3)> = shell::tiling_neighbors(tgt, &cj, radius)?
            .into_iter()
            .filter(|image| image.distance > 1e-6)
            .map(|image| (image.template, image.centroid))
            .collect();
        let nearest = |i: usize, x: V3| {
            near.iter()
                .filter(|q| fits(i, q.0))
                .map(|q| ((q.1 - x).norm(), q.1))
                .min_by(|a, b| a.0.total_cmp(&b.0))
        };
        for &(k1, p1) in &near {
            if !fits(i1, k1) || ((p1 - cj).norm() - u1.norm()).abs() > tol {
                continue;
            }
            for &(k2, p2) in &near {
                if !fits(i2, k2)
                    || ((p2 - cj).norm() - u2.norm()).abs() > tol
                    || ((p2 - p1).norm() - (u2 - u1).norm()).abs() > tol
                {
                    continue;
                }
                for mirror in [1.0, -1.0]
                    .into_iter()
                    .take(if allow_improper { 2 } else { 1 })
                {
                    let source = |p: V3| V3::new(p.x, p.y, mirror * p.z);
                    let (mut ps, mut qs) = (
                        vec![
                            source(c0),
                            source(shell[i1].centroid),
                            source(shell[i2].centroid),
                        ],
                        vec![cj, p1, p2],
                    );
                    let (mut r, mut t) = linalg::kabsch(&ps, &qs, false, &M3::identity());
                    for &i in &order {
                        if i == i1 || i == i2 {
                            continue;
                        }
                        if let Some((d, q)) = nearest(i, r * source(shell[i].centroid) + t)
                            && d <= tol
                        {
                            ps.push(source(shell[i].centroid));
                            qs.push(q);
                            (r, t) = linalg::kabsch(&ps, &qs, false, &r);
                        }
                    }
                    let cap = 2.0 * tol;
                    let score: f64 = order
                        .iter()
                        .map(|&i| {
                            nearest(i, r * source(shell[i].centroid) + t)
                                .map_or(cap, |x| x.0.min(cap))
                                .powi(2)
                        })
                        .sum::<f64>()
                        + ((r * source(c0) + t) - cj).norm_squared();
                    if mirror < 0.0 {
                        r.set_column(2, &(-r.column(2)));
                    }
                    hyps.push((score, r, t));
                }
            }
        }
    }
    hyps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut seeds: Vec<(M3, V3)> = Vec::new();
    for (_, r, t) in hyps {
        if seeds.len() == n {
            break;
        }
        if !seeds.iter().any(|(r2, t2)| {
            !linalg::rotation_exceeds(&r, r2, 2.0, 2.0f64.to_radians().cos())
                && (t - t2).norm() < 0.5
        }) {
            seeds.push((r, t));
        }
    }
    Ok(seeds)
}

/// Round n_random up to a multiple of the number of target templates. Centre the anchor on
/// each target molecule and apply evenly spread super-Fibonacci rotations turned by a
/// single random rotation per template. If allow_inversion is set, add a reflected pose
/// for each proper pose. The draw is deterministic for seed.
///
/// Uniform seed positions across the cell performed worse on every measure. For packing
/// mismatches, about one seed in a thousand reached the observed optimum. Centring seeds
/// on molecules reached it more often and more consistently across draws. See
/// sandbox/26-08-28_17-27_research/variance, rounds 8-12.
pub(crate) fn grid_seeds(task: &Task<'_>, settings: &Settings, seed: u64) -> Vec<(M3, V3)> {
    let (tgt, n, allow_improper) = (task.tgt, settings.n_random, settings.allow_inversion);
    if tgt.templates.is_empty() || n == 0 {
        return Vec::new();
    }
    let mut st = 0x0BAD_5EEDu64 ^ seed.wrapping_mul(0x9E3779B97F4A7C15);
    let mut next = || -> f64 {
        st = st.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / 9007199254740992.0)
    };
    let point = task.shell[0].centroid;
    let per = n.div_ceil(tgt.templates.len());
    let mut seeds = Vec::new();
    for template in &tgt.templates {
        let q = rand_rotation(&mut next);
        for i in 0..per {
            let mut r = q * super_fibonacci(i, per);
            seeds.push((r, template.centroid - r * point));
            if allow_improper {
                r.set_column(2, &(-r.column(2)));
                seeds.push((r, template.centroid - r * point));
            }
        }
    }
    seeds
}

/// Generate rotation i of n on SO(3) with the super-Fibonacci method (Alexa 2022).
fn super_fibonacci(i: usize, n: usize) -> M3 {
    let s = i as f64 + 0.5;
    let (a, b) = ((s / n as f64).sqrt(), (1.0 - s / n as f64).sqrt());
    let alpha = std::f64::consts::TAU * s / std::f64::consts::SQRT_2;
    let beta = std::f64::consts::TAU * s / 1.533_751_168_755_204_3;
    let (qx, qy, qz, qw) = (
        a * alpha.sin(),
        a * alpha.cos(),
        b * beta.sin(),
        b * beta.cos(),
    );
    linalg::quaternion_matrix(qw, qx, qy, qz)
}
