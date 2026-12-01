use crate::gamma;
use crate::graph::{self, Template};
use crate::lattice;
use crate::linalg::{self, M3, V3};
use crate::overlay::{Assignment, Overlay};
use crate::score::{Environment, FxMap, Settings, Task};
use crate::shell::ShellMol;

/// Check that rows preserves the bonds between verified-isomorphic templates. If both
/// certify their WL classes, every label-preserving correspondence preserves the bonds.
pub(crate) fn bond_preserving(a: &Template, b: &Template, rows: &[usize]) -> bool {
    (a.wl_permutations_are_isomorphisms() && b.wl_permutations_are_isomorphisms())
        || (a.adjacency.iter().map(Vec::len).sum::<usize>()
            == b.adjacency.iter().map(Vec::len).sum::<usize>()
            && a.adjacency
                .iter()
                .enumerate()
                .all(|(i, ns)| ns.iter().all(|&j| b.adjacency[rows[i]].contains(&rows[j]))))
}

fn invert(phi: &[usize]) -> Vec<usize> {
    let mut inv = vec![usize::MAX; phi.len()];
    for (i, &j) in phi.iter().enumerate() {
        inv[j] = i;
    }
    inv
}

/// Refine the WL-key groups across both environments with VF2 so non-isomorphic copies
/// cannot enter fine descent. Within a key group, match each template against the class
/// representatives until a search succeeds. A group of n templates that all match one
/// representative takes n - 1 searches.
///
/// A node-cap error rejects that representative. Later representatives can still match.
/// If none matches, the template starts a new class. Side true means env_a and false means env_b.
pub struct IsoClasses {
    class: [Vec<usize>; 2],
    to_rep: [Vec<Vec<usize>>; 2], // Map from each template to its representative.
    members: [Vec<Vec<usize>>; 2],
}

fn side_index(side: bool) -> usize {
    if side { 0 } else { 1 }
}

impl IsoClasses {
    #[must_use]
    pub fn build(env_a: &Environment, env_b: &Environment, node_cap: usize) -> IsoClasses {
        let envs = [env_a, env_b];
        let (na, nb) = (env_a.templates.len(), env_b.templates.len());
        let mut class = [vec![usize::MAX; na], vec![usize::MAX; nb]];
        let mut to_rep = [vec![Vec::new(); na], vec![Vec::new(); nb]];
        let mut members: [Vec<Vec<usize>>; 2] = [Vec::new(), Vec::new()];
        let mut n_classes = 0usize;
        let mut keys: Vec<u64> = env_a.template_indices.keys().copied().collect();
        keys.extend(
            env_b
                .template_indices
                .keys()
                .copied()
                .filter(|h| !env_a.template_indices.contains_key(h)),
        );
        keys.sort_unstable();
        for h in keys {
            let mut reps: Vec<(usize, usize)> = Vec::new();
            for side in 0..2 {
                for &idx in envs[side].template_indices.get(&h).into_iter().flatten() {
                    let template = &envs[side].templates[idx];
                    let found = reps.iter().find_map(|&(rs, ri)| {
                        graph::template_isomorphisms(template, &envs[rs].templates[ri], 1, node_cap)
                            .ok()
                            .and_then(|isos| isos.into_iter().next())
                            .map(|map| (class[rs][ri], map))
                    });
                    let (id, map) = match found {
                        Some(hit) => hit,
                        None => {
                            reps.push((side, idx));
                            n_classes += 1;
                            for side_members in members.iter_mut() {
                                side_members.resize(n_classes, Vec::new());
                            }
                            (n_classes - 1, (0..template.n_atoms()).collect())
                        }
                    };
                    class[side][idx] = id;
                    to_rep[side][idx] = map;
                    members[side][id].push(idx);
                }
            }
        }
        IsoClasses {
            class,
            to_rep,
            members,
        }
    }

    #[must_use]
    pub fn copies(&self, src_side: bool, tgt_side: bool) -> Vec<Vec<usize>> {
        let (s, t) = (side_index(src_side), side_index(tgt_side));
        self.class[s]
            .iter()
            .map(|&id| self.members[t][id].clone())
            .collect()
    }

    #[must_use]
    pub fn unmatched(&self, side: bool) -> Vec<usize> {
        let (s, t) = (side_index(side), side_index(!side));
        (0..self.class[s].len())
            .filter(|&i| self.members[t][self.class[s][i]].is_empty())
            .collect()
    }

    /// Compose the source map onto the representative with the inverse target map. Return
    /// None if the templates were placed in different classes.
    #[must_use]
    pub fn base(&self, src_side: bool, si: usize, tgt_side: bool, ti: usize) -> Option<Vec<usize>> {
        let (s, t) = (side_index(src_side), side_index(tgt_side));
        if self.class[s][si] != self.class[t][ti] {
            return None;
        }
        let rep_to_tgt = invert(&self.to_rep[t][ti]);
        Some(self.to_rep[s][si].iter().map(|&a| rep_to_tgt[a]).collect())
    }
}

/// Return the target atom of each atom of source template si under rotation r, and whether the
/// bond-preserving WL map was replaced. Keep that map if it exists, and otherwise take the
/// lowest-SSD map among the retained isomorphisms. Return None without a valid map.
#[must_use]
pub fn correspondence(
    src: &Environment,
    tgt: &Environment,
    forward: bool,
    si: usize,
    ti: usize,
    r: &M3,
    classes: &IsoClasses,
) -> Option<(Vec<usize>, bool)> {
    let (a, b) = (&src.templates[si], &tgt.templates[ti]);
    let p: Vec<_> = a.centered_coords().iter().map(|p| r * p).collect();
    let q = b.centered_coords();
    gamma::gamma_wl(&p, q, a, b, f64::INFINITY).and_then(|(_, rows)| {
        if bond_preserving(a, b, &rows) {
            Some((rows, false))
        } else {
            classes
                .base(forward, si, !forward, ti)
                .and_then(|base| gamma::gamma_iso(&p, q, a, b, &base, f64::INFINITY))
                .map(|(_, rows)| (rows, true))
        }
    })
}

/// Target template, canonical cell shift, target row per shell atom, and coordinates in that order.
pub type PlacedPartner = (usize, [i64; 3], Vec<usize>, Vec<V3>);

pub struct PlacedSlot {
    pub template: usize,
    // The lattice vector, in the shell's canonical cell, that moves the template onto the slot.
    pub shift: [i64; 3],
    pub coords: Vec<V3>,
    pub partner: Option<PlacedPartner>,
}

/// Rebuild the superposition that hit scored, with each partner's atoms in the order of the
/// shell atoms under the correspondence that the score used. Fail if a slot does not reproduce
/// its RMSD, since the overlay would then not show what was scored.
pub fn place_shell(
    hit: &Overlay,
    env_a: &Environment,
    env_b: &Environment,
    node_cap: usize,
) -> Result<Vec<PlacedSlot>, String> {
    let (src, tgt) = if hit.forward {
        (env_a, env_b)
    } else {
        (env_b, env_a)
    };
    let shell = src.shell(hit.anchor, hit.assignment.len())?;
    let classes = IsoClasses::build(env_a, env_b, node_cap);
    let mut slots = Vec::with_capacity(shell.len());
    for (i, mol) in shell.iter().enumerate() {
        let coords: Vec<V3> = mol.coords.iter().map(|p| hit.r * p + hit.t).collect();
        let partner = if let Some((ti, z)) = hit.assignment.copy(i) {
            let (rows, _) = correspondence(
                src,
                tgt,
                hit.forward,
                mol.template,
                ti,
                &hit.map_r,
                &classes,
            )
            .ok_or_else(|| format!("shell slot {i} has no atom correspondence"))?;
            let offset = lattice::shift(&tgt.l, z);
            let q: Vec<V3> = rows
                .iter()
                .map(|&j| tgt.templates[ti].coords[j] + offset)
                .collect();
            let ssd: f64 = coords
                .iter()
                .zip(&q)
                .map(|(p, q)| (p - q).norm_squared())
                .sum();
            let rmsd = (ssd / mol.n as f64).sqrt();
            let scored = hit.assignment.match_rmsds[i];
            if !rmsd.is_finite()
                || !scored.is_finite()
                || (rmsd - scored).abs() > 1e-9 * (1.0 + scored)
            {
                return Err(format!(
                    "the overlay of shell slot {i} has RMSD {rmsd}, not the scored {scored}"
                ));
            }
            Some((ti, z, rows, q))
        } else {
            None
        };
        slots.push(PlacedSlot {
            template: mol.template,
            shift: mol.shift,
            coords,
            partner,
        });
    }
    Ok(slots)
}

/// Keep bond-preserving WL maps. For other matched pairs, use gamma_iso to find the
/// lowest-SSD correspondence among the retained core maps and their tree pairings.
///
/// If a pairing changes or a match drops out, refit once, keeping from the rotation of hit what
/// the remaining atoms leave free, as when they coincide or lie on a line on either side
/// (fit_covariance). Then recompute the capped RMSDs. A match keeps its target
/// copy only if it has a valid map and its new cost is below the cap. Pass the task that
/// produced hit.
pub(crate) fn resolve_isomorphisms(
    hit: &Overlay,
    task: &Task<'_>,
    settings: &Settings,
    classes: &IsoClasses,
    parallel: bool,
) -> Overlay {
    if hit.isomorphic {
        return hit.clone();
    }
    let (shell, src, tgt) = (&task.shell[..], task.src, task.tgt);
    let matches = &hit.assignment;
    // Resolve each template pair once in centred coordinates because periodic copies share
    // an atom map at fixed rotation. A bond-preserving WL minimum is also a graph minimum.
    let mut pairs: Vec<_> = shell
        .iter()
        .enumerate()
        .filter_map(|(i, mol)| matches.copy(i).map(|(j, _)| (mol.template, j)))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    let plan = |&(si, ti): &(usize, usize)| {
        (
            (si, ti),
            correspondence(src, tgt, hit.forward, si, ti, &hit.r, classes),
        )
    };
    let plans: FxMap<_, _> = if parallel {
        use rayon::prelude::*;
        pairs.par_iter().map(plan).collect()
    } else {
        pairs.iter().map(plan).collect()
    };
    let resolve = |(i, mol): (usize, &ShellMol)| {
        let Some((jt, z)) = matches.copy(i) else {
            return (None, false);
        };
        let offset = lattice::shift(&tgt.l, z);
        match &plans[&(mol.template, jt)] {
            Some((rows, changed)) => (
                Some(
                    rows.iter()
                        .map(|&j| tgt.templates[jt].coords[j] + offset)
                        .collect::<Vec<_>>(),
                ),
                *changed,
            ),
            None => (None, true),
        }
    };
    let components: Vec<_> = shell.iter().enumerate().map(resolve).collect();
    if !components.iter().any(|(_, changed)| *changed) {
        return hit.clone();
    }
    let resolved: Vec<_> = components.into_iter().map(|(paired, _)| paired).collect();
    let mut p_all = Vec::new();
    let mut q_all = Vec::new();
    for (mol, paired) in shell.iter().zip(&resolved) {
        if let Some(paired) = paired {
            p_all.extend_from_slice(&mol.coords);
            q_all.extend_from_slice(paired);
        }
    }

    let (r, t) = if p_all.is_empty() {
        (hit.r, hit.t)
    } else {
        linalg::kabsch(&p_all, &q_all, settings.allow_inversion, &hit.r)
    };
    let lam2 = settings.lam * settings.lam;
    let mut assignment = Assignment::unmatched(shell.len());
    let mut f = 0.0f64;
    let mut n_c = 0.0f64;
    let mut nmatched = 0usize;
    for (i, mol) in shell.iter().enumerate() {
        n_c += mol.n as f64;
        let cap = lam2 * mol.n as f64;
        match &resolved[i] {
            Some(paired) => {
                let ssd: f64 = mol
                    .coords
                    .iter()
                    .zip(paired)
                    .map(|(p, q)| (r * p + t - q).norm_squared())
                    .sum();
                f += ssd.min(cap);
                if ssd < cap {
                    let (j, z) = matches.copy(i).expect("a resolved slot is matched");
                    assignment.set(i, j, z, (ssd / mol.n as f64).sqrt());
                    nmatched += 1;
                }
            }
            None => f += cap,
        }
    }

    Overlay {
        isomorphic: true,
        rmsd: (f / n_c).sqrt(),
        nmatched,
        r,
        t,
        assignment,
        n_seeds_tried: hit.n_seeds_tried,
        forward: hit.forward,
        inverted: r.determinant() < 0.0,
        anchor: hit.anchor,
        map_r: hit.r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::score::{self, BondSource};
    use crate::shell;
    use std::sync::Arc;

    /// A chain of four carbons along x in a 16 A cubic cell, with atom k at 5 + `xs[k]` A. The
    /// fractions of these positions are exact in binary, so the builder's rounding keeps them.
    fn chain(xs: [f64; 4]) -> Environment {
        bent_chain(xs, [0.0; 4])
    }

    fn bent_chain(xs: [f64; 4], ys: [f64; 4]) -> Environment {
        let frac: Vec<V3> = xs
            .iter()
            .zip(ys)
            .map(|(x, y)| V3::new(5.0 + x, 5.0 + y, 5.0) / 16.0)
            .collect();
        score::build_environment(
            &frac,
            M3::identity() * 16.0,
            &vec!["C".to_string(); 4],
            BondSource::Given(&[(0, 1, [0; 3]), (1, 2, [0; 3]), (2, 3, [0; 3])]),
            false,
            1024,
            100_000,
        )
        .unwrap()
    }

    #[test]
    fn isomorphism_correction_refits_a_collinear_molecule() {
        // The target lists its ends in reverse but its middle atoms in order, so the WL map at the
        // identity pairs ends with ends and middles with middles and breaks two bonds. The
        // reversed chain is the cheapest isomorphism, with atoms 0, 1, 1 and 0 A off when centred.
        let (src, tgt) = (chain([0.0, 1.0, 2.0, 3.0]), chain([3.0, 1.0, 2.0, 0.0]));
        let config = fixtures::settings(1, 4, 2.0);
        let classes = IsoClasses::build(&src, &tgt, 100_000);
        let copies = classes.copies(true, false);
        let shell = Arc::new(shell::build_shell(0, &src, 1).unwrap());
        let task = Task::new(0, true, &src, &tgt, &copies, shell);
        let mut assignment = Assignment::unmatched(1);
        assignment.set(0, 0, [0; 3], 0.0);
        let (r, t) = fixtures::canonical_pose(&src, &tgt, &M3::identity(), &V3::new(0.3, 0.0, 0.0));
        let hit = Overlay {
            isomorphic: false,
            rmsd: 0.0,
            nmatched: 1,
            r,
            t,
            assignment,
            n_seeds_tried: 1,
            forward: true,
            inverted: false,
            anchor: 0,
            map_r: r,
        };
        let resolved = resolve_isomorphisms(&hit, &task, &config, &classes, false);
        // Bug caught: the correction kept the hit's pose when the atoms lay on a line, which
        // leaves the reversed chain at sqrt(2.36 / 4) instead of sqrt(2 / 4).
        assert!(
            (resolved.rmsd - 0.5f64.sqrt()).abs() < 1e-12,
            "rmsd {}",
            resolved.rmsd
        );
        let (r, t) = score::input_pose(&src, &tgt, &resolved.r, &resolved.t);
        assert!(t.norm() < 1e-12, "t {t}");
        assert_eq!(r, M3::identity());
    }

    // Bug caught: only the source atoms chose the refit, so a zigzag chain matched to a straight
    // one got a full fit, which spins it arbitrarily about the straight chain whatever the hit.
    // Spinning the hit about the target chain must spin the corrected pose with it.
    #[test]
    fn isomorphism_correction_keeps_the_spin_about_a_target_line() {
        let (src, tgt) = (
            bent_chain([0.0, 1.0, 2.0, 3.0], [0.0, 0.5, 0.0, 0.5]),
            chain([3.0, 1.0, 2.0, 0.0]),
        );
        let config = fixtures::settings(1, 4, 2.0);
        let classes = IsoClasses::build(&src, &tgt, 100_000);
        let copies = classes.copies(true, false);
        let shell = Arc::new(shell::build_shell(0, &src, 1).unwrap());
        let task = Task::new(0, true, &src, &tgt, &copies, shell);
        let resolve = |(r, t): (M3, V3)| {
            let mut assignment = Assignment::unmatched(1);
            assignment.set(0, 0, [0; 3], 0.0);
            let (r, t) = fixtures::canonical_pose(&src, &tgt, &r, &t);
            let hit = Overlay {
                isomorphic: false,
                rmsd: 0.0,
                nmatched: 1,
                r,
                t,
                assignment,
                n_seeds_tried: 1,
                forward: true,
                inverted: false,
                anchor: 0,
                map_r: r,
            };
            let resolved = resolve_isomorphisms(&hit, &task, &config, &classes, false);
            let (r, t) = score::input_pose(&src, &tgt, &resolved.r, &resolved.t);
            (resolved.rmsd, r, t)
        };
        // Turn a pose of the input frames by 0.7 rad about the target chain, the line y = z = 5.
        let spin = |(r, t): (M3, V3)| {
            let s = nalgebra::Rotation3::from_axis_angle(&V3::x_axis(), 0.7).into_inner();
            let point = V3::new(0.0, 5.0, 5.0);
            (s * r, s * (t - point) + point)
        };
        let start = (M3::identity(), V3::new(0.3, -0.25, 0.0));
        let (rmsd, r, t) = resolve(start);
        let (spun_rmsd, spun_r, spun_t) = resolve(spin(start));
        let (expected_r, expected_t) = spin((r, t));
        assert!((rmsd - spun_rmsd).abs() < 1e-12, "{rmsd} vs {spun_rmsd}");
        // Rounding in the canonical frames and one refit stays far below 1e-9.
        assert!(
            (spun_r - expected_r).norm() < 1e-9,
            "rotation {spun_r} vs {expected_r}"
        );
        assert!(
            (spun_t - expected_t).norm() < 1e-9,
            "translation {spun_t} vs {expected_t}"
        );
        assert!(
            (r - M3::identity()).norm() > 1e-3,
            "the refit turned the hit"
        );
    }
}
