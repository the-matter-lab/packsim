//! Rank seed poses before fine descent. The coarse score compares shell centroids with their
//! nearest WL-key matches. The semi-coarse score adds the atom terms of each matched pair.

use crate::assign::{self, CostTable};
use crate::linalg::{self, M3, MomentFit, V3, WeightedFitSource};
use crate::score::{Environment, Settings, Task};
use crate::shell::{self, ShellMol, SubsetCache};
use crate::spatial;

pub(crate) struct CoarseWorkspace {
    assigned: Vec<Option<V3>>,
    ps: Vec<V3>,
    qs: Vec<V3>,
    ws: Vec<f64>,
    source_fits: SubsetCache<WeightedFitSource>,
    moment_covariances: Vec<(usize, usize, M3, f64)>,
    queries: Vec<V3>,
    pub(crate) refits: usize, // The refits of the last coarse or semi-coarse refinement.
}

impl CoarseWorkspace {
    pub(crate) fn new(shell_len: usize) -> Self {
        Self {
            assigned: Vec::with_capacity(shell_len),
            ps: Vec::with_capacity(shell_len),
            qs: Vec::with_capacity(shell_len),
            ws: Vec::with_capacity(shell_len),
            source_fits: SubsetCache::default(),
            moment_covariances: Vec::new(),
            queries: Vec::with_capacity(shell_len),
            refits: 0,
        }
    }

    /// Fit the centroids ps of the shell slots in subset to qs with weights ws, keeping from r
    /// what they leave free (fit_covariance). Supply at least one slot.
    fn fit(&mut self, subset: u128, shell_len: usize, allow_improper: bool, r: &M3) -> (M3, V3) {
        let (ps, ws) = (&self.ps, &self.ws);
        let prepared = self
            .source_fits
            .get_or_insert_with(shell_len, subset, || WeightedFitSource::new(ps, ws));
        prepared.fit(&self.qs, ws, allow_improper, r)
    }
}

pub(crate) fn shell_candidates<'a>(
    shell: &[ShellMol],
    src: &Environment,
    tgt: &'a Environment,
) -> Vec<&'a [usize]> {
    shell
        .iter()
        .map(|mol| {
            tgt.template_indices
                .get(&src.template_key_hash[mol.template])
                .map_or(&[][..], |v| v.as_slice())
        })
        .collect()
}

/// Score transformed centroids by sqrt((1/n_C) * sum_i n_i * min(|q_i - d_i|^2, lam^2)).
/// Here q_i = r c_i + t and d_i is the closest WL-key match in the image window. Charge
/// lam^2 when there is no match within lam. Record each d_i, or None, in assigned.
fn coarse_score(
    r: &M3,
    t: &V3,
    task: &Task<'_>,
    settings: &Settings,
    assigned: &mut Vec<Option<V3>>,
    queries: &mut Vec<V3>,
) -> f64 {
    let (shell, tgt) = (&task.shell[..], task.tgt);
    let lam2 = settings.lam * settings.lam;
    let mut sum = 0.0;
    let mut n_c = 0.0;
    assigned.clear();
    queries.clear();
    queries.extend(shell.iter().map(|mol| r * mol.centroid + t));
    for ((mol, cands), &q) in shell.iter().zip(&task.candidates).zip(queries.iter()) {
        n_c += mol.n as f64;
        let e = match spatial::nearest_copy(&q, cands, tgt, settings.lam) {
            Some((_, d)) => {
                assigned.push(Some(d));
                (q - d).norm_squared().min(lam2)
            }
            None => {
                assigned.push(None);
                lam2
            }
        };
        sum += mol.n as f64 * e;
    }
    (sum / n_c).sqrt()
}

pub(crate) fn coarse_refine(
    mut r: M3,
    mut t: V3,
    task: &Task<'_>,
    settings: &Settings,
    iters: usize,
    workspace: &mut CoarseWorkspace,
) -> (f64, M3, V3) {
    let shell = &task.shell[..];
    workspace.refits = 0;
    let mut best_score = coarse_score(
        &r,
        &t,
        task,
        settings,
        &mut workspace.assigned,
        &mut workspace.queries,
    );
    let (mut best_r, mut best_t) = (r, t);
    for _ in 0..iters {
        workspace.ps.clear();
        workspace.qs.clear();
        workspace.ws.clear();
        let mut subset = 0u128;
        for (i, mol) in shell.iter().enumerate() {
            if let Some(d) = workspace.assigned[i] {
                subset |= shell::subset_bit(i);
                workspace.ps.push(mol.centroid);
                workspace.qs.push(d);
                workspace.ws.push(mol.n as f64);
            }
        }
        // A seed that matches fewer than three centroids is poor, so keep it as it is rather than
        // spend time refitting it.
        if workspace.ps.len() < 3 {
            break;
        }
        let fit = workspace.fit(subset, shell.len(), settings.allow_inversion, &r);
        workspace.refits += 1;
        if linalg::settled(&r, &t, &fit.0, &fit.1) {
            break;
        }
        (r, t) = fit;
        let score = coarse_score(
            &r,
            &t,
            task,
            settings,
            &mut workspace.assigned,
            &mut workspace.queries,
        );
        if score < best_score {
            best_score = score;
            best_r = r;
            best_t = t;
        }
    }
    (best_score, best_r, best_t)
}

struct MoleculeMoments {
    cross: M3,
    spread: f64,
    permutations: Vec<Vec<M3>>,
    assignments: Vec<(Vec<V3>, Vec<V3>)>,
    cache_worthwhile: bool,
}

/// Precompute geometry for semi-coarse ranking. Store covariance permutations for the
/// smallest WL blocks. Solve larger eligible blocks per rotation and collapse blocks at or
/// above the threshold to their centroids.
pub(crate) struct SemiCoarseMoments {
    pairs: Vec<Vec<Option<MoleculeMoments>>>,
}

impl SemiCoarseMoments {
    pub(crate) fn new(src: &Environment, tgt: &Environment, k: usize) -> Self {
        let pairs = src
            .templates
            .iter()
            .map(|s| {
                tgt.templates
                    .iter()
                    .map(|t| {
                        if s.key != t.key {
                            return None;
                        }
                        let mut model = MoleculeMoments {
                            cross: M3::zeros(),
                            spread: 0.0,
                            permutations: Vec::new(),
                            assignments: Vec::new(),
                            cache_worthwhile: false,
                        };
                        for (&i, &j) in s.wl_singletons.iter().zip(&t.wl_singletons) {
                            let (p, q) = (s.coords[i] - s.centroid, t.coords[j] - t.centroid);
                            model.cross += p * q.transpose();
                            model.spread += p.norm_squared() + q.norm_squared();
                        }
                        for (sb, tb) in s.wl_multi.iter().zip(&t.wl_multi) {
                            let n = sb.len();
                            if n < k {
                                let ps: Vec<_> =
                                    sb.iter().map(|&i| s.coords[i] - s.centroid).collect();
                                let qs: Vec<_> =
                                    tb.iter().map(|&i| t.coords[i] - t.centroid).collect();
                                model.spread +=
                                    ps.iter().chain(&qs).map(|p| p.norm_squared()).sum::<f64>();
                                if n > 3 {
                                    // Keep individual coordinates without storing n! covariance matrices (720
                                    // for SF6).
                                    model.assignments.push((ps, qs));
                                    continue;
                                }
                                let perms: &[&[usize]] = match n {
                                    2 => &[&[0, 1], &[1, 0]],
                                    3 => &[
                                        &[0, 1, 2],
                                        &[0, 2, 1],
                                        &[1, 0, 2],
                                        &[1, 2, 0],
                                        &[2, 0, 1],
                                        &[2, 1, 0],
                                    ],
                                    _ => unreachable!("multi-atom block has at least two atoms"),
                                };
                                model.permutations.push(
                                    perms
                                        .iter()
                                        .map(|perm| {
                                            ps.iter()
                                                .enumerate()
                                                .map(|(i, p)| p * qs[perm[i]].transpose())
                                                .sum()
                                        })
                                        .collect(),
                                );
                            } else {
                                let p = sb.iter().map(|&i| s.coords[i]).sum::<V3>() / n as f64
                                    - s.centroid;
                                let q = tb.iter().map(|&i| t.coords[i]).sum::<V3>() / n as f64
                                    - t.centroid;
                                model.cross += n as f64 * p * q.transpose();
                                model.spread += n as f64 * (p.norm_squared() + q.norm_squared());
                            }
                        }
                        model.cache_worthwhile = !model.assignments.is_empty()
                            || model.permutations.len() > 1
                            || model
                                .permutations
                                .first()
                                .is_some_and(|choices| choices.len() > 2);
                        Some(model)
                    })
                    .collect()
            })
            .collect();
        Self { pairs }
    }
}

/// Keep the best capped score across the starting pose and its refits. Source molecules may
/// share a target image. Search the 27 images around each rounded fractional offset and score
/// large WL blocks by their weighted centroids.
pub(crate) fn semi_coarse_refine(
    mut r: M3,
    mut t: V3,
    task: &Task<'_>,
    settings: &Settings,
    model: &SemiCoarseMoments,
    workspace: &mut CoarseWorkspace,
) -> (f64, M3, V3) {
    let (shell, tgt) = (&task.shell[..], task.tgt);
    let total: f64 = shell.iter().map(|m| m.n as f64).sum();
    let mut best = (f64::INFINITY, r, t);
    let origin = shell[0].centroid;
    workspace.refits = 0;
    for step in 0..=settings.seed_refine_iters {
        workspace.moment_covariances.clear();
        let mut fit = MomentFit::new(origin, r * origin + t);
        let mut score = 0.0;
        for (mol, copies) in shell.iter().zip(&task.candidates) {
            let n = mol.n as f64;
            let cap = n * settings.lam * settings.lam;
            let q = r * mol.centroid + t;
            let Some((j, d)) = spatial::nearest_copy(&q, copies, tgt, settings.lam) else {
                score += cap;
                continue;
            };
            let mm = model.pairs[mol.template][j].as_ref().expect("same WL key");
            // Periodic copies share their internal geometry. Reuse the atom pairing terms for
            // costlier template pairs at a fixed rotation, then clear the cache before the next
            // fit.
            let cached = if !mm.cache_worthwhile {
                None
            } else {
                workspace
                    .moment_covariances
                    .iter()
                    .find(|entry| entry.0 == mol.template && entry.1 == j)
                    .map(|entry| (entry.2, entry.3))
            };
            let (cov, internal) = if let Some(value) = cached {
                value
            } else {
                let mut cov = mm.cross;
                for choices in &mm.permutations {
                    let mut pick = &choices[0];
                    let mut value = (r * pick).trace();
                    for choice in &choices[1..] {
                        let next = (r * choice).trace();
                        if next > value {
                            (value, pick) = (next, choice);
                        }
                    }
                    cov += pick;
                }
                // With the default seed_refine_min_wl, blocks of up to six atoms qualify, so every
                // assignment fits on the stack. Larger thresholds can require heap storage.
                let mut tables = CostTable::<6, 36>::new();
                for (ps, qs) in &mm.assignments {
                    let n = ps.len();
                    let (table, order) = tables.get(n);
                    for (i, p) in ps.iter().enumerate() {
                        let p = r * p;
                        for (j, q) in qs.iter().enumerate() {
                            table[i * n + j] = (p - q).norm_squared();
                        }
                    }
                    assign::solve_into(n, n, table, order)
                        .expect("finite square molecular assignment");
                    for (i, p) in ps.iter().enumerate() {
                        cov += p * qs[order[i]].transpose();
                    }
                }
                let internal = (mm.spread - 2.0 * (r * cov).trace()).max(0.0);
                if mm.cache_worthwhile {
                    workspace
                        .moment_covariances
                        .push((mol.template, j, cov, internal));
                }
                (cov, internal)
            };
            score += (n * (q - d).norm_squared() + internal).min(cap);
            if step < settings.seed_refine_iters {
                fit.add(n, mol.centroid, d, &cov);
            }
        }
        let rmsd = (score / total).sqrt();
        if rmsd < best.0 {
            best = (rmsd, r, t);
        }
        if step == settings.seed_refine_iters || fit.weight() == 0.0 {
            break;
        }
        let next = fit.fit(settings.allow_inversion, &r);
        workspace.refits += 1;
        if linalg::settled(&r, &t, &next.0, &next.1) {
            break;
        }
        (r, t) = next;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{self, COLUMN_TOL};
    use crate::resolve::IsoClasses;
    use crate::score;
    use crate::shell;
    use std::sync::Arc;

    // Bug caught: a 128-bit mask could omit matches past the 128th molecule from the fit check.
    // If only those matches supported the fit, refinement could stop at the starting pose.
    #[test]
    fn semi_coarse_refinement_fits_molecules_past_the_128th() {
        // Carbons in the anchor's layer are 3 A apart. The nearest nitrogen layers lie 20 A
        // above and below it, so about 140 carbons enter the shell before the first nitrogen.
        let l = M3::from_diagonal(&V3::new(3.0, 3.0, 40.0));
        let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let src = crate::score::build_environment(
            &[V3::zeros(), V3::new(0.0, 0.0, 0.5)],
            l,
            &names(&["C", "N"]),
            crate::score::BondSource::Given(&[]),
            false,
            1024,
            100_000,
        )
        .unwrap();
        let tgt = crate::score::build_environment(
            &[V3::new(0.0, 0.0, 0.5)],
            l,
            &names(&["N"]),
            crate::score::BondSource::Given(&[]),
            false,
            1024,
            100_000,
        )
        .unwrap();
        let config = fixtures::settings(200, 7, 10.0);
        let find = |element: &str| {
            (0..src.templates.len())
                .find(|&j| src.templates[j].elements == [element])
                .unwrap()
        };
        let (carbon, nitrogen) = (find("C"), find("N"));
        let shell = Arc::new(shell::build_shell(carbon, &src, config.m).unwrap());
        let first_nitrogen = shell
            .iter()
            .position(|mol| mol.template == nitrogen)
            .expect("a nitrogen");
        assert!(first_nitrogen > 128, "first nitrogen at {first_nitrogen}");
        let carbons = shell.iter().filter(|mol| mol.template == carbon).count() as f64;

        let copies = IsoClasses::build(&src, &tgt, config.iso_vf2_node_cap).copies(true, false);
        let task = Task::new(carbon, true, &src, &tgt, &copies, shell);
        let model = SemiCoarseMoments::new(&src, &tgt, config.seed_refine_min_wl);
        let mut workspace = CoarseWorkspace::new(task.shell.len());
        let start = fixtures::canonical_pose(&src, &tgt, &M3::identity(), &V3::new(0.3, 0.2, 0.1));
        let (score, r, t) =
            semi_coarse_refine(start.0, start.1, &task, &config, &model, &mut workspace);

        // Between the input frames, the initial translation puts each nitrogen about 0.374 A from
        // its copy. With the identity rotation, zero translation aligns them exactly. Carbon
        // contributes the 10 A cap to the RMSD at every pose.
        let initial = ((100.0 * carbons + (200.0 - carbons) * 0.14) / 200.0).sqrt();
        assert!(
            (score - (100.0 * carbons / 200.0f64).sqrt()).abs() < 1e-9,
            "{score} vs {initial}"
        );
        let (_, t_input) = score::input_pose(&src, &tgt, &r, &t);
        assert!(t_input.norm() < 1e-9, "t {t_input}");
    }

    #[test]
    fn coarse_and_semi_coarse_refits_centre_a_collinear_shell() {
        let (src, tgt) = (fixtures::atom_column(4.0), fixtures::atom_column(4.4));
        let copies = IsoClasses::build(&src, &tgt, 100_000).copies(true, false);
        let config = fixtures::column_settings();
        let shell = Arc::new(shell::build_shell(0, &src, config.m).unwrap());
        let task = Task::new(0, true, &src, &tgt, &copies, shell);
        let (r, t) = fixtures::column_start(&src, &tgt);
        let mut workspace = CoarseWorkspace::new(task.shell.len());
        assert!(
            (coarse_score(&r, &t, &task, &config, &mut Vec::new(), &mut Vec::new())
                - fixtures::column_start_rmsd())
            .abs()
                < COLUMN_TOL
        );

        let (coarse, _, _) = coarse_refine(r, t, &task, &config, 3, &mut workspace);
        assert!(
            (coarse - fixtures::column_best_rmsd()).abs() < COLUMN_TOL,
            "coarse {coarse}"
        );
        let model = SemiCoarseMoments::new(&src, &tgt, config.seed_refine_min_wl);
        let (semi, _, _) = semi_coarse_refine(r, t, &task, &config, &model, &mut workspace);
        assert!(
            (semi - fixtures::column_best_rmsd()).abs() < COLUMN_TOL,
            "semi-coarse {semi}"
        );
    }

    // Bug caught: only the source points chose the fit, so a planar shell matched to copies on a
    // line got a full fit, which spins it arbitrarily about the line whatever the start. Spinning
    // the start about the target line must spin the refined pose with it.
    #[test]
    fn coarse_and_semi_coarse_refits_keep_the_spin_about_a_target_line() {
        let (src, tgt) = (fixtures::atom_zigzag(), fixtures::atom_column(2.0));
        let copies = IsoClasses::build(&src, &tgt, 100_000).copies(true, false);
        let config = fixtures::settings(5, 4, 2.0);
        let shell = Arc::new(shell::build_shell(0, &src, config.m).unwrap());
        let task = Task::new(0, true, &src, &tgt, &copies, shell);
        let model = SemiCoarseMoments::new(&src, &tgt, config.seed_refine_min_wl);
        let (r0, t0) = fixtures::zigzag_start();
        let refine = |stage: usize, (r, t): (M3, V3)| {
            let (r, t) = fixtures::canonical_pose(&src, &tgt, &r, &t);
            let mut workspace = CoarseWorkspace::new(task.shell.len());
            let (score, r, t) = if stage == 0 {
                coarse_refine(r, t, &task, &config, 3, &mut workspace)
            } else {
                semi_coarse_refine(r, t, &task, &config, &model, &mut workspace)
            };
            let (r, t) = score::input_pose(&src, &tgt, &r, &t);
            (score, r, t)
        };
        for (stage, name) in ["coarse", "semi-coarse"].into_iter().enumerate() {
            let (score, r, t) = refine(stage, (r0, t0));
            let (spun_score, spun_r, spun_t) =
                refine(stage, fixtures::spin_about_column(&r0, &t0, 0.7));
            let (expected_r, expected_t) = fixtures::spin_about_column(&r, &t, 0.7);
            // The column maps onto itself under the spin, so the scores agree up to rounding.
            assert!(
                (score - spun_score).abs() < 1e-12,
                "{name}: {score} vs {spun_score}"
            );
            // Rounding in the canonical frames and a few refits stays far below 1e-9.
            assert!(
                (spun_r - expected_r).norm() < 1e-9,
                "{name}: rotation {spun_r} vs {expected_r}"
            );
            assert!(
                (spun_t - expected_t).norm() < 1e-9,
                "{name}: translation {spun_t} vs {expected_t}"
            );
            assert!((r - r0).norm() > 1e-3, "{name}: the refits left the start");
        }
    }

    // On the column, the first refit lays the anchor on its copy and the second leaves the pose
    // there; from that pose, the first refit already does. Bug caught: a refinement that keeps
    // refitting a settled pose until its iteration limit.
    #[test]
    fn coarse_and_semi_coarse_refinements_stop_when_a_refit_leaves_the_pose() {
        for (src, tgt, m, start) in [
            (
                fixtures::atom_column(4.0),
                fixtures::atom_column(4.4),
                3,
                None,
            ),
            (
                fixtures::atom_zigzag(),
                fixtures::atom_column(2.0),
                5,
                Some(fixtures::zigzag_start()),
            ),
        ] {
            let copies = IsoClasses::build(&src, &tgt, 100_000).copies(true, false);
            let config = Settings {
                seed_refine_iters: 50,
                ..fixtures::settings(m, 4, 2.0)
            };
            let shell = Arc::new(shell::build_shell(0, &src, config.m).unwrap());
            let task = Task::new(0, true, &src, &tgt, &copies, shell);
            let model = SemiCoarseMoments::new(&src, &tgt, config.seed_refine_min_wl);
            let (r, t) = match start {
                None => fixtures::column_start(&src, &tgt),
                Some((r, t)) => fixtures::canonical_pose(&src, &tgt, &r, &t),
            };
            let mut workspace = CoarseWorkspace::new(task.shell.len());
            for stage in ["coarse", "semi-coarse"] {
                let refine = |r: M3, t: V3, workspace: &mut CoarseWorkspace| {
                    let (score, r, t) = if stage == "coarse" {
                        coarse_refine(r, t, &task, &config, 50, workspace)
                    } else {
                        semi_coarse_refine(r, t, &task, &config, &model, workspace)
                    };
                    (score, r, t, workspace.refits)
                };
                let (score, r1, t1, refits) = refine(r, t, &mut workspace);
                let (again, _, _, refits_again) = refine(r1, t1, &mut workspace);
                assert_eq!((refits, refits_again), (2, 1), "{stage}, m = {m}");
                assert!(
                    (again - score).abs() <= 1e-12,
                    "{stage}, m = {m}: {again} vs {score}"
                );
            }
        }
    }
}
