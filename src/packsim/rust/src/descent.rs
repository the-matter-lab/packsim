use std::cmp::Ordering;

use crate::assign;
use crate::gamma;
use crate::lattice;
use crate::linalg::{self, M3, MomentFit, V3};
use crate::overlay::Assignment;
use crate::resolve;
use crate::score::{FxMap, Settings, Task};

const BIG: f64 = 1e18;
const CENTROID_PHANTOM: f64 = 1e9;

/// A target template and lattice shift, which name one column of an assignment.
type TargetCopy = (usize, [i64; 3]);
/// A target copy within the cap of a row's centroid: (distance, template, lattice shift).
type Candidate = (f64, usize, [i64; 3]);

fn candidate_order(a: &Candidate, b: &Candidate) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
}

/// The best pose of one descent: its capped atom SSD f, its matched slots and whether every
/// match preserves bonds, with the number of refits the descent made.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct Descend {
    pub isomorphic: bool,
    pub f: f64,
    pub matched: usize,
    pub r: M3,
    pub t: V3,
    pub assignment: Assignment,
    pub refits: usize,
}

/// Cache atom moments at one rotation. Use a flat index for small products of template
/// counts to avoid hashing. For larger products, index only visited pairs.
#[derive(Default)]
struct AtomMomentsCache {
    width: usize,
    slots: Vec<usize>,
    sparse: FxMap<(usize, usize), usize>,
    values: Vec<(f64, M3, bool)>,
}

impl AtomMomentsCache {
    fn reset(&mut self, source: usize, target: usize) {
        let size = source.saturating_mul(target);
        self.width = target;
        self.slots.clear();
        if size <= 4096 {
            self.slots.resize(size, usize::MAX);
        }
        self.sparse.clear();
        self.values.clear();
    }

    fn clear(&mut self) {
        self.slots.fill(usize::MAX);
        self.sparse.clear();
        self.values.clear();
    }

    fn capacity(&self) -> usize {
        self.sparse.capacity().max(self.values.capacity())
    }

    fn index(&self, source: usize, target: usize) -> usize {
        if self.slots.is_empty() {
            self.sparse
                .get(&(source, target))
                .copied()
                .unwrap_or(usize::MAX)
        } else {
            self.slots[source * self.width + target]
        }
    }

    fn get(&self, source: usize, target: usize) -> &(f64, M3, bool) {
        &self.values[self.index(source, target)]
    }

    fn get_or_insert(
        &mut self,
        source: usize,
        target: usize,
        build: impl FnOnce() -> Result<(f64, M3, bool), String>,
    ) -> Result<&(f64, M3, bool), String> {
        let mut index = self.index(source, target);
        if index == usize::MAX {
            index = self.values.len();
            self.values.push(build()?);
            if self.slots.is_empty() {
                self.sparse.insert((source, target), index);
            } else {
                self.slots[source * self.width + target] = index;
            }
        }
        Ok(&self.values[index])
    }
}

#[derive(Default)]
struct DescendScratch {
    caps: Vec<f64>,                 // The cap lam^2 |D| of each slot.
    live: Vec<usize>,               // The slot of each row.
    row_of: Vec<usize>,             // The row of each live slot.
    atom_moments: AtomMomentsCache, // Atom SSD, covariance and bond check per template pair.
    rotated_atoms: Vec<V3>,
    atom_rows: Vec<usize>,
    cands_all: Vec<Vec<Candidate>>,
    backbone: Vec<Option<TargetCopy>>, // The centroid assignment's copy for each row.
    cid: FxMap<TargetCopy, usize>,
    cnames: Vec<TargetCopy>,
    cmat: Vec<f64>,
    columns: FxMap<TargetCopy, usize>,
    names: Vec<TargetCopy>, // The target copy of each atom-assignment column.
    cells: FxMap<(usize, usize), f64>, // The capped SSD of each (slot, column) cell.
    chosen_cols: Vec<TargetCopy>,
    row_tied: Vec<bool>,
    matrix: Vec<f64>,
    lsap_cols: Vec<usize>,       // The column of each row.
    chosen: Vec<(usize, usize)>, // The (slot, column) cells matched below the cap.
}

thread_local! {
    static DESCEND_SCRATCH: std::cell::RefCell<DescendScratch> = Default::default();
}

/// Minimize F(g, pi, sigma) over the retained copies by alternating a one-to-one
/// assignment and a Kabsch refit of sub-cap matches. Each row has a private cap column. Copy
/// candidates have verified graph matches. Atom costs use the WL relaxation, and the
/// fit may include a reflection when enabled. If the matched atoms leave part of the rotation
/// free, as when they coincide or lie on a line on either side, the refit keeps that part from
/// the current rotation (fit_covariance).
///
/// Keep the best capped SSD and its pose and assignment. Stop after descent_iters scoring
/// passes at most, or sooner when no molecule matches or a refit leaves the pose where it is
/// (settled). Return the error of
/// image_grid if some shell molecule has a target copy and the cap's image grid is too large.
/// Also return an error if the sum of squared atom distances of a template pair overflows,
/// which the coordinate bounds of build_environment should prevent.
pub(crate) fn descend(
    r: M3,
    t: V3,
    task: &Task<'_>,
    settings: &Settings,
) -> Result<Descend, String> {
    DESCEND_SCRATCH.with(|slot| {
        let Ok(mut scratch) = slot.try_borrow_mut() else {
            // Use fresh storage if a nested comparison already holds the thread's scratch space.
            return descend_with_scratch(r, t, task, settings, &mut DescendScratch::default());
        };
        let hit = descend_with_scratch(r, t, task, settings, &mut scratch);
        // Drop large buffers so each worker's retained scratch space stays small.
        if scratch.cands_all.capacity() > 1024
            || scratch.cmat.capacity() + scratch.matrix.capacity() > 262_144
            || scratch.cands_all.iter().map(Vec::capacity).sum::<usize>() > 65_536
            || scratch.cells.capacity() > 65_536
            || scratch.atom_moments.capacity() > 65_536
        {
            *scratch = DescendScratch::default();
        }
        hit
    })
}

fn descend_with_scratch(
    mut r: M3,
    mut t: V3,
    task: &Task<'_>,
    settings: &Settings,
    s: &mut DescendScratch,
) -> Result<Descend, String> {
    let (shell, src, tgt, copies) = (&task.shell[..], task.src, task.tgt, task.copies);
    let m = shell.len();
    let lam2 = settings.lam * settings.lam;
    s.caps.clear();
    s.caps.extend(shell.iter().map(|mol| lam2 * mol.n as f64));
    let mut best = Descend {
        isomorphic: true,
        f: s.caps.iter().sum(),
        matched: 0,
        r,
        t,
        assignment: Assignment::unmatched(m),
        refits: 0,
    };

    // A shell molecule without a verified target graph match contributes the fixed cap
    // lam^2 |D|. Omit it from the image scan and assignment.
    s.live.clear();
    s.live
        .extend((0..m).filter(|&i| !copies[shell[i].template].is_empty()));
    let dead_cost: f64 = best.f - s.live.iter().map(|&i| s.caps[i]).sum::<f64>();
    let ml = s.live.len();
    if ml == 0 {
        return Ok(best);
    }

    let ranges = lattice::image_ranges(&tgt.linv, settings.lam);
    let grid = lattice::image_grid(&tgt.linv, settings.lam)?;
    s.row_of.clear();
    s.row_of.resize(m, usize::MAX);
    for (p, &i) in s.live.iter().enumerate() {
        s.row_of[i] = p;
    }
    s.cands_all.resize_with(ml, Vec::new);
    s.backbone.clear();
    s.backbone.resize(ml, None);
    s.row_tied.clear();
    s.row_tied.resize(ml, false);
    s.chosen.clear();
    // At fixed rotation, the atom map and centred covariance depend only on the template pair.
    // Each periodic image adds its own centroid term to the cost.
    s.atom_moments
        .reset(src.templates.len(), tgt.templates.len());
    for _ in 0..settings.descent_iters {
        s.atom_moments.clear();
        s.scan_images(&r, &t, task, settings, ranges, &grid);
        s.centroid_backbone(settings);
        s.build_cells(&r, &t, task, settings)?;
        s.assign_rows();
        let f = s.score_rows(dead_cost);
        let matched = s.chosen.len();
        if f < best.f || (f == best.f && matched > best.matched) {
            best.isomorphic = s
                .chosen
                .iter()
                .all(|&(i, c)| s.atom_moments.get(shell[i].template, s.names[c].0).2);
            best.f = f;
            best.matched = matched;
            best.r = r;
            best.t = t;
            best.assignment.reset();
            for &(i, c) in &s.chosen {
                let ssd = s.cells[&(i, c)];
                best.assignment.set(
                    i,
                    s.names[c].0,
                    s.names[c].1,
                    settings.lam * (ssd / s.caps[i]).sqrt(),
                );
            }
        }

        if s.chosen.is_empty() {
            break;
        }
        let fit = s.refit(task, settings, &r);
        best.refits += 1;
        if linalg::settled(&r, &t, &fit.0, &fit.1) {
            break;
        }
        (r, t) = fit;
    }
    Ok(best)
}

impl DescendScratch {
    fn scan_images(
        &mut self,
        r: &M3,
        t: &V3,
        task: &Task<'_>,
        settings: &Settings,
        ranges: [i64; 3],
        grid: &(impl Iterator<Item = [i64; 3]> + Clone),
    ) {
        let (shell, tgt, copies) = (&task.shell[..], task.tgt, task.copies);
        let search = settings.lam;
        for (p, &i) in self.live.iter().enumerate() {
            let mol = &shell[i];
            let q = r * mol.centroid + t;

            let cands = &mut self.cands_all[p];
            cands.clear();
            for &j2 in &copies[mol.template] {
                let target = &tgt.templates[j2];
                let base = tgt.linv * (q - target.centroid);
                let z0 = [
                    base[0].round() as i64,
                    base[1].round() as i64,
                    base[2].round() as i64,
                ];
                // Subtract the precomputed l * dz from the residual for z0. Reassociating the
                // arithmetic can change distances by about 1e-14 A and affect ties below 1e-13
                // or hits at the cutoff.
                let w = q - target.centroid - lattice::shift(&tgt.l, z0);
                if tgt.l[(1, 0)] == 0.0
                    && tgt.l[(2, 0)] == 0.0
                    && tgt.l[(2, 1)] == 0.0
                    && tgt.l[(0, 0)].abs() > 1e-12
                {
                    // Bound the sphere one coordinate at a time for an upper-triangular lattice.
                    // Pad the bounds to retain candidates near the cutoff before checking
                    // Cartesian distances.
                    let padded = search + 1e-9 * (1.0 + w.norm() + tgt.l.norm());
                    for z in -ranges[2]..=ranges[2] {
                        let rz = w[2] - tgt.l[(2, 2)] * z as f64;
                        let rem_z = padded * padded - rz * rz;
                        if rem_z < 0.0 {
                            continue;
                        }
                        for y in -ranges[1]..=ranges[1] {
                            let ry = w[1] - tgt.l[(1, 1)] * y as f64 - tgt.l[(1, 2)] * z as f64;
                            let rem = rem_z - ry * ry;
                            if rem < 0.0 {
                                continue;
                            }
                            let center =
                                (w[0] - tgt.l[(0, 1)] * y as f64 - tgt.l[(0, 2)] * z as f64)
                                    / tgt.l[(0, 0)];
                            let width = rem.sqrt() / tgt.l[(0, 0)].abs();
                            let lo = ((center - width).ceil() as i64).max(-ranges[0]);
                            let hi = ((center + width).floor() as i64).min(ranges[0]);
                            for x in lo..=hi {
                                let d = (w - lattice::shift(&tgt.l, [x, y, z])).norm();
                                if d <= search {
                                    cands.push((d, j2, lattice::add3(z0, [x, y, z])));
                                }
                            }
                        }
                    }
                } else {
                    for dz in grid.clone() {
                        let d = (w - lattice::shift(&tgt.l, dz)).norm();
                        if d <= search {
                            cands.push((d, j2, lattice::add3(z0, dz)));
                        }
                    }
                }
                #[cfg(test)]
                {
                    let mut expected: Vec<_> = grid
                        .clone()
                        .filter_map(|dz| {
                            let d = (w - lattice::shift(&tgt.l, dz)).norm();
                            (d <= search).then_some((d, j2, lattice::add3(z0, dz)))
                        })
                        .collect();
                    let mut actual: Vec<_> = cands.iter().copied().filter(|c| c.1 == j2).collect();
                    expected.sort_by_key(|c| c.2);
                    actual.sort_by_key(|c| c.2);
                    assert_eq!(actual, expected);
                }
            }
            let keep = if settings.descent_candcap == 0 {
                cands.len()
            } else {
                settings.descent_candcap.max(2).min(cands.len())
            };
            #[cfg(test)]
            let expected = {
                let mut all = cands.clone();
                all.sort_by(candidate_order);
                all
            };
            if keep < cands.len() {
                cands.select_nth_unstable_by(keep - 1, candidate_order);
            }
            cands[..keep].sort_by(candidate_order);
            #[cfg(test)]
            assert_eq!(&cands[..keep], &expected[..keep]);
        }
    }

    /// Choose each row's backbone copy for the atom assignment from a one-to-one assignment of
    /// centroids. With descent_candcap zero, every candidate enters the atom assignment, so
    /// leave every row without a backbone.
    fn centroid_backbone(&mut self, settings: &Settings) {
        let ml = self.live.len();
        self.backbone.fill(None);
        // If strict nearest images use distinct columns, they attain the centroid assignment's
        // lower bound. An empty row can use its own phantom column.
        let independent = settings.descent_candcap > 0
            && self.cands_all.iter().enumerate().all(|(p, row)| {
                let Some(&(d, j, z)) = row.first() else {
                    return true;
                };
                if d >= 1e9
                    || row.get(1).is_some_and(|next| next.0 == d)
                    || self.cands_all[..p]
                        .iter()
                        .any(|other| other.first().is_some_and(|c| (c.1, c.2) == (j, z)))
                {
                    return false;
                }
                self.backbone[p] = Some((j, z));
                true
            });
        if settings.descent_candcap == 0 || independent {
            return;
        }
        for cands in self.cands_all.iter_mut() {
            // Column insertion order breaks assignment ties.
            cands.sort_by(candidate_order);
        }
        self.backbone.fill(None);
        self.cid.clear();
        self.cnames.clear();
        for cands in self.cands_all.iter() {
            for &(_, j2, z) in cands {
                self.cid.entry((j2, z)).or_insert_with(|| {
                    self.cnames.push((j2, z));
                    self.cnames.len() - 1
                });
            }
        }
        let nc_real = self.cnames.len();
        let ncols = nc_real + ml;
        self.cmat.resize(ml * ncols, BIG);
        self.cmat.fill(BIG);
        for p in 0..ml {
            self.cmat[p * ncols + nc_real + p] = CENTROID_PHANTOM;
        }
        for (p, cands) in self.cands_all.iter().enumerate() {
            for &(d, j2, z) in cands {
                let cell = &mut self.cmat[p * ncols + self.cid[&(j2, z)]];
                *cell = cell.min(d);
            }
        }
        assign::solve_conflicting(ml, ncols, &self.cmat, &mut self.lsap_cols)
            .expect("padded centroid LSAP");
        for (p, &c) in self.lsap_cols.iter().enumerate() {
            if c < nc_real {
                self.backbone[p] = Some(self.cnames[c]);
            }
        }
    }

    fn build_cells(
        &mut self,
        r: &M3,
        t: &V3,
        task: &Task<'_>,
        settings: &Settings,
    ) -> Result<(), String> {
        let (shell, src, tgt) = (&task.shell[..], task.src, task.tgt);
        self.columns.clear();
        self.names.clear();
        self.cells.clear();
        // usize::MAX marks a row assigned to its private unmatched column.
        self.lsap_cols.resize(self.live.len(), usize::MAX);
        for (p, &i) in self.live.iter().enumerate() {
            let mut row_min = self.caps[i];
            let mut best_column = usize::MAX;
            let mut tied = false;
            let mol = &shell[i];

            self.chosen_cols.clear();
            if let Some(bb) = self.backbone[p] {
                self.chosen_cols.push(bb);
            }
            for &(_, j2, z) in &self.cands_all[p] {
                if settings.descent_candcap > 0
                    && self.chosen_cols.len() >= settings.descent_candcap
                {
                    break;
                }
                if !self.chosen_cols.contains(&(j2, z)) {
                    self.chosen_cols.push((j2, z));
                }
            }

            for &(j2, z) in self.chosen_cols.iter() {
                let target = &tgt.templates[j2];
                let offset = lattice::shift(&tgt.l, z);
                // Keep capped cells because omitting their columns could change assignment ties.
                let tsrc = &src.templates[mol.template];
                let (rotated_atoms, atom_rows) = (&mut self.rotated_atoms, &mut self.atom_rows);
                let (internal, _, _) = self.atom_moments.get_or_insert(mol.template, j2, || {
                    let ps = tsrc.centered_coords();
                    let qs = target.centered_coords();
                    rotated_atoms.clear();
                    rotated_atoms.extend(ps.iter().map(|p| r * p));

                    // The templates share a key, so only a sum of squares that overflows reaches
                    // the infinite cap. The bounds of build_environment leave this as a safeguard.
                    let ssd = gamma::gamma_wl_into(
                        rotated_atoms,
                        qs,
                        tsrc,
                        target,
                        f64::INFINITY,
                        atom_rows,
                    )
                    .ok_or(
                        "the squared distances between atoms overflow: the cell or the \
                                coordinates are too large",
                    )?;
                    let cross = ps
                        .iter()
                        .zip(atom_rows.iter().copied())
                        .map(|(p, j)| p * qs[j].transpose())
                        .sum();
                    Ok((
                        ssd,
                        cross,
                        resolve::bond_preserving(tsrc, target, atom_rows),
                    ))
                })?;
                let ssd = (mol.n as f64
                    * (r * mol.centroid + t - target.centroid - offset).norm_squared()
                    + *internal)
                    .min(self.caps[i]);
                let column = *self.columns.entry((j2, z)).or_insert_with(|| {
                    self.names.push((j2, z));
                    self.names.len() - 1
                });
                if ssd < row_min {
                    row_min = ssd;
                    best_column = column;
                    tied = false;
                } else if ssd == row_min {
                    tied = true;
                }
                self.cells.insert((i, column), ssd);
            }
            self.lsap_cols[p] = best_column;
            self.row_tied[p] = tied;
        }
        Ok(())
    }

    /// Assign each row a distinct column in lsap_cols. Give each row a private phantom column at
    /// its cap. Real cells cost min(ssd, cap) and missing cells cost BIG.
    fn assign_rows(&mut self) {
        let ml = self.live.len();
        let ncols = self.names.len() + ml;
        // Distinct strict minima attain the assignment's lower bound without a dense matrix.
        // Use the solver for conflicts, cap ties or caps at or above BIG.
        for (p, column) in self.lsap_cols.iter_mut().enumerate() {
            if *column == usize::MAX {
                *column = self.names.len() + p;
            }
        }
        let independent = self.live.iter().all(|&i| self.caps[i] < BIG)
            && self
                .lsap_cols
                .iter()
                .enumerate()
                .all(|(p, c)| !self.row_tied[p] && !self.lsap_cols[..p].contains(c));
        if !independent {
            self.matrix.resize(ml * ncols, BIG);
            self.matrix.fill(BIG);
            for p in 0..ml {
                self.matrix[p * ncols + self.names.len() + p] = self.caps[self.live[p]];
            }
            for (&(i, c), &ssd) in self.cells.iter() {
                self.matrix[self.row_of[i] * ncols + c] = ssd;
            }
            assign::solve_conflicting(ml, ncols, &self.matrix, &mut self.lsap_cols)
                .expect("padded LSAP");
        }
        #[cfg(test)]
        if independent {
            let mut expected = vec![0; ml];
            let mut dense = vec![BIG; ml * ncols];
            for p in 0..ml {
                dense[p * ncols + self.names.len() + p] = self.caps[self.live[p]];
            }
            for (&(i, c), &ssd) in self.cells.iter() {
                dense[self.row_of[i] * ncols + c] = ssd;
            }
            assign::solve_reference(ml, ncols, &dense, &mut expected).unwrap();
            assert_eq!(self.lsap_cols, expected, "sparse assignment certificate");
        }
    }

    fn score_rows(&mut self, dead_cost: f64) -> f64 {
        let mut f = dead_cost;
        self.chosen.clear();
        for (p, &c) in self.lsap_cols.iter().enumerate() {
            let i = self.live[p];
            match (c < self.names.len())
                .then(|| self.cells.get(&(i, c)))
                .flatten()
            {
                Some(&ssd) => {
                    f += ssd;
                    if ssd < self.caps[i] {
                        self.chosen.push((i, c));
                    }
                }
                None => f += self.caps[i],
            }
        }
        self.chosen.sort_unstable();
        f
    }

    fn refit(&self, task: &Task<'_>, settings: &Settings, r: &M3) -> (M3, V3) {
        let (shell, tgt) = (&task.shell[..], task.tgt);
        // Use the first target's home centroid and express the other copies' shifts relative
        // to its shift. A refit can therefore translate the whole pose by a lattice vector.
        let origin = shell[self.chosen[0].0].centroid;
        let (first_target, first_shift) = self.names[self.chosen[0].1];
        let mut fit = MomentFit::new(origin, tgt.templates[first_target].centroid);
        for &(i, c) in &self.chosen {
            let mol = &shell[i];
            let (j, z) = self.names[c];
            let copy =
                tgt.templates[j].centroid + lattice::shift(&tgt.l, lattice::sub3(z, first_shift));
            fit.add(
                mol.n as f64,
                mol.centroid,
                copy,
                &self.atom_moments.get(mol.template, j).1,
            );
        }
        fit.fit(settings.allow_inversion, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{self, COLUMN_TOL};
    use crate::resolve::IsoClasses;
    use crate::score;
    use crate::shell;
    use std::sync::Arc;

    #[test]
    fn reusable_descent_scratch_matches_fresh_storage_and_reentrant_fallback() {
        let (src, tgt) = fixtures::four_atom_pair();
        for (a, b) in [(&src, &tgt), (&tgt, &src)] {
            let copies = IsoClasses::build(a, b, 100_000).copies(true, false);
            for m in [15, 1, 7, 4] {
                for cap in [10.0, 0.25, 1.0] {
                    let config = fixtures::settings(m, 4, cap);
                    let shell = Arc::new(shell::build_shell(0, a, config.m).unwrap());
                    let task = Task::new(0, true, a, b, &copies, shell);
                    let (r, t) = (M3::identity(), V3::new(0.1, -0.2, 0.3));
                    let fresh =
                        descend_with_scratch(r, t, &task, &config, &mut DescendScratch::default())
                            .unwrap();
                    assert_eq!(descend(r, t, &task, &config).unwrap(), fresh);
                    DESCEND_SCRATCH.with(|slot| {
                        let _guard = slot.borrow_mut();
                        assert_eq!(descend(r, t, &task, &config).unwrap(), fresh);
                    });
                }
            }
        }
    }

    #[test]
    fn pair_moment_cache_resets_between_rotations_in_both_layouts() {
        for size in [4, 100] {
            let mut cache = AtomMomentsCache::default();
            cache.reset(size, size);
            for &(a, b) in &[(0, 0), (size - 1, size - 1)] {
                cache
                    .get_or_insert(a, b, || Ok((-1.0, M3::zeros(), false)))
                    .unwrap();
            }
            cache.reset(size, size);
            let mut pairs = vec![(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)];
            for rotation in 0..3 {
                cache.clear();
                pairs.reverse(); // Stale cache indices would now refer to different pairs.
                for &(a, b) in &pairs {
                    let value = (rotation * 10000 + a * size + b) as f64;
                    let expected = (value, M3::identity() * value, a == b);
                    assert_eq!(
                        *cache.get_or_insert(a, b, || Ok(expected)).unwrap(),
                        expected
                    );
                    assert_eq!(
                        *cache
                            .get_or_insert(a, b, || panic!("cached pair rebuilt"))
                            .unwrap(),
                        expected
                    );
                }
                for &(a, b) in &pairs {
                    assert_eq!(cache.get(a, b).0, (rotation * 10000 + a * size + b) as f64);
                }
            }
        }
    }

    #[test]
    fn descent_refits_a_collinear_shell() {
        let (src, tgt) = (fixtures::atom_column(4.0), fixtures::atom_column(4.4));
        let copies = IsoClasses::build(&src, &tgt, 100_000).copies(true, false);
        let config = fixtures::column_settings();
        let shell = Arc::new(shell::build_shell(0, &src, config.m).unwrap());
        let task = Task::new(0, true, &src, &tgt, &copies, shell);
        let (r, t) = fixtures::column_start(&src, &tgt);
        let hit = descend(r, t, &task, &config).unwrap();
        assert_eq!(hit.matched, 3);
        let rmsd = (hit.f / task.n_c).sqrt();
        assert!(
            (rmsd - fixtures::column_best_rmsd()).abs() < COLUMN_TOL,
            "descent {rmsd}"
        );
        let (_, t_input) = score::input_pose(&src, &tgt, &hit.r, &hit.t);
        assert!(
            (t_input - V3::new(0.0, 0.0, 0.2)).norm() < 1e-12,
            "t {t_input}"
        );
    }

    // Bug caught: only the source atoms chose the refit, so a planar shell matched to copies on a
    // line got a full fit, which spins it arbitrarily about the line whatever the start. Spinning
    // the start about the target line must spin the descended pose with it.
    #[test]
    fn descent_refit_keeps_the_spin_about_a_target_line() {
        let (src, tgt) = (fixtures::atom_zigzag(), fixtures::atom_column(2.0));
        let copies = IsoClasses::build(&src, &tgt, 100_000).copies(true, false);
        let config = fixtures::settings(5, 4, 2.0);
        let shell = Arc::new(shell::build_shell(0, &src, config.m).unwrap());
        let task = Task::new(0, true, &src, &tgt, &copies, shell);
        let (r0, t0) = fixtures::zigzag_start();
        let run = |(r, t): (M3, V3)| {
            let (r, t) = fixtures::canonical_pose(&src, &tgt, &r, &t);
            let hit = descend(r, t, &task, &config).unwrap();
            let (r, t) = score::input_pose(&src, &tgt, &hit.r, &hit.t);
            (hit.f, hit.matched, r, t)
        };
        let (f, matched, r, t) = run((r0, t0));
        let (spun_f, spun_matched, spun_r, spun_t) =
            run(fixtures::spin_about_column(&r0, &t0, 0.7));
        let (expected_r, expected_t) = fixtures::spin_about_column(&r, &t, 0.7);
        assert_eq!((matched, spun_matched), (5, 5));
        // The column maps onto itself under the spin, so the costs agree up to rounding.
        assert!((f - spun_f).abs() < 1e-12, "{f} vs {spun_f}");
        // Rounding in the canonical frames and a few refits stays far below 1e-9.
        assert!(
            (spun_r - expected_r).norm() < 1e-9,
            "rotation {spun_r} vs {expected_r}"
        );
        assert!(
            (spun_t - expected_t).norm() < 1e-9,
            "translation {spun_t} vs {expected_t}"
        );
        assert!((r - r0).norm() > 1e-3, "the refits left the start");
    }

    // On the column, the first refit lays the anchor on its copy and the second leaves the pose
    // there; from that pose, the first refit already does. Bug caught: a descent that keeps
    // refitting a settled pose until its pass limit.
    #[test]
    fn descent_stops_when_a_refit_leaves_the_pose() {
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
                descent_iters: 50,
                ..fixtures::settings(m, 4, 2.0)
            };
            let shell = Arc::new(shell::build_shell(0, &src, config.m).unwrap());
            let task = Task::new(0, true, &src, &tgt, &copies, shell);
            let (r, t) = match start {
                None => fixtures::column_start(&src, &tgt),
                Some((r, t)) => fixtures::canonical_pose(&src, &tgt, &r, &t),
            };
            let hit = descend(r, t, &task, &config).unwrap();
            let again = descend(hit.r, hit.t, &task, &config).unwrap();
            assert_eq!((hit.refits, again.refits), (2, 1), "m = {m}");
            assert!(
                (again.f - hit.f).abs() <= 1e-12 * (1.0 + hit.f),
                "m = {m}: {} vs {}",
                again.f,
                hit.f
            );
        }
    }
}
