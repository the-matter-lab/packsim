use crate::linalg::{M3, V3};

/// The target copy of each shell slot. A matched slot i has source i, its target template and
/// lattice shift, weight 1 and its RMSD. An unmatched slot has source and target template -1,
/// a zero shift, weight 0 and an infinite RMSD, which the score definition assigns to a molecule
/// with no sub-cap match.
#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct Assignment {
    pub source: Vec<i32>,
    pub target_template: Vec<i32>,
    pub target_shift: Vec<[i64; 3]>,
    pub weights: Vec<f64>,
    pub match_rmsds: Vec<f64>,
}

impl Assignment {
    pub(crate) fn unmatched(m: usize) -> Self {
        Self {
            source: vec![-1; m],
            target_template: vec![-1; m],
            target_shift: vec![[0, 0, 0]; m],
            weights: vec![0.0; m],
            match_rmsds: vec![f64::INFINITY; m],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.source.fill(-1);
        self.target_template.fill(-1);
        self.target_shift.fill([0, 0, 0]);
        self.weights.fill(0.0);
        self.match_rmsds.fill(f64::INFINITY);
    }

    pub(crate) fn set(&mut self, i: usize, j: usize, z: [i64; 3], rmsd: f64) {
        self.source[i] = i as i32;
        self.target_template[i] = j as i32;
        self.target_shift[i] = z;
        self.weights[i] = 1.0;
        self.match_rmsds[i] = rmsd;
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Identifies the target image for a matched slot. An unmatched or zero-weight slot has none.
    #[must_use]
    pub fn copy(&self, i: usize) -> Option<(usize, [i64; 3])> {
        (self.target_template[i] >= 0 && self.weights[i] > 0.0)
            .then(|| (self.target_template[i] as usize, self.target_shift[i]))
    }
}

#[derive(Clone)]
pub struct Overlay {
    pub isomorphic: bool,
    pub rmsd: f64,
    pub nmatched: usize,
    pub r: M3,
    pub t: V3,
    pub assignment: Assignment,
    pub n_seeds_tried: usize,
    pub forward: bool,
    pub inverted: bool,
    pub anchor: usize,
    // The rotation at which the atom correspondences were chosen. A refit after isomorphism
    // resolution moves r but keeps the correspondences, so place_shell needs this rotation.
    pub map_r: M3,
}
