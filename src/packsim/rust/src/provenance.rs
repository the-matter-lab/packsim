//! A canonical atom names a row and lattice offset in the caller's crystal. In a supercell, a
//! pure translation also permutes the rows. Storing that permutation lets overlays recover atom
//! identities with integer arithmetic.

use std::sync::OnceLock;

use crate::lattice::{self, Lattice};
use crate::linalg::{M3, V3};

/// A pure translation class / index of the caller's cell, the kept atom it moves each kept atom
/// onto, and the whole cells that put it there.
pub(crate) type Coset = ([i64; 3], Vec<usize>, Vec<[i64; 3]>);

/// How far in Å an attributed row may lie from the atom it names. Copies that a pure translation
/// relates are merged within TRANSLATION_TOL (0.01 Å) of each other, so a row of a merged copy
/// lies near that much off; a wrong row is at least a bond length away.
pub const ATTRIBUTION_TOL: f64 = 0.25;

pub struct InputMolecule {
    pub rows: Vec<usize>,
    /// The whole cells of the caller's lattice that move each row onto its atom of the molecule,
    /// which keep the molecule whole and put the first row where its fractions wrap into [0, 1).
    pub cells: Vec<[i64; 3]>,
    /// Each atom as the kept atom it is (an index into Provenance::wrapped) and its whole cells
    /// from that wrapped position, zero for the first.
    pub(crate) kept: Vec<(usize, [i64; 3])>,
    pub bonds: Vec<[usize; 2]>,
    /// The template that the molecule repeats, and the canonical lattice vector that moves the
    /// template onto it.
    pub template: usize,
    pub shift: [i64; 3],
}

pub struct Provenance {
    /// For each canonical atom, the kept atom it came from and the whole canonical cells that
    /// wrapping removed: m (y + h) + start is the kept atom's wrapped position, where y is the
    /// canonical position and m and start are those of canonical_crystal.
    pub(crate) source: Vec<(usize, [i64; 3])>,
    /// The canonical atoms of each template and their canonical lattice vectors, in its order.
    pub(crate) template_atoms: Vec<Vec<(usize, [i64; 3])>>,
    /// index * m, an integer matrix that takes canonical lattice vectors to the caller's
    /// fractions times index, where index is the number of copies of each molecule in the
    /// caller's cell.
    pub(crate) scaled: [[i64; 3]; 3],
    pub(crate) index: i64,
    /// The caller's fractions of the pure translation from one copy of a molecule to each of the
    /// others, from their centroids, for a canonical cell that merged copies.
    pub(crate) coset_deltas: Vec<V3>,
    /// For each pure translation k / index of the caller's cell other than zero: the kept atom
    /// that it moves each kept atom onto, and the whole cells that put it there:
    /// `wrapped[a]` + k / index = `wrapped[image[a]]` + `cells[a]`, within the translation tolerance.
    pub(crate) cosets: OnceLock<Result<Vec<Coset>, String>>,
    /// The caller's row of each kept atom, and the whole cells that wrapping moved it by:
    /// the caller's fractions are `wrapped[a]` + `moved[a]`.
    pub(crate) rows: Vec<usize>,
    pub(crate) moved: Vec<[i64; 3]>,
    pub(crate) wrapped: Vec<V3>,
    pub(crate) elements: Vec<String>,
    pub(crate) input_l: M3,
    pub molecules: Vec<InputMolecule>,
    pub(crate) place_of_row: Vec<Option<(usize, usize)>>,
}

fn times(m: &[[i64; 3]; 3], v: [i64; 3]) -> [i64; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

fn as_v3(z: [i64; 3]) -> V3 {
    V3::new(z[0] as f64, z[1] as f64, z[2] as f64)
}

impl Provenance {
    fn cosets(&self) -> Result<&[Coset], String> {
        self.cosets
            .get_or_init(|| self.build_cosets())
            .as_deref()
            .map_err(Clone::clone)
    }

    fn build_cosets(&self) -> Result<Vec<Coset>, String> {
        if self.coset_deltas.is_empty() {
            return Ok(Vec::new());
        }
        let lattice = Lattice::new(&self.input_l)?;
        let maps = lattice::translation_images(
            &self.coset_deltas,
            &self.wrapped,
            &self.elements,
            &lattice,
        )
        .ok_or("a pure translation of the cell no longer maps its atoms one to one")?;
        let mut cosets: Vec<Coset> = Vec::with_capacity(maps.len());
        for (delta, (image, cells)) in self.coset_deltas.iter().zip(maps) {
            let times = delta * self.index as f64;
            let nearest = times.map(|x| x.round());
            if (times - nearest).abs().max() > 0.05 {
                return Err("a pure translation of the cell is not a whole fraction of it".into());
            }
            let class: [i64; 3] =
                std::array::from_fn(|k| (nearest[k] as i64).rem_euclid(self.index));
            // delta is class / index plus whole cells and a small error. The map puts each atom a
            // at wrapped[a] + delta = wrapped[image[a]] + w[a], so class / index takes it to
            // wrapped[image[a]] + w[a] - whole.
            let whole = (delta - as_v3(class) / self.index as f64).map(|x| x.round());
            let whole = [whole[0] as i64, whole[1] as i64, whole[2] as i64];
            let cells: Vec<[i64; 3]> = cells.iter().map(|&w| lattice::sub3(w, whole)).collect();
            if class == [0, 0, 0] || cosets.iter().any(|(k, _, _)| *k == class) {
                return Err("two copies of a molecule share a pure translation".into());
            }
            cosets.push((class, image, cells));
        }
        Ok(cosets)
    }

    /// The caller's row and cells of each atom of template t moved by the canonical lattice
    /// vector shift, in the template's order, with each atom's position in the caller's
    /// fractions. Fail if a pure translation that the shift implies is not one of the cell's.
    pub fn attribute(
        &self,
        t: usize,
        shift: [i64; 3],
    ) -> Result<Vec<(usize, [i64; 3], V3)>, String> {
        let atoms = self
            .template_atoms
            .get(t)
            .ok_or("template is out of range")?;
        atoms
            .iter()
            .map(|&(a, offset)| {
                let (kept, removed) = self.source[a];
                let scaled = times(&self.scaled, lattice::sub3(lattice::add3(offset, shift), removed));
                let whole: [i64; 3] = std::array::from_fn(|k| scaled[k].div_euclid(self.index));
                let class: [i64; 3] = std::array::from_fn(|k| scaled[k].rem_euclid(self.index));
                let (atom, moved) = if class == [0, 0, 0] {
                    (kept, whole)
                } else {
                    let (_, image, cells) = self
                        .cosets()?
                        .iter()
                        .find(|(k, _, _)| *k == class)
                        .ok_or("a lattice vector of the canonical cell is not a translation of the caller's")?;
                    (image[kept], lattice::add3(whole, cells[kept]))
                };
                let cells = lattice::sub3(moved, self.moved[atom]);
                let position = self.wrapped[atom] + as_v3(moved);
                Ok((self.rows[atom], cells, position))
            })
            .collect()
    }

    /// Check that each attributed row lies where the kernel puts its atom: points are the atoms'
    /// positions in the caller's Cartesian frame.
    pub fn check(&self, attributed: &[(usize, [i64; 3], V3)], points: &[V3]) -> Result<(), String> {
        debug_assert_eq!(
            attributed.len(),
            points.len(),
            "an attribution has one row per atom"
        );
        for (&(row, _, position), x) in attributed.iter().zip(points) {
            let off = (self.input_l * position - x).norm();
            if !off.is_finite() || off > ATTRIBUTION_TOL {
                return Err(format!(
                    "row {row} lies {off:.3e} A from the atom that it is attributed to"
                ));
            }
        }
        Ok(())
    }

    /// The caller's Cartesian coordinates of molecule i, placed as the kernel placed molecules
    /// before the canonical cell: its first row wrapped into the cell, and the others beside it
    /// through their bonds.
    pub fn molecule_coords(&self, i: usize) -> Vec<V3> {
        self.molecules[i]
            .kept
            .iter()
            .map(|&(a, z)| self.input_l * (self.wrapped[a] + as_v3(z)))
            .collect()
    }

    pub fn molecule_elements(&self, i: usize) -> Vec<String> {
        self.molecules[i]
            .kept
            .iter()
            .map(|&(a, _)| self.elements[a].clone())
            .collect()
    }

    pub fn place_of(&self, row: usize) -> Option<(usize, usize)> {
        self.place_of_row.get(row).copied().flatten()
    }
}
