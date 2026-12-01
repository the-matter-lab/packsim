use crate::lattice::{self, Lattice};
use crate::linalg::V3;
use std::collections::{BTreeSet, HashMap, HashSet};

/// A bond (i, j, z) from row i to the image of row j shifted by lattice offset z.
pub type Bond = (usize, usize, [i64; 3]);

/// During bond inference, reject sites closer than this many ångströms modulo the lattice.
/// The cutoff lies far below the shortest bond lengths, which are about 0.7 A.
pub const COINCIDENT_TOL: f64 = 0.01;

const SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Pyykko's (2015) single-bond covalent radii in ångströms, ordered by atomic number.
/// The table follows critic2 (param.F90, atmcov0).
const RADII: [f64; 118] = [
    0.32, 0.46, 1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67, 1.55, 1.39, 1.26, 1.16, 1.11, 1.03,
    0.99, 0.96, 1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12, 1.18, 1.24, 1.21,
    1.21, 1.16, 1.14, 1.17, 2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28, 1.36,
    1.42, 1.40, 1.40, 1.36, 1.33, 1.31, 2.32, 1.96, 1.80, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68, 1.69,
    1.68, 1.67, 1.66, 1.65, 1.64, 1.70, 1.62, 1.52, 1.46, 1.37, 1.31, 1.29, 1.22, 1.23, 1.24, 1.33,
    1.44, 1.44, 1.51, 1.45, 1.47, 1.42, 2.23, 2.01, 1.86, 1.75, 1.69, 1.70, 1.71, 1.72, 1.66, 1.66,
    1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21, 1.22,
    1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];

pub(crate) fn atomic_number(element: &str) -> Option<usize> {
    if element == "D" {
        return Some(1);
    }
    SYMBOLS.iter().position(|&s| s == element).map(|i| i + 1)
}

/// Use critic2's non-metal list (param@proc.f90, ismetal). All other elements use the metal rule.
fn is_metal(z: usize) -> bool {
    !matches!(z, 1 | 2 | 5..=10 | 14..=18 | 33..=36 | 52..=54 | 85 | 86 | 118)
}

/// Wrap sites for bond inference, preserving their row indices for the bond search.
/// Reject any pair closer than COINCIDENT_TOL modulo the lattice, even across elements.
/// The Cartesian distance criterion is independent of the choice of origin. The error names
/// the caller's row of each site, `rows[i]` for site i.
pub fn wrap_sites(
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
    rows: &[usize],
) -> Result<Vec<V3>, String> {
    let (l, linv) = (&lattice.l, &lattice.linv);
    let sites = lattice::wrap_into_cell(frac);

    // Along each axis, use bins at least COINCIDENT_TOL thick or a single bin for the whole
    // axis. A close pair can only occupy the same bin or periodic neighbours.
    let bins: [i64; 3] = std::array::from_fn(|k| {
        let width = COINCIDENT_TOL * linv.row(k).norm();
        ((1.0 / width).floor() as i64).clamp(1, 1024)
    });
    let bin_of = |p: &V3| -> [i64; 3] {
        std::array::from_fn(|k| ((p[k] * bins[k] as f64).floor() as i64).clamp(0, bins[k] - 1))
    };
    let rounds = lattice.rounds_within(COINCIDENT_TOL);
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (i, site) in sites.iter().enumerate() {
        let home = bin_of(site);
        let mut neighbours = BTreeSet::new();
        for d in 0..27i64 {
            let step = [d / 9 - 1, (d / 3) % 3 - 1, d % 3 - 1];
            neighbours.insert(std::array::from_fn::<i64, 3, _>(|k| {
                (home[k] + step[k]).rem_euclid(bins[k])
            }));
        }
        for key in neighbours {
            for &j in grid.get(&key).into_iter().flatten() {
                let diff = site - sites[j];
                let close = if rounds {
                    (l * (diff - diff.map(|x| x.round()))).norm() < COINCIDENT_TOL
                } else {
                    lattice.points_within(&(l * diff), COINCIDENT_TOL, |_, d| d < COINCIDENT_TOL)
                };
                if close {
                    let kind = if elements[i] == elements[j] {
                        "the same element"
                    } else {
                        "different elements"
                    };
                    return Err(format!(
                        "coincident sites with {kind} (rows {} and {})",
                        rows[j], rows[i]
                    ));
                }
            }
        }
        grid.entry(home).or_default().push(i);
    }
    Ok(sites)
}

/// Use the default bond thresholds from critic2 (find_asterisms in crystalmod@env.f90 and
/// global.f90). Consider a pair if either atom lists the other within its reach. With at least
/// one non-metal, accept distances below BOND_FACTOR times the sum of the covalent radii.
/// Also accept a pair if either metal has a listed neighbour and the pair distance is less
/// than that metal's nearest distance plus BOND_DELTA. For two metals, require a neighbour
/// in both lists.
pub const BOND_FACTOR: f64 = 1.25;
pub const BOND_DELTA: f64 = 0.2;

pub fn perceive_bonds(
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
) -> Result<Vec<Bond>, String> {
    let (l, linv) = (&lattice.l, &lattice.linv);
    let mut radius = Vec::with_capacity(elements.len());
    let mut metal = Vec::with_capacity(elements.len());
    for element in elements {
        let z = atomic_number(element).ok_or(format!("unknown element symbol {element}"))?;
        radius.push(RADII[z - 1]);
        metal.push(is_metal(z));
    }
    let r_max = radius.iter().fold(0.0f64, |a, &b| a.max(b));
    // Critic2 chooses each nearest neighbour from a bounded list. A metal whose list is
    // empty has no nearest neighbour there.
    let reach: Vec<f64> = radius
        .iter()
        .map(|r| (2.0 * (r + r_max)).max(2.0 * r_max * BOND_FACTOR + BOND_DELTA))
        .collect();
    let search = if metal.iter().any(|&m| m) {
        reach.iter().fold(0.0f64, |a, &b| a.max(b))
    } else {
        2.0 * r_max * BOND_FACTOR
    };

    let cart: Vec<V3> = frac.iter().map(|f| l * f).collect();
    let mut pairs = Vec::new();
    let mut nearest = vec![f64::INFINITY; cart.len()];
    for z in lattice::image_grid(linv, search)? {
        let offset = lattice::shift(l, z);
        for i in 0..cart.len() {
            for j in 0..cart.len() {
                let keep = i < j || (i == j && z > [0, 0, 0]);
                if !keep {
                    continue;
                }
                let d = (cart[i] - cart[j] - offset).norm();
                if d > search {
                    continue;
                }
                if d <= reach[i] {
                    nearest[i] = nearest[i].min(d);
                }
                if d <= reach[j] {
                    nearest[j] = nearest[j].min(d);
                }
                pairs.push((i, j, z, d));
            }
        }
    }
    let bonds = pairs
        .into_iter()
        .filter(|&(i, j, _, d)| {
            if d > reach[i] && d > reach[j] {
                return false;
            }
            let close = d < BOND_FACTOR * (radius[i] + radius[j]);
            let near_i = metal[i] && nearest[i].is_finite() && d < nearest[i] + BOND_DELTA;
            let near_j = metal[j] && nearest[j].is_finite() && d < nearest[j] + BOND_DELTA;
            match (metal[i], metal[j]) {
                (false, false) => close,
                (true, true) => {
                    nearest[i].is_finite() && nearest[j].is_finite() && (near_i || near_j)
                }
                _ => close || near_i || near_j,
            }
        })
        .map(|(i, j, z, _)| (i, j, z))
        .collect();
    Ok(bonds)
}

/// Return each supplied bond (i, j, z) with the lower row first, negating z to keep its image,
/// and drop repeats. A bond from a row to its own image is kept, and makes the component a
/// periodic network, which lattice_components reports. The error names the caller's row,
/// `rows[i]` for atom i, of a bond from a row to itself.
pub fn supplied_bonds(listed: &[Bond], rows: &[usize]) -> Result<Vec<Bond>, String> {
    let mut seen = HashSet::new();
    let mut bonds = Vec::new();
    for &(i, j, z) in listed {
        if i == j && z == [0; 3] {
            return Err(format!("a bond from row {} to itself", rows[i]));
        }
        let bond = if i <= j {
            (i, j, z)
        } else {
            (j, i, lattice::neg3(z))
        };
        if seen.insert(bond) {
            bonds.push(bond);
        }
    }
    Ok(bonds)
}

/// Assign a nearest periodic image of b to each pair (a, b) with a < b, on coordinates wrapped
/// into the cell, and return one bond per distinct pair.
///
/// Several images can fall within the tie margin set by IMAGE_TIE_REL, as when b lies half a cell
/// from a. If bonds with unique nearest images already connect a and b, prefer the tied image
/// that closes the cycle. If none agrees, keep the first candidate. The cycle then makes the
/// component a periodic network, which lattice_components reports. Without such a path, the
/// choice is arbitrary but fixed: written(a, b, z) gives the offset of image z for the rows as
/// the caller gave them, and the tie goes to the smallest offset in lattice steps, then to the
/// first in lexicographic order of whichever of it and its negation comes later. The rule
/// prefers the atoms as written when they are one of the tied images, and does not depend on row
/// order, as the negation never ties with an offset, but it depends on the cell and on the
/// coordinates as written.
pub fn cif_bonds(
    pairs: &[(usize, usize)],
    frac: &[V3],
    lattice: &Lattice,
    written: impl Fn(usize, usize, [i64; 3]) -> [i64; 3],
) -> Vec<Bond> {
    let mut seen = HashSet::new();
    let listed: Vec<(usize, usize)> = pairs
        .iter()
        .filter(|&&(i, j)| i != j)
        .map(|&(i, j)| (i.min(j), i.max(j)))
        .filter(|&pair| seen.insert(pair))
        .collect();
    let images: Vec<Vec<([i64; 3], f64)>> = listed
        .iter()
        .map(|&(a, b)| lattice.nearest(&(lattice.l * (frac[a] - frac[b]))))
        .collect();

    // Place atoms relative to a common root along bonds with unique nearest images. These
    // placements give the offset a tied bond needs to close a cycle.
    let mut adjacency: Vec<Vec<(usize, [i64; 3])>> = vec![Vec::new(); frac.len()];
    for (&(a, b), near) in listed.iter().zip(&images) {
        if let [(z, _)] = near[..] {
            adjacency[a].push((b, z));
            adjacency[b].push((a, lattice::neg3(z)));
        }
    }
    let mut place: Vec<Option<(usize, [i64; 3])>> = vec![None; frac.len()];
    for root in 0..frac.len() {
        if place[root].is_some() {
            continue;
        }
        place[root] = Some((root, [0; 3]));
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            let (_, base) = place[i].expect("placed before it is pushed");
            for &(j, z) in &adjacency[i] {
                if place[j].is_none() {
                    place[j] = Some((root, lattice::add3(base, z)));
                    stack.push(j);
                }
            }
        }
    }
    let mut bonds = Vec::with_capacity(listed.len());
    for (&(a, b), near) in listed.iter().zip(&images) {
        if near.len() == 1 {
            bonds.push((a, b, near[0].0));
            continue;
        }
        let ((root_a, at_a), (root_b, at_b)) =
            (place[a].expect("placed"), place[b].expect("placed"));
        let z = if root_a == root_b {
            let wanted = lattice::sub3(at_b, at_a);
            near.iter()
                .find(|(z, _)| *z == wanted)
                .unwrap_or(&near[0])
                .0
        } else {
            let key = |z: &[i64; 3]| {
                let w = written(a, b, *z);
                (
                    w.iter().map(|x| x.abs()).sum::<i64>(),
                    w.max(lattice::neg3(w)),
                )
            };
            near.iter()
                .map(|(z, _)| *z)
                .min_by_key(key)
                .expect("a pair has a nearest image")
        };
        bonds.push((a, b, z));
    }
    bonds
}
