//! Represent each molecule in the periodic tiling by its template and integer lattice shift.
//! Fractional rounding locates a starting image. Distance searches check nearby images in
//! Cartesian coordinates, with bounds that depend on the search.

use crate::bonds::Bond;
use crate::linalg::{M3, V3};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The largest site displacement, in ångströms, of an operation of the crystal (a lattice
/// translation, or a rotation that rotation_anchors checks) between molecules. Exact translates
/// in CIF files differ by coordinate rounding (below 1e-4 A on the paper's data), while
/// near-translates from 0.01 to 0.1 A are distinct molecules, as in deformed crystals, and must
/// keep their own anchors.
pub const TRANSLATION_TOL: f64 = 0.01;
/// For a CIF bond with shortest image length d, treat lengths up to this fraction of
/// (1 A + d) above d as tied. The margin allows for floating-point rounding.
pub const IMAGE_TIE_REL: f64 = 1e-9;
/// The longest cell edge in ångströms, which Python's reader also applies. Coordinates in a larger
/// cell lose so many digits that a crystal compared with itself no longer gives zero: 5e-5 A for
/// 1e12 A edges and 7 A for 1e20 A edges. Without a bound, a cell of edges 1e160 A made squared
/// distances overflow.
pub const MAX_CELL_LENGTH: f64 = 1e6;

/// The longest lattice vector: MAX_CELL_LENGTH with a margin for the rounding of a cell matrix
/// built from edges of MAX_CELL_LENGTH, such as the 60 degree cell whose vector comes to
/// 1000000.0000000001 A.
pub const MAX_VECTOR_LENGTH: f64 = MAX_CELL_LENGTH * (1.0 + 1e-12);

/// At 1e6 cells, float64 still resolves 1.2e-10 of a cell. This leaves room for sheared
/// bases with coordinates up to 2e5 cells. At 1e15 cells, rounding can erase a 1 Å bond.
pub const MAX_FRACTIONAL: f64 = 1e6;

/// For an image displacement of length at most radius, |dz_k| <= radius * ||row k of linv||.
#[must_use]
pub fn image_ranges(linv: &M3, radius: f64) -> [i64; 3] {
    std::array::from_fn(|k| (radius * linv.row(k).norm()).ceil() as i64)
}

/// The most lattice offsets that image_grid enumerates. A search over more, as in a very oblique
/// cell, returns an error instead of running for hours. The limit is far above the grids that
/// the paper's inputs need at its settings.
pub const MAX_IMAGE_GRID: f64 = (1u64 << 24) as f64;

/// Enumerate the offsets of image_ranges(linv, radius), the last axis fastest, and again for each
/// clone of the iterator. Store none of them: concurrent searches would otherwise hold one grid
/// each, which can exhaust memory in a cell that a serial search handles. Return an error if
/// they would be more than MAX_IMAGE_GRID.
pub fn image_grid(
    linv: &M3,
    radius: f64,
) -> Result<impl Iterator<Item = [i64; 3]> + Clone, String> {
    let ranges = image_ranges(linv, radius);
    let count: f64 = ranges.iter().map(|&r| 2.0 * r as f64 + 1.0).product();
    if count > MAX_IMAGE_GRID {
        // Every basis of the lattice lists at least (1 + 2 radius / V^(1/3))^3 offsets for the
        // cell volume V, by the inequalities of Hadamard and of the arithmetic and geometric
        // means. Above the limit, reducing the cell cannot help.
        let fewest = (1.0 + 2.0 * radius * linv.determinant().abs().cbrt()).powi(3);
        let advice = if fewest > MAX_IMAGE_GRID {
            "the search radius is too large for the volume of the cell, as when a molecule spans \
             many cells"
        } else {
            "if the cell is oblique, reduce it first"
        };
        return Err(format!(
            "the image search is too large: the lattice offsets within {radius:.3} A of this \
             cell would be {count:.3e}, more than {MAX_IMAGE_GRID}; {advice}"
        ));
    }
    let [rx, ry, rz] = ranges;
    Ok((-rx..=rx)
        .flat_map(move |x| (-ry..=ry).flat_map(move |y| (-rz..=rz).map(move |z| [x, y, z]))))
}

#[must_use]
pub fn shift(l: &M3, z: [i64; 3]) -> V3 {
    l * V3::new(z[0] as f64, z[1] as f64, z[2] as f64)
}

#[must_use]
pub fn add3(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[must_use]
pub fn sub3(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[must_use]
pub fn neg3(z: [i64; 3]) -> [i64; 3] {
    [-z[0], -z[1], -z[2]]
}

/// A lattice with an LLL-reduced basis for Fincke-Pohst enumeration.
///
/// Fractional rounding finds the nearest point in an orthogonal cell and can miss it in a
/// skewed cell. Fincke-Pohst enumeration uses the triangular factor of the basis to find all
/// lattice points within a radius. The short, nearly orthogonal vectors of a reduced basis
/// help prune the search while preserving the lattice points it can find.
pub struct Lattice {
    pub l: M3,
    pub linv: M3,
    u: [[i64; 3]; 3], // Column k of the reduced basis is l times u[k].
    binv: M3,         // Converts Cartesian points to reduced coordinates.
    r: M3,            // Upper triangular factor from QR.
}

impl Lattice {
    pub fn new(l: &M3) -> Result<Lattice, String> {
        let linv = l.try_inverse().ok_or("lattice matrix is singular")?;
        let u = lll_offsets(l)?;
        let basis = M3::from_columns(&[shift(l, u[0]), shift(l, u[1]), shift(l, u[2])]);
        let binv = basis.try_inverse().ok_or("lattice matrix is singular")?;
        let r = basis.qr().r();
        Ok(Lattice {
            l: *l,
            linv,
            u,
            binv,
            r,
        })
    }

    /// Return true if tol is less than half the spacing between planes of constant fractional
    /// coordinate along each axis. Then any image within tol is the one found by rounding.
    #[must_use]
    pub fn rounds_within(&self, tol: f64) -> bool {
        (0..3).all(|k| tol * self.linv.row(k).norm() < 0.5)
    }

    /// Pass each offset z and distance d = |x - l z| to visit when d is at most radius.
    /// Visit order is unspecified. Return true if the callback stops the search.
    pub fn points_within(
        &self,
        x: &V3,
        radius: f64,
        mut visit: impl FnMut([i64; 3], f64) -> bool,
    ) -> bool {
        assert!(
            radius.is_finite() && x.iter().all(|v| v.is_finite()),
            "finite search"
        );

        // Pad the enumeration bounds to allow for rounding near the radius. Use the
        // Cartesian distance and the original radius for the final check.
        let reach2 = (radius * (1.0 + 1e-9) + 1e-12).powi(2);
        let (y, r) = (self.binv * x, &self.r);
        let span = |c: f64, rem2: f64, rii: f64| {
            let w = rem2.sqrt() / rii.abs();
            ((c - w).ceil() as i64, (c + w).floor() as i64)
        };
        let (lo2, hi2) = span(y[2], reach2, r[(2, 2)]);
        for k2 in lo2..=hi2 {
            let e2 = y[2] - k2 as f64;
            let rem1 = reach2 - (r[(2, 2)] * e2).powi(2);
            if rem1 < 0.0 {
                continue;
            }
            let (lo1, hi1) = span(y[1] + r[(1, 2)] / r[(1, 1)] * e2, rem1, r[(1, 1)]);
            for k1 in lo1..=hi1 {
                let e1 = y[1] - k1 as f64;
                let rem0 = rem1 - (r[(1, 1)] * e1 + r[(1, 2)] * e2).powi(2);
                if rem0 < 0.0 {
                    continue;
                }
                let c0 = y[0] + (r[(0, 1)] * e1 + r[(0, 2)] * e2) / r[(0, 0)];
                let (lo0, hi0) = span(c0, rem0, r[(0, 0)]);
                for k0 in lo0..=hi0 {
                    let z = std::array::from_fn(|a| {
                        k0 * self.u[0][a] + k1 * self.u[1][a] + k2 * self.u[2][a]
                    });
                    let d = (x - shift(&self.l, z)).norm();
                    if d <= radius && visit(z, d) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Return lattice offsets z with distances |x - l z| at most d + IMAGE_TIE_REL * (1 + d),
    /// where d is the smallest distance.
    pub fn nearest(&self, x: &V3) -> Vec<([i64; 3], f64)> {
        let k = (self.binv * x).map(|v| v.round() as i64);
        let rounded: [i64; 3] = std::array::from_fn(|a| (0..3).map(|b| k[b] * self.u[b][a]).sum());
        let bound = (x - shift(&self.l, rounded)).norm();
        let mut found = Vec::new();
        self.points_within(x, bound * (1.0 + IMAGE_TIE_REL) + IMAGE_TIE_REL, |z, d| {
            found.push((z, d));
            false
        });
        let best = found.iter().map(|f| f.1).fold(f64::INFINITY, f64::min);
        found.retain(|f| f.1 <= best + IMAGE_TIE_REL * (1.0 + best));
        assert!(
            !found.is_empty(),
            "the search includes the rounded lattice point"
        );
        found
    }
}

/// Express an LLL-reduced basis in the original basis as integer offsets `u[k]`. The reduction
/// uses delta = 0.99 and returns an error if it cannot finish within its numeric or step limits.
pub(crate) fn lll_offsets(l: &M3) -> Result<[[i64; 3]; 3], String> {
    let degenerate = || "the cell is too degenerate to reduce its basis".to_string();
    let gram_schmidt = |u: &[[i64; 3]; 3]| {
        let b = u.map(|z| shift(l, z));
        let mut star = b;
        let mut mu = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..i {
                mu[i][j] = b[i].dot(&star[j]) / star[j].norm_squared();
                star[i] -= mu[i][j] * star[j];
            }
        }
        (star, mu)
    };
    let mut u: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let mut k = 1;
    for _ in 0..10_000 {
        if k == 3 {
            return Ok(u);
        }
        for j in (0..k).rev() {
            let q = gram_schmidt(&u).1[k][j].round();
            if !q.is_finite() || q.abs() >= 1e15 {
                return Err(degenerate());
            }
            let basis = u[j];
            for (entry, coefficient) in u[k].iter_mut().zip(basis) {
                let step = (q as i64).checked_mul(coefficient).ok_or_else(degenerate)?;
                *entry = entry.checked_sub(step).ok_or_else(degenerate)?;
            }
        }
        let (star, mu) = gram_schmidt(&u);
        if star[k].norm_squared() >= (0.99 - mu[k][k - 1].powi(2)) * star[k - 1].norm_squared() {
            k += 1;
        } else {
            u.swap(k, k - 1);
            k = (k - 1).max(1);
        }
    }
    Err(degenerate())
}

#[must_use]
pub fn wrap_into_cell(frac: &[V3]) -> Vec<V3> {
    frac.iter()
        .map(|point| point.map(|x| x.rem_euclid(1.0)))
        .collect()
}

/// Atom indices and their lattice offsets within a bonded component.
pub type Component = (Vec<usize>, Vec<[i64; 3]>);

/// Destination row and lattice offset for each source row under a translation.
pub type SiteMap = (Vec<usize>, Vec<[i64; 3]>);

/// Return each component's atom indices and image offsets. If two paths place an atom
/// in different images, the component is an infinite periodic network and has no finite
/// molecular shell. The error names the caller's row of an atom, `rows[i]` for atom i.
pub fn lattice_components(
    n: usize,
    bonds: &[Bond],
    rows: &[usize],
) -> Result<Vec<Component>, String> {
    let mut adjacency: Vec<Vec<(usize, [i64; 3])>> = vec![Vec::new(); n];
    for &(i, j, z) in bonds {
        adjacency[i].push((j, z));
        adjacency[j].push((i, neg3(z)));
    }
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    for root in 0..n {
        if visited[root] {
            continue;
        }
        let mut offsets: HashMap<usize, [i64; 3]> = HashMap::new();
        offsets.insert(root, [0, 0, 0]);
        let mut stack = vec![root];
        let mut members = Vec::new();
        while let Some(i) = stack.pop() {
            if visited[i] {
                continue;
            }
            visited[i] = true;
            members.push(i);
            let base = offsets[&i];
            for &(j, z) in &adjacency[i] {
                let expected = add3(base, z);
                match offsets.get(&j) {
                    None => {
                        offsets.insert(j, expected);
                        stack.push(j);
                    }
                    Some(&found) if found != expected => {
                        return Err(format!(
                            "periodic bond network containing atom {}",
                            rows[root]
                        ));
                    }
                    _ => {}
                }
            }
        }
        members.sort_unstable();
        let member_offsets = members.iter().map(|i| offsets[i]).collect();
        components.push((members, member_offsets));
    }
    Ok(components)
}

fn canonical_bond(i: usize, j: usize, z: [i64; 3]) -> Bond {
    if i <= j { (i, j, z) } else { (j, i, neg3(z)) }
}

/// Map sites under the fractional translation delta. For each site a, require exactly one
/// image `frac[b]` + w_a of a same-element site b within TRANSLATION_TOL of `frac[a]` + delta.
///
/// Return the site map and lattice offsets only if every site has one such image and each
/// target row is used once. Rejecting ambiguous matches avoids choosing by row order.
fn translation_map(
    delta: &V3,
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
    bins: &SiteBins<'_>,
) -> Option<SiteMap> {
    operation_map(&M3::identity(), delta, frac, elements, lattice, bins)
}

/// Map sites under the fractional operation x -> w x + delta, with w an integer matrix that
/// keeps the lattice, as translation_map does for w = I.
fn operation_map(
    w: &M3,
    delta: &V3,
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
    bins: &SiteBins<'_>,
) -> Option<SiteMap> {
    let l = &lattice.l;
    let rounds = lattice.rounds_within(TRANSLATION_TOL);
    let n = frac.len();
    let mut image = vec![usize::MAX; n];
    let mut wraps = vec![[0i64; 3]; n];
    let mut taken = vec![false; n];
    let mut near = Vec::new();
    for a in 0..n {
        let shifted = w * frac[a] + delta;
        let mut hit: Option<(usize, [i64; 3])> = None;
        let mut ambiguous = false;
        bins.near(&elements[a], &shifted, &mut near);
        for &b in &near {
            let diff = shifted - frac[b];
            if rounds {
                let z = diff.map(|x| x.round());
                if (l * (diff - z)).norm() <= TRANSLATION_TOL {
                    ambiguous |= hit.is_some();
                    hit = Some((b, [z[0] as i64, z[1] as i64, z[2] as i64]));
                }
            } else {
                lattice.points_within(&(l * diff), TRANSLATION_TOL, |z, _| {
                    ambiguous |= hit.is_some();
                    hit = Some((b, z));
                    ambiguous
                });
            }
            if ambiguous {
                return None;
            }
        }
        let (b, w) = hit?;
        if taken[b] {
            return None;
        }
        taken[b] = true;
        image[a] = b;
        wraps[a] = w;
    }
    Some((image, wraps))
}

#[must_use]
/// Returns None if any translation fails to map the sites bijectively.
pub fn translation_images(
    deltas: &[V3],
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
) -> Option<Vec<SiteMap>> {
    let bins = SiteBins::new(frac, elements, &lattice.linv, TRANSLATION_TOL);
    deltas
        .iter()
        .map(|delta| translation_map(delta, frac, elements, lattice, &bins))
        .collect()
}

const MAX_BINS: i64 = 24;

/// Every site within tol lies in the query's fine bin or a periodic neighbour because
/// each bin spans at least tol along its axis or covers the whole cell. Coarse bins bound
/// storage. The fine-bin filter preserves the candidate set and row order used to resolve ties.
struct SiteBins<'a> {
    fine: [i64; 3],  // Fine bins per axis, from 1 to 1024.
    group: [i64; 3], // Fine bins per coarse bin.
    coarse: [i64; 3],
    elements: &'a [String],
    start: Vec<usize>, // The rows of coarse bin c are rows[start[c]..start[c + 1]].
    rows: Vec<usize>,
    row_bins: Vec<[i64; 3]>, // The fine bin of each entry of rows.
}

impl<'a> SiteBins<'a> {
    fn new(frac: &[V3], elements: &'a [String], linv: &M3, tol: f64) -> SiteBins<'a> {
        assert!(
            tol.is_finite() && tol > 0.0 && frac.len() == elements.len(),
            "valid site bins"
        );
        // Widen the bins slightly so that rounding cannot leave a bin just thinner than tol when
        // 1/(tol*|row|) is close to a whole number.
        let width = tol * (1.0 + 1e-9);
        let fine: [i64; 3] = std::array::from_fn(|k| {
            ((1.0 / (width * linv.row(k).norm())).floor() as i64).clamp(1, 1024)
        });
        // Coarse bin b holds fine bins b * group to (b + 1) * group - 1, and the last may hold
        // fewer. Adjacent fine bins, including fine - 1 and 0, then lie in the same or in
        // periodically adjacent coarse bins.
        let group: [i64; 3] = std::array::from_fn(|k| (fine[k] + MAX_BINS - 1) / MAX_BINS);
        let coarse: [i64; 3] = std::array::from_fn(|k| (fine[k] + group[k] - 1) / group[k]);
        let site_bins: Vec<[i64; 3]> = frac.iter().map(|p| Self::bin(&fine, p)).collect();
        let home: Vec<usize> = site_bins
            .iter()
            .map(|b| Self::index(&coarse, &std::array::from_fn(|k| b[k] / group[k])))
            .collect();
        let cells = (coarse[0] * coarse[1] * coarse[2]) as usize;
        let mut start = vec![0usize; cells + 1];
        for &c in &home {
            start[c + 1] += 1;
        }
        for c in 0..cells {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut rows = vec![0usize; frac.len()];
        let mut row_bins = vec![[0i64; 3]; frac.len()];
        for (i, &c) in home.iter().enumerate() {
            rows[fill[c]] = i;
            row_bins[fill[c]] = site_bins[i];
            fill[c] += 1;
        }
        SiteBins {
            fine,
            group,
            coarse,
            elements,
            start,
            rows,
            row_bins,
        }
    }

    fn bin(bins: &[i64; 3], p: &V3) -> [i64; 3] {
        std::array::from_fn(|k| {
            ((p[k].rem_euclid(1.0) * bins[k] as f64).floor() as i64).clamp(0, bins[k] - 1)
        })
    }

    fn index(bins: &[i64; 3], b: &[i64; 3]) -> usize {
        ((b[0] * bins[1] + b[1]) * bins[2] + b[2]) as usize
    }

    /// Fill out with the sites of the element in the fine bin of p and in its periodic
    /// neighbours, each once, in increasing row order.
    fn near(&self, element: &str, p: &V3, out: &mut Vec<usize>) {
        out.clear();
        let home = Self::bin(&self.fine, p);
        // An axis with fewer than three bins repeats a neighbour, so take each bin once.
        let axis = |k: usize| {
            let c = home[k] / self.group[k];
            let mut steps: Vec<i64> = (-1..=1)
                .map(|d| (c + d).rem_euclid(self.coarse[k]))
                .collect();
            steps.sort_unstable();
            steps.dedup();
            steps
        };
        let adjacent = |b: &[i64; 3]| {
            (0..3).all(|k| {
                let d = (b[k] - home[k]).rem_euclid(self.fine[k]);
                d <= 1 || d == self.fine[k] - 1
            })
        };
        let (xs, ys, zs) = (axis(0), axis(1), axis(2));
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let c = Self::index(&self.coarse, &[x, y, z]);
                    let range = self.start[c]..self.start[c + 1];
                    for (&i, b) in self.rows[range.clone()].iter().zip(&self.row_bins[range]) {
                        if adjacent(b) && self.elements[i] == element {
                            out.push(i);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
    }
}

/// The link translations and integer lattice generate every translation within a group.
pub struct TranslationGroups {
    pub anchors: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
    pub cliques: bool,
    pub translations: Vec<V3>,
}

/// Merge components only if every pair admits a translation in both directions that preserves
/// elements, components and periodic bonds. Rounding near TRANSLATION_TOL can make one direction
/// fail. Keep every anchor in an incomplete group and only the first in a complete group.
#[must_use]
pub fn translation_groups(
    components: &[Component],
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
    bonds: &[Bond],
) -> TranslationGroups {
    let l = &lattice.l;
    let keys: Vec<Vec<&String>> = components
        .iter()
        .map(|(idx, _)| {
            let mut names: Vec<&String> = idx.iter().map(|&i| &elements[i]).collect();
            names.sort();
            names
        })
        .collect();
    let centroids: Vec<V3> = components
        .iter()
        .map(|(idx, off)| {
            let mut total = V3::zeros();
            for (&i, z) in idx.iter().zip(off) {
                total += l * (frac[i] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64));
            }
            total / idx.len() as f64
        })
        .collect();
    let mut component_of = vec![usize::MAX; frac.len()];
    for (c, (idx, _)) in components.iter().enumerate() {
        for &i in idx {
            component_of[i] = c;
        }
    }
    let bond_set: HashSet<Bond> = bonds
        .iter()
        .map(|&(i, j, z)| canonical_bond(i, j, z))
        .collect();
    let bins = SiteBins::new(frac, elements, &lattice.linv, TRANSLATION_TOL);
    let maps_onto = |delta: &V3, from: usize, to: usize| {
        let Some((image, w)) = translation_map(delta, frac, elements, lattice, &bins) else {
            return false;
        };
        component_of[image[components[from].0[0]]] == to
            && bonds.iter().all(|&(i, j, z)| {
                let moved = sub3(add3(z, w[j]), w[i]);
                bond_set.contains(&canonical_bond(image[i], image[j], moved))
            })
    };
    let mut known: HashMap<(usize, usize), bool> = HashMap::new();
    let mut linked = |i: usize, j: usize| {
        *known.entry((i.min(j), i.max(j))).or_insert_with(|| {
            let delta = lattice.linv * (centroids[j] - centroids[i]);
            keys[i] == keys[j] && maps_onto(&delta, i, j) && maps_onto(&-delta, j, i)
        })
    };

    let mut translations: Vec<V3> = Vec::new();
    let mut parent: Vec<usize> = (0..components.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for i in 0..components.len() {
        for j in (i + 1)..components.len() {
            if keys[i] != keys[j] || find(&mut parent, i) == find(&mut parent, j) {
                continue;
            }
            if linked(i, j) {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                parent[b] = a;
                translations.push(lattice.linv * (centroids[j] - centroids[i]));
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..components.len() {
        groups.entry(find(&mut parent, i)).or_default().push(i);
    }
    let mut reps = Vec::new();
    let mut cliques = true;
    let mut listed = Vec::new();
    for (root, members) in groups {
        let clique = members
            .iter()
            .enumerate()
            .all(|(p, &i)| members[p + 1..].iter().all(|&j| linked(i, j)));
        if clique {
            reps.push(root);
        } else {
            cliques = false;
            reps.extend(members.iter().copied());
        }
        listed.push(members);
    }
    reps.sort_unstable();
    TranslationGroups {
        anchors: reps,
        groups: listed,
        cliques,
        translations,
    }
}

/// Call this only when every component is a translation anchor. Each trial
/// rotation and target centroid fixes a translation. Accept the operation only if it maps sites
/// bijectively and preserves periodic bonds. Keep a single anchor only when every pair in its
/// group passes in both directions. Return anchors in increasing order, using the least index
/// to represent a fully linked group.
#[must_use]
pub fn rotation_anchors(
    components: &[Component],
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
    bonds: &[Bond],
    rotations: &[M3],
) -> Vec<usize> {
    rotation_groups(components, frac, elements, lattice, bonds, rotations)
        .into_iter()
        .map(|g| g.members[0])
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperationError {
    /// The largest distance, in Å, from the image of a site to the site it is matched with.
    pub sites: f64,
    /// The Frobenius norm of Q^T Q - I for the operation's Cartesian linear part Q, which bounds
    /// the relative change of every length under it.
    pub metric: f64,
}

impl OperationError {
    /// A bound on how much a mean atom distance to an anchor's centroid, of about distance Å,
    /// changes from a shell to its image under the operation: each image atom and the image of
    /// the centroid lie within sites of real ones, and Q changes lengths by at most metric.
    #[must_use]
    pub fn distance_bound(&self, distance: f64) -> f64 {
        2.0 * self.sites + self.metric * distance
    }
}

/// A group of rotation_groups: members in increasing order, the first kept as the anchor, and
/// for each other member the errors of the verified operations that carry the first onto it.
#[derive(Clone, Debug)]
pub struct RotationGroup {
    pub members: Vec<usize>,
    pub errors: Vec<Vec<OperationError>>,
}

/// The groups of rotation_anchors in increasing order of their least member, which comes first
/// and is the kept anchor. A component that is not merged forms a group of one.
pub fn rotation_groups(
    components: &[Component],
    frac: &[V3],
    elements: &[String],
    lattice: &Lattice,
    bonds: &[Bond],
    rotations: &[M3],
) -> Vec<RotationGroup> {
    let n = components.len();
    let turns: Vec<(&M3, [[i64; 3]; 3])> = rotations
        .iter()
        .filter(|w| **w != M3::identity())
        .map(|w| {
            let wi: [[i64; 3]; 3] =
                std::array::from_fn(|r| std::array::from_fn(|k| w[(r, k)].round() as i64));
            assert!(
                (0..9).all(|k| w[(k / 3, k % 3)] == wi[k / 3][k % 3] as f64),
                "rotations are integer"
            );
            assert!(w.determinant().round() == 1.0, "rotations are proper");
            (w, wi)
        })
        .collect();
    let alone = |c: usize| RotationGroup {
        members: vec![c],
        errors: Vec::new(),
    };
    if n < 2 || turns.is_empty() {
        return (0..n).map(alone).collect();
    }
    let keys: Vec<Vec<&String>> = components
        .iter()
        .map(|(idx, _)| {
            let mut names: Vec<&String> = idx.iter().map(|&i| &elements[i]).collect();
            names.sort();
            names
        })
        .collect();
    let centroids: Vec<V3> = components
        .iter()
        .map(|(idx, off)| {
            let total: V3 = idx
                .iter()
                .zip(off)
                .map(|(&i, z)| frac[i] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64))
                .sum();
            total / idx.len() as f64
        })
        .collect();
    let mut component_of = vec![usize::MAX; frac.len()];
    for (c, (idx, _)) in components.iter().enumerate() {
        for &i in idx {
            component_of[i] = c;
        }
    }
    let bond_set: HashSet<Bond> = bonds
        .iter()
        .map(|&(i, j, z)| canonical_bond(i, j, z))
        .collect();
    let bins = SiteBins::new(frac, elements, &lattice.linv, TRANSLATION_TOL);
    let class_size = |c: usize| keys.iter().filter(|k| **k == keys[c]).count();
    let reference = (0..n)
        .min_by_key(|&c| (class_size(c), c))
        .expect("there are components");
    let targets: Vec<usize> = (0..n).filter(|&c| keys[c] == keys[reference]).collect();

    // carried[a] holds every component that some verified operation carries a onto, with the
    // errors of those operations.
    let mut carried: Vec<BTreeMap<usize, Vec<OperationError>>> = vec![Default::default(); n];
    let l = &lattice.l;
    for (w, wi) in &turns {
        let q = l * *w * lattice.linv;
        let metric = (q.transpose() * q - M3::identity()).norm();
        let turn = |z: [i64; 3]| -> [i64; 3] {
            std::array::from_fn(|r| (0..3).map(|k| wi[r][k] * z[k]).sum())
        };
        for &target in &targets {
            let delta = centroids[target] - *w * centroids[reference];
            let Some((image, shifts)) = operation_map(w, &delta, frac, elements, lattice, &bins)
            else {
                continue;
            };
            if component_of[image[components[reference].0[0]]] != target {
                continue;
            }
            let kept = bonds.iter().all(|&(i, j, z)| {
                let moved = sub3(add3(turn(z), shifts[j]), shifts[i]);
                bond_set.contains(&canonical_bond(image[i], image[j], moved))
            });
            if !kept {
                continue;
            }
            let sites = (0..frac.len())
                .map(|a| {
                    let z = shifts[a].map(|x| x as f64);
                    (l * (*w * frac[a] + delta - frac[image[a]] - V3::new(z[0], z[1], z[2]))).norm()
                })
                .fold(0.0f64, f64::max);
            let error = OperationError { sites, metric };
            for (c, (idx, _)) in components.iter().enumerate() {
                carried[c]
                    .entry(component_of[image[idx[0]]])
                    .or_default()
                    .push(error);
            }
        }
    }
    let linked = |a: usize, b: usize| carried[a].contains_key(&b) && carried[b].contains_key(&a);

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for a in 0..n {
        for b in (a + 1)..n {
            if linked(a, b) {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = Default::default();
    for c in 0..n {
        groups.entry(find(&mut parent, c)).or_default().push(c);
    }
    let mut kept = Vec::new();
    for members in groups.into_values() {
        let clique = members
            .iter()
            .enumerate()
            .all(|(p, &a)| members[p + 1..].iter().all(|&b| linked(a, b)));
        if clique {
            let errors = members[1..]
                .iter()
                .map(|b| carried[members[0]][b].clone())
                .collect();
            kept.push(RotationGroup { members, errors });
        } else {
            kept.extend(members.into_iter().map(alone));
        }
    }
    kept.sort_unstable_by_key(|g| g.members[0]);
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The map keyed by element and fine bin that SiteBins replaced, kept as the reference that
    /// near() must reproduce exactly.
    struct OldSiteBins<'a> {
        bins: [i64; 3],
        cells: HashMap<(&'a str, [i64; 3]), Vec<usize>>,
    }

    impl<'a> OldSiteBins<'a> {
        fn new(frac: &[V3], elements: &'a [String], linv: &M3, tol: f64) -> OldSiteBins<'a> {
            let width = tol * (1.0 + 1e-9);
            let bins = std::array::from_fn(|k| {
                ((1.0 / (width * linv.row(k).norm())).floor() as i64).clamp(1, 1024)
            });
            let mut cells: HashMap<(&'a str, [i64; 3]), Vec<usize>> = Default::default();
            for (i, p) in frac.iter().enumerate() {
                cells
                    .entry((elements[i].as_str(), SiteBins::bin(&bins, p)))
                    .or_default()
                    .push(i);
            }
            OldSiteBins { bins, cells }
        }

        fn near(&self, element: &str, p: &V3) -> Vec<usize> {
            let home = SiteBins::bin(&self.bins, p);
            let mut keys: [[i64; 3]; 27] = std::array::from_fn(|d| {
                let step = [d as i64 / 9 - 1, (d as i64 / 3) % 3 - 1, d as i64 % 3 - 1];
                std::array::from_fn(|k| (home[k] + step[k]).rem_euclid(self.bins[k]))
            });
            keys.sort_unstable();
            let mut out = Vec::new();
            for (d, key) in keys.iter().enumerate() {
                if d == 0 || keys[d - 1] != *key {
                    out.extend(self.cells.get(&(element, *key)).into_iter().flatten());
                }
            }
            out.sort_unstable();
            out
        }
    }

    /// The rows of the element within tol of p modulo the lattice, from every lattice offset
    /// that can bring a row that close: such an offset changes fractional coordinate k of the
    /// difference by at most tol * |row k of linv|, plus one cell of slack on each side.
    fn brute_force(
        l: &M3,
        frac: &[V3],
        elements: &[String],
        element: &str,
        p: &V3,
        tol: f64,
    ) -> Vec<usize> {
        let linv = l.try_inverse().expect("test cells are regular");
        let reach: [f64; 3] = std::array::from_fn(|k| tol * linv.row(k).norm());
        let within = |b: usize| {
            let d = p - frac[b];
            let range = |k: usize| {
                ((d[k] - reach[k]).floor() as i64 - 1)..=((d[k] + reach[k]).ceil() as i64 + 1)
            };
            range(0).any(|x| {
                range(1).any(|y| {
                    range(2)
                        .any(|z| (l * (d - V3::new(x as f64, y as f64, z as f64))).norm() <= tol)
                })
            })
        };
        (0..frac.len())
            .filter(|&b| elements[b] == element && within(b))
            .collect()
    }

    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Points at and near every site, and far from it in other cells: the site itself, the site
    /// moved by just under tol along each plane normal of the cell (the longest fractional reach
    /// of a displacement of length tol), and by a random direction and length up to tol, each
    /// in a random other cell. Plus random points anywhere.
    fn probes(l: &M3, frac: &[V3], tol: f64, stream: &mut Stream) -> Vec<V3> {
        let linv = l.try_inverse().expect("test cells are regular");
        let mut points = Vec::new();
        for site in frac {
            let cell = V3::new(-2.0, 1.0, 3.0).map(|x| x * (stream.next() * 2.0).floor());
            points.push(site + cell);
            for k in 0..3 {
                let normal = linv.row(k).transpose().normalize();
                for sign in [-1.0, 1.0] {
                    points.push(site + linv * (normal * (sign * tol * (1.0 - 1e-12))) + cell);
                }
            }
            let direction = V3::new(
                stream.next() - 0.5,
                stream.next() - 0.5,
                stream.next() - 0.5,
            );
            points.push(site + linv * (direction.normalize() * (tol * stream.next())) - cell);
        }
        for _ in 0..50 {
            points.push(
                V3::new(stream.next(), stream.next(), stream.next()) * 3.0 - V3::new(1.0, 1.0, 1.0),
            );
        }
        points
    }

    /// Check near() at every probe: it must give the old map's rows, and, when complete, every
    /// row the brute force finds. Return the number of rows the brute force finds, so that a test
    /// can show it is not empty.
    fn check(
        l: &M3,
        frac: &[V3],
        elements: &[String],
        points: &[V3],
        tol: f64,
        complete: bool,
    ) -> usize {
        let linv = l.try_inverse().expect("test cells are regular");
        let bins = SiteBins::new(frac, elements, &linv, tol);
        let old = OldSiteBins::new(frac, elements, &linv, tol);
        assert_eq!(bins.fine, old.bins, "the old map's bins");
        let mut out = Vec::new();
        let mut found = 0;
        for p in points {
            for element in ["C", "O"] {
                bins.near(element, p, &mut out);
                assert!(
                    out.windows(2).all(|w| w[0] < w[1]),
                    "rows once each, in order: {out:?}"
                );
                assert_eq!(
                    out,
                    old.near(element, p),
                    "near({element}, {p:?}) against the old map"
                );
                let expected = brute_force(l, frac, elements, element, p, tol);
                assert!(
                    !complete || expected.iter().all(|i| out.contains(i)),
                    "near({element}, {p:?}) gave {out:?}, missing some of {expected:?}"
                );
                found += expected.len();
            }
        }
        found
    }

    fn random_sites(count: usize, stream: &mut Stream) -> (Vec<V3>, Vec<String>) {
        let frac = (0..count)
            .map(|_| V3::new(stream.next(), stream.next(), stream.next()))
            .collect();
        let elements = (0..count)
            .map(|i| if i % 3 == 0 { "O" } else { "C" }.to_string())
            .collect();
        (frac, elements)
    }

    #[test]
    fn near_matches_the_old_map_in_a_skewed_cell() {
        // Columns a, b and c of a strongly oblique cell. At 0.05 A every axis has more than
        // MAX_BINS fine bins, at 0.1 A one has, and at 0.6 A none has.
        let l = M3::from_columns(&[
            V3::new(6.0, 0.0, 0.0),
            V3::new(5.2, 2.1, 0.0),
            V3::new(-2.9, 1.7, 3.3),
        ]);
        let linv = l.try_inverse().unwrap();
        let mut stream = Stream(7);
        let (frac, elements) = random_sites(60, &mut stream);
        for (tol, fine, coarse) in [
            (0.05, [34, 37, 65], [17, 19, 22]),
            (0.1, [17, 18, 32], [17, 18, 16]),
            (0.6, [2, 3, 5], [2, 3, 5]),
        ] {
            let bins = SiteBins::new(&frac, &elements, &linv, tol);
            assert_eq!((bins.fine, bins.coarse), (fine, coarse));
            let points = probes(&l, &frac, tol, &mut stream);
            assert!(check(&l, &frac, &elements, &points, tol, true) > 2 * frac.len());
        }
    }

    #[test]
    fn near_matches_the_old_map_at_every_fine_bin_edge() {
        // Along a an axis of n fine bins, for n from 1 to the cap of 1024, sites and points lie
        // on every fine bin edge and just either side of it, so every pair of fine bins and the
        // wrap from the last to the first are tested. The coarse bins group the fine ones
        // unevenly whenever MAX_BINS does not divide n.
        let tol = 0.1;
        let mut stream = Stream(5);
        for n in [1i64, 2, 3, 23, 24, 25, 26, 47, 48, 49, 50, 64, 73, 1024] {
            let length = if n == 1024 {
                150.0
            } else {
                (n as f64 + 0.5) * tol
            };
            let l = M3::from_diagonal(&V3::new(length, 0.35, 0.45));
            let linv = l.try_inverse().unwrap();
            let edges: Vec<i64> = (0..n)
                .filter(|&j| n < 1024 || j % 43 <= 1 || j % 43 == 42 || j >= n - 2)
                .collect();
            let mut frac = Vec::new();
            for &j in &edges {
                let edge = j as f64 / n as f64;
                for x in [edge - 1e-12, edge, edge + 1e-12, edge + 0.5 / n as f64] {
                    frac.push(V3::new(x, stream.next(), stream.next()));
                }
            }
            let elements: Vec<String> = (0..frac.len())
                .map(|i| if i % 5 == 0 { "O" } else { "C" }.to_string())
                .collect();
            let bins = SiteBins::new(&frac, &elements, &linv, tol);
            assert_eq!(bins.fine[0], n);
            assert!(bins.coarse[0] <= MAX_BINS && (bins.coarse[0] - 1) * bins.group[0] < n);
            assert!(bins.coarse[0] * bins.group[0] >= n);
            let points: Vec<V3> = frac.iter().map(|p| p + V3::new(0.0, 0.1, -0.2)).collect();
            assert!(check(&l, &frac, &elements, &points, tol, true) > 0);
        }
    }

    #[test]
    fn near_takes_each_bin_once_on_axes_of_one_and_two_bins() {
        // At 0.1 A the 0.15 A axis holds one bin and the 0.25 A axis two, so the neighbours
        // home - 1 and home + 1 name the same bin.
        let l = M3::from_columns(&[
            V3::new(0.15, 0.0, 0.0),
            V3::new(0.0, 0.25, 0.0),
            V3::new(0.4, 0.3, 7.0),
        ]);
        let linv = l.try_inverse().unwrap();
        let mut stream = Stream(11);
        let (frac, elements) = random_sites(40, &mut stream);
        let bins = SiteBins::new(&frac, &elements, &linv, 0.1);
        assert_eq!(bins.fine[..2], [1, 2]);
        let points = probes(&l, &frac, 0.1, &mut stream);
        assert!(check(&l, &frac, &elements, &points, 0.1, true) > 0);
    }

    #[test]
    fn near_finds_a_site_on_a_bin_edge() {
        // At 0.5 A a 2.1 A axis holds four bins of 0.525 A, with edges at multiples of 0.25.
        // The sites and the points lie on edges, or tol away from one.
        let l = M3::from_diagonal(&V3::new(2.1, 2.3, 2.7));
        let linv = l.try_inverse().unwrap();
        let reach = 0.5 / 2.1;
        let frac = vec![
            V3::new(0.25, 0.5, 0.0),
            V3::new(0.75, 0.0, 0.5),
            V3::new(0.5, 0.25, 0.25),
        ];
        let elements: Vec<String> = ["C", "O", "C"].iter().map(|e| e.to_string()).collect();
        assert_eq!(SiteBins::new(&frac, &elements, &linv, 0.5).fine[0], 4);
        let mut points = Vec::new();
        for site in &frac {
            for x in [0.0, reach, -reach, 0.25, -0.25] {
                points.push(site + V3::new(x, 0.0, 0.0));
            }
        }
        points.extend([
            V3::new(0.5, 0.5, 0.5),
            V3::new(0.0, 0.0, 0.0),
            V3::new(1.0, 0.75, 0.25),
        ]);
        assert!(check(&l, &frac, &elements, &points, 0.5, true) >= 2 * frac.len());
    }

    #[test]
    fn near_finds_a_site_that_rounding_puts_at_exactly_tol() {
        // At 0.5 A a 2 A axis would fit four bins of exactly 0.5 A. The point 2^-55 below the bin
        // edge at 0.25 would be in bin 0, but its difference from the site at 0.5 rounds to 0.25,
        // so the site is within tol and yet two bins away. The widened bins make it three.
        let l = M3::from_diagonal(&V3::new(2.0, 2.3, 2.7));
        let linv = l.try_inverse().unwrap();
        let frac = vec![V3::new(0.5, 0.5, 0.5)];
        let elements = vec!["C".to_string()];
        let point = V3::new(0.25 - 2f64.powi(-55), 0.5, 0.5);
        assert_eq!(brute_force(&l, &frac, &elements, "C", &point, 0.5), [0]);
        assert_eq!(check(&l, &frac, &elements, &[point], 0.5, true), 1);
        let mut out = Vec::new();
        SiteBins::new(&frac, &elements, &linv, 0.5).near("C", &point, &mut out);
        assert_eq!(out, [0]);
    }

    #[test]
    fn near_finds_a_site_across_the_cell_boundary() {
        // Sites just inside the faces of the cell, against points just outside the opposite
        // faces, at fractional coordinates that rem_euclid can round to 1.
        let l = M3::from_columns(&[
            V3::new(5.0, 0.0, 0.0),
            V3::new(0.8, 6.0, 0.0),
            V3::new(0.4, -0.7, 7.0),
        ]);
        let frac = vec![
            V3::new(1.0 - 1e-9, 0.5, 0.5),
            V3::new(0.3, 1e-12, 1.0 - 1e-3),
            V3::new(-1e-17, 1.0 - 1e-17, 0.0),
            V3::new(0.6, 0.6, 1.0 - 1e-15),
        ];
        let elements: Vec<String> = ["C", "C", "O", "C"].iter().map(|e| e.to_string()).collect();
        let points = vec![
            V3::new(1e-9, 0.5, 0.5),
            V3::new(1.0 + 1e-3, 0.5, 0.5),
            V3::new(-0.01, 0.5, 0.5),
            V3::new(0.3, -1e-12, -1e-3),
            V3::new(0.3, 1.0, 1.0),
            V3::new(1.0, 0.0, -1e-17),
            V3::new(-3.0, 2.0 - 1e-17, 1.0),
            V3::new(0.6, 0.6, -1e-15),
            V3::new(0.6, 0.6, 1.0),
        ];
        let mut stream = Stream(3);
        let mut all = points.clone();
        all.extend(probes(&l, &frac, 0.1, &mut stream));
        assert!(check(&l, &frac, &elements, &points, 0.1, true) >= 8);
        check(&l, &frac, &elements, &all, 0.1, true);
    }

    /// Three argon atoms on a line along a, near x = 0.1, 0.1 + 1/3 and 0.1 + 2/3 of a 30 A axis,
    /// the second moved d A along a. The two-fold rotation about b, offered by hand, acts on the
    /// line as x -> s - x. Swapping atoms 0 and 1 leaves atom 2 d A from its site, swapping 1 and 2
    /// leaves atom 0 d A off, and swapping 0 and 2 leaves atom 1 2 d A off.
    fn line_of_three(d: f64) -> Vec<usize> {
        let l = M3::from_diagonal(&V3::new(30.0, 10.0, 10.0));
        let lattice = Lattice::new(&l).unwrap();
        let frac: Vec<V3> = [0.1, 0.1 + 1.0 / 3.0 + d / 30.0, 0.1 + 2.0 / 3.0]
            .iter()
            .map(|&x| V3::new(x, 0.5, 0.5))
            .collect();
        let elements = vec!["Ar".to_string(); 3];
        let components: Vec<Component> = (0..3).map(|i| (vec![i], vec![[0; 3]])).collect();
        let rotations = [M3::identity(), M3::from_diagonal(&V3::new(-1.0, 1.0, -1.0))];
        rotation_anchors(&components, &frac, &elements, &lattice, &[], &rotations)
    }

    #[test]
    fn rotation_anchors_keep_a_group_whose_ends_no_operation_joins() {
        // Bug caught: a group merged through a chain of links. At d = 0.008 A the swaps 0-1 and
        // 1-2 pass the 0.01 A tolerance but 0-2 (0.016 A) does not, so all three atoms stay
        // anchors. At d = 0.004 A every swap passes and one anchor remains.
        assert_eq!(line_of_three(0.008), [0, 1, 2]);
        assert_eq!(line_of_three(0.004), [0]);
    }

    #[test]
    #[should_panic(expected = "rotations are proper")]
    fn rotation_anchors_refuse_an_improper_rotation() {
        // Bug caught: a mirror image merged with its molecule, whose shells no proper rotation
        // relates. The search fits proper rotations only, unless inversions are allowed.
        let l = M3::from_diagonal(&V3::new(30.0, 10.0, 10.0));
        let frac = vec![V3::new(0.1, 0.5, 0.5), V3::new(0.6, 0.5, 0.5)];
        let elements = vec!["Ar".to_string(); 2];
        let components: Vec<Component> = (0..2).map(|i| (vec![i], vec![[0; 3]])).collect();
        let rotations = [M3::identity(), -M3::identity()];
        let _ = rotation_anchors(
            &components,
            &frac,
            &elements,
            &Lattice::new(&l).unwrap(),
            &[],
            &rotations,
        );
    }
}
