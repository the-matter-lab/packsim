use crate::linalg::{M3, V3};
use crate::score::Environment;

#[derive(Clone)]
struct Home {
    template: usize,
    fraction: V3, // The fractional centroid less its rounded lattice shift.
}

#[derive(Clone)]
struct Point {
    position: V3,
    home: usize,
    offset: [i8; 3],
}

// Use the tree only to build the lookup table. Queries read its compact cell lists.
struct BuildTree {
    indices: Vec<usize>,
}

impl BuildTree {
    fn new(points: &[Point]) -> Self {
        fn partition(indices: &mut [usize], points: &[Point], axis: usize) {
            if indices.len() <= 1 {
                return;
            }
            let middle = indices.len() / 2;
            indices.select_nth_unstable_by(middle, |&a, &b| {
                points[a].position[axis]
                    .total_cmp(&points[b].position[axis])
                    .then(a.cmp(&b))
            });
            let (left, rest) = indices.split_at_mut(middle);
            let next = (axis + 1) % 3;
            partition(left, points, next);
            partition(&mut rest[1..], points, next);
        }
        let mut indices = (0..points.len()).collect::<Vec<_>>();
        partition(&mut indices, points, 0);
        Self { indices }
    }

    fn nearest_valid(
        indices: &[usize],
        axis: usize,
        points: &[Point],
        q: &V3,
        valid: &impl Fn(usize) -> bool,
        best: &mut (f64, usize),
    ) {
        if indices.is_empty() {
            return;
        }
        let middle = indices.len() / 2;
        let index = indices[middle];
        let p = &points[index];
        let d = (q - p.position).norm_squared();
        if (d < best.0 || (d == best.0 && index < best.1)) && valid(index) {
            *best = (d, index);
        }
        let delta = q[axis] - p.position[axis];
        let (left, right) = (&indices[..middle], &indices[middle + 1..]);
        let (near, far) = if delta < 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        let next = (axis + 1) % 3;
        Self::nearest_valid(near, next, points, q, valid, best);
        if delta * delta <= best.0 + 1e-12 * (1.0 + best.0) {
            Self::nearest_valid(far, next, points, q, valid, best);
        }
    }

    fn within(
        indices: &[usize],
        axis: usize,
        points: &[Point],
        q: &V3,
        radius2: f64,
        found: &mut Vec<usize>,
    ) {
        if indices.is_empty() {
            return;
        }
        let middle = indices.len() / 2;
        let index = indices[middle];
        let p = &points[index];
        if (q - p.position).norm_squared() <= radius2 {
            found.push(index);
        }
        let delta = q[axis] - p.position[axis];
        let (left, right) = (&indices[..middle], &indices[middle + 1..]);
        let (near, far) = if delta < 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        let next = (axis + 1) % 3;
        Self::within(near, next, points, q, radius2, found);
        if delta * delta <= radius2 {
            Self::within(far, next, points, q, radius2, found);
        }
    }
}

pub struct PeriodicCentroids {
    homes: Vec<Home>,
    points: Vec<Point>,
    // The low 15 bits index a point. The high bit marks images inside the rounded +/-1
    // window for every query in the cell.
    cells: Vec<Vec<u16>>,
    // Within the cell, the first candidate wins inside this squared radius around its centre.
    first_radius_squared: Vec<f64>,
    small_cells: Vec<u32>,
}

impl PeriodicCentroids {
    const RES: usize = 8;
    pub fn new(l: &M3, linv: &M3, centroids: &[(usize, V3)]) -> Self {
        let mut points = Vec::with_capacity(centroids.len() * 125);
        let mut homes = Vec::with_capacity(centroids.len());
        for (home, &(template, centroid)) in centroids.iter().enumerate() {
            let f = linv * centroid;
            let shift = f.map(f64::round);
            homes.push(Home {
                template,
                fraction: f - shift,
            });
            let center = centroid - l * shift;
            for x in -2i8..=2 {
                for y in -2i8..=2 {
                    for z in -2i8..=2 {
                        points.push(Point {
                            position: center + l * V3::new(x as f64, y as f64, z as f64),
                            home,
                            offset: [x, y, z],
                        });
                    }
                }
            }
        }
        assert!(
            points.len() < (1 << 15),
            "{} centroids exceed the 15-bit point index",
            centroids.len()
        );
        let dual: Vec<_> = points.iter().map(|p| l.transpose() * p.position).collect();
        let res = Self::RES;
        let half = 0.5 / res as f64;
        let tree = BuildTree::new(&points);
        // Across a child cell, the squared-distance difference changes by at most
        // 2 * cell_radius * |point - winner| from its value at the centre.
        let cell_radius = [-1.0, 1.0]
            .into_iter()
            .flat_map(|x| {
                [-1.0, 1.0].into_iter().flat_map(move |y| {
                    [-1.0, 1.0]
                        .into_iter()
                        .map(move |z| (l * V3::new(x, y, z) * half).norm())
                })
            })
            .fold(0.0, f64::max);
        // Share one radius search among eight child cells to reduce traversals during construction
        // while keeping the finer query grid.
        let parent_res = res / 2;
        let parents: Vec<Vec<usize>> = (0..parent_res * parent_res * parent_res)
            .map(|cell| {
                let u = V3::new(
                    (cell / (parent_res * parent_res)) as f64,
                    ((cell / parent_res) % parent_res) as f64,
                    (cell % parent_res) as f64,
                ) / parent_res as f64
                    + V3::repeat(-0.5 + 0.5 / parent_res as f64);
                let q = l * u;
                let valid = |i: usize| {
                    let p = &points[i];
                    let h = &homes[p.home];
                    (0..3).all(|k| {
                        (u[k] - h.fraction[k] - p.offset[k] as f64).abs()
                            + 0.5 / (parent_res as f64)
                            < 1.5 - 1e-9
                    })
                };
                let mut winner = (f64::INFINITY, usize::MAX);
                BuildTree::nearest_valid(&tree.indices, 0, &points, &q, &valid, &mut winner);
                // Each child centre is at most cell_radius from the parent centre. The parent winner
                // is valid throughout each child, so its distance plus cell_radius bounds the best
                // valid distance at each child centre.
                let b = winner.0.sqrt() + cell_radius;
                let r = cell_radius;
                // Solve (1-e)d² <= (1+e)(b²+2r(d+b))+e with the final affine filter's slack. Add the
                // child-to-parent displacement to bound the radius around the parent centre.
                let e = 1e-7;
                let a = (1.0 + e) * r;
                let radius = (a
                    + (a * a + (1.0 - e) * ((1.0 + e) * (b * b + 2.0 * r * b) + e)).sqrt())
                    / (1.0 - e)
                    + r;
                let radius =
                    radius + 1e-8 * (1.0 + radius + q.norm() + points[winner.1].position.norm());
                let mut candidates = Vec::new();
                BuildTree::within(
                    &tree.indices,
                    0,
                    &points,
                    &q,
                    radius * radius,
                    &mut candidates,
                );
                candidates.sort_unstable();
                candidates
            })
            .collect();
        let mut distances = vec![0.0; points.len()];
        let cells: Vec<Vec<u16>> = (0..res * res * res)
            .map(|cell| {
                let xyz = [cell / (res * res), (cell / res) % res, cell % res];
                let u = V3::new(xyz[0] as f64, xyz[1] as f64, xyz[2] as f64) / res as f64
                    + V3::repeat(-0.5 + half);
                let q = l * u;
                let parent = (xyz[0] / 2 * parent_res + xyz[1] / 2) * parent_res + xyz[2] / 2;
                let candidates = &parents[parent];
                let mut winner = None;
                for &i in candidates {
                    let p = &points[i];
                    distances[i] = (q - p.position).norm_squared();
                    let h = &homes[p.home];
                    let valid = (0..3).all(|k| {
                        (u[k] - h.fraction[k] - p.offset[k] as f64).abs() + half < 1.5 - 1e-9
                    });
                    if valid && winner.is_none_or(|old| distances[i] < distances[old]) {
                        winner = Some(i);
                    }
                }
                let best = winner.expect("parent's valid central image survives in each child");
                let d0 = distances[best];
                let mut kept: Vec<_> = candidates
                    .iter()
                    .filter_map(|&i| {
                        let p = &points[i];
                        let margin = (dual[i] - dual[best]).abs().sum() / res as f64;
                        let slack = 1e-7 * (1.0 + distances[i] + d0 + margin);
                        let h = &homes[p.home];
                        let valid = (0..3).all(|k| {
                            (u[k] - h.fraction[k] - p.offset[k] as f64).abs() + half < 1.5 - 1e-9
                        });
                        (distances[i] - d0 <= margin + slack)
                            .then_some(i as u16 | if valid { 1 << 15 } else { 0 })
                    })
                    .collect();
                kept.sort_unstable_by(|a, b| {
                    distances[(a & 0x7fff) as usize].total_cmp(&distances[(b & 0x7fff) as usize])
                });
                kept
            })
            .collect();
        let first_radius_squared = cells
            .iter()
            .map(|cell| {
                let Some(&first) = cell.first() else {
                    return 0.0;
                };
                if first & 0x8000 == 0 {
                    return 0.0;
                }
                let origin = points[(first & 0x7fff) as usize].position;
                let separation = cell
                    .iter()
                    .skip(1)
                    .map(|&encoded| {
                        (origin - points[(encoded & 0x7fff) as usize].position).norm_squared()
                    })
                    .fold(f64::INFINITY, f64::min);
                // Shrink the radius to leave room for rounding near a bisector or near cancellation.
                (0.25 * separation * (1.0 - 1e-7) - 1e-7 * (1.0 + origin.norm_squared())).max(0.0)
            })
            .collect();
        // Bias packed indices by one. Zero marks an empty half, or a cell needing the general scan.
        let small_cells = cells
            .iter()
            .map(|cell| {
                if cell.is_empty() || cell.len() > 2 || cell.iter().any(|i| i & 0x8000 == 0) {
                    return 0;
                }
                let first = (cell[0] & 0x7fff) as u32 + 1;
                let second = cell.get(1).map_or(0, |i| (i & 0x7fff) as u32 + 1);
                first | (second << 16)
            })
            .collect();
        Self {
            homes,
            points,
            cells,
            first_radius_squared,
            small_cells,
        }
    }

    #[inline(always)]
    pub fn nearest(&self, q: &V3, fraction: &V3, l: &M3, cap: f64) -> Option<(usize, V3, f64)> {
        self.nearest_impl::<true>(q, fraction, l, cap)
    }

    #[inline(always)]
    fn nearest_impl<const SMALL: bool>(
        &self,
        q: &V3,
        fraction: &V3,
        l: &M3,
        cap: f64,
    ) -> Option<(usize, V3, f64)> {
        let shift = fraction.map(f64::round);
        let u = fraction - shift;
        let shift_cart = l * shift;
        let local = q - shift_cart;
        let mut cell = 0;
        for k in 0..3 {
            let bin = (((u[k] + 0.5) * Self::RES as f64) as usize).min(Self::RES - 1);
            cell = cell * Self::RES + bin;
        }
        let small = self.small_cells[cell];
        if SMALL && small != 0 {
            let mut point = &self.points[((small & 0xffff) - 1) as usize];
            let mut distance2 = (local - point.position).norm_squared();
            if !distance2.is_finite() {
                return self.nearest_impl::<false>(q, fraction, l, cap);
            }
            if small >> 16 != 0 && distance2 >= self.first_radius_squared[cell] {
                let other = &self.points[((small >> 16) - 1) as usize];
                let next = (local - other.position).norm_squared();
                if next < distance2
                    || (next == distance2
                        && (self.homes[other.home].template, other.offset)
                            < (self.homes[point.home].template, point.offset))
                {
                    point = other;
                    distance2 = next;
                }
            }
            if distance2 > cap * cap {
                return None;
            }
            let d = q + (point.position - local);
            let distance = (q - d).norm();
            return (distance <= cap).then_some((self.homes[point.home].template, d, distance));
        }
        // Even if squaring the cap overflows, only a finite squared distance can win.
        let mut best = ((cap * cap).min(f64::MAX), None::<&Point>);
        for (index, &encoded) in self.cells[cell].iter().enumerate() {
            let point = &self.points[(encoded & 0x7fff) as usize];
            let distance = (local - point.position).norm_squared();
            if !(..=best.0).contains(&distance) {
                continue;
            }
            if encoded & 0x8000 == 0 {
                let home = &self.homes[point.home];
                if !(0..3).all(|k| {
                    ((u[k] - home.fraction[k]).round() - point.offset[k] as f64).abs() <= 1.0
                }) {
                    continue;
                }
            }
            if let Some(old) = best.1
                && distance == best.0
                && (self.homes[point.home].template, point.offset)
                    >= (self.homes[old.home].template, old.offset)
            {
                continue;
            }
            best = (distance, Some(point));
            if index == 0 && distance < self.first_radius_squared[cell] {
                break;
            }
        }
        let point = best.1?;
        let home = &self.homes[point.home];
        let d = q + (point.position - local);
        let distance = (q - d).norm();
        (distance <= cap).then_some((home.template, d, distance))
    }
}

/// Return (template, centroid) for the closest WL-key match within lam and within one image of
/// the rounded fractional offset on each axis.
#[inline(always)]
pub(crate) fn nearest_copy(
    q: &V3,
    candidates: &[usize],
    tgt: &Environment,
    lam: f64,
) -> Option<(usize, V3)> {
    if !candidates.is_empty()
        && let Some(tree) = &tgt.centroid_grids[candidates[0]]
    {
        let fraction = tgt.linv * q;
        if (fraction[0].abs() < 1e5) & (fraction[1].abs() < 1e5) & (fraction[2].abs() < 1e5) {
            return tree
                .nearest(q, &fraction, &tgt.l, lam)
                .map(|(j, d, _)| (j, d));
        }
    }
    nearest_copy_fallback(q, candidates, tgt, lam)
}

// Keep the fallback out of line so the grid path can avoid its register saves and stack frame.
#[inline(never)]
fn nearest_copy_fallback(
    q: &V3,
    candidates: &[usize],
    tgt: &Environment,
    lam: f64,
) -> Option<(usize, V3)> {
    // For each family of lattice planes, the nearest-plane distance bounds the nearest-image
    // distance from below. Take the largest bound, max_k |frac_k| * spacing_k, where frac_k
    // is the residual after rounding and spacing_k = 1/|linv row k|. Skip a template if
    // the bound exceeds lam.
    let spacing = &tgt.recip_spacing;
    let qfrac = tgt.linv * q;
    let frac = |j: usize| {
        let base = qfrac - tgt.template_fractions[j];
        let lb = (0..3)
            .map(|k| (base[k] - base[k].round()).abs() * spacing[k])
            .fold(0.0f64, f64::max);
        (base, lb)
    };
    if candidates.is_empty() {
        return None;
    }
    // With two candidates, the extra bound pass costs more than it saves.
    let mut first = 0;
    if candidates.len() >= 3 {
        let mut first_lb = f64::INFINITY;
        for (position, &j) in candidates.iter().enumerate() {
            let lb = frac(j).1;
            if lb < first_lb {
                (first, first_lb) = (position, lb);
            }
        }
    }
    let mut best: Option<(f64, usize, usize, V3)> = None; // Distance, position, template, centroid.
    let mut best_dist2 = f64::INFINITY;
    let mut visit = |position: usize| {
        let j = candidates[position];
        let target = &tgt.templates[j];
        // Check the 27 offsets around the rounded fractional seed. In a sheared cell, the globally
        // nearest Cartesian image can lie outside this window even when it is within lam.
        let (base, lb) = frac(j);
        // Also prune against the best copy so far. Keep ties and allow 1e-9 A for rounding
        // in this bound.
        if lb > lam || best.is_some_and(|b| lb > b.0 + 1e-9) {
            return;
        }
        // Keep integral shifts in floating point. Adding zero normalizes negative zero. Use
        // the old integer conversion for non-finite shifts or shifts outside its fast range.
        let mut seed = base.map(|x| x.round() + 0.0);
        if seed
            .iter()
            .any(|x| !x.is_finite() || x.abs() >= 9223372036854775808.0)
        {
            seed = seed.map(|x| (x as i64) as f64);
        }
        // Reuse l * dz to evaluate d = centroid + l*seed + l*dz. Reassociating the sum can
        // move d by about 1e-14 A and affect near ties below 1e-13 or decisions at the cutoff.
        let d_seed = target.centroid + tgt.l * seed;
        let mut mask = (1u32 << 27) - 1;
        while mask != 0 {
            let dz = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let d = d_seed + tgt.ldz[dz];
            let dist2 = (q - d).norm_squared();
            // Keep the earliest candidate on a distance tie, then the first offset in scan order.
            let wins = match best {
                None => true,
                Some(b) if dist2 < best_dist2 => {
                    let dist = dist2.sqrt();
                    dist < b.0 || (dist == b.0 && position < b.1)
                }
                Some(b) => position < b.1 && dist2.sqrt() == b.0,
            };
            if wins {
                best_dist2 = dist2;
                best = Some((dist2.sqrt(), position, j, d));
            }
        }
    };
    visit(first);
    for position in (0..candidates.len()).filter(|&p| p != first) {
        visit(position);
    }
    best.filter(|b| b.0 <= lam).map(|b| (b.2, b.3))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_exhaustive_cells(grid: &PeriodicCentroids, l: &M3) {
        let res = PeriodicCentroids::RES;
        let half = 0.5 / res as f64;
        let dual: Vec<_> = grid
            .points
            .iter()
            .map(|p| l.transpose() * p.position)
            .collect();
        for (cell, actual) in grid.cells.iter().enumerate() {
            let u = V3::new(
                (cell / (res * res)) as f64,
                ((cell / res) % res) as f64,
                (cell % res) as f64,
            ) / res as f64
                + V3::repeat(-0.5 + half);
            let q = l * u;
            let distances: Vec<_> = grid
                .points
                .iter()
                .map(|p| (q - p.position).norm_squared())
                .collect();
            let valid = |i: usize| {
                let p = &grid.points[i];
                let h = &grid.homes[p.home];
                (0..3)
                    .all(|k| (u[k] - h.fraction[k] - p.offset[k] as f64).abs() + half < 1.5 - 1e-9)
            };
            let best = (0..grid.points.len())
                .filter(|&i| valid(i))
                .min_by(|&a, &b| distances[a].total_cmp(&distances[b]).then(a.cmp(&b)))
                .unwrap();
            let mut expected: Vec<_> = (0..grid.points.len())
                .filter_map(|i| {
                    let margin = (dual[i] - dual[best]).abs().sum() / res as f64;
                    let slack = 1e-7 * (1.0 + distances[i] + distances[best] + margin);
                    (distances[i] - distances[best] <= margin + slack)
                        .then_some(i as u16 | if valid(i) { 0x8000 } else { 0 })
                })
                .collect();
            expected.sort_unstable_by(|a, b| {
                distances[(a & 0x7fff) as usize].total_cmp(&distances[(b & 0x7fff) as usize])
            });
            assert_eq!(*actual, expected, "cell {cell}");
        }
    }

    #[test]
    fn indexed_construction_preserves_every_candidate_and_tie() {
        for scale in [1e-6, 1.0, 1e6] {
            for skew in [0.0, 0.9, 10.0] {
                let l = M3::new(10.0, skew * 10.0, -2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 12.0) * scale;
                let linv = l.try_inverse().unwrap();
                // Coincident and symmetric images exercise tie-breaking. Shifted centres exercise
                // cancellation when reducing an image to the lookup cell.
                let centers: Vec<_> = (0..8)
                    .map(|j| {
                        (
                            j,
                            l * V3::new(
                                (j % 2) as f64 * 0.5 + 1234.0,
                                (j % 3) as f64 / 3.0 - 5678.0,
                                0.0,
                            ),
                        )
                    })
                    .collect();
                let grid = PeriodicCentroids::new(&l, &linv, &centers);
                assert_exhaustive_cells(&grid, &l);
            }
        }
    }

    #[test]
    fn periodic_grid_supports_single_and_large_template_groups() {
        let l = M3::new(10.0, 2.0, -1.0, 0.0, 12.0, 3.0, 0.0, 0.0, 14.0);
        let linv = l.try_inverse().unwrap();
        for n in [1, 80, 256] {
            let centers: Vec<_> = (0..n)
                .map(|j| {
                    (
                        j,
                        l * V3::new(
                            (j * 17 % 257) as f64 / 257.0,
                            (j * 71 % 263) as f64 / 263.0,
                            (j * 31 % 269) as f64 / 269.0,
                        ),
                    )
                })
                .collect();
            let grid = PeriodicCentroids::new(&l, &linv, &centers);
            for k in 0..128 {
                let q = l * V3::new(
                    k as f64 / 127.0 - 0.5,
                    (k * 23 % 131) as f64 / 131.0,
                    (k * 59 % 137) as f64 / 137.0,
                );
                let actual = grid.nearest(&q, &(linv * q), &l, 1e6).unwrap();
                let mut best = f64::INFINITY;
                for &(_, c) in &centers {
                    let z = (linv * (q - c)).map(f64::round);
                    for x in -1..=1 {
                        for y in -1..=1 {
                            for z1 in -1..=1 {
                                best = best.min(
                                    (q - c - l * (z + V3::new(x as f64, y as f64, z1 as f64)))
                                        .norm(),
                                );
                            }
                        }
                    }
                }
                assert!((actual.2 - best).abs() < 1e-9);
                assert!(
                    grid.nearest(&q, &(linv * q), &l, (best - 1e-6).max(0.0))
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn periodic_grid_agrees_with_exhaustive_images() {
        let lattices = [
            M3::new(10.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0, 12.0),
            M3::new(10.0, 8.5, -4.0, 0.0, 3.0, 2.0, 0.0, 0.0, 7.0),
            M3::new(2.0, 15.0, 0.3, 0.0, 1.0, 0.8, 0.0, 0.0, 20.0),
        ];
        let mut state = 13u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / 9007199254740992.0
        };
        for l in lattices {
            let linv = l.try_inverse().unwrap();
            for n in [2, 4, 16, 64] {
                let centers: Vec<_> = (0..n)
                    .map(|j| {
                        (
                            j,
                            l * (V3::new(draw(), draw(), draw()) * 4.0 - V3::repeat(2.0)),
                        )
                    })
                    .collect();
                let grid = PeriodicCentroids::new(&l, &linv, &centers);
                assert_exhaustive_cells(&grid, &l);
                let mut exhaustive = PeriodicCentroids::new(&l, &linv, &centers);
                exhaustive.first_radius_squared.fill(0.0);
                for index in 0..1000 {
                    let u = if index < 512 {
                        V3::new(
                            (index / 64) as f64,
                            ((index / 8) % 8) as f64,
                            (index % 8) as f64,
                        ) / 8.0
                            - V3::repeat(0.5)
                    } else {
                        V3::new(draw(), draw(), draw()) * 8.0 - V3::repeat(4.0)
                    };
                    let q = l * u;
                    let mut expected = f64::INFINITY;
                    for &(_, c) in &centers {
                        let z = (linv * (q - c)).map(f64::round);
                        for x in -1..=1 {
                            for y in -1..=1 {
                                for z1 in -1..=1 {
                                    let d = c + l * z + l * V3::new(x as f64, y as f64, z1 as f64);
                                    expected = expected.min((q - d).norm());
                                }
                            }
                        }
                    }
                    let actual = grid.nearest(&q, &(linv * q), &l, 1e6).unwrap();
                    let without_shortcut = exhaustive
                        .nearest_impl::<false>(&q, &(linv * q), &l, 1e6)
                        .unwrap();
                    assert_eq!(actual.0, without_shortcut.0);
                    assert!(
                        actual
                            .1
                            .iter()
                            .zip(without_shortcut.1.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert_eq!(actual.2.to_bits(), without_shortcut.2.to_bits());
                    assert!(
                        (actual.2 - expected).abs() < 1e-9,
                        "n={n}, u={u}, actual={}, expected={expected}",
                        actual.2
                    );
                    assert!(
                        grid.nearest(&q, &(linv * q), &l, (expected - 1e-6).max(0.0))
                            .is_none()
                    );
                }
            }
        }
    }
}
