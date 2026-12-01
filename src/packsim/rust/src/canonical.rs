//! Express equivalent cells in a common frame for the search. Verified translations define the
//! primitive cell. Sorted molecule keys distinguish equivalent proper Niggli bases. Put the
//! centroid with the least molecule key at the origin, breaking ties by relative centroid
//! positions. Snapping to a fixed grid absorbs small rounding differences.

use crate::linalg::{M3, V3};

/// Fractional coordinates are rounded to multiples of this step, 2^-36 or 1.5e-10 Å in a 10 Å
/// cell. Rounding errors of a few ulps (about 1e-16) then cross a step boundary for about one
/// coordinate in 10^5; a finer step loses bitwise agreement more often, and a coarser one moves
/// atoms further from their input positions.
pub const FRAC_STEP: f64 = 1.0 / (1u64 << 36) as f64;
/// Lattice matrix entries are rounded to multiples of this step in ångströms.
pub const CELL_STEP: f64 = 1.0 / (1u64 << 36) as f64;
/// The relative tolerance of the Niggli conditions, against the mean squared cell edge.
const NIGGLI_EPS: f64 = 1e-9;
/// The relative tolerance under which an integer basis change keeps the metric.
const AUTOMORPHISM_TOL: f64 = 1e-6;

pub(crate) fn snap(x: f64, step: f64) -> f64 {
    (x / step).round() * step
}

pub(crate) fn snap_frac(p: &V3) -> V3 {
    p.map(|x| {
        let y = snap(x.rem_euclid(1.0), FRAC_STEP);
        if y >= 1.0 { y - 1.0 } else { y }
    })
}

fn integer(rows: [[i64; 3]; 3]) -> M3 {
    M3::from_fn(|i, j| rows[i][j] as f64)
}

/// Return a proper basis change c such that b * c is Niggli-reduced. Recompute the metric
/// after each step of Krivy and Gruber (1976), using the tolerances of Grosse-Kunstleve et al.
/// (2004). Proper sign changes preserve handedness.
pub(crate) fn niggli(b: &M3) -> Result<M3, String> {
    let g0 = b.transpose() * b;
    let eps = NIGGLI_EPS * g0.trace() / 3.0;
    if !(eps > 0.0 && eps.is_finite()) {
        return Err("the cell is too degenerate to reduce".into());
    }
    let flips = [
        integer([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        integer([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
        integer([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
        integer([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
    ];
    let sign = |x: f64| {
        if x > eps {
            1
        } else if x < -eps {
            -1
        } else {
            0
        }
    };
    // Start from an LLL-reduced basis: each step below removes one multiple of a vector, so a
    // skewed basis such as (a, 600 a + b, 500 b + c) would otherwise take millions of steps.
    let u = crate::lattice::lll_offsets(b)?;
    let mut c = M3::from_fn(|i, j| u[j][i] as f64);
    if c.determinant() < 0.0 {
        c.set_column(2, &(-c.column(2)));
    }
    for _ in 0..10_000 {
        let g = c.transpose() * g0 * c;
        let (a, b, cc) = (g[(0, 0)], g[(1, 1)], g[(2, 2)]);
        let (xi, eta, zeta) = (2.0 * g[(1, 2)], 2.0 * g[(0, 2)], 2.0 * g[(0, 1)]);
        let near = |x: f64, y: f64| (x - y).abs() <= eps;
        if a > b + eps || (near(a, b) && xi.abs() > eta.abs() + eps) {
            c *= integer([[0, 1, 0], [1, 0, 0], [0, 0, -1]]);
            continue;
        }
        if b > cc + eps || (near(b, cc) && eta.abs() > zeta.abs() + eps) {
            c *= integer([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]);
            continue;
        }
        let signs = [sign(xi), sign(eta), sign(zeta)];
        let after = |f: &M3| {
            let d = [f[(0, 0)] as i32, f[(1, 1)] as i32, f[(2, 2)] as i32];
            [
                signs[0] * d[1] * d[2],
                signs[1] * d[0] * d[2],
                signs[2] * d[0] * d[1],
            ]
        };
        let flip = flips
            .iter()
            .find(|f| after(f).iter().all(|&s| s > 0))
            .or_else(|| flips.iter().find(|f| after(f).iter().all(|&s| s <= 0)))
            .expect("a proper sign change reaches type I or type II");
        if *flip != flips[0] {
            c *= flip;
            continue;
        }
        let s = |x: f64| if x > 0.0 { 1 } else { -1 };
        if xi.abs() > b + eps
            || (near(xi, b) && 2.0 * eta < zeta - eps)
            || (near(xi, -b) && zeta < -eps)
        {
            c *= integer([[1, 0, 0], [0, 1, -s(xi)], [0, 0, 1]]);
            continue;
        }
        if eta.abs() > a + eps
            || (near(eta, a) && 2.0 * xi < zeta - eps)
            || (near(eta, -a) && zeta < -eps)
        {
            c *= integer([[1, 0, -s(eta)], [0, 1, 0], [0, 0, 1]]);
            continue;
        }
        if zeta.abs() > a + eps
            || (near(zeta, a) && 2.0 * xi < eta - eps)
            || (near(zeta, -a) && eta < -eps)
        {
            c *= integer([[1, -s(zeta), 0], [0, 1, 0], [0, 0, 1]]);
            continue;
        }
        let sum = xi + eta + zeta + a + b;
        if sum < -eps || (sum.abs() <= eps && 2.0 * (a + eta) + zeta > eps) {
            c *= integer([[1, 0, 1], [0, 1, 1], [0, 0, 1]]);
            continue;
        }
        assert!(
            (c.determinant() - 1.0).abs() < 1e-9,
            "Niggli steps keep the determinant"
        );
        return Ok(c);
    }
    Err("the Niggli reduction of the cell did not converge".into())
}

/// Return the integer matrices u with entries in {-1, 0, 1} and determinant +1 that keep the
/// metric of the basis b within AUTOMORPHISM_TOL, the identity first. For a Niggli-reduced basis
/// these are the proper rotations of the lattice's point group.
pub(crate) fn proper_automorphisms(b: &M3) -> Vec<M3> {
    let g = b.transpose() * b;
    let tol = AUTOMORPHISM_TOL * g.diagonal().max();
    let vectors: Vec<V3> = (0..27)
        .map(|k| {
            V3::new(
                (k / 9) as f64 - 1.0,
                ((k / 3) % 3) as f64 - 1.0,
                (k % 3) as f64 - 1.0,
            )
        })
        .filter(|v| v.norm_squared() > 0.0)
        .collect();
    let columns: Vec<Vec<V3>> = (0..3)
        .map(|k| {
            vectors
                .iter()
                .copied()
                .filter(|v| (v.dot(&(g * v)) - g[(k, k)]).abs() <= tol)
                .collect()
        })
        .collect();
    let mut found = vec![M3::identity()];
    for v0 in &columns[0] {
        for v1 in &columns[1] {
            if (v0.dot(&(g * v1)) - g[(0, 1)]).abs() > tol {
                continue;
            }
            for v2 in &columns[2] {
                let u = M3::from_columns(&[*v0, *v1, *v2]);
                if u != M3::identity()
                    && (u.determinant() - 1.0).abs() < 0.5
                    && (u.transpose() * g * u - g).abs().max() <= tol
                {
                    found.push(u);
                }
            }
        }
    }
    found
}

/// Return the upper triangular lattice matrix with a positive diagonal that has the metric of the
/// basis b: a along x and b in the xy plane, as the standard frame of a cell puts them.
pub(crate) fn standard_lattice(b: &M3) -> Option<M3> {
    let lower = (b.transpose() * b).cholesky()?.l();
    Some(lower.transpose())
}

/// Return a right-handed basis, as columns in fractional coordinates of the input cell, of the
/// lattice that the integer lattice and the fractional translations generate, or None if that
/// lattice does not have exactly `index` points per input cell.
pub(crate) fn primitive_basis(translations: &[V3], index: usize) -> Option<M3> {
    let d = index as i64;
    let mut columns: Vec<[i64; 3]> = vec![[d, 0, 0], [0, d, 0], [0, 0, d]];
    for t in translations {
        let scaled = t * index as f64;
        let rounded = scaled.map(|x| x.round());
        if (scaled - rounded).abs().max() > 0.05 {
            return None;
        }
        columns.push(std::array::from_fn(|k| (rounded[k] as i64).rem_euclid(d)));
    }
    // Column echelon form by integer column operations, which keep the lattice.
    let mut basis: Vec<[i64; 3]> = Vec::new();
    for r in 0..3 {
        loop {
            let nonzero: Vec<usize> = (0..columns.len()).filter(|&k| columns[k][r] != 0).collect();
            if nonzero.len() <= 1 {
                break;
            }
            let p = *nonzero
                .iter()
                .min_by_key(|&&k| columns[k][r].abs())
                .expect("nonzero");
            for &q in &nonzero {
                if q != p {
                    let f = columns[q][r] / columns[p][r];
                    let pivot = columns[p];
                    for k in 0..3 {
                        columns[q][k] -= f * pivot[k];
                    }
                }
            }
        }
        let p = (0..columns.len()).find(|&k| columns[k][r] != 0)?;
        basis.push(columns.remove(p));
    }
    let mut m = M3::from_fn(|i, j| basis[j][i] as f64 / index as f64);
    if m.determinant() < 0.0 {
        m.set_column(2, &(-m.column(2)));
    }
    ((m.determinant() * index as f64 - 1.0).abs() < 1e-9).then_some(m)
}
