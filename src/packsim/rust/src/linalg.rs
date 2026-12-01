//! Rigid fits use quaternions when the optimum is determined. Degenerate fits preserve the
//! unconstrained part of the starting rotation. The SVD fallback
//! sorts singular values explicitly because nalgebra can return nearly equal values out of
//! order after rounding. Reflection correction needs the smallest one.

use nalgebra::{Matrix3, Vector3};

pub type V3 = Vector3<f64>;
pub type M3 = Matrix3<f64>;

/// The RMSD within which a fit counts as determined, in A. Coordinates in crystal structures
/// are rarely known better than about 1e-3 A, so a part of the rotation that cannot change the
/// RMSD by more than this is treated as free rather than fitted to noise.
pub(crate) const RMSD_PRECISION: f64 = 1e-3;

/// A singular value of a cross-covariance (or the gap s2 - s3) counts as zero, leaving part of
/// the rotation free, if it is at most this many A^2 per unit of total weight. Against the
/// optimum, each free choice in fit_covariance raises the SSD by at most 12 times the value it
/// treats as zero: 12 s1 when it keeps r0, 8 s2 for a line, 4 s3 for the handedness and
/// 4 (s2 - s3) for a tie. The weighted mean squared deviation then rises by at most
/// RMSD_PRECISION^2, and the RMSD by at most RMSD_PRECISION. Rounding leaves about 1e-13 A^2 per
/// unit weight.
pub(crate) const FREE: f64 = RMSD_PRECISION * RMSD_PRECISION / 12.0;

/// Minimise weighted squared distance using the weighted centroids pbar and qbar. A singular
/// value or gap at most FREE times total weight counts as zero. If reflections are forbidden,
/// the starting rotation must be proper.
///
/// Fit the centred cross-covariance h = sum w_i (p_i - pbar) (q_i - qbar)^T. Preserve the
/// starting rotation r0 wherever the data leave it free. Coincident points leave all of r0
/// free, a line leaves its spin free, and a plane leaves its handedness free when reflections
/// are allowed. A proper fit to a reflection also leaves a spin free when the two smaller
/// singular values tie.
pub(crate) fn fit_covariance(
    h: &M3,
    pbar: V3,
    qbar: V3,
    weight: f64,
    allow_improper: bool,
    r0: &M3,
) -> (M3, V3) {
    assert!(
        allow_improper || r0.determinant() > 0.0,
        "a proper fit needs a proper r0"
    );
    let tol = FREE * weight;
    let r = fast_fit(h, tol, allow_improper).unwrap_or_else(|| svd_fit(h, tol, allow_improper, r0));
    (r, qbar - r * pbar)
}

/// Return the quaternion fit of h unless a free part of the rotation is possible, else None.
/// The screen needs no SVD: |h| <= sqrt(3) s1, |cof h| / |h| <= sqrt(3) s2 and
/// |det h| / |cof h| <= s3, so every zero singular value fails it, and quaternion_fit refuses a
/// possible tie.
fn fast_fit(h: &M3, tol: f64, allow_improper: bool) -> Option<M3> {
    let norm = h.norm();
    let cofactor = cofactor_norm(h);
    let free = norm <= 3f64.sqrt() * tol
        || cofactor <= 3f64.sqrt() * tol * norm
        || (allow_improper && h.determinant().abs() <= tol * cofactor);
    if free {
        None
    } else {
        quaternion_fit(h, allow_improper, tol)
    }
}

fn svd_fit(h: &M3, tol: f64, allow_improper: bool, r0: &M3) -> M3 {
    let (u, s, v) = svd3_descending(h);
    if s[0] <= tol {
        return *r0;
    }
    // h = s1 u1 v1^T + ..., and the SSD falls as (r u1) . v1 rises.
    let lay_first_axis = || least_rotation(&(r0 * u.column(0)), &v.column(0).into_owned()) * r0;
    if s[1] <= tol {
        return lay_first_axis();
    }
    let r = v * u.transpose();
    let opposite = |r: &M3, other: &M3| r.determinant() * other.determinant() < 0.0;
    let flip_third = || {
        let mut flipped = v;
        flipped.set_column(2, &(-v.column(2)));
        flipped * u.transpose()
    };
    if allow_improper {
        // Both handednesses reach s1 + s2 when s3 is zero, so match r0.
        return if s[2] <= tol && opposite(&r, r0) {
            flip_third()
        } else {
            r
        };
    }
    if r.determinant() > 0.0 {
        return r;
    }
    // A proper fit reaches s1 + s2 - s3 by flipping the third singular direction. If s2 = s3,
    // every proper rotation that lays u1 on v1 reaches it.
    if s[1] - s[2] <= tol {
        lay_first_axis()
    } else {
        flip_third()
    }
}

/// Return the Frobenius norm of the cofactor matrix of h, whose entries are its 2 x 2 minors.
/// Its square is s1^2 s2^2 + s1^2 s3^2 + s2^2 s3^2 for the singular values of h.
fn cofactor_norm(h: &M3) -> f64 {
    const PAIRS: [(usize, usize); 3] = [(1, 2), (0, 2), (0, 1)];
    let mut sum = 0.0;
    for (a, b) in PAIRS {
        for (c, d) in PAIRS {
            let minor = h[(a, c)] * h[(b, d)] - h[(a, d)] * h[(b, c)];
            sum += minor * minor;
        }
    }
    sum.sqrt()
}

/// Use Theobald's quaternion characteristic-polynomial fit (2005, doi:10.1107/S0108767305015266).
/// Check the adjugate eigenvector's residual and fall back to SVD if the fit cannot be certified.
/// Also return None if the top eigenvalue may be within 2 tol of the next one, which leaves part
/// of the rotation free (fit_covariance).
fn quaternion_fit(h: &M3, allow_improper: bool, tol: f64) -> Option<M3> {
    let scale = h.abs().max();
    if !scale.is_finite() || scale < 1e-100 {
        return None;
    }
    let tol = tol / scale;
    let mut a = h / scale;
    // Reflect a target axis to turn an allowed improper optimum into a proper fit. Undo the
    // reflection on the corresponding row of the fitted matrix.
    let reflect = allow_improper && a.determinant() < 0.0;
    if reflect {
        a.set_column(0, &(-a.column(0)));
    }
    let (xx, xy, xz, yx, yy, yz, zx, zy, zz) = (
        a[(0, 0)],
        a[(0, 1)],
        a[(0, 2)],
        a[(1, 0)],
        a[(1, 1)],
        a[(1, 2)],
        a[(2, 0)],
        a[(2, 1)],
        a[(2, 2)],
    );
    let k = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, xz + zx],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, xz + zx, yz + zy, zz - xx - yy],
    ];
    let minor = |m: &[[f64; 4]; 4], row: usize, col: usize| {
        const KEEP: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
        let [a, b, c] = KEEP[row];
        let [x, y, z] = KEEP[col];
        let v = [
            m[a][x], m[a][y], m[a][z], m[b][x], m[b][y], m[b][z], m[c][x], m[c][y], m[c][z],
        ];
        v[0] * (v[4] * v[8] - v[5] * v[7]) - v[1] * (v[3] * v[8] - v[5] * v[6])
            + v[2] * (v[3] * v[7] - v[4] * v[6])
    };
    let norm2 = a.norm_squared();
    // det(lambda I - K) = lambda^4 + c2*lambda^2 + c1*lambda + c0.
    let c2 = -2.0 * norm2;
    let c1 = -8.0 * a.determinant();
    let c0 = k[0][0] * minor(&k, 0, 0) - k[0][1] * minor(&k, 0, 1) + k[0][2] * minor(&k, 0, 2)
        - k[0][3] * minor(&k, 0, 3);
    // The nuclear norm bounds the largest eigenvalue by sqrt(3)*||A||_F for scaled covariance A.
    let mut lambda = (3.0 * norm2).sqrt();
    let mut converged = false;
    for _ in 0..24 {
        let l2 = lambda * lambda;
        let value = (l2 + c2) * l2 + c1 * lambda + c0;
        let derivative = (4.0 * l2 + 2.0 * c2) * lambda + c1;
        if derivative.abs() < 1e-12 {
            return None;
        }
        let step = value / derivative;
        lambda -= step;
        if !lambda.is_finite() {
            return None;
        }
        if step.abs() < 1e-13 * (1.0 + lambda.abs()) {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }
    // The derivative at the top eigenvalue is the product of its gaps to the other three. The
    // eigenvalues are sums s1 +- s2 +- s3 of the singular values of a, with the top one at least
    // s1, so each gap is at most 4 lambda and a gap of at most 2 tol gives a derivative of at
    // most 32 tol lambda^2.
    let l2 = lambda * lambda;
    if ((4.0 * l2 + 2.0 * c2) * lambda + c1).abs() <= 32.0 * tol * l2 {
        return None;
    }
    let mut m = k;
    for (i, row) in m.iter_mut().enumerate() {
        row[i] -= lambda;
    }
    // At a simple eigenvalue the adjugate is proportional to q*q^T. Choose the column with the
    // largest diagonal magnitude to reduce cancellation.
    let diag = [
        minor(&m, 0, 0),
        minor(&m, 1, 1),
        minor(&m, 2, 2),
        minor(&m, 3, 3),
    ];
    let pick = (0..4)
        .max_by(|&i, &j| diag[i].abs().total_cmp(&diag[j].abs()))
        .expect("a quaternion has four components");
    let mut q = [0.0; 4];
    for (j, x) in q.iter_mut().enumerate() {
        *x = if j == pick {
            diag[j]
        } else {
            minor(&m, pick, j) * if (pick + j) % 2 == 0 { 1.0 } else { -1.0 }
        };
    }
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm < 1e-10 {
        return None;
    }
    for x in &mut q {
        *x /= norm;
    }
    let residual: f64 = m
        .iter()
        .map(|row| row.iter().zip(q).map(|(a, b)| a * b).sum::<f64>().powi(2))
        .sum();
    if residual > 1e-20 * (1.0 + lambda * lambda) {
        return None;
    }
    let [w, x, y, z] = q;
    let mut r = quaternion_matrix(w, x, y, z);
    if reflect {
        r.set_row(0, &(-r.row(0)));
    }
    Some(r)
}

pub(crate) fn quaternion_matrix(w: f64, x: f64, y: f64, z: f64) -> M3 {
    M3::new(
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    )
}

/// Return U, the singular values and V of h = U diag(s) V^T, with s in descending order.
fn svd3_descending(h: &M3) -> (M3, [f64; 3], M3) {
    let svd = h.svd(true, true);
    let u = svd.u.expect("U was requested");
    let v = svd.v_t.expect("V^T was requested").transpose();
    let s = svd.singular_values;

    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap_or(std::cmp::Ordering::Equal));
    if order == [0, 1, 2] {
        return (u, [s[0], s[1], s[2]], v);
    }
    let mut u_sorted = M3::zeros();
    let mut v_sorted = M3::zeros();
    for (dst, &src) in order.iter().enumerate() {
        u_sorted.set_column(dst, &u.column(src));
        v_sorted.set_column(dst, &v.column(src));
    }
    (u_sorted, order.map(|k| s[k]), v_sorted)
}

/// Minimize sum ||r p + t - q||^2. Supply equally many source and target points and at least
/// one pair. The fit can include a reflection when allow_improper is true. Keep from r0 what the
/// points leave free (fit_covariance).
///
/// # Panics
///
/// Panics for empty point sets or unequal point counts.
#[must_use]
pub fn kabsch(p: &[V3], q: &[V3], allow_improper: bool, r0: &M3) -> (M3, V3) {
    assert_eq!(
        p.len(),
        q.len(),
        "kabsch needs as many target points as source points"
    );
    assert!(!p.is_empty(), "kabsch needs at least one point pair");
    let n = p.len() as f64;
    let pbar: V3 = p.iter().sum::<V3>() / n;
    let qbar: V3 = q.iter().sum::<V3>() / n;
    let mut h = M3::zeros();
    for (a, b) in p.iter().zip(q) {
        h += (a - pbar) * (b - qbar).transpose();
    }
    fit_covariance(&h, pbar, qbar, n, allow_improper, r0)
}

/// Minimize sum w_i ||r p_i + t - q_i||^2. Supply a weight per point pair and a positive total.
/// The coarse fit weights each centroid by its molecule's atom count, as the score does.
/// The fit can include a reflection when allow_improper is true. Keep from r0 what the points
/// leave free (fit_covariance).
///
/// # Panics
///
/// Panics if the point and weight counts differ, or if the total weight is non-finite or non-positive.
#[must_use]
pub fn weighted_kabsch(p: &[V3], q: &[V3], w: &[f64], allow_improper: bool, r0: &M3) -> (M3, V3) {
    assert_eq!(
        p.len(),
        q.len(),
        "weighted_kabsch needs as many target points as source points"
    );
    assert_eq!(
        p.len(),
        w.len(),
        "weighted_kabsch needs one weight per point pair"
    );
    let total: f64 = w.iter().sum();
    assert!(
        total.is_finite() && total > 0.0,
        "weighted_kabsch needs positive finite total weight"
    );
    let pbar: V3 = p.iter().zip(w).map(|(x, &wi)| x * wi).sum::<V3>() / total;
    let qbar: V3 = q.iter().zip(w).map(|(x, &wi)| x * wi).sum::<V3>() / total;
    let mut h = M3::zeros();
    for ((a, b), &wi) in p.iter().zip(q).zip(w) {
        h += wi * (a - pbar) * (b - qbar).transpose();
    }
    fit_covariance(&h, pbar, qbar, total, allow_improper, r0)
}

/// Reuse weighted source terms when ICP changes only the target assignments. Preserve the
/// accumulation and multiplication order of the direct weighted fit.
pub(crate) struct WeightedFitSource {
    total: f64,
    pbar: V3,
    centered: Vec<V3>,
}

impl WeightedFitSource {
    pub(crate) fn new(p: &[V3], w: &[f64]) -> Self {
        let total: f64 = w.iter().sum();
        let pbar = p.iter().zip(w).map(|(x, &wi)| x * wi).sum::<V3>() / total;
        let centered = p.iter().zip(w).map(|(a, &wi)| wi * (a - pbar)).collect();
        Self {
            total,
            pbar,
            centered,
        }
    }

    pub(crate) fn fit(&self, q: &[V3], w: &[f64], allow_improper: bool, r0: &M3) -> (M3, V3) {
        let qbar = q.iter().zip(w).map(|(x, &wi)| x * wi).sum::<V3>() / self.total;
        let mut h = M3::zeros();
        for (a, b) in self.centered.iter().zip(q) {
            h += a * (b - qbar).transpose();
        }
        fit_covariance(&h, self.pbar, qbar, self.total, allow_improper, r0)
    }
}

/// Accumulate a rigid fit of whole molecules from their centroids and atom covariances. Each
/// molecule adds n p q^T + c, where p and q are its source and target centroids relative to the
/// two origins and c is the covariance of its centred atom pairs, so the fit minimizes the summed
/// atom SSD of the pairs.
pub(crate) struct MomentFit {
    origin: V3,
    target_origin: V3,
    psum: V3,
    qsum: V3,
    cross: M3,
    weight: f64,
}

impl MomentFit {
    pub(crate) fn new(origin: V3, target_origin: V3) -> Self {
        Self {
            origin,
            target_origin,
            psum: V3::zeros(),
            qsum: V3::zeros(),
            cross: M3::zeros(),
            weight: 0.0,
        }
    }

    pub(crate) fn add(&mut self, n: f64, c: V3, d: V3, covariance: &M3) {
        let (p, q) = (c - self.origin, d - self.target_origin);
        self.psum += n * p;
        self.qsum += n * q;
        self.cross += n * p * q.transpose() + covariance;
        self.weight += n;
    }

    pub(crate) fn weight(&self) -> f64 {
        self.weight
    }

    /// Fit the molecules added so far, keeping from r0 what they leave free (fit_covariance).
    /// Add at least one first.
    pub(crate) fn fit(&self, allow_improper: bool, r0: &M3) -> (M3, V3) {
        let h = self.cross - self.psum * self.qsum.transpose() / self.weight;
        fit_covariance(
            &h,
            self.origin + self.psum / self.weight,
            self.target_origin + self.qsum / self.weight,
            self.weight,
            allow_improper,
            r0,
        )
    }
}

/// Whether a refit from (r0, t0) to (r1, t1) leaves the pose where it is, up to rounding: the
/// rotation changes by less than 1e-10 in Frobenius norm and the translation by less than 1e-9 A.
/// A refit returns the same pose when its matches repeat, so every ICP stage stops at this test,
/// which costs one refit rather than a comparison of every match.
pub(crate) fn settled(r0: &M3, t0: &V3, r1: &M3, t1: &V3) -> bool {
    (r0 - r1).norm_squared() < 1e-20 && (t0 - t1).norm_squared() < 1e-18
}

/// Return the relative angle in degrees for two rotations of the same handedness.
#[must_use]
pub fn rotation_angle(r1: &M3, r2: &M3) -> f64 {
    let trace: f64 = r1.iter().zip(r2.iter()).map(|(a, b)| a * b).sum();
    (((trace - 1.0) / 2.0).clamp(-1.0, 1.0)).acos().to_degrees()
}

/// Compare cosines away from the threshold. Near a tie, use acos in degrees to preserve
/// the boundary decision. The caller can reuse angle_cos across pose pairs.
pub(crate) fn rotation_exceeds(r1: &M3, r2: &M3, angle: f64, angle_cos: f64) -> bool {
    let trace: f64 = r1.iter().zip(r2.iter()).map(|(a, b)| a * b).sum();
    let cosine = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    if (0.0..=180.0).contains(&angle) && (cosine - angle_cos).abs() > 1e-12 {
        cosine < angle_cos
    } else {
        cosine.acos().to_degrees() > angle
    }
}

/// Return the rotation by the least angle that carries unit vector x onto unit vector y. For
/// opposite vectors, turn by pi about an axis perpendicular to x. Otherwise reflect x to -x,
/// then reflect through the plane normal to x + y. Both reflections are exactly orthogonal, so
/// the product stays rigid near half a turn, where the usual 1 / (1 + cos) form does not.
fn least_rotation(x: &V3, y: &V3) -> M3 {
    let c = x.dot(y);
    if 1.0 + c <= 1e-12 {
        let e = if x.x.abs() <= x.y.abs() && x.x.abs() <= x.z.abs() {
            V3::x()
        } else if x.y.abs() <= x.z.abs() {
            V3::y()
        } else {
            V3::z()
        };
        let n = x.cross(&e).normalize();
        return 2.0 * n * n.transpose() - M3::identity();
    }
    let reflect = |n: V3| M3::identity() - 2.0 * n * n.transpose();
    reflect((x + y).normalize()) * reflect(x.normalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_pose_comparison_preserves_angular_boundaries() {
        for i in 0..10000 {
            let angle = i as f64 * 180.0 / 9999.0;
            let r = nalgebra::Rotation3::from_axis_angle(&V3::z_axis(), angle.to_radians())
                .into_inner();
            let measured = rotation_angle(&r, &M3::identity());
            for threshold in [
                0.0,
                0.1,
                2.0,
                90.0,
                180.0,
                -1.0,
                181.0,
                measured,
                measured - 1e-10,
                measured + 1e-10,
                f64::NAN,
                f64::INFINITY,
            ] {
                assert_eq!(
                    rotation_exceeds(&r, &M3::identity(), threshold, threshold.to_radians().cos()),
                    measured > threshold,
                    "angle={angle}, threshold={threshold}"
                );
            }
        }
    }

    #[test]
    fn quaternion_fit_agrees_with_svd_including_singular_cases() {
        let mut state = 29u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / 9007199254740992.0 - 0.5
        };
        let mut accepted = 0;
        for case in 0..5000 {
            let mut h = M3::from_fn(|_, _| draw());
            if case % 3 == 0 {
                h.set_column(2, &V3::zeros());
            }
            if case % 7 == 0 {
                h.set_column(1, &V3::zeros());
            }
            if case % 19 == 0 {
                h = M3::identity() * draw();
            }
            h *= [1e-90, 1.0, 1e90][case % 3];
            for improper in [false, true] {
                let (u, _, v) = svd3_descending(&h);
                let mut expected = v * u.transpose();
                if !improper && expected.determinant() < 0.0 {
                    let mut v = v;
                    v.set_column(2, &(-v.column(2)));
                    expected = v * u.transpose();
                }
                if let Some(actual) = quaternion_fit(&h, improper, 0.0) {
                    accepted += 1;
                    assert!(
                        ((actual * h).trace() - (expected * h).trace()).abs() < 1e-9 * h.norm()
                    );
                    assert!((actual * actual.transpose() - M3::identity()).norm() < 1e-12);
                    if !improper {
                        assert!(actual.determinant() > 0.0);
                    }
                }
            }
        }
        assert!(accepted > 7000, "only {accepted} fits accepted");
    }

    #[test]
    fn prepared_weighted_fits_preserve_every_output_bit() {
        let mut state = 17u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / 9007199254740992.0
        };
        for n in [3, 4, 15, 48, 129] {
            let p: Vec<_> = (0..n)
                .map(|_| V3::new(draw(), draw(), draw()) * 20.0)
                .collect();
            let w: Vec<_> = (0..n).map(|_| 0.5 + draw() * 5.0).collect();
            let prepared = WeightedFitSource::new(&p, &w);
            for _ in 0..100 {
                let q: Vec<_> = (0..n)
                    .map(|_| V3::new(draw(), draw(), draw()) * 20.0)
                    .collect();
                for improper in [false, true] {
                    let expected = weighted_kabsch(&p, &q, &w, improper, &M3::identity());
                    let actual = prepared.fit(&q, &w, improper, &M3::identity());
                    assert!(
                        expected
                            .0
                            .iter()
                            .zip(actual.0.iter())
                            .chain(expected.1.iter().zip(actual.1.iter()))
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn kabsch_recovers_rotation() {
        let p = vec![
            V3::new(0.0, 0.0, 0.0),
            V3::new(1.0, 0.0, 0.0),
            V3::new(0.0, 1.5, 0.0),
            V3::new(0.3, 0.2, 2.0),
        ];
        let angle: f64 = 0.7;
        let r_true = M3::new(
            angle.cos(),
            -angle.sin(),
            0.0,
            angle.sin(),
            angle.cos(),
            0.0,
            0.0,
            0.0,
            1.0,
        );
        let t_true = V3::new(1.0, -2.0, 0.5);
        let q: Vec<V3> = p.iter().map(|x| r_true * x + t_true).collect();
        let (r, t) = kabsch(&p, &q, false, &M3::identity());
        assert!((r - r_true).norm() < 1e-10);
        assert!((t - t_true).norm() < 1e-10);
        assert!(r.determinant() > 0.0);
        // Near 1, acos resolves angles only down to about sqrt(machine epsilon) radians.
        // The 1e-4 degree tolerance allows for that loss of precision.
        assert!(rotation_angle(&r, &r_true) < 1e-4);
    }

    #[test]
    fn kabsch_allows_reflection_when_requested() {
        let p = vec![
            V3::new(0.0, 0.0, 0.0),
            V3::new(1.0, 0.0, 0.0),
            V3::new(0.0, 1.5, 0.0),
            V3::new(0.3, 0.2, 2.0),
        ];
        let mirror = M3::new(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        let q: Vec<V3> = p.iter().map(|x| mirror * x).collect();
        let (r, t) = kabsch(&p, &q, true, &M3::identity());
        assert!((r - mirror).norm() < 1e-10);
        assert!(t.norm() < 1e-10);
        assert!(r.determinant() < 0.0);
    }

    fn random_rotation(draw: &mut impl FnMut() -> f64) -> M3 {
        let q = nalgebra::Vector4::new(draw(), draw(), draw(), draw()).normalize();
        quaternion_matrix(q[0], q[1], q[2], q[3])
    }

    fn weighted_ssd(r: &M3, t: &V3, p: &[V3], q: &[V3], w: &[f64]) -> f64 {
        p.iter()
            .zip(q)
            .zip(w)
            .map(|((a, b), wi)| wi * (r * a + t - b).norm_squared())
            .sum()
    }

    fn draws(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / 9007199254740992.0 - 0.5
        }
    }

    fn sampled_ssd(p: &[V3], q: &[V3], w: &[f64], draw: &mut impl FnMut() -> f64) -> f64 {
        let total: f64 = w.iter().sum();
        let pbar = p.iter().zip(w).map(|(x, wi)| x * *wi).sum::<V3>() / total;
        let qbar = q.iter().zip(w).map(|(x, wi)| x * *wi).sum::<V3>() / total;
        (0..50)
            .map(|_| {
                let other = random_rotation(draw);
                weighted_ssd(&other, &(qbar - other * pbar), p, q, w)
            })
            .fold(f64::INFINITY, f64::min)
    }

    fn spin(axis: V3, angle: f64) -> M3 {
        nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axis), angle)
            .into_inner()
    }

    #[test]
    fn a_source_line_fit_is_optimal_and_keeps_the_spin_and_handedness() {
        let mut draw = draws(7);
        for case in 0..500 {
            // The line runs in a general direction, whose rounded points the earlier test on the
            // point spread passed as planar.
            let axis = V3::new(draw(), draw(), draw()).normalize();
            let origin = V3::new(draw(), draw(), draw()) * 10.0;
            let n = 2 + case % 4;
            let p: Vec<V3> = (0..n).map(|_| origin + 4.0 * draw() * axis).collect();
            let q: Vec<V3> = (0..n)
                .map(|_| V3::new(draw(), draw(), draw()) * 5.0)
                .collect();
            let w: Vec<f64> = (0..n).map(|_| 1.0 + (draw() + 0.5) * 9.0).collect();
            let mut r0 = random_rotation(&mut draw);
            if case % 2 == 1 {
                r0.set_row(0, &(-r0.row(0)));
            }
            let (r, t) = weighted_kabsch(&p, &q, &w, case % 4 != 0, &r0);
            let ssd = weighted_ssd(&r, &t, &p, &q, &w);

            let best = sampled_ssd(&p, &q, &w, &mut draw);
            assert!(
                ssd <= best + 1e-9 * (1.0 + best),
                "case {case}: {ssd} > {best}"
            );
            // Bug caught: a full fit picks an arbitrary spin and handedness. Spinning r0 about
            // where the axis lands must spin the fit with it.
            assert!(
                (r.determinant() - r0.determinant()).abs() < 1e-12,
                "case {case}: handedness changed"
            );
            let turn = spin(r * axis, 0.7);
            let (spun, _) = weighted_kabsch(&p, &q, &w, case % 4 != 0, &(turn * r0));
            assert!(
                (spun - turn * r).norm() < 1e-9,
                "case {case}: the spin of r0 was not kept"
            );
            assert!((r * r.transpose() - M3::identity()).norm() < 1e-12);
        }
    }

    #[test]
    fn a_target_line_fit_is_optimal_and_keeps_the_spin() {
        let mut draw = draws(11);
        for case in 0..300 {
            let direction = V3::new(draw(), draw(), draw()).normalize();
            let origin = V3::new(draw(), draw(), draw()) * 10.0;
            let n = 3 + case % 4;
            // The source is a general cloud and the target lies on a line, so the fit fixes only
            // where one source axis goes.
            let p: Vec<V3> = (0..n)
                .map(|_| V3::new(draw(), draw(), draw()) * 5.0)
                .collect();
            let q: Vec<V3> = (0..n).map(|_| origin + 4.0 * draw() * direction).collect();
            let w: Vec<f64> = (0..n).map(|_| 1.0 + (draw() + 0.5) * 9.0).collect();
            let r0 = random_rotation(&mut draw);
            let (r, t) = weighted_kabsch(&p, &q, &w, false, &r0);
            let ssd = weighted_ssd(&r, &t, &p, &q, &w);
            let best = sampled_ssd(&p, &q, &w, &mut draw);
            assert!(
                ssd <= best + 1e-9 * (1.0 + best),
                "case {case}: {ssd} > {best}"
            );
            // Bug caught: the fit tested only the source for degeneracy, so a planar source got a
            // full fit that spins it arbitrarily about the target line.
            let turn = spin(direction, 0.7);
            let (spun, _) = weighted_kabsch(&p, &q, &w, false, &(turn * r0));
            assert!(
                (spun - turn * r).norm() < 1e-9,
                "case {case}: the spin of r0 was not kept"
            );
            assert!((r * r.transpose() - M3::identity()).norm() < 1e-12);
            assert!((r.determinant() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn a_planar_fit_with_a_reflection_keeps_the_handedness() {
        let mut draw = draws(13);
        for case in 0..300 {
            // Both clouds lie in planes, so the best proper and improper fits score the same.
            let flat = |draw: &mut dyn FnMut() -> f64| V3::new(draw(), draw(), 0.0) * 6.0;
            let n = 3 + case % 4;
            let p: Vec<V3> = (0..n).map(|_| flat(&mut draw)).collect();
            let tilt = random_rotation(&mut draw);
            let q: Vec<V3> = (0..n).map(|_| tilt * flat(&mut draw)).collect();
            let w = vec![1.0; n];
            let mut r0 = random_rotation(&mut draw);
            if case % 2 == 1 {
                r0.set_row(0, &(-r0.row(0)));
            }
            let (r, t) = weighted_kabsch(&p, &q, &w, true, &r0);
            let ssd = weighted_ssd(&r, &t, &p, &q, &w);
            // Bug caught: the sign of a rounded zero determinant chose the handedness.
            assert!(
                r.determinant() * r0.determinant() > 0.0,
                "case {case}: handedness changed"
            );
            let (proper, t_proper) = weighted_kabsch(&p, &q, &w, false, &M3::identity());
            let ssd_proper = weighted_ssd(&proper, &t_proper, &p, &q, &w);
            assert!(
                (ssd - ssd_proper).abs() < 1e-9 * (1.0 + ssd),
                "case {case}: {ssd} vs {ssd_proper}"
            );
            let best = sampled_ssd(&p, &q, &w, &mut draw);
            assert!(
                ssd <= best + 1e-9 * (1.0 + best),
                "case {case}: {ssd} > {best}"
            );
        }
    }

    #[test]
    fn the_screen_sends_every_free_singular_value_to_the_free_fit() {
        // Build h with chosen singular values around the threshold, with general u and v, so the
        // screen's bounds decide. Bug caught: a screen bound short by sqrt(3) sends a free part
        // to the full fit, which ignores r0.
        let mut draw = draws(19);
        let (weight, tol) = (2.5, FREE * 2.5);
        for case in 0..600 {
            let (u, v) = (random_rotation(&mut draw), random_rotation(&mut draw));
            let which = case % 3;
            let factor = if case % 2 == 0 { 0.999 } else { 1.001 };
            let mut s = [3.0, 2.0, 0.5];
            for k in which..3 {
                s[k] = tol * factor * [1.0, 0.5, 0.25][k - which];
            }
            let level = if factor < 1.0 { which } else { which + 1 };
            let h = u * M3::from_diagonal(&V3::from(s)) * v.transpose();
            let r0 = random_rotation(&mut draw);
            // Change r0 in the part that level leaves free: any turn, a spin about the target
            // direction of the first singular pair, or a reflection of the third.
            let turn = match level {
                1 => spin(v.column(0).into_owned(), 0.7),
                2 => v * M3::from_diagonal(&V3::new(1.0, 1.0, -1.0)) * v.transpose(),
                _ => random_rotation(&mut draw),
            };
            let (r, _) = fit_covariance(&h, V3::zeros(), V3::zeros(), weight, true, &r0);
            let (moved, _) =
                fit_covariance(&h, V3::zeros(), V3::zeros(), weight, true, &(turn * r0));
            if level < 2 {
                assert!(
                    (moved - turn * r).norm() < 1e-9,
                    "case {case}: s = {s:?} did not keep r0"
                );
            } else if level == 2 {
                // Rounding of about 1e-16 * s1 turns the third singular direction by up to
                // 1e-16 * s1 / (s2 - s3), about 1e-6 here, so compare the handedness and the fit.
                assert!(
                    r.determinant() * r0.determinant() > 0.0,
                    "case {case}: s = {s:?} changed the handedness"
                );
                assert!(
                    moved.determinant() * r0.determinant() < 0.0,
                    "case {case}: s = {s:?} ignored the reflection"
                );
                // The two handednesses differ in tr(r h) by 2 s3, at most 2 tol.
                let gap = ((moved * h).trace() - (r * h).trace()).abs();
                assert!(
                    gap <= 2.0 * tol + 1e-12,
                    "case {case}: s = {s:?} fits differ by {gap}"
                );
            } else {
                assert!(
                    (moved - r).norm() < 1e-9,
                    "case {case}: s = {s:?} depends on r0"
                );
            }
        }
    }

    #[test]
    fn a_proper_fit_with_tied_corrected_values_keeps_the_spin() {
        // h = U diag(3, 2, 2 - g) V^T with det(V U^T) < 0: the proper optimum flips the third
        // singular direction, and for g = 0 every spin about the first axis reaches it. Bug caught:
        // the quaternion fit and the flipped SVD pick that spin by rounding.
        let mut draw = draws(23);
        for case in 0..400 {
            // A large weight widens the threshold, so Newton's iteration converges on the near
            // double eigenvalue and only the tie screen of quaternion_fit refuses it.
            let weight = if case % 4 < 2 { 2.5 } else { 1e6 };
            let tol = FREE * weight;
            let u = random_rotation(&mut draw);
            let v = random_rotation(&mut draw) * M3::from_diagonal(&V3::new(1.0, 1.0, -1.0));
            let gap = tol * if case % 2 == 0 { 0.999 } else { 1.001 };
            let h = u * M3::from_diagonal(&V3::new(3.0, 2.0, 2.0 - gap)) * v.transpose();
            let r0 = random_rotation(&mut draw);
            let turn = spin(v.column(0).into_owned(), 0.7);
            let (r, _) = fit_covariance(&h, V3::zeros(), V3::zeros(), weight, false, &r0);
            let (moved, _) =
                fit_covariance(&h, V3::zeros(), V3::zeros(), weight, false, &(turn * r0));
            assert!(
                (r.determinant() - 1.0).abs() < 1e-12
                    && (r * u.column(0) - v.column(0)).norm() < 1e-9,
                "case {case}: the first axis is not laid on its target"
            );
            if case % 2 == 0 {
                assert!(
                    (moved - turn * r).norm() < 1e-9,
                    "case {case}: the spin of r0 was not kept"
                );
            } else {
                assert!(
                    (moved - r).norm() < 1e-9,
                    "case {case}: the fit depends on r0"
                );
            }
        }
    }

    #[test]
    fn a_free_choice_raises_the_mean_squared_deviation_by_at_most_the_precision_squared() {
        // Bend a target line by small offsets so that s2 falls on either side of the threshold,
        // and compare with the optimum from nalgebra's SVD. Bug caught: a threshold too loose for
        // its stated bound, which lets a free choice cost more than RMSD_PRECISION.
        let mut draw = draws(29);
        let mut largest = 0.0f64;
        for case in 0..2000 {
            let n = 3 + case % 5;
            let p: Vec<V3> = (0..n)
                .map(|_| V3::new(draw(), draw(), draw()) * 6.0)
                .collect();
            let direction = V3::new(draw(), draw(), draw()).normalize();
            let normal = direction
                .cross(&V3::new(draw(), draw(), draw()))
                .normalize();
            let bend = 10f64.powf(-8.0 + 4.0 * (draw() + 0.5));
            let q: Vec<V3> = (0..n)
                .map(|_| 4.0 * draw() * direction + bend * draw() * normal)
                .collect();
            let w: Vec<f64> = (0..n).map(|_| 1.0 + (draw() + 0.5) * 9.0).collect();
            let total: f64 = w.iter().sum();
            let r0 = random_rotation(&mut draw);
            let (r, t) = weighted_kabsch(&p, &q, &w, false, &r0);
            let pbar = p.iter().zip(&w).map(|(x, wi)| x * *wi).sum::<V3>() / total;
            let qbar = q.iter().zip(&w).map(|(x, wi)| x * *wi).sum::<V3>() / total;
            let h: M3 = p
                .iter()
                .zip(&q)
                .zip(&w)
                .map(|((a, b), wi)| *wi * (a - pbar) * (b - qbar).transpose())
                .sum();
            let svd = h.svd(true, true);
            let (su, mut sv) = (svd.u.unwrap(), svd.v_t.unwrap().transpose());
            if (sv * su.transpose()).determinant() < 0.0 {
                let weakest = svd.singular_values.imin();
                let flipped = -sv.column(weakest);
                sv.set_column(weakest, &flipped);
            }
            let best = sv * su.transpose();
            // The bound is on the mean squared deviation, which bounds the RMSD at any optimum.
            let msd = |r: &M3, t: &V3| weighted_ssd(r, t, &p, &q, &w) / total;
            let loss = msd(&r, &t) - msd(&best, &(qbar - best * pbar));
            let allowance = RMSD_PRECISION * RMSD_PRECISION;
            assert!(
                loss <= allowance * (1.0 + 1e-6),
                "case {case}: bend {bend} costs {loss}"
            );
            largest = largest.max(loss);
        }
        assert!(
            largest > 0.05 * RMSD_PRECISION * RMSD_PRECISION,
            "largest loss {largest}"
        );
    }

    #[test]
    fn a_line_fit_turns_an_opposite_axis_by_half_a_turn() {
        let p = [V3::new(-1.0, 0.0, 0.0), V3::new(1.0, 0.0, 0.0)];
        let q = [V3::new(3.0, 0.0, 0.0), V3::new(-3.0, 0.0, 0.0)];
        let (r, t) = weighted_kabsch(&p, &q, &[1.0, 1.0], false, &M3::identity());
        assert!(r.iter().all(|x| x.is_finite()));
        assert!((r * V3::x() + V3::x()).norm() < 1e-12);
        assert!((r.determinant() - 1.0).abs() < 1e-12);
        assert!((weighted_ssd(&r, &t, &p, &q, &[1.0, 1.0]) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn a_line_fit_stays_rigid_near_half_a_turn() {
        // Bug caught: least_rotation divided by 1 + cos, which rounding spoils just outside the
        // opposite-vector case, so the fit also scaled the line and scored below the rigid SSD.
        let p = [V3::new(-1.0, 0.0, 0.0), V3::new(1.0, 0.0, 0.0)];
        let tilt = V3::new(0.3, 0.9, -0.2).normalize();
        // 1 + cos falls from about 5e-5 to 5e-15, on both sides of the 1e-12 threshold.
        for delta in [1e-2, 1e-4, 1e-5, 1e-6, 2e-6, 1e-7] {
            let d = (-V3::x() + delta * tilt).normalize();
            let q = [-3.0 * d, 3.0 * d];
            let (r, t) = weighted_kabsch(&p, &q, &[1.0, 1.0], false, &M3::identity());
            // Each term below is exact for a rotation, so rounding is near 1e-16.
            assert!(
                (r * r.transpose() - M3::identity()).norm() < 1e-12,
                "delta {delta}: {:e}",
                (r * r.transpose() - M3::identity()).norm()
            );
            assert!(
                (r.determinant() - 1.0).abs() < 1e-12,
                "delta {delta}: det {}",
                r.determinant()
            );
            // A rigid fit leaves each point 2 apart from its target, so the SSD is 8.
            let ssd = weighted_ssd(&r, &t, &p, &q, &[1.0, 1.0]);
            assert!((ssd - 8.0).abs() < 1e-9, "delta {delta}: SSD {ssd}");
        }
    }

    #[test]
    fn a_fit_keeps_the_rotation_when_the_points_leave_it_free() {
        let r0 = quaternion_matrix(0.5, 0.5, -0.5, 0.5);
        // One point, a line paired with one target point, or a cloud paired with one target
        // point: every rotation is optimal.
        for (p, q) in [
            (vec![V3::new(1.0, 2.0, 3.0)], vec![V3::new(-4.0, 0.5, 2.0)]),
            (
                vec![V3::new(0.0, 0.0, 0.0), V3::new(0.0, 0.0, 2.0)],
                vec![V3::new(1.0, 1.0, 1.0); 2],
            ),
            (
                vec![
                    V3::new(0.0, 0.0, 0.0),
                    V3::new(2.0, 0.0, 0.0),
                    V3::new(0.0, 3.0, 1.0),
                ],
                vec![V3::new(30.1, 17.3, -9.7); 3],
            ),
        ] {
            let w = vec![1.0; p.len()];
            let (r, t) = weighted_kabsch(&p, &q, &w, false, &r0);
            assert_eq!(r, r0);
            let pbar = p.iter().sum::<V3>() / p.len() as f64;
            let qbar = q.iter().sum::<V3>() / q.len() as f64;
            assert!((r * pbar + t - qbar).norm() < 1e-12);
        }
    }
}
