use crate::linalg::{M3, V3};
use crate::score::{self, BondSource, Direction, Environment, Settings};

pub(crate) fn four_atom_pair() -> (Environment, Environment) {
    let l = M3::identity() * 20.0;
    let p = vec![
        V3::new(2.0, 2.0, 2.0),
        V3::new(3.0, 2.0, 2.0),
        V3::new(2.0, 3.0, 2.0),
        V3::new(2.0, 2.0, 3.0),
    ];
    let q = vec![
        V3::new(2.0, 2.0, 2.0),
        V3::new(3.1, 2.0, 2.0),
        V3::new(2.0, 2.9, 2.1),
        V3::new(2.0, 2.0, 3.1),
    ];
    let elements: Vec<_> = ["N", "C", "C", "O"].iter().map(|s| s.to_string()).collect();
    let build = |points: Vec<V3>| {
        score::build_environment(
            &points.iter().map(|p| p / 20.0).collect::<Vec<_>>(),
            l,
            &elements,
            BondSource::Given(&[(0, 1, [0; 3]), (0, 2, [0; 3]), (0, 3, [0; 3])]),
            false,
            1024,
            100_000,
        )
        .unwrap()
    };
    (build(p), build(q))
}

/// One argon atom at the centre of a cell with a = b = 10 A and a short c axis, so a shell of three
/// is the anchor at (5, 5, c / 2) and its two neighbours along c, on one line.
pub(crate) fn atom_column(c: f64) -> Environment {
    let l = M3::from_diagonal(&V3::new(10.0, 10.0, c));
    score::build_environment(
        &[V3::new(0.5, 0.5, 0.5)],
        l,
        &["Ar".to_string()],
        BondSource::Given(&[]),
        false,
        1024,
        100_000,
    )
    .unwrap()
}

/// Argon atoms in a zigzag along c: a cell with a = b = 10 A and c = 4 A holds one atom at
/// (5, 5, 1) and one at (5, 5.5, 3). Its shells span a plane, while the shells of
/// atom_column(2.0) lie on the line x = y = 5, so a fit of one to the other leaves the spin about
/// that line free.
pub(crate) fn atom_zigzag() -> Environment {
    let l = M3::from_diagonal(&V3::new(10.0, 10.0, 4.0));
    score::build_environment(
        &[V3::new(0.5, 0.5, 0.25), V3::new(0.5, 0.55, 0.75)],
        l,
        &["Ar".to_string(), "Ar".to_string()],
        BondSource::Given(&[]),
        false,
        1024,
        100_000,
    )
    .unwrap()
}

/// Return the pose that turns the input-frame pose (r, t) further by angle about the line of the
/// atoms of atom_column: the c axis through (5, 5, 0).
pub(crate) fn spin_about_column(r: &M3, t: &V3, angle: f64) -> (M3, V3) {
    let s = nalgebra::Rotation3::from_axis_angle(&V3::z_axis(), angle).into_inner();
    let point = V3::new(5.0, 5.0, 0.0);
    (s * r, s * (t - point) + point)
}

/// A start for atom_zigzag in atom_column(2.0), between the input frames: a turn of 0.1 rad about
/// the a axis through the source atom at (5, 5, 1), then a shift of (0.1, -0.2, 0.3) A.
pub(crate) fn zigzag_start() -> (M3, V3) {
    let r = nalgebra::Rotation3::from_axis_angle(&V3::x_axis(), 0.1).into_inner();
    let atom = V3::new(5.0, 5.0, 1.0);
    (r, atom - r * atom + V3::new(0.1, -0.2, 0.3))
}

/// The search of atom_column(4.0) in atom_column(4.4) for a shell of three, with a 2 A cap. Its
/// collinear shell fits best with the anchor on its copy (0.4 A off at either end), and the pose
/// that column_start returns moves every atom 0.2 A further along c.
pub(crate) fn column_settings() -> Settings {
    settings(3, 4, 2.0)
}

/// The pose 0.2 A past the best one along c: the anchor at 2.4 against its copy at 2.2. It is a
/// shift of 0.4 A along c between the input frames, returned between the canonical frames of the
/// source src and the target tgt, which the search works in.
pub(crate) fn column_start(src: &Environment, tgt: &Environment) -> (M3, V3) {
    canonical_pose(src, tgt, &M3::identity(), &V3::new(0.0, 0.0, 0.4))
}

/// Map a pose (r, t) between the input frames of src and tgt to the pose between their canonical
/// frames: the inverse of score::input_pose.
pub(crate) fn canonical_pose(src: &Environment, tgt: &Environment, r: &M3, t: &V3) -> (M3, V3) {
    let ((qs, cs), (qt, ct)) = (src.to_input, tgt.to_input);
    (qt.transpose() * r * qs, qt.transpose() * (r * cs + t - ct))
}

/// The tolerance of a column RMSD. The builder rounds the 4.4 A cell edge to a multiple of
/// CELL_STEP, which moves the neighbours of the anchor by up to half a step, and an RMSD, fitted
/// or not, moves by at most the largest displacement of its atoms.
pub(crate) const COLUMN_TOL: f64 = crate::canonical::CELL_STEP;

/// The RMSD of the column at column_start, with its atoms 0.2, 0.2 and 0.6 A off.
pub(crate) fn column_start_rmsd() -> f64 {
    ((0.04 + 0.04 + 0.36) / 3.0f64).sqrt()
}

/// The RMSD of the column at the best pose, with its atoms 0, 0.4 and 0.4 A off.
pub(crate) fn column_best_rmsd() -> f64 {
    ((0.16 + 0.16) / 3.0f64).sqrt()
}

pub(crate) fn settings(m: usize, k: usize, cap: f64) -> Settings {
    Settings {
        m,
        lam: cap,
        descent_iters: 8,
        pose_dedup_angle: 1.0,
        pose_dedup_trans: 0.1,
        descent_candcap: 3,
        allow_inversion: false,
        n_random: 384,
        seed_num_wl: 32,
        seed_num_triangle: 4,
        seed_prefilter: 96,
        seed_prefilter_iters: 1,
        seed_refine_iters: 3,
        seed_refine_min_wl: k,
        outer_max_iters: 96,
        outer_patience: 48,
        probe_exhaustiveness: 8,
        rng: 0,
        iso_vf2_node_cap: 100_000,
        direction: Direction::Both,
    }
}
