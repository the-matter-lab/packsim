//! Build with `maturin develop --release --features profile` to collect elapsed time across
//! invocations and threads. Nested stages overlap. A probe followed by a full search times both.

use std::sync::atomic::{AtomicU64, Ordering};

pub const STAGES: [&str; 13] = [
    "env_bonds",
    "env_components",
    "env_templates",
    "env_automorphisms",
    "env_grid",
    "pair_iso_classes",
    "pair_shells",
    "seed_poses",
    "seed_prefilter",
    "seed_refine",
    "descend",
    "resolve",
    "env_canonical",
];

pub const ENV_BONDS: usize = 0;
pub const ENV_COMPONENTS: usize = 1;
pub const ENV_TEMPLATES: usize = 2;
pub const ENV_AUTOMORPHISMS: usize = 3;
pub const ENV_GRID: usize = 4;
pub const PAIR_ISO_CLASSES: usize = 5;
pub const PAIR_SHELLS: usize = 6;
pub const SEED_POSES: usize = 7;
pub const SEED_PREFILTER: usize = 8;
pub const SEED_REFINE: usize = 9;
pub const DESCEND: usize = 10;
pub const RESOLVE: usize = 11;
pub const ENV_CANONICAL: usize = 12;

static NANOS: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];

pub fn add(stage: usize, started: std::time::Instant) {
    NANOS[stage].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Read and clear each stage's accumulated seconds. An unprofiled build returns an empty list.
/// A profiled build returns every stage, including those with no recorded time.
pub fn take() -> Vec<(&'static str, f64)> {
    if !cfg!(feature = "profile") {
        return Vec::new();
    }
    STAGES
        .iter()
        .enumerate()
        .map(|(i, &name)| (name, NANOS[i].swap(0, Ordering::Relaxed) as f64 * 1e-9))
        .collect()
}

/// Measure elapsed time for $body. An outer timer includes time measured by any nested timer.
#[cfg(feature = "profile")]
#[macro_export]
macro_rules! timed {
    ($stage:expr, $body:expr) => {{
        let started = std::time::Instant::now();
        let out = $body;
        $crate::profile::add($stage, started);
        out
    }};
}

/// Keep $stage in the expansion so the compiler checks the stage name in an unprofiled build.
#[cfg(not(feature = "profile"))]
#[macro_export]
macro_rules! timed {
    ($stage:expr, $body:expr) => {{
        let _ = $stage;
        $body
    }};
}
