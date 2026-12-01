//! PackSim compares molecular shells in canonical cells and reports the winning overlay in the
//! caller's coordinate frames. Python handles CIF parsing and exposes the comparison settings
//! and results.

use pyo3::prelude::*;

pub mod assign;
pub mod bindings;
pub mod bonds;
pub mod canonical;
pub mod coarse;
pub mod descent;
#[cfg(test)]
mod fixtures;
pub mod gamma;
pub mod graph;
pub mod lattice;
pub mod linalg;
pub mod overlay;
pub mod profile;
pub mod provenance;
pub mod resolve;
pub mod score;
pub mod seeds;
pub mod shell;
mod spatial;

// Pose evaluation allocates many short-lived small buffers. Mimalloc can recycle them
// through thread-local free lists.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<bindings::Environment>()?;
    m.add_class::<bindings::ComparisonHandle>()?;
    m.add("CrystalError", m.py().get_type::<bindings::CrystalError>())?;
    m.add("MAX_SHELL", score::MAX_SHELL)?;
    m.add("MAX_CELL_LENGTH", lattice::MAX_CELL_LENGTH)?;
    m.add("MAX_FRACTIONAL", lattice::MAX_FRACTIONAL)?;
    m.add("COORDINATE_STEP", canonical::FRAC_STEP)?;
    m.add("CELL_STEP", canonical::CELL_STEP)?;
    m.add_function(wrap_pyfunction!(bindings::make_environment, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::nearest_bond_images, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::overlay, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::overlay_batch, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::compare_batch, m)?)?;
    m.add_function(wrap_pyfunction!(bindings::profile_take, m)?)?;
    Ok(())
}
