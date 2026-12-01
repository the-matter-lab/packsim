use nalgebra::Matrix3;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;
use std::sync::Arc;

use crate::bonds::Bond;
use crate::linalg::{M3, V3};
use crate::overlay::Overlay;
use crate::score;

fn bad(message: String) -> PyErr {
    PyValueError::new_err(message)
}

// Pickle imports CrystalError by its full module name when a worker sends it to its parent.
pyo3::create_exception!(
    packsim._native,
    CrystalError,
    PyValueError,
    "The crystal cannot be compared, for example when its cell is singular."
);

fn crystal_error(message: String) -> PyErr {
    CrystalError::new_err(message)
}

thread_local! {
    // Cache the most recent pool per caller thread. A PID check keeps a forked child from
    // reusing a pool whose worker threads exist only in the parent.
    static POOL: RefCell<Option<(u32, usize, Arc<rayon::ThreadPool>)>> = const { RefCell::new(None) };
}

fn with_pool<T: Send>(
    py: Python<'_>,
    workers: usize,
    run: impl FnOnce() -> T + Send,
) -> PyResult<T> {
    if workers == 0 {
        return Err(bad("workers must be positive".into()));
    }
    if workers == 1 {
        return Ok(py.detach(run));
    }
    let pool = POOL.with_borrow_mut(|cached| {
        let pid = std::process::id();
        if let Some((owner, n, pool)) = cached.as_ref()
            && *owner == pid
            && *n == workers
        {
            return Ok(Arc::clone(pool));
        }
        if cached.as_ref().is_some_and(|(owner, _, _)| *owner != pid) {
            // A worker may have held a registry lock at fork. Forget the inherited pool to avoid
            // running its shutdown code in the child.
            std::mem::forget(cached.take());
        }
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
        );
        *cached = Some((pid, workers, Arc::clone(&pool)));
        Ok::<_, PyErr>(pool)
    })?;
    Ok(py.detach(|| pool.install(run)))
}

/// Read an (n, 3) array. The kernel checks the values, so that a batch can report a crystal
/// with a bad coordinate as its own error.
fn points<'py>(a: &'py PyReadonlyArray2<'py, f64>, name: &str) -> PyResult<Vec<V3>> {
    if !a.is_c_contiguous() {
        return Err(bad(format!("{name} must be C-contiguous")));
    }
    let shape = a.shape();
    if shape[1] != 3 {
        return Err(bad(format!("{name} must have shape (n, 3)")));
    }
    let data = a
        .as_slice()
        .map_err(|_| bad(format!("{name} must be contiguous")))?;
    Ok(data
        .chunks_exact(3)
        .map(|c| V3::new(c[0], c[1], c[2]))
        .collect())
}

fn matrix3<'py>(a: &'py PyReadonlyArray2<'py, f64>, name: &str) -> PyResult<Matrix3<f64>> {
    if !a.is_c_contiguous() || a.shape() != [3, 3] {
        return Err(bad(format!("{name} must be a C-contiguous (3, 3) array")));
    }
    let data = a
        .as_slice()
        .map_err(|_| bad(format!("{name} must be contiguous")))?;
    Ok(Matrix3::from_row_slice(data))
}

#[pyclass(name = "Environment", module = "packsim._native", frozen)]
pub struct Environment {
    pub env: score::Environment,
}

#[pymethods]
impl Environment {
    #[getter]
    fn n_templates(&self) -> usize {
        self.env.templates.len()
    }

    /// The indices of one template per orbit of the crystal's proper operations, in increasing
    /// order.
    #[getter]
    fn anchors(&self) -> Vec<usize> {
        self.env.anchors.clone()
    }

    /// The templates that a search with shell size m uses as anchors, in increasing order: the
    /// anchors, and the templates of an anchor's orbit whose shells a near tie at the cutoff can
    /// make differ from the anchor's.
    fn searched_anchors(&self, m: usize) -> PyResult<Vec<usize>> {
        if !(1..=score::MAX_SHELL).contains(&m) {
            return Err(bad(format!("m must be from 1 to {}", score::MAX_SHELL)));
        }
        self.env.searched_anchors(m).map_err(crystal_error)
    }

    /// The cell that the templates tile, as the columns of this row-major (3, 3) array in the
    /// caller's frame: the Niggli-reduced primitive cell in which the search runs. It spans the
    /// lattice of the caller's cell, or for a supercell or a centred cell the finer lattice of
    /// its pure translations.
    #[getter]
    fn lattice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix(py, &self.env.input_lattice())
    }

    /// Each template is one molecule of the canonical cell in the caller's Cartesian frame, with
    /// molecule-local bonds, in the search's order of templates and atoms, and the caller's row
    /// and whole cells of each atom. A supercell keeps one copy of each molecule that a pure
    /// translation repeats.
    #[getter]
    fn templates<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        (0..self.env.templates.len())
            .map(|t| template_dict(py, &self.env, t, None, [0, 0, 0], None))
            .collect()
    }

    /// Every molecule of the caller's cell, also each copy that a pure translation repeats, in the
    /// order of its first row, with its atoms in row order: their rows, the whole cells that keep
    /// the molecule whole, Cartesian coordinates with the first row wrapped into the cell, the
    /// elements and the molecule-local bonds.
    #[getter]
    fn molecules<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let provenance = &self.env.provenance;
        provenance
            .molecules
            .iter()
            .enumerate()
            .map(|(i, molecule)| {
                let result = PyDict::new(py);
                result.set_item("rows", molecule.rows.clone().into_pyarray(py))?;
                result.set_item("cells", table(py, &molecule.cells)?)?;
                result.set_item("coords", points_array(py, &provenance.molecule_coords(i))?)?;
                result.set_item("elements", provenance.molecule_elements(i))?;
                let bonds: Vec<i64> = molecule
                    .bonds
                    .iter()
                    .flat_map(|b| [b[0] as i64, b[1] as i64])
                    .collect();
                let k = molecule.bonds.len();
                result.set_item("bonds", bonds.into_pyarray(py).reshape([k, 2])?)?;
                Ok(result)
            })
            .collect()
    }

    /// The shell of m molecules around molecule i of molecules, anchor first, ordered as
    /// build_shell orders them. Each entry names its molecule in molecules and the whole cells of
    /// the caller's lattice that move that molecule onto it, with its coordinates.
    #[pyo3(signature = (molecule, m=15))]
    fn molecule_shell<'py>(
        &self,
        py: Python<'py>,
        molecule: usize,
        m: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let provenance = &self.env.provenance;
        let around = provenance
            .molecules
            .get(molecule)
            .ok_or_else(|| bad("molecule is out of range".into()))?;
        if m < 1 {
            return Err(bad("m must be at least 1".into()));
        }
        if m > score::MAX_SHELL {
            return Err(bad(format!("m must be at most {}", score::MAX_SHELL)));
        }
        let shell = self.env.shell(around.template, m).map_err(crystal_error)?;
        let offset = crate::lattice::shift(&self.env.l, around.shift);
        shell
            .iter()
            .map(|mol| {
                let shift = crate::lattice::add3(mol.shift, around.shift);
                let attributed = self
                    .env
                    .attribute(mol.template, shift)
                    .map_err(PyRuntimeError::new_err)?;
                let mut image: Option<(usize, [i64; 3])> = None;
                for &(row, cells) in &attributed {
                    let (j, k) = provenance.place_of(row).ok_or_else(|| {
                        PyRuntimeError::new_err(format!("row {row} is in no molecule"))
                    })?;
                    let here = (
                        j,
                        crate::lattice::sub3(cells, provenance.molecules[j].cells[k]),
                    );
                    if image.is_some_and(|seen| seen != here) {
                        return Err(PyRuntimeError::new_err(
                            "a shell molecule spans two molecules of the cell",
                        ));
                    }
                    image = Some(here);
                }
                let (j, cells) = image
                    .ok_or_else(|| PyRuntimeError::new_err("a shell molecule has no atoms"))?;
                let points: Vec<V3> = mol
                    .coords
                    .iter()
                    .map(|x| self.env.input_point(&(x + offset)))
                    .collect();
                let result = PyDict::new(py);
                result.set_item("molecule", j)?;
                result.set_item("cell", cells.to_vec().into_pyarray(py))?;
                result.set_item("coords", points_array(py, &points)?)?;
                Ok(result)
            })
            .collect()
    }

    /// Return the anchor first, then neighbours ordered by mean atom distance to its centroid.
    #[pyo3(signature = (anchor, m=15))]
    fn build_shell<'py>(
        &self,
        py: Python<'py>,
        anchor: usize,
        m: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if m < 1 {
            return Err(bad("m must be at least 1".into()));
        }
        if m > score::MAX_SHELL {
            return Err(bad(format!("m must be at most {}", score::MAX_SHELL)));
        }
        if anchor >= self.env.templates.len() {
            return Err(bad("anchor is out of range".into()));
        }
        let shell = self.env.shell(anchor, m).map_err(crystal_error)?;
        shell
            .iter()
            .map(|mol| {
                template_dict(
                    py,
                    &self.env,
                    mol.template,
                    Some(&mol.coords),
                    mol.shift,
                    Some(mol.template),
                )
            })
            .collect()
    }
}

fn table<'py>(py: Python<'py>, rows: &[[i64; 3]]) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let n = rows.len();
    rows.iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>()
        .into_pyarray(py)
        .reshape([n, 3])
}

fn points_array<'py>(py: Python<'py>, points: &[V3]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = points.len();
    points
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect::<Vec<_>>()
        .into_pyarray(py)
        .reshape([n, 3])
}

fn set_attribution<'py>(
    result: &Bound<'py, PyDict>,
    py: Python<'py>,
    attributed: &[(usize, [i64; 3])],
) -> PyResult<()> {
    result.set_item(
        "rows",
        attributed
            .iter()
            .map(|&(row, _)| row)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    result.set_item(
        "cells",
        table(
            py,
            &attributed
                .iter()
                .map(|&(_, cells)| cells)
                .collect::<Vec<_>>(),
        )?,
    )?;
    Ok(())
}

fn matrix<'py>(py: Python<'py>, m: &M3) -> PyResult<Bound<'py, PyArray2<f64>>> {
    (0..9)
        .map(|k| m[(k / 3, k % 3)])
        .collect::<Vec<_>>()
        .into_pyarray(py)
        .reshape([3, 3])
}

/// Template t's molecule, or the given canonical coordinates of its image by the canonical
/// lattice vector shift, in the caller's frame of env, with the caller's row and cells of each
/// atom.
fn template_dict<'py>(
    py: Python<'py>,
    env: &score::Environment,
    t: usize,
    coords: Option<&[V3]>,
    shift: [i64; 3],
    index: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let template = &env.templates[t];
    let points: Vec<V3> = coords
        .unwrap_or(&template.coords)
        .iter()
        .map(|x| env.input_point(x))
        .collect();
    debug_assert_eq!(
        points.len(),
        template.elements.len(),
        "a shell molecule has its template's atoms"
    );
    let attributed = env.attribute(t, shift).map_err(PyRuntimeError::new_err)?;
    let n = points.len();
    let flat: Vec<f64> = points.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    let bonds: Vec<i64> = bond_list(template, None).into_iter().flatten().collect();
    let k = bonds.len() / 2;
    let result = PyDict::new(py);
    if let Some(index) = index {
        result.set_item("template", index)?;
    }
    result.set_item(
        "coords",
        flat.into_pyarray(py).reshape([n, 3]).expect("coords shape"),
    )?;
    result.set_item("elements", template.elements.clone())?;
    set_attribution(&result, py, &attributed)?;
    result.set_item(
        "bonds",
        bonds.into_pyarray(py).reshape([k, 2]).expect("bonds shape"),
    )?;
    let centroid: V3 = points.iter().copied().sum::<V3>() / n.max(1) as f64;
    result.set_item(
        "centroid",
        [centroid[0], centroid[1], centroid[2]]
            .to_vec()
            .into_pyarray(py),
    )?;
    Ok(result)
}

fn bond_table(array: &PyReadonlyArray2<'_, i64>, n: usize, width: usize) -> PyResult<Vec<i64>> {
    if !array.is_c_contiguous() || array.shape()[1] != width {
        return Err(bad(format!(
            "bonds must be a C-contiguous (k, {width}) array"
        )));
    }
    let data = array
        .as_slice()
        .map_err(|_| bad("bonds must be contiguous".into()))?;
    if data
        .chunks_exact(width)
        .any(|row| row[..2].iter().any(|&v| v < 0 || v >= n as i64))
    {
        return Err(bad("bond indices out of range".into()));
    }
    Ok(data.to_vec())
}

/// Bond each row (i, j) of the int64 (k, 2) array bonds to the nearest image of row j, as a CIF
/// bond list without symmetry codes means, and return an int64 (k', 5) array of rows
/// (i, j, x, y, z) in order: row j shifted by the lattice vector (x, y, z) is bonded to row i. A
/// pair from a row to itself is dropped. A tie between equally near images is broken by an
/// arbitrary but fixed rule.
#[pyfunction]
pub fn nearest_bond_images<'py>(
    py: Python<'py>,
    frac: PyReadonlyArray2<'_, f64>,
    l: PyReadonlyArray2<'_, f64>,
    bonds: PyReadonlyArray2<'_, i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let frac = points(&frac, "frac")?;
    let l = matrix3(&l, "l")?;
    let data = bond_table(&bonds, frac.len(), 2)?;
    let pairs: Vec<(usize, usize)> = data
        .chunks_exact(2)
        .map(|c| (c[0] as usize, c[1] as usize))
        .collect();
    let found = py
        .detach(|| score::nearest_bond_images(&frac, l, &pairs))
        .map_err(crystal_error)?;
    let k = found.len();
    let flat: Vec<i64> = found
        .iter()
        .flat_map(|&(i, j, z)| [i as i64, j as i64, z[0], z[1], z[2]])
        .collect();
    Ok(flat
        .into_pyarray(py)
        .reshape([k, 5])
        .expect("bond image shape"))
}

struct Input {
    frac: Vec<V3>,
    l: Matrix3<f64>,
    elements: Vec<String>,
    bonds: Option<Vec<Bond>>,
}

type InputArrays<'py> = (
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    Vec<String>,
    Option<PyReadonlyArray2<'py, i64>>,
);

impl Input {
    fn read((frac, l, elements, bonds): InputArrays<'_>) -> PyResult<Self> {
        let frac = points(&frac, "frac")?;
        let l = matrix3(&l, "l")?;
        if frac.len() != elements.len() {
            return Err(bad("frac and elements must have matching lengths".into()));
        }
        let bonds = match &bonds {
            None => None,
            Some(array) => Some(
                bond_table(array, frac.len(), 5)?
                    .chunks_exact(5)
                    .map(|c| (c[0] as usize, c[1] as usize, [c[2], c[3], c[4]]))
                    .collect(),
            ),
        };
        Ok(Input {
            frac,
            l,
            elements,
            bonds,
        })
    }

    fn build(
        &self,
        strip_hydrogen: bool,
        (aut_cap, node_cap): (usize, usize),
    ) -> Result<score::Environment, String> {
        let bonds = match &self.bonds {
            None => score::BondSource::Infer,
            Some(listed) => score::BondSource::Given(listed),
        };
        score::build_environment(
            &self.frac,
            self.l,
            &self.elements,
            bonds,
            strip_hydrogen,
            aut_cap,
            node_cap,
        )
    }
}

/// Build the environment of one crystal. Give bonds as an int64 (k, 5) array of rows
/// (i, j, x, y, z), each bonding row i to row j shifted by the lattice vector (x, y, z), or None
/// to infer them. With strip_hydrogen, drop the atoms labelled H or D and the bonds that touch
/// them, after checking their coordinates. Errors name input rows.
#[pyfunction]
#[pyo3(
    signature = (frac, l, elements, bonds=None, iso_vf2_aut_cap=1024, iso_vf2_node_cap=1_000_000, strip_hydrogen=false),
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the Python signature is part of the extension API"
)]
pub fn make_environment(
    py: Python<'_>,
    frac: PyReadonlyArray2<'_, f64>,
    l: PyReadonlyArray2<'_, f64>,
    elements: Vec<String>,
    bonds: Option<PyReadonlyArray2<'_, i64>>,
    iso_vf2_aut_cap: usize,
    iso_vf2_node_cap: usize,
    strip_hydrogen: bool,
) -> PyResult<Environment> {
    let caps = (iso_vf2_aut_cap, iso_vf2_node_cap);
    let input = Input::read((frac, l, elements, bonds))?;
    let env = py
        .detach(|| input.build(strip_hydrogen, caps))
        .map_err(crystal_error)?;
    Ok(Environment { env })
}

/// The environments and winning result of one comparison, from which overlay() rebuilds the
/// superposition on demand.
#[pyclass(name = "ComparisonHandle", module = "packsim._native", frozen)]
pub struct ComparisonHandle {
    env_a: Py<Environment>,
    env_b: Py<Environment>,
    hit: Overlay,
    node_cap: usize,
}

#[pymethods]
impl ComparisonHandle {
    /// Return the shell's source ("a" or "b"), the rotation and translation that take the shell's
    /// input frame to the target's, and one (shell molecule, partner or None) pair per shell slot,
    /// all placed in the target's frame, with the caller's row and cells of each atom.
    fn overlay<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (env_a, env_b) = (&self.env_a.get().env, &self.env_b.get().env);
        let slots = py
            .detach(|| crate::resolve::place_shell(&self.hit, env_a, env_b, self.node_cap))
            .map_err(PyRuntimeError::new_err)?;
        let (src, tgt) = if self.hit.forward {
            (env_a, env_b)
        } else {
            (env_b, env_a)
        };
        // The kernel places both molecules of a pair in the target's canonical frame; report them
        // in the target's input frame. A partner's coordinates follow the shell atoms they match.
        let to_target =
            |points: &[V3]| -> Vec<V3> { points.iter().map(|x| tgt.input_point(x)).collect() };
        let mut pairs = Vec::with_capacity(slots.len());
        for slot in &slots {
            let template = &src.templates[slot.template];
            let n = template.elements.len();
            debug_assert_eq!(
                slot.coords.len(),
                n,
                "a shell molecule has its template's atoms"
            );
            let shell = molecule_dict(
                py,
                &to_target(&slot.coords),
                template.elements.clone(),
                bond_list(template, None),
            )?;
            let attributed = src
                .attribute(slot.template, slot.shift)
                .map_err(PyRuntimeError::new_err)?;
            set_attribution(&shell, py, &attributed)?;
            let partner = match &slot.partner {
                None => None,
                Some((ti, z, matched, coords)) => {
                    let target = &tgt.templates[*ti];
                    // The atom map runs from shell to target. Renumbering the target's bonds
                    // requires its inverse.
                    debug_assert!(
                        matched.len() == n && target.elements.len() == n && coords.len() == n
                    );
                    let mut inverse = vec![usize::MAX; n];
                    for (k, &j) in matched.iter().enumerate() {
                        debug_assert_eq!(
                            inverse[j],
                            usize::MAX,
                            "an atom correspondence is a bijection"
                        );
                        inverse[j] = k;
                    }
                    let elements: Vec<String> = matched
                        .iter()
                        .map(|&j| target.elements[j].clone())
                        .collect();
                    let partner = molecule_dict(
                        py,
                        &to_target(coords),
                        elements,
                        bond_list(target, Some(&inverse)),
                    )?;
                    let attributed = tgt.attribute(*ti, *z).map_err(PyRuntimeError::new_err)?;
                    let attributed: Vec<(usize, [i64; 3])> =
                        matched.iter().map(|&j| attributed[j]).collect();
                    set_attribution(&partner, py, &attributed)?;
                    Some(partner)
                }
            };
            pairs.push((shell, partner));
        }
        let (r, t) = score::input_pose(src, tgt, &self.hit.r, &self.hit.t);
        let result = PyDict::new(py);
        result.set_item("shell_from", if self.hit.forward { "a" } else { "b" })?;
        result.set_item("rotation", matrix(py, &r)?)?;
        result.set_item("translation", vec![t[0], t[1], t[2]].into_pyarray(py))?;
        result.set_item("pairs", pairs)?;
        Ok(result)
    }
}

fn bond_list(template: &crate::graph::Template, inverse: Option<&[usize]>) -> Vec<[i64; 2]> {
    let at = |i: usize| inverse.map_or(i, |inverse| inverse[i]) as i64;
    let mut bonds: Vec<[i64; 2]> = Vec::new();
    for (i, row) in template.adjacency.iter().enumerate() {
        for &j in row {
            if i < j {
                let (u, v) = (at(i), at(j));
                bonds.push([u.min(v), u.max(v)]);
            }
        }
    }
    bonds.sort_unstable();
    bonds
}

fn molecule_dict<'py>(
    py: Python<'py>,
    coords: &[V3],
    elements: Vec<String>,
    bonds: Vec<[i64; 2]>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = coords.len();
    let k = bonds.len();
    let flat: Vec<f64> = coords.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    let result = PyDict::new(py);
    result.set_item("xyz", flat.into_pyarray(py).reshape([n, 3])?)?;
    result.set_item("elements", elements)?;
    result.set_item(
        "bonds",
        bonds
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .into_pyarray(py)
            .reshape([k, 2])?,
    )?;
    Ok(result)
}

fn template_rows(env: &score::Environment, templates: &[usize]) -> Vec<usize> {
    let molecules = env
        .provenance
        .molecules
        .iter()
        .filter(|molecule| templates.contains(&molecule.template));
    let mut rows: Vec<usize> = molecules
        .flat_map(|molecule| molecule.rows.iter().copied())
        .collect();
    rows.sort_unstable();
    rows
}

fn result_dict<'py>(
    py: Python<'py>,
    (hit, unmatched): (Overlay, score::Unmatched),
    env_a: Py<Environment>,
    env_b: Py<Environment>,
    node_cap: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (src, tgt) = if hit.forward {
        (env_a.get(), env_b.get())
    } else {
        (env_b.get(), env_a.get())
    };
    let result = overlay_dict(py, hit.clone(), &src.env, &tgt.env)?;
    result.set_item(
        "unmatched_a",
        template_rows(&env_a.get().env, &unmatched[0]),
    )?;
    result.set_item(
        "unmatched_b",
        template_rows(&env_b.get().env, &unmatched[1]),
    )?;
    result.set_item(
        "handle",
        Py::new(
            py,
            ComparisonHandle {
                env_a,
                env_b,
                hit,
                node_cap,
            },
        )?,
    )?;
    Ok(result)
}

fn overlay_dict<'py>(
    py: Python<'py>,
    mut hit: Overlay,
    src: &score::Environment,
    tgt: &score::Environment,
) -> PyResult<Bound<'py, PyDict>> {
    (hit.r, hit.t) = score::input_pose(src, tgt, &hit.r, &hit.t);
    let result = PyDict::new(py);
    result.set_item("rmsd", hit.rmsd)?;
    let slots = hit.assignment;
    result.set_item("match_rmsds", slots.match_rmsds.into_pyarray(py))?;
    result.set_item(
        "r",
        [
            hit.r[(0, 0)],
            hit.r[(0, 1)],
            hit.r[(0, 2)],
            hit.r[(1, 0)],
            hit.r[(1, 1)],
            hit.r[(1, 2)],
            hit.r[(2, 0)],
            hit.r[(2, 1)],
            hit.r[(2, 2)],
        ]
        .to_vec()
        .into_pyarray(py)
        .reshape([3, 3])
        .expect("fixed rotation shape"),
    )?;
    result.set_item(
        "t",
        [hit.t[0], hit.t[1], hit.t[2]].to_vec().into_pyarray(py),
    )?;
    let m = slots.weights.len();
    result.set_item("source", slots.source.into_pyarray(py))?;
    result.set_item("target_template", slots.target_template.into_pyarray(py))?;
    result.set_item(
        "target_shift",
        slots
            .target_shift
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .into_pyarray(py)
            .reshape([m, 3])
            .expect("shift shape"),
    )?;
    result.set_item("weights", slots.weights.into_pyarray(py))?;
    result.set_item("n_seeds_tried", hit.n_seeds_tried)?;
    result.set_item("forward", hit.forward)?;
    result.set_item("inverted", hit.inverted)?;
    result.set_item("anchor", hit.anchor)?;
    Ok(result)
}

fn direction(py_settings: &Bound<'_, PyAny>) -> PyResult<score::Direction> {
    match py_settings
        .getattr("direction")?
        .extract::<String>()?
        .as_str()
    {
        "both" => Ok(score::Direction::Both),
        "a_to_b" => Ok(score::Direction::AToB),
        "b_to_a" => Ok(score::Direction::BToA),
        other => Err(bad(format!(
            "direction must be \"both\", \"a_to_b\" or \"b_to_a\", not {other:?}"
        ))),
    }
}

fn settings(py_settings: &Bound<'_, PyAny>) -> PyResult<score::Settings> {
    let get = |name: &str| py_settings.getattr(name);
    Ok(score::Settings {
        m: get("packing_shell_size")?.extract()?,
        lam: get("rmsd_cap")?.extract()?,
        descent_iters: get("descent_iters")?.extract()?,
        pose_dedup_angle: get("pose_dedup_angle")?.extract()?,
        pose_dedup_trans: get("pose_dedup_trans")?.extract()?,
        descent_candcap: get("descent_candcap")?.extract()?,
        allow_inversion: get("allow_inversion")?.extract()?,
        n_random: get("seed_num_rand")?.extract()?,
        seed_num_wl: get("seed_num_wl")?.extract()?,
        seed_num_triangle: get("seed_num_triangle")?.extract()?,
        seed_prefilter: get("seed_prefilter")?.extract()?,
        seed_prefilter_iters: get("seed_prefilter_iters")?.extract()?,
        seed_refine_iters: get("seed_refine_iters")?.extract()?,
        seed_refine_min_wl: get("seed_refine_min_wl")?.extract()?,
        outer_max_iters: get("outer_max_iters")?.extract()?,
        outer_patience: get("outer_patience")?.extract()?,
        probe_exhaustiveness: get("probe_exhaustiveness")?.extract()?,
        rng: get("rng")?.extract()?,
        iso_vf2_node_cap: get("iso_vf2_node_cap")?.extract()?,
        direction: direction(py_settings)?,
    })
}

#[pyfunction]
#[pyo3(signature = (env_a, env_b, settings, skip_reverse, workers=1))]
pub fn overlay<'py>(
    py: Python<'py>,
    env_a: &Bound<'py, Environment>,
    env_b: &Bound<'py, Environment>,
    settings: &Bound<'py, PyAny>,
    skip_reverse: bool,
    workers: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = self::settings(settings)?;
    let (a, b) = (&env_a.get().env, &env_b.get().env);
    let outcome = with_pool(py, workers, || {
        score::similarity(a, b, &settings, skip_reverse, workers > 1)
    })?
    .map_err(crystal_error)?;
    let node_cap = settings.iso_vf2_node_cap;
    result_dict(
        py,
        outcome,
        env_a.clone().unbind(),
        env_b.clone().unbind(),
        node_cap,
    )
}

/// Search each pair of indices into envs, in input order, or give the pair the build error of its
/// first crystal, else of its second. A pair with equal indices searches one direction.
fn search_pairs(
    envs: &[Result<&score::Environment, &str>],
    pairs: &[(usize, usize)],
    settings: &score::Settings,
    serial: bool,
) -> Vec<Result<(Overlay, score::Unmatched), String>> {
    let one = |&(a, b): &(usize, usize)| match (envs[a], envs[b]) {
        (Err(error), _) | (_, Err(error)) => Err(error.to_string()),
        (Ok(env_a), Ok(env_b)) => score::similarity(env_a, env_b, settings, a == b, !serial),
    };
    if serial {
        pairs.iter().map(one).collect()
    } else {
        use rayon::prelude::*;
        pairs.par_iter().map(one).collect()
    }
}

fn check_pairs(pairs: &[(usize, usize)], n: usize) -> PyResult<()> {
    if pairs.iter().any(|&(a, b)| a >= n || b >= n) {
        return Err(bad("batch pair index is out of range".into()));
    }
    Ok(())
}

type PairOutcome<'py> = (Option<Bound<'py, PyDict>>, Option<String>);

fn pair_outcomes<'py>(
    py: Python<'py>,
    results: Vec<Result<(Overlay, score::Unmatched), String>>,
    pairs: &[(usize, usize)],
    envs: &[Option<Py<Environment>>],
    node_cap: usize,
) -> PyResult<Vec<PairOutcome<'py>>> {
    let env = |i: usize| {
        envs[i]
            .as_ref()
            .map(|env| env.clone_ref(py))
            .expect("a searched crystal has an environment")
    };
    results
        .into_iter()
        .zip(pairs)
        .map(|(result, &(a, b))| match result {
            Ok(outcome) => Ok((
                Some(result_dict(py, outcome, env(a), env(b), node_cap)?),
                None,
            )),
            Err(message) => Ok((None, Some(message))),
        })
        .collect()
}

/// Read and clear accumulated seconds for each stage. The list is empty in unprofiled builds.
#[pyfunction]
pub fn profile_take() -> Vec<(&'static str, f64)> {
    crate::profile::take()
}

/// Return a result or a search error for each pair in input order. Invalid batch indices or
/// settings that fail validation raise a Python exception.
#[pyfunction]
pub fn overlay_batch<'py>(
    py: Python<'py>,
    envs: Vec<Py<Environment>>,
    pairs: Vec<(usize, usize)>,
    settings: &Bound<'py, PyAny>,
    workers: usize,
) -> PyResult<Vec<PairOutcome<'py>>> {
    let settings = self::settings(settings)?;
    check_pairs(&pairs, envs.len())?;
    let refs: Vec<Result<&score::Environment, &str>> =
        envs.iter().map(|env| Ok(&env.get().env)).collect();
    let serial = workers == 1;
    let results = with_pool(py, workers, || {
        search_pairs(&refs, &pairs, &settings, serial)
    })?;
    let envs: Vec<Option<Py<Environment>>> = envs.into_iter().map(Some).collect();
    pair_outcomes(py, results, &pairs, &envs, settings.iso_vf2_node_cap)
}

fn build_settings(py_settings: &Bound<'_, PyAny>) -> PyResult<(bool, (usize, usize))> {
    let strip = py_settings.getattr("ignore_hydrogen_positions")?;
    let aut_cap = py_settings.getattr("iso_vf2_aut_cap")?.extract()?;
    let node_cap = py_settings.getattr("iso_vf2_node_cap")?.extract()?;
    Ok((strip.extract()?, (aut_cap, node_cap)))
}

/// Build each crystal once and compare the pairs of indices into crystals, in parallel. Give each
/// crystal as the tuple (frac, l, elements, bonds) of make_environment's arguments. Return a result
/// or an error for each pair in input order. A pair takes the build error of its first crystal,
/// else of its second, and a pair of one index with itself searches one direction. A malformed
/// array, index or setting raises before any build starts.
#[pyfunction]
pub fn compare_batch<'py>(
    py: Python<'py>,
    crystals: Vec<InputArrays<'py>>,
    pairs: Vec<(usize, usize)>,
    settings: &Bound<'py, PyAny>,
    workers: usize,
) -> PyResult<Vec<PairOutcome<'py>>> {
    let (strip_hydrogen, caps) = build_settings(settings)?;
    let settings = self::settings(settings)?;
    check_pairs(&pairs, crystals.len())?;
    let inputs = crystals
        .into_iter()
        .map(Input::read)
        .collect::<PyResult<Vec<_>>>()?;
    let serial = workers == 1;
    let (built, results) = with_pool(py, workers, || {
        let build = |input: Input| input.build(strip_hydrogen, caps);
        let built: Vec<Result<score::Environment, String>> = if serial {
            inputs.into_iter().map(build).collect()
        } else {
            use rayon::prelude::*;
            inputs.into_par_iter().map(build).collect()
        };
        let refs: Vec<Result<&score::Environment, &str>> = built
            .iter()
            .map(|env| env.as_ref().map_err(String::as_str))
            .collect();
        let results = search_pairs(&refs, &pairs, &settings, serial);
        (built, results)
    })?;
    let envs = built
        .into_iter()
        .map(|env| {
            env.ok()
                .map(|env| Py::new(py, Environment { env }))
                .transpose()
        })
        .collect::<PyResult<Vec<_>>>()?;
    pair_outcomes(py, results, &pairs, &envs, settings.iso_vf2_node_cap)
}
