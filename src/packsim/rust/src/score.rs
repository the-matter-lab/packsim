use crate::bonds::{self, Bond};
use crate::canonical::{self, CELL_STEP};
use crate::coarse::{self, CoarseWorkspace, SemiCoarseMoments};
use crate::descent::{self, Descend};
use crate::graph::{self, Template};
use crate::lattice::{
    self, Component, Lattice, MAX_FRACTIONAL, MAX_VECTOR_LENGTH, OperationError, TranslationGroups,
};
use crate::linalg::{M3, RMSD_PRECISION, V3};
use crate::overlay::Overlay;
use crate::provenance::{InputMolecule, Provenance};
use crate::resolve::{self, IsoClasses};
use crate::seeds::{self, PoseTolerance};
use crate::shell::{self, ShellMol};
use crate::{profile, timed};
use rayon::prelude::*;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// WL keys already have FNV digests. Mix each digest with one multiplication to index
/// template_indices without SipHash. Each shell molecule looks up its candidate list once
/// and reuses it across poses.
#[derive(Default)]
pub struct U64Hasher(u64);

impl Hasher for U64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<U64Hasher>>;

/// Use FxHash for the small integer tuples in descent maps to avoid SipHash setup costs.
#[derive(Default)]
pub struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn add(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(buf));
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

struct CachedShell {
    size: usize,
    molecules: Arc<Vec<ShellMol>>,
    gap: f64,
    farthest: f64,
}

type CachedMates = Option<(usize, Vec<usize>)>;

/// Python settings validate shell sizes against this exported limit.
pub const MAX_SHELL: usize = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Both,
    AToB,
    BToA,
}

#[derive(Clone)]
pub struct Settings {
    pub m: usize,               // Molecules per shell.
    pub lam: f64,               // Per-molecule RMSD cap and score ceiling.
    pub descent_iters: usize,   // At least 1; one step scores the seed pose.
    pub pose_dedup_angle: f64,  // WL and descent pose tolerance in degrees.
    pub pose_dedup_trans: f64,  // Periodic translation tolerance in ångströms.
    pub descent_candcap: usize, // Include the centroid assignment. Zero uses all in-range copies.
    pub allow_inversion: bool,
    pub n_random: usize,    // Grid seed budget, rounded up per target template.
    pub seed_num_wl: usize, // Extra starts per target copy. Zero keeps the base start.
    pub seed_num_triangle: usize,
    pub seed_prefilter: usize,       // Per-shell limit. Zero keeps all.
    pub seed_prefilter_iters: usize, // Zero ranks by the starting pose.
    pub seed_refine_iters: usize,    // Zero still scores the starting pose.
    pub seed_refine_min_wl: usize,   // Fit atoms individually below this WL block size.
    pub outer_max_iters: usize,      // Zero leaves the total number of descents uncapped.
    pub outer_patience: usize,       // Zero disables patience.
    pub probe_exhaustiveness: usize, // Zero skips the probe round.
    pub rng: u64,
    pub iso_vf2_node_cap: usize,
    pub direction: Direction,
}

#[derive(Clone)]
pub struct Environment {
    pub l: M3,
    pub linv: M3,
    pub templates: Vec<Template>, // The components of the canonical cell, including non-anchors.
    pub template_fractions: Vec<V3>,
    pub centroid_grids: Vec<Option<Arc<crate::spatial::PeriodicCentroids>>>,
    pub template_indices: KeyMap<Vec<usize>>, // WL key digest to template indices.
    pub template_key_hash: Vec<u64>,
    pub anchors: Vec<usize>, // One template per verified orbit of proper operations.
    // The templates that each anchor stands for besides itself, in the order of anchors, with
    // the errors of the operations that carry the anchor onto each.
    pub anchor_mates: Vec<Vec<(usize, Vec<OperationError>)>>,
    pub recip_spacing: [f64; 3], // Interplanar spacings for pruning nearest_copy.
    pub ldz: [V3; 27],
    // The canonical frame in the caller's: x_input = q x + c.
    pub to_input: (M3, V3),
    pub provenance: Arc<Provenance>,
    // Cache one shell size per template to bound memory when settings vary.
    shell_cache: Arc<Vec<Mutex<Option<CachedShell>>>>,
    // The mates of each anchor that a near tie at its shell's cutoff adds, for one shell size.
    tie_cache: Arc<Vec<Mutex<CachedMates>>>,
}

impl Environment {
    #[must_use]
    /// Maps a canonical Cartesian point into the input structure's Cartesian frame.
    pub fn input_point(&self, x: &V3) -> V3 {
        self.to_input.0 * x + self.to_input.1
    }

    /// Returns the input rows and cell offsets after checking them against the kernel positions.
    pub fn attribute(&self, t: usize, shift: [i64; 3]) -> Result<Vec<(usize, [i64; 3])>, String> {
        let attributed = self.provenance.attribute(t, shift)?;
        let offset = lattice::shift(&self.l, shift);
        let points: Vec<V3> = self.templates[t]
            .coords
            .iter()
            .map(|x| self.input_point(&(x + offset)))
            .collect();
        self.provenance.check(&attributed, &points)?;
        Ok(attributed
            .into_iter()
            .map(|(row, cells, _)| (row, cells))
            .collect())
    }

    #[must_use]
    /// The canonical lattice vectors as columns in the input Cartesian frame.
    pub fn input_lattice(&self) -> M3 {
        self.to_input.0 * self.l
    }

    pub fn shell(&self, anchor: usize, m: usize) -> Result<Arc<Vec<ShellMol>>, String> {
        Ok(self.shell_with_gap(anchor, m)?.0)
    }

    /// The shell of build_shell_with_gap, with the gap at its cutoff and its farthest distance.
    fn shell_with_gap(
        &self,
        anchor: usize,
        m: usize,
    ) -> Result<(Arc<Vec<ShellMol>>, f64, f64), String> {
        let mut cached = self.shell_cache[anchor]
            .lock()
            .expect("shell cache mutex poisoned");
        if let Some(entry) = &*cached
            && entry.size == m
        {
            return Ok((Arc::clone(&entry.molecules), entry.gap, entry.farthest));
        }
        let (shell, gap, farthest) = shell::build_shell_with_gap(anchor, self, m)?;
        let shell = Arc::new(shell);
        *cached = Some(CachedShell {
            size: m,
            molecules: Arc::clone(&shell),
            gap,
            farthest,
        });
        Ok((shell, gap, farthest))
    }

    /// Returns the anchor indices to search for this shell size, in increasing order.
    /// A symmetry mate needs its own search when rounding can change shell membership. The last
    /// included neighbour and the first excluded neighbour can each move by the operation's
    /// distance bound.
    pub fn searched_anchors(&self, m: usize) -> Result<Vec<usize>, String> {
        let mut out = Vec::with_capacity(self.anchors.len());
        for (k, &anchor) in self.anchors.iter().enumerate() {
            out.push(anchor);
            if !self.anchor_mates[k].is_empty() {
                out.extend(self.tied_mates(k, m)?);
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    fn tied_mates(&self, k: usize, m: usize) -> Result<Vec<usize>, String> {
        let anchor = self.anchors[k];
        let mut cached = self.tie_cache[anchor]
            .lock()
            .expect("anchor tie cache mutex poisoned");
        if let Some((cached_m, mates)) = &*cached
            && *cached_m == m
        {
            return Ok(mates.clone());
        }
        let (_, gap, farthest) = self.shell_with_gap(anchor, m)?;
        let distance = farthest + gap.min(1.0);
        let slack = 1e-9 * (1.0 + distance);
        let mates: Vec<usize> = self.anchor_mates[k]
            .iter()
            .filter(|(_, errors)| {
                let bound = errors
                    .iter()
                    .map(|e| e.distance_bound(distance))
                    .fold(f64::INFINITY, f64::min);
                gap <= 2.0 * bound + slack
            })
            .map(|&(mate, _)| mate)
            .collect();
        *cached = Some((m, mates.clone()));
        Ok(mates)
    }
}

/// Cartesian displacements of the 27 neighbouring cells, with z varying fastest.
#[must_use]
pub fn image_offset_table(l: &M3) -> [V3; 27] {
    let mut table = [V3::zeros(); 27];
    for dx in -1i64..=1 {
        for dy in -1i64..=1 {
            for dz in -1i64..=1 {
                let idx = ((dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)) as usize;
                table[idx] = l * V3::new(dx as f64, dy as f64, dz as f64);
            }
        }
    }
    table
}

fn build_template(
    component: &Component,
    frac: &[V3],
    elements: &[String],
    l: &M3,
    bonds: &[Bond],
    aut_cap: usize,
    node_cap: usize,
) -> Template {
    let (indices, offsets) = component;
    let n = indices.len();
    let coords: Vec<V3> = indices
        .iter()
        .zip(offsets)
        .map(|(&i, z)| l * (frac[i] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64)))
        .collect();
    let mut local = HashMap::new();
    for (k, &i) in indices.iter().enumerate() {
        local.insert(i, k);
    }
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(i, j, _) in bonds {
        if let (Some(&a), Some(&b)) = (local.get(&i), local.get(&j)) {
            pairs.insert((a.min(b), a.max(b)));
        }
    }
    for &(a, b) in &pairs {
        adjacency[a].push(b);
        adjacency[b].push(a);
    }
    let names: Vec<String> = indices.iter().map(|&i| elements[i].clone()).collect();
    let wl = graph::wl_labels(&names, &adjacency);
    let mut key = wl.clone();
    key.sort_unstable();
    // Keep WL classes sorted by label so same-key templates align in gamma_wl. Singleton
    // classes have a forced pairing.
    let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, &label) in wl.iter().enumerate() {
        groups.entry(label).or_default().push(i);
    }
    let mut wl_singletons: Vec<usize> = Vec::new();
    let mut wl_multi: Vec<Vec<usize>> = Vec::new();
    for (_, atoms) in groups {
        if atoms.len() == 1 {
            wl_singletons.push(atoms[0]);
        } else {
            wl_multi.push(atoms);
        }
    }
    let (core, parent, children) = graph::peel_forest(n, &adjacency);

    let depth = |mut i: usize| {
        let mut d = 0usize;
        while let Some(p) = parent[i] {
            i = p;
            d += 1;
        }
        d
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| Reverse(depth(i)));
    let mut canon = vec![0u64; n];
    for &i in &order {
        let mut child_forms: Vec<u64> = children[i].iter().map(|&c| canon[c]).collect();
        child_forms.sort_unstable();
        let mut bytes = names[i].as_bytes().to_vec();
        for form in child_forms {
            bytes.extend_from_slice(&form.to_le_bytes());
        }
        canon[i] = graph::fnv(&bytes);
    }

    let centroid: V3 = coords.iter().sum::<V3>() / n as f64;

    Template {
        coords,
        elements: names,
        adjacency,
        wl,
        key,
        wl_singletons,
        wl_multi,
        centroid,
        core,
        children,
        canon,
        child_groups: Default::default(),
        wl_free: Default::default(),
        centered: Default::default(),
        aut_cores: Default::default(),
        aut_caps: (aut_cap, node_cap),
    }
}

/// The bonds of build_environment: inferred from distances, or given as (i, j, z), which bonds
/// row i to the image of row j shifted by the lattice vector z, for the rows as given.
pub enum BondSource<'a> {
    Infer,
    Given(&'a [Bond]),
}

fn check_lattice(l: &M3) -> Result<(), String> {
    if l.iter().any(|x| !x.is_finite()) {
        return Err("lattice matrix must contain only finite values".into());
    }
    if l.column_iter().any(|v| v.norm() > MAX_VECTOR_LENGTH) {
        return Err("lattice vectors must be at most 1e6 A long".into());
    }
    Ok(())
}

fn check_frac(frac: &[V3]) -> Result<(), String> {
    if frac.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
        return Err("frac must contain only finite values".into());
    }
    if frac
        .iter()
        .any(|p| p.iter().any(|x| x.abs() > MAX_FRACTIONAL))
    {
        return Err(format!(
            "fractional coordinates must be at most {MAX_FRACTIONAL} in magnitude"
        ));
    }
    Ok(())
}

/// Bond each pair (i, j) to the nearest image of row j, as a CIF bond list without symmetry codes
/// means, and return (i, j, z) for each pair in order, with the offset z for the rows as given.
/// A pair from a row to itself joins no other image and is dropped. A tie between equally near
/// images is broken by the rule of cif_bonds.
pub fn nearest_bond_images(
    frac: &[V3],
    l: M3,
    pairs: &[(usize, usize)],
) -> Result<Vec<Bond>, String> {
    check_lattice(&l)?;
    check_frac(frac)?;
    let lattice = Lattice::new(&l)?;
    // Resolve the images on the rows in canonical order and the pairs sorted, so that the
    // offsets do not depend on the order of the rows or of the pairs. Rows at bitwise-equal
    // wrapped coordinates keep their input order.
    let mut order: Vec<usize> = (0..frac.len()).collect();
    order.sort_by(|&i, &j| wrapped_order(frac, i, j));
    let mut rank = vec![0usize; frac.len()];
    for (k, &i) in order.iter().enumerate() {
        rank[i] = k;
    }
    let sorted_frac: Vec<V3> = order.iter().map(|&i| frac[i]).collect();
    let mut sorted_pairs: Vec<(usize, usize)> = pairs
        .iter()
        .map(|&(i, j)| (rank[i].min(rank[j]), rank[i].max(rank[j])))
        .collect();
    sorted_pairs.sort_unstable();
    let wrapped = lattice::wrap_into_cell(&sorted_frac);
    let moved = cells_moved(&sorted_frac, &wrapped);
    let written =
        |a: usize, b: usize, z: [i64; 3]| lattice::sub3(lattice::add3(z, moved[a]), moved[b]);
    let found: HashMap<(usize, usize), [i64; 3]> =
        bonds::cif_bonds(&sorted_pairs, &wrapped, &lattice, written)
            .into_iter()
            .map(|(a, b, z)| ((a, b), written(a, b, z)))
            .collect();
    Ok(pairs
        .iter()
        .filter(|&&(i, j)| i != j)
        .map(|&(i, j)| {
            let (a, b) = (rank[i], rank[j]);
            let z = found[&(a.min(b), a.max(b))];
            (i, j, if a < b { z } else { lattice::neg3(z) })
        })
        .collect())
}

fn cells_moved(frac: &[V3], wrapped: &[V3]) -> Vec<[i64; 3]> {
    frac.iter()
        .zip(wrapped)
        .map(|(f, w)| std::array::from_fn(|k| (f[k] - w[k]).round() as i64))
        .collect()
}

fn canonical_row_order(frac: &[V3], elements: &[String], i: usize, j: usize) -> Ordering {
    elements[i]
        .cmp(&elements[j])
        .then_with(|| wrapped_order(frac, i, j))
}

fn wrapped_order(frac: &[V3], i: usize, j: usize) -> Ordering {
    let (wi, wj) = (
        frac[i].map(|x| x.rem_euclid(1.0)),
        frac[j].map(|x| x.rem_euclid(1.0)),
    );
    wi[0]
        .total_cmp(&wj[0])
        .then_with(|| wi[1].total_cmp(&wj[1]))
        .then_with(|| wi[2].total_cmp(&wj[2]))
}

/// Order atoms by element and centroid-relative Cartesian position in steps of 1e-6 Å. Order
/// molecules by their sorted atom keys. Stable ties retain canonical row order so the search is
/// independent of input order and origin.
fn order_components(
    components: Vec<Component>,
    frac: &[V3],
    elements: &[String],
    l: &M3,
) -> Vec<Component> {
    type AtomKey<'e> = (&'e str, [i64; 3]);
    let mut keyed: Vec<(Vec<AtomKey<'_>>, Component)> = components
        .into_iter()
        .map(|(idx, off)| {
            let at = |i: usize, z: &[i64; 3]| {
                l * (frac[i] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64))
            };
            let centroid =
                idx.iter().zip(&off).map(|(&i, z)| at(i, z)).sum::<V3>() / idx.len() as f64;
            let mut atoms: Vec<(AtomKey<'_>, usize, [i64; 3])> = idx
                .iter()
                .zip(&off)
                .map(|(&i, z)| {
                    let p = at(i, z) - centroid;
                    (
                        (
                            elements[i].as_str(),
                            std::array::from_fn(|k| (p[k] * 1e6).round() as i64),
                        ),
                        i,
                        *z,
                    )
                })
                .collect();
            atoms.sort_by(|a, b| a.0.cmp(&b.0));
            let key = atoms.iter().map(|a| a.0).collect();
            (
                key,
                atoms
                    .into_iter()
                    .map(|(_, row, offset)| (row, offset))
                    .unzip(),
            )
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, component)| component).collect()
}

/// Keep one template per translation class when the verified translations give a primitive cell.
///
/// With strip_hydrogen, drop the atoms labelled H or D and the bonds that touch them, after
/// checking their coordinates. Errors name the caller's rows, not those that remain.
pub fn build_environment(
    frac: &[V3],
    l: M3,
    elements: &[String],
    bond_source: BondSource<'_>,
    strip_hydrogen: bool,
    aut_cap: usize,
    node_cap: usize,
) -> Result<Environment, String> {
    // A dropped row must still be valid, or hydrogen removal would hide a corrupt input.
    check_frac(frac)?;
    check_lattice(&l)?;
    let n = frac.len();
    if n != elements.len() {
        return Err("frac and elements must have matching lengths".into());
    }
    let hydrogen = |i: &usize| strip_hydrogen && matches!(elements[*i].as_str(), "H" | "D");
    let mut rows: Vec<usize> = (0..n).filter(|i| !hydrogen(i)).collect();
    if matches!(bond_source, BondSource::Infer)
        && let Some(&i) = rows
            .iter()
            .find(|&&i| bonds::atomic_number(&elements[i]).is_none())
    {
        return Err(format!("unknown element symbol {}", elements[i]));
    }
    rows.sort_by(|&i, &j| canonical_row_order(frac, elements, i, j));

    let mut kept = vec![None; n];
    for (k, &i) in rows.iter().enumerate() {
        kept[i] = Some(k);
    }
    let given: Vec<Bond>;
    let source = match bond_source {
        BondSource::Infer => BondSource::Infer,
        BondSource::Given(listed) => {
            for &(a, b, shift) in listed {
                if a >= n || b >= n {
                    return Err("bond indices out of range".into());
                }
                if shift
                    .iter()
                    .any(|x| x.unsigned_abs() > MAX_FRACTIONAL as u64)
                {
                    return Err(format!(
                        "bond offsets must be at most {MAX_FRACTIONAL} cells in magnitude"
                    ));
                }
            }
            let mut renumbered: Vec<Bond> = listed
                .iter()
                .filter_map(|&(a, b, z)| {
                    let (a, b) = (kept[a]?, kept[b]?);
                    Some(if a <= b {
                        (a, b, z)
                    } else {
                        (b, a, lattice::neg3(z))
                    })
                })
                .collect();
            renumbered.sort_unstable();
            given = renumbered;
            BondSource::Given(&given)
        }
    };
    let kept_frac: Vec<V3> = rows.iter().map(|&i| frac[i]).collect();
    let kept_elem: Vec<String> = rows.iter().map(|&i| elements[i].clone()).collect();
    let (frac, elements, bond_source) = (&kept_frac[..], &kept_elem[..], source);

    let lattice = Lattice::new(&l)?;
    let wrapped: Vec<V3>;
    let shifted: Vec<Bond>;
    let (frac, bond_source) = match bond_source {
        // A supplied graph identifies atoms by row, even when their coordinates coincide. Wrap
        // the rows into the cell and shift each offset by the whole cells its rows moved, so that
        // a molecule takes the same coordinates however its rows are placed.
        BondSource::Given(listed) => {
            wrapped = lattice::wrap_into_cell(frac);
            let moved = cells_moved(frac, &wrapped);
            shifted = listed
                .iter()
                .map(|&(i, j, z)| (i, j, lattice::add3(lattice::sub3(z, moved[i]), moved[j])))
                .collect();
            (&wrapped[..], BondSource::Given(&shifted))
        }
        BondSource::Infer => {
            wrapped = bonds::wrap_sites(frac, elements, &lattice, &rows)?;
            (&wrapped[..], BondSource::Infer)
        }
    };
    let bonds = timed!(
        profile::ENV_BONDS,
        match bond_source {
            BondSource::Given(listed) => bonds::supplied_bonds(listed, &rows)?,
            BondSource::Infer => bonds::perceive_bonds(frac, elements, &lattice)?,
        }
    );
    let components = timed!(
        profile::ENV_COMPONENTS,
        lattice::lattice_components(frac.len(), &bonds, &rows)
    )?;
    let groups = timed!(
        profile::ENV_COMPONENTS,
        lattice::translation_groups(&components, frac, elements, &lattice, &bonds)
    );
    let moved = cells_moved(&kept_frac, frac);
    let canonical = timed!(
        profile::ENV_CANONICAL,
        canonical_crystal(
            &components,
            &groups,
            frac,
            elements,
            &bonds,
            &lattice,
            &rows,
            &moved
        )
    )?;
    let Canonical {
        frac,
        elements,
        bonds,
        components,
        anchors,
        l,
        to_input,
        mut provenance,
    } = canonical;
    provenance.rows = rows;
    provenance.moved = moved;
    provenance.wrapped = wrapped;
    provenance.elements = kept_elem;
    let (frac, elements) = (&frac[..], &elements[..]);
    let lattice = Lattice::new(&l)?;
    // Rotations are found in the canonical cell, which is primitive when the translation groups
    // give one: a supercell's lattice can lack rotations that the crystal has. A cell in which
    // a translation group stands for several components keeps its anchors (see
    // rotation_anchors).
    let groups = if anchors.len() == components.len() {
        timed!(profile::ENV_COMPONENTS, {
            let rotations = canonical::proper_automorphisms(&l);
            lattice::rotation_groups(&components, frac, elements, &lattice, &bonds, &rotations)
        })
    } else {
        anchors
            .into_iter()
            .map(|a| crate::lattice::RotationGroup {
                members: vec![a],
                errors: Vec::new(),
            })
            .collect()
    };
    let anchors: Vec<usize> = groups.iter().map(|g| g.members[0]).collect();
    let anchor_mates: Vec<Vec<(usize, Vec<OperationError>)>> = groups
        .into_iter()
        .map(|g| g.members[1..].iter().copied().zip(g.errors).collect())
        .collect();
    let linv = lattice.linv;
    let templates: Vec<Template> = crate::timed!(
        crate::profile::ENV_TEMPLATES,
        components
            .iter()
            .map(|component| {
                build_template(component, frac, elements, &l, &bonds, aut_cap, node_cap)
            })
            .collect()
    );
    let recip_spacing = [
        1.0 / linv.row(0).norm(),
        1.0 / linv.row(1).norm(),
        1.0 / linv.row(2).norm(),
    ];
    let mut template_indices: KeyMap<Vec<usize>> = KeyMap::default();
    let mut template_key_hash: Vec<u64> = Vec::with_capacity(templates.len());
    let mut hash_of_key: HashMap<u64, Vec<u64>> = HashMap::new();
    for (index, template) in templates.iter().enumerate() {
        let h = graph::combine(&template.key);
        match hash_of_key.get(&h) {
            Some(seen) => assert!(
                *seen == template.key,
                "WL key hash collision (distinct keys, same fnv)"
            ),
            None => {
                hash_of_key.insert(h, template.key.clone());
            }
        }
        template_key_hash.push(h);
        template_indices.entry(h).or_default().push(index);
    }
    let mut centroid_grids = vec![None; templates.len()];
    for indices in template_indices.values() {
        // Each template contributes 125 images. At 256 templates the 32,000 indices still
        // fit in the 15-bit field, which has 32,768 values.
        if !indices.is_empty()
            && indices.len() <= 256
            && l.norm() * linv.norm() < 1e4
            && indices.iter().all(|&j| {
                (linv * templates[j].centroid)
                    .iter()
                    .all(|x| x.is_finite() && x.abs() < 1e5)
            })
        {
            let centers: Vec<_> = indices
                .iter()
                .map(|&j| (j, templates[j].centroid))
                .collect();
            let tree = crate::timed!(
                profile::ENV_GRID,
                Arc::new(crate::spatial::PeriodicCentroids::new(&l, &linv, &centers))
            );
            for &j in indices {
                centroid_grids[j] = Some(Arc::clone(&tree));
            }
        }
    }
    Ok(Environment {
        shell_cache: Arc::new((0..templates.len()).map(|_| Mutex::new(None)).collect()),
        tie_cache: Arc::new((0..templates.len()).map(|_| Mutex::new(None)).collect()),
        template_fractions: templates.iter().map(|t| linv * t.centroid).collect(),
        centroid_grids,
        l,
        linv,
        templates,
        template_indices,
        template_key_hash,
        anchors,
        anchor_mates,
        recip_spacing,
        ldz: image_offset_table(&l),
        to_input,
        provenance: Arc::new(provenance),
    })
}

/// A molecule's atoms in a frame: element and position relative to the centroid in steps of
/// 1e-6 A, sorted, with the exact positions in the same order to break ties.
struct MoleculeKey<'e> {
    stepped: Vec<(&'e str, [i64; 3])>,
    exact: Vec<V3>,
    component: usize,
}

impl<'e> MoleculeKey<'e> {
    fn new(elements: impl Iterator<Item = &'e str>, rel: &[V3], qt: &M3, component: usize) -> Self {
        let mut atoms: Vec<((&'e str, [i64; 3]), V3)> = elements
            .zip(rel)
            .map(|(e, x)| {
                let y = qt * x;
                ((e, std::array::from_fn(|k| (y[k] * 1e6).round() as i64)), y)
            })
            .collect();
        atoms.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| exact_cmp(&a.1, &b.1)));
        MoleculeKey {
            stepped: atoms.iter().map(|a| a.0).collect(),
            exact: atoms.iter().map(|a| a.1).collect(),
            component,
        }
    }

    fn cmp(a: &Self, b: &Self) -> Ordering {
        a.stepped
            .cmp(&b.stepped)
            .then_with(|| exact_list_cmp(&a.exact, &b.exact))
    }

    /// Compare two sorted lists by their stepped keys, then by their exact positions.
    fn cmp_lists(a: &[Self], b: &[Self]) -> Ordering {
        a.iter()
            .map(|k| &k.stepped)
            .cmp(b.iter().map(|k| &k.stepped))
            .then_with(|| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| exact_list_cmp(&x.exact, &y.exact))
                    .find(|o| o.is_ne())
                    .unwrap_or(Ordering::Equal)
            })
    }
}

fn exact_cmp(a: &V3, b: &V3) -> Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

fn exact_list_cmp(a: &[V3], b: &[V3]) -> Ordering {
    a.iter()
        .zip(b)
        .map(|(x, y)| exact_cmp(x, y))
        .find(|o| o.is_ne())
        .unwrap_or(a.len().cmp(&b.len()))
}

/// The grid of canonical fractions, as steps per cell edge, on which tied candidates for the
/// origin compare the cell as each sees it: 1e-6 A in a 10 A cell.
const ORIGIN_GRID: f64 = 1e7;

/// A crystal in its canonical cell (see the canonical module), with its rows in canonical order.
struct Canonical {
    frac: Vec<V3>,
    elements: Vec<String>,
    bonds: Vec<Bond>,
    components: Vec<Component>,
    anchors: Vec<usize>,
    l: M3,
    to_input: (M3, V3),
    provenance: Provenance,
}

/// Rewrite the crystal in its canonical cell. Keep one component of each translation group when
/// the groups give a primitive cell, and all components otherwise; then the anchors are the
/// components that the input's verified groups name. Bonds keep their atoms and Cartesian
/// vectors, with offsets in the new cell. rows names each atom's caller row, and moved the whole
/// cells by which wrapping moved it: the caller's fractions of atom i are `frac[i]` + `moved[i]`.
#[expect(
    clippy::too_many_arguments,
    reason = "canonicalization needs both cell geometry and input row provenance"
)]
fn canonical_crystal(
    components: &[Component],
    groups: &TranslationGroups,
    frac: &[V3],
    elements: &[String],
    bonds: &[Bond],
    lattice: &Lattice,
    rows: &[usize],
    moved: &[[i64; 3]],
) -> Result<Canonical, String> {
    let l = &lattice.l;
    let n_components = components.len();
    let index = n_components / groups.groups.len().max(1);
    let uniform = groups.cliques && index > 1 && groups.groups.iter().all(|g| g.len() == index);
    let primitive = if uniform {
        canonical::primitive_basis(&groups.translations, index)
    } else {
        None
    };
    let mut p = primitive.unwrap_or_else(M3::identity);
    // A left-handed basis describes the same crystal, but the standard lattice is right-handed,
    // so q below would be a reflection that mirrors the crystal. Negating an edge keeps the
    // lattice and makes the basis right-handed.
    if (l * p).determinant() < 0.0 {
        p.set_column(2, &(-p.column(2)));
    }
    let bp = l * p;
    let c = canonical::niggli(&bp)?;
    let bn = bp * c;

    let at =
        |i: usize, z: &[i64; 3]| l * (frac[i] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64));
    let shapes: Vec<(V3, Vec<V3>)> = components
        .iter()
        .map(|(idx, off)| {
            let points: Vec<V3> = idx.iter().zip(off).map(|(&i, z)| at(i, z)).collect();
            let centroid = points.iter().sum::<V3>() / points.len() as f64;
            (centroid, points.iter().map(|x| x - centroid).collect())
        })
        .collect();
    // Compare equivalent bases by their sorted molecule keys. Positions rounded to 1e-6 Å
    // decide first. Exact positions break ties between copies within one step.
    let mut best: Option<(Vec<MoleculeKey<'_>>, M3, M3, M3)> = None;
    for u in canonical::proper_automorphisms(&bn) {
        let bu = bn * u;
        let r = canonical::standard_lattice(&bu).ok_or("the cell is too degenerate to reduce")?;
        let q = bu
            * r.try_inverse()
                .ok_or("the cell is too degenerate to reduce")?;
        let qt = q.transpose();
        let mut keys: Vec<MoleculeKey<'_>> = components
            .iter()
            .zip(&shapes)
            .enumerate()
            .map(|(k, ((idx, _), (_, rel)))| {
                MoleculeKey::new(idx.iter().map(|&i| elements[i].as_str()), rel, &qt, k)
            })
            .collect();
        keys.sort_by(MoleculeKey::cmp);
        let better = best
            .as_ref()
            .is_none_or(|b| MoleculeKey::cmp_lists(&keys, &b.0).is_lt());
        if better {
            best = Some((keys, u, r, q));
        }
    }
    let (keys, u, r, q) = best.expect("the identity is an automorphism");
    let rank_of_component: Vec<usize> = {
        let mut rank = vec![0usize; n_components];
        for (k, key) in keys.iter().enumerate() {
            rank[key.component] = k;
        }
        rank
    };
    // In a primitive cell keep one copy of each molecule: the one with the least key. Copies
    // whose keys tie exactly have the same shape and differ by rounding in their positions; take
    // the one whose small offset from the others is least in the canonical frame, which no change
    // of origin or row order affects.
    let qt = q.transpose();
    let pl = l * p;
    let pl_inv = pl.try_inverse().ok_or("lattice matrix is singular")?;
    let choose = |group: &[usize]| -> usize {
        let least = *group
            .iter()
            .min_by_key(|&&c| rank_of_component[c])
            .expect("groups are not empty");
        let tied: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&c| {
                MoleculeKey::cmp(&keys[rank_of_component[c]], &keys[rank_of_component[least]])
                    .is_eq()
            })
            .collect();
        let reference = shapes[least].0;
        let offset = |c: usize| {
            let d = shapes[c].0 - reference;
            qt * (d - pl * (pl_inv * d).map(|x| x.round()))
        };
        *tied
            .iter()
            .min_by(|&&a, &&b| exact_cmp(&offset(a), &offset(b)))
            .expect("least is tied with itself")
    };
    let kept: Vec<usize> = match primitive {
        Some(_) => groups.groups.iter().map(|g| choose(g)).collect(),
        None => (0..n_components).collect(),
    };
    let mut keeper: Vec<usize> = (0..n_components).collect();
    if primitive.is_some() {
        for (group, &k) in groups.groups.iter().zip(&kept) {
            for &c in group {
                keeper[c] = k;
            }
        }
    }
    let m = p * c * u;
    let minv = m.try_inverse().ok_or("lattice matrix is singular")?;
    let linv = l.try_inverse().ok_or("lattice matrix is singular")?;

    // Centre the cell on the molecule with the least key. Break ties by comparing the sorted
    // shape classes and relative centroids on the periodic ORIGIN_GRID.
    let mut class = vec![0usize; n_components];
    for (k, key) in keys.iter().enumerate() {
        let same = k > 0 && key.stepped == keys[k - 1].stepped;
        class[key.component] = if same {
            class[keys[k - 1].component]
        } else {
            k
        };
    }
    let mut tied: Vec<usize> = Vec::new();
    for key in keys.iter().take_while(|key| key.stepped == keys[0].stepped) {
        if !tied.contains(&keeper[key.component]) {
            tied.push(keeper[key.component]);
        }
    }
    let describe = |candidate: usize| -> Vec<(usize, [i64; 3])> {
        let mut seen: Vec<(usize, [i64; 3])> = kept
            .iter()
            .map(|&k| {
                let y = minv * (linv * (shapes[k].0 - shapes[candidate].0));
                (
                    class[k],
                    std::array::from_fn(|i| {
                        ((y[i] * ORIGIN_GRID).round() as i64).rem_euclid(ORIGIN_GRID as i64)
                    }),
                )
            })
            .collect();
        seen.sort_unstable();
        seen
    };
    let first = match tied[..] {
        [] => usize::MAX,
        [only] => only,
        _ => {
            let seen: Vec<Vec<(usize, [i64; 3])>> = tied.iter().map(|&c| describe(c)).collect();
            tied[(0..tied.len())
                .min_by(|&i, &j| seen[i].cmp(&seen[j]))
                .expect("several are tied")]
        }
    };
    let origin = shapes.get(first).map_or(V3::zeros(), |s| s.0);
    let start = linv * origin;

    let mut old_to_tmp = vec![usize::MAX; frac.len()];
    let mut tmp_old: Vec<usize> = Vec::new();
    for &c in &kept {
        for &i in &components[c].0 {
            old_to_tmp[i] = tmp_old.len();
            tmp_old.push(i);
        }
    }
    let tmp_frac: Vec<V3> = tmp_old
        .iter()
        .map(|&i| canonical::snap_frac(&(minv * (frac[i] - start))))
        .collect();
    let tmp_elem: Vec<String> = tmp_old.iter().map(|&i| elements[i].clone()).collect();
    let mut order: Vec<usize> = (0..tmp_old.len()).collect();
    order.sort_by(|&i, &j| canonical_row_order(&tmp_frac, &tmp_elem, i, j));
    let mut rank = vec![0usize; order.len()];
    for (k, &i) in order.iter().enumerate() {
        rank[i] = k;
    }
    let new_frac: Vec<V3> = order.iter().map(|&i| tmp_frac[i]).collect();
    let new_elem: Vec<String> = order.iter().map(|&i| tmp_elem[i].clone()).collect();
    let new_rows: Vec<usize> = order.iter().map(|&i| rows[tmp_old[i]]).collect();
    let mut new_bonds: Vec<Bond> = Vec::with_capacity(bonds.len());
    for &(i, j, z) in bonds {
        let (ti, tj) = (old_to_tmp[i], old_to_tmp[j]);
        if ti == usize::MAX || tj == usize::MAX {
            continue;
        }
        let v = minv * (frac[j] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64) - frac[i])
            - (tmp_frac[tj] - tmp_frac[ti]);
        let w = v.map(|x| x.round());
        if (v - w).abs().max() > 1e-6 {
            return Err("a bond offset is not whole in the canonical cell".into());
        }
        let w = [w[0] as i64, w[1] as i64, w[2] as i64];
        let (a, b) = (rank[ti], rank[tj]);
        new_bonds.push(if a <= b {
            (a, b, w)
        } else {
            (b, a, lattice::neg3(w))
        });
    }
    new_bonds.sort_unstable();
    let new_l = r.map(|x| canonical::snap(x, CELL_STEP));
    let new_components = lattice::lattice_components(new_frac.len(), &new_bonds, &new_rows)?;
    let new_components = order_components(new_components, &new_frac, &new_elem, &new_l);
    let mut component_of = vec![usize::MAX; new_frac.len()];
    for (c, (idx, _)) in new_components.iter().enumerate() {
        for &i in idx {
            component_of[i] = c;
        }
    }
    let anchors: Vec<usize> = if primitive.is_some() || groups.anchors.len() == n_components {
        (0..new_components.len()).collect()
    } else {
        let mut mapped: Vec<usize> = groups
            .anchors
            .iter()
            .map(|&a| component_of[rank[old_to_tmp[components[a].0[0]]]])
            .collect();
        mapped.sort_unstable();
        mapped.dedup();
        mapped
    };

    // Where each canonical atom lies in the caller's crystal. The caller's fractions of a
    // canonical point y are m y + start, so m times a canonical lattice vector is a vector of the
    // caller's lattice plus one of the index pure translations, each a multiple of 1 / index.
    let index = if primitive.is_some() { index } else { 1 };
    let scaled_m = m * index as f64;
    let scaled: [[i64; 3]; 3] =
        std::array::from_fn(|r| std::array::from_fn(|k| scaled_m[(r, k)].round() as i64));
    if (0..9).any(|k| (scaled_m[(k / 3, k % 3)] - scaled[k / 3][k % 3] as f64).abs() > 1e-6) {
        return Err("the canonical cell is not a whole fraction of the caller's cell".into());
    }
    let mut source = Vec::with_capacity(order.len());
    for &k in &order {
        let i = tmp_old[k];
        let unwrapped = minv * (frac[i] - start);
        let removed = unwrapped - tmp_frac[k];
        let whole = removed.map(|x| x.round());
        if (removed - whole).abs().max() > 1e-6 {
            return Err("a canonical position is not its kept atom moved by whole cells".into());
        }
        source.push((i, [whole[0] as i64, whole[1] as i64, whole[2] as i64]));
    }
    // Every group holds one copy per pure translation, so the first one names them all. The
    // search never needs their atom maps, so Provenance builds them on first use.
    let coset_deltas: Vec<V3> = match primitive {
        Some(_) => {
            let group = &groups.groups[0];
            let reference = shapes[group[0]].0;
            group[1..]
                .iter()
                .map(|&c| linv * (shapes[c].0 - reference))
                .collect()
        }
        None => Vec::new(),
    };
    let canonical_centroids: Vec<V3> = new_components
        .iter()
        .map(|(idx, off)| {
            idx.iter()
                .zip(off)
                .map(|(&i, z)| new_frac[i] + V3::new(z[0] as f64, z[1] as f64, z[2] as f64))
                .sum::<V3>()
                / idx.len() as f64
        })
        .collect();
    let placements: Vec<Vec<(usize, [i64; 3])>> = components
        .iter()
        .map(|(idx, off)| {
            let mut atoms: Vec<(usize, [i64; 3])> =
                idx.iter().copied().zip(off.iter().copied()).collect();
            atoms.sort_by_key(|&(i, _)| rows[i]);
            let first = atoms[0].1;
            atoms
                .iter()
                .map(|&(i, z)| (i, lattice::sub3(z, first)))
                .collect()
        })
        .collect();
    let mut molecules: Vec<InputMolecule> = Vec::with_capacity(n_components);
    for (c, atoms) in placements.into_iter().enumerate() {
        let t = component_of[rank[old_to_tmp[components[keeper[c]].0[0]]]];
        // The placement moves the component by the whole cells its first atom had.
        let first = components[c].1[components[c]
            .0
            .iter()
            .position(|&i| i == atoms[0].0)
            .expect("the first atom is in its component")];
        let centroid = shapes[c].0 - l * V3::new(first[0] as f64, first[1] as f64, first[2] as f64);
        let d = minv * (linv * centroid - start) - canonical_centroids[t];
        let whole = d.map(|x| x.round());
        if (new_l * (d - whole)).norm() > crate::provenance::ATTRIBUTION_TOL {
            return Err("a molecule of the cell is not a lattice image of its template".into());
        }
        molecules.push(InputMolecule {
            rows: atoms.iter().map(|&(i, _)| rows[i]).collect(),
            cells: atoms
                .iter()
                .map(|&(i, z)| lattice::sub3(z, moved[i]))
                .collect(),
            kept: atoms,
            bonds: Vec::new(),
            template: t,
            shift: [whole[0] as i64, whole[1] as i64, whole[2] as i64],
        });
    }
    let mut component_of_atom = vec![usize::MAX; frac.len()];
    for (c, (idx, _)) in components.iter().enumerate() {
        for &i in idx {
            component_of_atom[i] = c;
        }
    }
    let mut position = vec![usize::MAX; frac.len()];
    for molecule in &molecules {
        for (k, &(i, _)) in molecule.kept.iter().enumerate() {
            position[i] = k;
        }
    }
    for &(i, j, _) in bonds {
        let c = component_of_atom[i];
        debug_assert_eq!(c, component_of_atom[j], "a bond joins two molecules");
        let (a, b) = (position[i], position[j]);
        if a != b {
            molecules[c].bonds.push([a.min(b), a.max(b)]);
        }
    }
    for molecule in &mut molecules {
        molecule.bonds.sort_unstable();
        molecule.bonds.dedup();
    }
    molecules.sort_by_key(|molecule| molecule.rows[0]);
    let mut place_of_row = vec![None; rows.iter().max().map_or(0, |&r| r + 1)];
    for (c, molecule) in molecules.iter().enumerate() {
        for (k, &row) in molecule.rows.iter().enumerate() {
            place_of_row[row] = Some((c, k));
        }
    }
    let provenance = Provenance {
        source,
        template_atoms: new_components
            .iter()
            .map(|(idx, off)| idx.iter().copied().zip(off.iter().copied()).collect())
            .collect(),
        scaled,
        index: index as i64,
        coset_deltas,
        cosets: OnceLock::new(),
        // build_environment moves in the kept atoms' rows, cells, positions and elements, which
        // it owns, rather than copying them here.
        rows: Vec::new(),
        moved: Vec::new(),
        wrapped: Vec::new(),
        elements: Vec::new(),
        input_l: *l,
        molecules,
        place_of_row,
    };
    Ok(Canonical {
        frac: new_frac,
        elements: new_elem,
        bonds: new_bonds,
        components: new_components,
        anchors,
        l: new_l,
        to_input: (q, origin),
        provenance,
    })
}

/// Map a pose (r, t) from the canonical frame of src into that of tgt to the pose between the
/// callers' frames of the two crystals.
#[must_use]
pub fn input_pose(src: &Environment, tgt: &Environment, r: &M3, t: &V3) -> (M3, V3) {
    let ((qs, cs), (qt, ct)) = (src.to_input, tgt.to_input);
    (
        qt * r * qs.transpose(),
        qt * (t - r * qs.transpose() * cs) + ct,
    )
}

pub(crate) struct Task<'a> {
    pub(crate) anchor: usize,
    pub(crate) forward: bool, // Whether src is the first environment of the comparison.
    pub(crate) src: &'a Environment,
    pub(crate) tgt: &'a Environment,
    pub(crate) copies: &'a [Vec<usize>], // Target templates in each source template's verified class.
    pub(crate) shell: Arc<Vec<ShellMol>>,
    pub(crate) candidates: Vec<&'a [usize]>, // WL-key matches for coarse and semi-coarse ranking.
    pub(crate) n_c: f64,                     // Atoms in the shell.
}

impl<'a> Task<'a> {
    pub(crate) fn new(
        anchor: usize,
        forward: bool,
        src: &'a Environment,
        tgt: &'a Environment,
        copies: &'a [Vec<usize>],
        shell: Arc<Vec<ShellMol>>,
    ) -> Self {
        let n_c = shell.iter().map(|mol| mol.n).sum::<usize>() as f64;
        let candidates = coarse::shell_candidates(&shell, src, tgt);
        Task {
            anchor,
            forward,
            src,
            tgt,
            copies,
            shell,
            candidates,
            n_c,
        }
    }
}

/// Order overlays by score and, among equal scores, by the most matched molecules, as each
/// anchor's own search prefers.
fn better_first(a: &Overlay, b: &Overlay) -> Ordering {
    a.rmsd.total_cmp(&b.rmsd).then(b.nmatched.cmp(&a.nmatched))
}

/// The candidates that resolve_best resolves at once. It is fixed, not the number of threads, so
/// that the candidates resolved, and so the result, do not depend on the number of workers.
const RESOLVE_BATCH: usize = 8;

/// Resolve candidates in WL score order. At a fixed pose, the WL score bounds the score of
/// every bond-preserving map. Refitting can improve that score, so stopping when the next WL
/// score reaches the best resolved score is a heuristic. Isomorphic candidates count as resolved
/// from the start. On 480 sample pairs this stop gave the same scores as full resolution. A
/// fixed cap of 32 resolutions lost up to 0.13 Å on three pairs. WL order breaks ties.
fn resolve_best(
    mut candidates: Vec<Overlay>,
    parallel: bool,
    resolve: impl Fn(&Overlay) -> Overlay + Sync,
) -> Option<Overlay> {
    candidates.sort_by(better_first);
    let mut best: Option<(usize, Overlay)> = None;
    let keep = |position: usize, hit: Overlay, best: &mut Option<(usize, Overlay)>| {
        let better = best
            .as_ref()
            .is_none_or(|(p, current)| better_first(&hit, current).then(position.cmp(p)).is_lt());
        if better {
            *best = Some((position, hit));
        }
    };
    if let Some(position) = candidates.iter().position(|hit| hit.isomorphic) {
        keep(position, candidates[position].clone(), &mut best);
    }
    let pending: Vec<usize> = (0..candidates.len())
        .filter(|&k| !candidates[k].isomorphic)
        .collect();
    let mut next = 0;
    while next < pending.len() {
        let bound = &candidates[pending[next]];
        if best
            .as_ref()
            .is_some_and(|(_, current)| better_first(current, bound).is_le())
        {
            break;
        }
        let batch = &pending[next..(next + RESOLVE_BATCH).min(pending.len())];
        let scored: Vec<Overlay> = if parallel {
            batch.par_iter().map(|&k| resolve(&candidates[k])).collect()
        } else {
            batch.iter().map(|&k| resolve(&candidates[k])).collect()
        };
        for (&k, hit) in batch.iter().zip(scored) {
            keep(k, hit, &mut best);
        }
        next += batch.len();
    }
    best.map(|(_, hit)| hit)
}

pub type Unmatched = [Vec<usize>; 2];

/// Return the best shell fit in the requested direction. When searching both directions, keep
/// the worse fit so that a low score requires a good fit in each. Each direction has its own
/// search budget.
pub fn similarity(
    env_a: &Environment,
    env_b: &Environment,
    settings: &Settings,
    skip_reverse: bool,
    parallel: bool,
) -> Result<(Overlay, Unmatched), String> {
    // Fine descent uses graph isomorphism classes to rule out false positives from WL keys.
    // Coarse and semi-coarse ranking still use WL-key groups.
    let classes = timed!(
        profile::PAIR_ISO_CLASSES,
        IsoClasses::build(env_a, env_b, settings.iso_vf2_node_cap)
    );
    let unmatched = [classes.unmatched(true), classes.unmatched(false)];

    let forward = || directed(env_a, env_b, &classes, settings, true, parallel);
    let reverse = || directed(env_a, env_b, &classes, settings, false, parallel);
    let hit = match settings.direction {
        Direction::AToB => forward()?,
        Direction::BToA => reverse()?,
        // A self-comparison would search the same shells twice.
        Direction::Both if skip_reverse => forward()?,
        // Only a source with anchors has a shell to place against the other crystal.
        Direction::Both => match (env_a.anchors.is_empty(), env_b.anchors.is_empty()) {
            (true, true) => return Err("crystal has no anchors".into()),
            (false, true) => forward()?,
            (true, false) => reverse()?,
            (false, false) => {
                let (a_to_b, b_to_a) = if parallel {
                    rayon::join(forward, reverse)
                } else {
                    (forward(), reverse())
                };
                keep_worse(a_to_b?, b_to_a?)
            }
        },
    };
    Ok((hit, unmatched))
}

/// Search the anchor shells of one direction. The probe uses base WL poses and any enabled
/// triangle seeds. If every molecular RMSD is below 1 Å, return its overlay. Otherwise, run the
/// full search and keep the better result.
fn directed(
    env_a: &Environment,
    env_b: &Environment,
    classes: &IsoClasses,
    settings: &Settings,
    forward: bool,
    parallel: bool,
) -> Result<Overlay, String> {
    let search_with =
        |settings: &Settings| search(env_a, env_b, classes, settings, forward, parallel);
    if settings.probe_exhaustiveness == 0 {
        return search_with(settings);
    }

    let probe_settings = Settings {
        n_random: 0,
        seed_num_wl: 0,
        seed_prefilter: settings.probe_exhaustiveness,
        outer_max_iters: settings.probe_exhaustiveness,
        ..settings.clone()
    };
    let probe = search_with(&probe_settings)?;
    if probe.assignment.match_rmsds.iter().all(|&rmsd| rmsd < 1.0) {
        return Ok(probe);
    }
    Ok(keep_better(probe, search_with(settings)?))
}

fn keep_better(probe: Overlay, full: Overlay) -> Overlay {
    if better_first(&probe, &full).is_lt() {
        Overlay {
            n_seeds_tried: full.n_seeds_tried,
            ..probe
        }
    } else {
        full
    }
}

/// Equal scores favour fewer matched molecules. An exact tie favours A to B.
fn keep_worse(a_to_b: Overlay, b_to_a: Overlay) -> Overlay {
    let n_seeds_tried = a_to_b.n_seeds_tried + b_to_a.n_seeds_tried;
    let worse = if better_first(&a_to_b, &b_to_a).is_lt() {
        b_to_a
    } else {
        a_to_b
    };
    Overlay {
        n_seeds_tried,
        ..worse
    }
}

/// Algorithm 1 of the paper. Each job overlays one anchor shell of the source crystal, a if
/// forward and b otherwise, against the other crystal. Prescore only seed pools that exceed the
/// per-job limit. Refine the survivors, rank them together and descend them within budget.
/// Resolve selected descents to graph isomorphisms before choosing the score.
fn search(
    env_a: &Environment,
    env_b: &Environment,
    classes: &IsoClasses,
    settings: &Settings,
    forward: bool,
    parallel: bool,
) -> Result<Overlay, String> {
    let (src, tgt) = if forward {
        (env_a, env_b)
    } else {
        (env_b, env_a)
    };
    let anchors = src.searched_anchors(settings.m)?;
    if anchors.is_empty() {
        return Err("crystal has no anchors".into());
    }

    let copies = classes.copies(forward, !forward);
    let moments = SemiCoarseMoments::new(src, tgt, settings.seed_refine_min_wl);
    let shell = |&anchor: &usize| timed!(profile::PAIR_SHELLS, src.shell(anchor, settings.m));
    let shells: Vec<Arc<Vec<ShellMol>>> = if parallel {
        anchors.par_iter().map(shell).collect::<Result<_, _>>()?
    } else {
        anchors.iter().map(shell).collect::<Result<_, _>>()?
    };
    let tasks: Vec<Task<'_>> = anchors
        .into_iter()
        .zip(shells)
        .map(|(anchor, shell)| Task::new(anchor, forward, src, tgt, &copies, shell))
        .collect();

    let prefilter = if settings.seed_prefilter == 0 {
        0
    } else if settings.outer_max_iters == 0 {
        settings.seed_prefilter
    } else {
        settings
            .seed_prefilter
            .max(settings.outer_max_iters.div_ceil(tasks.len()))
    };
    // A pair with 2-16 anchor jobs can have hundreds of seeds per job. Score seeds in flat
    // passes to expose more parallel work. Collect each pass in input order.
    let poses = |(task_index, task): (usize, &Task<'_>)| {
        // Derive the random stream from the anchor and rng so thread scheduling cannot change it.
        // Jobs in opposite directions with the same anchor index use the same stream.
        let job_seed = (task.anchor as u64) ^ settings.rng.wrapping_mul(0x9E3779B97F4A7C15);
        // When a pool exceeds its limit, rank WL, triangle and grid seeds together within that job.
        let seeds = timed!(profile::SEED_POSES, {
            let mut candidates = seeds::wl_base_poses(task, settings);
            candidates.extend(seeds::triangle_seeds(task, settings)?);
            candidates.extend(seeds::grid_seeds(task, settings, job_seed));
            candidates
        });
        Ok::<_, String>(
            seeds
                .into_iter()
                .map(|(r, t)| (task_index, r, t))
                .collect::<Vec<_>>(),
        )
    };
    // Each workspace reuses fits keyed by subsets of one shell. Discard those entries when
    // switching jobs, where the same subset would identify different molecules.
    type Slot = Option<(usize, CoarseWorkspace)>;
    fn workspace_for(slot: &mut Slot, task_index: usize, shell_len: usize) -> &mut CoarseWorkspace {
        if slot.as_ref().is_none_or(|(held, _)| *held != task_index) {
            *slot = Some((task_index, CoarseWorkspace::new(shell_len)));
        }
        &mut slot
            .as_mut()
            .expect("workspace belongs to the current task")
            .1
    }
    let prescore = |slot: &mut Slot, &(task_index, r, t): &(usize, M3, V3)| {
        let task = &tasks[task_index];
        let workspace = workspace_for(slot, task_index, task.shell.len());
        let (score, r, t) = coarse::coarse_refine(
            r,
            t,
            task,
            settings,
            settings.seed_prefilter_iters,
            workspace,
        );
        (score, task_index, r, t)
    };
    let refine = |slot: &mut Slot, &(_, task_index, r, t): &(f64, usize, M3, V3)| {
        let task = &tasks[task_index];
        let workspace = workspace_for(slot, task_index, task.shell.len());
        let (score, r, t) = coarse::semi_coarse_refine(r, t, task, settings, &moments, workspace);
        (score, task_index, r, t)
    };

    let budget = if settings.outer_max_iters == 0 {
        usize::MAX
    } else {
        settings.outer_max_iters
    };
    let patience = if settings.outer_patience == 0 {
        usize::MAX
    } else {
        settings.outer_patience
    };
    let mut best: Vec<Option<Overlay>> = vec![None; tasks.len()];
    let mut best_f = vec![f64::INFINITY; tasks.len()];
    let mut tried = 0usize;
    let mut descended: Vec<(usize, M3, V3)> = Vec::new();
    let mut all_candidates: Vec<Overlay> = Vec::new();
    let tolerance = PoseTolerance::new(settings);
    let mut best_score = f64::INFINITY;
    let mut issued = 0usize;
    let pools: Vec<Vec<(usize, M3, V3)>> = if parallel {
        tasks
            .par_iter()
            .enumerate()
            .map(poses)
            .collect::<Result<_, _>>()?
    } else {
        tasks
            .iter()
            .enumerate()
            .map(poses)
            .collect::<Result<_, _>>()?
    };
    // A seed pool that already fits the per-job limit goes straight to semi-coarse scoring.
    let (cut, kept): (Vec<_>, Vec<_>) = pools
        .into_iter()
        .partition(|pool| prefilter > 0 && pool.len() > prefilter);
    let flat: Vec<(usize, M3, V3)> = cut.iter().flatten().copied().collect();
    let prescored: Vec<(f64, usize, M3, V3)> = timed!(profile::SEED_PREFILTER, {
        if parallel {
            flat.par_iter().map_init(|| None, prescore).collect()
        } else {
            let mut slot = None;
            flat.iter().map(|seed| prescore(&mut slot, seed)).collect()
        }
    });
    let mut survivors: Vec<(f64, usize, M3, V3)> = Vec::new();
    let mut rest = prescored.as_slice();
    for pool in &cut {
        let (scored, tail) = rest.split_at(pool.len());
        rest = tail;
        let mut scored = scored.to_vec();
        scored.select_nth_unstable_by(prefilter, |a, b| a.0.total_cmp(&b.0));
        scored.truncate(prefilter);
        survivors.extend(scored);
    }
    survivors.extend(
        kept.into_iter()
            .flatten()
            .map(|(task_index, r, t)| (0.0, task_index, r, t)),
    );
    survivors.sort_by_key(|&(_, task_index, _, _)| task_index);
    let mut candidates: Vec<(f64, usize, M3, V3)> = timed!(
        profile::SEED_REFINE,
        if parallel {
            survivors.par_iter().map_init(|| None, refine).collect()
        } else {
            let mut slot = None;
            survivors
                .iter()
                .map(|seed| refine(&mut slot, seed))
                .collect()
        }
    );
    let lex = |x: &[f64], y: &[f64]| {
        x.iter()
            .zip(y)
            .map(|(a, b)| a.total_cmp(b))
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    };
    candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| lex(a.3.as_slice(), b.3.as_slice()))
            .then_with(|| lex(a.2.as_slice(), b.2.as_slice()))
    });
    if candidates.is_empty() {
        candidates.push((f64::INFINITY, 0, M3::identity(), V3::zeros()));
    }

    let mut stale = 0usize;
    let mut queue = candidates.into_iter();
    let mut next_candidate = || {
        if issued >= budget {
            return None;
        }
        for (_, task_index, r, t) in queue.by_ref() {
            let task = &tasks[task_index];
            if descended
                .iter()
                .any(|(ti, r2, t2)| *ti == task_index && tolerance.close(&r, &t, r2, t2, task.tgt))
            {
                continue;
            }
            descended.push((task_index, r, t));
            issued += 1;
            return Some((task_index, r, t));
        }
        None
    };
    let descend_one = |&(task_index, r, t): &(usize, M3, V3)| {
        let task = &tasks[task_index];
        timed!(profile::DESCEND, descent::descend(r, t, task, settings))
    };
    let to_overlay = |task_index: usize, hit: Descend| {
        let task = &tasks[task_index];
        Overlay {
            isomorphic: hit.isomorphic,
            rmsd: (hit.f / task.n_c).sqrt(),
            nmatched: hit.matched,
            r: hit.r,
            t: hit.t,
            assignment: hit.assignment,
            n_seeds_tried: 0,
            forward: task.forward,
            inverted: hit.r.determinant() < 0.0,
            anchor: task.anchor,
            map_r: hit.r,
        }
    };
    let mut consume = |task_index: usize, hit: Descend| {
        tried += 1;
        let f = hit.f;
        let matched = hit.matched;
        let isomorphic = hit.isomorphic;
        let candidate = to_overlay(task_index, hit);
        all_candidates.push(candidate.clone());
        let slot = &mut best[task_index];
        if f < best_f[task_index]
            || (f == best_f[task_index]
                && slot
                    .as_ref()
                    .is_none_or(|current| matched > current.nmatched))
        {
            best_f[task_index] = f;
            *slot = Some(candidate);
        }
        // No score can fall below zero, so an overlay that matches every shell molecule within
        // RMSD_PRECISION ends the search: more descents could improve the score only below the
        // precision of the data. A WL-gated cost is a lower bound only; stop only when it
        // preserves bonds, so the resolved score is the same.
        let task = &tasks[task_index];
        if f <= task.n_c * RMSD_PRECISION * RMSD_PRECISION
            && matched == task.shell.len()
            && isomorphic
        {
            return true;
        }
        let score = slot
            .as_ref()
            .expect("each completed descent has a best overlay")
            .rmsd;
        if score < best_score {
            best_score = score;
            stale = 0;
        } else {
            stale += 1;
        }
        stale >= patience
    };
    if parallel {
        // Evaluate batches sized to the Rayon pool. Consume results in seed order to preserve
        // serial stopping and tie-breaking. Some results in the last batch may be unused, and
        // so is their error, as a serial search would not have run them.
        let chunk = rayon::current_num_threads();
        'search: loop {
            let batch: Vec<_> = std::iter::from_fn(&mut next_candidate)
                .take(chunk)
                .collect();
            if batch.is_empty() {
                break;
            }
            let hits: Vec<Result<Descend, String>> = batch.par_iter().map(descend_one).collect();
            for (pose, hit) in batch.into_iter().zip(hits) {
                if consume(pose.0, hit?) {
                    break 'search;
                }
            }
        }
    } else {
        while let Some(pose) = next_candidate() {
            if consume(pose.0, descend_one(&pose)?) {
                break;
            }
        }
    }

    let resolve = |overlay: &Overlay| {
        let task = tasks
            .iter()
            .find(|task| task.anchor == overlay.anchor)
            .expect("every candidate comes from a task");
        resolve::resolve_isomorphisms(overlay, task, settings, classes, parallel)
    };
    let picked = timed!(
        profile::RESOLVE,
        resolve_best(all_candidates, parallel, resolve)
    );
    let mut picked = picked.ok_or("no anchor produced a result")?;
    picked.n_seeds_tried = tried;
    if picked.rmsd > settings.lam + 1e-9 {
        return Err(format!(
            "score {} exceeds the ceiling {}",
            picked.rmsd, settings.lam
        ));
    }
    Ok(picked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::Assignment;

    fn overlay(rmsd: f64, nmatched: usize, anchor: usize) -> Overlay {
        Overlay {
            isomorphic: true,
            rmsd,
            nmatched,
            r: M3::identity(),
            t: V3::zeros(),
            assignment: Assignment::unmatched(0),
            n_seeds_tried: 0,
            forward: true,
            inverted: false,
            anchor,
            map_r: M3::identity(),
        }
    }

    #[test]
    fn a_tie_in_score_goes_to_the_most_matched_molecules() {
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let all = [overlay(1.5, 2, 0), overlay(1.5, 5, 1), overlay(1.5, 3, 2)];
            let scored = order.iter().map(|&k| all[k].clone()).collect();
            assert_eq!(
                resolve_best(scored, false, Overlay::clone).map(|hit| hit.anchor),
                Some(1)
            );
        }
    }

    #[test]
    fn a_lower_score_wins_over_more_matched_molecules() {
        let scored = vec![overlay(1.5, 5, 0), overlay(1.25, 1, 1)];
        assert_eq!(
            resolve_best(scored, false, Overlay::clone).map(|hit| hit.anchor),
            Some(1)
        );
        assert!(resolve_best(Vec::new(), false, Overlay::clone).is_none());
    }

    #[test]
    fn the_better_of_the_probe_and_the_full_search_is_kept() {
        let (probe, mut full) = (overlay(1.25, 3, 0), overlay(1.5, 5, 1));
        full.n_seeds_tried = 61;
        let picked = keep_better(probe.clone(), full.clone());
        assert_eq!(
            (picked.anchor, picked.rmsd, picked.n_seeds_tried),
            (0, 1.25, 61)
        );
        let picked = keep_better(overlay(2.0, 5, 0), full.clone());
        assert_eq!(
            (picked.anchor, picked.rmsd, picked.n_seeds_tried),
            (1, 1.5, 61)
        );
        assert_eq!(keep_better(overlay(1.5, 6, 0), full.clone()).anchor, 0);
        assert_eq!(keep_better(overlay(1.5, 5, 0), full).anchor, 1);
    }

    #[test]
    fn the_worse_direction_is_kept_with_the_descents_of_both() {
        // Bug caught: the better direction kept, or the descents of one direction dropped.
        let forward = |rmsd, nmatched| Overlay {
            n_seeds_tried: 11,
            ..overlay(rmsd, nmatched, 0)
        };
        let reverse = || Overlay {
            forward: false,
            n_seeds_tried: 7,
            ..overlay(1.5, 5, 0)
        };
        let picked = keep_worse(forward(1.25, 3), reverse());
        assert_eq!(
            (picked.forward, picked.rmsd, picked.n_seeds_tried),
            (false, 1.5, 18)
        );
        let picked = keep_worse(forward(2.0, 5), reverse());
        assert_eq!(
            (picked.forward, picked.rmsd, picked.n_seeds_tried),
            (true, 2.0, 18)
        );
        assert!(
            !keep_worse(forward(1.5, 6), reverse()).forward,
            "equal scores favour fewer matched molecules"
        );
        assert!(
            keep_worse(forward(1.5, 5), reverse()).forward,
            "an exact tie favours A to B"
        );
    }

    /// An unresolved candidate: its WL map breaks a bond, and resolution would give it `resolved`.
    fn unverified(wl: f64, nmatched: usize, anchor: usize) -> Overlay {
        Overlay {
            isomorphic: false,
            ..overlay(wl, nmatched, anchor)
        }
    }

    fn run(candidates: Vec<Overlay>, resolved: &[f64]) -> (Option<usize>, usize) {
        let count = std::sync::atomic::AtomicUsize::new(0);
        let best = resolve_best(candidates, false, |hit| {
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Overlay {
                isomorphic: true,
                rmsd: resolved[hit.anchor],
                ..hit.clone()
            }
        });
        (best.map(|hit| hit.anchor), count.into_inner())
    }

    #[test]
    fn resolution_keeps_the_tied_overlay_with_more_matched_molecules() {
        let candidates = vec![
            unverified(1.5, 2, 0),
            unverified(1.5, 5, 1),
            unverified(2.0, 9, 2),
        ];
        assert_eq!(run(candidates, &[1.5, 1.5, 2.0]).0, Some(1));
    }

    #[test]
    fn a_verified_fit_ranked_below_an_unverified_one_still_counts() {
        let candidates = vec![unverified(0.0, 1, 0), overlay(1e-4, 1, 1)];
        assert_eq!(run(candidates, &[1.0, 1e-4]), (Some(1), 1));
    }

    #[test]
    fn resolution_continues_while_a_wl_score_lies_below_the_best_resolved() {
        let mut candidates = vec![unverified(0.1, 1, 0)];
        candidates.extend((1..12).map(|k| unverified(0.1 + 0.01 * k as f64, 1, k)));
        // The first eight resolve to 5 A, so the ninth, at a WL score of 0.18 A, must be resolved.
        let mut resolved = vec![5.0; 12];
        resolved[8] = 0.2;
        assert_eq!(run(candidates, &resolved), (Some(8), 12));
    }

    #[test]
    fn resolution_stops_once_no_wl_score_lies_below_the_best_resolved() {
        let candidates: Vec<_> = (0..20)
            .map(|k| unverified(0.1 * (k + 1) as f64, 1, k))
            .collect();
        let resolved: Vec<f64> = (0..20).map(|k| 0.1 * (k + 1) as f64 + 0.05).collect();
        assert_eq!(run(candidates, &resolved), (Some(0), RESOLVE_BATCH));
    }

    #[test]
    fn resolution_runs_until_the_bound_stops_it() {
        let mut candidates: Vec<_> = (0..40).map(|k| unverified(0.01 * k as f64, 1, k)).collect();
        candidates.push(overlay(3.5, 1, 40));
        let mut resolved = vec![4.0; 41];
        resolved[33] = 3.0;
        assert_eq!(run(candidates, &resolved), (Some(33), 40));
    }
}
