//! Every element-preserving isomorphism maps the molecular 2-core onto the 2-core, or the
//! tree centre onto the tree centre. VF2 enumerates mappings there. The attached trees
//! can be paired separately, so gamma_iso can optimize those pairings at each pose.
//! Weisfeiler-Lehman (WL) labels restrict which atoms can pair during scoring.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::linalg::V3;

pub const WL_ROUNDS: usize = 8;

/// Return the 64-bit FNV-1a digest of bytes, which is the same across runs and platforms. The
/// initial WL label of an element is the digest of its symbol.
pub(crate) fn fnv(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub(crate) fn combine(parts: &[u64]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for part in parts {
        for byte in part.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[must_use]
pub fn wl_labels(elements: &[String], adjacency: &[Vec<usize>]) -> Vec<u64> {
    let mut labels: Vec<u64> = elements.iter().map(|e| fnv(e.as_bytes())).collect();
    let mut next = Vec::with_capacity(labels.len());
    let mut parts = Vec::new();
    for _ in 0..WL_ROUNDS {
        next.clear();
        for (i, row) in adjacency.iter().enumerate() {
            parts.clear();
            parts.push(labels[i]);
            parts.extend(row.iter().map(|&j| labels[j]));
            parts[1..].sort_unstable();
            next.push(combine(&parts));
        }
        std::mem::swap(&mut labels, &mut next);
    }
    labels
}

/// Return the 2-core for a connected cyclic graph or the one- or two-atom centre for a tree.
/// For each peeled atom, parent points one step towards the core.
#[must_use]
pub fn peel_forest(
    n: usize,
    adjacency: &[Vec<usize>],
) -> (Vec<usize>, Vec<Option<usize>>, Vec<Vec<usize>>) {
    let mut degrees: Vec<usize> = adjacency.iter().map(|row| row.len()).collect();
    let mut alive = vec![true; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut remaining = n;
    loop {
        let leaves: Vec<usize> = (0..n).filter(|&i| alive[i] && degrees[i] <= 1).collect();
        if leaves.is_empty() || remaining - leaves.len() < 1 || remaining <= 2 {
            break;
        }
        for &i in &leaves {
            alive[i] = false;
            remaining -= 1;
            for &j in &adjacency[i] {
                if alive[j] {
                    parent[i] = Some(j);
                    degrees[j] -= 1;
                }
            }
        }
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &ancestor) in parent.iter().enumerate() {
        if let Some(p) = ancestor {
            children[p].push(i);
        }
    }
    let core: Vec<usize> = (0..n).filter(|&i| alive[i]).collect();
    (core, parent, children)
}

#[derive(Clone)]
pub struct Template {
    pub coords: Vec<V3>, // Cartesian home-copy coordinates.
    pub elements: Vec<String>,
    pub adjacency: Vec<Vec<usize>>,
    pub wl: Vec<u64>,
    pub key: Vec<u64>, // Equal sorted WL label multisets are required for isomorphism.
    // Store WL classes in label order so same-key templates align. Gamma can pair singleton
    // classes directly and solve assignments only in classes with multiple atoms.
    pub wl_singletons: Vec<usize>,
    pub wl_multi: Vec<Vec<usize>>,
    pub centroid: V3,
    pub core: Vec<usize>,
    pub children: Vec<Vec<usize>>,
    pub canon: Vec<u64>, // Hash of the rooted subtree at each atom.
    pub(crate) child_groups: OnceLock<Vec<BTreeMap<u64, Vec<usize>>>>,
    pub(crate) wl_free: OnceLock<bool>,
    pub(crate) centered: OnceLock<Vec<V3>>,
    pub(crate) aut_cores: OnceLock<Vec<Vec<usize>>>,
    pub aut_caps: (usize, usize), // Maximum mappings and VF2 nodes, respectively.
}

impl Template {
    pub fn centered_coords(&self) -> &[V3] {
        self.centered
            .get_or_init(|| self.coords.iter().map(|p| p - self.centroid).collect())
    }

    /// Certify arbitrary within-class permutations if each WL class has identical external
    /// neighbours and its internal graph is complete or empty.
    pub fn wl_permutations_are_isomorphisms(&self) -> bool {
        *self.wl_free.get_or_init(|| {
            self.wl_multi.iter().all(|block| {
                let first = block[0];
                let internal = self.adjacency[first]
                    .iter()
                    .filter(|i| block.contains(i))
                    .count();
                (internal == 0 || internal == block.len() - 1)
                    && block.iter().all(|&i| {
                        self.adjacency[i]
                            .iter()
                            .filter(|j| block.contains(j))
                            .count()
                            == internal
                            && self.adjacency[i]
                                .iter()
                                .filter(|j| !block.contains(j))
                                .eq(self.adjacency[first].iter().filter(|j| !block.contains(j)))
                    })
            })
        })
    }

    pub fn n_atoms(&self) -> usize {
        self.elements.len()
    }

    /// Cache the images of the core atoms under self-isomorphisms. A bond-preserving WL
    /// correspondence already gives a valid map, so resolution can skip this search.
    ///
    /// Either cap can stop VF2 before it lists every automorphism. Keep the maps VF2 found and
    /// add the identity if it is missing. Gamma minimizes over the available maps.
    pub fn aut_cores(&self) -> &[Vec<usize>] {
        self.aut_cores.get_or_init(|| {
            crate::timed!(crate::profile::ENV_AUTOMORPHISMS, {
                let (aut_cap, node_cap) = self.aut_caps;
                let identity: Vec<usize> = (0..self.n_atoms()).collect();
                let mut auts = template_isomorphisms_partial(self, self, aut_cap, node_cap);
                if !auts.contains(&identity) {
                    auts.push(identity);
                }
                auts.iter()
                    .map(|aut| self.core.iter().map(|&i| aut[i]).collect())
                    .collect()
            })
        })
    }
}

pub fn grouped_children(template: &Template, atom: usize) -> &BTreeMap<u64, Vec<usize>> {
    &template.child_groups.get_or_init(|| {
        template
            .children
            .iter()
            .map(|children| {
                let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
                // Keep children in ascending atom order so the identity core map extends to the
                // identity on all atoms.
                for &child in children {
                    groups.entry(template.canon[child]).or_default().push(child);
                }
                groups
            })
            .collect()
    })[atom]
}

/// Return full-length maps with usize::MAX outside the core. Candidate core atoms must
/// agree in full-graph WL label and in the hash of their attached tree forms.
pub fn subgraph_isomorphisms(
    a: &Template,
    b: &Template,
    limit: usize,
    node_cap: usize,
) -> Result<Vec<Vec<usize>>, String> {
    let (found, exhausted) = subgraph_isomorphisms_impl::<true>(a, b, limit, node_cap);
    if exhausted {
        Err("isomorphism search exceeded the node cap".into())
    } else {
        Ok(found)
    }
}

/// Return the complete core maps found so far and a flag for exceeding the node cap.
/// The flag is false if the mapping cap ended the search.
fn subgraph_isomorphisms_impl<const FAST: bool>(
    a: &Template,
    b: &Template,
    limit: usize,
    node_cap: usize,
) -> (Vec<Vec<usize>>, bool) {
    if limit == 0 || a.core.len() != b.core.len() {
        return (Vec::new(), false);
    }
    let n = a.n_atoms();
    let in_b: Vec<bool> = {
        let mut mask = vec![false; b.n_atoms()];
        for &j in &b.core {
            mask[j] = true;
        }
        mask
    };
    // Require matching hashes of the sorted tree forms before accepting a core pair. Equal
    // WL labels alone can leave extend_mapping without the corresponding branch.
    let child_key = |t: &Template, i: usize| -> u64 {
        let mut forms: Vec<u64> = t.children[i].iter().map(|&c| t.canon[c]).collect();
        forms.sort_unstable();
        combine(&forms)
    };
    let b_keys: Vec<u64> = (0..b.n_atoms()).map(|j| child_key(b, j)).collect();
    let candidates: Vec<Vec<usize>> = a
        .core
        .iter()
        .map(|&i| {
            let ki = child_key(a, i);
            b.core
                .iter()
                .copied()
                .filter(|&j| a.wl[i] == b.wl[j] && ki == b_keys[j])
                .collect()
        })
        .collect();
    if candidates
        .iter()
        .any(|options: &Vec<usize>| options.is_empty())
    {
        return (Vec::new(), false);
    }

    // Visit first the atom that the atoms already placed constrain most, judged only by graph
    // invariants so that the search does not depend on how the rows are numbered. An atom
    // bonded to a placed atom p can map only to an unused neighbour of p's image, so prefer
    // atoms with more placed neighbours, then those whose tightest placed neighbour has the
    // fewest unplaced core neighbours. Break the remaining ties by the number of candidates
    // and the WL label, and only then by row. Without this, a metal bonded to 12 equivalent
    // oxygens placed all 12 before any carbon fixed them, a search of 12! branches.
    let core_slot: BTreeMap<usize, usize> = a
        .core
        .iter()
        .enumerate()
        .map(|(slot, &i)| (i, slot))
        .collect();
    let mut placed = vec![false; n];
    let mut free: Vec<usize> = (0..n)
        .map(|i| {
            a.adjacency[i]
                .iter()
                .filter(|j| core_slot.contains_key(j))
                .count()
        })
        .collect();
    let mut order: Vec<usize> = Vec::with_capacity(a.core.len());
    let mut remaining: Vec<usize> = a.core.clone();
    while !remaining.is_empty() {
        let key = |i: usize| {
            let prior = a.adjacency[i].iter().filter(|&&j| placed[j]);
            let tightest = prior.clone().map(|&j| free[j]).min().unwrap_or(usize::MAX);
            (
                std::cmp::Reverse(prior.count()),
                tightest,
                candidates[core_slot[&i]].len(),
                a.wl[i],
                i,
            )
        };
        let pick_pos = (0..remaining.len())
            .min_by_key(|&k| key(remaining[k]))
            .expect("not empty");
        let pick = remaining.swap_remove(pick_pos);
        order.push(pick);
        placed[pick] = true;
        for &j in a.adjacency[pick]
            .iter()
            .filter(|j| core_slot.contains_key(j))
        {
            free[j] -= 1;
        }
    }

    let b_adjacency: Vec<Vec<bool>> = (0..b.n_atoms())
        .map(|j| {
            let mut row = vec![false; b.n_atoms()];
            for &k in &b.adjacency[j] {
                if in_b[k] {
                    row[k] = true;
                }
            }
            row
        })
        .collect();

    struct Search<'s, const BITSET: bool> {
        order: &'s [usize],
        candidates: &'s [Vec<usize>],
        prior_neighbors: &'s [Vec<usize>],
        target_core: &'s [usize],
        candidate_bits: &'s [u128],
        adjacency_bits: &'s [u128],
        used_bits: u128,
        b_adjacency: &'s [Vec<bool>],
        mapping: Vec<usize>,
        used: Vec<bool>,
        found: Vec<Vec<usize>>,
        limit: usize,
        node_cap: usize,
        nodes: usize,
    }

    struct NodeCapExceeded;

    impl<const BITSET: bool> Search<'_, BITSET> {
        fn extend(&mut self, depth: usize) -> Result<bool, NodeCapExceeded> {
            self.nodes += 1;
            if self.nodes > self.node_cap {
                return Err(NodeCapExceeded);
            }
            if depth == self.order.len() {
                self.found.push(self.mapping.clone());
                return Ok(self.found.len() >= self.limit);
            }
            let i = self.order[depth];
            if BITSET && self.target_core.len() <= 128 {
                let mut options = self.candidate_bits[depth] & !self.used_bits;
                for &u in &self.prior_neighbors[depth] {
                    options &= self.adjacency_bits[self.mapping[u]];
                }
                while options != 0 {
                    let slot = options.trailing_zeros() as usize;
                    let bit = 1u128 << slot;
                    options &= !bit;
                    let j = self.target_core[slot];
                    self.mapping[i] = j;
                    self.used_bits |= bit;
                    if self.extend(depth + 1)? {
                        return Ok(true);
                    }
                    self.mapping[i] = usize::MAX;
                    self.used_bits &= !bit;
                }
                return Ok(false);
            }
            for option in 0..self.candidates[depth].len() {
                let j = self.candidates[depth][option];
                if self.used[j] {
                    continue;
                }
                if self.prior_neighbors[depth]
                    .iter()
                    .any(|&u| !self.b_adjacency[j][self.mapping[u]])
                {
                    continue;
                }
                self.mapping[i] = j;
                self.used[j] = true;
                if self.extend(depth + 1)? {
                    return Ok(true);
                }
                self.mapping[i] = usize::MAX;
                self.used[j] = false;
            }
            Ok(false)
        }
    }

    // The search visits source atoms in a fixed order, so the earlier neighbours depend
    // only on depth and can be computed before the search.
    let options: Vec<_> = order
        .iter()
        .map(|i| candidates[core_slot[i]].clone())
        .collect();
    let prior_neighbors: Vec<Vec<usize>> = order
        .iter()
        .enumerate()
        .map(|(depth, &i)| {
            a.adjacency[i]
                .iter()
                .copied()
                .filter(|u| order[..depth].contains(u))
                .collect()
        })
        .collect();
    // Use target-core order for the bits to keep depth-first visitation and both caps
    // consistent with the list search.
    let candidate_bits: Vec<u128> = if FAST && b.core.len() <= 128 {
        options
            .iter()
            .map(|c| {
                b.core
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| c.contains(j))
                    .fold(0, |bits, (k, _)| bits | (1u128 << k))
            })
            .collect()
    } else {
        Vec::new()
    };
    let adjacency_bits: Vec<u128> = if FAST && b.core.len() <= 128 {
        b.adjacency
            .iter()
            .map(|adj| {
                b.core
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| adj.contains(j))
                    .fold(0, |bits, (k, _)| bits | (1u128 << k))
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut search = Search::<FAST> {
        order: &order,
        target_core: &b.core,
        candidate_bits: &candidate_bits,
        adjacency_bits: &adjacency_bits,
        used_bits: 0,
        candidates: &options,
        prior_neighbors: &prior_neighbors,
        b_adjacency: &b_adjacency,
        mapping: vec![usize::MAX; n],
        used: vec![false; b.n_atoms()],
        found: Vec::new(),
        limit,
        node_cap,
        nodes: 0,
    };
    let exhausted = search.extend(0).is_err();
    (search.found, exhausted)
}

/// Pair subtrees of each canonical form by ascending atom index to extend a core map.
pub fn extend_mapping(core_map: &[usize], a: &Template, b: &Template) -> Vec<usize> {
    let mut phi = vec![usize::MAX; a.n_atoms()];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for &i in &a.core {
        phi[i] = core_map[i];
        stack.push((i, core_map[i]));
    }
    while let Some((u, v)) = stack.pop() {
        let groups_b = grouped_children(b, v);
        for (canon, us) in grouped_children(a, u) {
            let vs = &groups_b[canon];
            for (&cu, &cv) in us.iter().zip(vs.iter()) {
                phi[cu] = cv;
                stack.push((cu, cv));
            }
        }
    }
    debug_assert!(phi.iter().all(|&j| j != usize::MAX));
    phi
}

/// Return one full element-preserving map per enumerated core map. The attached trees
/// can admit further permutations that this function does not enumerate.
pub fn template_isomorphisms(
    a: &Template,
    b: &Template,
    limit: usize,
    node_cap: usize,
) -> Result<Vec<Vec<usize>>, String> {
    if a.key != b.key {
        return Ok(Vec::new());
    }
    let core_maps = subgraph_isomorphisms(a, b, limit, node_cap)?;
    Ok(core_maps.iter().map(|m| extend_mapping(m, a, b)).collect())
}

/// Extend the core maps to full template isomorphisms, even if VF2 exceeds the node cap.
fn template_isomorphisms_partial(
    a: &Template,
    b: &Template,
    limit: usize,
    node_cap: usize,
) -> Vec<Vec<usize>> {
    if a.key != b.key {
        return Vec::new();
    }
    let (core_maps, _) = subgraph_isomorphisms_impl::<true>(a, b, limit, node_cap);
    core_maps.iter().map(|m| extend_mapping(m, a, b)).collect()
}

#[cfg(test)]
mod certificate_tests {
    use super::*;

    fn template(n: usize, edges: &[(usize, usize)]) -> Template {
        let l = crate::linalg::M3::identity() * 50.0;
        let coords: Vec<_> = (0..n)
            .map(|i| {
                V3::new(
                    0.1 + i as f64 * (0.1 / n as f64),
                    0.1 + (i % 2) as f64 * 0.01,
                    0.1 + (i % 3) as f64 * 0.01,
                )
            })
            .collect();
        let given: Vec<_> = edges.iter().map(|&(i, j)| (i, j, [0; 3])).collect();
        crate::score::build_environment(
            &coords,
            l,
            &vec!["C".into(); n],
            crate::score::BondSource::Given(&given),
            false,
            1024,
            100_000,
        )
        .unwrap()
        .templates
        .remove(0)
    }

    #[test]
    fn bitset_search_preserves_enumeration_order_and_caps() {
        for n in [4, 6, 9, 129] {
            let edges: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
            let a = template(n, &edges);
            let mut b = a.clone();
            b.core.reverse();
            for limit in [1, 3, 1024] {
                for cap in [1, 10, 1000, 100_000] {
                    assert_eq!(
                        subgraph_isomorphisms_impl::<true>(&a, &b, limit, cap),
                        subgraph_isomorphisms_impl::<false>(&a, &b, limit, cap)
                    );
                }
            }
        }
        let a = template(6, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]);
        let b = template(6, &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3)]);
        assert_eq!(
            subgraph_isomorphisms_impl::<true>(&a, &b, 1024, 100_000),
            subgraph_isomorphisms_impl::<false>(&a, &b, 1024, 100_000)
        );
    }

    #[test]
    fn wl_certificate_accepts_twins_but_rejects_nonlocal_symmetry() {
        let star = template(5, &[(0, 1), (0, 2), (0, 3), (0, 4)]);
        assert!(star.wl_permutations_are_isomorphisms());
        let complete = template(4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
        assert!(complete.wl_permutations_are_isomorphisms());
        // Cycle vertices share a WL label, but swapping two neighbours can break edges. Swapping
        // only the endpoints of the four-atom path also breaks edges.
        let cycle = template(6, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]);
        assert!(!cycle.wl_permutations_are_isomorphisms());
        let path = template(4, &[(0, 1), (1, 2), (2, 3)]);
        assert!(!path.wl_permutations_are_isomorphisms());
    }
}
