//! Score pairs by the sum of squared atom distances. The function gamma_wl permits any
//! pairing that preserves Weisfeiler-Lehman (WL) labels for equal-key templates. This gives a
//! lower bound on the graph cost.
//! The function gamma_iso composes a base map with bounded core automorphisms and optimizes
//! the attached tree pairings for the current geometry.

use crate::assign::CostTable;
use crate::graph::{self, Template};
use crate::linalg::{M3, V3};
use crate::score::FxMap;

/// Cache subtree costs by their root pair across core mappings at a fixed geometry. Keep
/// only the chosen immediate children and expand their maps when recording a new minimum.
type TreeMemo = FxMap<(usize, usize), (f64, Vec<(usize, usize)>)>;

/// Matches atoms within WL classes as in PackSim v1's assign_atoms. Unequal keys return None.
/// Equal keys can still describe different graphs.
///
/// Coordinates xg and y are the transformed source and the target copy. Each singleton
/// has a forced partner, so only classes with multiple atoms require a cost table. On
/// success, `rows[i]` holds the target row paired with source atom i. The total must be
/// strictly below cap. On None, the buffer may be stale or incomplete.
pub fn gamma_wl_into(
    xg: &[V3],
    y: &[V3],
    tsrc: &Template,
    ttgt: &Template,
    cap: f64,
    rows: &mut Vec<usize>,
) -> Option<f64> {
    if xg.len() != tsrc.n_atoms() || y.len() != ttgt.n_atoms() || tsrc.key != ttgt.key {
        return None;
    }
    rows.clear();
    rows.resize(xg.len(), usize::MAX);
    let mut ssd = 0.0;
    for (&i, &j) in tsrc.wl_singletons.iter().zip(&ttgt.wl_singletons) {
        ssd += (xg[i] - y[j]).norm_squared();
        rows[i] = j;
    }
    if ssd >= cap {
        return None;
    }
    let mut tables = CostTable::<3, 9>::new();
    for (xs, ys) in tsrc.wl_multi.iter().zip(&ttgt.wl_multi) {
        if xs.len() != ys.len() {
            return None;
        }
        let k = xs.len();
        let (table, order) = tables.get(k);
        for (a, &i) in xs.iter().enumerate() {
            for (b, &j) in ys.iter().enumerate() {
                table[a * k + b] = (xg[i] - y[j]).norm_squared();
            }
        }
        min_matching(table, k, order);
        for (a, &b) in order.iter().enumerate() {
            ssd += table[a * k + b];
            rows[xs[a]] = ys[b];
        }
        if ssd >= cap {
            return None;
        }
    }
    Some(ssd)
}

pub fn gamma_wl(
    xg: &[V3],
    y: &[V3],
    tsrc: &Template,
    ttgt: &Template,
    cap: f64,
) -> Option<(f64, Vec<usize>)> {
    let mut rows = Vec::new();
    gamma_wl_into(xg, y, tsrc, ttgt, cap, &mut rows).map(|ssd| (ssd, rows))
}

/// At fixed rotation, translation and squared norms add the same total to every complete
/// pairing. Minimize negative centred dot products to find the seed's map.
pub(crate) fn correspondence_at_rotation(r: &M3, src: &Template, tgt: &Template) -> Vec<usize> {
    let source_centered = src.centered_coords();
    let target_centered = tgt.centered_coords();
    let mut rows = vec![usize::MAX; src.n_atoms()];
    for (&i, &j) in src.wl_singletons.iter().zip(&tgt.wl_singletons) {
        rows[i] = j;
    }
    let mut tables = CostTable::<3, 9>::new();
    for (xs, ys) in src.wl_multi.iter().zip(&tgt.wl_multi) {
        let n = xs.len();
        let (table, order) = tables.get(n);
        for (a, &i) in xs.iter().enumerate() {
            let p = r * source_centered[i];
            for (b, &j) in ys.iter().enumerate() {
                table[a * n + b] = -p.dot(&target_centered[j]);
            }
        }
        min_matching(table, n, order);
        for (a, &b) in order.iter().enumerate() {
            rows[xs[a]] = ys[b];
        }
    }
    rows
}

/// Pair atoms in index order within each label for a reproducible starting fit. Later
/// steps can choose different pairings within a label class.
#[must_use]
pub fn wl_correspondence(wl_x: &[u64], wl_y: &[u64]) -> Option<Vec<usize>> {
    let n = wl_x.len();
    if wl_y.len() != n {
        return None;
    }
    let mut corr = vec![usize::MAX; n];
    let mut seen: Vec<u64> = Vec::new();
    for &label in wl_x {
        if seen.contains(&label) {
            continue;
        }
        seen.push(label);
        let xs: Vec<usize> = (0..n).filter(|&i| wl_x[i] == label).collect();
        let ys: Vec<usize> = (0..n).filter(|&j| wl_y[j] == label).collect();
        if xs.len() != ys.len() {
            return None;
        }
        for (&i, &j) in xs.iter().zip(&ys) {
            corr[i] = j;
        }
    }
    Some(corr)
}

const PERMS2: [[usize; 3]; 2] = [[0, 1, 0], [1, 0, 0]];
const PERMS3: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// For k = 2 or 3, visit permutations in lexicographic order and keep the first minimum.
/// This avoids calling the general solver for small classes such as methyl hydrogens (k = 3).
pub(crate) fn min_matching(table: &[f64], k: usize, order: &mut [usize]) -> f64 {
    if k == 1 {
        order[0] = 0;
        return table[0];
    }
    if k <= 3 {
        let perms: &[[usize; 3]] = if k == 2 { &PERMS2 } else { &PERMS3 };
        let mut best = f64::INFINITY;
        let mut best_perm = &perms[0];
        for perm in perms {
            let mut total = table[perm[0]];
            for a in 1..k {
                total += table[a * k + perm[a]];
            }
            if total < best {
                best = total;
                best_perm = perm;
            }
        }
        order.copy_from_slice(&best_perm[..k]);
        return best;
    }
    crate::assign::solve_into(k, k, table, order).expect("square LSAP is feasible");
    let total: f64 = (0..k).map(|a| table[a * k + order[a]]).sum();
    total
}

fn tree_cost(
    u: usize,
    v: usize,
    tsrc: &Template,
    ttgt: &Template,
    xg: &[V3],
    y: &[V3],
    memo: &mut TreeMemo,
) -> f64 {
    if tsrc.children[u].is_empty() {
        return (xg[u] - y[v]).norm_squared();
    }
    if let Some((cost, _)) = memo.get(&(u, v)) {
        return *cost;
    }
    let mut sub = Vec::new();
    let mut cost = (xg[u] - y[v]).norm_squared();
    let groups_v = graph::grouped_children(ttgt, v);
    for (canon, us) in graph::grouped_children(tsrc, u) {
        let vs = &groups_v[canon];
        cost += match_trees(us, vs, tsrc, ttgt, xg, y, memo, &mut sub);
    }
    memo.insert((u, v), (cost, sub));
    cost
}

#[expect(
    clippy::too_many_arguments,
    reason = "parallel source and target trees share a geometry-specific memo table"
)]
fn match_trees(
    us: &[usize],
    vs: &[usize],
    tsrc: &Template,
    ttgt: &Template,
    xg: &[V3],
    y: &[V3],
    memo: &mut TreeMemo,
    pairs: &mut Vec<(usize, usize)>,
) -> f64 {
    if us.len() == 1 {
        pairs.push((us[0], vs[0]));
        return tree_cost(us[0], vs[0], tsrc, ttgt, xg, y, memo);
    }
    let k = us.len();
    let mut tables = CostTable::<3, 9>::new();
    let (table, order) = tables.get(k);
    for a in 0..k {
        for b in 0..k {
            table[a * k + b] = tree_cost(us[a], vs[b], tsrc, ttgt, xg, y, memo);
        }
    }
    let total = min_matching(table, k, order);
    for (a, &b) in order.iter().enumerate() {
        pairs.push((us[a], vs[b]));
    }
    total
}

fn write_tree(u: usize, v: usize, memo: &TreeMemo, rows: &mut [usize]) {
    rows[u] = v;
    if let Some((_, children)) = memo.get(&(u, v)) {
        for &(cu, cv) in children {
            write_tree(cu, cv, memo, rows);
        }
    }
}

/// At coordinates xg and y, search the core automorphisms retained for src. Compose each
/// with phi0, a base isomorphism from src to tgt, and optimize its tree pairings. The
/// minimum is exact over the retained maps. Return (ssd, rows) with `rows[i]` giving the
/// target atom for source atom i, or None if no retained map scores below cap.
pub fn gamma_iso(
    xg: &[V3],
    y: &[V3],
    tsrc: &Template,
    ttgt: &Template,
    phi0: &[usize],
    cap: f64,
) -> Option<(f64, Vec<usize>)> {
    gamma_iso_impl::<true>(xg, y, tsrc, ttgt, phi0, cap)
}

fn gamma_iso_impl<const CACHE: bool>(
    xg: &[V3],
    y: &[V3],
    tsrc: &Template,
    ttgt: &Template,
    phi0: &[usize],
    cap: f64,
) -> Option<(f64, Vec<usize>)> {
    let core = &tsrc.core;
    let automorphisms = tsrc.aut_cores();
    // Precompute core atom-pair distances only when enough automorphisms reuse them and the
    // table fits the size limit. Sum each map in the same order as direct scoring.
    let width = tsrc.n_atoms();
    let costs = if CACHE && automorphisms.len() > core.len() && core.len() * width <= 1_048_576 {
        let mut table = vec![0.0; core.len() * width];
        for (row, &i) in core.iter().enumerate() {
            for &ai in core {
                table[row * width + ai] = (xg[i] - y[phi0[ai]]).norm_squared();
            }
        }
        Some(table)
    } else {
        None
    };
    let mut core_ssds: Vec<(f64, usize)> = automorphisms
        .iter()
        .enumerate()
        .map(|(pick, aut_core)| {
            let ssd: f64 = if let Some(table) = &costs {
                aut_core
                    .iter()
                    .enumerate()
                    .map(|(row, &ai)| table[row * width + ai])
                    .sum()
            } else {
                core.iter()
                    .zip(aut_core)
                    .map(|(&i, &ai)| (xg[i] - y[phi0[ai]]).norm_squared())
                    .sum()
            };
            (ssd, pick)
        })
        .collect();
    if CACHE && core.len() == tsrc.n_atoms() {
        let &(ssd, pick) = core_ssds
            .iter()
            .filter(|entry| entry.0 < cap)
            .min_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            })?;
        let mut rows = vec![usize::MAX; width];
        for (&i, &ai) in core.iter().zip(&automorphisms[pick]) {
            rows[i] = phi0[ai];
        }
        return Some((ssd, rows));
    }
    core_ssds.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });

    let mut best = cap;
    let mut best_rows: Option<Vec<usize>> = None;
    let mut memo = TreeMemo::default();
    for &(core_ssd, pick) in &core_ssds {
        if core_ssd >= best {
            break;
        }
        let aut_core = &tsrc.aut_cores()[pick];
        let mut ssd = core_ssd;
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut over = false;
        'outer: for (&p, &ap) in core.iter().zip(aut_core) {
            let q = phi0[ap];
            let groups_q = graph::grouped_children(ttgt, q);
            for (canon, us) in graph::grouped_children(tsrc, p) {
                let vs = &groups_q[canon];
                ssd += match_trees(us, vs, tsrc, ttgt, xg, y, &mut memo, &mut pairs);
                if ssd >= best {
                    over = true;
                    break 'outer;
                }
            }
        }
        if !over && ssd < best {
            let mut rows = vec![usize::MAX; tsrc.n_atoms()];
            for (&p, &ap) in core.iter().zip(aut_core) {
                rows[p] = phi0[ap];
            }
            for (u, v) in pairs {
                write_tree(u, v, &memo, &mut rows);
            }
            best = ssd;
            best_rows = Some(rows);
        }
    }
    best_rows.map(|rows| (best, rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn rotation_correspondence_has_translation_invariant_cost() {
        let (src, tgt) = fixtures::four_atom_pair();
        let (a, b) = (&src.templates[0], &tgt.templates[0]);
        for angle in [0.0f64, 0.1, 0.8, 2.0, 3.0] {
            for sign in [-1.0, 1.0] {
                let r = sign
                    * M3::new(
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
                let rows = correspondence_at_rotation(&r, a, b);
                for t in [V3::zeros(), V3::new(10.0, -30.0, 5.0)] {
                    let p: Vec<_> = a.coords.iter().map(|p| r * p + t).collect();
                    let expected = gamma_wl(&p, &b.coords, a, b, f64::INFINITY).unwrap().0;
                    let actual: f64 = p
                        .iter()
                        .zip(&rows)
                        .map(|(p, &j)| (p - b.coords[j]).norm_squared())
                        .sum();
                    assert!((actual - expected).abs() < 1e-9 * (1.0 + expected));
                }
            }
        }
    }

    #[test]
    fn cached_core_scores_preserve_costs_maps_and_ties() {
        for peeled in [false, true] {
            let n = if peeled { 8 } else { 4 };
            let coords: Vec<_> = (0..n)
                .map(|i| {
                    V3::new(
                        0.1 + i as f64 * 0.02,
                        0.1 + (i % 3) as f64 * 0.03,
                        0.1 + (i % 2) as f64 * 0.04,
                    )
                })
                .collect();
            let mut edges: Vec<_> = (0..4)
                .flat_map(|i| ((i + 1)..4).map(move |j| (i, j, [0i64; 3])))
                .collect();
            if peeled {
                edges.extend((0..4).map(|i| (i, i + 4, [0; 3])));
            }
            let mut env = crate::score::build_environment(
                &coords,
                M3::identity() * 30.0,
                &vec!["C".into(); n],
                crate::score::BondSource::Given(&edges),
                false,
                1024,
                100_000,
            )
            .unwrap();
            let source = env.templates.remove(0);
            let identity: Vec<_> = (0..n).collect();
            for shift in [0.0, 0.13, 3.0] {
                let x: Vec<_> = source
                    .coords
                    .iter()
                    .map(|p| V3::new(p[1] + shift, p[2] - shift, p[0]))
                    .collect();
                for cap in [0.0, 1.0, 1000.0, f64::INFINITY] {
                    assert_eq!(
                        gamma_iso_impl::<true>(
                            &x,
                            &source.coords,
                            &source,
                            &source,
                            &identity,
                            cap
                        ),
                        gamma_iso_impl::<false>(
                            &x,
                            &source.coords,
                            &source,
                            &source,
                            &identity,
                            cap
                        )
                    );
                }
            }
            let tied = vec![V3::zeros(); n];
            assert_eq!(
                gamma_iso_impl::<true>(&tied, &tied, &source, &source, &identity, 1.0),
                gamma_iso_impl::<false>(&tied, &tied, &source, &source, &identity, 1.0)
            );
        }
    }

    #[test]
    fn tree_memo_expands_the_winning_nested_permutation() {
        let coords: Vec<_> = (0..7)
            .map(|i| V3::new(i as f64, (i * i) as f64, 0.0))
            .collect();
        let source = Template {
            coords: coords.clone(),
            elements: vec!["C".into(); 7],
            adjacency: vec![
                vec![1, 2],
                vec![0, 3, 4],
                vec![0, 5, 6],
                vec![1],
                vec![1],
                vec![2],
                vec![2],
            ],
            wl: vec![0; 7],
            key: vec![0; 7],
            wl_singletons: vec![0],
            wl_multi: vec![vec![1, 2], vec![3, 4, 5, 6]],
            centroid: V3::zeros(),
            core: vec![0],
            children: vec![
                vec![1, 2],
                vec![3, 4],
                vec![5, 6],
                vec![],
                vec![],
                vec![],
                vec![],
            ],
            canon: vec![3, 2, 2, 1, 1, 1, 1],
            child_groups: Default::default(),
            wl_free: Default::default(),
            centered: Default::default(),
            aut_cores: std::sync::OnceLock::from(vec![vec![0]]),
            aut_caps: (1024, 100_000),
        };
        let permutation = vec![0, 2, 1, 6, 5, 3, 4];
        let mut target = source.clone();
        for (i, &j) in permutation.iter().enumerate() {
            target.coords[j] = coords[i];
        }
        let identity: Vec<_> = (0..7).collect();
        let (ssd, rows) =
            gamma_iso(&coords, &target.coords, &source, &target, &identity, 1.0).unwrap();
        assert_eq!(ssd, 0.0);
        assert_eq!(rows, permutation);
        assert!(gamma_iso(&coords, &target.coords, &source, &target, &identity, 0.0).is_none());
    }
}
