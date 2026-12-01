//! Linear sum assignment for cost tables with at least as many columns as rows.
//! The general solver follows the lsap crate's solve and preserves its tie order. It uses
//! SciPy's shortest augmenting path algorithm (Crouse 2016) in minimization mode.
//! The solver reads the cost table in place and reuses scratch buffers on each thread.

use std::cell::RefCell;

#[derive(Default)]
struct Workspace {
    u: Vec<f64>,
    v: Vec<f64>,
    shortest_path_costs: Vec<f64>,
    path: Vec<usize>,
    row4col: Vec<usize>,
    sr: Vec<bool>,
    sc: Vec<bool>,
    remaining: Vec<usize>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::default());
}

/// Storage for the cost table and assignment of k rows to k columns: on the stack for k up to
/// N, where NN = N * N, and in heap buffers that later calls reuse for larger k. A caller must
/// fill the whole table, since get leaves earlier values in it.
pub(crate) struct CostTable<const N: usize, const NN: usize> {
    small_table: [f64; NN],
    small_order: [usize; N],
    table: Vec<f64>,
    order: Vec<usize>,
}

impl<const N: usize, const NN: usize> CostTable<N, NN> {
    pub(crate) fn new() -> Self {
        const { assert!(NN == N * N, "CostTable needs NN = N * N") };
        Self {
            small_table: [0.0; NN],
            small_order: [0; N],
            table: Vec::new(),
            order: Vec::new(),
        }
    }

    pub(crate) fn get(&mut self, k: usize) -> (&mut [f64], &mut [usize]) {
        if k <= N {
            (&mut self.small_table[..k * k], &mut self.small_order[..k])
        } else {
            self.table.resize(k * k, 0.0);
            self.order.resize(k, 0);
            (&mut self.table[..], &mut self.order[..])
        }
    }
}

fn reset<T: Clone>(buffer: &mut Vec<T>, n: usize, value: T) {
    buffer.clear();
    buffer.resize(n, value);
}

/// Assign each row a distinct column at minimum total cost. Use row-major costs with
/// nr <= nc. On success `col4row[i]` holds the column for row i, as in lsap::solve.
/// A non-finite entry or infeasible table returns an error and clears col4row.
pub fn solve(
    nr: usize,
    nc: usize,
    cost: &[f64],
    col4row: &mut Vec<usize>,
) -> Result<(), &'static str> {
    col4row.clear();
    col4row.resize(nr, 0);
    let result = solve_into(nr, nc, cost, col4row);
    if result.is_err() {
        col4row.clear();
    }
    result
}

pub(crate) fn solve_conflicting(
    nr: usize,
    nc: usize,
    cost: &[f64],
    out: &mut Vec<usize>,
) -> Result<(), &'static str> {
    out.clear();
    out.resize(nr, 0);
    let result = solve_into_impl::<false>(nr, nc, cost, out);
    if result.is_err() {
        out.clear();
    }
    result
}

/// Write only the first nr entries of col4row, so small molecular blocks can use stack storage.
pub(crate) fn solve_into(
    nr: usize,
    nc: usize,
    cost: &[f64],
    col4row: &mut [usize],
) -> Result<(), &'static str> {
    solve_into_impl::<true>(nr, nc, cost, col4row)
}

fn solve_into_impl<const FAST: bool>(
    nr: usize,
    nc: usize,
    cost: &[f64],
    col4row: &mut [usize],
) -> Result<(), &'static str> {
    assert!(nr <= nc, "assignment requires a wide or square cost table");
    assert!(
        nr.checked_mul(nc).is_some_and(|size| cost.len() >= size),
        "cost table is too short for its dimensions"
    );
    assert!(col4row.len() >= nr, "assignment needs one output per row");
    if nr == 0 {
        return Ok(());
    }
    if cost[..nr * nc]
        .iter()
        .any(|c| c.is_nan() || c.is_infinite())
    {
        return Err("invalid cost entry");
    }
    // Distinct strict row minima attain the sum of the individual lower bounds. Ties and
    // competing rows go through the shortest augmenting path solver to preserve its tie order.
    if FAST && nc <= 64 {
        let mut used = 0u64;
        let mut certified = true;
        for (i, row) in cost[..nr * nc].chunks_exact(nc).enumerate() {
            let mut best = row[0];
            let mut column = 0;
            let mut tied = false;
            for (j, &value) in row.iter().enumerate().skip(1) {
                if value < best {
                    best = value;
                    column = j;
                    tied = false;
                } else if value == best {
                    tied = true;
                }
            }
            if tied || used & (1u64 << column) != 0 {
                certified = false;
                break;
            }
            used |= 1u64 << column;
            col4row[i] = column;
        }
        if certified {
            return Ok(());
        }
    }
    if FAST && nr == nc {
        match nr {
            2 => return solve_small::<2>(cost, col4row),
            3 => return solve_small::<3>(cost, col4row),
            4 => return solve_small::<4>(cost, col4row),
            5 => return solve_small::<5>(cost, col4row),
            6 => return solve_small::<6>(cost, col4row),
            _ => {}
        }
    }
    WORKSPACE.with_borrow_mut(|w| {
        let minus_1 = nr * nc; // Sentinel for the original C++ solver's -1.
        reset(&mut w.u, nr, 0.0);
        reset(&mut w.v, nc, 0.0);
        reset(&mut w.shortest_path_costs, nc, f64::INFINITY);
        reset(&mut w.path, nc, minus_1);
        col4row[..nr].fill(minus_1);
        reset(&mut w.row4col, nc, minus_1);
        reset(&mut w.sr, nr, false);
        reset(&mut w.sc, nc, false);
        reset(&mut w.remaining, nc, minus_1);

        for cur_row in 0..nr {
            let (sink, min_val) = augmenting_path(nc, cost, w, cur_row, minus_1);
            if sink == minus_1 {
                return Err("infeasible cost table");
            }

            w.u[cur_row] += min_val;
            for (i, &column) in col4row[..nr].iter().enumerate() {
                if w.sr[i] && i != cur_row {
                    w.u[i] += min_val - w.shortest_path_costs[column];
                }
            }
            for j in 0..nc {
                if w.sc[j] {
                    w.v[j] -= min_val - w.shortest_path_costs[j];
                }
            }

            let mut j = sink;
            loop {
                let i = w.path[j];
                w.row4col[j] = i;
                std::mem::swap(&mut col4row[i], &mut j);
                if i == cur_row {
                    break;
                }
            }
        }
        Ok(())
    })
}

fn solve_small<const N: usize>(cost: &[f64], out: &mut [usize]) -> Result<(), &'static str> {
    let missing = N * N;
    let mut u = [0.0; N];
    let mut v = [0.0; N];
    let mut row4col = [missing; N];
    let mut path = [missing; N];
    out[..N].fill(missing);
    for cur in 0..N {
        let mut remaining = std::array::from_fn::<_, N, _>(|i| N - i - 1);
        let mut sr = [false; N];
        let mut sc = [false; N];
        let mut shortest = [f64::INFINITY; N];
        let mut count = N;
        let mut row = cur;
        let mut minimum = 0.0;
        let sink = loop {
            sr[row] = true;
            let mut index = missing;
            let mut lowest = f64::INFINITY;
            for (it, &j) in remaining[..count].iter().enumerate() {
                let r = minimum + cost[row * N + j] - u[row] - v[j];
                if r < shortest[j] {
                    path[j] = row;
                    shortest[j] = r;
                }
                if shortest[j] < lowest || (shortest[j] == lowest && row4col[j] == missing) {
                    lowest = shortest[j];
                    index = it;
                }
            }
            minimum = lowest;
            if minimum.is_infinite() {
                return Err("infeasible cost table");
            }
            let j = remaining[index];
            sc[j] = true;
            count -= 1;
            remaining[index] = remaining[count];
            if row4col[j] == missing {
                break j;
            }
            row = row4col[j];
        };
        u[cur] += minimum;
        for i in 0..N {
            if sr[i] && i != cur {
                u[i] += minimum - shortest[out[i]];
            }
        }
        for j in 0..N {
            if sc[j] {
                v[j] -= minimum - shortest[j];
            }
        }
        let mut j = sink;
        loop {
            let i = path[j];
            row4col[j] = i;
            std::mem::swap(&mut out[i], &mut j);
            if i == cur {
                break;
            }
        }
    }
    Ok(())
}

fn augmenting_path(
    nc: usize,
    cost: &[f64],
    w: &mut Workspace,
    mut i: usize,
    minus_1: usize,
) -> (usize, f64) {
    let mut min_val = 0.0;

    // Visit columns in reverse so a constant cost table yields the identity (SciPy #11602).
    let mut num_remaining = nc;
    for it in 0..nc {
        w.remaining[it] = nc - it - 1;
    }

    w.sr.fill(false);
    w.sc.fill(false);
    w.shortest_path_costs.fill(f64::INFINITY);

    let mut sink = minus_1;
    while sink == minus_1 {
        let mut index = minus_1;
        let mut lowest = f64::INFINITY;
        w.sr[i] = true;

        for it in 0..num_remaining {
            let j = w.remaining[it];

            let r: f64 = min_val + cost[i * nc + j] - w.u[i] - w.v[j];
            if r < w.shortest_path_costs[j] {
                w.path[j] = i;
                w.shortest_path_costs[j] = r;
            }

            // Prefer a free column on a tie because it ends the path.
            if w.shortest_path_costs[j] < lowest
                || (w.shortest_path_costs[j] == lowest && w.row4col[j] == minus_1)
            {
                lowest = w.shortest_path_costs[j];
                index = it;
            }
        }

        min_val = lowest;
        if min_val.is_infinite() {
            return (minus_1, min_val);
        }

        let j = w.remaining[index];
        if w.row4col[j] == minus_1 {
            sink = j;
        } else {
            i = w.row4col[j];
        }

        w.sc[j] = true;
        num_remaining -= 1;
        w.remaining[index] = w.remaining[num_remaining];
    }

    (sink, min_val)
}

#[cfg(test)]
pub(crate) fn solve_reference(
    nr: usize,
    nc: usize,
    cost: &[f64],
    out: &mut [usize],
) -> Result<(), &'static str> {
    solve_into_impl::<false>(nr, nc, cost, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_assignments_match_original_solver() {
        let mut state = 17691u64;
        for nr in 1..=8 {
            for nc in nr..=9 {
                for trial in 0..1000 {
                    let cost: Vec<_> = (0..nr * nc)
                        .map(|_| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            if trial % 2 == 0 {
                                (state % 7) as f64 - 3.0
                            } else {
                                (state >> 11) as f64 / (1u64 << 53) as f64
                            }
                        })
                        .collect();
                    let mut expected = vec![0; nr];
                    let mut actual = vec![0; nr];
                    solve_into_impl::<false>(nr, nc, &cost, &mut expected).unwrap();
                    solve_into(nr, nc, &cost, &mut actual).unwrap();
                    assert_eq!(actual, expected, "{nr}x{nc}, trial {trial}");
                }
            }
        }
    }

    #[test]
    fn caller_storage_preserves_assignment_cost_ties_and_tail() {
        for n in 1..=6 {
            let mut output = [usize::MAX; 7];
            solve_into(n, n, &vec![0.0; n * n], &mut output).unwrap();
            assert_eq!(&output[..n], &(0..n).collect::<Vec<_>>());
            assert_eq!(output[n], usize::MAX);
            let mut table = vec![2.0; n * n];
            for i in 0..n {
                table[i * n + (n - 1 - i)] = -1.0;
            }
            solve_into(n, n, &table, &mut output).unwrap();
            assert_eq!(&output[..n], &(0..n).rev().collect::<Vec<_>>());
            assert_eq!(output[n], usize::MAX);
        }
    }
}
