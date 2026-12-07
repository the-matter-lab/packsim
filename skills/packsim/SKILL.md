---
name: packsim
description: Compare molecular crystal packings with PackSim (pip packsim-crystal, import packsim). Complete self-contained API reference and advanced guide for pairwise comparisons, overlay extraction, CSP screening, ranking, polymorph search, and large-scale deduplication.
---

# PackSim

PackSim aligns molecular packing shells between two crystals with a single rigid-body motion and reports a truncated, connectivity-preserving (graph-isomorphism) RMSD together with the number of matched molecules.

- **Package:** `packsim-crystal` (`pip install packsim-crystal`, or `pip install git+https://github.com/the-matter-lab/packsim` with a Rust toolchain).
- **Import:** `import packsim` (Python 3.12+, depends on `numpy` and `gemmi`).
- **Public surface (`packsim.__all__`):** `Structure`, `Settings`, `DEFAULT`, `compare`, `compare_batch`, `Comparison`, `Overlay`, `OverlayMolecule` (plus `packsim.__version__`). Submodules are internal and may change between releases.

---

## 1. Public API reference

### Loading structures

```python
from pathlib import Path
import packsim

# Single CIF string -> Structure (expands symmetry to the full P1 cell)
a = packsim.Structure.from_string(Path("a.cif").read_text(), identifier="A")

# Directly from arrays -> Structure
c = packsim.Structure.from_arrays(
    cell_lengths=(10.0, 12.0, 8.5),   # (a, b, c) in Å
    cell_angles=(90.0, 95.0, 90.0),   # (alpha, beta, gamma) in degrees
    coords=coords,                    # shape (N, 3); fractional unless fractional=False
    elements=elements,                # length-N iterable of element symbols
    fractional=True,                  # if False: Cartesian Å in frac_to_cart frame (a along x, b in xy)
    identifier="C",
    labels=None,                      # optional length-N iterable of site labels
    periodic_bonds=None,              # optional (K, 2) pairs (i, j) or (K, 5) rows (i, j, x, y, z)
    bond_nearest_images=False,        # for (K, 2) bonds: resolve each pair to nearest periodic image
)
```

`Structure` fields and properties:
- Frozen dataclass with read-only NumPy arrays; pickles cleanly. Prefer `Structure.from_string` and `Structure.from_arrays`, which copy and lock arrays and validate inputs.
- Fields: `identifier: str`, `cell_lengths: tuple[float, float, float]`, `cell_angles: tuple[float, float, float]`, `elements: tuple[str, ...]`, `frac: np.ndarray` `(N, 3)`, `labels: tuple[str, ...]`, `periodic_bonds: np.ndarray | None` `(K, 5)` int64 rows `(i, j, x, y, z)`.
- Properties: `s.cart` (Cartesian coordinates `(N, 3)` in Å), `s.frac_to_cart` (`(3, 3)` matrix whose columns are the cell vectors in Å), `s.n_atoms` (`int`).

### Comparing structures

```python
# Single pair
def compare(
    a: Structure,
    b: Structure,
    settings: Settings = DEFAULT,
    *,
    workers: int | None = 1,
) -> Comparison: ...

# Batch of index pairs (i, j) into structures, parallelized across pairs in Rust
def compare_batch(
    structures: Iterable[Structure],
    pairs: Iterable[tuple[SupportsIndex, SupportsIndex]],
    settings: Settings = DEFAULT,
    *,
    workers: int | None = 1,
) -> list[Comparison]: ...
```

`workers`: `None` or `1` uses one thread, a positive integer `n` uses `n` threads, and `-1` uses all CPUs available to the process.

Common batch patterns:

```python
# One reference against many candidates
structures = [ref, *candidates]
results = packsim.compare_batch(
    structures,
    [(0, i) for i in range(1, len(structures))],
    settings=settings,
    workers=-1,
)

# Element-wise (left[i], right[i])
n = len(left)
results = packsim.compare_batch(
    [*left, *right],
    [(i, n + i) for i in range(n)],
    settings=settings,
    workers=-1,
)

# All unordered pairs (i < j)
pairs = [(i, j) for i in range(len(structures)) for j in range(i + 1, len(structures))]
results = packsim.compare_batch(structures, pairs, settings=settings, workers=-1)
```

### `Comparison`, `Overlay`, and `OverlayMolecule`

| Attribute / Method | Type | Meaning |
|---|---|---|
| `r.ok` | `bool` | `True` when `r.error is None`. Always check before reading scores or calling `nmatched()` / `overlay()`. |
| `r.error` | `str \| None` | Diagnostic message when `not r.ok`. |
| `r.a`, `r.b` | `Structure` | Input structures compared as `a` and `b`. |
| `r.settings` | `Settings` | Settings that produced the result. |
| `r.rmsd` | `float` | Capped shell RMSD in `[0, settings.rmsd_cap]` (Å); `nan` when `not r.ok`. |
| `r.match_rmsds` | `np.ndarray` | Per-molecule RMSD in the shell that gave the score, anchor first, shape `(m,)`; `inf` where a molecule has no isomorphic partner. Empty array on error. |
| `r.nmatched(cutoff=1.0)` | `int` | Count of shell molecules with `match_rmsds < cutoff` (Å; requires `0 < cutoff <= settings.rmsd_cap`). Raises `ValueError` if `not r.ok`. |
| `r.unmatched_a`, `r.unmatched_b` | `tuple[int, ...] \| None` | Atom row indices in `a` / `b` (among compared atoms) whose molecule has no isomorphic counterpart in the other crystal; `None` if `not r.ok`. |
| `r.overlay()` | `Overlay` | Rebuilds the winning superposition on demand. Raises `ValueError` if `not r.ok`, `settings.discard_overlays` is `True`, or `r` was unpickled. |

`Overlay` attributes & properties:
- `ov.shell_from`: `"a"` or `"b"` — which crystal's anchor shell was placed into the other (target) crystal. With `direction="both"` it names the direction whose (worse) score is reported, so `compare(a, b)` and `compare(b, a)` give the same overlay with `shell_from` swapped.
- `ov.rotation`: `(3, 3)` `float64` matrix `R` such that `x_target = R @ x_shell + t` (or `x_shell @ R.T + t` for row vectors), with `x_shell` in the shell `Structure`'s Cartesian frame.
- `ov.translation`: `(3,)` `float64` vector `t` in Å.
- `ov.improper`: `bool` (`det(R) < 0`; only `True` when `allow_inversion=True`).
- `ov.pairs`: `tuple[tuple[OverlayMolecule, OverlayMolecule | None], ...]` in the same order as `r.match_rmsds`. Both molecules are in the **target** crystal's Cartesian frame (may lie outside the unit cell). Matched `(shell_mol, partner_mol)` pairs list atoms in row-by-row correspondence.

`OverlayMolecule` attributes:
- `mol.xyz`: `(n, 3)` `float64` atom positions in Å (target crystal's frame).
- `mol.bonds`: `(k, 2)` `intp` bonded atom pairs as indices into `mol.xyz`.
- `mol.elements`: `tuple[str, ...]` element symbols.
- `mol.rows`: `(n,)` `intp` row index of each atom in its input `Structure`.
- `mol.cells`: `(n, 3)` `intp` lattice vector offset of each atom from its row in its input `Structure`. (To recover the atom in its input structure's frame, shift row `rows[k]` by `cells[k]` lattice vectors; matches `xyz[k]` for a partner or `R.T @ (xyz[k] - t)` for a shell molecule, within ~1e-9 Å, or up to 0.01 Å for translation-merged copies.)

```python
if r.ok:
    ov = r.overlay()
    print(ov.shell_from, ov.improper, ov.rotation, ov.translation)
    for shell_mol, partner in ov.pairs:
        if partner is not None:
            print(shell_mol.xyz.shape, partner.rows, partner.cells)
```

### `Settings`

`Settings` is a frozen dataclass. Start from `packsim.DEFAULT` and derive variants with `settings.with_(**kwargs)`.

**Core options:**

| Field | Default | Meaning |
|---|---|---|
| `packing_shell_size` | `15` | Molecules per shell `m` (`1..1000`). |
| `rmsd_cap` | `10.0` | Per-molecule RMSD cap λ (Å, `>= 1e-4`); unmatched molecules contribute `rmsd_cap²` per atom. |
| `direction` | `"both"` | `"both"` (search shells of `a` in `b` and `b` in `a`, each with its own budget, and report the worse), `"a_to_b"`, or `"b_to_a"`. |
| `allow_inversion` | `False` | Allow improper rotations (matches enantiomorphic / mirror-image packings). |
| `ignore_hydrogen_positions` | `True` | Strip `H` and `D` before bond perception, weighting, and alignment. |
| `discard_overlays` | `False` | Drop the native handle needed by `Comparison.overlay()` to save memory; leaves scores unchanged. |

**Search & isomorphism budgets (leave at defaults unless tuning accuracy vs. speed):**

| Field | Default | Meaning |
|---|---|---|
| `probe_exhaustiveness` | `6` | Seeds and descents in a fast first round of each direction; exits early if every molecule in a shell matches within `1 Å`. `0` disables probe. |
| `outer_max_iters` | `256` | Total fine descents across the shells of one direction (`0` = unlimited). |
| `outer_patience` | `32` | Non-improving descents before a direction stops (`0` = off). |
| `descent_iters` | `17` | Fine ICP iterations per descent (min `1`). |
| `descent_candcap` | `4` | Max target copies per molecule in fine descent (`0` = all in-range). |
| `seed_num_rand` | `320` | Random grid rotations per shell. |
| `seed_num_wl` | `16` | WL correspondence search restarts per target copy (`0` = base only). |
| `seed_num_triangle` | `8` | Neighbour-triangle geometric seeds per shell (`0` = off). |
| `seed_prefilter` | `24` | Seeds per shell surviving prescore (`0` = all; under `outer_max_iters`, keeps at least `ceil(outer_max_iters / shells)`). |
| `seed_prefilter_iters` | `2` | Coarse ICP steps in prescore (`0` = raw score). |
| `seed_refine_iters` | `6` | Semi-coarse ICP steps before ranking seeds (`0` = off). |
| `seed_refine_min_wl` | `4` | Resolve same-WL atom blocks smaller than this; collapse larger ones. |
| `pose_dedup_angle` | `1.0` | Rotation dedup threshold (degrees). |
| `pose_dedup_trans` | `0.1` | Translation dedup threshold modulo lattice (Å). |
| `iso_vf2_node_cap` | `1_000_000` | Per-search VF2 node budget guarding runaway on symmetric graphs (min `1`). |
| `iso_vf2_aut_cap` | `1024` | Max automorphisms enumerated per molecule (min `1`). |
| `rng` | `0` | Deterministic seed for random pose sampling. |

---

## 2. Scoring semantics & interpretation

**Match verdict.**
- A full-shell match is `r.ok` and `r.nmatched() == settings.packing_shell_size` (typically paired with a small `r.rmsd`).
- Verdicts are tied to `packing_shell_size`. Two structures matching `15/15` can score `24/30` at `m=30`. Use identical `Settings` for everything you compare or rank together.
- Scores with `direction="both"` are symmetric: `compare(a, b)` matches `compare(b, a)` (modulo floating-point tie breaks). Compare each unordered pair once.

**`direction`, $Z' > 1$, and multicomponent crystals.**
- Each searched direction scores the lowest shell score among its source crystal's anchor shells. `direction="both"` searches both directions, each with its own budget, and reports the worse (higher) of the two scores. `"a_to_b"` places only `a`'s shells in `b`, and `"b_to_a"` places only `b`'s shells in `a`.
- In $Z' > 1$ structures, cocrystals, or solvates, a single shared local environment (e.g., a solvent shell) can produce a low RMSD even when other components differ. Check `r.unmatched_a` / `r.unmatched_b` (non-empty means a crystal has molecules with no isomorphic counterpart in the other) and inspect `r.overlay().pairs` to confirm which components aligned.

**Canonical cell invariance.**
- PackSim internally reduces each crystal to a primitive, Niggli-reduced canonical cell before searching, then maps the winning overlay back to your input structures' frames. Alternative unit-cell settings, supercells, origin shifts, and skewed cells are handled automatically.

**Approximation & determinism.**
- The returned RMSD is an approximate minimum. To disable early stops when investigating a borderline pair, set `probe_exhaustiveness=0, outer_max_iters=0, outer_patience=0` (seed selection and local refinement still apply).
- Results are deterministic for a fixed `Settings.rng` regardless of `workers`. Vary `rng` only to check seed sensitivity.

**Chirality.**
- By default (`allow_inversion=False`), PackSim uses proper rotations only, so enantiomorphs do not match.
- With `allow_inversion=True`, mirror-image packings match and `r.overlay().improper` indicates whether the winning pose used a reflection. Decide whether enantiomorphs count as duplicates before launching a screen.

---

## 3. Large-scale execution

**Batching & parallelism.**
- Always use `compare_batch(..., workers=-1)` for multiple pairs. `compare_batch` prepares each referenced structure once in Rust and parallelizes across pairs; `workers` on `compare()` only parallelizes a single pair. Never write a Python loop over `compare()`.
- `compare_batch` deduplicates referenced structures by Python `id()`, building each native environment once per call (~1 ms). Reuse the same `Structure` instances—do not copy or reparse them.
- Never call `compare_batch(..., workers=-1)` from inside your own thread or process pool (oversubscribes CPUs). Run batch chunks sequentially instead.

**Chunking & fault tolerance.**
- A running Rust batch ignores `Ctrl-C` and reports no progress. An unhandled exception aborts the entire call and discards completed work.
- Chunk large runs into blocks taking a few minutes of wall time (e.g., 1k–10k pairs per `compare_batch` call), and flush each chunk to Parquet/CSV so runs can resume.
- Never materialize all $N(N-1)/2$ pairs in one call beyond a few thousand structures.

**Errors in batches vs. exceptions.**
- Crystal-level failures (periodic bond networks, coincident sites, non-finite coordinates, degenerate/unreducible cells) fail only the pairs involving that crystal: `r.ok` is `False`, `r.rmsd` is `nan`, and `r.error` explains why.
- Programming errors (non-`Structure` element, non-tuple pair, `bool` index, out-of-range index) raise `TypeError` or `ValueError` and abort the whole batch.

**Memory & storage.**
- By default, each successful `Comparison` retains a native handle so `r.overlay()` can rebuild the superposition on demand.
- For large screens where you only need scores, pass `Settings(discard_overlays=True)` to drop overlay handles immediately.
- `Comparison` pickles cleanly: pickling drops the native handle while preserving `a`, `b`, `rmsd`, `match_rmsds`, `settings`, `unmatched_a`, `unmatched_b`, and `error` (`overlay()` then raises `ValueError`).
- To visualize or export an overlay later, rerun `compare(a, b, settings)` on the hit; results are deterministic for a fixed `rng`, so `r.overlay()` reproduces the exact alignment.

**Runtime profile.**
- There is no per-pair timeout; `outer_max_iters` and `iso_vf2_node_cap` bound runtime.
- True matches usually exit early in the probe (`probe_exhaustiveness` = 6 seeds per direction) once every shell molecule matches within 1 Å. Every other pair runs the full search in each direction, up to `outer_max_iters` (256) descents, stopping after `outer_patience` (32) descents without improvement. These pairs dominate screening wall time.
- Pairs of different molecular graphs have no isomorphic counterparts and return `rmsd_cap` in about a millisecond.
- Measured on 1,000 CSD within-family and generated pairs on one AMD EPYC thread, latency per pair at `m=15` is 9 ms at the median, 14 ms on average and 40 ms at p95. At `m=30` the median is 16 ms and the mean 24 ms. `workers=8` on a single pair cuts the `m=15` median to 3 ms. At the mean, 1M pairs at `m=15` take ~4 CPU-hours.
- Cost grows ~2× from `m=15` to `m=30`, and increases with molecule size and number of symmetry-independent molecules. Screen at `m=15` and confirm hits at `m=30`.

---

## 4. Deduplication & clustering

- Packing similarity is **not transitive**, so greedy deduplication depends on input order.
- Sort candidates by energy, likelihood, or rank first. Iterate through structures, run `compare_batch([candidate, *reps], [(0, i) for i in range(1, len(reps) + 1)], settings, workers=-1)`, and add `candidate` to `reps` only if nothing matches. Each representative is then the best-ranked member of its cluster.
- **Do not pre-bucket by $Z'$.** PackSim compares the periodic packing independent of space-group representation; the same packing in $P1$ and $P2_1/c$ has different $Z'$.
- **Do not pre-bucket by formula.** Pairs of different molecular graphs have no isomorphic counterparts and score `rmsd_cap` almost instantaneously.

---

## 5. Input, symmetry, and bond pitfalls

**CIF parsing (`Structure.from_string`).**
- `Structure.from_string` raises `ValueError` on invalid or unsupported CIFs. For large messy datasets, parse CIFs once in your own `spawn`-based `ProcessPoolExecutor` with `try`/`except ValueError`, log rejected files, and pickle/cache the resulting `Structure` objects.
- If you want unusable `_geom_bond` loops to fail rather than fall back to distance-based inference, turn the `UserWarning` into an error (inside each worker process if using a pool):
  ```python
  import warnings
  warnings.filterwarnings("error", message=r".*the CIF bond loop is not used", category=UserWarning)
  ```
- The CIF reader rejects:
  - Multi-block CIFs (split blocks with `gemmi` first) and mmCIF files.
  - Disordered sites (including disordered H/D), occupancies not within `0.001` of `1` (`.` means `1`; `?` is rejected), or any disorder group/assembly.
  - Missing/impossible cells, edges $> 10^6$ Å, or fractional coordinates with magnitude $> 10^6$.
  - Inconsistent symmetry operators, space-group numbers alone above `2` (ambiguous setting), or operators inconsistent with the unit cell lattice.
- **Silent unknown elements:** unrecognized element symbols are read as `"X"` without warning. Validate `structure.elements` yourself on untrusted inputs.

**Bonds & connectivity.**
- Without supplied bonds, PackSim infers bonds from periodic interatomic distances. On distorted ML-generated geometries, short contacts can fuse molecules and stretched bonds can split them, penalizing the score or triggering a periodic bond network (`not r.ok`).
- `Structure.from_string` uses `_geom_bond` only when symmetry expansion leaves the listed sites unchanged, site labels are unique, and any site-symmetry codes are the identity (or absent, in which case nearest periodic images are used). Otherwise it emits a `UserWarning` (`"the CIF bond loop is not used..."`) and infers bonds from distances.
- When molecular connectivity is known (e.g., CSP from a known molecular graph), construct via `Structure.from_arrays(..., periodic_bonds=bonds)`:
  - Pass `(K, 2)` row pairs with `bond_nearest_images=False` (default) when coordinates are unwrapped per molecule (joins row `i` to row `j` at lattice shift `(0, 0, 0)`).
  - Pass `(K, 2)` row pairs with `bond_nearest_images=True` to resolve each pair to the nearest periodic image at construction time.
  - Pass `(K, 5)` integer rows `(i, j, x, y, z)` to specify exact lattice-vector shifts explicitly.
- To inspect the perceived molecules and bonds for a structure, run `r = packsim.compare(s, s)` and inspect `r.overlay().pairs[0][0]` (`elements`, `bonds`, `rows`, `cells`).
