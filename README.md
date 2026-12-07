<div align="center">

# PackSim

**Fast and open crystal alignment.**

[![PyPI](https://img.shields.io/pypi/v/packsim-crystal)](https://pypi.org/project/packsim-crystal/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/packsim-crystal/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/the-matter-lab/packsim/blob/main/LICENSE)

<img src="https://raw.githubusercontent.com/the-matter-lab/packsim/main/docs/overview.png" width="800" alt="PackSim aligns the packing shell of crystal A with crystal B through seed generation, centroid, group and atom alignment and isomorphism resolution, and returns an overlay with per-molecule RMSDs">

</div>

PackSim aligns molecular packing shells between two crystals with a single rigid-body motion and reports a truncated, isomorphism-preserving RMSD alongside the number of matched molecules. It is ~15× faster than COMPACK at the median on a single thread, and batch comparisons parallelize across all available cores.

## Install

```bash
pip install packsim-crystal
```

Or install from source (requires Python 3.12+ and a [Rust toolchain](https://rustup.rs/)):

```bash
pip install git+https://github.com/the-matter-lab/packsim
```

## Quickstart

```python
from pathlib import Path
import packsim

a = packsim.Structure.from_string(Path("a.cif").read_text())
b = packsim.Structure.from_string(Path("b.cif").read_text())

r = packsim.compare(a, b)
if r.ok:
    print(r.rmsd, r.nmatched())

# One reference against many candidates, in parallel on all CPUs
candidates = [packsim.Structure.from_string(p.read_text()) for p in Path("candidates").glob("*.cif")]
structures = [a, *candidates]
pairs = [(0, i) for i in range(1, len(structures))]
results = packsim.compare_batch(structures, pairs, workers=-1)
[(c.rmsd, c.nmatched()) for c in results if c.ok]
```

To explore the rest of the API (batch comparisons, settings, array inputs, bonds, and overlays), point your coding agent to [`skills/packsim/SKILL.md`](https://github.com/the-matter-lab/packsim/blob/main/skills/packsim/SKILL.md).

## Example overlays

| Ritonavir (`YIGPIO04` vs `YIGPIO06`) | Sulfathiazole (`SUTHAZ` vs `SUTHAZ02`) | Tolfenamic acid (`KAXXAI02` vs `KAXXAI03`) |
|---|---|---|
| ![Ritonavir overlay](https://raw.githubusercontent.com/the-matter-lab/packsim/main/docs/overlay_ritonavir.png) | ![Sulfathiazole overlay](https://raw.githubusercontent.com/the-matter-lab/packsim/main/docs/overlay_sulfathiazole.png) | ![Tolfenamic acid overlay](https://raw.githubusercontent.com/the-matter-lab/packsim/main/docs/overlay_tolfenamic.png) |
| 8/15 matched · 0.79 Å | 14/15 matched · 0.81 Å | 10/15 matched · 1.68 Å |

*15-molecule shell overlays: green is the first crystal, blue is the second, and red marks first-crystal molecules with RMSD ≥ 1 Å.*

## Experiments & Citation

Tests, benchmarks, and paper code live in [the-matter-lab/packsim-experiments](https://github.com/the-matter-lab/packsim-experiments).

```bibtex
@misc{packsim,
  title  = {PackSim: Fast and Open Crystal Alignment},
  author = {Mucko, Luka and Lo, Alston and Cheng, Austin H. and Matusik, Wojciech and Tong, Alexander and Aspuru-Guzik, Al{\'a}n},
  year   = {2026},
  url    = {https://github.com/the-matter-lab/packsim},
}
```

MIT License — see [LICENSE](https://github.com/the-matter-lab/packsim/blob/main/LICENSE).
