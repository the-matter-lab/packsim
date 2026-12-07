from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any, Literal, SupportsIndex

import numpy as np

from packsim import _native
from packsim._native import CrystalError, Environment
from packsim.structure import Structure
from packsim.utils import ReadOnlyArrays, locked, resolve_workers


@dataclass(frozen=True)
class Settings:
    """Configure the packing score and its search budget.

    The first five fields define the score. Each searched direction scores the lowest shell score
    it finds among the anchors of its source crystal, and the result reports the highest of these
    direction scores. The field discard_overlays controls what the result retains.
    The remaining fields set the search budget and random seed.

    Attributes:
        packing_shell_size: The number of molecules in each shell, the anchor included.
        rmsd_cap: The RMSD in Å beyond which a molecule counts as unmatched. It is also the
            highest possible score.
        direction: Which crystal's shells the search places in the other. "both" searches each
            direction under its own budget and reports the worse, so that a crystal scores close
            to another only if each one's packing appears in the other. "a_to_b" and "b_to_a"
            search only one.
        allow_inversion: Whether the search may use improper rotations, so that a packing can match
            its mirror image.
        ignore_hydrogen_positions: Whether to drop hydrogen and deuterium atoms before comparing.
        discard_overlays: Whether to drop the data that Comparison.overlay() needs. This saves
            memory and leaves the score unchanged.
        seed_num_rand: The number of random grid rotations that seed the search in each shell.
        seed_num_wl: The number of rotations from which the WL correspondence search restarts.
        seed_num_triangle: The number of seeds per shell that match triangles of neighbours.
        seed_prefilter: The number of seeds per shell that survive a quick prescore. Zero
            keeps every seed. Under a cap on the descents, each shell keeps at least
            ceil(outer_max_iters / shells) seeds, where shells counts the shells of its
            direction.
        seed_prefilter_iters: The number of coarse ICP steps in the prescore.
        seed_refine_iters: The number of semi-coarse ICP steps that refine each surviving seed.
        seed_refine_min_wl: The block size below which atoms of one WL class are matched one by one
            rather than as a block.
        pose_dedup_angle: The rotation in degrees below which two poses count as duplicates.
        pose_dedup_trans: The translation in Å below which two poses count as duplicates.
        outer_max_iters: The total number of fine descents across the shells of one direction.
            Zero removes the cap.
        outer_patience: The number of descents without improvement after which the search of a
            direction stops. Zero turns this stop off.
        probe_exhaustiveness: The number of seeds and descents in a quick first round of each
            direction. A direction ends there if every molecule of a shell matches within 1 Å.
            Otherwise the full search runs, and the better of the two rounds is the direction's
            score. Zero skips this round.
        descent_iters: The number of ICP steps in each fine descent.
        descent_candcap: The number of target copies that each molecule considers in a fine
            descent. Zero keeps every copy in range.
        iso_vf2_node_cap: The node budget of each VF2 isomorphism search, which bounds its run time.
        iso_vf2_aut_cap: The largest number of automorphisms enumerated for each molecule.
        rng: The seed of the random draws. Different seeds can give slightly different scores
            for pairs that are hard to match.
    """

    packing_shell_size: int = 15
    rmsd_cap: float = 10.0
    direction: Literal["both", "a_to_b", "b_to_a"] = "both"
    allow_inversion: bool = False
    ignore_hydrogen_positions: bool = True
    discard_overlays: bool = False

    seed_num_rand: int = 320
    seed_num_wl: int = 16
    seed_num_triangle: int = 8
    seed_prefilter: int = 24
    seed_prefilter_iters: int = 2
    seed_refine_iters: int = 6
    seed_refine_min_wl: int = 4
    pose_dedup_angle: float = 1.0
    pose_dedup_trans: float = 0.1
    outer_max_iters: int = 256
    outer_patience: int = 32
    probe_exhaustiveness: int = 6
    descent_iters: int = 17
    descent_candcap: int = 4
    iso_vf2_node_cap: int = 1_000_000
    iso_vf2_aut_cap: int = 1024
    rng: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.rmsd_cap, bool) or not isinstance(
            self.rmsd_cap, numbers.Real
        ):
            raise TypeError("rmsd_cap must be a number")

        # A cap far below the typical coordinate precision of 1e-3 Å would score rounding noise.
        if not (math.isfinite(self.rmsd_cap) and self.rmsd_cap >= 1e-4):
            raise ValueError("rmsd_cap must be finite and at least 1e-4 Å")
        if not isinstance(self.direction, str):
            raise TypeError("direction must be a str")
        if self.direction not in ("both", "a_to_b", "b_to_a"):
            shown = repr(self.direction)
            raise ValueError(
                f'direction must be "both", "a_to_b" or "b_to_a", not {shown}'
            )
        for name in (
            "allow_inversion",
            "ignore_hydrogen_positions",
            "discard_overlays",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        for name in ("pose_dedup_angle", "pose_dedup_trans"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, minimum in (
            ("packing_shell_size", 1),
            ("seed_num_rand", 0),
            ("seed_num_wl", 0),
            ("seed_num_triangle", 0),
            ("seed_prefilter", 0),
            ("seed_prefilter_iters", 0),
            ("seed_refine_iters", 0),
            ("seed_refine_min_wl", 0),
            ("outer_max_iters", 0),
            ("outer_patience", 0),
            ("probe_exhaustiveness", 0),
            ("descent_iters", 1),
            ("descent_candcap", 0),
            ("iso_vf2_node_cap", 1),
            ("iso_vf2_aut_cap", 1),
            ("rng", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise TypeError(f"{name} must be an integer")
            if not minimum <= value < (1 << 64):  # pyrefly: ignore[unsupported-operation]
                raise ValueError(
                    f"{name} must be an integer from {minimum} to 2**64 - 1"
                )
        if self.packing_shell_size > _native.MAX_SHELL:
            raise ValueError(
                f"packing_shell_size must be an integer from 1 to {_native.MAX_SHELL}"
            )

    def with_(self, **kwargs: Any) -> Settings:
        """Return a copy with the given fields replaced, validated like the constructor."""

        return replace(self, **kwargs)


DEFAULT = Settings()


@dataclass(frozen=True)
class OverlayMolecule(ReadOnlyArrays):
    """A molecule of an overlay, with the atoms of its Structure that it places.

    To locate atom k in its input structure, shift row rows[k] by cells[k] lattice vectors.
    In that frame its position is xyz[k] for a partner and R^T (xyz[k] - t) for a shell molecule,
    where R and t come from the overlay. The positions agree to about 1e-9 Å. For copies related
    by a pure translation, PackSim keeps one copy's geometry. Its atoms can lie up to 0.01 Å
    from the corresponding rows of another copy.

    Attributes:
        xyz: The atom positions in Å in the target Structure's frame, with shape (n, 3).
        bonds: The bonded atom pairs as indices into xyz, with shape (k, 2).
        elements: The element symbol of each atom.
        rows: The row of each atom in its Structure, with shape (n,).
        cells: The lattice vector of each atom from its row, in cell vectors of its Structure,
            with shape (n, 3).
    """

    xyz: np.ndarray
    bonds: np.ndarray
    elements: tuple[str, ...]
    rows: np.ndarray
    cells: np.ndarray


def make_molecule(entry: dict[str, Any]) -> OverlayMolecule:
    xyz = locked(np.reshape(entry["xyz"], (-1, 3)), np.float64)
    bonds = locked(np.reshape(entry["bonds"], (-1, 2)), np.intp)
    rows = locked(np.reshape(entry["rows"], (-1,)), np.intp)
    cells = locked(np.reshape(entry["cells"], (-1, 3)), np.intp)
    if not len(xyz) == len(entry["elements"]) == len(rows) == len(cells):
        raise ValueError(
            "a molecule needs one position, element, row and cell per atom"
        )
    return OverlayMolecule(
        xyz=xyz,
        bonds=bonds,
        elements=tuple(entry["elements"]),
        rows=rows,
        cells=cells,
    )


@dataclass(frozen=True)
class Overlay(ReadOnlyArrays):
    """The superposition that gave the score, with one crystal's anchor shell placed in the other.

    All coordinates use the target's Cartesian frame. A molecule can lie outside the unit cell
    because the search uses periodic images. Each molecule lists atoms in PackSim's order.
    Its rows and cells identify the atoms in its input structure. The search omits hydrogen
    when ignore_hydrogen_positions is set, as it is by default.

    Attributes:
        shell_from: The crystal, "a" or "b", whose shell was placed in the other. When both
            directions are searched, it names the direction with the worse score.
        rotation: The matrix R, with shape (3, 3), such that x_target = R x_shell + t, where
            x_shell is in the frame of the shell's Structure.
        translation: The vector t in Å, with shape (3,).
        pairs: Each shell molecule with its match in the target, or with None if it has no match.
            The pairs follow the order of Comparison.match_rmsds, and a partner lists the atoms
            matched to its shell molecule's atoms in the same order, so the atoms of two matched
            molecules correspond row by row.
    """

    shell_from: Literal["a", "b"]
    rotation: np.ndarray
    translation: np.ndarray
    pairs: tuple[tuple[OverlayMolecule, OverlayMolecule | None], ...]

    @property
    def improper(self) -> bool:
        """Whether the rotation includes a reflection, which requires allow_inversion."""

        return bool(np.linalg.det(self.rotation) < 0)


@dataclass(frozen=True, eq=False)
class Comparison(ReadOnlyArrays):
    """The result of comparing the packing of two crystals.

    If a crystal cannot be compared, ok is False, error says why and rmsd is NaN. A pickled result
    keeps its scores but cannot rebuild its overlay.

    Attributes:
        a: The structure compared as a.
        b: The structure compared as b.
        rmsd: The score in Å, between 0 and settings.rmsd_cap. A lower score means that the
            packing is more similar.
        match_rmsds: The RMSD of each molecule in the best shell, with the anchor first. A molecule
            without a match has an RMSD of inf.
        settings: The settings that produced the result.
        unmatched_a: The rows of a's compared atoms whose molecule has no isomorphic molecule in
            b, or None if the comparison failed.
        unmatched_b: The same for b.
        error: The reason the comparison failed, or None if it succeeded.
    """

    a: Structure
    b: Structure
    rmsd: float
    match_rmsds: np.ndarray
    settings: Settings
    unmatched_a: tuple[int, ...] | None = None
    unmatched_b: tuple[int, ...] | None = None
    error: str | None = None
    _handle: _native.ComparisonHandle | None = None

    def __repr__(self) -> str:
        names = f"a={self.a.identifier!r}, b={self.b.identifier!r}"
        if not self.ok:
            return f"Comparison({names}, error={self.error!r})"
        matched = f"{int(np.isfinite(self.match_rmsds).sum())}/{len(self.match_rmsds)}"
        return f"Comparison({names}, rmsd={self.rmsd:.4g}, matched={matched})"

    def __getstate__(self) -> dict[str, Any]:
        """Drop the native environments. An unpickled result cannot rebuild its overlay."""

        return {**self.__dict__, "_handle": None}

    @property
    def ok(self) -> bool:
        return self.error is None

    def nmatched(self, cutoff: float = 1.0) -> int:
        """Count the shell molecules whose RMSD is below cutoff.

        Args:
            cutoff: The threshold in Å. It cannot exceed settings.rmsd_cap.
        """

        if not self.ok:
            raise ValueError(f"the comparison failed: {self.error}")
        cap = self.settings.rmsd_cap
        if not 0 < cutoff <= cap:
            raise ValueError(
                f"cutoff must be positive and at most rmsd_cap = {cap}, not {cutoff}"
            )
        return np.count_nonzero(self.match_rmsds < cutoff)

    def overlay(self) -> Overlay:
        """Rebuild the superposition that gave the score.

        The superposition is recomputed on demand, so that results stay small until it is
        needed. It is unavailable if the comparison failed, if discard_overlays was set or if the
        result was unpickled.
        """

        if not self.ok:
            raise ValueError(f"the comparison failed: {self.error}")
        if self.settings.discard_overlays:
            raise ValueError(
                "this result was made with discard_overlays, so it has no overlay"
            )
        if self._handle is None:
            raise ValueError("this result lost its environments when it was pickled")
        data = self._handle.overlay()
        pairs = tuple(
            (make_molecule(shell), None if partner is None else make_molecule(partner))
            for shell, partner in data["pairs"]
        )
        return Overlay(
            shell_from=data["shell_from"],
            rotation=locked(data["rotation"], np.float64),
            translation=locked(data["translation"], np.float64),
            pairs=pairs,
        )


def make_comparison(
    data: dict[str, Any],
    a: Structure,
    b: Structure,
    settings: Settings,
) -> Comparison:
    return Comparison(
        a=a,
        b=b,
        rmsd=float(data["rmsd"]),
        match_rmsds=locked(data["match_rmsds"], np.float64),
        settings=settings,
        unmatched_a=tuple(data["unmatched_a"]),
        unmatched_b=tuple(data["unmatched_b"]),
        _handle=None if settings.discard_overlays else data["handle"],
    )


def failed_comparison(
    a: Structure, b: Structure, settings: Settings, error: str
) -> Comparison:
    return Comparison(
        a=a,
        b=b,
        rmsd=math.nan,
        match_rmsds=locked([], np.float64),
        settings=settings,
        error=error,
    )


def native_input(
    structure: Structure,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    if not isinstance(structure, Structure):
        raise TypeError("expected a packsim Structure")
    frac = np.ascontiguousarray(structure.frac, dtype=np.float64)
    elements = list(structure.elements)
    lattice = np.ascontiguousarray(structure.frac_to_cart)
    bonds = structure.periodic_bonds
    if bonds is not None:
        bonds = np.ascontiguousarray(bonds, dtype=np.int64)
    return frac, lattice, elements, bonds


def build_environment(
    structure: Structure, settings: Settings = DEFAULT
) -> Environment:
    """Build the environment of a structure, which compare_environments accepts as env_a or env_b.

    Raises:
        CrystalError: For a crystal that cannot be compared, such as a periodic bond network or
            a coordinate that is not finite.
    """

    frac, lattice, elements, bonds = native_input(structure)
    return _native.make_environment(
        frac=frac,
        l=lattice,
        elements=elements,
        bonds=bonds,
        iso_vf2_aut_cap=settings.iso_vf2_aut_cap,
        iso_vf2_node_cap=settings.iso_vf2_node_cap,
        strip_hydrogen=settings.ignore_hydrogen_positions,
    )


def compare(
    a: Structure,
    b: Structure,
    settings: Settings = DEFAULT,
    *,
    workers: int | None = 1,
) -> Comparison:
    """Compare the packing of two crystals.

    The search places molecular shells according to settings.direction. Each direction keeps its
    best fit and the result reports the worse direction.
    If a crystal cannot be compared, the result has ok set to False and error gives the reason.

    Args:
        workers: The number of threads. Pass 1 for one thread or -1 for every available CPU.
    """

    return compare_indexed(
        structures=[a, b], pairs=[(0, 1)], settings=settings, workers=workers
    )[0]


def compare_environments(
    a: Structure,
    b: Structure,
    env_a: Environment,
    env_b: Environment,
    settings: Settings = DEFAULT,
    *,
    workers: int | None = 1,
) -> Comparison:
    """Compare prebuilt environments of a and b, so that a caller can reuse them across settings.

    Build both with the settings passed here. An environment keeps whether hydrogen was removed
    (ignore_hydrogen_positions) and the caps on its automorphism search (iso_vf2_aut_cap and
    iso_vf2_node_cap). Pass one environment for both sides to skip the reverse search, which
    would repeat the forward one. The
    structures only label the result.
    """

    workers = resolve_workers(workers)
    try:
        data = _native.overlay(
            env_a=env_a,
            env_b=env_b,
            settings=settings,
            skip_reverse=env_a is env_b,
            workers=workers,
        )
    except CrystalError as error:
        return failed_comparison(a=a, b=b, settings=settings, error=str(error))
    return make_comparison(data=data, a=a, b=b, settings=settings)


def compare_indexed(
    structures: list[Structure],
    pairs: list[tuple[int, int]],
    settings: Settings,
    workers: int | None,
) -> list[Comparison]:
    worker_count = resolve_workers(workers)
    if not all(isinstance(structure, Structure) for structure in structures):
        raise TypeError("expected a packsim Structure")
    if not pairs:
        return []

    # Object identity lets the kernel recognise self-comparisons across different input indices.
    referenced = (structures[i] for pair in pairs for i in pair)
    unique = {id(structure): structure for structure in referenced}
    slot = {key: i for i, key in enumerate(unique)}
    indexed = [
        (slot[id(structures[left])], slot[id(structures[right])])
        for left, right in pairs
    ]
    outcomes = _native.compare_batch(
        crystals=[native_input(structure) for structure in unique.values()],
        pairs=indexed,
        settings=settings,
        workers=worker_count,
    )
    results = []
    for (left, right), (data, error) in zip(pairs, outcomes, strict=True):
        a = structures[left]
        b = structures[right]
        if error is not None:
            results.append(failed_comparison(a=a, b=b, settings=settings, error=error))
        elif data is None:
            message = f"the kernel returned neither a result nor an error for ({left}, {right})"
            raise RuntimeError(message)
        else:
            results.append(make_comparison(data=data, a=a, b=b, settings=settings))
    return results


def compare_batch(
    structures: Iterable[Structure],
    pairs: Iterable[tuple[SupportsIndex, SupportsIndex]],
    settings: Settings = DEFAULT,
    *,
    workers: int | None = 1,
) -> list[Comparison]:
    """Compare many pairs of structures in parallel.

    The batch prepares each referenced structure once. If a crystal cannot be compared, only
    the pairs that include it fail.

    Args:
        pairs: Index pairs (i, j) into structures. Each pair compares structure i, as a, with
            structure j, as b.
        workers: The number of threads. Pass 1 for one thread or -1 for every available CPU.

    Returns:
        One comparison per pair, in the order of pairs.
    """

    structures = list(structures)
    indexed = []
    count = len(structures)
    for pair in pairs:
        try:
            left, right = pair
        except (TypeError, ValueError):
            raise TypeError(
                "pairs must be an iterable of (i, j) index tuples"
            ) from None
        if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
            raise TypeError(f"pair ({left!r}, {right!r}) holds a bool, not an index")

        left = operator.index(left)
        right = operator.index(right)
        if left < 0 or right < 0 or left >= count or right >= count:
            raise ValueError(
                f"pair ({left}, {right}) is out of range for {count} structures"
            )
        indexed.append((left, right))
    return compare_indexed(
        structures=structures, pairs=indexed, settings=settings, workers=workers
    )
