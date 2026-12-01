from typing import Any

import numpy as np

from packsim.api import Settings

MAX_SHELL: int
MAX_CELL_LENGTH: float
MAX_FRACTIONAL: float
# Environments round fractional coordinates to multiples of this fraction of a cell edge.
COORDINATE_STEP: float
# Environments round each entry of the cell matrix to a multiple of this length in Å.
CELL_STEP: float

class CrystalError(ValueError): ...

class ComparisonHandle:
    """The environments and winning result of one comparison, for rebuilding its overlay."""

    def overlay(self) -> dict[str, Any]: ...

class Environment:
    """Prepare an environment with packsim.build_environment and reuse it across comparisons."""

    @property
    def n_templates(self) -> int: ...
    @property
    def anchors(self) -> list[int]: ...
    def searched_anchors(self, m: int) -> list[int]: ...
    @property
    def lattice(self) -> np.ndarray: ...
    @property
    def templates(self) -> list[dict[str, Any]]: ...
    @property
    def molecules(self) -> list[dict[str, Any]]: ...
    def build_shell(self, anchor: int, m: int = 15) -> list[dict[str, Any]]: ...
    def molecule_shell(self, molecule: int, m: int = 15) -> list[dict[str, Any]]: ...

def make_environment(
    frac: np.ndarray,
    l: np.ndarray,
    elements: list[str],
    bonds: np.ndarray | None = None,
    iso_vf2_aut_cap: int = 1024,
    iso_vf2_node_cap: int = 1_000_000,
    strip_hydrogen: bool = False,
) -> Environment: ...
def nearest_bond_images(
    frac: np.ndarray,
    l: np.ndarray,
    bonds: np.ndarray,
) -> np.ndarray: ...
def overlay(
    env_a: Environment,
    env_b: Environment,
    settings: Settings,
    skip_reverse: bool,
    workers: int = 1,
) -> dict[str, Any]: ...
def overlay_batch(
    envs: list[Environment],
    pairs: list[tuple[int, int]],
    settings: Settings,
    workers: int,
) -> list[tuple[dict[str, Any] | None, str | None]]: ...
def compare_batch(
    crystals: list[tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]],
    pairs: list[tuple[int, int]],
    settings: Settings,
    workers: int,
) -> list[tuple[dict[str, Any] | None, str | None]]: ...
def profile_take() -> list[tuple[str, float]]: ...
