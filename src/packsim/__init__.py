from importlib.metadata import version

from packsim.api import (
    DEFAULT,
    Comparison,
    Overlay,
    OverlayMolecule,
    Settings,
    compare,
    compare_batch,
)
from packsim.structure import Structure

# List the public API in the order used in the introductory example.
__all__ = [  # noqa: RUF022
    "Structure",
    "Settings",
    "DEFAULT",
    "compare",
    "compare_batch",
    "Comparison",
    "Overlay",
    "OverlayMolecule",
]

__version__ = version("packsim-crystal")
