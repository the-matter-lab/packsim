import math
from collections.abc import Sequence

import numpy as np

from packsim import _native

# The cosines of the cell angles carry rounding errors near 1e-16, so a smaller squared volume of
# the cell with unit edges may come from angles that cannot close.
MIN_UNIT_VOLUME_SQ = 1e-12


def frac_to_cart_matrix(
    lengths: Sequence[float], angles: Sequence[float]
) -> np.ndarray:
    """Return the matrix whose columns are the cell vectors in Å."""

    a, b, c = lengths
    longest = _native.MAX_CELL_LENGTH
    if not all(0 < x <= longest for x in (a, b, c)):
        edges = tuple(lengths)
        raise ValueError(
            f"cell lengths {edges} must be positive and at most {longest:g} A"
        )
    if not all(0 < x < 180 for x in angles):
        raise ValueError(
            f"cell angles {tuple(angles)} must lie strictly between 0 and 180 degrees"
        )
    alpha, beta, gamma = (math.radians(x) for x in angles)
    ca = math.cos(alpha)
    cb = math.cos(beta)
    cg = math.cos(gamma)
    sg = math.sin(gamma)
    volume_sq = 1 - (ca * ca) - (cb * cb) - (cg * cg) + (2 * ca * cb * cg)
    if volume_sq < MIN_UNIT_VOLUME_SQ:
        raise ValueError(f"cell angles {tuple(angles)} give no positive volume")
    volume = math.sqrt(volume_sq)
    rows = [
        [a, b * cg, c * cb],
        [0.0, b * sg, (c * (ca - (cb * cg))) / sg],
        [0.0, 0.0, (c * volume) / sg],
    ]
    return np.array(rows)
