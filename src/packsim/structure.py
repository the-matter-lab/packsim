from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self, SupportsFloat

import numpy as np
import numpy.typing as npt

from packsim import _native
from packsim.cell import frac_to_cart_matrix
from packsim.cif import read_cif
from packsim.utils import ReadOnlyArrays


@dataclass(frozen=True, eq=False)
class Structure(ReadOnlyArrays):
    """A crystal, given by its unit cell, its atoms and optionally its bonds.

    Create one with from_arrays or from_string rather than the constructor, since they check the
    input and make the arrays read-only.

    Attributes:
        identifier: The name of the structure, used in messages.
        cell_lengths: The cell edges a, b and c in Å.
        cell_angles: The cell angles alpha, beta and gamma in degrees.
        elements: The element symbol of each atom.
        frac: The fractional coordinates of the atoms, with shape (n, 3).
        labels: The site label of each atom, or an empty tuple if the input gave none.
        periodic_bonds: The bonds as int64 rows (i, j, x, y, z), with shape (k, 5), each joining
            row i to row j shifted by the lattice vector (x, y, z), or None to infer bonds from
            distances.
    """

    identifier: str
    cell_lengths: tuple[float, float, float]
    cell_angles: tuple[float, float, float]
    elements: tuple[str, ...]
    frac: np.ndarray
    labels: tuple[str, ...] = ()
    periodic_bonds: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.cell_lengths) != 3 or len(self.cell_angles) != 3:
            raise ValueError(
                "cell_lengths and cell_angles must each contain three values"
            )
        frac_to_cart_matrix(self.cell_lengths, self.cell_angles)
        n = len(self.elements)
        shape = np.shape(self.frac)
        if len(shape) != 2 or shape[1] != 3:
            raise ValueError(f"frac must have shape (n, 3), not {shape}")
        if shape[0] != n:
            counts = f"{shape[0]} and {n}"
            raise ValueError(
                f"frac and elements must have matching lengths, not {counts}"
            )
        if self.labels and len(self.labels) != n:
            raise ValueError(f"{len(self.labels)} labels do not match {n} atoms")

        if self.periodic_bonds is None:
            return
        bonds = np.asarray(self.periodic_bonds)
        if bonds.ndim != 2 or bonds.shape[1] != 5:
            raise ValueError(
                f"periodic_bonds must have shape (k, 5), not {bonds.shape}"
            )
        if bonds.dtype.kind not in "iu":
            raise TypeError(f"periodic_bonds must hold integers, not {bonds.dtype}")
        if len(bonds) == 0:
            return
        index = bonds[:, :2]
        offsets = bonds[:, 2:]

        # Scan the table once per bound. Inspect strided columns only when an endpoint or
        # an offset could be out of range.
        low = int(bonds.min())
        high = int(bonds.max())
        if low < 0 and index.min() < 0:
            raise ValueError("bond indices out of range: they must be nonnegative")
        if high >= n and index.max() >= n:
            raise ValueError(f"bond indices out of range: they must be at most {n - 1}")
        limit = _native.MAX_FRACTIONAL
        if low < -limit or (high > limit and offsets.max() > limit):
            bound = f"at most {limit:.0f} cells in magnitude"
            raise ValueError(f"bond offsets must be {bound}")

        # A bond from a row to an image of itself joins two atoms, but one to the row itself
        # joins none.
        rows = bonds[(index[:, 0] == index[:, 1]) & ~offsets.any(axis=1), 0]
        if len(rows):
            raise ValueError(
                f"{self.identifier} has a bond from row {rows[0]} to itself"
            )

    @classmethod
    def from_arrays(
        cls,
        cell_lengths: Iterable[SupportsFloat],
        cell_angles: Iterable[SupportsFloat],
        coords: npt.ArrayLike,
        elements: Iterable[str],
        *,
        fractional: bool = True,
        identifier: str = "?",
        labels: Iterable[str] | None = None,
        periodic_bonds: npt.ArrayLike | None = None,
        bond_nearest_images: bool = False,
    ) -> Self:
        """Make a Structure from a unit cell and atom coordinates.

        The structure copies the arrays, so later changes to the inputs do not affect it.

        Args:
            cell_lengths: The cell edges a, b and c in Å.
            cell_angles: The cell angles alpha, beta and gamma in degrees.
            coords: The atom positions, with shape (n, 3).
            elements: The element symbol of each atom.
            fractional: Whether coords are fractional. If False, they are Cartesian in Å, in the
                frame of frac_to_cart: a along x and b in the xy plane.
            identifier: The name of the structure, used in messages.
            labels: The site label of each atom.
            periodic_bonds: The bonds, as rows (i, j, x, y, z) that each join row i to row j
                shifted by the lattice vector (x, y, z), or as pairs of rows (i, j). If None,
                PackSim infers bonds from the distances between atoms.
            bond_nearest_images: Whether each pair joins row i to the nearest periodic image of
                row j, as a CIF bond list without symmetry codes means, rather than to row j as
                given. A pair from a row to itself then joins no other image and is dropped. A
                tie between equally near images is broken by an arbitrary but fixed rule.
        """

        lengths = tuple(float(value) for value in cell_lengths)
        angles = tuple(float(value) for value in cell_angles)
        if len(lengths) != 3 or len(angles) != 3:
            raise ValueError(
                "cell_lengths and cell_angles must each contain three values"
            )
        matrix = frac_to_cart_matrix(lengths, angles)
        values = np.array(coords, dtype=np.float64, order="C")
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("coords must have shape (n, 3)")

        # The native interface needs Python strings even when the caller supplies NumPy scalars.
        names = tuple(str(element) for element in elements)  # pyrefly: ignore[unnecessary-type-conversion]
        if len(names) != len(values):
            raise ValueError("coords and elements must have matching lengths")
        tags = () if labels is None else tuple(labels)
        if not fractional:
            values = np.ascontiguousarray(values @ np.linalg.inv(matrix).T)
        if (np.abs(values[np.isfinite(values)]) > _native.MAX_FRACTIONAL).any():
            bound = f"at most {_native.MAX_FRACTIONAL:.0f} in magnitude"
            raise ValueError(f"coords must have fractional coordinates of {bound}")

        bonds = None if periodic_bonds is None else check_bonds(periodic_bonds)
        if bond_nearest_images and (bonds is None or bonds.shape[1] != 2):
            given = "no bonds" if bonds is None else "bonds with offsets"
            raise ValueError(f"bond_nearest_images needs pairs of rows, not {given}")
        if bonds is not None and bonds.shape[1] == 2:
            if bond_nearest_images:
                # Environment construction rejects NaNs. Use placeholders to find offsets for
                # the other bonds without making a missing CIF coordinate a parse error.
                finite = np.where(np.isfinite(values), values, 0.0)
                bonds = _native.nearest_bond_images(frac=finite, l=matrix, bonds=bonds)
            else:
                offsets = np.zeros((len(bonds), 3), dtype=np.int64)
                bonds = np.hstack([bonds, offsets])

        values.flags.writeable = False
        if bonds is not None:
            bonds.flags.writeable = False
        return cls(
            identifier=str(identifier),  # pyrefly: ignore[unnecessary-type-conversion]
            cell_lengths=lengths,
            cell_angles=angles,
            elements=names,
            frac=values,
            labels=tags,
            periodic_bonds=bonds,
        )

    @classmethod
    def from_string(cls, cif_text: str, identifier: str | None = None) -> Self:
        """Read a CIF and expand its symmetry to the full unit cell.

        Disordered sites and inconsistent symmetry raise ValueError. The reader uses a bond list
        when its endpoints identify sites as listed. If it cannot use the list, it warns and
        PackSim infers bonds from distances.

        Args:
            cif_text: The contents of the CIF.
            identifier: The name of the structure. By default, it is the name of the CIF data block.
        """

        return read_cif(cls, cif_text, identifier)

    @property
    def frac_to_cart(self) -> np.ndarray:
        """The matrix whose columns are the cell vectors in Å."""

        return frac_to_cart_matrix(self.cell_lengths, self.cell_angles)

    @property
    def cart(self) -> np.ndarray:
        """The Cartesian coordinates of the atoms in Å, shape (n, 3)."""

        return self.frac @ self.frac_to_cart.T

    @property
    def n_atoms(self) -> int:
        return len(self.elements)


def check_bonds(periodic_bonds: npt.ArrayLike) -> np.ndarray:
    """Return a new int64 table of shape (k, 2) or (k, 5) whose first two columns are rows.

    Reject entries that are not integers, such as fractional indices, which a cast would truncate
    into other rows. An empty table names no atoms, so its dtype does not matter.
    """

    bonds = np.asarray(periodic_bonds)
    if bonds.ndim != 2 or bonds.shape[1] not in (2, 5):
        raise ValueError("periodic_bonds must have shape (k, 2) or (k, 5)")
    if len(bonds) and bonds.dtype.kind not in "iu":
        raise TypeError(f"periodic_bonds must hold integers, not {bonds.dtype}")
    if bonds.dtype.kind == "u" and bonds.dtype.itemsize == 8 and bonds.size:
        if int(bonds.max()) >= 2**63:
            raise ValueError("periodic_bonds entries must fit in int64")
    return bonds.astype(np.int64)
