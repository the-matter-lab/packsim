from __future__ import annotations

import re
from fractions import Fraction

import gemmi
import numpy as np

from packsim.cell import frac_to_cart_matrix

# Distance in Å for coincident sites of the same element. Listed CSP7 mates agree within 1e-5 Å,
# but rounding a decimal translation to Gemmi's grid of 24ths can move an image farther.
DUPLICATE_TOL = 1e-2

GROUP_NAME_TAGS = (
    "_space_group_name_Hall",
    "_symmetry_space_group_name_Hall",
    "_space_group_name_H-M_alt",
    "_symmetry_space_group_name_H-M",
    "_space_group_name_H-M_full",
)
SYMOP_LOOPS = (
    ("_space_group_symop_", "operation_xyz", "id"),
    ("_symmetry_equiv_pos_", "as_xyz", "site_id"),
)

# A symmetry code names an operator by its ID and may add a cell translation, 555 for none.
SYMMETRY_CODE = re.compile(r"([^_\s]+)(?:_(\d{3}))?")

# One term of a coordinate of a symmetry operator: a number (integer, fraction or decimal, with
# an exponent of at most three digits) times x, y or z, one of x, y and z over an integer, or a
# constant. Each term after the first starts with its sign.
OPERATOR_TERM = re.compile(
    r"([+-]?)(?:((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d{1,3})?)(?:/(\d+))?(?:\*([xyz]))?"
    r"|([xyz])(?:/(\d+))?)"
)

# For a lattice symmetry, the Cartesian rotation C satisfies C^T C = I. Across 88 CSP7 cells,
# deviations of about one degree from monoclinic angles give residuals up to 0.0332.
# A one-degree deviation gives about 0.035 and passes. Two degrees gives about 0.070 and fails.
METRIC_TOL = 0.05


def check_group(
    block: gemmi.cif.Block,
    small: gemmi.SmallStructure,
    cell: tuple[float, ...],
    ident: str,
) -> None:
    """Check that the applied operators preserve the cell, include every readable operator and
    form a group closed under composition.

    A CIF may omit symmetry. If it supplies only a group name, Gemmi must recognise that name.
    """

    if not small.symops:
        check_named_group(block, small, ident)

    # Gemmi applies only the first operator column that it finds.
    listed = []
    for prefix, xyz, _ in SYMOP_LOOPS:
        listed += [
            gemmi.cif.as_string(value) for value in block.find_values(prefix + xyz)
        ]
    if not (listed or small.cell.images):
        return
    lattice = frac_to_cart_matrix(cell[:3], cell[3:])
    applied = None
    if listed:
        applied = check_listed_operators(
            listed=listed, small=small, lattice=lattice, ident=ident
        )

    for image in small.cell.images:
        if not lattice_symmetry(np.array(image.mat.tolist()), lattice):
            raise ValueError(f"{ident}: the space group is not a symmetry of the cell")

    # Gemmi applies a list of operators that it finds in no group as it stands, so a site
    # would miss the images of their products.
    if applied is None:
        applied = applied_keys(small)
    if not closed(applied):
        message = (
            f"{ident} lists symmetry operators whose products are not all listed, so some"
            " images of each site would be missing; list the whole group"
        )
        raise ValueError(message)


def check_listed_operators(
    listed: list[str],
    small: gemmi.SmallStructure,
    lattice: np.ndarray,
    ident: str,
) -> set[tuple[int, ...]]:
    """Check both operator columns and return the keys of the operators Gemmi applies.

    If some operators are unreadable, or the readable ones form no group that Gemmi knows, Gemmi
    drops them all and falls back on the space group name, or on P1. It also ignores a second
    operator column. Accept a line that neither Gemmi nor read_operator reads only if Gemmi
    applies a group, that of the name or of the column it reads whole, which holds every
    readable operator.
    """

    keys = {}
    parsed = set()
    unreadable = []
    for text in listed:
        exact = read_operator(text)
        try:
            operation = gemmi.Op(text)
        except RuntimeError:
            operation = None

        # The check below compares exact operators, so an operator that only Gemmi reads, such as
        # -a,-b,-c, could be applied or dropped unchecked.
        if exact is None and operation is not None:
            shown = operation.triplet()
            message = f"{ident} lists the symmetry operator {text!r}, which Gemmi reads as {shown}"
            raise ValueError(f"{message} but PackSim cannot check")
        if exact is None:
            unreadable.append(text)
            continue

        # Gemmi rounds decimals to its units, and it refuses translations in other units, such as
        # 5/10, and falls back on another group. That group must then hold the exact operator.
        keys[text] = exact_key(text=text, operator=exact, lattice=lattice, ident=ident)
        if operation is None:
            continue
        parsed.add(text)
        if operator_key(operation) != keys[text]:
            shown = operation.triplet()
            message = f"{ident} lists the symmetry operator {text!r}, read by Gemmi as {shown}"
            raise ValueError(message)
    applied = applied_keys(small)
    missing = set(keys.values()) - applied

    if unreadable:
        complete_column = bool(small.symops) and all(
            text in parsed for text in small.symops
        )
        if missing or (not complete_column and small.spacegroup is None):
            raise ValueError(
                f"{ident} lists unreadable symmetry operators {unreadable[:3]}"
            )
    if missing:
        message = (
            f"{ident} lists symmetry operators that do not form a space group Gemmi knows, or"
            " that a second operator column adds, so it would not apply them all; list the whole"
            " group in one column"
        )
        raise ValueError(message)
    return applied


def applied_keys(small: gemmi.SmallStructure) -> set[tuple[int, ...]]:
    keys = {operator_key(image) for image in small.cell.images}
    keys.add(operator_key(gemmi.Op("x,y,z")))
    return keys


def check_named_group(
    block: gemmi.cif.Block, small: gemmi.SmallStructure, ident: str
) -> None:
    """Raise ValueError if a file without listed operators names a group but Gemmi reads none.

    Gemmi then applies P 1 without notice, as for a name that it does not recognise or one under
    a tag that it ignores, such as _space_group_name_H-M_full.
    """

    if small.spacegroup is not None:
        return
    for tag in GROUP_NAME_TAGS:
        raw = block.find_value(tag)
        if raw is not None and not gemmi.cif.is_null(raw):
            text = gemmi.cif.as_string(raw)
            raise ValueError(
                f"{ident} gives {tag} {text!r}, but Gemmi reads no space group"
            )


def read_operator(text: str) -> tuple[list[list[Fraction]], list[Fraction]] | None:
    """Return the exact rotation and translation of an operator such as "-x+1/2,y,z", or None."""

    parts = re.sub(r"\s", "", text).lower().split(",")
    if len(parts) != 3 or not all(parts):
        return None
    rotation = [[Fraction(0)] * 3 for _ in range(3)]
    translation = [Fraction(0)] * 3
    for row, part in enumerate(parts):
        position = 0
        while position < len(part):
            term = OPERATOR_TERM.match(part, position)
            if term is None or (position > 0 and not term[1]):
                return None
            sign, number, over, axis, bare, under = term.groups()
            if int(over or 1) == 0 or int(under or 1) == 0:
                return None
            if number is None:
                value = Fraction(-1 if sign == "-" else 1, int(under or 1))
            else:
                value = Fraction(number) / int(over or 1) * (-1 if sign == "-" else 1)
            if number is not None and axis is None:
                translation[row] += value
            else:
                rotation[row]["xyz".index(axis or bare)] += value
            position = term.end()
    return rotation, translation


def exact_key(
    text: str,
    operator: tuple[list[list[Fraction]], list[Fraction]],
    lattice: np.ndarray,
    ident: str,
) -> tuple[int, ...]:
    """Return the operator_key of an operator read by read_operator, checked against the cell."""

    # Check integers before the conversion to float64, which rounds 1.0000000000000001 to 1 and
    # loses integers above 2**53.
    entries = [value for row in operator[0] for value in row]
    integer = all(value.denominator == 1 and abs(value) <= 2**53 for value in entries)
    message = (
        f"{ident} lists the symmetry operator {text!r}, which the cell does not have"
    )
    if not integer:
        raise ValueError(message)
    rotation = np.array(operator[0], dtype=np.float64)
    if not lattice_symmetry(rotation, lattice):
        raise ValueError(message)

    # Only the translation modulo the cell matters, and an exact remainder converts to float64.
    den = gemmi.Op.DEN
    remainder = [value % 1 for value in operator[1]]
    exact = np.array(remainder, dtype=np.float64)
    rounded = np.array([round(value * den) for value in remainder]) / den
    if not np.linalg.norm(lattice @ (exact - rounded)) <= DUPLICATE_TOL:
        message = (
            f"{ident} lists the symmetry operator {text!r}, whose translation is not a multiple"
            f" of 1/{den}, the finest that Gemmi applies"
        )
        raise ValueError(message)
    return operator_key(np.r_[np.ravel(rotation), rounded])


def lattice_symmetry(rotation: np.ndarray, lattice: np.ndarray) -> bool:
    """Return whether a rotation of fractional coordinates maps the lattice onto itself."""

    if not np.array_equal(np.rint(rotation), rotation):
        return False
    cart = lattice @ rotation @ np.linalg.inv(lattice)
    return bool(np.abs((cart.T @ cart) - np.eye(3)).max() <= METRIC_TOL)


def operator_key(operator: gemmi.Op | gemmi.FTransform | np.ndarray) -> tuple[int, ...]:
    """Return a symmetry operator as integers, so that operators compare exactly.

    The key holds the rotation and the translation modulo the cell, both in units of
    1 / gemmi.Op.DEN. An array gives the rotation row by row and then the translation, in cells.
    """

    den = gemmi.Op.DEN
    if isinstance(operator, gemmi.Op):
        affine = np.r_[np.ravel(operator.rot), operator.tran] / den
    elif isinstance(operator, gemmi.FTransform):
        affine = np.r_[np.ravel(operator.mat.tolist()), operator.vec.tolist()]
    else:
        affine = np.array(operator, dtype=np.float64)
    affine[9:] %= 1
    whole = np.rint(affine * den)
    if not np.allclose(whole, affine * den, rtol=0, atol=1e-6):
        raise ValueError(
            f"the symmetry operator {affine.tolist()} is not in units of 1/{den}"
        )
    whole[9:] %= den
    return tuple(int(value) for value in whole)


def closed(keys: set[tuple[int, ...]]) -> bool:
    """Return whether operators given by operator_key hold every product of two of them."""

    # A key gives the rotation and the translation in units of 1 / den, so each product of two
    # keys holds one factor den too many.
    den = gemmi.Op.DEN
    table = np.array(sorted(keys)).reshape(-1, 12)
    rot = table[:, :9].reshape(-1, 3, 3)
    tran = table[:, 9:]
    rots = np.einsum("aij,bjk->abik", rot, rot) // den
    trans = (np.einsum("aij,bj->abi", rot, tran) // den + tran[:, None]) % den
    products = np.concatenate([rots.reshape(*rots.shape[:2], 9), trans], axis=-1)
    return {tuple(row) for row in products.reshape(-1, 12).tolist()} <= keys


def identity_codes(block: gemmi.cif.Block, codes: set[str]) -> set[str]:
    """Return the codes that name the identity operator without a cell translation.

    A code n or n_555 names the operator with ID n, or the nth listed operator if the operators
    have no IDs. A file without listed operators follows International Tables, whose first
    operator is the identity.
    """

    identity = {"1"}
    for prefix, xyz, key in SYMOP_LOOPS:
        table = block.find(prefix, [xyz, f"?{key}"])
        if not table:
            continue
        identity = set()
        for number, row in enumerate(table, start=1):
            name = row.str(1) if row.has(1) else str(number)
            try:
                if gemmi.Op(row.str(0)) == gemmi.Op("x,y,z"):
                    identity.add(name)
            except RuntimeError:
                continue
        break
    found = set()
    for code in codes:
        match = SYMMETRY_CODE.fullmatch(code)
        if match and match[1] in identity and match[2] in (None, "555"):
            found.add(code)
    return found
