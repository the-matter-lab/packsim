from __future__ import annotations

import itertools
import math
import warnings
from typing import TYPE_CHECKING

import gemmi
import numpy as np

from packsim import _native, symmetry
from packsim.cell import frac_to_cart_matrix

if TYPE_CHECKING:
    from packsim.structure import Structure

# An occupancy within this distance of 1 is full occupancy rounded in the file. The extra 1e-9
# keeps 0.999 and 1.001 on the same side of the bound despite float64 rounding.
OCCUPANCY_TOL = 1e-3 + 1e-9

CELL_TAGS = (
    "length_a",
    "length_b",
    "length_c",
    "angle_alpha",
    "angle_beta",
    "angle_gamma",
)
SITE_TAGS = ("type_symbol", "fract_x", "fract_y", "fract_z", "occupancy")
DISORDER_TAGS = ("disorder_group", "disorder_assembly")
BOND_TAGS = (
    "atom_site_label_1",
    "atom_site_label_2",
    "site_symmetry_1",
    "site_symmetry_2",
)


def read_cif[S: Structure](cls: type[S], cif_text: str, identifier: str | None) -> S:
    try:
        document = gemmi.cif.read_string(cif_text)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"the text is not valid CIF: {error}") from None
    if len(document) != 1:
        raise ValueError(f"expected one CIF data block, found {len(document)}")
    block = document.sole_block()

    # Gemmi names a bare "data_" block " ". An identifier such as 0 is kept.
    if identifier is None or identifier == "":
        ident = block.name.strip() or "?"
    else:
        ident = str(identifier)  # pyrefly: ignore[unnecessary-type-conversion]
    small = gemmi.make_small_structure_from_block(block)
    if not small.sites:
        raise ValueError(f"no atom sites parsed for {ident}")
    cell = read_cell(block, ident)
    check_sites(block, small, ident)

    bound = _native.MAX_FRACTIONAL
    far = [
        site.label
        for site in small.sites
        if any(abs(x) > bound for x in site.fract.tolist())
    ]
    if far:
        shown = f"larger than {bound:.0f} in magnitude at sites {show_labels(far)}"
        raise ValueError(f"{ident} has fractional coordinates {shown}")
    symmetry.check_group(block=block, small=small, cell=cell, ident=ident)

    labels = [site.label for site in small.sites]

    # Gemmi copies labels to symmetry images. Temporary row numbers identify their source even
    # when the CIF repeats a label.
    for index, site in enumerate(small.sites):
        site.label = str(index)
    images = small.get_all_unit_cell_sites()
    origin = np.array([int(site.label) for site in images])
    frac = np.array([[site.fract.x, site.fract.y, site.fract.z] for site in images])
    elements = [site.element.name for site in images]

    # Gemmi places the listed site first in each group of symmetry images.
    listed = np.flatnonzero(np.r_[True, origin[1:] != origin[:-1]])
    keep = drop_symmetry_mates(
        metric=cell,
        origin=origin,
        starts=listed,
        frac=frac,
        elements=elements,
        labels=labels,
        ident=ident,
    )

    complete = np.array_equal(keep, listed)
    pairs, nearest = geom_bonds(
        block=block, labels=labels, complete=complete, ident=ident
    )
    return cls.from_arrays(
        cell_lengths=cell[:3],
        cell_angles=cell[3:],
        coords=frac[keep].reshape(-1, 3),
        elements=[elements[i] for i in keep],
        identifier=ident,
        labels=[labels[i] for i in origin[keep]],
        periodic_bonds=pairs,
        bond_nearest_images=nearest,
    )


def read_cell(block: gemmi.cif.Block, ident: str) -> tuple[float, ...]:
    # Gemmi substitutes a 1 Å cube for a missing or impossible cell.
    values = []
    for tag in CELL_TAGS:
        text = block.find_value(f"_cell_{tag}")
        value = math.nan if text is None else gemmi.cif.as_number(text)
        if not math.isfinite(value):
            raise ValueError(f"{ident} has no numeric _cell_{tag}")
        values.append(value)
    return tuple(values)


def check_sites(
    block: gemmi.cif.Block, small: gemmi.SmallStructure, ident: str
) -> None:
    # Gemmi reads only the columns in the loop of the labels. It puts a site without a
    # coordinate on the origin and reads an unreadable occupancy, or "?", as 1. A coordinate
    # written as "?" becomes NaN, which build_environment rejects.
    optional = [*SITE_TAGS, *DISORDER_TAGS]
    table = block.find("_atom_site_", ["label", *(f"?{tag}" for tag in optional)])
    if len(table) != len(small.sites):
        raise ValueError(
            f"{ident} has {len(table)} site rows but Gemmi read {len(small.sites)}"
        )
    for column, tag in enumerate(optional, start=1):
        if block.find_values(f"_atom_site_{tag}") and not table.has_column(column):
            raise ValueError(
                f"{ident} gives _atom_site_{tag} outside the loop of the site labels"
            )
    for axis in "xyz":
        if not table.has_column(SITE_TAGS.index(f"fract_{axis}") + 1):
            raise ValueError(f"{ident} lacks _atom_site_fract_{axis}")

    disordered = []
    for row in table:
        label = row.str(0)

        # The CIF dictionary gives "." the default occupancy 1. A quoted number is text.
        occupancy = row[5] if row.has(5) else "."
        occ = {".": 1.0, "?": math.nan}.get(occupancy, gemmi.cif.as_number(occupancy))
        if occupancy != "?" and not math.isfinite(occ):
            raise ValueError(
                f"{ident} gives site {label} the unreadable occupancy {occupancy}"
            )
        groups = [row_value(row, column) for column in (6, 7)]
        if not (abs(occ - 1) <= OCCUPANCY_TOL) or (groups != [None, None]):
            disordered.append(label)
    if disordered:
        message = (
            f"{ident} has disordered sites (partial or unknown occupancy, or a disorder group or"
            f" assembly), which PackSim does not support: {show_labels(disordered)}"
        )
        raise ValueError(message)


def row_value(row: gemmi.cif.Table.Row, column: int) -> str | None:
    """Return the unquoted value, or None for an absent column or a null value ("." or "?")."""

    if not row.has(column) or gemmi.cif.is_null(row[column]):
        return None
    return row.str(column)


def show_labels(labels: list[str]) -> str:
    shown = ", ".join(labels[:10])
    return shown if len(labels) <= 10 else f"{shown} and {len(labels) - 10} more"


def drop_symmetry_mates(
    metric: tuple[float, ...],
    origin: np.ndarray,
    starts: np.ndarray,
    frac: np.ndarray,
    elements: list[str],
    labels: list[str],
    ident: str,
) -> np.ndarray:
    """Return the rows to keep, one at each image of a site that the file lists with its images.

    Keep the listed row where the file lists one, and otherwise the image of the first mate.
    Keep rows that the file lists at one position, which the caller must judge. Reject mates
    that lie in different numbers at their positions, as the file then leaves the atom count open.
    """

    if len(starts) == len(origin):
        return starts
    lattice = frac_to_cart_matrix(metric[:3], metric[3:])
    names = np.array(elements)

    # hits[j, k]: image k lies on listed site j, has its element and comes from another site.
    # Blocks of 64 listed sites of one element bound the memory of the distance table.
    hits = np.zeros((len(starts), len(origin)), dtype=bool)
    for element in sorted(set(elements)):
        images = np.flatnonzero(names == element)
        sites = starts[names[starts] == element]
        for block in range(0, len(sites), 64):
            rows = sites[block : block + 64]
            near = coincide(frac[images][None, :], frac[rows][:, None], lattice)
            hits[np.ix_(origin[rows], images)] = near

    # Only an image of another listed site can establish a mate.
    hits &= origin[None, :] != origin[starts][:, None]
    if not hits.any():
        return np.arange(len(origin))

    # Listed site j coincides with listed site i itself, or only with an image of i.
    literal = hits[:, starts]
    mate = np.zeros_like(literal)
    sites, images = np.nonzero(hits)
    mate[sites, origin[images]] = True
    mate &= ~literal

    together = literal | literal.T
    linked = together | mate | mate.T
    keep = np.ones(len(origin), dtype=bool)
    seen = np.zeros(len(starts), dtype=bool)
    for seed in range(len(starts)):
        if seen[seed] or not linked[seed].any():
            continue
        group = component(linked, seed)
        seen[group] = True

        if not mate[np.ix_(group, group)].any():
            continue

        # Rows at one position form a class. Classes of one size k list k coincident atoms, each
        # with its mates. Classes of different sizes leave the number of atoms open.
        classes = []
        for site in group:
            if not any(site in members for members in classes):
                classes.append(component(together, site))
        if len({len(members) for members in classes}) > 1:
            shown = show_labels([labels[i] for i in group])
            message = (
                f"{ident}: sites {shown} are symmetry images of each other, but different numbers"
                " of them lie at each position, so the file does not say how many atoms they are"
            )
            raise ValueError(message)
        for members in classes[1:]:
            for first, other in zip(classes[0], members, strict=True):
                own = np.flatnonzero(origin == first)
                rows = np.flatnonzero(origin == other)
                matched = coincide(frac[rows][:, None], frac[own][None], lattice)
                if len(rows) != len(own) or not matched.any(axis=1).all():
                    message = (
                        f"{ident}: site {labels[other]} overlaps some symmetry images of site"
                        f" {labels[first]} but not all of them"
                    )
                    raise ValueError(message)
                keep[rows[1:]] = False
                keep[own[matched[0]]] = False
    return np.flatnonzero(keep)


def component(linked: np.ndarray, first: int) -> list[int]:
    group = {first}
    frontier = [first]
    while frontier:
        new = set(np.flatnonzero(linked[frontier].any(axis=0)).tolist()) - group
        group |= new
        frontier = list(new)
    return sorted(group)


def coincide(points: np.ndarray, point: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Compare fractional positions modulo the lattice using a Cartesian distance tolerance.

    The arrays broadcast against each other and end in an axis of three fractional coordinates.
    """

    # For a displacement d, an image within DUPLICATE_TOL can differ from round(d) along axis i
    # by at most floor(DUPLICATE_TOL * |row i of the inverse lattice| + 0.5). The search therefore
    # includes every image that could pass the distance test, even in a skewed basis.
    tolerance = symmetry.DUPLICATE_TOL
    reciprocal_norms = np.linalg.norm(np.linalg.inv(lattice), axis=1)
    reach = np.floor((tolerance * reciprocal_norms) + 0.5)
    ranges = [range(-int(m), int(m) + 1) for m in reach]

    if math.prod(len(r) for r in ranges) > 1000:
        raise ValueError("the cell is too skewed to find symmetry images that coincide")
    offsets = np.array(list(itertools.product(*ranges)), dtype=np.float64)
    delta = points - point
    delta = delta - np.round(delta)
    if len(offsets) == 1:
        cart = delta @ lattice.T
        return np.einsum("...i,...i->...", cart, cart) < tolerance**2
    cart = (delta[..., None, :] + offsets) @ lattice.T
    return (np.einsum("...i,...i->...", cart, cart) < tolerance**2).any(axis=-1)


# Callers find the warning about an unusable bond loop by this text.
UNUSED_BONDS = "the CIF bond loop is not used"


def geom_bonds(
    block: gemmi.cif.Block,
    labels: list[str],
    complete: bool,
    ident: str,
) -> tuple[np.ndarray | None, bool]:
    """Return bond endpoints and whether they need nearest-image offsets.

    An absent loop returns (None, False). An unusable loop also warns the caller.
    """

    tags = [
        tag
        for item in block
        for tag in item_tags(item)
        if tag.startswith("_geom_bond_")
    ]
    if not tags:
        return None, False
    table = block.find(
        "_geom_bond_", [*BOND_TAGS[:2], *(f"?{tag}" for tag in BOND_TAGS[2:])]
    )
    columns = [column for column in (2, 3) if table and table.has_column(column)]
    outside = {f"_geom_bond_{tag}" for tag in BOND_TAGS[2:]} & set(tags)
    index = {label: i for i, label in enumerate(labels)}
    rows = (
        [[row_value(row, column) for column in (0, 1)] for row in table]
        if table
        else []
    )
    unknown = sorted(
        {label or "?" for row in rows for label in row if label not in index}
    )

    # The CIF default "." denotes the identity. A "?" code leaves the operator unknown.
    codes = {
        row_value(row, column) or row[column] for row in table for column in columns
    }
    odd = sorted(codes - {"."} - symmetry.identity_codes(block, codes))
    if not table:
        reason = "it lacks a label column, or its two label columns are not in one loop"
    elif len(outside) > len(columns):
        reason = "its site symmetry codes are not in the loop of its labels"
    elif not complete:
        reason = "symmetry expansion changes the sites, and bonds under symmetry are not supported"
    elif len(index) != len(labels):
        reason = "site labels repeat"
    elif unknown:
        reason = f"bonds name labels of no site: {show_labels(unknown)}"
    elif odd:
        reason = f"bonds have site symmetry codes other than the identity: {show_labels(odd)}"
    else:
        pairs = [(index[str(first)], index[str(second)]) for first, second in rows]

        # An explicit symmetry column makes the file's atom positions binding for the whole loop.
        return np.array(pairs, dtype=np.int64).reshape(-1, 2), not columns
    warnings.warn(
        f"{ident}: {UNUSED_BONDS}, so bonds will be inferred, because {reason}",
        UserWarning,
        stacklevel=4,
    )
    return None, False


def item_tags(item: gemmi.cif.Item) -> list[str]:
    if item.pair is not None:
        tag, _ = item.pair  # pyrefly: ignore[not-iterable]
        return [tag.lower()]
    if item.loop is not None:
        return [tag.lower() for tag in item.loop.tags]
    return []
