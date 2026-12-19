"""
Handle all padding.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Mapping, Optional, Tuple, Union

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    from .grid import Grid

_XGCM_BOUNDARY_KWARG_TO_XARRAY_PAD_KWARG = {
    "periodic": "wrap",
    "fill": "constant",
    "extend": "edge",
}

# ---------------------------------------------------------------------------
# Bipolar north-fold boundary
# ---------------------------------------------------------------------------
# EXPERIMENTAL: the north fold is a new, still-experimental feature. The pivot
# resolution and halo-filling kernels below, and the boundary API they back, may
# change in future releases and have not yet been validated across every grid
# configuration. `Grid.__init__` emits a `UserWarning` when a fold is declared.
#
# A "fold" boundary expresses the bipolar north fold of a tripolar ocean grid
# (MOM6, NEMO, MOM5, Oceananigans). Such grids are *tripolar* -- they carry three
# singularities: the ordinary South Pole plus two poles displaced over Arctic
# land. The northern edge of the (single-tile) logical grid folds onto itself
# along the *bipolar seam* -- the line joining those two northern poles -- so the
# fold mirrors the zonal axis about the seam and reverses the sign of vector
# components (a 180-degree pivot about each pole).
#
# Axis convention: the *fold axis is the meridional "Y" axis* (the one whose
# northern edge folds -- you declare the fold boundary on it), and the *seam
# axis is the zonal "X" axis* (the periodic axis it mirrors along, inferred
# automatically as the periodic partner). Everything below is therefore written
# purely in terms of X and Y, e.g.
# ``padding={"X": "periodic", "Y": {"fold": "corner"}}``.
#
# The value names the *pivot type*: the cell sublattice the pole sits on in each
# direction -- a cell ``center``, or a cell ``edge`` (a face/corner, i.e. offset
# half a cell) -- in the usual ocean-model T/U/V/F shorthand:
#
#   center / T : (X=center, Y=center)   -- pole on a tracer (T) point
#   corner / F : (X=edge,   Y=edge)     -- pole on a cell corner (F) point
#   U          : (X=edge,   Y=center)   -- pole on a U (east/west face) point
#   V          : (X=center, Y=edge)     -- pole on a V (north/south face) point
#
# The pivot type fixes only the sublattice. *Where* along each axis the pole
# sits is a per-model convention, so it can be given explicitly with a
# ``"pole"`` key in tracer-cell units (tracer cell ``i`` spans ``[i, i+1]``):
# e.g. ``{"fold": "T", "pole": {"X": -0.5}}`` for Oceananigans' T-pivot grids,
# whose poles sit one cell west of NEMO's. Defaults: X pole at ``0`` (edge)
# or ``0.5`` (center), the NEMO/MOM6/Oceananigans F- and U-pivot convention;
# Y pole at the top edge of the tracer cells (edge) or the centers of the top
# tracer row (center). The second pole is half the zonal period away.
#
# Only the *north* (upper) edge of the Y axis folds; the south edge uses a
# per-call ``padding`` if one is given, else the construction-time ``"south"``
# mode (default ``"fill"``).
#
# (Internally the two roles are keyed "seam" (= X) and "fold" (= Y), so the grid
# need not literally name its axes "X"/"Y"; "X" and "Y" here just mean the zonal
# seam axis and the meridional fold axis.)
_PIVOT_ALIASES = {
    # keyed by role: "seam" == the zonal X axis, "fold" == the meridional Y axis
    "center": {"seam": "center", "fold": "center"},  # T  : X=center, Y=center
    "t": {"seam": "center", "fold": "center"},
    "corner": {"seam": "edge", "fold": "edge"},  # F  : X=edge,   Y=edge
    "f": {"seam": "edge", "fold": "edge"},
    "u": {"seam": "edge", "fold": "center"},  # U  : X=edge,   Y=center
    "v": {"seam": "center", "fold": "edge"},  # V  : X=center, Y=edge
}


def _is_fold_padding(padding) -> bool:
    """True if a (per-axis) padding value requests a north fold."""
    return isinstance(padding, Mapping) and "fold" in padding


def _position_kind(position: str) -> str:
    """Collapse an xgcm position to the center/edge sublattice it lives on."""
    return "center" if position == "center" else "edge"


# Both fold mirrors reflect each field about the pole using its grid position
# (its cell coordinate, set by the axis position alone; no coordinate values
# are read), which is robust for every position -- including ``outer`` /
# symmetric memory (length N+1, with a duplicated endpoint) where a plain
# reversal (+roll) would be off by one. With cell coordinate
# ``x_k = k + offset`` (offset 0 on a left/outer face, 0.5 at a center, 1 on a
# right/inner face) and ``N`` the number of cells, reflecting about a pole at
# ``x = P/2`` maps index ``k`` to ``P - k - 2*offset``:
#   seam (X): ``(P - k - 2*offset) mod N`` (periodic)
#   fold (Y): ``P - k - 2*offset`` (k past the top of the array)
# ``P`` (twice the pole coordinate) is odd for a center pivot and even for an
# edge pivot. By default ``P = C`` on the seam and ``P = 2*N - C`` on the fold,
# with ``C = 0`` for an edge pivot or ``1`` for a center pivot.
# Face connections (``_connected_source_indices``) use the same coordinate and
# table: a halo point reads the source point at its grid position, mapped
# across the seam by a translation or a reflection about the shared edge.
_STAGGER_OFFSET = {
    # position: (2*offset, delta) with N = len(dim) - delta
    "center": (1, 0),
    "left": (0, 0),
    "right": (2, 0),
    "outer": (0, 1),
    "inner": (2, -1),
}


def _connected_source_indices(
    target_index: np.ndarray,
    target_pos: str,
    target_len: int,
    source_pos: str,
    source_len: int,
    mode: str,
) -> np.ndarray:
    """Source indices at the same grid position as ``target_index``.

    A point's grid position is its location along the axis in cell units,
    ``index + offset``, set by the axis position alone (no coordinate values are
    read). The rule is the same as for the fold mirrors (see the note above
    ``_STAGGER_OFFSET``): take each point's grid position, map it across the
    seam, and read the source point stored there. Here the map glues two faces
    rather than folding one, and it is either a translation or a reflection. In half-cell units,
    ``X = 2*k + 2*offset`` on a face of ``N`` cells (so a face spans
    ``[0, 2*N]``), ``mode`` gives the map from target to source coordinate:

    - ``"right"``: across a right edge onto the source's left edge,
      ``X_s = X_t - 2*N_t``
    - ``"right_reversed"``: onto the source's right edge, reflected,
      ``X_s = 2*N_s - (X_t - 2*N_t)``
    - ``"left"``: across a left edge onto the source's right edge,
      ``X_s = X_t + 2*N_s``
    - ``"left_reversed"``: onto the source's left edge, reflected,
      ``X_s = -X_t``
    - ``"same"`` / ``"flip"``: along the shared edge, ``X_s = X_t`` or
      ``X_s = 2*N_s - X_t``

    A reflection about ``X = P`` (``X_s = 2*P - X_t``) gives
    ``k_s = P - k_t - offset_t - offset_s``. For one field
    (``offset_s = offset_t``) this is the fold mirror ``P - k - 2*offset``, with
    the "pole" on the shared edge.

    Returns the source index of each target point (it may lie outside the
    source's stored range, which callers mask out). Raises if a position falls
    between two stored source points (incompatible staggering).
    """
    o_t, delta_t = _STAGGER_OFFSET[target_pos]
    o_s, delta_s = _STAGGER_OFFSET[source_pos]
    two_n_t = 2 * (target_len - delta_t)
    two_n_s = 2 * (source_len - delta_s)
    # X_s = sign * X_t + shift, in half-cell units
    sign, shift = {
        "right": (1, -two_n_t),
        "right_reversed": (-1, two_n_s + two_n_t),
        "left": (1, two_n_s),
        "left_reversed": (-1, 0),
        "same": (1, 0),
        "flip": (-1, two_n_s),
    }[mode]
    x_s = sign * (2 * np.asarray(target_index) + o_t) + shift
    if np.any((x_s - o_s) % 2):
        raise ValueError(
            f"Cannot pad across this face connection: the halo of a field at the "
            f"{target_pos!r} position falls half a cell away from the points the "
            f"neighbouring face stores at the {source_pos!r} position. If this "
            f"is a staggered vector component, pad it as a vector "
            f"(``{{axis: da}}`` with ``other_component``)."
        )
    return (x_s - o_s) // 2


def _seam_partner_indices(
    position: str, pivot_seam: str, length: int, pole2: Optional[int] = None
) -> np.ndarray:
    """Source indices mirroring a seam-axis dim about the pole (see note above).

    ``pole2`` is twice the pole's X coordinate; by default the pole sits at
    ``0`` (edge pivot) or ``0.5`` (center pivot).
    """
    two_offset, delta = _STAGGER_OFFSET[position]
    n_cells = length - delta
    if pole2 is None:
        pole2 = 0 if pivot_seam == "edge" else 1
    k = np.arange(length)
    return (pole2 - k - two_offset) % n_cells


def _fold_source_indices(
    position: str,
    pivot_fold: str,
    length: int,
    width: int,
    pole2: Optional[int] = None,
) -> np.ndarray:
    """Source rows for a ``width``-row north halo on a fold-axis dim.

    Output row ``h`` (``h = 0`` directly above the top stored row, i.e. array
    index ``length + h``) reads its mirror partner about the pole, ordered
    north-to-further-south (see the note above ``_STAGGER_OFFSET``). ``pole2``
    is twice the pole's Y coordinate; by default the pole sits on the top edge of
    the tracer cells (edge pivot) or the centers of the top tracer row (center).

    Edge-type fields that stop one row short of the fold (``left``/``inner``
    under an edge pivot) store no row *on* the fold line. Their first halo row is
    then its own mirror image, whose value is not in the data, so this raises.
    """
    two_offset, delta = _STAGGER_OFFSET[position]
    n_cells = length - delta
    explicit = pole2 is not None
    if pole2 is None:
        pole2 = 2 * n_cells - (0 if pivot_fold == "edge" else 1)
    h = np.arange(width)
    src = pole2 - two_offset - (length + h)
    if src.size and src[0] >= length:
        y_halo = length + two_offset / 2
        msg = (
            f"The first north-halo row of this {position!r} fold-axis field, at "
            f"Y = {y_halo:g}, mirrors about the fold pole (Y = {pole2 / 2:g}) to "
            f"Y = {pole2 - y_halo:g}, which is not stored (its stored rows end at "
            f"Y = {y_halo - 1:g}; tracer cell j spans [j, j+1])."
        )
        if not explicit:
            msg += (
                " A 'left' or 'inner' field stops one row short of an edge-type "
                "fold line, so the row on the fold is missing. Models that fold "
                "about a cell edge store that row: declare the dimension as "
                "'outer' (length N+1, e.g. Oceananigans FPivot or MOM6 symmetric "
                "memory) or 'right' (north faces, e.g. MOM6 or NEMO)."
            )
        raise ValueError(msg)
    return src


def _parse_fold_padding(padding: Mapping) -> Dict:
    """Validate a fold padding value and return a normalized dict.

    Returns ``{"fold": <alias str or {axis: position} mapping>, "south": <mode>,
    "pole": {axis: coordinate}}`` (``pole`` empty when not given).
    The pivot is resolved to X/Y (seam/fold) center-vs-edge roles later (in
    ``_pad_fold``), once the seam (zonal X) axis is known.
    """
    if not _is_fold_padding(padding):
        raise ValueError(f"Not a fold padding value: {padding!r}")
    extra = set(padding) - {"fold", "south", "pole"}
    if extra:
        raise ValueError(
            f"Unknown keys {sorted(extra)} in fold padding {dict(padding)!r}. "
            "Allowed keys are 'fold' (pivot type), 'south' (south-edge mode) and "
            "'pole' (pole location)."
        )
    pivot = padding["fold"]
    if isinstance(pivot, str):
        if pivot.lower() not in _PIVOT_ALIASES:
            raise ValueError(
                f"Unknown fold pivot {pivot!r}. Use one of "
                f"{sorted({k for k in _PIVOT_ALIASES})} "
                "or an explicit {axis: position} mapping."
            )
    elif isinstance(pivot, Mapping):
        # explicit per-axis pivot positions, e.g. {"X": "right", "Y": "center"}
        if not pivot:
            raise ValueError("Explicit fold pivot mapping must not be empty.")
        bad = {ax: pos for ax, pos in pivot.items() if pos not in _STAGGER_OFFSET}
        if bad:
            raise ValueError(
                f"Invalid position(s) {bad} in explicit fold pivot "
                f"{dict(pivot)!r}. Each must be one of "
                f"{sorted(_STAGGER_OFFSET)}."
            )
    else:
        raise ValueError(
            f"Fold pivot must be a name ({sorted({k for k in _PIVOT_ALIASES})}) "
            f"or an {{axis: position}} mapping, got {pivot!r}."
        )
    south = padding.get("south", "fill")
    if south not in _XGCM_BOUNDARY_KWARG_TO_XARRAY_PAD_KWARG:
        raise ValueError(
            f"Fold 'south' mode must be one of "
            f"{list(_XGCM_BOUNDARY_KWARG_TO_XARRAY_PAD_KWARG)}, got {south!r}."
        )
    pole = padding.get("pole", {})
    if not isinstance(pole, Mapping):
        raise ValueError(
            f"Fold 'pole' must be an {{axis: coordinate}} mapping, got {pole!r}."
        )
    for ax, coord in pole.items():
        try:
            ok = (
                not isinstance(coord, bool)
                and isinstance(coord, (int, float, np.integer, np.floating))
                and math.isfinite(float(coord))
                and 2 * coord == int(2 * coord)
            )
        except OverflowError:
            ok = False
        if not ok:
            raise ValueError(
                f"Fold pole coordinate {coord!r} for axis {ax!r} must be a whole "
                "or half-integer number of tracer cells (cell i spans [i, i+1])."
            )
    return {"fold": pivot, "south": south, "pole": dict(pole)}


def _resolve_pole(
    pole: Mapping, pivot_roles: Dict[str, str], fold_axis: str, seam_axis: str
) -> Dict[str, Optional[int]]:
    """Resolve an explicit pole location to ``{'seam': 2*x, 'fold': 2*y}``.

    Each entry is twice the pole's coordinate in tracer-cell units, or ``None``
    to use the default for the pivot type. A pole must lie on its pivot's
    sublattice: a whole number on an edge, a half-integer on a center.
    """
    resolved: Dict[str, Optional[int]] = {"seam": None, "fold": None}
    for axname, coord in pole.items():
        if axname == fold_axis:
            role = "fold"
        elif axname == seam_axis:
            role = "seam"
        else:
            raise ValueError(
                f"Fold pole axis {axname!r} is neither the fold axis "
                f"{fold_axis!r} nor the seam axis {seam_axis!r}."
            )
        pole2 = int(2 * coord)
        kind = "center" if pole2 % 2 else "edge"
        if kind != pivot_roles[role]:
            raise ValueError(
                f"Fold pole at {axname} = {coord} lies on a cell {kind}, but the "
                f"pivot puts it on a cell {pivot_roles[role]} along {axname!r}. "
                "Use a half-integer for a center and a whole number for an edge."
            )
        resolved[role] = pole2
    return resolved


def _resolve_pivot(pivot, fold_axis: str, seam_axis: str) -> Dict[str, str]:
    """Resolve a pivot spec to ``{'seam': center|edge, 'fold': center|edge}``.

    Here ``'seam'`` is the zonal (X) axis and ``'fold'`` is the meridional (Y)
    axis. An explicit ``{axis: position}`` pivot is keyed by the grid's actual
    axis names (``seam_axis``/``fold_axis``); a named alias (center/corner/U/V)
    maps straight to the X/Y center-edge pair.
    """
    if isinstance(pivot, str):
        return dict(_PIVOT_ALIASES[pivot.lower()])
    # explicit {axis_name: position} mapping
    roles = {}
    for axname, position in pivot.items():
        if axname == fold_axis:
            roles["fold"] = _position_kind(position)
        elif axname == seam_axis:
            roles["seam"] = _position_kind(position)
        else:
            raise ValueError(
                f"Fold pivot axis {axname!r} is neither the fold axis "
                f"{fold_axis!r} nor the seam axis {seam_axis!r}."
            )
    roles.setdefault("seam", "center")
    roles.setdefault("fold", "center")
    return roles


def _maybe_rename_grid_positions(grid, arr_source, arr_target):
    # Checks and renames all dimensions in arr_source to the grid
    # position in arr_target (only if dims are valid axis positions)
    rename_dict = {}
    for di in arr_target.dims:
        # in case the dimension is already in the source, do nothing.
        if di not in arr_source.dims:
            # find associated axis
            for axname in grid.axes:
                all_positions = grid.axes[axname].coords.values()
                if di in all_positions:
                    source_dim = [p for p in all_positions if p in arr_source.dims][
                        0
                    ]  # TODO: there must be a more elegant way?
                    rename_dict[source_dim] = di
    return arr_source.rename(rename_dict)


def _maybe_swap_dimension_names(da, from_name, to_name):
    # renames 1D slices and swaps dimension names for higher dimensional slices
    if to_name in da.dims:
        da = da.rename({to_name: to_name + "dummy"})
        if from_name in da.dims:
            da = da.rename({from_name: to_name})
        da = da.rename({to_name + "dummy": from_name})
    else:
        da = da.rename({from_name: to_name})
    return da


def _get_all_connection_axes(connections, facedim):
    all_axes = []
    for c in connections[facedim].values():
        all_axes.extend(list(c.keys()))
    return list(set(all_axes))


def _strip_all_coords(obj: xr.DataArray):
    if isinstance(obj, dict):
        return {k: _strip_all_coords(v) for k, v in obj.items()}
    else:
        obj_stripped = obj.reset_coords(drop=True).reset_index(
            [di for di in obj.dims if di in obj.coords], drop=True
        )
        return obj_stripped


def _infer_vector_component_axis(grid: Grid, da: xr.DataArray) -> str:
    """Infer the grid axis a vector component is aligned with from its staggering.

    A velocity component is edge-staggered (``left``/``right``/``inner``/
    ``outer``) on exactly its own axis and cell-``center`` on every orthogonal
    axis, so the single edge axis unambiguously names the component. Used to
    orient the vector sign-flips when a bare ``DataArray`` is padded with an
    ``other_component`` but the caller did not wrap it in a
    ``{axis_name: DataArray}`` dict.
    """
    edge_axes = []
    for axname, axis in grid.axes.items():
        try:
            position, _ = axis._get_position_name(da)
        except KeyError:
            # The component has no dimension on this axis; skip it.
            continue
        if position != "center":
            edge_axes.append(axname)
    if len(edge_axes) == 1:
        return edge_axes[0]
    raise ValueError(
        "Could not unambiguously infer the axis of the vector component being "
        f"padded from its staggered position (edge axes found: {edge_axes}). "
        "Pass the component as a `{axis_name: DataArray}` dict so its "
        "orientation is explicit, e.g. "
        "`pad({'Y': v}, ..., other_component={'X': u})`."
    )


def _pad_face_connections(
    da: Union[xr.DataArray, Dict[str, xr.DataArray]],
    grid: Grid,
    padding_width: Dict[str, Tuple[int, int]],
    padding: Dict[str, str],
    fill_value: Dict[str, float],
    other_component: Optional[Dict[str, xr.DataArray]] = None,
):
    facedim = grid._facedim
    connections = grid._face_connections

    # Add explicit checks for mypy
    if connections is None:
        raise ValueError("Grid connections cannot be None")
    if facedim is None:
        raise ValueError("Face dimension cannot be None")

    if isinstance(da, dict):
        isvector = True
        vectoraxis, da = da.popitem()
    elif other_component is not None:
        # A bare DataArray supplied together with `other_component` is a vector
        # component whose axis was not named (the dict key is what names it).
        # Treat it as a vector and recover the axis from its own staggering so the
        # rotation/sign-flip logic below runs identically to the dict form.
        # Without this the component is padded scalar-style and the halo across a
        # rotated (axis-swapping) or reversed face-connection seam is silently
        # wrong -- `other_component` is ignored entirely.
        isvector = True
        vectoraxis = _infer_vector_component_axis(grid, da)
    else:
        isvector = False

    if isvector:
        # TODO: Using the logic above I could save a bunch of operations below. If we are never swapping axes (_get_all_connection_axes(connections, facedim)) = 1)
        # TODO: We do not need to deal with other components
        # TODO: Need to integrate that choice deeper in the loop\.
        if other_component is not None:
            _, da_partner = other_component.popitem()
        else:
            # TODO: cover with a test.
            raise ValueError(
                "Padding vector components requires `other_component` input."
            )

    # Detect all the axes we have to deal with during padding
    # all the axes defined in the connections + the axes of the padding width should give all axes we need to iterate over
    pad_axes = list(
        set(_get_all_connection_axes(connections, facedim) + list(padding_width.keys()))
    )

    padding_width = {axname: padding_width.get(axname, (0, 0)) for axname in pad_axes}

    # This method below works really nicely if all the padding widths have the same size.
    # This is however not very common. We often have padding_width with (0,1).
    # I had a ton of trouble accomodating with convoluted logic. The new approach:
    # we find the largest padding width value, and pad every boundary/axis with this max
    # value. As a final step we trim the padded dataset according to the original padding
    # widths.

    def _max_boundary_width(padding_width):
        all_widths = []
        for widths in padding_width.values():
            all_widths.extend(list(widths))
        return max(all_widths)

    width = _max_boundary_width(padding_width)

    # TODO should i just return da if width is 0 here? I have a check further down, that I could eliminate that way.
    max_padding_width = {k: (width, width) for k in padding_width.keys()}

    # The edges of the array which are not connected, need to be padded with the
    # 'basic' padding. This also ensures that the resulting padded faces result in
    # the same shape. We will pad everything now and then replace the connections.
    # That might however not be the most computational efficient way to do it.

    n_facedim = len(da[facedim])

    # The pre-padding below pads every face on every edge, but its values only
    # matter on edges *without* a face connection: connected edges have their
    # placeholder halos overwritten with neighbor data afterwards. An axis may
    # therefore legitimately carry no boundary condition (``None``) as long as
    # every edge that genuinely requires padding is connected. Check this here
    # (raising the informative no-boundary error only for unconnected edges),
    # and substitute a neutral 'fill' for the placeholder pre-padding of fully
    # connected axes so that ``_pad_basic``'s no-boundary guard does not fire
    # for halos that are about to be overwritten anyway.
    face_links = connections[facedim]
    prepad_padding = dict(padding)
    for axname in pad_axes:
        if prepad_padding.get(axname) is not None:
            continue
        for side, side_name in [(0, "left"), (1, "right")]:
            if padding_width[axname][side] == 0:
                continue
            unconnected_faces = [
                i
                for i in range(n_facedim)
                if face_links.get(i, {}).get(axname, (None, None))[side] is None
            ]
            if unconnected_faces:
                raise ValueError(
                    f"No boundary condition was specified for axis {axname!r}, "
                    f"but the requested operation needs to pad the {side_name} "
                    f"edge of face(s) {unconnected_faces}, which have no face "
                    f"connection there. Set a boundary condition, e.g. "
                    f"``padding='fill'`` (or 'extend'/'periodic'), on the Grid "
                    f"(``Grid(..., padding=...)``) or pass ``padding=`` to the "
                    f"grid method."
                )
        # Every padded edge of this axis is connected, so the pre-padded halos
        # are placeholders that will be overwritten by connection data (or
        # trimmed); use a neutral fill for them.
        prepad_padding[axname] = "fill"

    da_prepadded = _pad_basic(
        da,
        grid,
        max_padding_width,
        prepad_padding,
        fill_value,
    )

    if isvector:
        da_partner_prepadded = _pad_basic(
            da_partner,
            grid,
            max_padding_width,
            prepad_padding,
            fill_value,
        )
    faces = []

    # Iterate over each face and pad accordingly
    for i in range(n_facedim):
        target_da = da_prepadded.isel({facedim: i})
        connection_single = connections[facedim][i]
        for axname in pad_axes:
            # get any connections relevant to the current axis, default to None.
            left_connection, right_connection = connection_single.get(
                axname, (None, None)
            )
            _, target_dim = grid.axes[axname]._get_position_name(target_da)

            for connection, is_right in [
                (left_connection, False),
                (right_connection, True),
            ]:
                if width > 0:
                    if connection:
                        # apply face connection logic #
                        source_face, source_axis, reverse = connection

                        # is the connection along the same axis or not
                        swap_axis = False
                        if axname != source_axis:
                            swap_axis = True

                        # choose the source for padding
                        source_da = da_prepadded.isel({facedim: source_face})
                        if isvector and swap_axis:
                            source_da = da_partner_prepadded.isel(
                                {facedim: source_face}
                            )

                        # Grid positions of the source along the connected axis
                        # (ortho) and, for a rotated seam, along the target's
                        # axis (tangential). Read them before any renaming below.
                        source_pos, _ = grid.axes[source_axis]._get_position_name(
                            source_da
                        )
                        if swap_axis:
                            tang_source_pos, _ = grid.axes[axname]._get_position_name(
                                source_da
                            )

                        if isvector and swap_axis:
                            # adjust the dimension naming (only ever needed when swapping variables)
                            source_da = _maybe_rename_grid_positions(
                                grid, source_da, target_da
                            )

                        _, source_dim = grid.axes[source_axis]._get_position_name(
                            source_da
                        )
                        target_pos, _ = grid.axes[axname]._get_position_name(target_da)

                        # Map each halo point to the source point at the same
                        # grid position (see ``_connected_source_indices``),
                        # instead of reversing array indices: a plain index
                        # reversal is one cell off for left/right staggered dims.
                        n_target = target_da.sizes[target_dim] - 2 * width
                        n_source = source_da.sizes[source_dim] - 2 * width
                        if is_right:
                            halo = np.arange(n_target, n_target + width)
                            target_slice_index = slice(0, -width)
                        else:
                            halo = np.arange(-width, 0)
                            target_slice_index = slice(width, None)
                        ortho_index = _connected_source_indices(
                            halo,
                            target_pos,
                            n_target,
                            source_pos,
                            n_source,
                            mode=("right" if is_right else "left")
                            + ("_reversed" if reverse else ""),
                        )
                        # only the source's interior is real data
                        ortho_valid = (ortho_index >= 0) & (ortho_index < n_source)
                        ortho_index = np.clip(ortho_index, 0, n_source - 1)
                        # Clipped indices repeat, so the slice's index coordinates
                        # can hold duplicates, which older xarray cannot align when
                        # masking. They are dropped below anyway; drop them first.
                        source_slice = source_da.isel({source_dim: ortho_index + width})
                        source_slice = source_slice.drop_vars(
                            list(source_slice.coords)
                        ).where(xr.DataArray(ortho_valid, dims=[source_dim]))

                        if swap_axis:
                            # Tangential dims: the target's along `source_axis`,
                            # the source's along `axname`. Their order flips on an
                            # unreversed rotated seam and is kept on a reversed one.
                            tang_target_pos, tang_target_dim = grid.axes[
                                source_axis
                            ]._get_position_name(target_da)
                            _, tang_source_dim = grid.axes[axname]._get_position_name(
                                source_da
                            )
                            n_tt = target_da.sizes[tang_target_dim] - 2 * width
                            n_ts = source_da.sizes[tang_source_dim] - 2 * width
                            tang_target = np.arange(-width, n_tt + width)
                            tang_index = _connected_source_indices(
                                tang_target,
                                tang_target_pos,
                                n_tt,
                                tang_source_pos,
                                n_ts,
                                mode="same" if reverse else "flip",
                            )
                            # Points along the shared edge must come from the
                            # source's interior; a point it does not store (the
                            # face corner) is NaN, never a pre-padding placeholder.
                            # Only the diagonal corner region beyond the target's
                            # own edge keeps the source's pre-padded values.
                            in_target = (tang_target >= 0) & (tang_target < n_tt)
                            in_source = (tang_index >= 0) & (tang_index < n_ts)
                            in_padded = (tang_index >= -width) & (
                                tang_index < n_ts + width
                            )
                            tang_valid = np.where(in_target, in_source, in_padded)
                            tang_index = np.clip(tang_index, -width, n_ts + width - 1)
                            source_slice = source_slice.isel(
                                {tang_source_dim: tang_index + width}
                            ).where(xr.DataArray(tang_valid, dims=[tang_source_dim]))

                        target_slice = target_da.isel({target_dim: target_slice_index})

                        # swap dimension names to target when axis is swapped
                        if swap_axis:
                            source_slice = _maybe_swap_dimension_names(
                                source_slice,
                                source_dim,
                                target_dim,
                            )

                        # Sign changes for vector components. A reversed seam
                        # flips the component normal to it; a rotated, unreversed
                        # seam flips the component tangential to it.
                        if isvector:
                            if reverse and vectoraxis == axname:
                                source_slice = -source_slice
                            if swap_axis and not reverse and vectoraxis != axname:
                                source_slice = -source_slice

                        source_slice = source_slice.squeeze()

                        # clean out everything on source_slice coordinates
                        source_slice = source_slice.drop_vars(
                            [co for co in source_slice.coords]
                        )

                        # The squeeze above drops the length-1 `target_dim` from the
                        # source slice. Restore it unconditionally so the concat below
                        # always sees matching dimensions. Previously this only happened
                        # when `target_dim` carried a coordinate variable; on a grid
                        # whose padded dims have no coordinates the slice stayed 1-D and
                        # `xr.concat(..., join="override")` silently transposed and
                        # clobbered the orthogonal connected edge -- and, because the
                        # axes are iterated in `set` (hash-seed) order, which edge ended
                        # up wrong varied from run to run.
                        if (
                            target_dim not in source_slice.dims
                        ):  # 1-element padding slice
                            source_slice = source_slice.expand_dims([target_dim])

                        # Emulate the way xarray.pad deals with dimension coordinates:
                        # blank them out (only relevant when the dim has a coordinate).
                        if target_dim in target_slice.coords:
                            source_slice = source_slice.assign_coords(
                                {
                                    target_dim: np.full_like(
                                        source_slice[target_dim].data,
                                        np.nan,
                                        dtype=float,  # Needed to properly convert int indicies to nan (super weird)
                                    )
                                }
                            )

                        # Match the source slice's dimension order to the target's.
                        # `expand_dims` prepends the restored `target_dim`, so without
                        # this the two operands can disagree on axis order and
                        # `xr.concat(..., join="override")` produces a transposed/
                        # clobbered result (order-dependent, hence hash-seed dependent).
                        source_slice = source_slice.transpose(*target_slice.dims)

                        # assemble the padded array
                        if is_right:
                            concat_list = [target_slice, source_slice]
                        else:
                            concat_list = [source_slice, target_slice]

                        target_da = xr.concat(
                            concat_list,
                            dim=target_dim,
                            coords="minimal",
                            compat="override",
                            join="override",
                        )
                        # TODO: Can we do this with an assignment in xarray? Maybe not important yet.
        faces.append(target_da)

    da_padded = xr.concat(faces, dim=facedim)

    # trim back to original shape
    def _trim_expanded_padding_width(da, grid, padding_width, padding_width_expanded):
        for axname in padding_width.keys():
            _, dim = grid.axes[axname]._get_position_name(da)
            start = padding_width_expanded[axname][0] - padding_width[axname][0]
            stop = padding_width_expanded[axname][1] - padding_width[axname][1]
            # if stop is zero we want to index the full end of the dimension
            if stop == 0:
                stop = None
            else:
                stop = -stop
            da = da.isel({dim: slice(start, stop)})
        return da

    return _trim_expanded_padding_width(
        da_padded, grid, padding_width, max_padding_width
    )


def _pad_periodic_outer_inner(
    da: xr.DataArray, dim: str, position: str, widths: Tuple[int, int], ax: str
) -> xr.DataArray:
    """Periodic padding for the ``outer`` and ``inner`` positions.

    ``xarray.pad(mode="wrap")`` assumes the period equals the dim length, which
    only holds for ``center``/``left``/``right``. An ``outer`` dim of N cells has
    N+1 points, the last duplicating the first (x = 0 and x = N are the same
    face), so the halo must wrap with period N and skip the duplicate. An
    ``inner`` dim has N-1 points and omits that face altogether, so a periodic
    halo would need a value that is not stored: raise instead.
    """
    if position == "inner":
        raise ValueError(
            f"Cannot pad axis {ax!r} periodically for data at the 'inner' "
            f"position (dim {dim!r}): inner omits the face at the periodic "
            f"boundary, so the halo is not stored. Use data at another "
            f"position, or a non-periodic padding."
        )
    n_cells = da.sizes[dim] - 1
    left, right = widths
    if max(left, right) > n_cells:
        raise ValueError(
            f"Periodic padding width {widths} along {dim!r} exceeds the "
            f"{n_cells} cells of the axis."
        )
    # x = -left..-1 is x = N-left..N-1; x = N+1..N+right is x = 1..right
    pieces = [
        da.isel({dim: slice(n_cells - left, n_cells)}),
        da,
        da.isel({dim: slice(1, 1 + right)}),
    ]
    # `pad` strips coordinates before padding; drop any that remain defensively
    # rather than concatenating a non-monotonic dimension coordinate.
    pieces = [piece.drop_vars(dim, errors="ignore") for piece in pieces]
    return xr.concat(pieces, dim=dim)


def _pad_basic(
    da: xr.DataArray,
    grid: Grid,
    padding_width: Dict[str, Tuple[int, int]],
    padding: Dict[str, str],
    fill_value: Dict[str, float],
):
    """Implement basic xarray/numpy padding methods"""

    da_padded = da.copy(deep=False)

    for ax, widths in padding_width.items():
        # Nothing to do for an axis with zero padding width on both sides. Skip
        # it before touching the boundary condition so that an axis with no
        # boundary specified (``None``) does not spuriously error (or, since
        # ``None`` is no longer a key of the pad-kwarg mapping, raise a bare
        # ``KeyError``) when no padding is actually requested along it.
        if all(w == 0 for w in widths):
            continue
        axis = grid.axes[ax]
        position, dim = axis._get_position_name(da)
        ax_padding = padding[ax]
        # A boundary condition is genuinely required whenever this edge is
        # actually padded (non-zero width). If none was specified (``None``)
        # we refuse to silently wrap (the old, surprising default) and instead
        # ask the user to make the boundary explicit. See GH #509, #604, #624.
        if ax_padding is None:
            raise ValueError(
                f"No boundary condition was specified for axis {ax!r}, but the "
                f"requested operation needs to pad it. Set a boundary condition, "
                f"e.g. ``padding='fill'`` (or 'extend'/'periodic'), on the Grid "
                f"(``Grid(..., padding=...)``) or pass ``padding=`` to the "
                f"grid method."
            )
        if ax_padding == "periodic" and position in ("outer", "inner"):
            da_padded = _pad_periodic_outer_inner(da_padded, dim, position, widths, ax)
            continue
        # translate padding and kwargs to xarray.pad syntax
        ax_padding = _XGCM_BOUNDARY_KWARG_TO_XARRAY_PAD_KWARG[ax_padding]
        if ax_padding == "constant":
            kwargs = dict(constant_values=fill_value[ax])
        else:
            kwargs = dict()
        da_padded = da_padded.pad({dim: widths}, ax_padding, **kwargs)
    return da_padded


def _fold_north_halo(
    da: xr.DataArray,
    grid: Grid,
    fold_axis: str,
    seam_axis: str,
    pivot: Dict[str, str],
    width: int,
    isvector: bool,
    pole: Optional[Dict[str, Optional[int]]] = None,
) -> xr.DataArray:
    """Build the northern (upper) halo for a single field across a north fold.

    ``fold_axis`` is the meridional (Y) axis whose north edge folds; ``seam_axis``
    is the zonal (X) axis it mirrors along. The halo rows are the interior rows
    just below the fold, mirrored along X about the pole; vector components
    additionally flip sign (the fold is a 180-degree pivot about the pole). See
    the module-level note on fold boundaries for the pivot/offset conventions.
    """
    fold_position, fold_dim = grid.axes[fold_axis]._get_position_name(da)
    seam_position, seam_dim = grid.axes[seam_axis]._get_position_name(da)

    # --- pick the source rows along the fold (Y) axis -----------------------
    # Reflect each halo row about the pole by its grid position, exactly as
    # the seam mirror below does along X. Rows are ordered north-to-further-south,
    # i.e. the correct order to concatenate above the interior.
    length = da.sizes[fold_dim]
    pole = pole or {"seam": None, "fold": None}
    try:
        src = _fold_source_indices(
            fold_position, pivot["fold"], length, width, pole["fold"]
        )
    except ValueError as err:
        raise ValueError(
            f"Cannot fold {fold_dim!r} on fold axis {fold_axis!r} "
            f"({pivot['fold']}-type pivot): {err}"
        ) from None
    # The fold can only mirror rows that exist below it. A wider request would
    # need rows south of the array, so fail loudly instead of clamping.
    if src.size and src[0] < 0:
        half_offset = _STAGGER_OFFSET[fold_position][0] / 2
        raise ValueError(
            f"Cannot fold {fold_dim!r} on fold axis {fold_axis!r}: its first "
            f"north-halo row (Y = {length + half_offset:g}) mirrors to Y = "
            f"{src[0] + half_offset:g}, below the first stored row. Check the "
            "fold's 'pole' location."
        )
    if src.size and src[-1] < 0:
        n_available = int(src[0]) + 1
        raise ValueError(
            f"North-fold halo width {width} requested on fold axis "
            f"{fold_axis!r} exceeds the {n_available} interior row(s) available "
            f"to mirror along {fold_dim!r} (grid length {length}, "
            f"{fold_position!r} position, {pivot['fold']!r}-type fold pivot). "
            "The fold can supply at most that many halo rows."
        )
    halo = da.isel({fold_dim: src})

    # --- mirror along the seam (X) axis about the pole ----------------------
    # gather each output column from its mirror partner (handles every position,
    # including outer/symmetric-memory grids).
    idx = _seam_partner_indices(
        seam_position, pivot["seam"], halo.sizes[seam_dim], pole["seam"]
    )
    if idx.max() >= halo.sizes[seam_dim]:
        # e.g. an `inner` seam position whose mirror about the pole lands on
        # the excluded periodic endpoint, so there is no mirror partner.
        k = int(np.argmax(idx >= halo.sizes[seam_dim]))
        two_offset = _STAGGER_OFFSET[seam_position][0]
        x_k = k + two_offset / 2
        n_cells = halo.sizes[seam_dim] - _STAGGER_OFFSET[seam_position][1]
        pole2 = pole["seam"]
        if pole2 is None:
            pole2 = 0 if pivot["seam"] == "edge" else 1
        x_pole = pole2 / 2
        raise NotImplementedError(
            f"Cannot fold the {seam_position!r} seam dimension {seam_dim!r}: its "
            f"column at X = {x_k:g} mirrors about the pole (X = {x_pole:g}) to "
            f"X = {(2 * x_pole - x_k) % n_cells:g}, which an {seam_position!r} "
            "field does not store. Use a center/left/right/outer seam position."
        )
    halo = halo.isel({seam_dim: idx})

    if isvector:
        # both horizontal components reverse sign across the fold
        halo = -halo

    return halo


def _pad_fold(
    da: Union[xr.DataArray, Dict[str, xr.DataArray]],
    grid: Grid,
    padding_width: Dict[str, Tuple[int, int]],
    padding: Dict[str, str],
    fill_value: Dict[str, float],
):
    """Pad a single-tile grid that has a north-fold boundary.

    The *north* (upper) edge of the fold (Y) axis is filled from the mirrored
    interior (`_fold_north_halo`); the south edge and every non-fold axis use the
    ordinary `_pad_basic` machinery.
    """
    if isinstance(da, dict):
        # A north fold is a 180-degree point reflection about the pole: both
        # horizontal components reverse sign but do *not* swap axes, so unlike a
        # 90-degree rotation (e.g. a cube-sphere edge) the fold needs no
        # `other_component` -- the lone component is sign-flipped in `_fold_north_halo`.
        isvector = True
        _, da = da.popitem()
    else:
        isvector = False

    fold_axes = [
        ax for ax in padding_width if ax in grid._folds and padding_width[ax][1] > 0
    ]

    # A tripolar grid has a single north fold. We do not support (and have no
    # use case for) padding more than one fold axis at once, so fail loudly
    # rather than guess a concatenation order.
    if len(fold_axes) > 1:
        raise NotImplementedError(
            "Padding more than one north-fold axis at once is not supported "
            f"(got fold axes {sorted(fold_axes)})."
        )

    # The fold (pivot, pole, south mode) is part of the grid's topology and is
    # fixed at construction; a different fold spec passed per call would be
    # silently ignored below, so refuse it.
    for ax in grid._folds:
        per_call = padding.get(ax)
        if isinstance(per_call, Mapping) and (
            _parse_fold_padding(per_call) != grid.axes[ax]._padding
        ):
            raise ValueError(
                f"A per-call fold padding {dict(per_call)!r} on axis {ax!r} differs "
                f"from the grid's fold {grid.axes[ax]._padding!r}. The fold pivot and "
                "pole can only be set when constructing the Grid."
            )

    # 1. Attach the northern fold halo (computed from the unpadded interior so
    #    the seam mirror sees the full periodic row).
    for fax in fold_axes:
        info = grid._folds[fax]
        pivot = _resolve_pivot(info["pivot"], fax, info["seam_axis"])
        pole = info["resolved_pole"]
        _, fold_dim = grid.axes[fax]._get_position_name(da)
        width = padding_width[fax][1]
        halo = _fold_north_halo(
            da, grid, fax, info["seam_axis"], pivot, width, isvector, pole
        )
        halo = halo.drop_vars([co for co in halo.coords])
        da = xr.concat(
            [da, halo],
            dim=fold_dim,
            coords="minimal",
            compat="override",
            join="override",
        )

    # 2. Basic-pad everything else: non-fold axes at full width, and the south
    #    edge of each fold axis with its `south` mode (north already folded).
    basic_width = {}
    basic_padding = {}
    for ax, widths in padding_width.items():
        if ax in grid._folds:
            # the north edge is folded (or not padded). The south edge takes an
            # explicit per-call padding if the user gave one, else the fold's
            # construction-time `south` mode. (A fold axis's default `padding`
            # entry is the fold-spec dict, which must never reach `_pad_basic`;
            # only a plain string is a genuine per-call override.)
            per_call = padding[ax]
            basic_width[ax] = (widths[0], 0)
            basic_padding[ax] = (
                per_call if isinstance(per_call, str) else grid._folds[ax]["south"]
            )
        else:
            basic_width[ax] = widths
            basic_padding[ax] = padding[ax]

    return _pad_basic(da, grid, basic_width, basic_padding, fill_value)


def pad(
    data: Union[xr.DataArray, Dict[str, xr.DataArray]],
    grid: Grid,
    padding_width: Optional[Dict[str, Tuple[int, int]]],
    padding: Optional[Union[str, Mapping[str, str]]] = None,
    fill_value: Optional[Union[float, Mapping[str, float]]] = None,
    other_component: Optional[Dict[str, xr.DataArray]] = None,
    **kwargs,
):
    """
    Pads the boundary of given arrays along given Axes, according to information in Axes.padding.
    Parameters
    ----------
    data :
        Array to pad according to padding and padding_width.
        If a dictionary is passed the input is assumed to be a vector component
        (with the directionof that component identified by the dict key, matching one of the grid axes)
    grid : xgcm.Grid
        Grid object specifiying the topology and default boundary conditions to use for padding.
    padding_width :
        The number of values used to pad the two sides of each array.
        Supplied in a mapping of the form {axis_name: (lower_width, upper_width)}.
    padding : {None, 'fill', 'extend', 'periodic', dict}, optional
        A flag indicating how to handle padding at exterior grid boundaries:

        * None:  Do not apply any boundary conditions. Raise an error if
            boundary conditions are required for the operation.
        * 'fill':  Set values outside the array boundary to fill_value
            (i.e. a Dirichlet boundary condition.)
        * 'extend': Set values outside the array to the nearest array
            value. (i.e. a limited form of Neumann boundary condition.)
        * 'periodic': Set values by wrapping around the array on the specified
            axes. (i.e. a periodic boundary condition.)
        Optionally a dict mapping axis name to seperate values for each axis
        can be passed.
    fill_value :
        The value to use in boundary conditions with `padding='fill'`.
        Optionally a dict mapping axis name to separate values for each axis
        can be passed. Default is 0.
    other_component :
        If passing a vector some padding operations require the orthogonal vector component for padding.
        This needs to be passed as a dictionary (with the direction of that component identified by the
        dict key, matching one of the grid axes)
    """

    # TODO - remove deprecation handling
    if "boundary" in kwargs:
        raise ValueError(
            "Argument 'boundary' has been renamed to 'padding'. "
            "Please use 'padding' instead."
        )

    # TODO - remove deprecation handling
    if "boundary_width" in kwargs:
        raise ValueError(
            "Argument 'boundary_width' has been renamed to 'padding_width'. "
            "Please use 'padding_width' instead."
        )

    # Always promote the padding/fill_value to a dict of form {ax: kwarg}.
    padding = grid._complete_user_kwargs_using_axis_defaults(padding, "padding")
    fill_value = grid._complete_user_kwargs_using_axis_defaults(
        fill_value, "fill_value"
    )

    # Exit without padding if all widths are zero
    if padding_width is None or all(
        width == (0, 0) for width in padding_width.values()
    ):
        # TODO: Think about case when padding is specified but padding_width is None or (0,0).
        # TODO: No padding would occur in that situation. Should we warn the user?
        return data

    # TODO: Refactor, if the max value is 0, complain.
    # Maybe move this check upstream, so that either none or 0 everywhere does not even call pad
    if padding_width is None:
        raise ValueError("Must provide the widths of the boundaries")

    # The problem of what values to pad coordinates with is hard to solve.
    # Instead of attempting that we will strip all coordinates (including dimension coordinates)
    # before dispatching to the utility pad functions.
    # This ensures that any output from this function is stripped.
    data = _strip_all_coords(data)

    # If any axis has connections we need to use the complex padding
    if grid._face_connections is not None:
        da_padded = _pad_face_connections(
            data,
            grid,
            padding_width,
            padding,
            fill_value,
            other_component=other_component,
        )
    elif getattr(grid, "_folds", None) and any(
        ax in grid._folds for ax in padding_width
    ):
        da_padded = _pad_fold(data, grid, padding_width, padding, fill_value)
    else:
        # A vector component is supplied as a {axis_name: DataArray} dict. Unlike the
        # face-connection path (which needs the axis to orient the component), basic
        # padding only operates on the array itself, so unpack the inner DataArray.
        if isinstance(data, dict):
            [data] = list(data.values())  # raises if more than one component
        da_padded = _pad_basic(data, grid, padding_width, padding, fill_value)  # type: ignore

    return da_padded
