"""Geometric checks of face-connection halos.

Two faces of ``N x N`` cells are glued along one edge. Grid positions are in
cell units (index plus the position's offset); no coordinate values are used.
Face 0's local positions are the global ones; face 1's are an affine map
``A @ (x, y) + b`` of them, with ``A`` a rotation or reflection chosen to match
each kind of connection. Every field is sampled from a smooth reference field
of global position at its own grid points (vector components projected onto
each face's local axes). A correct halo must then equal that same field
evaluated at the halo point's global position -- an oracle that does not depend
on how the padding is implemented.

Points the source face does not store (e.g. the shared edge of a right-to-right
connection for a left-staggered field, or the face corner at the end of a
rotated seam) must come back as NaN -- never as a value from a neighbouring
point, nor as the fill/extend placeholder of the source's own boundary.
"""

import numpy as np
import pytest
import xarray as xr

from xgcm import Grid
from xgcm.padding import pad

N = 5


def S(X, Y):
    return np.sin(0.3 * X) * np.cos(0.25 * Y) + 0.1 * X + 0.07 * Y


def U(X, Y):
    return np.sin(0.5 * X) + 0.3 * Y + 0.05 * X * Y


def V(X, Y):
    return np.cos(0.4 * Y) - 0.2 * X + 0.03 * X * X


# connection dict, face-1 map A (2x2) and offset b: (X, Y) = A @ (x1, y1) + b
CASES = {
    "right_left": (
        {0: {"X": (None, (1, "X", False))}, 1: {"X": ((0, "X", False), None)}},
        [[1, 0], [0, 1]],
        [N, 0],
    ),
    "right_right_reversed": (
        {0: {"X": (None, (1, "X", True))}, 1: {"X": (None, (0, "X", True))}},
        [[-1, 0], [0, 1]],
        [2 * N, 0],
    ),
    "left_left_reversed": (
        {0: {"X": ((1, "X", True), None)}, 1: {"X": ((0, "X", True), None)}},
        [[-1, 0], [0, 1]],
        [0, 0],
    ),
    "x_to_y": (
        {0: {"X": (None, (1, "Y", False))}, 1: {"Y": ((0, "X", False), None)}},
        [[0, 1], [-1, 0]],
        [N, N],
    ),
    "y_to_x": (
        {0: {"Y": (None, (1, "X", False))}, 1: {"X": ((0, "Y", False), None)}},
        [[0, -1], [1, 0]],
        [N, N],
    ),
    "x_to_y_reversed": (
        {0: {"X": (None, (1, "Y", True))}, 1: {"Y": (None, (0, "X", True))}},
        [[0, -1], [1, 0]],
        [2 * N, 0],
    ),
}

_C = np.arange(N) + 0.5
_E = np.arange(N) * 1.0
# grid point coordinates (xs, ys) and dims of each staggered field
POS = {"c": (_C, _C), "u": (_E, _C), "v": (_C, _E), "q": (_E, _E)}
DIMS = {
    "c": ("face", "y", "x"),
    "u": ("face", "y", "xl"),
    "v": ("face", "yl", "x"),
    "q": ("face", "yl", "xl"),
}


def _sample(kind, face, A, b, xs, ys):
    """Field ``kind`` at local points (xs, ys) of ``face``, in that face's frame."""
    M, o = (np.eye(2), np.zeros(2)) if face == 0 else (np.asarray(A), np.asarray(b))
    y2, x2 = np.meshgrid(ys, xs, indexing="ij")
    X = M[0, 0] * x2 + M[0, 1] * y2 + o[0]
    Y = M[1, 0] * x2 + M[1, 1] * y2 + o[1]
    if kind in ("c", "q"):
        return S(X, Y)
    # project the global vector onto the face's local axes (M is orthogonal)
    local = np.tensordot(M.T, np.stack([U(X, Y), V(X, Y)]), 1)
    return local[0] if kind == "u" else local[1]


def _setup(case, padding="fill", fill_value=np.nan):
    fc, A, b = CASES[case]
    ds = xr.Dataset(
        coords={
            "face": [0, 1],
            "x": np.arange(N),
            "xl": np.arange(N),
            "y": np.arange(N),
            "yl": np.arange(N),
        }
    )
    for k, (xs, ys) in POS.items():
        ds[k] = (DIMS[k], np.stack([_sample(k, f, A, b, xs, ys) for f in (0, 1)]))
    grid = Grid(
        ds,
        coords={"X": {"center": "x", "left": "xl"}, "Y": {"center": "y", "left": "yl"}},
        face_connections={"face": fc},
        padding=padding,
        fill_value=fill_value,
        autoparse_metadata=False,
    )
    return ds, grid, fc, A, b


def _pad(ds, grid, kind, padding_width):
    if kind in ("c", "q"):
        return pad(ds[kind], grid, padding_width=padding_width)
    if kind == "u":
        return pad(
            {"X": ds.u}, grid, padding_width=padding_width, other_component={"Y": ds.v}
        )
    return pad(
        {"Y": ds.v}, grid, padding_width=padding_width, other_component={"X": ds.u}
    )


def _connected_edges(fc):
    for face, links in fc.items():
        for axis, (left, right) in links.items():
            if left is not None:
                yield face, axis, "left"
            if right is not None:
                yield face, axis, "right"


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("kind", ["c", "u", "v", "q"])
@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize(
    "padding, fill_value", [("fill", np.nan), ("fill", 0.0), ("extend", None)]
)
def test_halo_matches_reference_field(case, kind, width, padding, fill_value):
    # A non-NaN fill or `extend` on the unconnected edges must not leak into
    # the connected halo (where a stored value is missing it must be NaN).
    ds, grid, fc, A, b = _setup(case, padding, fill_value)
    xs, ys = POS[kind]
    for face, axis, side in _connected_edges(fc):
        pw = {axis: (width, 0) if side == "left" else (0, width)}
        out = _pad(ds, grid, kind, pw).isel(face=face).values
        steps = np.arange(1, width + 1)
        if axis == "X":
            hx = xs[0] - steps[::-1] if side == "left" else xs[-1] + steps
            got = out[:, :width] if side == "left" else out[:, -width:]
            expected = _sample(kind, face, A, b, hx, ys)
        else:
            hy = ys[0] - steps[::-1] if side == "left" else ys[-1] + steps
            got = out[:width, :] if side == "left" else out[-width:, :]
            expected = _sample(kind, face, A, b, xs, hy)
        stored = ~np.isnan(got)
        np.testing.assert_allclose(got[stored], expected[stored], rtol=1e-12)
        # at most one halo line (the unstored shared edge) plus the face-corner
        # point of each further line may be missing
        assert (~stored).sum() <= N + width, (case, kind, face, axis, side)


@pytest.mark.parametrize(
    "case, kind, n_missing",
    [
        # right-to-right: the shared edge is a *right* face of both, which a
        # left-staggered field does not store -- the whole first halo line
        ("right_right_reversed", "u", N),
        ("right_right_reversed", "q", N),
        # rotated seam: the tangential point on the far end of the edge is the
        # face corner, which the source face does not store
        ("x_to_y", "v", 1),
        ("x_to_y", "q", 1),
        # stored everywhere
        ("left_left_reversed", "u", 0),
        ("right_left", "q", 0),
        ("x_to_y", "u", 0),
        ("x_to_y", "c", 0),
    ],
)
def test_unstored_points_are_nan(case, kind, n_missing):
    ds, grid, fc, _, _ = _setup(case, fill_value=0.0)
    face, axis, side = next(iter(_connected_edges(fc)))
    pw = {axis: (1, 0) if side == "left" else (0, 1)}
    out = _pad(ds, grid, kind, pw).isel(face=face).values
    halo = out[:, :1] if (axis, side) == ("X", "left") else out[:, -1:]
    assert int(np.isnan(halo).sum()) == n_missing


def test_corner_diff_across_rotated_seam():
    """``grid.diff`` of a corner field across a rotated seam uses the right halo,
    and is NaN (not a fill-value artefact) where it needs the face corner."""
    ds, grid, *_ = _setup("x_to_y", fill_value=0.0)
    result = grid.diff(ds.q, "X").isel(face=0).values  # left -> center, pads right
    xc, ye = POS["v"]
    expected = _sample("q", 0, None, None, xc + 0.5, ye) - _sample(
        "q", 0, None, None, xc - 0.5, ye
    )
    # row 0 needs the face-corner point, which face 1 does not store
    np.testing.assert_allclose(result[1:], expected[1:], rtol=1e-12)
    assert np.isnan(result[0, -1])


def test_staggered_scalar_across_rotated_seam_raises():
    """A u-point field padded as a scalar across a rotated seam would need face
    1's v points; that is ill-defined and must raise, not return wrong values."""
    ds, grid, *_ = _setup("x_to_y")
    with pytest.raises(ValueError, match="half a cell away"):
        pad(ds.u, grid, padding_width={"X": (0, 1)})


@pytest.mark.parametrize("case", ["x_to_y", "right_right_reversed"])
def test_dask_matches_numpy(case):
    ds, grid, *_ = _setup(case, fill_value=0.0)
    pw = {"X": (2, 2), "Y": (1, 1)}
    expected = pad({"X": ds.u}, grid, padding_width=pw, other_component={"Y": ds.v})
    dsc = ds.chunk({"face": 1})
    _, grid_c, *_ = _setup(case, fill_value=0.0)
    result = pad({"X": dsc.u}, grid_c, padding_width=pw, other_component={"Y": dsc.v})
    assert result.chunks is not None
    xr.testing.assert_allclose(result.compute(), expected)
