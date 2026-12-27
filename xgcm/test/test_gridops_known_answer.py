"""Known-answer tests for the built-in 1D grid operators.

``diff``, ``interp``, ``min`` and ``max`` are checked for every pair of grid
positions they support, every padding mode, and both horizontal axes, against an
oracle that shares none of the operators' index arithmetic: each field samples a smooth
function ``F`` at its own grid positions (index plus the position's offset, in
cell units; no coordinate values are used), and the result at an output point
``x`` must equal the operator applied to the input's values at ``x - 1/2`` and
``x + 1/2`` (looked up by grid position, with the padding rule applied
outside the domain).

These replace the per-position known-answer tests that lived in
``test_axis.py`` before the Axis computation methods were removed (GH #557).
"""

import numpy as np
import pytest
import xarray as xr

from xgcm import Grid

N = 7
# grid positions (in cell units) of each position's points on an axis of N cells
POINTS = {
    "center": np.arange(N) + 0.5,
    "left": np.arange(N) * 1.0,
    "right": np.arange(1, N + 1) * 1.0,
    "outer": np.arange(N + 1) * 1.0,
    "inner": np.arange(1, N) * 1.0,
}
# every (from, to) pair with built-in diff and interp ufuncs (the diff-only
# left -> inner is not covered)
PAIRS = [
    ("center", "left"),
    ("left", "center"),
    ("center", "right"),
    ("right", "center"),
    ("center", "outer"),
    ("outer", "center"),
    ("center", "inner"),
    ("inner", "center"),
]
OPS = {
    "diff": lambda a, b: b - a,
    "interp": lambda a, b: 0.5 * (a + b),
    "min": np.minimum,
    "max": np.maximum,
}
FILL_VALUE = 1.75


def F(x):
    # smooth, periodic on [0, N), and not symmetric about any grid point
    return np.sin(2 * np.pi * x / N) + 0.3 * np.cos(4 * np.pi * x / N + 0.4)


def G(y):
    # varies along the axis that is not being operated on
    return 1.0 + 0.1 * y


def _value_at(x, pos, padding, y):
    """Input field (at position ``pos`` along the axis) at location ``x``, for
    every ``y`` across it, with the padding rule applied outside the domain."""
    xs = POINTS[pos]
    hit = np.isclose(xs, x)
    if hit.any():
        return F(xs[hit][0]) * G(y)
    if padding == "periodic":
        hit = np.isclose(xs % N, x % N)
        assert hit.any(), "periodic location not stored"
        return F(xs[hit][0]) * G(y)
    if padding == "fill":
        return np.full_like(y, FILL_VALUE)
    if padding == "extend":
        return F(xs[0] if x < xs[0] else xs[-1]) * G(y)
    raise ValueError(padding)


def _grid_2d():
    coords = {}
    ds_coords = {}
    for ax in ("X", "Y"):
        coords[ax] = {}
        for pos, x in POINTS.items():
            dim = f"{ax.lower()}_{pos}"
            ds_coords[dim] = x
            coords[ax][pos] = dim
    ds = xr.Dataset(coords=ds_coords)
    return ds, Grid(ds, coords=coords, autoparse_metadata=False)


@pytest.mark.parametrize("axis", ["X", "Y"])
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("source, target", PAIRS)
@pytest.mark.parametrize("padding", ["periodic", "fill", "extend"])
def test_1d_gridop_known_answer(axis, op, source, target, padding):
    ds, grid = _grid_2d()
    other = "Y" if axis == "X" else "X"
    along, across = f"{axis.lower()}_{source}", f"{other.lower()}_center"
    x_in, y = POINTS[source], POINTS["center"]
    # the factor G varying across the other axis checks nothing is mixed up
    da = xr.DataArray(F(x_in)[:, None] * G(y)[None, :], dims=[along, across])
    if padding == "periodic" and source == "inner":
        # `inner` omits the periodic boundary face, so its periodic halo is not
        # stored and padding it raises (#807). center -> inner needs no halo and
        # is checked below like any other pair.
        with pytest.raises(ValueError, match="inner"):
            getattr(grid, op)(da, axis, to=target, padding=padding)
        return

    result = getattr(grid, op)(
        da, axis, to=target, padding=padding, fill_value=FILL_VALUE
    )

    x_out = POINTS[target]
    expected = np.array(
        [
            OPS[op](
                _value_at(x - 0.5, source, padding, y),
                _value_at(x + 0.5, source, padding, y),
            )
            for x in x_out
        ]
    )
    assert result.dims == (f"{axis.lower()}_{target}", across)
    np.testing.assert_allclose(result.values, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("chunk", [None, -1, 2])
@pytest.mark.parametrize(
    "dtype, values, padding, expected, expected_dtype",
    [
        (
            "uint8",
            [240, 200, 241, 201],
            "periodic",
            [220.5, 220, 220.5, 221],
            "float64",
        ),
        ("int16", [30000] * 4, "extend", [30000] * 4, "float64"),
        ("int16", [-3, 0, 1, 4], "fill", [-1.5, -1.5, 0.5, 2.5], "float64"),
        ("int64", [2**62 + 1, -(2**62)] * 2, "periodic", [0.5] * 4, "float64"),
        ("float32", [0, 1, 2, 3], "periodic", [1.5, 0.5, 1.5, 2.5], "float32"),
        (
            "complex64",
            [2j, 2, 2j, 4],
            "extend",
            [2j, 1 + 1j, 1 + 1j, 2 + 1j],
            "complex64",
        ),
    ],
)
def test_interp_dtypes(chunk, dtype, values, padding, expected, expected_dtype):
    ds = xr.Dataset(coords={"xc": np.arange(4) + 0.5, "xl": np.arange(4)})
    grid = Grid(
        ds, coords={"X": {"center": "xc", "left": "xl"}}, autoparse_metadata=False
    )
    data = xr.DataArray(np.array(values, dtype=dtype), dims="xc")
    if chunk is not None:
        data = data.chunk({"xc": chunk})

    result = grid.interp(data, "X", to="left", padding=padding)

    assert result.chunks == data.chunks
    assert result.dtype == expected_dtype
    computed = result.compute()
    assert computed.dtype == expected_dtype
    xr.testing.assert_equal(computed, xr.DataArray(expected, coords=[ds.xl]))
