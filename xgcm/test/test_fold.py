"""Tests for the bipolar north-fold padding.

The global grids these serve are *tripolar* (South Pole + two Arctic poles); the
north fold itself is *bipolar* -- its seam is the line joining the two northern
poles. A fold padding is requested as a per-axis ``padding`` value on the
(single tile) fold axis -- the meridional "Y" axis -- e.g.
``padding={"X": "periodic", "Y": {"fold": "corner"}}``. The northern edge of
the grid folds onto itself: the seam (zonal "X") axis is mirrored about the pole
and vector components reverse sign. See ``xgcm/padding.py`` for the pivot/offset
conventions.
"""

import numpy as np
import pytest
import xarray as xr

from xgcm import Grid
from xgcm.padding import _resolve_pivot, _seam_partner_indices, pad

Nx, Ny = 8, 5


def _make_ds():
    """Build a small dataset with one field per Arakawa staggering.

    The four fields ``c``/``u``/``v``/``q`` cover every combination of the seam
    (zonal "X") and fold (meridional "Y") axes being staggered at a cell center
    vs a cell edge, so a single fixture exercises all four fold sub-cases. Each
    field is filled with ``arange`` values so a mirrored halo is easy to predict.
    """
    ds = xr.Dataset(
        coords={
            "xh": np.arange(Nx),
            "xl": np.arange(Nx),
            "yh": np.arange(Ny),
            "yq": np.arange(Ny),
        }
    )

    def fld(dy, dx):
        """Return a 2-D field on dims ``(dy, dx)`` filled with ``arange`` values."""
        n = ds.sizes[dy] * ds.sizes[dx]
        return xr.DataArray(
            np.arange(n).reshape(ds.sizes[dy], ds.sizes[dx]).astype(float),
            dims=[dy, dx],
        )

    ds["c"] = fld("yh", "xh")  # tracer  (seam=center, fold=center)
    ds["u"] = fld("yh", "xl")  # u-point (seam=edge,   fold=center)
    ds["v"] = fld("yq", "xh")  # v-point (seam=center, fold=edge)
    ds["q"] = fld("yq", "xl")  # corner  (seam=edge,   fold=edge)
    return ds


def _grid(ds, pivot, ypos="right"):
    """Build a ``Grid`` with a periodic X seam and a north fold on Y at ``pivot``.

    ``pivot`` is passed straight through as the fold's per-axis padding value, so
    tests can vary the pivot alias (e.g. ``"corner"``, ``"U"``) or an explicit
    ``{axis: position}`` mapping without repeating the boilerplate coords.
    ``ypos`` is the Y position of the edge dim ``yq``: ``"right"`` (north faces,
    the MOM6/NEMO layout) by default, or ``"left"`` (south faces, the Oceananigans
    layout under a T or U pivot).
    """
    return Grid(
        ds,
        coords={
            "X": {"center": "xh", "left": "xl"},
            "Y": {"center": "yh", ypos: "yq"},
        },
        padding={"X": "periodic", "Y": {"fold": pivot}},
        autoparse_metadata=False,
    )


# ---------------------------------------------------------------------------
# Pivot parsing / aliases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "alias, seam, fold",
    [
        ("center", "center", "center"),
        ("T", "center", "center"),
        ("corner", "edge", "edge"),
        ("F", "edge", "edge"),
        ("U", "edge", "center"),
        ("V", "center", "edge"),
    ],
)
def test_pivot_aliases(alias, seam, fold):
    """Each pivot alias resolves to the expected seam/fold cell-position roles.

    Covers the descriptive names (``center``/``corner``) and the Arakawa point
    labels (``T``/``F``/``U``/``V``), asserting the seam and fold axes land on
    ``center`` (cell center) or ``edge`` (cell face) as documented.
    """
    roles = _resolve_pivot(alias, fold_axis="Y", seam_axis="X")
    assert roles == {"seam": seam, "fold": fold}


def test_explicit_pivot_pair_and_left_right_equivalence():
    """An explicit ``{axis: position}`` pivot resolves by role, and left==right.

    Verifies the alternative to a named alias: giving each axis a concrete
    position. It also pins down that ``left`` and ``right`` name the same edge
    sublattice, so they must yield an identical pivot.
    """
    # explicit {axis: position} mapping resolves by role ...
    assert _resolve_pivot({"X": "right", "Y": "center"}, "Y", "X") == {
        "seam": "edge",
        "fold": "center",
    }
    # ... and left vs right name the same (edge) sublattice -> identical pivot
    left = _resolve_pivot({"X": "left", "Y": "left"}, "Y", "X")
    right = _resolve_pivot({"X": "right", "Y": "right"}, "Y", "X")
    assert left == right == {"seam": "edge", "fold": "edge"}


# ---------------------------------------------------------------------------
# Grid-level validation
# ---------------------------------------------------------------------------
def test_fold_requires_periodic_seam():
    """A fold with no periodic companion axis to serve as the seam must raise.

    The fold mirror wraps around the pole along the seam, which only makes sense
    if the seam axis is periodic; here X is ``"fill"``, so construction fails.
    """
    ds = _make_ds()
    with pytest.raises(ValueError, match="periodic seam axis"):
        Grid(
            ds,
            coords={"X": {"center": "xh"}, "Y": {"center": "yh"}},
            padding={"X": "fill", "Y": {"fold": "corner"}},
            autoparse_metadata=False,
        )


def test_fold_seam_axis_inferred():
    """The seam axis is inferred from the sole periodic axis when unspecified.

    With only X periodic, the fold on Y should record ``seam_axis == "X"``
    without the user naming it explicitly.
    """
    ds = _make_ds()
    grid = _grid(ds, "corner")
    assert grid._folds["Y"]["seam_axis"] == "X"


def test_fold_seam_ignores_unspecified_vertical():
    """Seam inference ignores axes that are merely unspecified (not periodic).

    Adds a Z axis with no padding declared; because only an explicitly periodic
    axis is a seam candidate, X remains the unambiguous seam and Z is excluded.
    """
    # A vertical axis left unspecified takes ``padding=None`` (no boundary) and
    # must NOT be mistaken for the seam: only an *explicitly* periodic axis (X)
    # is a candidate. The grid must construct and infer X as the seam.
    ds = _make_ds()
    ds = ds.assign_coords(zh=np.arange(3))
    grid = Grid(
        ds,
        coords={
            "X": {"center": "xh", "left": "xl"},
            "Y": {"center": "yh", "left": "yq"},
            "Z": {"center": "zh"},  # padding unspecified -> None (no boundary)
        },
        padding={"X": "periodic", "Y": {"fold": "corner"}},
        autoparse_metadata=False,
    )
    assert grid._folds["Y"]["seam_axis"] == "X"
    # the unspecified vertical is not periodic, hence not a seam candidate
    assert "Z" not in grid._explicitly_periodic_axes


def test_fold_seam_ambiguous_when_two_explicit_periodic():
    """Two explicitly periodic non-fold axes make the seam ambiguous -> raise.

    When both X and Z are periodic, the fold cannot decide which is its seam, so
    construction must fail rather than pick one silently.
    """
    # two *explicitly* periodic non-fold axes is genuinely ambiguous -> raise.
    ds = _make_ds()
    ds = ds.assign_coords(zh=np.arange(3))
    with pytest.raises(ValueError, match="ambiguous"):
        Grid(
            ds,
            coords={
                "X": {"center": "xh", "left": "xl"},
                "Y": {"center": "yh", "left": "yq"},
                "Z": {"center": "zh"},
            },
            padding={"X": "periodic", "Z": "periodic", "Y": {"fold": "corner"}},
            autoparse_metadata=False,
        )


def test_bad_pivot_raises():
    """An unrecognized pivot alias raises a clear ``Unknown fold pivot`` error."""
    ds = _make_ds()
    with pytest.raises(ValueError, match="Unknown fold pivot"):
        _grid(ds, "banana")


def test_explicit_pivot_invalid_position_raises():
    """A bad position in an explicit pivot mapping raises ``Invalid position``.

    Guards against silently coercing an unknown position (a typo like ``centre``
    or nonsense like ``banana``) into an edge pivot, which would produce a wrong
    halo instead of an error.
    """
    # An invalid position in an explicit {axis: position} mapping must raise,
    # not be silently coerced to an edge pivot (which would give a wrong halo).
    ds = _make_ds()
    with pytest.raises(ValueError, match="Invalid position"):
        _grid(ds, {"X": "centre", "Y": "center"})  # British spelling typo
    with pytest.raises(ValueError, match="Invalid position"):
        _grid(ds, {"X": "banana"})


def test_fold_rejects_face_connections():
    """Declaring both a fold and ``face_connections`` fails at construction.

    The two padding mechanisms are mutually exclusive; the error must surface
    immediately (``NotImplementedError``) rather than cryptically during ``pad``.
    """
    # the fold and face-connection padding paths are mutually exclusive; declaring
    # both must fail clearly at construction, not cryptically at pad time.
    ds = xr.Dataset(
        coords={
            "face": [0, 1],
            "xh": np.arange(Nx),
            "xl": np.arange(Nx),
            "yh": np.arange(Ny),
            "yq": np.arange(Ny),
        }
    )
    fc = {
        "face": {0: {"X": (None, (1, "X", False))}, 1: {"X": ((0, "X", False), None)}}
    }
    with pytest.raises(NotImplementedError, match="face_connections"):
        Grid(
            ds,
            coords={
                "X": {"center": "xh", "left": "xl"},
                "Y": {"center": "yh", "left": "yq"},
            },
            padding={"X": "periodic", "Y": {"fold": "corner"}},
            face_connections=fc,
            autoparse_metadata=False,
        )


@pytest.mark.parametrize("pivot", ["center", "V"])
def test_inner_seam_position_center_pivot_raises(pivot):
    """An ``inner`` seam position under a center-type pivot raises at pad time.

    The ``inner`` staggering has no mirror partner about a cell-center pole, so a
    center/``V`` pivot must give a clear ``NotImplementedError`` instead of an
    opaque ``IndexError``.
    """
    # an `inner` seam position has no mirror partner about a cell-center pole, so a
    # center-type pivot must raise a clear error rather than an opaque IndexError.
    ds = xr.Dataset(
        coords={
            "xh": np.arange(Nx),
            "xi": np.arange(Nx - 1),
            "yh": np.arange(Ny),
            "yq": np.arange(Ny),
        }
    )
    ds["f"] = (("yq", "xi"), np.zeros((Ny, Nx - 1)))
    grid = Grid(
        ds,
        coords={
            "X": {"center": "xh", "inner": "xi"},
            "Y": {"center": "yh", "right": "yq"},
        },
        padding={"X": "periodic", "Y": {"fold": pivot}},
        autoparse_metadata=False,
    )
    with pytest.raises(NotImplementedError, match="does not store"):
        pad(ds.f, grid, padding_width={"Y": (0, 1)})


# ---------------------------------------------------------------------------
# Per-position halo (explicit expected, MOM6/NEMO north-face layout)
# ---------------------------------------------------------------------------
def test_corner_pivot_all_positions():
    """Corner (F-point) pivot produces the expected halo for all four positions.

    With ``seam=edge, fold=edge`` the mirror combines a reverse with a roll of 1
    on edge-staggered seam dims and skips the redundant top row on edge-staggered
    fold dims (``right``, the MOM6/NEMO north-face layout, whose top row lies on
    the fold). Each of ``c``/``u``/``v``/``q`` is checked against an explicit
    expected halo, including the vector sign flip.
    """
    ds = _make_ds()
    grid = _grid(ds, "corner")  # seam=edge, fold=edge

    # scalar c: seam=center -> no roll; fold=center, pivot fold=edge -> no skip
    out = pad(ds.c, grid, padding_width={"Y": (0, 1)})
    np.testing.assert_allclose(out.isel(yh=-1).values, ds.c.isel(yh=-1).values[::-1])

    # u (vector): seam=edge -> reverse+roll(1); fold=center skip 0; sign flip
    out = pad(
        {"X": ds.u}, grid, padding_width={"Y": (0, 1)}, other_component={"Y": ds.v}
    )
    np.testing.assert_allclose(
        out.isel(yh=-1).values, -np.roll(ds.u.isel(yh=-1).values[::-1], 1)
    )

    # v (vector): seam=center -> no roll; fold=edge skip 1; sign flip
    out = pad(
        {"Y": ds.v}, grid, padding_width={"Y": (0, 1)}, other_component={"X": ds.u}
    )
    np.testing.assert_allclose(out.isel(yq=-1).values, -ds.v.isel(yq=-2).values[::-1])

    # q (scalar corner): seam=edge roll(1); fold=edge skip 1
    out = pad(ds.q, grid, padding_width={"Y": (0, 1)})
    np.testing.assert_allclose(
        out.isel(yq=-1).values, np.roll(ds.q.isel(yq=-2).values[::-1], 1)
    )


def test_u_pivot_redundant_row():
    """U-point pivot skips the duplicated seam row only for center-fold fields.

    Under a ``fold=center`` pivot, a center-fold field (``c``) shares its top row
    with the pole and must skip it (sources ``yh=-2``), whereas an edge-fold field
    (``v``) does not coincide with the pole and sources its own top row.
    """
    ds = _make_ds()
    grid = _grid(ds, "U", ypos="left")  # seam=edge, fold=center; Oceananigans layout

    # tracer fold=center == pivot fold -> skip the duplicated top row
    out = pad(ds.c, grid, padding_width={"Y": (0, 1)})
    np.testing.assert_allclose(out.isel(yh=-1).values, ds.c.isel(yh=-2).values[::-1])
    # v fold=edge != pivot fold -> no skip (sources the top row)
    out = pad(ds.v, grid, padding_width={"Y": (0, 1)})
    np.testing.assert_allclose(out.isel(yq=-1).values, ds.v.isel(yq=-1).values[::-1])


def test_t_pivot_right_and_outer_match_nemo():
    """T-pivot ``right``/``outer`` Y fields reproduce NEMO's north-fold rows.

    NEMO stores V and F on the north face of each T cell (xgcm ``right``). On a
    T-point pivot its ``lbc_nfd`` fills the halo row ``jpj`` from row ``jpj-3``
    (and the row above the pivot, ``jpj-1``, from ``jpj-2``). In xgcm's 0-based
    indexing that is: the first halo row of a ``right`` field reads stored row
    ``Ny-3``. An ``outer`` field (symmetric-memory layout, one extra row at
    the bottom) reads the same physical row, index ``Ny-2``.
    """
    ds = xr.Dataset(
        coords={
            "xh": np.arange(Nx),
            "yh": np.arange(Ny),
            "yr": np.arange(Ny),
            "yq": np.arange(Ny + 1),
        }
    )
    ds["vr"] = (("yr", "xh"), np.arange(Ny * Nx).reshape(Ny, Nx).astype(float))
    ds["vq"] = (("yq", "xh"), np.arange((Ny + 1) * Nx).reshape(Ny + 1, Nx) * 1.0)
    for ypos, name, dim in [("right", "vr", "yr"), ("outer", "vq", "yq")]:
        grid = Grid(
            ds,
            coords={"X": {"center": "xh"}, "Y": {"center": "yh", ypos: dim}},
            padding={"X": "periodic", "Y": {"fold": "T"}},
            autoparse_metadata=False,
        )
        out = pad(ds[name], grid, padding_width={"Y": (0, 1)}).isel({dim: -1})
        # T pivot: seam=center -> mirror x about a cell center (reverse + roll)
        src = ds[name].isel({dim: -3}).values
        np.testing.assert_allclose(out.values, np.roll(src[::-1], 1))


# ---------------------------------------------------------------------------
# Model oracles: the halos the models' own fold kernels write
# ---------------------------------------------------------------------------
def _model_grid(xpos, ypos, ny, pivot, pole=None):
    """A dataset with one random field ``f`` at (xpos, ypos) and its grid."""
    rng = np.random.default_rng(0)
    lx = Nx + (1 if xpos == "outer" else 0)
    ly = ny + {"center": 0, "left": 0, "right": 0, "outer": 1}[ypos]
    ds = xr.Dataset(
        coords={"xh": np.arange(Nx), "yh": np.arange(ny), "xf": np.arange(lx)}
    )
    xdim = "xh" if xpos == "center" else "xf"
    ydim = "yh" if ypos == "center" else "yf"
    ds = ds.assign_coords({ydim: np.arange(ly)})
    ds["f"] = ((ydim, xdim), rng.standard_normal((ly, lx)))
    grid = Grid(
        ds,
        coords={
            "X": {"center": "xh", xpos: xdim},
            "Y": {"center": "yh", ypos: ydim},
        },
        padding={"X": "periodic", "Y": {"fold": pivot, "pole": pole or {}}},
        autoparse_metadata=False,
    )
    return ds.f, grid


def _oceananigans_halo(a, loc, pivot, nhalo):
    """North halo written by Oceananigans' zipper kernels (F/U/T pivots).

    Transcribed from ``fill_halo_regions_fpivotzipper.jl`` and
    ``fill_halo_regions_upivotzipper.jl`` (1-based ``A[i, j]``). Face-in-y has
    ``Ny + 1`` rows under ``FaceFolded`` (F pivot) and ``Ny`` under
    ``CenterFolded`` (U and T pivots). ``TPivot`` shifts the U-pivot column
    mirror by ``pivot_shift = -1``.
    """
    ly, nx = a.shape
    ny = ly - 1 if (pivot == "F" and loc[1] == "F") else ly

    def A(i, j):
        return a[j - 1, (i - 1) % nx]

    out = np.empty((nhalo, nx))
    for i in range(1, nx + 1):
        for j in range(1, nhalo + 1):
            if pivot == "F":
                ip = nx + 1 - i if loc[0] == "C" else (nx - i + 2 - 1) % nx + 1
                out[j - 1, i - 1] = A(ip, ny + 1 - j)
            else:  # UPivot (shift s = 0) and TPivot (s = -1)
                sh = -1 if pivot == "T" else 0
                ip = (nx - i + (1 if loc[0] == "C" else 2) + sh - 1) % nx + 1
                out[j - 1, i - 1] = A(ip, ny - j if loc[1] == "C" else ny - j + 1)
    return out


@pytest.mark.parametrize("pivot", ["F", "U", "T"])
@pytest.mark.parametrize("loc", [("C", "C"), ("F", "C"), ("C", "F"), ("F", "F")])
def test_fold_matches_oceananigans_kernels(pivot, loc):
    """xgcm's fold halo equals the halo Oceananigans writes for the same field.

    Oceananigans stores Face-in-x on west faces (``left``) and Face-in-y on south
    faces: ``Ny + 1`` of them (``outer``) when the fold is on a face row (F
    pivot), ``Ny`` (``left``) when it is on a center row (U and T pivots). Its
    ``TPivot`` poles sit at ``x = -1/2`` (one cell west of NEMO's), which needs
    an explicit ``pole``.
    """
    pole = {"X": -0.5} if pivot == "T" else None
    xpos = "center" if loc[0] == "C" else "left"
    if loc[1] == "C":
        ypos = "center"
    else:
        ypos = "outer" if pivot == "F" else "left"
    f, grid = _model_grid(xpos, ypos, Ny, pivot, pole)
    nhalo = 2
    out = pad(f, grid, padding_width={"Y": (0, nhalo)}).values[-nhalo:]
    np.testing.assert_array_equal(out, _oceananigans_halo(f.values, loc, pivot, nhalo))


def _nemo_halo(a, nat, pivot):
    """Halo row ``jpj`` written by NEMO 4.0 ``lbc_nfd`` (single-process branch).

    ``a`` is the field with NEMO's halo row and its two cyclic halo columns
    trimmed (rows ``1..jpj-1``, columns ``2..jpiglo-1``), as it must be for xgcm.
    """
    ly, nx = a.shape
    jpiglo, jpj = nx + 2, ly + 1

    def A(ji, jj):  # 1-based NEMO indices, cyclic halo columns
        return a[jj - 1, (ji - 2) % nx]

    out = np.empty(nx)
    for ji in range(2, jpiglo):
        if pivot == "T":  # npolj = 3, 4
            ijt, iju = jpiglo - ji + 2, jpiglo - ji + 1
            src = {"T": (ijt, jpj - 2), "U": (iju, jpj - 2)}
            src.update({"V": (ijt, jpj - 3), "F": (iju, jpj - 3)})
        else:  # npolj = 5, 6
            ijt, iju = jpiglo - ji + 1, jpiglo - ji
            src = {"T": (ijt, jpj - 1), "U": (iju, jpj - 1)}
            src.update({"V": (ijt, jpj - 2), "F": (iju, jpj - 2)})
        out[ji - 2] = A(*src[nat])
    return out


@pytest.mark.parametrize("pivot", ["T", "F"])
@pytest.mark.parametrize("nat", ["T", "U", "V", "F"])
def test_fold_matches_nemo_lbc_nfd(pivot, nat):
    """xgcm's fold halo equals the halo row NEMO's ``lbc_nfd`` writes.

    NEMO stores U on east faces and V on north faces (xgcm ``right``).
    """
    xpos = "right" if nat in ("U", "F") else "center"
    ypos = "right" if nat in ("V", "F") else "center"
    f, grid = _model_grid(xpos, ypos, Ny, pivot)
    out = pad(f, grid, padding_width={"Y": (0, 1)}).values[-1]
    np.testing.assert_array_equal(out, _nemo_halo(f.values, nat, pivot))


def test_default_t_pole_differs_from_oceananigans():
    """Without ``pole``, the ``T`` alias uses NEMO's pole and not Oceananigans'.

    Both put the pole on a cell center; they differ by one cell, so every mirror
    pair differs. This is why the pole location is a separate setting.
    """
    f, grid = _model_grid("center", "center", Ny, "T")
    out = pad(f, grid, padding_width={"Y": (0, 1)}).values[-1:]
    assert not np.array_equal(out, _oceananigans_halo(f.values, ("C", "C"), "T", 1))


def test_fold_nemo_untrimmed_halo_row_with_explicit_pole():
    """A NEMO T-pivot field that keeps its halo row ``jpj`` folds about ``N - 1.5``.

    With the halo row kept (``N = Ny + 1`` stored rows), the pivot T row is the
    second from the top, at ``Y = N - 1.5 = Ny - 0.5``, so the default pole (top
    row) is wrong; an explicit ``pole`` fixes it, and the halo
    the fold appends equals what ``lbc_nfd`` would write one row further up.
    """
    rng = np.random.default_rng(3)
    trimmed = rng.standard_normal((Ny, Nx))
    halo_row = _nemo_halo(trimmed, "T", "T")
    kept = np.vstack([trimmed, halo_row[None, :]])  # NEMO's own file layout
    ds = xr.Dataset(coords={"xh": np.arange(Nx), "yh": np.arange(Ny + 1)})
    ds["t"] = (("yh", "xh"), kept)
    grid = Grid(
        ds,
        coords={"X": {"center": "xh"}, "Y": {"center": "yh"}},
        padding={"X": "periodic", "Y": {"fold": "T", "pole": {"Y": Ny - 0.5}}},
        autoparse_metadata=False,
    )
    out = pad(ds.t, grid, padding_width={"Y": (0, 2)}).values
    # first appended row mirrors trimmed row Ny-3, second mirrors Ny-4
    seam = _seam_partner_indices("center", "center", Nx)
    np.testing.assert_array_equal(out[-2], trimmed[Ny - 3][seam])
    np.testing.assert_array_equal(out[-1], trimmed[Ny - 4][seam])


@pytest.mark.parametrize("shift", [1, 3, 5])
@pytest.mark.parametrize("xpos", ["center", "left", "right", "outer"])
def test_fold_rolled_grid_with_explicit_pole(shift, xpos):
    """Rolling the seam axis by ``shift`` cells moves the pole by ``shift``.

    Padding a rolled field with ``pole={"X": x_p + shift}`` must give the rolled
    halo of the unrolled field.
    """
    f, grid = _model_grid(xpos, "right", Ny, "F")
    ref = pad(f, grid, padding_width={"Y": (0, 2)}).values[-2:]
    vals = f.values
    if xpos == "outer":  # drop the duplicated periodic endpoint before rolling
        rolled = np.roll(vals[:, :-1], shift, axis=1)
        rolled = np.concatenate([rolled, rolled[:, :1]], axis=1)
        ref = np.roll(ref[:, :-1], shift, axis=1)
        ref = np.concatenate([ref, ref[:, :1]], axis=1)
    else:
        rolled = np.roll(vals, shift, axis=1)
        ref = np.roll(ref, shift, axis=1)
    f2, grid2 = _model_grid(xpos, "right", Ny, "F", pole={"X": shift})
    f2 = f2.copy(data=rolled)
    out = pad(f2, grid2, padding_width={"Y": (0, 2)}).values[-2:]
    np.testing.assert_array_equal(out, ref)


@pytest.mark.parametrize(
    "pivot, pole, match",
    [
        ("T", {"X": 1}, "lies on a cell edge"),
        ("F", {"X": 0.5}, "lies on a cell center"),
        ("F", {"Y": Ny - 0.5}, "lies on a cell center"),
        ("T", {"Z": 0.5}, "neither the fold axis"),
        ("T", {"X": 0.25}, "half-integer"),
        ("T", {"X": "0.5"}, "half-integer"),
        ("T", [0.5], "mapping"),
    ],
)
def test_fold_bad_pole_raises(pivot, pole, match):
    """A pole off its pivot's sublattice, on an unknown axis, or malformed raises
    at ``Grid`` construction."""
    with pytest.raises(ValueError, match=match):
        _model_grid("center", "center", Ny, pivot, pole)


def test_fold_pole_below_stored_rows_raises():
    """A pole so far south that the first halo row mirrors below row 0 raises
    with a message about the pole, not about the halo width."""
    f, grid = _model_grid("center", "center", Ny, "T", pole={"Y": 0.5})
    with pytest.raises(ValueError, match="below the first stored row"):
        pad(f, grid, padding_width={"Y": (0, 1)})


def test_fold_inner_seam_with_explicit_edge_pole_raises():
    """An ``inner`` seam field whose mirror lands on its missing endpoint raises,
    with the geometry in the message (also for an explicit edge-type pole)."""
    ds = xr.Dataset(
        coords={"xh": np.arange(Nx), "xi": np.arange(Nx - 1), "yh": np.arange(Ny)}
    )
    ds["f"] = (("yh", "xi"), np.zeros((Ny, Nx - 1)))
    grid = Grid(
        ds,
        coords={"X": {"center": "xh", "inner": "xi"}, "Y": {"center": "yh"}},
        padding={"X": "periodic", "Y": {"fold": "F", "pole": {"X": -3}}},
        autoparse_metadata=False,
    )
    with pytest.raises(NotImplementedError, match="mirrors about the pole"):
        pad(ds.f, grid, padding_width={"Y": (0, 1)})


def test_fold_per_call_fold_spec_must_match_grid():
    """A per-call fold spec that differs from the grid's raises instead of being
    silently ignored; the grid's own spec is accepted."""
    f, grid = _model_grid("center", "center", Ny, "T")
    with pytest.raises(ValueError, match="only be set when constructing"):
        pad(
            f,
            grid,
            padding_width={"Y": (0, 1)},
            padding={"Y": {"fold": "T", "pole": {"X": -0.5}}},
        )
    out = pad(f, grid, padding_width={"Y": (0, 1)}, padding={"Y": {"fold": "T"}})
    ref = pad(f, grid, padding_width={"Y": (0, 1)})
    np.testing.assert_array_equal(out.values, ref.values)


def test_fold_pole_overflow_raises_valueerror():
    """A pole too large for a float fails validation with a ValueError."""
    with pytest.raises(ValueError, match="half-integer"):
        _model_grid("center", "center", Ny, "F", pole={"X": 10**400})


_POLE_SHIFTS = {"X": [-3, 0, 5, Nx + 2], "Y": [0, -1, -2]}


@pytest.mark.parametrize("pivot", ["center", "corner", "U", "V"])
@pytest.mark.parametrize("ypos", ["center", "left", "right", "outer", "inner"])
@pytest.mark.parametrize("xpos", ["center", "left", "right", "outer", "inner"])
def test_fold_explicit_poles_match_mirrored_geometry(pivot, ypos, xpos):
    """With explicit poles anywhere on the pivot's sublattice -- negative, past
    ``Nx``, or rows below the top -- every halo row equals ``F`` sampled at the
    point reflected about the pole, and padding raises exactly when that point
    is not stored."""
    roles = _resolve_pivot(pivot, "Y", "X")
    xdim = "xh" if xpos == "center" else "xp"
    ydim = "yh" if ypos == "center" else "yp"
    x = np.arange(Nx + _POS_LENGTH[xpos]) + _POS_OFFSET[xpos]
    y = np.arange(Ny + _POS_LENGTH[ypos]) + _POS_OFFSET[ypos]

    def F(x, y):
        return np.sin(2 * np.pi * x / Nx) + 0.3 * np.cos(6 * np.pi * x / Nx) + 0.1 * y

    width = 2
    for dx in _POLE_SHIFTS["X"]:
        for dy in _POLE_SHIFTS["Y"]:
            x_pole = (0.0 if roles["seam"] == "edge" else 0.5) + dx
            y_pole = (Ny if roles["fold"] == "edge" else Ny - 0.5) + dy
            ds = xr.Dataset(
                coords={
                    "xh": np.arange(Nx),
                    "yh": np.arange(Ny),
                    xdim: np.arange(x.size),
                    ydim: np.arange(y.size),
                }
            )
            ds["f"] = ((ydim, xdim), F(x[None, :], y[:, None]))
            grid = Grid(
                ds,
                coords={
                    "X": {"center": "xh", xpos: xdim},
                    "Y": {"center": "yh", ypos: ydim},
                },
                padding={
                    "X": "periodic",
                    "Y": {"fold": pivot, "pole": {"X": x_pole, "Y": y_pole}},
                },
                autoparse_metadata=False,
            )
            y_halo = y[-1] + 1 + np.arange(width)
            x_src = (2 * x_pole - x) % Nx
            y_src = 2 * y_pole - y_halo
            stored_x = np.isin(np.round(x_src, 6), np.round(x % Nx, 6)).all()
            stored_y = np.isin(y_src, y).all()
            if not (stored_x and stored_y):
                with pytest.raises((ValueError, NotImplementedError)):
                    pad(ds.f, grid, padding_width={"Y": (0, width)})
                continue
            halo = pad(ds.f, grid, padding_width={"Y": (0, width)}).isel(
                {ydim: slice(-width, None)}
            )
            expected = F(x_src[None, :], y_src[:, None])
            np.testing.assert_allclose(halo.values, expected, atol=1e-12)


def test_fold_pole_above_stored_rows_raises():
    """A pole above the top stored row leaves the first halo row without a
    stored partner, so padding raises."""
    f, grid = _model_grid("center", "center", Ny, "T", pole={"Y": Ny + 0.5})
    with pytest.raises(ValueError, match="which is not stored"):
        pad(f, grid, padding_width={"Y": (0, 1)})


# ---------------------------------------------------------------------------
# Independent geometric consistency: tracer (center) and u (edge) must mirror
# about the SAME physical pole line. We sample a generic field of physical x and
# check the fold halo equals that field evaluated at the mirrored location.
# ---------------------------------------------------------------------------
def test_center_and_edge_mirror_same_pole():
    """Center- and edge-staggered seam fields mirror about the same pole line.

    Rather than assert index gymnastics, this samples a smooth physical profile
    ``F(x)`` at cell centers (``i+0.5``) and cell edges (``i``) and checks each
    field's fold halo equals ``F`` evaluated at the reflected physical location
    ``-x mod Nx``. Agreement proves both staggerings fold about one shared pole.
    """
    ds = xr.Dataset(
        coords={"xh": np.arange(Nx), "xl": np.arange(Nx), "yh": np.arange(Ny)}
    )
    # physical seam coordinate: center i at i+0.5, left(edge) i at i
    F = lambda x: np.sin(2 * np.pi * x / Nx) + 0.3 * np.cos(6 * np.pi * x / Nx)
    xc = np.arange(Nx) + 0.5
    xe = np.arange(Nx).astype(float)
    # constant in y, so the top row carries the F profile
    ds["c"] = (("yh", "xh"), np.tile(F(xc), (Ny, 1)))
    ds["u"] = (("yh", "xl"), np.tile(F(xe), (Ny, 1)))
    grid = Grid(
        ds,
        coords={"X": {"center": "xh", "left": "xl"}, "Y": {"center": "yh"}},
        padding={"X": "periodic", "Y": {"fold": "corner"}},
        autoparse_metadata=False,
    )
    # corner pivot -> pole at x=0 -> mirror(x) = -x (periodic on [0, Nx))
    halo_c = pad(ds.c, grid, padding_width={"Y": (0, 1)}).isel(yh=-1).values
    halo_u = pad(ds.u, grid, padding_width={"Y": (0, 1)}).isel(yh=-1).values
    np.testing.assert_allclose(halo_c, F((-xc) % Nx), atol=1e-12)
    np.testing.assert_allclose(halo_u, F((-xe) % Nx), atol=1e-12)


# Physical coordinate of index k at each position (cell i spans [i, i+1]).
_POS_OFFSET = {"center": 0.5, "left": 0.0, "right": 1.0, "outer": 0.0, "inner": 1.0}
_POS_LENGTH = {"center": 0, "left": 0, "right": 0, "outer": 1, "inner": -1}


@pytest.mark.parametrize("pivot", ["center", "corner", "U", "V"])
@pytest.mark.parametrize("ypos", ["center", "left", "right", "outer", "inner"])
@pytest.mark.parametrize("xpos", ["center", "left", "right", "outer", "inner"])
def test_fold_halo_matches_mirrored_geometry(pivot, ypos, xpos):
    """Every halo row equals a smooth field sampled at the pole-mirrored point.

    This is the 2-D, every-position analogue of
    ``test_center_and_edge_mirror_same_pole``: a field ``F(x, y)`` is sampled at
    each position's physical coordinates, and each folded halo row must equal
    ``F`` at the point reflected about the pole -- ``x -> 2*x_p - x (mod Nx)``,
    ``y -> 2*y_p - y`` with ``y_p = Ny`` (edge pivot) or ``Ny - 1/2`` (center
    pivot). It checks the geometry rather than re-deriving expected indices.

    ``left``/``inner`` Y positions under an edge pivot store no row on the fold
    line, so their first halo row has no stored partner and padding must raise.
    """
    if xpos == "inner" and pivot in ("center", "V"):
        pytest.skip("inner seam position has no partner under a center seam pivot")
    roles = _resolve_pivot(pivot, "Y", "X")
    xdim = "xh" if xpos == "center" else "xp"
    ydim = "yh" if ypos == "center" else "yp"
    x = np.arange(Nx + _POS_LENGTH[xpos]) + _POS_OFFSET[xpos]
    y = np.arange(Ny + _POS_LENGTH[ypos]) + _POS_OFFSET[ypos]
    ds = xr.Dataset(
        coords={
            "xh": np.arange(Nx),
            "yh": np.arange(Ny),
            xdim: np.arange(x.size),
            ydim: np.arange(y.size),
        }
    )

    def F(x, y):
        # periodic in x, monotonic in y, so a wrong row or column cannot match
        return (
            np.sin(2 * np.pi * x / Nx)
            + 0.3 * np.cos(6 * np.pi * x / Nx)
            + 0.1 * y
            + 0.01 * y**2
        )

    ds["f"] = ((ydim, xdim), F(x[None, :], y[:, None]))
    grid = Grid(
        ds,
        coords={
            "X": {"center": "xh", xpos: xdim},
            "Y": {"center": "yh", ypos: ydim},
        },
        padding={"X": "periodic", "Y": {"fold": pivot}},
        autoparse_metadata=False,
    )

    x_pole = 0.0 if roles["seam"] == "edge" else 0.5
    y_pole = Ny if roles["fold"] == "edge" else Ny - 0.5

    width = 2
    if roles["fold"] == "edge" and ypos in ("left", "inner"):
        with pytest.raises(ValueError, match="which is not stored"):
            pad(ds.f, grid, padding_width={"Y": (0, width)})
        return
    halo = pad(ds.f, grid, padding_width={"Y": (0, width)}).isel(
        {ydim: slice(-width, None)}
    )
    y_halo = y[-1] + 1 + np.arange(width)
    expected = F(((2 * x_pole - x) % Nx)[None, :], (2 * y_pole - y_halo)[:, None])
    np.testing.assert_allclose(halo.values, expected, atol=1e-12)


def test_outer_symmetric_memory():
    """Fold mirrors ``outer`` (length N+1) dims correctly despite the dup endpoint.

    MOM6 "symmetric" memory stores cell-edge dims at the ``outer`` position, which
    duplicates the periodic endpoint. Using a smooth ``F(x, y)`` this checks the
    ``v`` and ``q`` fold halos still land on the pole-mirrored physical locations.
    """
    # MOM6 "symmetric" memory uses the `outer` position (length N+1) for the
    # cell-edge dims xq/yq. Fold must mirror those about the pole correctly
    # despite the duplicated periodic endpoint.
    ds = xr.Dataset(
        coords={
            "xh": np.arange(Nx),
            "xq": np.arange(Nx + 1),
            "yh": np.arange(Ny),
            "yq": np.arange(Ny + 1),
        }
    )
    # corner pivot -> X pole at x=0 (mirror -x mod Nx), Y pole at top edge y=Ny
    F = lambda x, y: np.sin(2 * np.pi * x / Nx) + 0.5 * y
    xq, yq = np.arange(Nx + 1), np.arange(Ny + 1)
    ds["q"] = (("yq", "xq"), F(xq[None, :], yq[:, None]))  # both outer
    ds["v"] = (("yq", "xh"), F((np.arange(Nx) + 0.5)[None, :], yq[:, None]))
    grid = Grid(
        ds,
        coords={
            "X": {"center": "xh", "outer": "xq"},
            "Y": {"center": "yh", "outer": "yq"},
        },
        padding={"X": "periodic", "Y": {"fold": "corner"}},
        autoparse_metadata=False,
    )
    xc = np.arange(Nx) + 0.5
    halo_v = pad(ds.v, grid, padding_width={"Y": (0, 1)}).isel(yq=-1).values
    np.testing.assert_allclose(halo_v, F((-xc) % Nx, Ny - 1), atol=1e-12)
    halo_q = pad(ds.q, grid, padding_width={"Y": (0, 1)}).isel(yq=-1).values
    np.testing.assert_allclose(
        halo_q, np.array([F((-j) % Nx, Ny - 1) for j in range(Nx + 1)]), atol=1e-12
    )


# ---------------------------------------------------------------------------
# Vector sign: scalar does not flip, vector does
# ---------------------------------------------------------------------------
def test_vector_flips_scalar_does_not():
    """The same array folds with a sign flip as a vector but not as a scalar.

    Padding ``v`` once as a plain scalar and once as the Y component of a vector
    must differ only by the 180-degree sign reversal the fold applies to vectors.
    """
    ds = _make_ds()
    grid = _grid(ds, "corner")
    # same array, once as scalar, once as a vector component
    scal = pad(ds.v, grid, padding_width={"Y": (0, 1)}).isel(yq=-1).values
    vec = (
        pad({"Y": ds.v}, grid, padding_width={"Y": (0, 1)}, other_component={"X": ds.u})
        .isel(yq=-1)
        .values
    )
    np.testing.assert_allclose(vec, -scal)


# ---------------------------------------------------------------------------
# End-to-end operators + dask
# ---------------------------------------------------------------------------
def test_diff_across_seam_runs():
    """A ``diff`` that pads the north edge runs and yields finite results.

    A smoke test: a center->right diff in Y forces a fold pad, so this confirms
    the operator wires through the fold path end-to-end with the expected output
    dims and no NaNs/infs.
    """
    ds = _make_ds()
    grid = _grid(ds, "corner")
    # center->right diff pads the north edge -> exercises the fold
    d = grid.diff(ds.u, "Y")  # u lives on yh -> shifts to yq (right), pads north
    assert d.dims == ("yq", "xl")
    assert np.isfinite(d.values).all()


def test_interp_diff_across_seam_known_answer():
    """`interp` and `diff` across the north fold must equal the same operation on
    a hand-folded (pure-numpy) halo -- a known-answer check that the *operators*,
    not just `pad`, are correct across the seam.

    A shift that pads the north edge (center->right, or left->center) makes the
    top output row straddle the last stored row and the folded halo row. We build
    that halo by hand (never calling ``pad``) for several pivot/position
    combinations and finite-difference/average against it. The cases span the
    distinct fold branches: seam=center (mirror is a reverse, plus a roll under a
    center pole), seam=edge (mirror is a roll -- the case a reverse-only test
    would miss), a halo that skips the top row (it lies on the pole) vs one that
    does not, and scalar vs vector.
    """
    ds = _make_ds()
    c, u, v = ds.c.values, ds.u.values, ds.v.values

    def straddle(field, halo):
        """Return the hand-built interp and diff of ``field`` against ``halo``.

        Appends ``halo`` as the extra top row and computes the average and the
        difference straddling each adjacent row pair -- the reference answer a
        north-padding Y operator must reproduce.
        """
        fp = np.vstack([field, halo[None, :]])  # append halo as the top row
        return 0.5 * (fp[:-1] + fp[1:]), fp[1:] - fp[:-1]

    # corner pivot, c (center -> right): pole on the top cell edge, so the halo
    # sources the top row itself; seam=center about an edge pole -> plain reverse
    grid = _grid(ds, "corner")
    exp_i, exp_d = straddle(c, c[-1][::-1])
    np.testing.assert_allclose(grid.interp(ds.c, "Y").values, exp_i)
    np.testing.assert_allclose(grid.diff(ds.c, "Y").values, exp_d)

    # corner pivot, u as a vector (center -> right): seam=EDGE, so the mirror is
    # a roll (k -> -k mod Nx), plus the 180deg sign flip
    halo_u = -np.roll(u[-1][::-1], 1)
    exp_i, exp_d = straddle(u, halo_u)
    oc = {"Y": ds.v}
    np.testing.assert_allclose(
        grid.interp({"X": ds.u}, "Y", other_component=oc).values, exp_i
    )
    np.testing.assert_allclose(
        grid.diff({"X": ds.u}, "Y", other_component=oc).values, exp_d
    )

    # T pivot, c (center -> right): the top row lies on the pole, so the halo
    # skips it (sources yh=-2); seam=center about a center pole -> reverse + roll
    gridT = _grid(ds, "T")
    exp_i, exp_d = straddle(c, np.roll(c[-2][::-1], 1))
    np.testing.assert_allclose(gridT.interp(ds.c, "Y").values, exp_i)
    np.testing.assert_allclose(gridT.diff(ds.c, "Y").values, exp_d)

    # U pivot, v on south faces (left -> center, the Oceananigans layout): the
    # pole is half a row above the top stored face, so the halo sources yq=-1
    gridU = _grid(ds, "U", ypos="left")
    exp_i, exp_d = straddle(v, v[-1][::-1])
    np.testing.assert_allclose(gridU.interp(ds.v, "Y").values, exp_i)
    np.testing.assert_allclose(gridU.diff(ds.v, "Y").values, exp_d)


def test_fold_south_edge_respects_per_call_padding():
    """A per-call ``padding`` overrides the south edge while the north still folds.

    The north fold is topological and fixed, but the south is an ordinary
    boundary. Padding both edges shows a per-call ``"extend"`` overrides the
    construction-time south mode, the north halo stays the folded mirror, and the
    default south (no override) remains ``"fill"`` zeros.
    """
    # the north always folds (topology), but the south edge is an ordinary
    # boundary: a per-call `padding` must override the construction-time `south`
    # mode (default "fill"), while the north halo stays the folded mirror.
    ds = _make_ds()
    grid = _grid(ds, "corner")  # default south mode is "fill"
    # pad both edges so we can check south (override) and north (fold) at once
    out = pad(
        ds.c,
        grid,
        padding_width={"Y": (1, 1)},
        padding={"Y": "extend"},
    )
    # south edge: per-call "extend" -> repeats the southern interior row
    np.testing.assert_allclose(out.isel(yh=0).values, ds.c.isel(yh=0).values)
    # north edge: still the folded mirror, unaffected by the per-call boundary
    np.testing.assert_allclose(out.isel(yh=-1).values, ds.c.isel(yh=-1).values[::-1])
    # default (no override) south stays "fill" (zeros), confirming the override
    # above actually changed something
    default = pad(ds.c, grid, padding_width={"Y": (1, 0)})
    np.testing.assert_allclose(default.isel(yh=0).values, 0.0)


def test_multi_row_halo():
    """A multi-row north halo mirrors consecutive interior rows top-down.

    Requesting two halo rows for a center field must source the last two interior
    rows in order (``yh=-1`` then ``yh=-2``), each reversed about the pole.
    """
    ds = _make_ds()
    grid = _grid(ds, "corner")  # center field: skip 0, no roll
    out = pad(ds.c, grid, padding_width={"Y": (0, 2)})
    # consecutive halo rows source consecutive interior rows from the top down
    np.testing.assert_allclose(out.isel(yh=-2).values, ds.c.isel(yh=-1).values[::-1])
    np.testing.assert_allclose(out.isel(yh=-1).values, ds.c.isel(yh=-2).values[::-1])


def test_north_halo_wider_than_interior_raises():
    """Requesting more north halo rows than interior rows raises clearly.

    The fold can mirror at most ``Ny`` interior rows: exactly ``Ny`` still works,
    but ``Ny+1`` must raise an error naming the axis, request, and max available
    rather than silently clamping ``isel`` and returning a too-short array.
    """
    # the fold mirrors interior rows, so it can supply at most as many halo rows
    # as there are interior rows. Requesting more must fail loudly rather than
    # silently clamp `isel` and return a too-short array.
    ds = _make_ds()
    grid = _grid(ds, "corner")  # center field: skip 0 -> Ny interior rows
    # in-range widths still work (boundary, exactly Ny)
    out = pad(ds.c, grid, padding_width={"Y": (0, Ny)})
    assert out.sizes["yh"] == 2 * Ny
    # one row too many -> clear error naming axis, request, and max available
    with pytest.raises(ValueError, match="exceeds the .* interior row"):
        pad(ds.c, grid, padding_width={"Y": (0, Ny + 1)})


def test_fold_with_simultaneous_seam_padding():
    """Padding the seam and folding the north in one call compose correctly.

    When X and Y are padded together, the folded north row must itself be wrapped
    periodically along the seam, so its halo equals the mirrored row bracketed by
    its periodic neighbors.
    """
    ds = _make_ds()
    grid = _grid(ds, "corner")
    out = pad(ds.c, grid, padding_width={"X": (1, 1), "Y": (0, 1)})
    assert out.shape == (Ny + 1, Nx + 2)
    # the folded north row is itself wrapped periodically along the seam axis
    base = ds.c.isel(yh=-1).values[::-1]
    expected = np.concatenate([[base[-1]], base, [base[0]]])
    np.testing.assert_allclose(out.isel(yh=-1).values, expected)


@pytest.mark.parametrize(
    "chunks", [{"xh": Nx, "xl": Nx}, {"xh": 3, "xl": 3}, {"yh": 2, "yq": 2}]
)
def test_fold_dask_matches_numpy(chunks):
    """The fold pad on dask-backed data stays lazy and matches the numpy result.

    Runs the same corner fold on eager and chunked datasets (including chunks that
    split the seam axis or the fold axis) and asserts the output is a dask
    collection whose computed values equal the numpy reference.
    """
    import dask

    ds = _make_ds()
    grid_np = _grid(ds, "corner")
    dsc = ds.chunk(chunks)
    grid_da = _grid(dsc, "corner")
    for name in ["c", "v"]:
        expected = pad(ds[name], grid_np, padding_width={"Y": (0, 2)})
        out = pad(dsc[name], grid_da, padding_width={"Y": (0, 2)})
        assert dask.is_dask_collection(out.data)
        np.testing.assert_allclose(out.compute().values, expected.values)


def test_outer_symmetric_memory_seam_and_fold_padded_together():
    """Padding the periodic seam and the north fold together on MOM6 symmetric
    (``outer``) memory: every halo point equals the reference field at the
    grid position it represents (folded about the pole, then wrapped with period
    ``Nx``, skipping the duplicated endpoint)."""
    ds = xr.Dataset(
        coords={
            "xh": np.arange(Nx),
            "xq": np.arange(Nx + 1),
            "yh": np.arange(Ny),
            "yq": np.arange(Ny + 1),
        }
    )
    # corner pivot: pole at x = 0 (mirror x -> -x) on the top edge y = Ny
    F = lambda x, y: (
        np.sin(2 * np.pi * x / Nx) + 0.3 * np.cos(4 * np.pi * x / Nx) + 0.5 * y
    )
    xq, yq = np.arange(Nx + 1), np.arange(Ny + 1)
    ds["q"] = (("yq", "xq"), F(xq[None, :], yq[:, None]))
    grid = Grid(
        ds,
        coords={
            "X": {"center": "xh", "outer": "xq"},
            "Y": {"center": "yh", "outer": "yq"},
        },
        padding={"X": "periodic", "Y": {"fold": "corner"}},
        autoparse_metadata=False,
    )
    out = pad(ds.q, grid, padding_width={"X": (2, 3), "Y": (0, 2)}).values
    x = np.arange(-2, Nx + 1 + 3)
    y = np.arange(Ny + 1 + 2)
    # a halo row above the fold at y = Ny + k sits at the mirror of y = Ny - k
    y_phys = np.where(y > Ny, 2 * Ny - y, y)
    x_phys = np.where(y[:, None] > Ny, -x[None, :], x[None, :])
    np.testing.assert_allclose(out, F(x_phys, y_phys[:, None] + 0 * x_phys), atol=1e-12)
