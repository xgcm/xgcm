# TODO: Swap this out for some of our fixtures?
import numpy as np
import pytest
import xarray as xr

from xgcm import Grid
from xgcm.padding import _maybe_swap_dimension_names, _strip_all_coords, pad
from xgcm.test.datasets import datasets_grid_metric
from xgcm.test.test_faceconnections import ds as ds_faces  # noqa: F401


@pytest.mark.parametrize(
    "padding_width",
    [
        {"X": (1, 1)},
        {"Y": (0, 1)},
        {"X": (0, 1), "Y": (2, 0)},
    ],
)
class TestPadding:
    @pytest.mark.parametrize("fill_value", [np.nan, 0, 1.5])
    def test_padding_fill(self, padding_width, fill_value):
        ds, coords, _ = datasets_grid_metric("C")
        grid = Grid(ds, coords=coords, autoparse_metadata=False)
        data = ds.tracer

        # iterate over all axes
        expected = data.copy(deep=True)
        for ax, widths in padding_width.items():
            dim = grid._get_dims_from_axis(data, ax)[
                0
            ]  # ? not entirely sure why this is a list
            expected = expected.pad(
                {dim: widths}, "constant", constant_values=fill_value
            )

        # we intentionally strip all coords from padded arrays
        expected = _strip_all_coords(expected)

        result = pad(
            data,
            grid,
            padding="fill",
            padding_width=padding_width,
            fill_value=fill_value,
            other_component=None,
        )
        xr.testing.assert_allclose(expected, result)

    def test_padding_extend(self, padding_width):
        ds, coords, _ = datasets_grid_metric("C")
        grid = Grid(ds, coords=coords, autoparse_metadata=False)
        data = ds.tracer

        # iterate over all axes
        expected = data.copy(deep=True)
        for ax, widths in padding_width.items():
            dim = grid._get_dims_from_axis(data, ax)[
                0
            ]  # ? not entirely sure why this is a list
            expected = expected.pad({dim: widths}, "edge")

        # we intentionally strip all coords from padded arrays
        expected = _strip_all_coords(expected)

        result = pad(
            data,
            grid,
            padding="extend",
            padding_width=padding_width,
            fill_value=None,
            other_component=None,
        )
        xr.testing.assert_allclose(expected, result)

    def test_padding_periodic(self, padding_width):
        ds, coords, _ = datasets_grid_metric("C")
        grid = Grid(ds, coords=coords, autoparse_metadata=False)
        data = ds.tracer

        # iterate over all axes
        expected = data.copy(deep=True)
        for ax, widths in padding_width.items():
            dim = grid._get_dims_from_axis(data, ax)[
                0
            ]  # ? not entirely sure why this is a list
            expected = expected.pad({dim: widths}, "wrap")

        # we intentionally strip all coords from padded arrays
        expected = _strip_all_coords(expected)

        result = pad(
            data,
            grid,
            padding="periodic",
            padding_width=padding_width,
            fill_value=None,
            other_component=None,
        )
        xr.testing.assert_allclose(expected, result)

    def test_padding_mixed(self, padding_width):
        ds, coords, _ = datasets_grid_metric("C")
        grid = Grid(ds, coords=coords, autoparse_metadata=False)
        data = ds.tracer

        axis_padding_mapping = {"X": "periodic", "Y": "extend"}
        method_mapping = {
            "periodic": "wrap",
            "extend": "edge",
        }

        # iterate over all axes
        expected = data.copy(deep=True)
        for ax, widths in padding_width.items():
            dim = grid._get_dims_from_axis(data, ax)[
                0
            ]  # ? not entirely sure why this is a list
            expected = expected.pad(
                {dim: widths}, method_mapping[axis_padding_mapping[ax]]
            )

        # we intentionally strip all coords from padded arrays
        expected = _strip_all_coords(expected)

        result = pad(
            data,
            grid,
            padding=axis_padding_mapping,
            padding_width=padding_width,
            fill_value=None,
            other_component=None,
        )
        xr.testing.assert_allclose(expected, result)


def test_padding_zero_width_no_boundary_axis():
    # Regression test: when one axis has non-zero padding width and another axis
    # is requested with zero width but has no boundary condition (``padding=None``,
    # the new default), padding must not error. Previously ``None`` mapped to
    # 'wrap' and the zero-width pad was a harmless no-op; after that mapping was
    # removed the zero-width axis hit a bare ``KeyError(None)`` in ``_pad_basic``.
    # It must instead skip the un-padded axis and only pad the non-zero one.
    ds, coords, _ = datasets_grid_metric("C")
    # X gets an explicit padding; Y is left unset, so ``Y.padding is None``.
    grid = Grid(ds, coords=coords, padding={"X": "fill"}, autoparse_metadata=False)
    assert grid.axes["Y"].padding is None
    data = ds.tracer

    # Y appears in padding_width with zero width alongside a non-zero X width.
    result = pad(
        data,
        grid,
        padding_width={"X": (1, 0), "Y": (0, 0)},
        fill_value=None,
        other_component=None,
    )

    # Only X should have been padded (Y left untouched); equivalent to padding X
    # alone with 'fill'.
    xdim = grid._get_dims_from_axis(data, "X")[0]
    expected = _strip_all_coords(
        data.pad({xdim: (1, 0)}, "constant", constant_values=0.0)
    )
    xr.testing.assert_allclose(expected, result)


# TODO: Make sure that we cannot specify mixed methods for padding if the input is something like `cube-sphere` or `tripolar`


# Some helper functions for the connections padding
def _prepad_right_left_same_axis(da, padding_width, fill_value, x="x", y="y"):
    # Manually put together the data
    face_0 = da.isel(face=0)
    face_1 = da.isel(face=1)

    # pad on each side except on the connected side
    face_0_padded = face_0.pad(
        **{
            x: (padding_width["X"][0], 0),
            y: (padding_width["Y"][0], padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    face_1_padded = face_1.pad(
        **{
            x: (0, padding_width["X"][1]),
            y: (padding_width["Y"][0], padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )
    return face_0_padded, face_1_padded


def _prepad_right_right_same_axis(da, padding_width, fill_value, x="x", y="y"):
    # Manually put together the data
    face_0 = da.isel(face=0)
    face_1 = da.isel(face=1)

    # pad on each side except on the connected side
    face_0_padded = face_0.pad(
        **{
            x: (padding_width["X"][0], 0),
            y: (padding_width["Y"][0], padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    face_1_padded = face_1.pad(
        **{
            x: (padding_width["X"][0], 0),
            y: (padding_width["Y"][0], padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )
    return face_0_padded, face_1_padded


def _prepad_right_left_swap_axis(da, padding_width, fill_value, x="x", y="y"):
    # Manually put together the data
    face_0 = da.isel(face=0)
    face_1 = da.isel(face=1)

    # pad on each side except on the connected side
    face_0_padded = face_0.pad(
        **{
            x: (padding_width["X"][0], 0),
            y: (padding_width["Y"][0], padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    face_1_padded = face_1.pad(
        **{
            x: (padding_width["X"][0], padding_width["X"][1]),
            y: (0, padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    # Now pad each face according to the swapped axes, so that the connected slices match
    # This is only relevant when the padding width is not equal for all sides.
    face_0_padded_swapped = face_0.pad(
        **{
            x: (padding_width["Y"][0], 0),
            y: (padding_width["X"][1], padding_width["X"][0]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    face_1_padded_swapped = face_1.pad(
        **{
            x: (padding_width["Y"][1], padding_width["Y"][0]),
            y: (0, padding_width["X"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )
    return face_0_padded, face_1_padded, face_0_padded_swapped, face_1_padded_swapped


def _prepad_right_right_swap_axis(da, padding_width, fill_value, x="x", y="y"):
    # Manually put together the data
    face_0 = da.isel(face=0)
    face_1 = da.isel(face=1)

    # pad on each side except on the connected side
    face_0_padded = face_0.pad(
        **{
            x: (padding_width["X"][0], 0),
            y: (padding_width["Y"][0], padding_width["Y"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    face_1_padded = face_1.pad(
        **{
            x: (padding_width["X"][0], padding_width["X"][1]),
            y: (padding_width["Y"][0], 0),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    # Now pad each face according to the swapped axes, so that the connected slices match
    # This is only relevant when the padding width is not equal for all sides.
    face_0_padded_swapped = face_0.pad(
        **{
            x: (padding_width["Y"][0], 0),
            y: (padding_width["X"][0], padding_width["X"][1]),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )

    face_1_padded_swapped = face_1.pad(
        **{
            x: (padding_width["Y"][0], padding_width["Y"][1]),
            y: (padding_width["X"][0], 0),
            "mode": "constant",
            "constant_values": fill_value,
        }
    )
    return face_0_padded, face_1_padded, face_0_padded_swapped, face_1_padded_swapped


@pytest.mark.parametrize("fill_value", [np.nan, 0])
@pytest.mark.parametrize(
    "padding_width",
    [
        {"X": (1, 1)},
        {"X": (1, 2)},
        {"X": (0, 1)},
        {
            "X": (1, 1),
            "Y": (1, 1),
        },
        {
            "X": (2, 2),
            "Y": (2, 2),
        },
        {
            "X": (0, 1),
            "Y": (1, 0),
        },
        {
            "X": (0, 2),
            "Y": (1, 0),
        },
    ],
)
class TestPaddingFaceConnection:
    # TODO: Test that an error is raised if the padding width exceeds the array shape.
    def test_face_connections_right_left_same_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "X", False))},
                1: {"X": ((0, "X", False), None)},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        data = ds_faces.data_c

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # # restrict data here, so its easier to see the output
        # data = data.isel(y=slice(0, 2), x=slice(0, 2))
        data = data.reset_coords(drop=True).reset_index(data.dims, drop=True)

        # prepad the arrays
        face_0_padded, face_1_padded = _prepad_right_left_same_axis(
            data, padding_width, fill_value
        )

        # then simply add the corresponding slice to each face according to the connection
        face_0_expected = xr.concat(
            [face_0_padded, face_1_padded.isel(x=slice(0, padding_width["X"][1]))],
            dim="x",
        )
        face_1_expected = xr.concat(
            [
                face_0_padded.isel(
                    x=slice(
                        -padding_width["X"][0],
                        None if padding_width["X"][0] > 0 else 0,
                        # this is a bit annoying. if the padding width on this side is
                        # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
                    )
                ),
                face_1_padded,
            ],
            dim="x",
        )

        expected = xr.concat([face_0_expected, face_1_expected], dim="face")
        result = pad(
            data,
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component=None,
        )
        xr.testing.assert_allclose(result, expected)

    def test_face_connections_right_right_same_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "X", True))},
                1: {"X": (None, (0, "X", True))},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        data = ds_faces.data_c

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # # restrict data here, so its easier to see the output
        # data = data.isel(y=slice(0, 2), x=slice(0, 2))
        data = data.reset_coords(drop=True).reset_index(data.dims, drop=True)

        # prepad the arrays
        face_0_padded, face_1_padded = _prepad_right_right_same_axis(
            data, padding_width, fill_value
        )

        # Process the padded data
        face_0_addition = face_1_padded.isel(
            x=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
            )
        )

        face_1_addition = face_0_padded.isel(
            x=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
            )
        )

        # do a parallel flip since this connection is reversed
        face_0_addition = face_0_addition.isel(x=slice(None, None, -1))
        face_1_addition = face_1_addition.isel(x=slice(None, None, -1))

        # then simply add the corresponding slice to each face according to the connection
        face_0_expected = xr.concat(
            [face_0_padded, face_0_addition],
            dim="x",
        )
        face_1_expected = xr.concat(
            [face_1_padded, face_1_addition],
            dim="x",
        )

        expected = xr.concat([face_0_expected, face_1_expected], dim="face")
        result = pad(
            data,
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component=None,
        )
        xr.testing.assert_allclose(result, expected)

    def test_face_connections_right_left_swap_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "Y", False))},
                1: {"Y": ((0, "X", False), None)},
            }
        }
        grid = Grid(
            ds_faces,
            face_connections=face_connections,
        )
        data = ds_faces.data_c

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # restrict data here, so its easier to see the output
        data = data.isel(y=slice(0, 2), x=slice(0, 2))
        data = data.reset_coords(drop=True).reset_index(data.dims, drop=True)

        (
            face_0_padded,
            face_1_padded,
            face_0_padded_swapped,
            face_1_padded_swapped,
        ) = _prepad_right_left_swap_axis(data, padding_width, fill_value)

        # then simply add the corresponding slice to each face according to the connection
        # in this case we also need to rename them

        face_0_addition = face_1_padded_swapped.isel(y=slice(0, padding_width["X"][1]))
        # Flip both of these along the orthogonal axis
        face_0_addition = face_0_addition.isel(x=slice(None, None, -1))
        # In this case we need to rename the 'addition' dimensions
        face_0_addition = _maybe_swap_dimension_names(face_0_addition, "y", "x")

        # Same steps for the other face
        face_1_addition = face_0_padded_swapped.isel(
            x=slice(
                -padding_width["Y"][0],
                None if padding_width["Y"][0] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        )
        face_1_addition = face_1_addition.isel(y=slice(None, None, -1))
        face_1_addition = _maybe_swap_dimension_names(
            face_1_addition,
            "x",
            "y",
        )

        face_0_expected = xr.concat(
            [face_0_padded, face_0_addition],
            dim="x",
        )
        face_1_expected = xr.concat(
            [face_1_addition, face_1_padded],
            dim="y",
        )

        expected = xr.concat([face_0_expected, face_1_expected], dim="face")

        result = pad(
            data,
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component=None,
        )
        xr.testing.assert_allclose(result, expected)

    def test_face_connections_right_right_swap_axis(
        self, padding_width, ds_faces, fill_value
    ):
        # set a default for padding widths
        padding_width = {k: padding_width.get(k, (0, 0)) for k in ["X", "Y"]}

        face_connections = {
            "face": {
                0: {"X": (None, (1, "Y", True))},
                1: {"Y": (None, (0, "X", True))},
            }
        }
        grid = Grid(
            ds_faces,
            face_connections=face_connections,
        )
        data = ds_faces.data_c

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # restrict data here, so its easier to see the output
        data = data.isel(y=slice(0, 3), x=slice(0, 3))
        data = data.reset_coords(drop=True).reset_index(data.dims, drop=True)

        (
            face_0_padded,
            face_1_padded,
            face_0_padded_swapped,
            face_1_padded_swapped,
        ) = _prepad_right_right_swap_axis(data, padding_width, fill_value)

        # then simply add the corresponding slice to each face according to the connection
        # in this case we also need to rename them

        face_0_addition = face_1_padded_swapped.isel(
            y=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        )
        # Same steps for the other face
        face_1_addition = face_0_padded_swapped.isel(
            x=slice(
                -padding_width["Y"][1],
                None if padding_width["Y"][1] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        )

        # Flip both of these along the parallel axis
        face_0_addition = face_0_addition.isel(y=slice(None, None, -1))
        face_1_addition = face_1_addition.isel(x=slice(None, None, -1))
        # In this case we need to rename the 'addition' dimensions
        face_0_addition = _maybe_swap_dimension_names(face_0_addition, "y", "x")
        face_1_addition = _maybe_swap_dimension_names(face_1_addition, "x", "y")

        face_0_expected = xr.concat(
            [face_0_padded, face_0_addition],
            dim="x",
        )
        face_1_expected = xr.concat(
            [face_1_padded, face_1_addition],
            dim="y",
        )

        expected = xr.concat([face_0_expected, face_1_expected], dim="face")

        result = pad(
            data,
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component=None,
        )
        xr.testing.assert_allclose(result, expected)

    def test_vector_face_connections_right_left_same_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "X", False))},
                1: {"X": ((0, "X", False), None)},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        u = ds_faces.u
        v = ds_faces.v

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # # restrict data here, so its easier to see the output
        # data = data.isel(y=slice(0, 2), x=slice(0, 2))
        u = u.reset_coords(drop=True).reset_index(u.dims, drop=True)
        v = v.reset_coords(drop=True).reset_index(v.dims, drop=True)

        # prepad the arrays
        u_face_0_padded, u_face_1_padded = _prepad_right_left_same_axis(
            u, padding_width, fill_value, x="xl", y="y"
        )
        v_face_0_padded, v_face_1_padded = _prepad_right_left_same_axis(
            v,
            padding_width,
            fill_value,
            x="x",
            y="yl",
        )

        # Slice the appropriate portion of the source face to concat
        u_face_0_addition = u_face_1_padded.isel(xl=slice(0, padding_width["X"][1]))
        u_face_1_addition = u_face_0_padded.isel(
            xl=slice(
                -padding_width["X"][0],
                None if padding_width["X"][0] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        )
        v_face_0_addition = v_face_1_padded.isel(x=slice(0, padding_width["X"][1]))
        v_face_1_addition = v_face_0_padded.isel(
            x=slice(
                -padding_width["X"][0],
                None if padding_width["X"][0] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        )

        # then simply add the corresponding slice to each face according to the connection
        u_face_0_expected = xr.concat(
            [u_face_0_padded, u_face_0_addition],
            dim="xl",
        )
        u_face_1_expected = xr.concat(
            [u_face_1_addition, u_face_1_padded],
            dim="xl",
        )

        v_face_0_expected = xr.concat(
            [v_face_0_padded, v_face_0_addition],
            dim="x",
        )
        v_face_1_expected = xr.concat(
            [v_face_1_addition, v_face_1_padded],
            dim="x",
        )

        u_expected = xr.concat([u_face_0_expected, u_face_1_expected], dim="face")
        v_expected = xr.concat([v_face_0_expected, v_face_1_expected], dim="face")

        # test u
        u_result = pad(
            {"X": u},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"Y": v},
        )
        xr.testing.assert_allclose(u_result, u_expected)

        # test v
        v_result = pad(
            {"Y": v},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"X": u},
        )
        xr.testing.assert_allclose(v_result, v_expected)

    def test_vector_face_connections_right_right_same_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "X", True))},
                1: {"X": (None, (0, "X", True))},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        u = ds_faces.u
        v = ds_faces.v

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # # restrict data here, so its easier to see the output
        # data = data.isel(y=slice(0, 2), x=slice(0, 2))
        u = u.reset_coords(drop=True).reset_index(u.dims, drop=True)
        v = v.reset_coords(drop=True).reset_index(v.dims, drop=True)

        u_face_0_padded, u_face_1_padded = _prepad_right_right_same_axis(
            u, padding_width, fill_value, x="xl", y="y"
        )
        v_face_0_padded, v_face_1_padded = _prepad_right_right_same_axis(
            v,
            padding_width,
            fill_value,
            x="x",
            y="yl",
        )

        # Slice the appropriate portion of the source face to concat
        u_face_0_addition = u_face_1_padded.isel(
            xl=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
            )
        )
        u_face_1_addition = u_face_0_padded.isel(
            xl=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
            )
        )
        v_face_0_addition = v_face_1_padded.isel(
            x=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
            )
        )
        v_face_1_addition = v_face_0_padded.isel(
            x=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
            )
        )

        # do a parallel flip since this connection is reversed (and sign change for u)
        u_face_0_addition = -u_face_0_addition.isel(xl=slice(None, None, -1))
        u_face_1_addition = -u_face_1_addition.isel(xl=slice(None, None, -1))

        v_face_0_addition = v_face_0_addition.isel(x=slice(None, None, -1))
        v_face_1_addition = v_face_1_addition.isel(x=slice(None, None, -1))

        # then simply add the corresponding slice to each face according to the connection
        u_face_0_expected = xr.concat(
            [u_face_0_padded, u_face_0_addition],
            dim="xl",
        )
        u_face_1_expected = xr.concat(
            [u_face_1_padded, u_face_1_addition],
            dim="xl",
        )

        v_face_0_expected = xr.concat(
            [v_face_0_padded, v_face_0_addition],
            dim="x",
        )
        v_face_1_expected = xr.concat(
            [v_face_1_padded, v_face_1_addition],
            dim="x",
        )

        u_expected = xr.concat([u_face_0_expected, u_face_1_expected], dim="face")
        v_expected = xr.concat([v_face_0_expected, v_face_1_expected], dim="face")

        # test u
        u_result = pad(
            {"X": u},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"Y": v},
        )
        xr.testing.assert_allclose(u_result, u_expected)

        # test v
        v_result = pad(
            {"Y": v},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"X": u},
        )
        xr.testing.assert_allclose(v_result, v_expected)

    def test_vector_face_connections_right_left_swap_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "Y", False))},
                1: {"Y": ((0, "X", False), None)},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        u = ds_faces.u
        v = ds_faces.v

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # # restrict data here, so its easier to see the output
        u = u.reset_coords(drop=True).reset_index(u.dims, drop=True)
        v = v.reset_coords(drop=True).reset_index(v.dims, drop=True)

        (
            u_face_0_padded,
            u_face_1_padded,
            u_face_0_padded_swapped,
            u_face_1_padded_swapped,
        ) = _prepad_right_left_swap_axis(u, padding_width, fill_value, x="xl", y="y")

        (
            v_face_0_padded,
            v_face_1_padded,
            v_face_0_padded_swapped,
            v_face_1_padded_swapped,
        ) = _prepad_right_left_swap_axis(v, padding_width, fill_value, x="x", y="yl")

        # Put together the additions for each face
        u_face_0_addition = v_face_1_padded_swapped.isel(
            yl=slice(0, padding_width["X"][1])
        ).rename({"x": "xl", "yl": "y"})
        # Tangential flip (u doesnt need sign change)
        u_face_0_addition = u_face_0_addition.isel(xl=slice(None, None, -1))
        u_face_0_addition = _maybe_swap_dimension_names(u_face_0_addition, "y", "xl")

        u_face_1_addition = v_face_0_padded_swapped.isel(
            x=slice(
                -padding_width["Y"][0],
                None if padding_width["Y"][0] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        ).rename({"x": "xl", "yl": "y"})
        u_face_1_addition = -u_face_1_addition.isel(y=slice(None, None, -1))
        u_face_1_addition = _maybe_swap_dimension_names(u_face_1_addition, "y", "xl")

        # now v (this one needs a sign change)
        v_face_0_addition = u_face_1_padded_swapped.isel(
            y=slice(0, padding_width["X"][1])
        ).rename({"xl": "x", "y": "yl"})
        # Tangential flip (v DOES need sign change)
        v_face_0_addition = -v_face_0_addition.isel(x=slice(None, None, -1))
        v_face_0_addition = _maybe_swap_dimension_names(v_face_0_addition, "yl", "x")

        v_face_1_addition = u_face_0_padded_swapped.isel(
            xl=slice(
                -padding_width["Y"][0],
                None if padding_width["Y"][0] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        ).rename({"xl": "x", "y": "yl"})
        v_face_1_addition = v_face_1_addition.isel(yl=slice(None, None, -1))
        v_face_1_addition = _maybe_swap_dimension_names(v_face_1_addition, "yl", "x")

        # then simply add the corresponding slice to each face according to the connection
        u_face_0_expected = xr.concat(
            [u_face_0_padded, u_face_0_addition],
            dim="xl",
        )
        u_face_1_expected = xr.concat(
            [u_face_1_addition, u_face_1_padded],
            dim="y",
        )

        v_face_0_expected = xr.concat(
            [v_face_0_padded, v_face_0_addition],
            dim="x",
        )
        v_face_1_expected = xr.concat(
            [v_face_1_addition, v_face_1_padded],
            dim="yl",
        )

        u_expected = xr.concat([u_face_0_expected, u_face_1_expected], dim="face")
        v_expected = xr.concat([v_face_0_expected, v_face_1_expected], dim="face")

        u_result = pad(
            {"X": u},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"Y": v},
        )

        v_result = pad(
            {"Y": v},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"X": u},
        )

        xr.testing.assert_allclose(u_result, u_expected)
        xr.testing.assert_allclose(v_result, v_expected)

    def test_vector_bare_matches_dict_swap_axis(
        self, padding_width, ds_faces, fill_value
    ):
        # Regression: a bare `DataArray` padded with `other_component` must
        # produce the SAME halo as the equivalent `{axis: DataArray}` dict input.
        # Previously the bare form silently ignored `other_component` and padded
        # scalar-style, so the halo across the rotated (axis-swapping) seam was
        # wrong -- the component was never replaced by the neighbour's orthogonal
        # component and never sign-flipped. The dict form is the verified oracle
        # (pinned to hand-computed halos by the tests above).
        face_connections = {
            "face": {
                0: {"X": (None, (1, "Y", False))},
                1: {"Y": ((0, "X", False), None)},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        u = ds_faces.u.reset_coords(drop=True).reset_index(ds_faces.u.dims, drop=True)
        v = ds_faces.v.reset_coords(drop=True).reset_index(ds_faces.v.dims, drop=True)
        padding_width["Y"] = padding_width.get("Y", (0, 0))
        kw = dict(
            grid=grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
        )

        u_dict = pad({"X": u}, other_component={"Y": v}, **kw)
        u_bare = pad(u, other_component={"Y": v}, **kw)
        xr.testing.assert_identical(u_bare, u_dict)

        v_dict = pad({"Y": v}, other_component={"X": u}, **kw)
        v_bare = pad(v, other_component={"X": u}, **kw)
        xr.testing.assert_identical(v_bare, v_dict)

    def test_vector_bare_matches_dict_same_axis_reverse(
        self, padding_width, ds_faces, fill_value
    ):
        # As above but for a same-axis *reversed* seam (the sign-flip that a
        # bipolar/tripolar fold applies to the normal component): exercises the
        # `vectoraxis == axname` branch, which the bare form must reach too.
        face_connections = {
            "face": {
                0: {"X": (None, (1, "X", True))},
                1: {"X": (None, (0, "X", True))},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        u = ds_faces.u.reset_coords(drop=True).reset_index(ds_faces.u.dims, drop=True)
        v = ds_faces.v.reset_coords(drop=True).reset_index(ds_faces.v.dims, drop=True)
        padding_width["Y"] = padding_width.get("Y", (0, 0))
        kw = dict(
            grid=grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
        )

        u_dict = pad({"X": u}, other_component={"Y": v}, **kw)
        u_bare = pad(u, other_component={"Y": v}, **kw)
        xr.testing.assert_identical(u_bare, u_dict)

        v_dict = pad({"Y": v}, other_component={"X": u}, **kw)
        v_bare = pad(v, other_component={"X": u}, **kw)
        xr.testing.assert_identical(v_bare, v_dict)

    def test_bare_vector_pad_ambiguous_axis_raises(
        self, padding_width, ds_faces, fill_value
    ):
        # A cell-centre (tracer-like) field is not a vector component -- its axis
        # cannot be inferred from staggering -- so a bare pad with
        # `other_component` must raise rather than silently guess.
        face_connections = {
            "face": {
                0: {"X": (None, (1, "X", False))},
                1: {"X": ((0, "X", False), None)},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        tracer = xr.DataArray(
            np.zeros(
                (
                    ds_faces.sizes["face"],
                    ds_faces.sizes["x"],
                    ds_faces.sizes["y"],
                )
            ),
            dims=["face", "x", "y"],
        )
        padding_width["Y"] = padding_width.get("Y", (0, 0))
        with pytest.raises(ValueError, match="infer the axis"):
            pad(
                tracer,
                grid=grid,
                padding_width=padding_width,
                padding="fill",
                fill_value=fill_value,
                other_component={"X": ds_faces.u},
            )

    def test_vector_face_connections_right_right_swap_axis(
        self, padding_width, ds_faces, fill_value
    ):
        face_connections = {
            "face": {
                0: {"X": (None, (1, "Y", True))},
                1: {"Y": (None, (0, "X", True))},
            }
        }
        grid = Grid(ds_faces, face_connections=face_connections)
        u = ds_faces.u
        v = ds_faces.v

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        # # restrict data here, so its easier to see the output
        u = u.reset_coords(drop=True).reset_index(u.dims, drop=True)
        v = v.reset_coords(drop=True).reset_index(v.dims, drop=True)

        (
            u_face_0_padded,
            u_face_1_padded,
            u_face_0_padded_swapped,
            u_face_1_padded_swapped,
        ) = _prepad_right_right_swap_axis(u, padding_width, fill_value, x="xl", y="y")

        (
            v_face_0_padded,
            v_face_1_padded,
            v_face_0_padded_swapped,
            v_face_1_padded_swapped,
        ) = _prepad_right_right_swap_axis(v, padding_width, fill_value, x="x", y="yl")

        # Put together the additions for each face
        u_face_0_addition = v_face_1_padded_swapped.isel(
            yl=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        ).rename({"x": "xl", "yl": "y"})
        u_face_0_addition = -u_face_0_addition.isel(y=slice(None, None, -1))
        u_face_0_addition = _maybe_swap_dimension_names(u_face_0_addition, "y", "xl")

        u_face_1_addition = v_face_0_padded_swapped.isel(
            x=slice(
                -padding_width["Y"][1],
                None if padding_width["Y"][1] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        ).rename({"x": "xl", "yl": "y"})
        u_face_1_addition = u_face_1_addition.isel(xl=slice(None, None, -1))
        u_face_1_addition = _maybe_swap_dimension_names(u_face_1_addition, "y", "xl")

        # now v (this one needs a sign change)
        v_face_0_addition = u_face_1_padded_swapped.isel(
            y=slice(
                -padding_width["X"][1],
                None if padding_width["X"][1] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        ).rename({"xl": "x", "y": "yl"})
        # Tangential flip (v DOES need sign change)
        v_face_0_addition = v_face_0_addition.isel(yl=slice(None, None, -1))
        v_face_0_addition = _maybe_swap_dimension_names(v_face_0_addition, "yl", "x")

        v_face_1_addition = u_face_0_padded_swapped.isel(
            xl=slice(
                -padding_width["Y"][1],
                None if padding_width["Y"][1] > 0 else 0,
                # this is a bit annoying. if the padding width on this side is
                # 0 I want nothing to be padded. but slice(0,None) pads the whole array...
            )
        ).rename({"xl": "x", "y": "yl"})
        v_face_1_addition = -v_face_1_addition.isel(x=slice(None, None, -1))
        v_face_1_addition = _maybe_swap_dimension_names(v_face_1_addition, "yl", "x")

        # then simply add the corresponding slice to each face according to the connection
        u_face_0_expected = xr.concat(
            [u_face_0_padded, u_face_0_addition],
            dim="xl",
        )
        u_face_1_expected = xr.concat(
            [u_face_1_padded, u_face_1_addition],
            dim="y",
        )

        v_face_0_expected = xr.concat(
            [v_face_0_padded, v_face_0_addition],
            dim="x",
        )
        v_face_1_expected = xr.concat(
            [v_face_1_padded, v_face_1_addition],
            dim="yl",
        )

        u_expected = xr.concat([u_face_0_expected, u_face_1_expected], dim="face")
        v_expected = xr.concat([v_face_0_expected, v_face_1_expected], dim="face")

        u_result = pad(
            {"X": u},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"Y": v},
        )

        v_result = pad(
            {"Y": v},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"X": u},
        )

        xr.testing.assert_allclose(u_result, u_expected)
        xr.testing.assert_allclose(v_result, v_expected)

    @pytest.mark.xfail(
        reason="Figuring out how to preserve the indicies with padding is super hard.",
        strict=True,
    )
    @pytest.mark.parametrize("padding", ["constant", "wrap"])
    def test_vector_face_connections_coord_padding(
        self, padding_width, ds_faces, fill_value, padding
    ):
        # make sure that the complex padding acts like xarray.pad when it comes to dimension coordinates
        face_connections = {
            "face": {
                0: {"X": (None, (1, "Y", True))},
                1: {"Y": (None, (0, "X", True))},
            }
        }
        grid = Grid(
            ds_faces, face_connections=face_connections, autoparse_metadata=False
        )
        u = ds_faces.u
        v = ds_faces.v

        # fill in zeros for y padding width if not given
        padding_width["Y"] = padding_width.get("Y", (0, 0))

        padded_complex = pad(
            {"X": u},
            grid,
            padding_width=padding_width,
            padding="fill",
            fill_value=fill_value,
            other_component={"Y": v},
        )
        padded_simple = u.pad(
            {"xl": padding_width["X"], "y": padding_width["Y"]},
            "constant",
            constant_values=fill_value,
        )  # TODO: add constant coord padding here once implemented in xarray.
        for di in u.dims:
            assert (di in padded_simple.coords and di in padded_complex.coords) or (
                di not in padded_simple.coords and di not in padded_complex.coords
            )
            if di in padded_simple.coords:
                xr.testing.assert_allclose(padded_complex[di], padded_simple[di])


# Periodic padding by grid position. Each field samples a smooth periodic F at
# its own grid positions in cell units (center i+1/2, left i, right i+1, outer i
# for i = 0..N, inner i for i = 1..N-1; no coordinate values are used), so a
# correct halo equals F at the halo's grid position -- independent of how the
# padding is implemented.
_N_PERIODIC = 6
_PERIODIC_POINTS = {
    "center": np.arange(_N_PERIODIC) + 0.5,
    "left": np.arange(_N_PERIODIC) * 1.0,
    "right": np.arange(1, _N_PERIODIC + 1) * 1.0,
    "outer": np.arange(_N_PERIODIC + 1) * 1.0,
    "inner": np.arange(1, _N_PERIODIC) * 1.0,
}


def _periodic_F(x):
    return np.sin(2 * np.pi * x / _N_PERIODIC) + 0.3 * np.cos(
        4 * np.pi * x / _N_PERIODIC
    )


def _periodic_position_grid():
    ds = xr.Dataset(coords={f"x_{p}": x for p, x in _PERIODIC_POINTS.items()})
    for p, x in _PERIODIC_POINTS.items():
        ds[f"f_{p}"] = (f"x_{p}", _periodic_F(x))
    grid = Grid(
        ds,
        coords={"X": {p: f"x_{p}" for p in _PERIODIC_POINTS}},
        padding="periodic",
        autoparse_metadata=False,
    )
    return ds, grid


@pytest.mark.parametrize("position", ["center", "left", "right", "outer"])
@pytest.mark.parametrize(
    "widths", [(1, 1), (2, 0), (0, 3), (2, 2), (_N_PERIODIC, _N_PERIODIC)]
)
@pytest.mark.parametrize("chunks", [None, 2])
def test_periodic_padding_matches_reference_field(position, widths, chunks):
    ds, grid = _periodic_position_grid()
    da = ds[f"f_{position}"]
    if chunks:
        da = da.chunk(chunks)
    x = _PERIODIC_POINTS[position]
    left, right = widths
    halo_x = np.concatenate(
        [x[0] - np.arange(left, 0, -1), x, x[-1] + np.arange(1, right + 1)]
    )
    result = pad(da, grid, padding_width={"X": widths})
    if chunks:
        assert result.chunks is not None
    np.testing.assert_allclose(result.values, _periodic_F(halo_x), atol=1e-12)


def test_periodic_padding_outer_wider_than_axis_raises():
    ds, grid = _periodic_position_grid()
    with pytest.raises(ValueError, match="exceeds"):
        pad(ds.f_outer, grid, padding_width={"X": (_N_PERIODIC + 1, 0)})


def test_periodic_padding_inner_raises():
    # `inner` omits the face at the periodic boundary, so there is no stored
    # value for the halo: raise rather than wrap with the wrong period.
    ds, grid = _periodic_position_grid()
    with pytest.raises(ValueError, match="'inner' position"):
        pad(ds.f_inner, grid, padding_width={"X": (1, 1)})
    with pytest.raises(ValueError, match="'inner' position"):
        grid.diff(ds.f_inner, "X")


def test_periodic_center_to_outer_and_outer_ufunc():
    # center -> outer pads the center data (unaffected); outer -> outer with a
    # halo (e.g. a custom grid ufunc) must now see the true periodic neighbours.
    ds, grid = _periodic_position_grid()
    xo = _PERIODIC_POINTS["outer"]
    diff = grid.diff(ds.f_center, "X", to="outer")
    np.testing.assert_allclose(
        diff.values, _periodic_F(xo + 0.5) - _periodic_F(xo - 0.5), atol=1e-12
    )

    def centered_diff(a):
        return 0.5 * (a[..., 2:] - a[..., :-2])

    result = grid.apply_as_grid_ufunc(
        centered_diff,
        ds.f_outer,
        axis=[("X",)],
        signature="(X:outer)->(X:outer)",
        padding_width={"X": (1, 1)},
    )
    np.testing.assert_allclose(
        result.values, 0.5 * (_periodic_F(xo + 1) - _periodic_F(xo - 1)), atol=1e-12
    )
