import numpy as np
import pytest
import xarray as xr

from xgcm import Grid, metadata_parsers, sgrid

from .datasets import all_sgrid  # noqa: F401
from .datasets import nonperiodic_1d  # noqa: F401


class TestSGRID:
    def test_valid_sgrid(self, all_sgrid):
        # Check valid SGRID datasets are identified as such
        ds, boundary, expected = all_sgrid
        assert sgrid.assert_valid_sgrid(ds)

    def test_invalid_sgrid(self, nonperiodic_1d):
        # Check non-valid SGRID datasets are identified as such
        # TODO: Is there a more rigorous way to check? Construct dataset with no conventions?
        ds, boundary, expected = nonperiodic_1d
        assert not sgrid.assert_valid_sgrid(ds)

    def test_valid_get_grid(self, all_sgrid):
        # Check valid SGRID datasets have correct variable returned
        ds, boundary, expected = all_sgrid
        assert ds[sgrid.get_sgrid_grid(ds)].attrs.get("cf_role") == "grid_topology"

    def test_invalid_get_grid(self, nonperiodic_1d):
        # Check invalid SGRID datasets raise error
        ds, boundary, expected = nonperiodic_1d
        msg = "Could not find identify SGRID grid in input dataset."
        with pytest.raises(
            ValueError,
            match=msg,
        ):
            sgrid.get_sgrid_grid(ds)

    def test_4D_sgrid(self):
        # Check 1D grid raises the expected error (Sgrid designed for 2D and 3D)

        ds = xr.Dataset(
            {
                "grid": (
                    (),
                    np.array(1, dtype="int32"),
                    {
                        "cf_role": "grid_topology",
                        "topology_dimension": 4,
                    },
                ),
            },
            attrs={"Conventions": "SGRID-0.3"},
        )
        msg = "SGRID expected dataset with 1-3 spatial dimensions but got 4 in variable '.*'."
        with pytest.raises(
            ValueError,
            match=msg,
        ):
            Grid(ds)

    def test_get_all_axes(self, all_sgrid):
        # Check valid SGRID datasets generate expected axes for 2D, 2D+vert, 3D datasets
        ds, boundary, expected = all_sgrid
        assert sgrid.get_all_axes(ds) == expected["axes"].keys()

    def test_get_axis_positions_and_coords(self, all_sgrid):
        # Check valid SGRID datasets generate expected coordinates
        # for 2D, 2D+vert, 3D datasets
        ds, boundary, expected = all_sgrid
        for ax in sgrid.get_all_axes(ds):
            assert sgrid.get_axis_positions_and_coords(ds, ax) == expected["axes"][ax]

    def test_parse_sgrid(self, all_sgrid):
        # check parsing SGRID returns corect coordinates for 2D 2D+vert and 3D grids
        ds, boundary, expected = all_sgrid
        _, parsed_kwargs = metadata_parsers.parse_sgrid(ds)
        assert parsed_kwargs["coords"] == expected["axes"]

    @staticmethod
    def _sgrid_ds(ndims, nodes, dim_val, vert=None):
        dim_attr = "volume_dimensions" if ndims == 3 else "face_dimensions"
        attrs = {
            "cf_role": "grid_topology",
            "topology_dimension": ndims,
            "node_dimensions": nodes,
            dim_attr: dim_val,
        }
        if vert is not None:
            attrs["vertical_dimensions"] = vert
        return xr.Dataset(
            {"grid": ((), np.array(1, dtype="int32"), attrs)},
            attrs={"Conventions": "SGRID-0.3"},
        )

    def test_sgrid_substring_dim_names_grid_init(self):
        # Regression test for https://github.com/xgcm/xgcm/issues/686
        grid_attrs = {
            "cf_role": "grid_topology",
            "topology_dimension": 2,
            "node_dimensions": "x y",
            "face_dimensions": "x_cell: x (padding: low) y_cell: y (padding: low)",
        }
        ds = xr.Dataset(
            data_vars={
                "U": (["time_counter", "y_cell", "x"], np.zeros((2, 5, 4))),
                "V": (["time_counter", "y", "x_cell"], np.zeros((2, 5, 4))),
                "grid": ([], 1, grid_attrs),
            },
            attrs={"Conventions": "SGRID-0.3"},
        )
        grid = Grid(ds, autoparse_metadata=True)
        assert grid.axes["X"].coords == {"center": "x_cell", "right": "x"}
        assert grid.axes["Y"].coords == {"center": "y_cell", "right": "y"}

    def test_sgrid_dim_mapping_edge_cases(self):
        def check(ndims, nodes, dim_val, expected, vert=None):
            ds = self._sgrid_ds(ndims, nodes, dim_val, vert=vert)
            assert metadata_parsers.parse_sgrid(ds)[1]["coords"] == expected

        v3 = "x_cell: x (padding: low) y_cell: y (padding: high) z_cell: z (padding: both)"
        check(
            3,
            "x y z",
            v3,
            {
                "X": {"center": "x_cell", "right": "x"},
                "Y": {"center": "y_cell", "left": "y"},
                "Z": {"center": "z_cell", "inner": "z"},
            },
        )
        # Node dim 'i' matches '(padding' and 'ic'; cell dim 'x' equals other node dim
        e_ij = {"X": {"center": "ic", "right": "i"}, "Y": {"center": "jc", "left": "j"}}
        check(2, "i j", "ic: i (padding: low) jc: j (padding: high)", e_ij)
        e_swap = {
            "X": {"center": "x", "right": "x_node"},
            "Y": {"center": "y_cell", "left": "x"},
        }
        check(
            2, "x_node x", "x: x_node (padding: low) y_cell: x (padding: high)", e_swap
        )
        # Compact whitespace, reversed order, extra whitespace, and omitted padding
        e_xy = {
            "X": {"center": "XC", "right": "XG"},
            "Y": {"center": "YC", "left": "YG"},
        }
        check(2, "XG YG", "YC:YG(padding:high) XC:XG(padding:low)", e_xy)
        e_ws = {
            "X": {"center": "XC", "right": "XG"},
            "Y": {"center": "YC", "outer": "YG"},
            "Z": {"center": "vcell", "inner": "vnode"},
        }
        f_ws = "XC : XG ( padding : low ) YC : YG ( padding : none )"
        check(2, "XG YG", f_ws, e_ws, vert="vcell : vnode ( padding : both )")
        e_omit = {
            "X": {"center": "XC", "outer": "XG"},
            "Y": {"center": "YC", "right": "YG"},
            "Z": {"center": "vcell", "outer": "vnode"},
        }
        check(2, "XG YG", "XC: XG YC: YG (padding: low)", e_omit, vert="vcell: vnode")

    def test_sgrid_dim_mapping_errors(self):
        def check_err(ndims, nodes, dim_val, axis, exc, match, vert=None):
            ds = self._sgrid_ds(ndims, nodes, dim_val, vert=vert)
            with pytest.raises(exc, match=match):
                sgrid.get_axis_positions_and_coords(ds, axis)

        d2 = "x_c: x (padding: low) y_c: y (padding: low)"
        dup = "x1: x (padding: low) x2: x (padding: high)"
        bogus = "x_c: x (padding: bogus) y_c: y (padding: low)"
        v_dup = "z1: zn1 (padding: both) z2: zn2 (padding: low)"
        check_err(2, "x y", dup, "X", IndexError, "Found 2 face_dimensions")
        check_err(3, "x y z", d2, "Z", IndexError, "Found 0 volume_dimensions")
        check_err(2, "x y", bogus, "X", KeyError, "Unexpected padding type 'bogus'")
        check_err(
            2, "x y", "x_c: x (foo: low) y_c: y", "X", ValueError, "Could not parse"
        )
        check_err(2, "x y", "   ", "X", ValueError, "Empty SGRID 'face_dimensions'")
        check_err(
            2, "x y", d2, "Z", IndexError, "Found 2 vertical_dimensions", vert=v_dup
        )


# TODO: Currently comodo datasets are tested in test_grid.py as per pre-refactor
#  Consider introducing a set of COMODO datasets and testing here using a
#  similar structure to the TestSGRID class above


# TODO: Add similar TestCF class once #568 is completed


# TODO: currently parse_metadata in metadata_parsers.py is not directly tested
#  This will need doing as a hierachy is developed and conflicting use cases found.
