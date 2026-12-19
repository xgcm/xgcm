import numpy as np
import pytest
import xarray as xr
from xarray.testing import assert_allclose

from xgcm.grid import Grid
from xgcm.test.datasets import datasets_grid_metric


@pytest.mark.parametrize(
    "funcname",
    [
        "interp",
        "diff",
        "min",
        "max",
        "cumsum",
    ],
)
@pytest.mark.parametrize("grid_type", ["B", "C"])
@pytest.mark.parametrize("variable", ["tracer", "u", "v"])
@pytest.mark.parametrize("metric_weighted", ["X", ("Y",), ("X", "Y"), ["X", "Y"]])
@pytest.mark.parametrize("padding", ["fill", "extend"])
class TestParametrized:
    @pytest.mark.parametrize("axis", ["X", "Y"])
    @pytest.mark.parametrize(
        "padding_init",
        [
            "fill",
            "periodic",
            {"X": "periodic", "Y": "fill"},
            {"X": "fill", "Y": "periodic"},
        ],
    )
    def test_weighted_metric(
        self,
        funcname,
        grid_type,
        variable,
        axis,
        metric_weighted,
        padding_init,
        padding,
    ):
        """tests the correct execution of weighted ops along a single axis"""
        # metric_weighted allows the interpolation of e.g. a surface flux to be conservative
        # It multiplies the values with a metric like the area, then performs interpolation
        # and divides by the same metric (area) for the new grid position
        ds, coords, metrics = datasets_grid_metric(grid_type)
        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding=padding_init,
            autoparse_metadata=False,
        )
        func = getattr(grid, funcname)

        metric = grid.get_metric(ds[variable], metric_weighted)
        expected_raw = func(ds[variable] * metric, axis, padding=padding)
        metric_new = grid.get_metric(expected_raw, metric_weighted)
        expected = expected_raw / metric_new
        new = func(ds[variable], axis, metric_weighted=metric_weighted, padding=padding)
        assert new.equals(expected)

    @pytest.mark.parametrize("multi_axis", ["X", ["X"], ("Y"), ["X", "Y"], ("Y", "X")])
    def test_weighted_metric_multi_axis(
        self, funcname, grid_type, variable, multi_axis, metric_weighted, padding
    ):
        """tests if the output for multiple axis is the same as when
        executing the single axis ops in serial"""
        ds, coords, metrics = datasets_grid_metric(grid_type)
        grid = Grid(ds, coords=coords, metrics=metrics, autoparse_metadata=False)

        func = getattr(grid, funcname)
        expected = ds[variable]
        for ax in multi_axis:
            if isinstance(metric_weighted, dict):
                metric_weighted_axis = metric_weighted[ax]
            else:
                metric_weighted_axis = metric_weighted
            expected = func(
                expected,
                ax,
                metric_weighted=metric_weighted_axis,
                padding=padding,
            )

        new = func(
            ds[variable],
            multi_axis,
            metric_weighted=metric_weighted,
            padding=padding,
        )
        assert new.equals(expected)


def test_average_unmatched_missing():
    # Tests the behavior of grid.average on an array which has missing values, not present in the metric
    x = np.arange(10)
    data = xr.DataArray(np.ones(10), dims="x", coords={"x": x})
    weights = data * 30
    ds = xr.Dataset({"data": data})
    ds = ds.assign_coords(weights=weights)
    # create an xgcm grid
    grid = Grid(
        ds,
        coords={"X": {"center": "x"}},
        metrics={"X": ["weights"]},
        autoparse_metadata=False,
    )

    # average the unmasked array
    expected = grid.average(ds.data, "X")

    # now lets introduce a missing value in the data
    ds.data[6:8] = np.nan

    # assert that the result for both the full and the masked array is equal,
    # since both only have ones in them.
    xr.testing.assert_allclose(expected, grid.average(ds.data, "X"))


# run this for each axis and each field in dataset
def _run_single_derivative_test(grid, axis, fld, dx):
    dvar_dx = grid.derivative(fld, axis)
    expected = grid.diff(fld, axis) / dx
    # guard against a degenerate metric fixture (a zero spacing makes both
    # sides inf/NaN, which `.equals` would treat as equal)
    assert np.isfinite(dvar_dx.values).all()

    # Grid operations now always preserve compatible non-dimension coords
    # (GH #382); compare the underlying values by dropping them on both sides.
    assert dvar_dx.reset_coords(drop=True).equals(expected.reset_coords(drop=True))


class TestDerivatives:
    def test_derivative_at_selected_time(self):
        ds = xr.Dataset(
            data_vars={
                "temperature": (("time", "zc"), [[0, 6, 12], [0, 30, 60]]),
                "dz_left": (("time", "zl"), [[2, 2, 2], [5, 5, 5]]),
                "dz_center": (("time", "zc"), [[20, 20, 20], [40, 40, 40]]),
            },
            coords={"time": [10, 20], "zc": [1, 2, 3], "zl": [0.5, 1.5, 2.5]},
        )
        grid = Grid(
            ds,
            coords={"Z": {"center": "zc", "left": "zl"}},
            metrics={"Z": ["dz_left", "dz_center"]},
            padding="extend",
            autoparse_metadata=False,
        )

        actual = grid.derivative(ds.temperature.sel(time=20), "Z")
        expected = xr.DataArray([0, 6, 6], dims="zl", coords={"zl": ds.zl, "time": 20})
        assert_allclose(actual, expected)

    def test_derivative_uniform_grid(self):
        # this is a uniform grid
        # a non-uniform grid would provide a more rigorous test
        dx = 10.0
        dy = 10.0
        arr = [
            [1.0, 2.0, 4.0, 3.0],
            [4.0, 7.0, 1.0, 2.0],
            [3.0, 1.0, 0.0, 9.0],
            [8.0, 5.0, 2.0, 1.0],
        ]
        ds = xr.Dataset(
            {"foo": (("XC", "YC"), arr)},
            coords={
                "XC": (("XC",), [0.5, 1.5, 2.5, 3.5]),
                "XG": (("XG",), [0, 1.0, 2.0, 3.0]),
                "dXC": (("XC",), [dx, dx, dx, dx]),
                "dXG": (("XG",), [dx, dx, dx, dx]),
                "YC": (("YC",), [0.5, 1.5, 2.5, 3.5]),
                "YG": (("YG",), [0, 1.0, 2.0, 3.0]),
                "dYC": (("YC",), [dy, dy, dy, dy]),
                "dYG": (("YG",), [dy, dy, dy, dy]),
            },
        )

        grid = Grid(
            ds,
            coords={
                "X": {"center": "XC", "left": "XG"},
                "Y": {"center": "YC", "left": "YG"},
            },
            metrics={("X",): ["dXC", "dXG"], ("Y",): ["dYC", "dYG"]},
            padding="periodic",
            autoparse_metadata=False,
        )

        # Test x direction
        dfoo_dx = grid.derivative(ds.foo, "X")
        expected = grid.diff(ds.foo, "X") / dx
        assert dfoo_dx.equals(expected)

        # Test y direction
        dfoo_dy = grid.derivative(ds.foo, "Y")
        expected = grid.diff(ds.foo, "Y") / dy
        assert dfoo_dy.equals(expected)

    def test_derivative_c_grid(self):
        # test derivatives with synthetic C grid data

        ds, coords, metrics = datasets_grid_metric("C")
        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding="periodic",
            autoparse_metadata=False,
        )

        # tracer point
        var = "tracer"
        test_axes = ["X", "Y", "Z"]
        test_dx = ["dx_e", "dy_n", "dz_w"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

        # zonal velocity point
        var = "u"
        test_dx = ["dx_t", "dy_ne", "dz_w_e"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

        # meridional velocity point
        var = "v"
        test_dx = ["dx_ne", "dy_t", "dz_w_n"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

        # vertical velocity point
        var = "wt"
        test_dx = ["dx_e", "dy_n", "dz_t"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

    def test_derivative_b_grid(self):
        # test derivatives with synthetic B grid data

        ds, coords, metrics = datasets_grid_metric("B")
        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding="periodic",
            autoparse_metadata=False,
        )

        # tracer point
        var = "tracer"
        test_axes = ["X", "Y", "Z"]
        test_dx = ["dx_e", "dy_n", "dz_w"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

        # zonal velocity point
        var = "u"
        test_dx = ["dx_n", "dy_e", "dz_w_ne"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

        # meridional velocity point
        var = "v"
        test_dx = ["dx_n", "dy_e", "dz_w_ne"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])

        # vertical velocity point
        var = "wt"
        test_dx = ["dx_e", "dy_n", "dz_t"]
        for ax, dx in zip(test_axes, test_dx):
            _run_single_derivative_test(grid, ax, ds[var], ds[dx])


def _expected_result(da, metric, grid, dim, axes, funcname, padding=None):
    """this is factoring out the expected output of metric aware operations"""
    if funcname == "integrate":
        expected = (da * metric).sum(dim)
    elif funcname == "average":
        expected = (da * metric).sum(dim) / metric.sum(dim)
    elif funcname == "cumint":
        expected = grid.cumsum(da * metric, axes, padding=padding)
    else:
        raise ValueError(f"funcname {funcname} not recognized")
    return expected


@pytest.mark.parametrize("funcname", ["integrate", "average", "cumint"])
@pytest.mark.parametrize("padding", ["fill", "extend"])
@pytest.mark.parametrize(
    "padding_init",
    [
        "fill",
        "periodic",
        {"X": "periodic", "Y": "fill"},
        {"X": "fill", "Y": "periodic"},
    ],
)
class TestDifferentGridPositionsParametrized:
    def test_bgrid(self, funcname, padding, padding_init):
        ds, coords, metrics = datasets_grid_metric("B")
        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding=padding_init,
            autoparse_metadata=False,
        )

        if funcname == "cumint":
            # cumint needs a padding
            kwargs = dict(padding=padding)
        else:
            # integrate and average don't use the padding input
            kwargs = dict()

        func = getattr(grid, funcname)

        # test tracer position
        for axis, metric_name, dim in zip(
            ["X", "Y", "Z", ["X", "Y"], ["X", "Y", "Z"]],
            ["dx_t", "dy_t", "dz_t", "area_t", "volume_t"],
            ["xt", "yt", "zt", ["xt", "yt"], ["xt", "yt", "zt"]],
        ):
            new = func(ds.tracer, axis, **kwargs)
            expected = _expected_result(
                ds.tracer, ds[metric_name], grid, dim, axis, funcname, **kwargs
            )
            assert_allclose(new, expected)

            # test with tuple input if list is provided
            if isinstance(axis, list):
                new = func(ds.tracer, tuple(axis), **kwargs)
                assert_allclose(new, expected)

        # test u position
        for axis, metric_name, dim in zip(
            ["X", "Y", ["X", "Y"]],
            ["dx_ne", "dy_ne", "area_ne"],  # need more metrics?
            ["xu", "yu", ["xu", "yu"]],
        ):
            new = func(ds.u, axis, **kwargs)
            expected = _expected_result(
                ds.u, ds[metric_name], grid, dim, axis, funcname, **kwargs
            )
            assert_allclose(new, expected)

        # test v position
        for axis, metric_name, dim in zip(
            ["X", "Y", ["X", "Y"]],
            ["dx_ne", "dy_ne", "area_ne"],  # need more metrics?
            ["xu", "yu", ["xu", "yu"]],
        ):
            new = func(ds.v, axis, **kwargs)
            expected = _expected_result(
                ds.v, ds[metric_name], grid, dim, axis, funcname, **kwargs
            )
            assert_allclose(new, expected)

    def test_cgrid(self, funcname, padding, padding_init):
        ds, coords, metrics = datasets_grid_metric("C")
        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding=padding_init,
            autoparse_metadata=False,
        )

        if funcname == "cumint":
            # cumint needs a padding
            kwargs = dict(padding=padding)
        else:
            # integrate and average don't use the padding input
            kwargs = dict()

        func = getattr(grid, funcname)

        # test tracer position
        for axis, metric_name, dim in zip(
            ["X", "Y", "Z", ["X", "Y"], ["X", "Y", "Z"]],
            ["dx_t", "dy_t", "dz_t", "area_t", "volume_t"],
            ["xt", "yt", "zt", ["xt", "yt"], ["xt", "yt", "zt"]],
        ):
            new = func(ds.tracer, axis, **kwargs)
            expected = _expected_result(
                ds.tracer, ds[metric_name], grid, dim, axis, funcname, **kwargs
            )
            assert_allclose(new, expected)
            # test with tuple input if list is provided
            if isinstance(axis, list):
                new = func(ds.tracer, tuple(axis), **kwargs)
                assert_allclose(new, expected)

        # test u positon
        for axis, metric_name, dim in zip(
            ["X", "Y", ["X", "Y"]],
            ["dx_e", "dy_e", "area_e"],  # need more metrics?
            ["xu", "yt", ["xu", "yt"]],
        ):
            new = func(ds.u, axis, **kwargs)
            expected = _expected_result(
                ds.u, ds[metric_name], grid, dim, axis, funcname, **kwargs
            )
            assert_allclose(new, expected)

        # test v positon
        for axis, metric_name, dim in zip(
            ["X", "Y", ["X", "Y"]],
            ["dx_n", "dy_n", "area_n"],  # need more metrics?
            ["xt", "yu", ["xt", "yu"]],
        ):
            new = func(ds.v, axis, **kwargs)
            expected = _expected_result(
                ds.v, ds[metric_name], grid, dim, axis, funcname, **kwargs
            )
            assert_allclose(new, expected)

    @pytest.mark.parametrize("axis", ["X", "Y", "Z"])
    def test_missingaxis(self, axis, funcname, padding_init, padding):
        # Error should be raised if application axes include dimension not in datasets

        ds, coords, metrics = datasets_grid_metric("C")

        # delete all extraneous kwargs from fixture
        # TODO simplify parametrization so this isn't necessary
        del coords[axis]
        if isinstance(padding_init, dict) and axis in padding_init:
            # copy so we don't mutate the shared parametrized dict
            padding_init = {k: v for k, v in padding_init.items() if k != axis}
        del_metrics = [k for k in metrics.keys() if axis in k]
        for dm in del_metrics:
            del metrics[dm]

        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding=padding_init,
            autoparse_metadata=False,
        )

        func = getattr(grid, funcname)

        if funcname == "cumint":
            # cumint needs a padding
            kwargs = dict(padding=padding)
        else:
            kwargs = dict()

        with pytest.raises(KeyError, match="Did not find axis"):
            func(ds.tracer, ["X", "Y", "Z"], **kwargs)

        if axis == "Y":
            # test two missing axes at the same time
            del coords["X"]
            del_metrics = [k for k in metrics.keys() if "X" in k]
            for dm in del_metrics:
                del metrics[dm]

            grid = Grid(ds, coords=coords, metrics=metrics, autoparse_metadata=False)

            func = getattr(grid, funcname)

            if funcname == "cumint":
                # cumint needs a padding
                kwargs = dict(padding="fill")
            else:
                kwargs = dict()

            with pytest.raises(KeyError, match="Did not find axis"):
                func(ds.tracer, ["X", "Y", "Z"], **kwargs)

            with pytest.raises(KeyError, match="Did not find axis"):
                func(ds.tracer, ("X", "Y"), **kwargs)

    def test_metric_axes_missing_from_array(self, funcname, padding_init, padding):
        ds, coords, metrics = datasets_grid_metric("C")
        grid = Grid(
            ds,
            coords=coords,
            metrics=metrics,
            padding=padding_init,
            autoparse_metadata=False,
        )

        if funcname == "cumint":
            # cumint needs a padding
            kwargs = dict(padding="fill")
        else:
            kwargs = dict()

        func = getattr(grid, funcname)

        with pytest.raises(ValueError, match="Did not find single matching dimension"):
            func(ds.tracer.mean("xt"), "X", **kwargs)

        with pytest.raises(ValueError, match="Did not find single matching dimension"):
            func(ds.tracer.mean("xt"), ["X", "Y", "Z"], **kwargs)
