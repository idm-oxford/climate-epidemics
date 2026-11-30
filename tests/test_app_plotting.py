"""Unit tests for the _plotting module of the app subpackage."""

from unittest.mock import patch

import dask
import holoviews as hv
import netCDF4  # noqa (avoids warning https://github.com/pydata/xarray/issues/7259)
import numpy as np
import numpy.testing as npt
import panel as pn
import pytest
import xarray as xr
import xarray.testing as xrt
import holoviews.testing as hvt
from geopy.location import Location

import climepi  # noqa
import climepi.app._plotting as app_plotting
from climepi.testing.fixtures import generate_dataset

dask.config.set(scheduler="synchronous")  # enforce synchronous scheduler


@pytest.fixture(autouse=True)
def cache_cleanup():
    """Clean up the cache after each test."""
    pn.state.clear_caches()


@pytest.fixture(autouse=True)
def offline_geocoding():
    """Keep app plot tests independent of the OpenStreetMap geocoder."""
    coordinates = {
        "gabba": (-27.4858, 153.0381),
        "lords": (51.5294, -0.1728),
        "scg": (-33.8915, 151.2247),
    }

    def geocode(query, **kwargs):
        return Location(query, coordinates[query.lower()], {})

    with patch("climepi._core.geocode", side_effect=geocode):
        yield


original_plot_map = climepi.ClimEpiDatasetAccessor.plot_map


def _plot_map(self, *args, **kwargs):
    """
    Run dataset.climepi.plot_map method but imposing rasterize=False.

    This is needed because the default rasterize=True option seems to cause an error
    when in debug mode.
    """
    return original_plot_map(self, *args, **{**kwargs, "rasterize": False})


@pytest.mark.parametrize("temporal", ["daily", "monthly", "yearly"])
@pytest.mark.parametrize("spatial", ["single", "list", "grid"])
@pytest.mark.parametrize("ensemble", ["single", "multiple"])
@pytest.mark.parametrize("scenario", ["single", "multiple"])
@pytest.mark.parametrize("model", ["single", "multiple"])
def test_get_scope_dict(temporal, spatial, ensemble, scenario, model):
    """Unit test for the _get_scope_dict function."""
    ds = generate_dataset(
        data_var="temperature",
        frequency=temporal,
        extra_dims={"realization": 3, "scenario": 2, "model": 2},
    )
    if spatial == "single":
        ds = ds.isel(lat=0, lon=0)
    elif spatial == "list":
        ds = ds.climepi.sel_geo(["lords", "gabba"])
    if ensemble == "single":
        ds = ds.isel(realization=0, drop=True)
    if scenario == "single":
        ds = ds.isel(scenario=0)
    if model == "single":
        ds = ds.isel(model=[0])
    result = app_plotting._get_scope_dict(ds)
    expected = {
        "temporal": temporal,
        "spatial": spatial,
        "ensemble": ensemble,
        "scenario": scenario,
        "model": model,
    }
    assert result == expected


def test_get_view_func():
    """
    Unit test for the _get_view_func function.

    Since the function is a wrapper around the generate_plot method of the _Plotter
    class, we only check that the function returns the same result as applying the
    generate_plot method to a _Plotter instance.
    """
    ds = generate_dataset(data_var="temperature", frequency="monthly")
    plot_settings = {
        "plot_type": "time series",
        "data_var": "temperature",
        "temporal_scope": "monthly",
        "year_range": [2000, 2001],
        "location_string": "SCG",
        "realization": "not used",
        "ensemble_stat": "not used",
        "model": "not used",
        "scenario": "not used",
    }
    result = app_plotting._get_view_func(ds, plot_settings)

    # Check that the result is the same as the view attribute of a _Plotter instance
    # with the same inputs after calling the generate_plot method
    plotter = app_plotting._Plotter(ds_in=ds, plot_settings=plot_settings)
    plotter.generate_plot()
    expected = plotter.view
    result_plot = result.select(pn.pane.HoloViews)[0].object
    assert isinstance(result_plot, hv.Overlay)
    hvt.assert_element_equal(result_plot, expected.select(pn.pane.HoloViews)[0].object)
    # The geocoded address is shown under the plot.
    assert result[1].object == "Location found: SCG"


class TestPlotter:
    """Unit tests for the _Plotter class."""

    def test_init(self):
        """Unit test for the __init__ method."""
        ds_in = generate_dataset(
            data_var="temperature", frequency="monthly", extra_dims={"realization": 3}
        )
        plot_settings = {"swing": "miss"}
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        assert plotter.view is None
        xrt.assert_identical(plotter._ds_base, ds_in)
        assert plotter._scope_dict_base == {
            "temporal": "monthly",
            "spatial": "grid",
            "ensemble": "multiple",
            "scenario": "single",
            "model": "single",
        }
        assert plotter._plot_settings == plot_settings
        assert plotter._ds_plot is None

    @patch(
        "climepi.app._plotting.ClimEpiDatasetAccessor.plot_map",
        new=_plot_map,
    )
    @pytest.mark.parametrize(
        "plot_type",
        ["time series", "map", "variance decomposition", "unsupported_type"],
    )
    def test_generate_plot(self, plot_type):
        """Unit test for the generate_plot method."""
        ds_in = generate_dataset(
            data_var="temperature", frequency="monthly", extra_dims={"realization": 3}
        )
        plot_settings = {
            "plot_type": plot_type,
            "data_var": "temperature",
            "temporal_scope": "monthly",
            "year_range": [2000, 2001],
            "location_string": "SCG",
            "realization": "all",
            "model": "not used",
            "scenario": "not used",
            "ensemble_stat": "mean",
        }

        # Mock ds.climepi.plot_map to set rasterize=False (true causes failure )

        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        if plot_type == "unsupported_type":
            # Check error handling for unsupported plot type (patch _get_ds_plot to
            # avoid that method raising an error first)
            with patch.object(plotter, "_get_ds_plot", autospec=True):
                plotter._ds_plot = xr.Dataset()
                with pytest.raises(
                    ValueError, match="Unsupported plot type: unsupported_type"
                ):
                    plotter.generate_plot()
                return
        plotter.generate_plot()
        view_panel = plotter.view.select(pn.pane.HoloViews)[0]
        assert not view_panel.linked_axes
        assert view_panel.widget_location == "bottom"
        assert view_panel.center
        plot_obj = view_panel.object
        if plot_type == "map":
            assert isinstance(plot_obj, hv.HoloMap)
            assert plot_obj.kdims == [hv.Dimension("time")]
            plot_obj_last = plot_obj.last
            assert isinstance(plot_obj_last, hv.Overlay)
            assert plot_obj_last.keys() == [
                ("QuadMesh", "I"),
                ("Coastline", "I"),
                ("Borders", "I"),
                ("Ocean", "I"),
                ("Lakes", "I"),
            ]
        elif plot_type == "time series":
            assert isinstance(plot_obj, hv.Overlay)
            assert plot_obj.keys() == [
                ("Area", "Internal_variability"),
                ("Curve", "Mean"),
                ("Curve", "Example_trajectory"),
            ]
        elif plot_type == "variance decomposition":
            assert isinstance(plot_obj, hv.Layout)
            assert not plot_obj.opts["shared_axes"]
            assert (
                list(plot_obj.NdOverlay.I.data.keys())
                == list(plot_obj.NdOverlay.II.data.keys())
                == [
                    ("Internal variability",),
                    ("Model uncertainty",),
                    ("Scenario uncertainty",),
                ]
            )
            # Second fractional plot should show all variance being from internal
            # variability
            npt.assert_allclose(
                plot_obj.NdOverlay.II.data[("Internal variability",)].data[
                    "Internal variability"
                ],
                1,
            )
        else:
            raise ValueError("Unexpected plot type provided to test.")

    @pytest.mark.parametrize("frequency", ["daily", "yearly"])
    def test_time_series_with_one_timestamp(self, frequency):
        """Plot a single annual point from either daily data or an annual result."""
        dataset = generate_dataset(
            frequency=frequency,
            extra_dims={"scenario": 1, "model": 1, "realization": 1},
            random=False,
        ).isel(lat=[0], lon=[0])
        if frequency == "yearly":
            dataset = dataset.isel(time=[0])
        controller = app_plotting._PlotController(dataset)
        assert controller.temporal_scope == frequency

        controller.temporal_scope = "yearly"
        controller.param.trigger("plot_initiator")

        assert controller.plot_status == "Plot generated"
        scatter = controller.view.select(pn.pane.HoloViews)[0].object
        assert isinstance(scatter, hv.Scatter)
        assert len(scatter.dimension_values("time")) == 1
        npt.assert_allclose(scatter.dimension_values("temperature"), [1.0])
        left, right = scatter.opts.get("plot").kwargs["xlim"]
        assert left < right

    def test_short_single_realization_series_keeps_observed_values(self):
        """Draw the series without a fit when there are too few observations."""
        dataset = generate_dataset(frequency="monthly", extra_dims={"realization": 1})
        dataset = dataset.isel(time=slice(0, 2), lat=[0], lon=[0])
        controller = app_plotting._PlotController(dataset)
        controller.param.trigger("plot_initiator")

        plot = controller.view.select(pn.pane.HoloViews)[0].object
        assert isinstance(plot, hv.Curve)
        npt.assert_allclose(
            plot.dimension_values("temperature"), dataset.temperature.values.ravel()
        )

    def test_single_timestamp_variance_error(self):
        """Explain why a one-point selection cannot draw a variance series."""
        dataset = generate_dataset().isel(time=[0], lat=[0], lon=[0])
        controller = app_plotting._PlotController(dataset)
        controller.plot_type = "variance decomposition"
        with pytest.raises(ValueError, match="needs at least two timestamps"):
            controller.param.trigger("plot_initiator")

    def test_single_realization_change_map(self):
        """Keep the observed change when a change map has one ensemble member."""
        dataset = generate_dataset(extra_dims={"realization": 1}, random=False)
        controller = app_plotting._PlotController(dataset)
        controller.plot_type = "map"
        controller.temporal_scope = "difference between years"
        plotter = app_plotting._Plotter(dataset, controller.param.values())
        plotter._get_ds_plot()
        assert "time" not in plotter._ds_plot.dims
        assert "realization" not in plotter._ds_plot.dims
        npt.assert_allclose(plotter._ds_plot.temperature, 0)

    def test_get_ds_plot(self):
        """Unit test for the _get_ds_plot method."""
        ds_in = generate_dataset(
            data_var=["temperature", "precipitation"],
            frequency="monthly",
            extra_dims={
                "realization": [0, 1, 2],
                "model": ["a", "b"],
                "scenario": ["x", "y"],
            },
        )
        plot_settings = {
            "plot_type": "time series",
            "data_var": "temperature",
            "temporal_scope": "yearly",
            "year_range": [2000, 2000],
            "location_string": "SCG",
            "realization": 1,
            "model": "a",
            "scenario": "y",
            "ensemble_stat": "unused",
        }
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._get_ds_plot()
        xrt.assert_identical(
            plotter._ds_plot,
            ds_in[["temperature", "time_bnds", "lat_bnds", "lon_bnds"]]
            .climepi.sel_geo("SCG")
            .isel(time=ds_in.time.dt.year == 2000)
            .sel(realization=1, model="a", scenario="y")
            .climepi.yearly_average(),
        )

    def test_sel_data_var_ds_plot(self):
        """Unit test for the _sel_data_var_ds_plot method."""
        ds_in = generate_dataset(data_var=["temperature", "precipitation"])
        plot_settings = {"data_var": "precipitation"}
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._ds_plot = ds_in
        plotter._sel_data_var_ds_plot()
        xrt.assert_identical(
            plotter._ds_plot,
            ds_in[["precipitation", "time_bnds", "lat_bnds", "lon_bnds"]],
        )

    @pytest.mark.parametrize("plot_type", ["time series", "map", "fake type"])
    @pytest.mark.parametrize("spatial_scope_base", ["single", "list", "grid"])
    def test_spatial_index_ds_plot(self, plot_type, spatial_scope_base):
        """Unit test for the _spatial_index_ds_plot method."""
        ds_in = generate_dataset(data_var="temperature")
        if spatial_scope_base == "single":
            ds_in = ds_in.isel(lat=0, lon=0)
        elif spatial_scope_base == "list":
            ds_in = ds_in.climepi.sel_geo(["Lords", "SCG"])
        plot_settings = {
            "plot_type": plot_type,
            "location_selection": "Lords",  # only used for time series+list
            "location_string": "Gabba",  # only used for time series+grid
        }
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._ds_plot = ds_in
        if plot_type == "fake type" and spatial_scope_base == "grid":
            with pytest.raises(ValueError, match="Unsupported"):
                plotter._spatial_index_ds_plot()
            return
        plotter._spatial_index_ds_plot()
        if plot_type in ["time series", "fake type"] and spatial_scope_base == "single":
            xrt.assert_identical(plotter._ds_plot, ds_in)
        elif plot_type in ["time series", "fake type"] and spatial_scope_base == "list":
            xrt.assert_identical(plotter._ds_plot, ds_in.sel(location="Lords"))
        elif plot_type == "time series" and spatial_scope_base == "grid":
            xrt.assert_identical(plotter._ds_plot, ds_in.climepi.sel_geo("Gabba"))
        elif plot_type == "map":
            xrt.assert_identical(plotter._ds_plot, ds_in)
        else:
            raise ValueError(
                "Unexpected combination of plot_type and spatial_scope_base provided "
                f"to test: {plot_type}, {spatial_scope_base}"
            )

    @pytest.mark.parametrize("temporal_scope", ["yearly", "difference between years"])
    @pytest.mark.parametrize("year_range", [[2000, 2001], [2000, 2002], [2000, 2003]])
    def test_temporal_index_ds_plot(self, temporal_scope, year_range):
        """Unit test for the _temporal_index_ds_plot method."""
        ds_in = generate_dataset(data_var="temperature", frequency="yearly")
        assert list(ds_in.time.dt.year.values) == [2000, 2001, 2002]
        plot_settings = {"temporal_scope": temporal_scope, "year_range": year_range}
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._ds_plot = ds_in
        if temporal_scope == "difference between years" and year_range == [
            2000,
            2003,
        ]:
            with pytest.raises(ValueError, match="Only years in the dataset"):
                plotter._temporal_index_ds_plot()
            return
        plotter._temporal_index_ds_plot()
        if year_range == [2000, 2001]:
            xrt.assert_identical(plotter._ds_plot, ds_in.isel(time=[0, 1]))
        elif temporal_scope == "yearly" and year_range in [[2000, 2002], [2000, 2003]]:
            xrt.assert_identical(plotter._ds_plot, ds_in)
        elif temporal_scope == "difference between years" and year_range == [
            2000,
            2002,
        ]:
            xrt.assert_identical(plotter._ds_plot, ds_in.isel(time=[0, 2]))
        else:
            raise ValueError(
                "Unexpected combination of temporal_scope and year_range provided to "
                f"test: {temporal_scope}, {year_range}"
            )

    @pytest.mark.parametrize("dim", ["realization", "model", "scenario"])
    @pytest.mark.parametrize("scope_base", ["single", "multiple"])
    @pytest.mark.parametrize("sel_plot", ["single", "all"])
    def test_ensemble_model_scenario_index_ds_plot(self, dim, scope_base, sel_plot):
        """Select scenario, model and realization coordinates consistently."""
        ds_in = generate_dataset(
            data_var="temperature", extra_dims={dim: ["a", "b", "c"]}
        )
        if scope_base == "single":
            ds_in = ds_in.isel(**{dim: 0})
        plot_settings = dict.fromkeys(("model", "scenario", "realization"), "all")
        if sel_plot == "single":
            plot_settings[dim] = "b"
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._ds_plot = ds_in
        plotter._ensemble_index_ds_plot()
        expected = (
            ds_in.sel({dim: "b"})
            if scope_base == "multiple" and sel_plot == "single"
            else ds_in
        )
        xrt.assert_identical(plotter._ds_plot, expected)

    @pytest.mark.parametrize("temporal_scope", ["yearly", "difference between years"])
    @pytest.mark.parametrize("temporal_scope_base", ["monthly", "yearly"])
    def test_temporal_ops_ds_plot(self, temporal_scope, temporal_scope_base):
        """Unit test for the _temporal_ops_ds_plot method."""
        ds_in = generate_dataset(data_var="temperature", frequency=temporal_scope_base)
        if temporal_scope == "difference between years":
            ds_in = ds_in.isel(time=ds_in.time.dt.year.isin([2000, 2001]))
        plot_settings = {"temporal_scope": temporal_scope, "year_range": [2000, 2001]}
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._ds_plot = ds_in
        plotter._temporal_ops_ds_plot()
        if temporal_scope == "yearly" and temporal_scope_base == "monthly":
            xrt.assert_identical(plotter._ds_plot, ds_in.climepi.yearly_average())
        elif temporal_scope == "yearly" and temporal_scope_base == "yearly":
            xrt.assert_identical(plotter._ds_plot, ds_in)
        elif temporal_scope == "difference between years":
            assert "time" not in plotter._ds_plot
            assert "time_bnds" not in plotter._ds_plot
            ds_yearly = ds_in.climepi.yearly_average()
            npt.assert_equal(
                plotter._ds_plot["temperature"].values,
                ds_yearly.isel(time=1)["temperature"].values
                - ds_yearly.isel(time=0)["temperature"].values,
            )
        else:
            raise ValueError(
                "Unexpected combination of temporal_scope and temporal_scope_base "
                f"provided to test: {temporal_scope}, {temporal_scope_base}"
            )

    @pytest.mark.parametrize("plot_type", ["time series", "map"])
    @pytest.mark.parametrize(
        "ensemble_stat", ["mean", "std", "min", "max", "individual realization(s)"]
    )
    def test_ensemble_ops_ds_plot(self, plot_type, ensemble_stat):
        """Unit test for the _ensemble_ops_ds_plot method."""
        ds_in = generate_dataset(data_var="temperature", extra_dims={"realization": 3})
        plot_settings = {"plot_type": plot_type, "ensemble_stat": ensemble_stat}
        plotter = app_plotting._Plotter(ds_in=ds_in, plot_settings=plot_settings)
        plotter._ds_plot = ds_in
        plotter._ensemble_ops_ds_plot()
        if plot_type == "time series" or ensemble_stat == "individual realization(s)":
            xrt.assert_identical(plotter._ds_plot, ds_in)
        elif plot_type == "map":
            xrt.assert_identical(
                plotter._ds_plot, ds_in.climepi.ensemble_stats().sel(stat=ensemble_stat)
            )
        else:
            raise ValueError(
                "Unexpected combination of plot_type and ensemble_stat provided to "
                f"test: {plot_type}, {ensemble_stat}"
            )


class TestPlotController:
    """Unit tests for the _PlotController class."""

    @pytest.mark.parametrize("ds_provided", [True, False])
    def test_init(self, ds_provided):
        """Unit test for the __init__ method."""
        if ds_provided:
            ds_in = generate_dataset(data_var="temperature", frequency="monthly")
            plot_controller = app_plotting._PlotController(ds_in=ds_in)
        else:
            plot_controller = app_plotting._PlotController()
        for attr, value in [
            ("plot_type", "map" if ds_provided else None),
            ("data_var", "temperature" if ds_provided else None),
            ("location_string", ""),
            ("location_selection", None),
            ("temporal_scope", "yearly" if ds_provided else None),
            ("year_range", (2000, 2001) if ds_provided else None),
            ("scenario", None),
            ("model", None),
            ("realization", None),
            ("ensemble_stat", "mean" if ds_provided else None),
            ("plot_initiator", False),
            ("plot_generated", False),
            ("plot_status", "Plot not yet generated"),
            ("_ds_base", ds_in if ds_provided else None),
            (
                "_scope_dict_base",
                app_plotting._get_scope_dict(ds_in) if ds_provided else None,
            ),
        ]:
            assert getattr(plot_controller, attr) == value, (
                f"Unexpected value for {attr}: expected {value}, "
                f"got {getattr(plot_controller, attr)}"
            )
        assert len(plot_controller.view) == 0
        assert len(plot_controller.controls) == (1 if ds_provided else 0)

    @pytest.mark.parametrize("ds_option", ["provide", "replace", "remove"])
    def test_initialize(self, ds_option):
        """Unit test for the initialize method."""
        if ds_option in ["replace", "remove"]:
            ds_old = generate_dataset(data_var="temperature", frequency="monthly")
            plot_controller = app_plotting._PlotController(ds_in=ds_old)
            plot_controller.location_string = "SCG"
            plot_controller._update_view()
            assert len(plot_controller.view) == 1
        elif ds_option == "provide":
            plot_controller = app_plotting._PlotController()
        else:
            raise ValueError(f"Unexpected ds_option: {ds_option} provided to test.")
        if ds_option in ["provide", "replace"]:
            ds_new = generate_dataset(data_var="precipitation", frequency="daily")
            plot_controller.initialize(ds_new)
            assert plot_controller._ds_base is ds_new
            assert plot_controller._scope_dict_base == app_plotting._get_scope_dict(
                ds_new
            )
            assert plot_controller.data_var == "precipitation"
            assert plot_controller.year_range == (  # daily dataset has only one year
                2000,
                2000,
            )
            assert plot_controller.location_string == ""
            plot_controller._location_finder.value = "Tokyo"
            assert plot_controller.location_string == "Tokyo"
            assert len(plot_controller.controls) == 1
            assert plot_controller.controls[0][0].widgets is not None
            assert len(plot_controller.view) == 0
        elif ds_option == "remove":
            plot_controller.initialize()
            assert plot_controller._ds_base is None
            assert plot_controller._scope_dict_base is None
            assert len(plot_controller.controls) == 0
            assert len(plot_controller.view) == 0
        else:
            raise ValueError(f"Unexpected ds_option: {ds_option} provided to test.")

    @pytest.mark.parametrize(
        "temporal_scope_base,spatial_scope_base,scenario_scope_base,"
        "model_scope_base,ensemble_scope_base",
        [
            ("daily", "list", "single", "single", "single"),
            ("monthly", "grid", "multiple", "multiple", "multiple"),
            ("yearly", "list", "single", "single", "multiple"),
            ("fake option", "list", "single", "single", "single"),
            ("daily", "fake option", "single", "single", "single"),
            ("daily", "list", "fake option", "single", "single"),
            ("daily", "list", "single", "fake option", "single"),
            ("daily", "list", "single", "single", "fake option"),
        ],
    )
    def test_initialize_params(
        self,
        temporal_scope_base,
        spatial_scope_base,
        scenario_scope_base,
        model_scope_base,
        ensemble_scope_base,
    ):
        """Unit test for the _initialize_params method."""
        ds_in = generate_dataset(
            data_var=["precipitation", "temperature"],
            frequency=temporal_scope_base
            if temporal_scope_base != "fake option"
            else "daily",
            extra_dims={
                "scenario": 2 if scenario_scope_base == "multiple" else 1,
                "model": 2 if model_scope_base == "multiple" else 1,
                "realization": 3 if ensemble_scope_base == "multiple" else 1,
            },
        )
        if temporal_scope_base == "yearly":
            ds_in = ds_in.isel(time=ds_in.time.dt.year.isin([2000, 2002]))
        if spatial_scope_base == "list":
            ds_in = ds_in.climepi.sel_geo(["Lords", "SCG"])

        scope_dict = app_plotting._get_scope_dict(ds_in)

        if temporal_scope_base == "fake option":
            scope_dict["temporal"] = "fake option"
        if spatial_scope_base == "fake option":
            scope_dict["spatial"] = "fake option"
        if scenario_scope_base == "fake option":
            scope_dict["scenario"] = "fake option"
        if model_scope_base == "fake option":
            scope_dict["model"] = "fake option"
        if ensemble_scope_base == "fake option":
            scope_dict["ensemble"] = "fake option"

        plot_controller = app_plotting._PlotController()
        plot_controller._ds_base = ds_in
        plot_controller._scope_dict_base = scope_dict

        if "fake option" in [
            temporal_scope_base,
            spatial_scope_base,
            scenario_scope_base,
            model_scope_base,
            ensemble_scope_base,
        ]:
            with pytest.raises(ValueError, match="Unrecognised"):
                plot_controller._initialize_params()
            return

        plot_controller._initialize_params()

        for attr, value in [
            ("plot_type", "map" if spatial_scope_base == "grid" else "time series"),
            ("data_var", "precipitation"),
            ("location_string", ""),
            ("location_selection", "all" if spatial_scope_base == "list" else None),
            ("temporal_scope", "daily" if temporal_scope_base == "daily" else "yearly"),
            ("scenario", "all" if scenario_scope_base == "multiple" else None),
            ("model", "all" if model_scope_base == "multiple" else None),
            ("realization", "all" if ensemble_scope_base == "multiple" else None),
            ("ensemble_stat", "mean"),
        ]:
            assert getattr(plot_controller, attr) == value, (
                f"Unexpected value for {attr}: expected {value}, "
                f"got {getattr(plot_controller, attr)}"
            )
        if temporal_scope_base == "yearly":
            assert set(ds_in.time.dt.year.values) == {2000, 2002}
            assert plot_controller.year_range == (2000, 2002)
            assert plot_controller.param.year_range.step == 2
            assert plot_controller.param.temporal_scope.objects == ["yearly"]
        elif temporal_scope_base == "monthly":
            assert set(ds_in.time.dt.year.values) == {2000, 2001}
            assert plot_controller.year_range == (2000, 2001)
            assert plot_controller.param.year_range.step == 1
            # The map default for this gridded case adds a between-years option.
            assert plot_controller.param.temporal_scope.objects == [
                "yearly",
                "monthly",
                "difference between years",
            ]
        elif temporal_scope_base == "daily":
            assert set(ds_in.time.dt.year.values) == {2000}
            assert plot_controller.year_range == (2000, 2000)
            assert plot_controller.param.year_range.step == 1
            assert plot_controller.param.temporal_scope.objects == [
                "yearly",
                "monthly",
                "daily",
            ]
        else:
            raise ValueError(
                f"Unexpected temporal_scope_base: {temporal_scope_base} provided."
            )
        if spatial_scope_base == "list":
            assert plot_controller.param.location_selection.objects == [
                "all",
                "Lords",
                "SCG",
            ]
            assert plot_controller.param.location_selection.precedence == 1
            assert plot_controller.param.location_string.precedence == -1
        elif spatial_scope_base == "grid":
            assert plot_controller.param.location_selection.precedence == -1
            assert plot_controller.param.location_string.precedence == -1
        else:
            raise ValueError(
                f"Unexpected spatial_scope_base: {spatial_scope_base} provided."
            )
        assert plot_controller.param.ensemble_stat.precedence == (
            1 if spatial_scope_base == "grid" else -1
        )

    def test_one_year_monthly_dataset_defaults_to_monthly(self):
        """Keep native resolution as the default for a single year of monthly data."""
        dataset = generate_dataset(frequency="monthly").sel(time="2000")
        controller = app_plotting._PlotController(dataset)
        assert controller.temporal_scope == "monthly"
        assert controller.param.temporal_scope.objects == ["yearly", "monthly"]

    def test_update_view(self):
        """
        Unit test for the _update_view method.

        The method is triggered through the "plot_initiator" event parameter.
        """
        ds_in = generate_dataset(
            data_var="temperature", frequency="monthly"
        ).climepi.sel_geo("SCG")
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        plot_controller.view.append("some_view")
        generating = []
        plot_controller.param.watch(
            lambda event: generating.append(event.new), "plot_generating"
        )

        plot_controller.param.trigger("plot_initiator")

        assert generating == [True, False]
        assert len(plot_controller.view) == 1
        hvt.assert_element_equal(
            plot_controller.view.select(pn.pane.HoloViews)[0].object,
            app_plotting._get_view_func(
                ds_in=ds_in,
                plot_settings={
                    "plot_type": "time series",
                    "data_var": "temperature",
                    "temporal_scope": "yearly",
                    "year_range": [2000, 2001],
                    "location_selection": "not used",
                    "location_string": "not used",
                    "realization": "not used",
                    "ensemble_stat": "not used",
                    "model": "not used",
                    "scenario": "not used",
                },
            )
            .select(pn.pane.HoloViews)[0]
            .object,
        )
        assert plot_controller.plot_generated
        assert plot_controller.plot_status == "Plot generated"

        # Check that the view is reused if the plot has already been generated
        view = plot_controller.view[0]
        plot_controller.param.trigger("plot_initiator")
        assert plot_controller.view[0] is view

        # Check error handling
        plot_controller.initialize(ds_in)
        with patch(
            "climepi.app._plotting._get_view_func",
            side_effect=ValueError("Some error"),
        ):
            with pytest.raises(ValueError, match="Some error"):
                plot_controller.param.trigger("plot_initiator")
            assert len(plot_controller.view) == 0
            assert not plot_controller.plot_generated
            assert plot_controller.plot_status == "Plot generation failed: Some error"

    def test_update_variable_param_choices(self):
        """
        Unit test for the _update_variable_param_choices method.

        The method is triggered indirectly by changing the 'plot_type' parameter.
        """
        ds_in = generate_dataset(data_var="temperature", frequency="monthly")
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        assert plot_controller.plot_type == "map"  # default for gridded data
        plot_controller.plot_type = "time series"

        assert plot_controller.param.temporal_scope.objects == ["yearly", "monthly"]
        assert plot_controller.temporal_scope == "yearly"

        plot_controller.plot_type = "map"  # triggers _update_variable_param_choices
        assert plot_controller.param.temporal_scope.objects == [
            "yearly",
            "monthly",
            "difference between years",
        ]

        plot_controller.temporal_scope = "difference between years"
        plot_controller.plot_type = "variance decomposition"
        assert plot_controller.param.temporal_scope.objects == ["yearly", "monthly"]
        assert plot_controller.temporal_scope == "yearly"

    def test_update_precedence(self):
        """
        Unit test for the _update_precedence method.

        The method is triggered indirectly by changing the 'plot_type' parameter.
        """
        ds_in = generate_dataset(data_var="temperature", frequency="monthly")
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        plot_controller.plot_type = "time series"

        assert plot_controller.param.location_string.precedence == 1
        assert plot_controller.param.location_selection.precedence == -1
        assert plot_controller.param.ensemble_stat.precedence == -1

        plot_controller.plot_type = "map"  # triggers _update_precedence

        assert plot_controller.param.location_string.precedence == -1
        assert plot_controller.param.location_selection.precedence == -1
        assert plot_controller.param.ensemble_stat.precedence == 1

    def test_revert_plot_status(self):
        """
        Unit test for the _revert_plot_status method.

        The method is triggered indirectly by changing the 'data_var' parameter.
        """
        ds_in = generate_dataset(
            data_var=["temperature", "precipitation"]
        ).climepi.sel_geo("Gabba")
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        plot_controller.param.trigger("plot_initiator")

        assert plot_controller.plot_generated
        assert plot_controller.plot_status == "Plot generated"

        plot_controller.data_var = "precipitation"  # triggers _revert_plot_status
        assert not plot_controller.plot_generated
        assert plot_controller.plot_status == "Plot not yet generated"


def test_get_scope_dict_unusable_data():
    """Test that _get_scope_dict rejects data the app cannot plot."""
    ds = generate_dataset(data_var="temperature", frequency="monthly")
    with pytest.raises(ValueError, match="No climate or suitability variables"):
        app_plotting._get_scope_dict(ds.drop_vars("temperature"))
    single = ds.isel(time=[0]).drop_vars("time_bnds")
    assert app_plotting._get_scope_dict(single)["temporal"] == "yearly"
    hourly = ds.drop_vars("time_bnds").assign_coords(
        time=xr.date_range("2000-01-01", periods=ds.sizes["time"], freq="h")
    )
    with pytest.raises(ValueError, match="daily, monthly or yearly"):
        app_plotting._get_scope_dict(hourly)


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"plot_type": "time series", "location_string": " "}, "Enter a location"),
        ({"plot_type": "variance decomposition"}, "at least five timestamps"),
        ({"plot_type": "map", "ensemble_stat": "std"}, "Choose Mean"),
    ],
)
def test_plotter_explains_unplottable_selections(settings, match):
    """Test that the _Plotter class explains selections it cannot plot."""
    ds = generate_dataset(data_var="temperature", frequency="yearly")
    plot_settings = {
        "data_var": "temperature",
        "temporal_scope": "yearly",
        "year_range": [2000, 2001],
        "location_string": "SCG",
        "ensemble_stat": "mean",
        **settings,
    }
    if settings["plot_type"] == "variance decomposition":
        ds = ds.climepi.sel_geo("SCG")
    with pytest.raises(ValueError, match=match):
        app_plotting._get_view_func(ds, plot_settings)


def test_plotter_rejects_missing_data():
    """Test that the _Plotter class explains when a selection has no data."""
    ds = generate_dataset(data_var="temperature", frequency="yearly")
    ds["temperature"] = ds["temperature"] * np.nan
    plot_settings = {
        "plot_type": "map",
        "data_var": "temperature",
        "temporal_scope": "yearly",
        "year_range": [2000, 2001],
        "ensemble_stat": "mean",
    }
    with pytest.raises(ValueError, match="no data to plot"):
        app_plotting._get_view_func(ds, plot_settings)


def test_plot_result_ignored_after_settings_change(server_document):
    """Test that a plot is not shown if the settings changed while it was made."""
    ds = generate_dataset(data_var="temperature", frequency="monthly").climepi.sel_geo(
        "SCG"
    )
    plot_controller = app_plotting._PlotController(ds)
    plot_controller.param.trigger("plot_initiator")
    assert plot_controller.plot_generating
    plot_controller.year_range = (2000, 2000)
    server_document.tick()
    assert len(plot_controller.view) == 0
    assert not plot_controller.plot_generated
    assert not plot_controller.plot_generating
    assert plot_controller.plot_status == "Plot not yet generated"


def test_style_plot_widgets_keeps_dimension_labels():
    """Selectors keep their dimension names, which the pane uses to link them."""
    holomap = hv.HoloMap(
        {
            (location, model): hv.Curve([1, 2])
            for location in ["London", "Paris"]
            for model in ["gfdl-esm4", "canesm5"]
        },
        kdims=["location", "example model"],
    )
    pane = pn.pane.HoloViews(holomap, widget_layout=pn.Row)
    app_plotting._style_plot_widgets(pane.widget_box)
    widgets = list(pane.widget_box)
    assert [widget.label for widget in widgets] == ["location", "example model"]
    assert all(widget.width == 200 for widget in widgets)
    assert all(
        app_plotting._CAPITALIZED_LABEL_CSS in widget.stylesheets for widget in widgets
    )
