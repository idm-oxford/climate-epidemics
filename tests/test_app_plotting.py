"""Unit tests for the _plotting module of the app subpackage."""

import io
import itertools
from datetime import timedelta
from unittest.mock import patch

import dask
import holoviews as hv
import holoviews.testing as hvt
import netCDF4  # noqa (avoids warning https://github.com/pydata/xarray/issues/7259)
import numpy as np
import numpy.testing as npt
import pandas as pd
import panel as pn
import pytest
import xarray as xr
import xarray.testing as xrt
from bokeh.models import LinearAxis
from geopy.exc import GeocoderUnavailable
from geopy.location import Location

import climepi  # noqa
import climepi.app._components as app_components
import climepi.app._plotting as app_plotting
from climepi import epimod
from climepi.app._background import SessionTask
from climepi.app._code import Format, Variable
from climepi.testing.fixtures import generate_dataset

dask.config.set(scheduler="synchronous")  # enforce synchronous scheduler

POOLED = app_plotting._POOLED
SEPARATE = app_plotting._SEPARATE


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

    with patch("climepi.app._components.geocode", side_effect=geocode):
        yield


original_plot_map = climepi.ClimEpiDatasetAccessor.plot_map


def _plot_map(self, *args, **kwargs):
    # Draw maps without rasterizing, which fails in debug mode.
    return original_plot_map(self, *args, **{**kwargs, "rasterize": False})


@pytest.fixture(autouse=True)
def unrasterized_maps():
    """Draw maps without rasterizing, in the app and in recorded code alike."""
    with patch.object(climepi.ClimEpiDatasetAccessor, "plot_map", new=_plot_map):
        yield


def _settings(**overrides):
    # Plot settings, with defaults for a yearly time series at a named location (within
    # the grid of generate_dataset, which covers longitudes near 0).
    return {
        "plot_type": "time series",
        "data_var": "temperature",
        "location_string": "Lords",
        "location_selection": "all",
        "temporal_scope": "yearly",
        "year_range": (2000, 2005),
        "scenario": None,
        "model": None,
        "realization": None,
        "scenario_mode": POOLED,
        "model_mode": POOLED,
        "realization_mode": POOLED,
        "ensemble_stat": "mean",
        "uncertainty_level": 90,
        "fit_trend": True,
        **overrides,
    }


def _display(**overrides):
    # Display options, with the defaults of the climate data tab.
    return {
        "group_colors": app_plotting._BY_SOURCE,
        "color_range": app_plotting._AUTOMATIC,
        "color_min": None,
        "color_max": None,
        "colormap": app_plotting._AUTOMATIC,
        "mask_ocean": True,
        "mask_lakes": True,
        "y_min": None,
        "y_max": None,
        **overrides,
    }


def _yearly(extra_dims=None):
    # Six years of yearly data (2000 to 2005), enough to fit a trend.
    first = generate_dataset(extra_dims=extra_dims)
    later = first.assign_coords(time=first.time + timedelta(days=3 * 365))
    later["time_bnds"] = first.time_bnds + timedelta(days=3 * 365)
    return xr.concat([first, later], dim="time", data_vars="minimal")


def _cities(extra_dims):
    # Six years of yearly data for two places, with names for the ensemble's values.
    ds = _yearly(extra_dims)
    places = [ds.climepi.sel_geo(name) for name in ("SCG", "Lords")]
    ds = xr.concat(
        places, "location", data_vars="minimal", coords="different", compat="equals"
    )
    return ds.assign_coords(
        {dim: [f"{dim}{index}" for index in range(ds.sizes[dim])] for dim in extra_dims}
    )


def _monthly(extra_dims=None):
    # Monthly data for two whole years (2000 and 2001), with time bounds rebuilt from
    # the times.
    first = generate_dataset(frequency="monthly", extra_dims=extra_dims)
    first = first.sel(time="2000").drop_vars("time_bnds")
    later = first.assign_coords(time=first.time + timedelta(days=365))
    both = xr.concat([first, later], dim="time", data_vars="minimal")
    return both.bounds.add_missing_bounds(axes="T")


def _daily(days):
    # Daily data of ones from 1 January 2000, e.g. for a whole month or year.
    ds = generate_dataset(frequency="daily", random=False).isel(time=[0] * days)
    time = ds.time.values[0].replace(month=1, day=1) + np.array(
        [timedelta(days=day) for day in range(days)]
    )
    ds = ds.assign_coords(time=("time", time, ds.time.attrs))
    ds["time_bnds"] = (
        ("time", "bnds"),
        np.stack([time - timedelta(hours=12), time + timedelta(hours=12)], axis=1),
    )
    return ds


def _plot(ds, display=None, **settings):
    # Prepare and draw a plot as the app does.
    plotter = app_plotting._Plotter(ds, _settings(**settings))
    output = app_plotting._get_view_func(plotter, _display(**(display or {})))
    return plotter, output


@pytest.mark.parametrize("plot_type", ["time series", "variance decomposition"])
def test_plot_dates_missing_from_standard_calendar(plot_type):
    """
    Test plots over time of data with dates that the standard calendar lacks.

    Daily data in a 360-day calendar (with 29 February 2001 and 30 February) are
    refused with a suggestion, rather than failing once drawn, and their monthly
    averages are plotted.
    """
    time = xr.date_range(
        "2001-01-01", periods=720, freq="D", calendar="360_day", use_cftime=True
    )
    ds = xr.Dataset(
        {"temperature": (("time", "realization"), np.ones((720, 3)))},
        coords={"time": time, "realization": [0, 1, 2]},
    )
    # As in data opened from a file, which xcdat reads the calendar from.
    ds.time.encoding.update(calendar="360_day", units="days since 2001-01-01")
    with pytest.raises(ValueError, match="in a 360_day calendar, have dates"):
        _plot(ds, plot_type=plot_type, temporal_scope="daily", year_range=(2001, 2002))
    _, output = _plot(
        ds, plot_type=plot_type, temporal_scope="monthly", year_range=(2001, 2002)
    )
    pn.Row(output.view).get_root()


def _shown(output):
    # The HoloViews object shown in a plot view.
    return output.view.select(pn.pane.HoloViews)[0].object


def _labels(plot):
    # Labels of the elements of an overlay.
    return {element.label for element in plot}


def _map_values(plot):
    # Values drawn on a map (or each map of a HoloMap), without its coastlines and
    # other features, which HoloViews cannot compare.
    maps = plot.items() if isinstance(plot, hv.HoloMap) else [((), plot)]
    return {key: overlay.get(0).dimension_values(2) for key, overlay in maps}


def _check_code(ds, plotter, output):
    # Run the recorded code, checking it gives the app's data and plot.
    namespace = {"ds": ds}
    imports = "\n".join(output.record.packages)
    exec(imports + "\n" + output.record.code("ds", "ds_plot"), namespace)
    xrt.assert_identical(namespace["ds_plot"], plotter._ds)
    plot, shown = namespace["plot"], _shown(output)
    if plotter.plot_type == "map":
        npt.assert_equal(_map_values(plot), _map_values(shown))
    else:
        hvt.assert_element_equal(plot, shown)


@pytest.mark.parametrize("temporal", ["daily", "monthly", "yearly"])
@pytest.mark.parametrize("spatial", ["single", "list", "grid"])
@pytest.mark.parametrize("ensemble", ["single", "multiple"])
@pytest.mark.parametrize("scenario", ["single", "multiple"])
@pytest.mark.parametrize("model", ["single", "multiple"])
def test_get_scope_dict(temporal, spatial, ensemble, scenario, model):
    """Unit test for the _get_scope_dict function."""
    ds = generate_dataset(
        frequency=temporal,
        extra_dims={
            "realization": 3 if ensemble == "multiple" else 1,
            "scenario": 2 if scenario == "multiple" else 1,
            "model": 2 if model == "multiple" else 1,
        },
    )
    if spatial == "single":
        ds = ds.isel(lat=[0], lon=[0])
    elif spatial == "list":
        ds = ds.climepi.sel_geo(["Lords", "SCG"])
    assert app_plotting._get_scope_dict(ds) == {
        "temporal": temporal,
        "spatial": spatial,
        "ensemble": ensemble,
        "scenario": scenario,
        "model": model,
    }


def test_get_scope_dict_unusable_data():
    """Test that _get_scope_dict rejects data the app cannot plot."""
    ds = generate_dataset(data_var="temperature", frequency="monthly")
    for unusable in (ds.isel(lat=[]), ds.isel(time=[]), ds.drop_vars("lon")):
        with pytest.raises(ValueError, match="nonempty time coordinate"):
            app_plotting._get_scope_dict(unusable)
    # A time series without latitude and longitude is for one place.
    series = ds.isel(lat=0, lon=0).drop_vars(["lat", "lon", "lat_bnds", "lon_bnds"])
    assert app_plotting._get_scope_dict(series)["spatial"] == "single"
    with pytest.raises(ValueError, match="No climate or suitability variables"):
        app_plotting._get_scope_dict(ds.drop_vars("temperature"))
    single = ds.isel(time=[0]).drop_vars("time_bnds")
    assert app_plotting._get_scope_dict(single)["temporal"] == "yearly"
    assert app_plotting._get_scope_dict(ds.isel(time=[0]))["temporal"] == "monthly"
    hourly = ds.drop_vars("time_bnds").assign_coords(
        time=xr.date_range("2000-01-01", periods=ds.sizes["time"], freq="h")
    )
    with pytest.raises(ValueError, match="daily, monthly or yearly"):
        app_plotting._get_scope_dict(hourly)
    weekly = ds.drop_vars("time_bnds").assign_coords(
        time=xr.date_range("2000-01-01", periods=ds.sizes["time"], freq="7D")
    )
    with pytest.raises(ValueError, match="about every 7 days"):
        app_plotting._get_scope_dict(weekly)
    # Yearly data may skip years.
    gappy = generate_dataset().isel(time=[0, 2])
    assert app_plotting._get_scope_dict(gappy)["temporal"] == "yearly"


class TestPlotter:
    """Unit tests for the _Plotter class."""

    def test_init(self):
        """Test the __init__ method, which rejects unsupported plot types."""
        ds = generate_dataset()
        plotter = app_plotting._Plotter(ds, _settings())
        assert plotter.plot_type == "time series"
        assert plotter.steps == []
        with pytest.raises(ValueError, match="Unsupported plot type: pie"):
            app_plotting._Plotter(ds, _settings(plot_type="pie"))

    def test_prepare(self):
        """Test the prepare method, which records each step it applies."""
        ds = generate_dataset(
            data_var=["temperature", "precipitation"],
            frequency="monthly",
            extra_dims={"realization": [0, 1, 2], "model": ["a", "b"]},
        )
        plotter = app_plotting._Plotter(
            ds, _settings(year_range=(2000, 2000), realization=[1], model_mode=SEPARATE)
        )
        plotter.prepare()
        assert [step.code() for step in plotter.steps] == [
            '[["temperature", "lat_bnds", "lon_bnds", "time_bnds"]]',
            '.climepi.sel_geo("Lords", lon=-0.1728, lat=51.5294)',
            '.sel(time=slice("2000", "2000"))',
            ".sel(realization=1)",
            ".climepi.yearly_average(drop_incomplete=True)",
            ".compute()",
        ]
        expected = (
            ds[["temperature", "lat_bnds", "lon_bnds", "time_bnds"]]
            .climepi.sel_geo("Lords", lon=-0.1728, lat=51.5294)
            .sel(time="2000", realization=1)
            .climepi.yearly_average()
        )
        xrt.assert_identical(plotter._ds, expected.compute())
        assert plotter._separate == ["model"]
        assert plotter._pooled == []
        assert plotter._method == "direct"
        # Preparing again does nothing.
        plotter.prepare()
        assert len(plotter.steps) == 6

    def test_prepare_monthly_average(self):
        """Test averaging daily data to monthly values."""
        ds = _daily(31).isel(lat=[0], lon=[0])
        plotter, output = _plot(
            ds, temporal_scope="monthly", year_range=(2000, 2000), location_string=""
        )
        assert plotter.steps[-2].method == "climepi.monthly_average"
        _check_code(ds, plotter, output)

    @pytest.mark.parametrize("location", ["all", "SCG"])
    def test_prepare_location_list(self, location):
        """Test selecting a location from a list, or keeping all of them."""
        ds = generate_dataset().climepi.sel_geo(["Lords", "SCG"])
        plotter = app_plotting._Plotter(
            ds, _settings(location_selection=location, year_range=(2000, 2002))
        )
        plotter.prepare()
        selected = [step for step in plotter.steps if "location" in step.kwargs]
        assert len(selected) == (location != "all")
        assert ("location" in plotter._ds.dims) == (location == "all")

    def test_prepare_single_point_and_map(self):
        """Test that single points and maps need no location, unlike grid series."""
        point = generate_dataset().isel(lat=[0], lon=[0])
        for ds, plot_type in ((point, "time series"), (generate_dataset(), "map")):
            plotter = app_plotting._Plotter(
                ds, _settings(plot_type=plot_type, location_string="")
            )
            plotter.prepare()
            assert not any("sel_geo" in step.method for step in plotter.steps)
        plotter = app_plotting._Plotter(
            generate_dataset(), _settings(location_string=" ")
        )
        with pytest.raises(ValueError, match="Enter a location"):
            plotter.prepare()

    @pytest.mark.parametrize(
        "frequency,dtype", [("yearly", float), ("monthly", float), ("yearly", bool)]
    )
    def test_difference_between_years(self, frequency, dtype):
        """Test mapping the difference between two years, averaging if needed."""
        dims = {"realization": 3}
        ds = (
            generate_dataset(extra_dims=dims, dtype=dtype)
            if frequency == "yearly"
            else _monthly(dims)
        )
        plotter, output = _plot(
            ds,
            plot_type="map",
            temporal_scope="difference between years",
            year_range=(2000, 2001),
        )
        yearly = ds.climepi.yearly_average() if frequency == "monthly" else ds
        temperature = yearly.temperature.astype(float)
        expected = temperature.sel(time="2001").squeeze(
            "time", drop=True
        ) - temperature.sel(time="2000").squeeze("time", drop=True)
        npt.assert_allclose(
            plotter._ds.temperature,
            expected.mean("realization").transpose(*plotter._ds.temperature.dims),
        )
        methods = [step.method for step in plotter.steps]
        assert ("climepi.yearly_average" in methods) == (frequency == "monthly")
        assert ("astype" in methods) == (dtype is bool)
        _check_code(ds, plotter, output)
        for years in ((2000, 2000), (2000, 2003)):
            with pytest.raises(ValueError, match="two different years"):
                _plot(
                    ds,
                    plot_type="map",
                    temporal_scope="difference between years",
                    year_range=years,
                )
        if frequency == "monthly":
            # The monthly fixture ends in March 2001, so 2001 cannot be compared.
            with pytest.raises(ValueError, match="Left out 2001.*cover fully"):
                _plot(
                    generate_dataset(frequency="monthly"),
                    plot_type="map",
                    temporal_scope="difference between years",
                    year_range=(2000, 2001),
                )

    def test_incomplete_periods_left_out(self):
        """Test that years and months the data do not cover are left out, noted."""
        ds = generate_dataset(frequency="monthly").climepi.sel_geo("SCG")
        plotter, output = _plot(ds, location_string="", year_range=(2000, 2001))
        assert plotter._ds.time.dt.year.values.tolist() == [2000]
        assert output.view[1].object == (
            "Left out 2001, which the data do not fully cover."
        )
        _check_code(ds, plotter, output)
        # With a place found, both are noted.
        _, output = _plot(
            generate_dataset(frequency="monthly"), year_range=(2000, 2001)
        )
        assert output.view[1].object == (
            f"Location found: Lords ({app_components.OPENSTREETMAP_CREDIT})<br>"
            "Grid cell plotted: 88.75° N, 0.00° E<br>"
            "Left out 2001, which the data do not fully cover."
        )
        # Data covering no whole month or year are explained.
        days = generate_dataset(frequency="daily").isel(lat=[0], lon=[0])
        for scope, period in (("yearly", "year"), ("monthly", "month")):
            with pytest.raises(
                ValueError,
                match=f"do not fully cover any {period}. Choose a finer temporal",
            ):
                _plot(days, temporal_scope=scope, year_range=(2000, 2000))

    def test_difference_without_time_bounds(self):
        """Test the difference between years for data without time bounds."""
        ds = generate_dataset().drop_vars("time_bnds")
        plotter, output = _plot(
            ds,
            plot_type="map",
            temporal_scope="difference between years",
            year_range=(2000, 2002),
        )
        assert not any(step.method == "drop_vars" for step in plotter.steps)
        _check_code(ds, plotter, output)

    @pytest.mark.parametrize(
        "frequency,temporal_scope,realizations,settings,method",
        [
            ("yearly", "yearly", 1, {}, "polyfit"),
            ("yearly", "yearly", 1, {"fit_trend": False}, "direct"),
            ("yearly", "yearly", 1, {"year_range": (2000, 2003)}, "direct"),
            ("monthly", "yearly", 1, {}, "direct"),  # only three years
            ("monthly", "monthly", 1, {}, "direct"),
            ("yearly", "yearly", 3, {}, "direct"),
            ("yearly", "yearly", 3, {"realization_mode": SEPARATE}, "direct"),
            ("yearly", "yearly", 3, {"realization": [1]}, "polyfit"),
        ],
    )
    def test_internal_variability_method(
        self, frequency, temporal_scope, realizations, settings, method
    ):
        """Test that only yearly series of one realization are fitted, if asked."""
        ds = (
            _yearly({"realization": realizations})
            if frequency == "yearly"
            else generate_dataset(
                frequency="monthly", extra_dims={"realization": realizations}
            )
        )
        plotter = app_plotting._Plotter(
            ds, _settings(temporal_scope=temporal_scope, **settings)
        )
        plotter.prepare()
        assert plotter._method == method

    @pytest.mark.parametrize(
        "values,expected",
        [
            (None, None),
            ([2, 0], [0, 2]),
            ([1], 1),
            ([0, 1, 2], None),
        ],
    )
    def test_select_values(self, values, expected):
        """Test selecting some, one or all values of a dimension, in data order."""
        ds = _yearly({"realization": 3}).climepi.sel_geo("SCG")
        plotter, _ = _plot(ds, location_string="", realization=values)
        selections = [
            step.kwargs["realization"]
            for step in plotter.steps
            if step.method == "sel" and "realization" in step.kwargs
        ]
        assert selections == ([] if expected is None else [expected])
        with pytest.raises(ValueError, match="Select at least one of the realizations"):
            _plot(ds, location_string="", realization=[])

    @pytest.mark.parametrize(
        "dataset,mode,stat,expected",
        [
            ("pooled", POOLED, "std", "direct"),
            ("fitted", POOLED, "upper", "polyfit"),
            ("monthly", POOLED, "mean", "squeezed"),
            ("monthly", POOLED, "std", "error"),
            ("difference", POOLED, "std", "difference error"),
            ("no realization", POOLED, "mean", "unchanged"),
            ("pooled", SEPARATE, "mean", "separate"),
        ],
    )
    def test_map_statistics(self, dataset, mode, stat, expected):
        """Test mapping ensemble statistics, computed or estimated where possible."""
        ds = {
            "pooled": lambda: _yearly({"realization": [0, 1, 2]}),
            "fitted": lambda: _yearly({"realization": 1}),
            "difference": lambda: _yearly({"realization": 1}),
            "monthly": lambda: generate_dataset(
                frequency="monthly", extra_dims={"realization": 1}
            ),
            "no realization": lambda: generate_dataset(frequency="monthly"),
        }[dataset]()
        settings = _settings(
            plot_type="map",
            realization_mode=mode,
            ensemble_stat=stat,
            temporal_scope={
                "monthly": "monthly",
                "difference": "difference between years",
            }.get(dataset, "yearly"),
        )
        plotter = app_plotting._Plotter(ds, settings)
        if expected.endswith("error"):
            # Even long yearly data have no trend left once differenced.
            message = (
                "cannot be mapped for a difference"
                if expected == "difference error"
                else "needs yearly data"
            )
            with pytest.raises(ValueError, match=message):
                plotter.prepare()
            return
        output = app_plotting._get_view_func(plotter, _display())
        methods = [step.method for step in plotter.steps]
        if expected in ("direct", "polyfit"):
            index = methods.index("climepi.ensemble_stats")
            assert plotter.steps[index].kwargs == {
                "internal_variability_method": expected
            }
            assert plotter.steps[index + 1].kwargs == {"stat": stat}
        else:
            assert "climepi.ensemble_stats" not in methods
        assert ("squeeze" in methods) == (expected == "squeezed")
        assert ("realization" in plotter._ds.dims) == (expected == "separate")
        _check_code(ds, plotter, output)

    def test_no_data(self):
        """Test that a selection without data is explained."""
        ds = generate_dataset()
        ds["temperature"] = ds["temperature"] * np.nan
        with pytest.raises(ValueError, match="no data to plot"):
            _plot(ds, plot_type="map")

    def test_render_shows_address(self):
        """Test that the address found, and the grid cell plotted, are shown."""
        _, output = _plot(generate_dataset(), year_range=(2000, 2002))
        assert output.view[1].object == (
            f"Location found: Lords ({app_components.OPENSTREETMAP_CREDIT})<br>"
            "Grid cell plotted: 88.75° N, 0.00° E"
        )
        _, output = _plot(generate_dataset().isel(lat=[0], lon=[0]))
        assert not output.view.select(pn.pane.HTML)

    def test_place_search_unavailable(self):
        """Test that an unavailable place search is explained."""
        with (
            patch(
                "climepi.app._components.geocode",
                side_effect=GeocoderUnavailable("Service down"),
            ),
            pytest.raises(RuntimeError, match="The place search is unavailable"),
        ):
            _plot(generate_dataset(), location_string="Lords")

    def test_coordinates(self):
        """Test plotting at coordinates, which are not credited to OpenStreetMap."""
        plotter, output = _plot(
            generate_dataset(), location_string="51.5, -0.2", year_range=(2000, 2002)
        )
        assert plotter.steps[1].kwargs == {"lon": -0.2, "lat": 51.5}
        assert output.view[1].object == "Grid cell plotted: 88.75° N, 0.00° E"

    def test_coordinates_outside_area(self):
        """Test that coordinates outside the area of the data are refused."""
        ds = generate_dataset().drop_vars("lat_bnds")
        ds = ds.assign_coords(lat=np.arange(50, 54), lon=[0, 1.875, 356.25, 358.125])
        with pytest.raises(ValueError, match="10.00° N, 0.00° E\\) is outside"):
            _plot(ds, location_string="10, 0")

    @pytest.mark.parametrize(
        "south,place,inside",
        [
            (50, "Lords", True),
            (50, "SCG", False),  # outside the latitudes
            (-30, "Gabba", False),  # inside the latitudes, outside the longitudes
        ],
    )
    def test_place_outside_grid(self, south, place, inside):
        """
        Test that a place outside the area of the data is refused.

        On a regional grid (with longitudes near 0, from 0 to 360), the nearest cell to
        a place outside it would be at the grid's edge.
        """
        ds = generate_dataset()
        ds = ds.assign_coords(
            lat=np.arange(south, south + 4), lon=[0, 1.875, 356.25, 358.125]
        ).drop_vars("lat_bnds")
        if inside:
            _, output = _plot(ds, location_string=place)
            assert output.view[1].object == (
                f"Location found: Lords ({app_components.OPENSTREETMAP_CREDIT})<br>"
                "Grid cell plotted: 52.00° N, 0.00° E"
            )
        else:
            with pytest.raises(
                ValueError, match=f"place found \\({place}\\) is outside"
            ):
                _plot(ds, location_string=place)

    @pytest.mark.parametrize(
        "axis,center,bounds,inside",
        [
            ("lat", 51.0, [50.5, 51.5], True),
            ("lat", 40.0, [39.5, 40.5], False),
            ("lon", 0.0, [359.0, 1.0], True),  # bounds crossing 0 degrees east
            ("lon", 10.0, [9.0, 11.0], False),
        ],
    )
    def test_place_outside_single_row(self, axis, center, bounds, inside):
        """
        Test that a place outside a grid with one latitude or longitude is refused.

        The single row or column of cells reaches as far as the width of its bounds
        from its center (Lords, at 51.53 degrees north and 0.17 west, is inside), and
        any distance without them.
        """
        ds = generate_dataset().isel({axis: [0]}).assign_coords({axis: [center]})
        ds[f"{axis}_bnds"] = ds[f"{axis}_bnds"].copy(data=[bounds])
        if inside:
            _plot(ds, location_string="Lords")
        else:
            with pytest.raises(ValueError, match="place found \\(Lords\\) is outside"):
                _plot(ds, location_string="Lords")
        no_bounds = ds.drop_vars(f"{axis}_bnds")
        assert app_plotting._grid_reach(no_bounds, axis) == np.inf

    @pytest.mark.parametrize("frequency", ["daily", "yearly"])
    def test_time_series_with_one_timestamp(self, frequency):
        """Plot a single annual point from either daily data or an annual result."""
        ds = (
            _daily(365) if frequency == "daily" else generate_dataset(random=False)
        ).isel(lat=[0], lon=[0])
        plotter, output = _plot(ds, display={"y_min": 0}, year_range=(2000, 2000))
        plot = _shown(output)
        assert isinstance(plot, hv.Scatter)
        npt.assert_allclose(plot.dimension_values("temperature"), [1.0])
        plot_options = plot.opts.get("plot").kwargs
        assert plot_options["xlim"][0] < plot_options["xlim"][1]
        assert plot_options["ylim"] == (0, None)
        # The notebook draws the point as the app does, other than the widened range.
        code = output.record.code("ds", "ds_plot")
        assert f'color="{app_plotting._TRAJECTORY_COLOR}"' in code
        assert "size=81" in code
        _check_code(ds, plotter, output)

    @pytest.mark.parametrize("dims", [None, {"model": ["a", "b"]}])
    def test_boolean_suitability_time_series(self, dims):
        """
        Test plotting boolean suitability over time, for one model or pooled models.

        climepi plots the booleans that the app selects as 0 and 1, with the
        suitability's own label rather than that of the temperature it was found from,
        and the recorded code reproduces the plot.
        """
        climate = _monthly(dims).isel(lat=[0], lon=[0])
        climate["temperature"].attrs = {"long_name": "Temperature", "units": "°C"}
        data_var = "Binary suitability"
        model = epimod.SuitabilityModel(
            temperature_range=(0, 0.5), suitability_var_name=data_var
        )
        ds = model.run(climate)
        plotter, output = _plot(
            ds, data_var=data_var, temporal_scope="monthly", year_range=(2000, 2001)
        )
        _check_code(ds, plotter, output)
        root = output.view.get_root()
        assert "Suitability" in {
            axis.axis_label for axis in root.select({"type": LinearAxis})
        }
        assert plotter._ds[data_var].dtype == bool

    @pytest.mark.parametrize("scenarios,legend", [(2, True), (12, False)])
    def test_time_series_with_one_timestamp_ensemble(self, scenarios, legend):
        """
        Test a single timestamp of an ensemble, with realizations pooled.

        Each realization is a point, with a color for each scenario plotted separately
        (and a legend if there are few), rather than a realization chosen with a widget.
        """
        ds = _yearly({"scenario": scenarios, "realization": 3}).climepi.sel_geo("SCG")
        plotter, output = _plot(
            ds,
            location_string="",
            year_range=(2000, 2000),
            scenario_mode=SEPARATE,
        )
        plot = _shown(output)
        assert isinstance(plot, hv.NdOverlay) and len(plot) == scenarios
        assert all(
            isinstance(points, hv.Scatter) and len(points) == 3 for points in plot
        )
        assert plot.opts.get("plot").kwargs.get("show_legend", True) == legend
        assert not output.view.select(pn.widgets.Widget)
        _check_code(ds, plotter, output)
        # With nothing plotted separately, the realizations are points of one color.
        plotter, output = _plot(
            ds.isel(scenario=0), location_string="", year_range=(2000, 2000)
        )
        plot = _shown(output)
        assert isinstance(plot, hv.Scatter) and len(plot) == 3
        _check_code(ds.isel(scenario=0), plotter, output)

    @pytest.mark.parametrize(
        "extra_dims,settings,labels",
        [
            # Nothing varies, and too few years to fit a trend.
            (None, {"year_range": (2000, 2002)}, None),
            # One realization, with a fitted trend.
            (
                {"realization": 1},
                {},
                {"Internal variability", "Mean", "Example trajectory"},
            ),
            # Pooled models and realizations.
            (
                {"model": 2, "realization": 3},
                {},
                {
                    "Model uncertainty",
                    "Internal variability",
                    "Mean",
                    "Example trajectory",
                },
            ),
            # Separate scenarios, with pooled realizations.
            (
                {"scenario": ["ssp1", "ssp2"], "realization": 3},
                {"scenario_mode": SEPARATE},
                {
                    "Internal variability",
                    "Mean (ssp1)",
                    "Example trajectory (ssp1)",
                    "Mean (ssp2)",
                    "Example trajectory (ssp2)",
                },
            ),
            # Separate realizations, with nothing pooled.
            ({"realization": 2}, {"realization_mode": SEPARATE}, {"0", "1"}),
        ],
    )
    def test_time_series(self, extra_dims, settings, labels):
        """Test time series of each kind, and that their code reproduces them."""
        ds = _yearly(extra_dims).climepi.sel_geo("SCG")
        plotter, output = _plot(ds, location_string="", **settings)
        plot = _shown(output)
        if labels is None:
            assert isinstance(plot, hv.Curve)
        else:
            assert labels <= _labels(plot)
        _check_code(ds, plotter, output)

    def test_uncertainty_level(self):
        """Test that an uncertainty level other than 90% is passed on."""
        ds = _yearly({"realization": 1}).climepi.sel_geo("SCG")
        plotter, output = _plot(ds, location_string="", uncertainty_level=80)
        band = output.record.recipe.layers[0][-1]
        assert band.kwargs["uncertainty_level"] == 80
        _check_code(ds, plotter, output)
        grid = _yearly({"realization": 1})
        plotter, _ = _plot(grid, plot_type="map", uncertainty_level=50)
        stats = [s for s in plotter.steps if s.method == "climepi.ensemble_stats"]
        assert stats[0].kwargs["uncertainty_level"] == 50

    def test_time_series_line_styles(self):
        """Test that a few separate groups are drawn in a loop, by line style."""
        ds = _yearly({"scenario": ["ssp1", "ssp2"], "realization": 3})
        ds = ds.climepi.sel_geo("SCG")
        plotter, output = _plot(
            ds,
            display={"y_min": 0, "y_max": 2},
            location_string="",
            scenario_mode=SEPARATE,
        )
        recipe = output.record.recipe
        assert recipe.layers == []
        assert output.record.packages == ("import holoviews as hv",)
        assert "\n".join(recipe.code("ds_plot")) == (
            "plot = hv.Overlay()\n"
            'for scenario, line_dash in [("ssp1", "solid"), ("ssp2", "dashed")]:\n'
            "    ds_group = ds_plot.sel(scenario=scenario)\n"
            "    plot *= ds_group.climepi.plot_uncertainty_interval_decomposition(\n"
            '        internal_variability_method="direct",\n'
            '        kwargs_baseline={"label": f"Mean ({scenario})", '
            '"line_dash": line_dash},\n'
            "    )\n"
            '    plot *= ds_group.rename({"realization": "example realization"})'
            ".climepi.plot_time_series(\n"
            '        label=f"Example trajectory ({scenario})",\n'
            '        color="#1759a6",\n'
            "        line_dash=line_dash,\n"
            "    )\n"
            'plot = plot.opts(legend_position="top_left", title="SCG", ylim=(0, 2))\n'
            "plot"
        )
        assert _labels(_shown(output)) >= {"Mean (ssp1)", "Example trajectory (ssp2)"}
        _check_code(ds, plotter, output)

    def test_time_series_group_colors(self):
        """Test coloring each separate group, with its band, in its own color."""
        ds = _yearly({"scenario": ["ssp1", "ssp2"], "realization": 3})
        ds = ds.climepi.sel_geo("SCG")
        plotter, output = _plot(
            ds,
            display={"group_colors": app_plotting._BY_GROUP},
            location_string="",
            scenario_mode=SEPARATE,
        )
        loop = output.record.recipe.loop
        assert loop.names == ["scenario", "color"]
        assert loop.values == [("ssp1", "#1f77b4"), ("ssp2", "#ff7f0e")]
        band, trajectory = loop.layers[0][-1], loop.layers[1][-1]
        assert band.kwargs["color"] == Variable("color")
        assert band.kwargs["label"] == Format("Uncertainty interval ({scenario})")
        assert trajectory.kwargs["line_dash"] == "dashed"
        assert "Uncertainty interval (ssp2)" in _labels(_shown(output))
        _check_code(ds, plotter, output)
        # Lines of a few groups, with nothing pooled, are colored too.
        single = ds.isel(realization=[0, 1])
        plotter, output = _plot(
            single,
            display={"group_colors": app_plotting._BY_GROUP},
            location_string="",
            scenario_mode=SEPARATE,
            realization_mode=SEPARATE,
        )
        loop = output.record.recipe.loop
        assert loop.names == ["scenario", "realization", "color"]
        assert loop.layers[0][-1].kwargs == {
            "label": Format("{scenario}, {realization}"),
            "color": Variable("color"),
        }
        _check_code(single, plotter, output)

    def test_time_series_many_groups(self):
        """Test that many separate groups are drawn alike, without their own labels."""
        ds = _yearly({"scenario": 2, "realization": 5}).climepi.sel_geo("SCG")
        plotter, output = _plot(ds, location_string="", realization_mode=SEPARATE)
        loop = output.record.recipe.loop
        assert loop.names == ["realization"]  # scenarios are pooled
        assert len(loop.values) == 5
        band, trajectory = loop.layers[0][-1], loop.layers[1][-1]
        assert band.kwargs["kwargs_baseline"] == {"label": "Mean", "line_dash": "solid"}
        assert trajectory.kwargs["label"] == "Example trajectory"
        _check_code(ds, plotter, output)
        # With nothing pooled, one call draws all the lines.
        single = ds.sel(scenario=0)
        plotter, output = _plot(single, location_string="", realization_mode=SEPARATE)
        assert [layer[-1].kwargs for layer in output.record.recipe.layers] == [
            {"by": ["realization"], "legend": False, "color": "#1759a6"}
        ]
        assert isinstance(_shown(output), hv.NdOverlay)
        _check_code(single, plotter, output)
        # Colored by group, they take repeating colors.
        many = _yearly({"realization": 12}).climepi.sel_geo("SCG")
        plotter, output = _plot(
            many,
            display={"group_colors": app_plotting._BY_GROUP},
            location_string="",
            realization_mode=SEPARATE,
        )
        assert [layer[-1].kwargs for layer in output.record.recipe.layers] == [
            {"by": ["realization"], "legend": False}
        ]
        _check_code(many, plotter, output)

    def test_variance_decomposition(self):
        """Test variance decomposition plots, and the selections they need."""
        ds = _yearly({"model": 2, "realization": 3}).climepi.sel_geo("SCG")
        plotter, output = _plot(
            ds, location_string="", plot_type="variance decomposition"
        )
        plot = _shown(output)
        assert isinstance(plot, hv.Layout)
        assert not plot.opts["shared_axes"]
        _check_code(ds, plotter, output)
        fitted = _yearly({"realization": 1}).climepi.sel_geo("SCG")
        _, output = _plot(
            fitted, location_string="", plot_type="variance decomposition"
        )
        npt.assert_allclose(
            _shown(output)
            .NdOverlay.II.data[("Internal variability",)]
            .data["Internal variability"],
            1,
        )
        with pytest.raises(ValueError, match="at least two timestamps"):
            _plot(
                ds.isel(time=[0]),
                location_string="",
                plot_type="variance decomposition",
                year_range=(2000, 2000),
            )
        with pytest.raises(ValueError, match="Nothing varies"):
            _plot(
                generate_dataset(frequency="monthly").climepi.sel_geo("SCG"),
                location_string="",
                plot_type="variance decomposition",
                temporal_scope="monthly",
            )

    @pytest.mark.parametrize("location", ["all", "SCG"])
    @pytest.mark.parametrize(
        "separate,level", [((), 90), (("scenario",), 80), (("scenario", "model"), 90)]
    )
    def test_uncertainty_intervals_file(self, location, separate, level):
        """
        Test saving the uncertainty intervals plotted, for each group and place.

        The intervals are those that climepi gives for each group on its own.
        """
        ds = _cities({"scenario": 2, "model": 2, "realization": 3})
        plotter, _ = _plot(
            ds,
            location_selection=location,
            uncertainty_level=level,
            **{f"{dim}_mode": SEPARATE for dim in separate},
        )
        assert plotter.decomposes_uncertainty
        assert plotter.uncertainty_file_name == "climepi_uncertainty_intervals.csv"
        table = pd.read_csv(io.BytesIO(plotter.uncertainty_file()))
        assert list(table.columns[: len(separate)]) == list(separate)
        places = ["SCG", "Lords"] if location == "all" else [location]
        values = [ds[dim].values.tolist() for dim in separate]
        assert len(table) == 6 * len(places) * 2 ** len(separate)
        for *group, place in itertools.product(*values, places):
            selection = dict(zip(separate, group, strict=True), location=place)
            rows = table[(table[list(selection)] == pd.Series(selection)).all(axis=1)]
            expected = ds.sel(selection).climepi.uncertainty_interval_decomposition(
                "temperature", uncertainty_level=level
            )
            for name in expected.level.values:
                npt.assert_allclose(rows[name], expected.temperature.sel(level=name))
            npt.assert_allclose(rows["lat"], ds.lat.sel(location=place))
            assert rows["time"].tolist() == [str(time) for time in ds.time.values]

    @pytest.mark.parametrize("location", ["all", "SCG"])
    def test_variance_decomposition_file(self, location):
        """Test saving the variance decomposition plotted, for each place."""
        ds = _cities({"scenario": 2, "realization": 3})
        plotter, _ = _plot(
            ds, location_selection=location, plot_type="variance decomposition"
        )
        assert plotter.decomposes_uncertainty
        assert plotter.uncertainty_file_name == "climepi_variance_decomposition.csv"
        table = pd.read_csv(io.BytesIO(plotter.uncertainty_file()))
        places = ["SCG", "Lords"] if location == "all" else [location]
        assert len(table) == 6 * len(places)
        for place in places:
            rows = table[table["location"] == place]
            for name, fraction in (("variance", False), ("fraction", True)):
                expected = ds.sel(location=place).climepi.variance_decomposition(
                    "temperature", fraction=fraction
                )
                for source in ("internal", "model", "scenario"):
                    npt.assert_allclose(
                        rows[f"{source}_{name}"],
                        expected.temperature.sel(source=source),
                    )

    def test_uncertainty_file_from_trend(self):
        """Test saving intervals estimated from a trend, as in the plot."""
        ds = _yearly().climepi.sel_geo("SCG")
        plotter, _ = _plot(ds)
        assert plotter.decomposes_uncertainty
        table = pd.read_csv(io.BytesIO(plotter.uncertainty_file()))
        expected = ds.climepi.uncertainty_interval_decomposition(
            "temperature", internal_variability_method="polyfit"
        )
        npt.assert_allclose(
            table["internal_upper"], expected.temperature.sel(level="internal_upper")
        )
        plotter, _ = _plot(ds, fit_trend=False)
        assert not plotter.decomposes_uncertainty

    @pytest.mark.parametrize(
        "display,temporal_scope,expected",
        [
            ({}, "yearly", {"clim": "automatic"}),
            ({"color_range": app_plotting._FULL}, "yearly", {}),
            (
                {"color_range": app_plotting._CUSTOM, "color_min": 0, "color_max": 2},
                "yearly",
                {"clim": (0, 2)},
            ),
            (
                {"color_range": app_plotting._FULL},
                "difference between years",
                {"cmap": "RdBu_r", "symmetric": True},
            ),
            (
                {"color_range": app_plotting._CUSTOM, "color_min": -1, "color_max": 1},
                "difference between years",
                {"clim": (-1, 1), "cmap": "RdBu_r"},
            ),
            (
                {"colormap": "viridis", "mask_lakes": False},
                "difference between years",
                {"clim": "automatic", "mask_lakes": False},
            ),
            (
                {"colormap": "Blues", "mask_ocean": False},
                "yearly",
                {"clim": "automatic", "cmap": "Blues", "mask_ocean": False},
            ),
        ],
    )
    def test_map_display_options(self, display, temporal_scope, expected):
        """Test that display options become plot_map arguments."""
        ds = generate_dataset()
        plotter, output = _plot(
            ds,
            display=display,
            plot_type="map",
            temporal_scope=temporal_scope,
            year_range=(2000, 2002),
        )
        if expected.get("clim") == "automatic":
            expected["clim"] = plotter._automatic_color_range(
                symmetric=temporal_scope == "difference between years"
            )
        if temporal_scope == "difference between years":
            expected["title"] = "Change from 2000 to 2002"
        assert output.record.recipe.layers[0][-1].kwargs == expected
        _check_code(ds, plotter, output)

    def test_automatic_color_range(self):
        """Test that the automatic color range leaves out Antarctica."""
        ds = generate_dataset(random=False)  # latitudes -90, -88.75, 88.75 and 90
        ds["temperature"] = ds.temperature.where(ds.lat > 0, -50.0).copy()
        ds["temperature"].loc[{"lat": 90}] = 30.0
        ds["temperature"].loc[{"lat": 88.75}] = 10.0
        plotter, _ = _plot(ds, plot_type="map")
        assert plotter._automatic_color_range(symmetric=False) == (10.0, 30.0)
        assert plotter._automatic_color_range(symmetric=True) == (-30.0, 30.0)
        # Percentiles are rounded to three significant figures.
        ds["temperature"].loc[{"lat": 90}] = 12.34567
        plotter, _ = _plot(ds, plot_type="map")
        assert plotter._automatic_color_range(symmetric=False) == (10.0, 12.3)
        # Without a range north of 60° S, the full range is used.
        ds["temperature"].loc[{"lat": 90}] = 10.0
        plotter, output = _plot(ds, plot_type="map")
        assert plotter._automatic_color_range(symmetric=False) is None
        assert output.record.recipe.layers[0][-1].kwargs == {}
        antarctic = ds.isel(lat=[0, 1])
        plotter, output = _plot(antarctic, plot_type="map")
        assert plotter._automatic_color_range(symmetric=False) is None

    def test_color_limits(self):
        """Test the range a custom color range starts from."""
        ds = generate_dataset(random=False)  # latitudes -90, -88.75, 88.75 and 90
        plotter, _ = _plot(ds, plot_type="map")
        assert plotter.color_limits() is None  # constant values
        ds["temperature"] = ds.temperature.where(ds.lat > 0, -50.0).copy()
        plotter, _ = _plot(ds, plot_type="map")
        assert plotter.color_limits() == (-50.0, 1.0)  # constant north of 60° S
        ds["temperature"].loc[{"lat": 90}] = 30.0
        plotter, _ = _plot(ds, plot_type="map")
        assert plotter.color_limits() == plotter._automatic_color_range(symmetric=False)

    @pytest.mark.parametrize(
        "extra_dims,settings,expected",
        [
            (None, {}, {}),
            (
                {"realization": 3},
                {"ensemble_stat": "var"},
                {
                    "title": "Ensemble variance",
                    "clabel": "Variance of temperature (°C²)",
                },
            ),
            (
                {"realization": 3},
                {"ensemble_stat": "lower", "uncertainty_level": 80},
                {"title": "Ensemble 10th percentile"},
            ),
            (
                {"realization": 1},
                {"year_range": (2000, 2005)},
                {"title": "Ensemble mean (estimated from trends)"},
            ),
            (
                {"realization": 3},
                {"ensemble_stat": "upper", "uncertainty_level": 66},
                {"title": "Ensemble 83rd percentile"},
            ),
            (
                {"realization": 3},
                {"temporal_scope": "difference between years"},
                {
                    "title": "Ensemble mean, change from 2000 to 2002",
                    "clabel": "Change in temperature (°C)",
                },
            ),
            (
                {"realization": 3},
                {"temporal_scope": "difference between years", "ensemble_stat": "var"},
                {
                    "title": "Ensemble variance, change from 2000 to 2002",
                    "clabel": "Variance of change in temperature (°C²)",
                },
            ),
        ],
    )
    def test_map_labels(self, extra_dims, settings, expected):
        """Test map titles naming the statistic and years, and color bar labels."""
        ds = _yearly(extra_dims)
        ds["temperature"].attrs = {"long_name": "Temperature", "units": "°C"}
        settings = {"year_range": (2000, 2002), **settings}
        plotter, output = _plot(ds, plot_type="map", **settings)
        kwargs = output.record.recipe.layers[0][-1].kwargs
        labels = {key: kwargs[key] for key in ("title", "clabel") if key in kwargs}
        assert labels == expected
        _check_code(ds, plotter, output)

    @pytest.mark.parametrize(
        "number,expected",
        [
            (1, "1st"),
            (2, "2nd"),
            (3, "3rd"),
            (4, "4th"),
            (11, "11th"),
            (12, "12th"),
            (13, "13th"),
            (21, "21st"),
            (22.0, "22nd"),
            (83, "83rd"),
            (2.5, "2.5th"),
        ],
    )
    def test_ordinal(self, number, expected):
        """Test the _ordinal function, which names the percentiles in map titles."""
        assert app_plotting._ordinal(number) == expected

    @pytest.mark.parametrize(
        "units,expected",
        [
            ("°C", "°C²"),
            ("K", "K²"),
            ("mm/day", "mm²/day²"),
            ("kg m-2 s-1", "(kg m-2 s-1)²"),
            ("m.s-1", "(m.s-1)²"),
            ("m/s2", "(m/s2)²"),
        ],
    )
    def test_squared_units(self, units, expected):
        """Test the _squared_units function, which labels maps of variances."""
        assert app_plotting._squared_units(units) == expected

    def test_time_series_titles(self):
        """Test that time series are titled by place, or else by coordinates."""
        ds = generate_dataset(random=False).isel(lat=[0], lon=[0])
        _, output = _plot(ds, year_range=(2000, 2002))
        assert output.record.recipe.post[0].kwargs["title"] == "90.00° S, 0.00° E"
        point = ds.climepi.sel_geo("SCG").assign_coords(location="51.75° N, 1.25° W")
        _, output = _plot(point, location_string="", year_range=(2000, 2002))
        assert output.record.recipe.post[0].kwargs["title"] == "51.75° N, 1.25° W"
        with pytest.raises(ValueError, match="y-axis minimum below the maximum"):
            _plot(point, display={"y_min": 2, "y_max": 1}, location_string="")

    @pytest.mark.parametrize("limits", [(None, 1), (2, 1)])
    def test_map_custom_range_errors(self, limits):
        """Test that an incomplete or reversed custom color range is explained."""
        display = {
            "color_range": app_plotting._CUSTOM,
            "color_min": limits[0],
            "color_max": limits[1],
        }
        with pytest.raises(ValueError, match="minimum below the maximum"):
            _plot(generate_dataset(), display=display, plot_type="map")

    @pytest.mark.parametrize(
        "plot_type,dims,settings",
        [
            ("time series", {"scenario": 2, "model": 2, "realization": 3}, {}),
            (
                "time series",
                {"scenario": 2, "model": 2, "realization": 3},
                {"model_mode": SEPARATE, "scenario": [1]},
            ),
            ("time series", {"model": 2}, {"temporal_scope": "monthly"}),
            ("variance decomposition", {"scenario": 2, "realization": 3}, {}),
            (
                "map",
                {"scenario": ["a", "b"], "realization": 3},
                {"scenario_mode": SEPARATE},
            ),
            (
                "map",
                {"model": ["m1", "m2"], "realization": [0, 1, 2]},
                {"realization_mode": SEPARATE},
            ),
        ],
    )
    def test_recorded_code_reproduces_plots(self, plot_type, dims, settings):
        """Test that the recorded code reproduces the app's data and plot."""
        ds = _monthly(dims)
        if plot_type != "map":
            ds = ds.climepi.sel_geo("Lords")
        plotter, output = _plot(
            ds,
            plot_type=plot_type,
            location_string="",
            year_range=(2000, 2001),
            **settings,
        )
        _check_code(ds, plotter, output)


class TestPlotController:
    """Unit tests for the _PlotController class."""

    @pytest.mark.parametrize("ds_provided", [True, False])
    def test_init(self, ds_provided):
        """Unit test for the __init__ method."""
        ds_in = generate_dataset(frequency="monthly") if ds_provided else None
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        for attr, value in [
            ("plot_type", "map" if ds_provided else None),
            ("data_var", "temperature" if ds_provided else None),
            ("location_string", ""),
            ("location_selection", None),
            ("temporal_scope", "yearly" if ds_provided else None),
            ("year_range", (2000, 2001) if ds_provided else None),
            ("scenario", []),
            ("model", []),
            ("realization", []),
            ("ensemble_stat", "mean"),
            ("uncertainty_level", 90),
            ("fit_trend", True),
            ("color_range", app_plotting._AUTOMATIC),
            ("plot_generated", False),
            ("plot_status", "Plot not yet generated"),
            ("_ds_base", ds_in),
            ("plot_record", None),
        ]:
            assert getattr(plot_controller, attr) == value, attr
        assert len(plot_controller.view) == 0
        assert len(plot_controller.controls) == (1 if ds_provided else 0)
        assert not plot_controller.display_controls.visible
        full = app_plotting._PlotController(ds_in=ds_in, automatic_color_range=False)
        assert full.color_range == app_plotting._FULL

    @pytest.mark.parametrize("ds_option", ["provide", "replace", "remove"])
    def test_initialize(self, ds_option):
        """Unit test for the initialize method."""
        plot_controller = app_plotting._PlotController()
        if ds_option in ["replace", "remove"]:
            plot_controller.initialize(generate_dataset(frequency="monthly"))
            plot_controller.param.trigger("plot_initiator")
            plot_controller.colormap = "Blues"
            assert len(plot_controller.view) == 1
            assert plot_controller.plot_record is not None
        if ds_option == "remove":
            plot_controller.initialize()
            assert plot_controller._ds_base is None
            assert len(plot_controller.controls) == 0
        else:
            ds_new = generate_dataset(data_var="precipitation", frequency="daily")
            plot_controller.initialize(ds_new)
            assert plot_controller._ds_base is ds_new
            assert plot_controller.data_var == "precipitation"
            assert plot_controller.year_range == (2000, 2000)
            plot_controller._location_finder.value = "Tokyo"
            assert plot_controller.location_string == "Tokyo"
            assert len(plot_controller.controls) == 1
        assert len(plot_controller.view) == 0
        assert plot_controller.plot_record is None
        assert plot_controller.colormap == app_plotting._AUTOMATIC

    @pytest.mark.parametrize("single", ["lat", "lon"])
    def test_maps_of_single_rows(self, single):
        """
        Test that maps are not offered for a grid with a single latitude or longitude.

        HoloViews cannot draw a single row or column of cells. Time series are offered.
        """
        ds = generate_dataset(data_var="temperature").isel({single: [1]})
        plot_controller = app_plotting._PlotController(ds)
        assert plot_controller.param.plot_type.objects == [
            "time series",
            "variance decomposition",
        ]

    @pytest.mark.parametrize(
        "temporal,spatial,dims",
        [
            ("daily", "list", {}),
            ("monthly", "grid", {"scenario": 2, "model": 2, "realization": 3}),
            ("yearly", "list", {"realization": 3}),
        ],
    )
    def test_initialize_params(self, temporal, spatial, dims):
        """Unit test for the _initialize_params method."""
        ds_in = generate_dataset(
            data_var=["precipitation", "temperature"],
            frequency=temporal,
            extra_dims=dims or None,
        )
        if temporal == "yearly":
            ds_in = ds_in.isel(time=ds_in.time.dt.year.isin([2000, 2002]))
        if spatial == "list":
            ds_in = ds_in.climepi.sel_geo(["Lords", "SCG"])
        plot_controller = app_plotting._PlotController(ds_in)
        assert plot_controller.plot_type == (
            "map" if spatial == "grid" else "time series"
        )
        assert plot_controller.data_var == "precipitation"
        assert plot_controller.temporal_scope == (
            "daily" if temporal == "daily" else "yearly"
        )
        for dim in ("scenario", "model", "realization"):
            values = ds_in[dim].values.tolist() if dim in dims else []
            assert getattr(plot_controller, dim) == values
            assert plot_controller.param[dim].precedence == (1 if dim in dims else -1)
            pooled = spatial != "grid" or dim == "realization"
            assert getattr(plot_controller, f"{dim}_mode") == (
                POOLED if pooled else SEPARATE
            )
            # How to show several values is asked if the plot type has a choice.
            assert plot_controller.param[f"{dim}_mode"].precedence == (
                1 if dim in dims and dim == "realization" else -1
            )
        if temporal == "yearly":
            assert plot_controller.year_range == (2000, 2002)
            assert plot_controller.param.year_range.step == 2
            assert plot_controller.param.temporal_scope.objects == ["yearly"]
        elif temporal == "monthly":
            assert plot_controller.param.year_range.step == 1
            assert plot_controller.param.temporal_scope.objects == [
                "yearly",
                "monthly",
                "difference between years",
            ]
        else:
            assert plot_controller.param.year_range.precedence == -1
            assert plot_controller.param.temporal_scope.objects == [
                "yearly",
                "monthly",
                "daily",
            ]
        if spatial == "list":
            assert plot_controller.param.location_selection.objects == [
                "all",
                "Lords",
                "SCG",
            ]
            assert plot_controller.param.location_selection.precedence == 1
        assert plot_controller.param.ensemble_stat.precedence == (
            1 if spatial == "grid" else -1
        )

    def test_one_year_monthly_dataset_defaults_to_monthly(self):
        """Keep native resolution as the default for a single year of monthly data."""
        dataset = generate_dataset(frequency="monthly").sel(time="2000")
        controller = app_plotting._PlotController(dataset)
        assert controller.temporal_scope == "monthly"
        assert controller.param.temporal_scope.objects == ["yearly", "monthly"]

    def test_update_ensemble_choices(self):
        """Test the ways of showing several values offered for each plot type."""
        ds = generate_dataset(extra_dims={"scenario": ["a", "b"], "realization": 2})
        plot_controller = app_plotting._PlotController(ds)
        assert plot_controller.scenario == ["a", "b"]
        assert plot_controller.param.scenario.objects == {"a": "a", "b": "b"}
        assert list(plot_controller.param.scenario_mode.names) == ["Separate maps"]
        assert list(plot_controller.param.realization_mode.names) == [
            "Ensemble statistic",
            "Separate maps",
        ]
        plot_controller.plot_type = "time series"
        assert plot_controller.scenario_mode == SEPARATE  # still available
        assert list(plot_controller.param.scenario_mode.names) == [
            "Uncertainty interval",
            "Separate lines",
        ]
        assert plot_controller.param.scenario_mode.precedence == 1
        plot_controller.scenario = ["b"]  # nothing to choose for one scenario
        assert plot_controller.param.scenario_mode.precedence == -1
        plot_controller.realization_mode = SEPARATE
        plot_controller.plot_type = "variance decomposition"
        assert plot_controller.realization_mode == POOLED  # reset
        assert plot_controller.param.realization_mode.precedence == -1
        plot_controller.initialize()
        plot_controller._update_ensemble_choices()  # nothing to do without data
        assert plot_controller.scenario_mode == POOLED

    def test_update_view(self):
        """
        Unit test for the _update_view method.

        The method is triggered through the "plot_initiator" event parameter.
        """
        ds_in = generate_dataset(frequency="monthly").climepi.sel_geo("SCG")
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        plot_controller.view.append("some_view")
        generating = []
        plot_controller.param.watch(
            lambda event: generating.append(event.new), "plot_generating"
        )

        plot_controller._generate_button.clicks += 1

        assert generating == [True, False]
        assert len(plot_controller.view) == 1
        _, output = _plot(ds_in, location_string="", year_range=(2000, 2001))
        hvt.assert_element_equal(
            plot_controller.view.select(pn.pane.HoloViews)[0].object, _shown(output)
        )
        assert plot_controller.plot_generated
        assert plot_controller.plot_status == "Plot generated"
        assert plot_controller.plot_record == output.record
        assert plot_controller.display_controls.visible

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

    def test_redraw(self):
        """Test that display options redraw the plot without generating it again."""
        plot_controller = app_plotting._PlotController(generate_dataset())
        plot_controller.colormap = "Blues"  # nothing shown yet
        assert len(plot_controller.view) == 0
        plot_controller.param.trigger("plot_initiator")
        plotter = plot_controller._plotter
        steps = list(plotter.steps)
        kwargs = plot_controller.plot_record.recipe.layers[0][-1].kwargs
        assert kwargs["cmap"] == "Blues"
        updates = []
        plot_controller.view.param.watch(updates.append, "objects")
        plot_controller.color_range = app_plotting._FULL
        assert plot_controller._plotter is plotter
        assert plotter.steps == steps
        # The plot shown is swapped in one update, never leaving the view empty.
        assert [len(event.new) for event in updates] == [1]
        assert "clim" not in plot_controller.plot_record.recipe.layers[0][-1].kwargs
        assert plot_controller.plot_generated

        # A custom range starts from the automatic one. Reversed ranges are explained,
        # keeping the plot.
        plot_controller.color_range = app_plotting._CUSTOM
        assert (plot_controller.color_min, plot_controller.color_max) == (
            plotter.color_limits()
        )
        assert plot_controller.param.color_min.precedence == 1
        plot_controller.color_min = -1
        view = plot_controller.view[0]
        with pytest.raises(ValueError, match="minimum below the maximum"):
            plot_controller.color_max = -2
        assert plot_controller.display_status.startswith("Could not update the plot")
        assert plot_controller.view[0] is view
        plot_controller.color_max = 2
        assert plot_controller.display_status == ""
        kwargs = plot_controller.plot_record.recipe.layers[0][-1].kwargs
        assert kwargs["clim"] == (-1, 2)

    def test_data_download(self, run_async):
        """
        Test downloading the data of the plot shown, as CSV or NetCDF for maps.

        The file is saved on a worker thread. A download started as the plot is replaced
        gets the data of the plot that was shown, while the download button releases
        the data of a plot no longer shown.
        """
        ds = _yearly({"realization": 2}).climepi.sel_geo("SCG")
        plot_controller = app_plotting._PlotController(ds)
        assert not plot_controller.data_download.visible
        assert not plot_controller.uncertainty_download.visible
        plot_controller.param.trigger("plot_initiator")
        download = plot_controller.data_download
        assert download.visible
        # The uncertainty by source is offered too, if the plot shows it.
        uncertainty = plot_controller.uncertainty_download
        assert uncertainty.visible
        file = run_async(uncertainty.callback())
        assert uncertainty.filename == "climepi_uncertainty_intervals.csv"
        assert "internal_upper" in pd.read_csv(file)
        data = plot_controller._plotter._ds
        make_file = download.make_file
        plot_controller._clear_view()  # as when the plot is generated again
        assert download.make_file is None and download.callback is None
        assert uncertainty.make_file is None and not uncertainty.visible
        name, file = run_async(make_file())
        assert name == "climepi_plot_data.csv"
        table = pd.read_csv(file, index_col=["realization", "time"])
        assert "time_bnds" not in table
        npt.assert_allclose(
            table["temperature"].to_numpy(),
            data.temperature.transpose("realization", "time").values.ravel(),
        )
        # Maps are saved as NetCDF.
        plot_controller.initialize(generate_dataset())
        assert not download.visible
        plot_controller.param.trigger("plot_initiator")
        assert not uncertainty.visible
        file = run_async(download.callback())
        assert download.filename == "climepi_plot_data.nc"
        assert not download.loading
        with xr.open_dataset(file, engine="h5netcdf") as saved:
            xrt.assert_allclose(
                saved.temperature, plot_controller._plotter._ds.temperature
            )

    def test_custom_range_without_limits(self):
        """Test that a custom range is asked for when the map has no range to start."""
        plot_controller = app_plotting._PlotController(generate_dataset(random=False))
        plot_controller.param.trigger("plot_initiator")
        plot_controller.color_range = app_plotting._CUSTOM
        assert plot_controller.color_min is None
        assert plot_controller.display_status == (
            "Enter a minimum and a maximum for the color range."
        )

    def test_display_options_reset_for_other_data(self):
        """
        Test that axis and color limits are reset for other data, and kept else.

        They are compared with the data of the last plot attempted, even if it failed.
        """
        ds = generate_dataset(data_var=["temperature", "precipitation"])
        plot_controller = app_plotting._PlotController(ds.climepi.sel_geo("SCG"))
        plot_controller.param.trigger("plot_initiator")
        plot_controller.param.update(y_min=0, y_max=30)
        plot_controller.year_range = (2000, 2001)
        plot_controller.param.trigger("plot_initiator")
        assert (plot_controller.y_min, plot_controller.y_max) == (0, 30)
        plot_controller.data_var = "precipitation"
        plot_controller.param.trigger("plot_initiator")
        assert (plot_controller.y_min, plot_controller.y_max) == (None, None)
        # Limits are also reset after a plot that failed, which leaves none shown.
        plot_controller.param.update(y_min=0, y_max=30)
        plot_controller.year_range = (2000, 2000)
        with (
            patch.object(
                app_plotting, "_get_view_func", side_effect=ValueError("No data")
            ),
            pytest.raises(ValueError, match="No data"),
        ):
            plot_controller.param.trigger("plot_initiator")
        assert plot_controller.plot_status == "Plot generation failed: No data"
        assert (plot_controller.y_min, plot_controller.y_max) == (0, 30)
        plot_controller.data_var = "temperature"
        plot_controller.param.trigger("plot_initiator")
        assert plot_controller.plot_generated
        assert (plot_controller.y_min, plot_controller.y_max) == (None, None)

        plot_controller = app_plotting._PlotController(ds)
        plot_controller.param.trigger("plot_initiator")
        plot_controller.param.update(
            color_range=app_plotting._CUSTOM, color_min=0, color_max=1
        )
        plot_controller.data_var = "precipitation"
        plot_controller.param.trigger("plot_initiator")
        assert plot_controller.color_range == app_plotting._AUTOMATIC
        assert (plot_controller.color_min, plot_controller.color_max) == (None, None)

    def test_redraw_runs_apart(self, server_document):
        """Test that redraws leave the session's buttons enabled, and queue up."""
        task = SessionTask()
        plot_controller = app_plotting._PlotController(generate_dataset(), task=task)
        plot_controller.param.trigger("plot_initiator")
        server_document.tick()
        first = plot_controller.view[0]
        plot_controller.colormap = "Blues"
        assert plot_controller._display_task.busy
        assert not task.busy and not plot_controller._generate_button.disabled
        # A change while redrawing applies once the redraw finishes.
        plot_controller.colormap = "plasma"
        assert plot_controller._redraw_pending
        server_document.tick()  # the first redraw finishes, and the next starts
        assert not plot_controller._redraw_pending
        server_document.tick()
        assert plot_controller.view[0] is not first
        kwargs = plot_controller.plot_record.recipe.layers[0][-1].kwargs
        assert kwargs["cmap"] == "plasma"
        # Nothing is redrawn once the controller is closed.
        plot_controller.close()
        plot_controller.colormap = "Blues"
        assert not plot_controller._display_task.busy

    def test_redraw_result_ignored_for_other_plot(self, server_document):
        """Test that a redraw is not shown once the plot drawn has been replaced."""
        plot_controller = app_plotting._PlotController(generate_dataset())
        plot_controller.param.trigger("plot_initiator")
        server_document.tick()
        record = plot_controller.plot_record
        plot_controller.colormap = "Blues"
        plot_controller._plotter = None
        server_document.tick()
        assert plot_controller.plot_record is record
        plot_controller.initialize(generate_dataset())
        plot_controller.param.trigger("plot_initiator")
        server_document.tick()
        plot_controller.param.update(color_min=2, color_max=1)
        server_document.tick()
        plot_controller.color_range = app_plotting._CUSTOM  # fails
        plot_controller._plotter = None
        server_document.tick()
        assert plot_controller.display_status == ""

    def test_update_display_precedence(self):
        """Test the display options offered for the plot shown."""
        plot_controller = app_plotting._PlotController(
            _yearly({"realization": 2}).climepi.sel_geo("SCG")
        )
        plot_controller.param.trigger("plot_initiator")
        assert plot_controller.display_controls.visible
        assert plot_controller.param.y_min.precedence == 1
        assert plot_controller.param.color_range.precedence == -1
        plot_controller.plot_type = "variance decomposition"
        plot_controller.param.trigger("plot_initiator")
        assert not plot_controller.display_controls.visible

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

        The method is triggered indirectly by changing the plot type or realization.
        """
        ds_in = generate_dataset(frequency="monthly", extra_dims={"realization": 2})
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        plot_controller.plot_type = "time series"
        assert plot_controller.param.location_string.precedence == 1
        assert plot_controller.param.location_selection.precedence == -1
        assert plot_controller.param.ensemble_stat.precedence == -1

        plot_controller.plot_type = "map"
        assert plot_controller.param.location_string.precedence == -1
        assert plot_controller.param.ensemble_stat.precedence == 1
        plot_controller.realization_mode = SEPARATE
        assert plot_controller.param.ensemble_stat.precedence == -1
        plot_controller.realization = [
            1
        ]  # a statistic is estimated for one realization
        assert plot_controller.param.ensemble_stat.precedence == 1

    def test_revert_plot_status(self):
        """
        Unit test for the _revert_plot_status method.

        The method is triggered indirectly by changing the plot settings.
        """
        ds_in = generate_dataset(
            data_var=["temperature", "precipitation"]
        ).climepi.sel_geo("Gabba")
        plot_controller = app_plotting._PlotController(ds_in=ds_in)
        plot_controller.param.trigger("plot_initiator")
        assert plot_controller.plot_generated

        plot_controller.uncertainty_level = 80
        assert not plot_controller.plot_generated
        assert plot_controller.plot_status == "Plot not yet generated"
        assert len(plot_controller.view) == 1  # the plot stays until replaced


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
