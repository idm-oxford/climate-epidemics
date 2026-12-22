"""Unit tests for the _summary module of the app subpackage."""

import dask
import numpy as np
import pytest
import xarray as xr

import climepi.app._summary as app_summary
from climepi.app._plotting import _get_scope_dict
from climepi.testing.fixtures import generate_dataset


def _summarize(ds):
    # Summarize a dataset, failing if any data are computed, and return its rows.
    def refuse_to_compute(*_args, **_kwargs):
        raise AssertionError("Data were computed")

    with dask.config.set(scheduler=refuse_to_compute):
        summary = app_summary.summarize_climate(ds.chunk(), _get_scope_dict(ds))
    assert summary.startswith("<dl><dt>") and summary.endswith("</dd></dl>")
    rows = summary.removeprefix("<dl><dt>").removesuffix("</dd></dl>")
    return dict(row.split("</dt><dd>") for row in rows.split("</dd><dt>"))


def _place(frequency="monthly", **coords):
    # Temperature and precipitation at one place, without other coordinates.
    ds = generate_dataset(
        data_var=["temperature", "precipitation"], frequency=frequency
    )
    ds["temperature"].attrs["units"] = "°C"
    ds["precipitation"].attrs["units"] = "mm/day"
    ds = ds[["temperature", "precipitation", "time_bnds"]].isel(lat=0, lon=0, drop=True)
    return ds.assign_coords(coords)


@pytest.mark.parametrize(
    "units,key",
    [("°C", "°c"), ("degrees_C", "degreesc"), ("mm day-1", "mmday-1"), (1, "1")],
)
def test_units_key(units, key):
    """Test writing units in a form to compare."""
    assert app_summary.units_key(units) == key


@pytest.mark.parametrize(
    "temperature,precipitation,warnings",
    [
        ("°C", "mm/day", []),
        ("degrees_Celsius", "mm day-1", []),
        (None, "", []),
        ("K", "mm/day", ["Convert temperature to °C", "it is in K,"]),
        ("°C", "kg m-2 s-1", ["Convert precipitation to mm/day", "in kg m-2 s-1,"]),
        ("K", "m", ["it is in K,", "it is in m,"]),
    ],
)
def test_climate_warning_units(temperature, precipitation, warnings):
    """Test warning of units that models do not use, but not of missing units."""
    ds = _place()
    for name, units in (("temperature", temperature), ("precipitation", precipitation)):
        del ds[name].attrs["units"]
        if units is not None:
            ds[name].attrs["units"] = units
    warning = app_summary.climate_warning(ds)
    assert bool(warning) == bool(warnings)
    for text in warnings:
        assert text in warning


def test_climate_warning_no_temperature():
    """Test warning of data that have no temperature variable."""
    warning = app_summary.climate_warning(_place().rename(temperature="tas"))
    assert "no variable named temperature" in warning


def test_load_point():
    """Test that only the coordinates of a single place are read."""
    point = _place(lat=("location", [51.75]), lon=("location", [-1.25])).chunk()
    places = _place(lat=("location", [1.0, 2.0]), lon=("location", [3.0, 4.0])).chunk()
    for ds, loaded in ((point, True), (places, False), (_place().chunk(), None)):
        assert app_summary.load_point(ds) is ds
        assert ds.temperature.chunks is not None
        if loaded is not None:
            assert (ds.lat.chunks is None) == loaded
            assert (ds.lon.chunks is None) == loaded


@pytest.mark.parametrize(
    "frequency,time",
    [
        ("yearly", "2000 to 2002, yearly (3 time steps)"),
        ("monthly", "2000-01 to 2001-03, monthly (15 time steps)"),
        ("daily", "2000-01-28 to 2000-02-08, daily (12 time steps)"),
    ],
)
def test_summarize_climate_time(frequency, time):
    """Test summarizing the times of data, at each temporal resolution."""
    assert _summarize(_place(frequency))["Time"] == time


def test_summarize_climate_one_time():
    """Test summarizing data with one time step, with and without its bounds."""
    ds = _place().isel(time=[0])
    assert _summarize(ds)["Time"] == "2000-01, monthly (1 time step)"
    ds = ds.drop_vars("time_bnds").assign_coords(time=[np.datetime64("2020-09-12")])
    assert _summarize(ds)["Time"] == "2020-09-12 (1 time step)"


@pytest.mark.parametrize(
    "lons,limits",
    [
        ([0, 90, 180, 270], "all longitudes"),
        (np.arange(0, 360, 0.1), "all longitudes"),
        ([-180, -90, 0, 90, 180], "all longitudes"),
        ([0, 90, 180, 270, 360], "all longitudes"),
        ([-10, 0, 10], "10.00° W to 10.00° E"),
        ([10, 0, -10], "10.00° W to 10.00° E"),
        ([170, 180, 190], "170.00° E to 170.00° W"),
        ([0, 5, 10, 350, 355], "10.00° W to 10.00° E"),
        ([0, 1], "0.00° E to 1.00° E"),
        ([358.75], "1.25° W to 1.25° W"),
        (np.array([0, 1], dtype="int8"), "0.00° E to 1.00° E"),
        (np.array([350, 351], dtype="uint16"), "10.00° W to 9.00° W"),
    ],
)
def test_summarize_climate_grid(lons, limits):
    """Test summarizing the area of a grid, whatever the order of its coordinates."""
    ds = xr.Dataset(
        {"temperature": (("time", "lat", "lon"), np.zeros((2, 2, len(lons))))},
        coords={
            "time": xr.date_range("2000-01-01", periods=2),
            "lat": [50.0, -20.0],
            "lon": lons,
        },
    )
    assert _summarize(ds) == {
        "Variable": "temperature (no units)",
        "Time": "2000-01-01 to 2000-01-02, daily (2 time steps)",
        "Area": f"2 × {len(lons)} grid (latitude × longitude), 20.00° S to 50.00° N, "
        f"{limits}",
    }


@pytest.mark.parametrize(
    "coords,area",
    [
        ({}, "One place (no coordinates)"),
        ({"location": "Oxford"}, "Oxford"),
        ({"lat": 51.75, "lon": 358.75}, "51.75° N, 1.25° W"),
        (
            {"location": "Oxford", "lat": 51.75, "lon": -1.25},
            "Oxford (51.75° N, 1.25° W)",
        ),
        ({"location": ["Oxford", "Paris"]}, "Oxford and Paris"),
        (
            {
                "location": list("abcdefg"),
                "lat": ("location", range(7)),
                "lon": ("location", range(7)),
            },
            "a, b, c, d, e and 2 more",
        ),
    ],
)
def test_summarize_climate_places(coords, area):
    """Test summarizing the area of data for one or several places."""
    assert _summarize(_place(**coords))["Area"] == area


def test_summarize_climate_ensemble():
    """Test listing the first few scenarios, models and realizations."""
    ds = _place(scenario="ssp370", model=["a", "b"], realization=range(8))
    summary = _summarize(ds)
    assert summary["Variables"] == "temperature (°C) and precipitation (mm/day)"
    assert summary["Scenario"] == "ssp370"
    assert summary["Climate models"] == "a and b"
    assert summary["Realizations"] == "0, 1, 2, 3, 4 and 3 more"


def test_summarize_climate_escapes():
    """Test that text from files is not taken for HTML."""
    ds = _place(location="<i>x</i>", scenario=["<b>1</b>"])
    ds = ds.rename(temperature="<u>t</u>")
    ds["precipitation"].attrs["units"] = "<img src=x>"
    summary = _summarize(ds)
    assert summary["Variables"] == (
        "&lt;u&gt;t&lt;/u&gt; (°C) and precipitation (&lt;img src=x&gt;)"
    )
    assert summary["Area"] == "&lt;i&gt;x&lt;/i&gt;"
    assert summary["Scenario"] == "&lt;b&gt;1&lt;/b&gt;"
