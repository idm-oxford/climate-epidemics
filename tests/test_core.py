"""
Unit tests for the _core module of the climepi package.

The ClimEpiDatasetAccessor class is tested in this module.
"""

import itertools
import pickle
from unittest.mock import patch

import geoviews
import hvplot.xarray  # noqa
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt
import holoviews as hv
import holoviews.testing as hvt
from scipy.stats import norm

from climepi import ClimEpiDatasetAccessor, _core, _ensemble_stats, epimod
from climepi.testing.fixtures import generate_dataset


def test__init__():
    """Test the __init__ method of the ClimEpiDatasetAccessor class."""
    ds = generate_dataset()
    accessor = ClimEpiDatasetAccessor(ds)
    xrt.assert_identical(accessor._obj, ds)


def test_run_epi_model():
    """
    Test the run_epi_model method of the ClimEpiDatasetAccessor class.

    Only test that the method returns the same result as the run method of the EpiModel
    class. The run method of the EpiModel class is tested in the test module for the
    epimod subpackage.
    """
    ds = generate_dataset()
    epi_model = epimod.SuitabilityModel(temperature_range=(15, 20))
    result = ds.climepi.run_epi_model(epi_model)
    expected = epi_model.run(ds)
    xrt.assert_identical(result, expected)


class TestSelGeo:
    """Class for tests of the sel_geo method of ClimEpiDatasetAccessor."""

    @pytest.mark.parametrize("location", ["Miami", "Cape Town"])
    @pytest.mark.parametrize("lon_0_360", [False, True])
    def test_sel_geo_main(self, location, lon_0_360):
        """
        Main test.

        Checks cases where the location's longitude is outside the dataset's longitude
        grid, in which case the closer of the left/right edges of the grid should be
        selected.
        """
        ds1 = xr.Dataset(
            {
                "hello": (("lat", "lon", "there"), np.random.rand(9, 72, 2)),
            },
            coords={"lat": np.arange(0, 90, 10), "lon": np.arange(-180, 180, 5)},
        )
        ds2 = ds1.sel(lon=slice(160, 180))
        ds3 = ds1.sel(lon=slice(-180, -160))
        if location == "Miami":
            # True lat = 25.8, lon = -80.2
            lat_expected = 30
            lon_expected1 = -80
            lon_expected2 = 175
            lon_expected3 = -160
        elif location == "Cape Town":
            # True lat = -33.9, lon = 18.4
            lat_expected = 0
            lon_expected1 = 20
            lon_expected2 = 160
            lon_expected3 = -180
        for ds, lon_expected in zip(
            [ds1, ds2, ds3], [lon_expected1, lon_expected2, lon_expected3], strict=True
        ):
            if lon_0_360:
                ds["lon"] = np.sort(ds["lon"].values % 360)
                lon_expected = lon_expected % 360
            result = ds.climepi.sel_geo(location=location)
            assert location in result["location"].attrs["geocoded_address"]
            npt.assert_equal(result["lon"].values, lon_expected)
            npt.assert_equal(result["lat"].values, lat_expected)
            npt.assert_equal(result["location"].values, location)
            npt.assert_equal(
                result["hello"].values,
                ds["hello"].sel(lon=lon_expected, lat=lat_expected).values,
            )

    def test_sel_geo_lon_lat_provided(self):
        """Test with lon and lat provided as arguments."""
        ds = (
            generate_dataset(data_var="beamer", extra_dims={"covers": 2})
            .drop_vars(("lat_bnds", "lon_bnds"))
            .assign_coords(
                lat=np.array([-90, -30, 30, 90]), lon=np.array([90, 120, 150, 180])
            )
        )
        location = "Mustafar"
        lon = 125
        lat = 30
        result = ds.climepi.sel_geo(location, lat=lat, lon=lon)
        assert "geocoded_address" not in result["location"].attrs
        npt.assert_equal(result["lon"].values, 120)
        npt.assert_equal(result["lat"].values, 30)
        npt.assert_equal(result["location"].values, "Mustafar")

    @pytest.mark.parametrize("location_list", [["Miami", "Cape Town"], ["Miami"]])
    def test_sel_geo_location_list(self, location_list):
        """Test with a list of locations."""
        ds = (
            generate_dataset(data_var="beamer", extra_dims={"covers": 2})
            .drop_vars(("lat_bnds", "lon_bnds"))
            .assign_coords(
                lat=np.array([-90, -30, 30, 90]), lon=np.array([90, 120, 150, 180])
            )
        )
        result = ds.climepi.sel_geo(location=location_list)
        assert "location" in result.dims
        assert "geocoded_address" not in result["location"].attrs
        npt.assert_equal(result["location"].values, location_list)
        assert "location" not in result["time_bnds"].dims
        xrt.assert_identical(result["time_bnds"], ds["time_bnds"])
        for location in location_list:
            if location == "Miami":
                # True lat = 25.8, lon = -80.2
                lat_expected = 30
                lon_expected = 180
            elif location == "Cape Town":
                # True lat = -33.9, lon = 18.4
                lat_expected = -30
                lon_expected = 90
            else:
                raise ValueError(f"Invalid location: {location}")
            xrt.assert_identical(
                result.sel(location=location, drop=True),
                ds.sel(lat=lat_expected, lon=lon_expected, drop=True),
            )

    def test_sel_geo_invalid_arguments(self):
        """Test with invalid arguments."""
        ds = generate_dataset()
        # Check that providing only one of lon or lat raises an error
        with pytest.raises(
            ValueError, match="If 'lon' or 'lat' is provided, both 'lon' and 'lat'"
        ):
            ds.climepi.sel_geo("Miami", lon=4)
        # Check that providing a location as a list, and lon/lat as scalars raises an
        # error
        with pytest.raises(
            ValueError, match="If 'location' is a list, 'lon' and 'lat' must also"
        ):
            ds.climepi.sel_geo(location=["Miami"], lon=4, lat=20)

    @patch(
        "climepi._core.geocode",
        side_effect=ValueError("Could not geocode query 'Nowhere-at-all'."),
    )
    def test_sel_geo_unresolvable_location(self, mock_geocode):
        """Test that a location that cannot be geocoded raises a ValueError."""
        ds = generate_dataset()
        with pytest.raises(ValueError, match="Could not geocode query"):
            ds.climepi.sel_geo("Nowhere-at-all")


@pytest.mark.parametrize("frequency", ["yearly", "monthly", "daily"])
class TestTemporalGroupAverage:
    """Class for testing the temporal_group_average method of ClimEpiDatasetAccessor."""

    def test_temporal_group_average(self, frequency):
        """
        Main test.

        Focuses on the centering of the time values (which is added to the underlying
        xcdat temporal.group_average method).
        """
        time_lb = xr.date_range(
            start="2001-01-01", periods=365, freq="D", use_cftime=True
        )
        time_rb = xr.date_range(
            start="2001-01-02", periods=365, freq="D", use_cftime=True
        )
        time_bnds = xr.DataArray(np.array([time_lb, time_rb]).T, dims=("time", "bnds"))
        time = time_bnds.mean(dim="bnds")
        temperature_values_in = np.arange(365)
        ds = xr.Dataset(
            {
                "temperature": (("time"), temperature_values_in),
                "time_bnds": time_bnds,
            },
            coords={"time": time},
        )
        ds.time.attrs.update(bounds="time_bnds")
        ds["time"].encoding.update(calendar="standard")
        result = ds.climepi.temporal_group_average(frequency=frequency)
        if frequency == "daily":
            temperature_values_expected = temperature_values_in
            time_bnds_expected = ds["time_bnds"]
        else:
            # Average over each calendar period, centering times within the period
            # (including for the single yearly time point)
            period_starts = xr.date_range(
                start="2001-01-01",
                end="2002-01-01",
                freq="YS" if frequency == "yearly" else "MS",
                use_cftime=True,
            )
            temperature_values_expected = np.array(
                [
                    temperature_values_in[(time_lb >= start) & (time_lb < end)].mean()
                    for start, end in itertools.pairwise(period_starts)
                ]
            )
            time_bnds_expected = xr.DataArray(
                np.array([period_starts[:-1], period_starts[1:]]).T,
                dims=("time", "bnds"),
            )
            time_bnds_expected["time"] = time_bnds_expected.mean(dim="bnds")
        npt.assert_allclose(result.temperature.values, temperature_values_expected)
        assert result.get_index("time").equals(time_bnds_expected.get_index("time"))
        xrt.assert_allclose(result["time_bnds"], time_bnds_expected)

    def test_temporal_group_average_varlist(self, frequency):
        """Test with a list of data variables."""
        data_vars = ["temperature", "precipitation"]
        ds = generate_dataset(data_var=data_vars)
        result = ds.climepi.temporal_group_average(frequency=frequency)
        for data_var in data_vars:
            expected = ds[[data_var, "time_bnds"]].climepi.temporal_group_average(
                frequency=frequency
            )
            xrt.assert_identical(result[data_var], expected[data_var])

    def test_temporal_group_average_datatypes(self, frequency):
        """Test with different data types of the input dataset."""
        ds_bool = generate_dataset(data_var="temperature", dtype=bool)
        ds_int = ds_bool.copy()
        ds_int["temperature"] = ds_int["temperature"].astype(int)
        ds_float = ds_int.copy()
        ds_float["temperature"] = ds_float["temperature"].astype(float)
        result_bool = ds_bool.climepi.temporal_group_average(frequency=frequency)
        result_int = ds_int.climepi.temporal_group_average(frequency=frequency)
        result_float = ds_float.climepi.temporal_group_average(frequency=frequency)
        xrt.assert_identical(result_bool, result_int)
        xrt.assert_identical(result_bool, result_float)

    @pytest.mark.parametrize("calendar", ["noleap", "360_day", "standard"])
    @pytest.mark.parametrize("has_bounds", [True, False])
    def test_temporal_group_average_drop_incomplete(
        self, frequency, calendar, has_bounds
    ):
        """
        Test leaving out incomplete periods.

        The daily data run from the start of 2000 to partway through February 2001, so
        2001 and February 2001 should be left out. Calendars with and without leap days
        are used, with times as numpy datetimes for the standard calendar. Bounds should
        be added to data without time bounds.
        """
        use_cftime = calendar != "standard"
        time_lb, time_rb = (
            xr.date_range(
                start, end, freq="D", calendar=calendar, use_cftime=use_cftime
            )
            for start, end in [
                ("2000-01-01", "2001-02-14"),
                ("2000-01-02", "2001-02-15"),
            ]
        )
        time_bnds = xr.DataArray(np.array([time_lb, time_rb]).T, dims=("time", "bnds"))
        time = time_bnds.mean(dim="bnds")
        ds = xr.Dataset(
            {
                "temperature": ("time", np.random.rand(time.size)),
                "time_bnds": time_bnds,
            },
            coords={"time": time},
        )
        ds.time.attrs.update(axis="T", bounds="time_bnds")
        ds["time"].encoding.update(calendar=calendar)
        if not has_bounds:
            ds = ds.drop_vars("time_bnds")
            del ds.time.attrs["bounds"]
        result = ds.climepi.temporal_group_average(
            frequency=frequency, drop_incomplete=True
        )
        last_complete = {"yearly": "2000", "monthly": "2001-01", "daily": None}
        expected = ds.sel(
            time=slice(None, last_complete[frequency])
        ).climepi.temporal_group_average(frequency=frequency)
        xrt.assert_identical(result, expected)
        result_all = ds.climepi.temporal_group_average(frequency=frequency)
        assert result_all.time.size == result.time.size + (frequency != "daily")

    def test_temporal_group_average_without_calendar_encoding(self, frequency):
        """Test with times whose calendar is not encoded (e.g. lazily opened data)."""
        ds = generate_dataset(data_var="temperature", frequency="daily")
        expected = ds.climepi.temporal_group_average(frequency=frequency)
        ds["time"].encoding.pop("calendar", None)
        result = ds.climepi.temporal_group_average(frequency=frequency)
        xrt.assert_allclose(result, expected)
        assert "calendar" not in ds["time"].encoding


def test_yearly_average():
    """
    Test the yearly_average method of the ClimEpiDatasetAccessor class.

    Since this method is a thin wrapper around the temporal_group_average method, only
    test that this method returns the same result as calling temporal_group_average
    directly.
    """
    ds = generate_dataset()
    result = ds.climepi.yearly_average()
    expected = ds.climepi.temporal_group_average(frequency="yearly")
    xrt.assert_identical(result, expected)


def test_monthly_average():
    """
    Test the monthly_average method of the ClimEpiDatasetAccessor class.

    Since this method is a thin wrapper around the temporal_group_average method, only
    test that this method returns the same result as calling temporal_group_average
    directly.
    """
    ds = generate_dataset()
    result = ds.climepi.monthly_average()
    expected = ds.climepi.temporal_group_average(frequency="monthly")
    xrt.assert_identical(result, expected)


def test_yearly_average_drop_incomplete():
    """
    Test the yearly_average method with drop_incomplete=True.

    The monthly test data (in a noleap calendar) run from January 2000 to March 2001,
    so 2001 should be left out. Several data variables, one boolean, are averaged.
    """
    ds = generate_dataset(
        data_var=["temperature", "precipitation"], frequency="monthly"
    )
    ds["precipitation"] = ds["precipitation"] > 0.5
    result = ds.climepi.yearly_average(drop_incomplete=True)
    expected = ds.isel(time=slice(12)).climepi.yearly_average()
    xrt.assert_identical(result, expected)
    xrt.assert_identical(result, ds.climepi.yearly_average().isel(time=[0]))
    # Complete data are unchanged
    xrt.assert_identical(
        ds.isel(time=slice(12)).climepi.yearly_average(drop_incomplete=True), expected
    )


@pytest.mark.parametrize("method", ["yearly_average", "monthly_average"])
def test_temporal_group_average_drop_incomplete_error(method):
    """
    Test that an error is raised if leaving out incomplete periods leaves none.

    The error is pickled (e.g. from a dask.distributed worker) with its message.
    """
    ds = generate_dataset(frequency="daily")  # 28 January to 8 February 2000
    period = {"yearly_average": "year", "monthly_average": "month"}[method]
    with pytest.raises(
        _core._IncompletePeriodsError, match=f"The data do not fully cover any {period}"
    ) as error:
        getattr(ds.climepi, method)(drop_incomplete=True)
    assert error.value.period == period
    unpickled = pickle.loads(pickle.dumps(error.value))
    assert type(unpickled) is _core._IncompletePeriodsError
    assert (str(unpickled), unpickled.period) == (str(error.value), period)


class TestYearlyPortionSuitable:
    """Class for testing the yearly_portion_suitable method."""

    @pytest.mark.parametrize("frequency", ["daily", "monthly", "yearly"])
    def test_yearly_portion_suitable(self, frequency):
        """Main test."""
        if frequency == "daily":
            time_lb = xr.date_range(
                start="2001-01-01",
                periods=730,
                freq="D",
                calendar="noleap",
                use_cftime=True,
            )
            time_rb = xr.date_range(
                start="2001-01-02",
                periods=730,
                freq="D",
                calendar="noleap",
                use_cftime=True,
            )
        elif frequency == "monthly":
            time_lb = xr.date_range(
                start="2001-01-01", periods=24, freq="MS", use_cftime=True
            )
            time_rb = xr.date_range(
                start="2001-02-01", periods=24, freq="MS", use_cftime=True
            )
        elif frequency == "yearly":
            time_lb = xr.date_range(
                start="2001-01-01", periods=2, freq="YS", use_cftime=True
            )
            time_rb = xr.date_range(
                start="2002-01-01", periods=2, freq="YS", use_cftime=True
            )
        else:
            raise ValueError(f"Invalid frequency: {frequency}")
        time_bnds = xr.DataArray(np.array([time_lb, time_rb]).T, dims=("time", "bnds"))
        time = time_bnds.mean(dim="bnds")
        units_per_year = (
            365
            if frequency == "daily"
            else 12
            if frequency == "monthly"
            else 1
            if frequency == "yearly"
            else None
        )
        suitability_values_in = np.random.rand(2 * units_per_year, 2)
        ds = xr.Dataset(
            {
                "suitability": (("time", "kenobi"), suitability_values_in),
                "time_bnds": time_bnds,
            },
            coords={"time": time},
        )
        ds.time.attrs.update(bounds="time_bnds")
        ds["time"].encoding.update(calendar="standard")
        suitability_threshold = 0.5
        if frequency == "yearly":
            # The method should only work with daily or monthly data
            with pytest.raises(
                ValueError,
                match="Suitability data must be provided on either a monthly or daily "
                "basis. Inferred frequency of the time coordinate is 'year'.",
            ):
                ds.climepi.yearly_portion_suitable(
                    suitability_threshold=suitability_threshold
                )
            return
        result = ds.climepi.yearly_portion_suitable(
            suitability_threshold=suitability_threshold
        )
        portion_suitable_values_result = result.portion_suitable.values
        portion_suitable_values_expected = np.array(
            [
                np.sum(
                    suitability_values_in[:units_per_year, :] > suitability_threshold,
                    axis=0,
                ),
                np.sum(
                    suitability_values_in[units_per_year:, :] > suitability_threshold,
                    axis=0,
                ),
            ]
        )
        npt.assert_allclose(
            portion_suitable_values_result, portion_suitable_values_expected
        )
        if frequency == "monthly":
            assert (
                result.portion_suitable.attrs["long_name"]
                == "Months where suitability > 0.5"
            )
        elif frequency == "daily":
            assert (
                result.portion_suitable.attrs["long_name"]
                == "Days where suitability > 0.5"
            )
        else:
            raise ValueError(f"Invalid frequency: {frequency}")
        assert "time_bnds" in result

    @pytest.mark.parametrize("dtype", ["float64", "bool"])
    def test_yearly_portion_suitable_drop_incomplete(self, dtype):
        """
        Test leaving out incomplete years.

        The monthly test data run from January 2000 to March 2001, so 2001 should be
        left out.
        """
        ds = generate_dataset(data_var="suitability", frequency="monthly", dtype=dtype)
        result = ds.climepi.yearly_portion_suitable(
            suitability_threshold=0.5, drop_incomplete=True
        )
        expected = ds.isel(time=slice(12)).climepi.yearly_portion_suitable(
            suitability_threshold=0.5
        )
        xrt.assert_identical(result, expected)
        result_all = ds.climepi.yearly_portion_suitable(suitability_threshold=0.5)
        xrt.assert_identical(result, result_all.isel(time=[0]))

    def test_yearly_portion_suitable_var_names(self):
        """Test with different data variable names present in the dataset."""
        data_vars = ["suitability", "also_suitability", "temperature"]
        ds = generate_dataset(data_var=data_vars, frequency="monthly")
        ds["also_suitability"].values = ds["suitability"].values
        suitability_threshold = 0.2
        result1 = ds.climepi.yearly_portion_suitable(
            suitability_threshold=suitability_threshold
        )
        result2 = ds.climepi.yearly_portion_suitable(
            suitability_threshold=suitability_threshold,
            suitability_var_name="also_suitability",
        )
        xrt.assert_allclose(result1["portion_suitable"], result2["portion_suitable"])
        result3 = ds[["also_suitability", "time_bnds"]].climepi.yearly_portion_suitable(
            suitability_threshold=suitability_threshold,
        )
        xrt.assert_allclose(result1["portion_suitable"], result3["portion_suitable"])
        result4 = ds.climepi.yearly_portion_suitable(
            suitability_threshold=suitability_threshold,
            suitability_var_name="temperature",
        )
        with pytest.raises(AssertionError):
            xrt.assert_allclose(
                result1["portion_suitable"], result4["portion_suitable"]
            )
        with pytest.raises(ValueError):
            ds[
                ["also_suitability", "temperature", "time_bnds"]
            ].climepi.yearly_portion_suitable(
                suitability_threshold=suitability_threshold
            )


@pytest.mark.parametrize("multiple_realizations", [True, False])
@pytest.mark.parametrize(
    "internal_variability_method",
    [None, "direct", "polyfit", "splinefit", "fakemethod"],
)
def test_ensemble_stats(multiple_realizations, internal_variability_method):
    """
    Test the ensemble_stats method of the ClimEpiDatasetAccessor class.

    Note that most of the functionality of this method is implemented via several
    subroutines, which are tested separately. This test focuses on checking that the
    expected subroutines are used.
    """
    ds = generate_dataset(
        data_var=["temperature", "precipitation", "other"],
        frequency="monthly",
        extra_dims={"realization": 5, "ouch": 2},
    )
    if not multiple_realizations:
        ds = ds.isel(realization=0)
    if internal_variability_method == "fakemethod":
        with pytest.raises(
            ValueError, match="Invalid value for internal_variability_method"
        ):
            ds.climepi.ensemble_stats(
                ["temperature", "precipitation"],
                uncertainty_level=85,
                internal_variability_method=internal_variability_method,
            )
        return
    result = ds.climepi.ensemble_stats(
        ["temperature", "precipitation"],
        uncertainty_level=85,
        internal_variability_method=internal_variability_method,
    )
    if (multiple_realizations and internal_variability_method in [None, "direct"]) or (
        not multiple_realizations and internal_variability_method == "direct"
    ):
        xrt.assert_equal(
            result[["temperature", "precipitation"]],
            _ensemble_stats._ensemble_stats_direct(
                ds[["temperature", "precipitation"]], uncertainty_level=85
            ),
        )
    elif (multiple_realizations and internal_variability_method == "polyfit") or (
        not multiple_realizations and internal_variability_method in [None, "polyfit"]
    ):
        xrt.assert_equal(
            result[["temperature", "precipitation"]],
            _ensemble_stats._ensemble_stats_fit(
                ds[["temperature", "precipitation"]],
                uncertainty_level=85,
                internal_variability_method="polyfit",
                deg=3,
            ),
        )
    elif internal_variability_method == "splinefit":
        xrt.assert_equal(
            result[["temperature", "precipitation"]],
            _ensemble_stats._ensemble_stats_fit(
                ds[["temperature", "precipitation"]],
                uncertainty_level=85,
                internal_variability_method="splinefit",
            ),
        )
    else:
        raise ValueError(
            "Unexpected value combination: "
            f"multiple_realizations={multiple_realizations}, "
            f"internal_variability_method={internal_variability_method}."
        )
    assert result["time"].attrs["bounds"] == "time_bnds"
    xrt.assert_identical(result["time_bnds"], ds["time_bnds"])


class TestVarianceDecomposition:
    """Class for testing the variance_decomposition method of ClimEpiDatasetAccessor."""

    def test_variance_decomposition(self):
        """Main test."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"scenario": 6, "model": 4, "realization": 9},
        )
        ds["temperature"].attrs.update(
            units="Hello there", long_name="General Kenobi you are a bold one"
        )
        result = ds.climepi.variance_decomposition()
        result_fractional = ds.climepi.variance_decomposition(fraction=True)
        temperature_values = (
            ds["temperature"]
            .transpose("scenario", "model", "realization", "time", ...)
            .values
        )
        var_total = np.var(temperature_values, axis=(0, 1, 2))
        var_internal = np.mean(np.var(temperature_values, axis=2), axis=(0, 1))
        var_model = np.mean(np.var(np.mean(temperature_values, axis=2), axis=1), axis=0)
        var_scenario = np.var(np.mean(temperature_values, axis=(1, 2)), axis=0)
        var_frac_internal = var_internal / var_total
        var_frac_model = var_model / var_total
        var_frac_scenario = var_scenario / var_total
        npt.assert_allclose(
            result["temperature"].sel(source="internal", drop=True).values,
            var_internal,
        )
        npt.assert_allclose(
            result["temperature"].sel(source="model", drop=True).values,
            var_model,
        )
        npt.assert_allclose(
            result["temperature"].sel(source="scenario", drop=True).values,
            var_scenario,
        )
        npt.assert_allclose(
            result_fractional["temperature"].sel(source="internal", drop=True).values,
            var_frac_internal,
        )
        npt.assert_allclose(
            result_fractional["temperature"].sel(source="model", drop=True).values,
            var_frac_model,
        )
        npt.assert_allclose(
            result_fractional["temperature"].sel(source="scenario", drop=True).values,
            var_frac_scenario,
        )
        assert result["temperature"].attrs["units"] == "(Hello there)²"
        assert (
            result["temperature"].attrs["long_name"]
            == "Variance of general Kenobi you are a bold one"
        )
        assert "units" not in result_fractional["temperature"].attrs
        assert (
            result_fractional["temperature"].attrs["long_name"]
            == "Fraction of variance"
        )
        xrt.assert_allclose(
            result[["lon", "lat", "time", "lon_bnds", "lat_bnds", "time_bnds"]],
            ds[["lon", "lat", "time", "lon_bnds", "lat_bnds", "time_bnds"]],
        )

    def test_variance_decomposition_varlist(self):
        """Test with a list of data variables."""
        data_vars = ["temperature", "precipitation"]
        ds = generate_dataset(data_var=data_vars, frequency="monthly")
        result = ds.climepi.variance_decomposition()
        for data_var in data_vars:
            xrt.assert_allclose(
                result[data_var],
                ds[[data_var]].climepi.variance_decomposition()[data_var],
            )
            xrt.assert_allclose(
                result[data_var],
                ds.climepi.variance_decomposition(data_var)[data_var],
            )

    def test_variance_decomposition_single_scenario_model(self):
        """Test with datasets containing a single scenario and model."""
        ds1 = generate_dataset(data_var="temperature", extra_dims={"realization": 9})
        ds2 = ds1.copy()
        ds2["temperature"] = ds2["temperature"].expand_dims(["model", "scenario"])
        ds3 = ds1.copy()
        ds3["model"] = "googly"
        ds3["scenario"] = "flipper"
        ds3 = ds3.set_coords(["model", "scenario"])
        result1 = ds1.climepi.variance_decomposition()
        result2 = ds2.climepi.variance_decomposition()
        result3 = ds3.climepi.variance_decomposition()
        xrt.assert_allclose(result1, result2)
        xrt.assert_allclose(result1, result3)
        xrt.assert_allclose(
            result1["temperature"].sel(source="internal", drop=True),
            ds1["temperature"].var(dim="realization"),
        )
        npt.assert_allclose(
            result1["temperature"].sel(source="model", drop=True).values, 0
        )
        npt.assert_allclose(
            result1["temperature"].sel(source="scenario", drop=True).values, 0
        )


class TestUncertaintyIntervalDecomposition:
    """Class for testing the uncertainty_interval_decomposition method."""

    def test_uncertainty_interval_decomposition(self):
        """Main test."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"scenario": 6, "model": 4, "realization": 9},
        ).isel(lon=0, lat=0)
        ds["temperature"] = (  # Make mean 0 at each time to simplify expected values
            ds["temperature"]
            - ds["temperature"].mean(dim=["scenario", "model", "realization"])
        )
        ds["temperature"].attrs = {"reverse": "sweep"}
        result = ds.climepi.uncertainty_interval_decomposition()
        # Check that mean and lower/upper bounds for each component are correct
        z = norm.ppf(0.95)
        da_var_decomp = ds.climepi.variance_decomposition(fraction=False)["temperature"]
        internal_upper_expected = z * np.sqrt(
            da_var_decomp.sel(source="internal").values
        )
        internal_lower_expected = -internal_upper_expected
        model_upper_expected = z * np.sqrt(
            da_var_decomp.sel(source="internal").values
            + da_var_decomp.sel(source="model").values
        )
        model_lower_expected = -model_upper_expected
        scenario_upper_expected = z * np.sqrt(da_var_decomp.sum(dim="source").values)
        scenario_lower_expected = -scenario_upper_expected
        npt.assert_allclose(
            result["temperature"].sel(level="baseline").values, 0, atol=1e-7
        )
        npt.assert_allclose(
            result["temperature"].sel(level="internal_lower").values,
            internal_lower_expected,
        )
        npt.assert_allclose(
            result["temperature"].sel(level="internal_upper").values,
            internal_upper_expected,
        )
        npt.assert_allclose(
            result["temperature"].sel(level="model_lower").values,
            model_lower_expected,
        )
        npt.assert_allclose(
            result["temperature"].sel(level="model_upper").values,
            model_upper_expected,
        )
        npt.assert_allclose(
            result["temperature"].sel(level="scenario_lower").values,
            scenario_lower_expected,
        )
        npt.assert_allclose(
            result["temperature"].sel(level="scenario_upper").values,
            scenario_upper_expected,
        )
        # Check handling of attributes and bounds
        assert result["temperature"].attrs == {"reverse": "sweep"}
        xrt.assert_identical(ds["time_bnds"], result["time_bnds"])

    def test_uncertainty_interval_decomposition_varlist(self):
        """Test with a list of data variables."""
        data_vars = ["temperature", "precipitation"]
        ds = generate_dataset(data_var=data_vars, frequency="monthly")
        result = ds.climepi.uncertainty_interval_decomposition()
        for data_var in data_vars:
            xrt.assert_allclose(
                result[data_var],
                ds[[data_var]].climepi.uncertainty_interval_decomposition()[data_var],
            )
            xrt.assert_allclose(
                result[data_var],
                ds.climepi.uncertainty_interval_decomposition(data_var)[data_var],
            )

    def test_uncertainty_interval_decomposition_internal_only(self):
        """Test in case where only internal variability is present."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"realization": 231},
        ).isel(lon=0, lat=0)
        ds["temperature"] = (  # Make mean 0 at each time to simplify expected values
            ds["temperature"] - ds["temperature"].mean(dim="realization")
        )
        result = ds.climepi.uncertainty_interval_decomposition()["temperature"]
        # Test that mean and lower/upper bounds for each component are correct
        lower_expected = ds["temperature"].quantile(0.05, dim="realization").values
        upper_expected = ds["temperature"].quantile(0.95, dim="realization").values
        npt.assert_allclose(
            result.sel(level="baseline").values,
            0,
            atol=1e-7,
        )
        npt.assert_allclose(
            result.sel(level="internal_lower").values,
            lower_expected,
        )
        npt.assert_allclose(
            result.sel(level="internal_upper").values,
            upper_expected,
        )
        xrt.assert_equal(
            result.sel(level="model_lower", drop=True),
            result.sel(level="internal_lower", drop=True),
        )
        xrt.assert_equal(
            result.sel(level="model_upper", drop=True),
            result.sel(level="internal_upper", drop=True),
        )
        xrt.assert_equal(
            result.sel(level="scenario_lower", drop=True),
            result.sel(level="internal_lower", drop=True),
        )
        xrt.assert_equal(
            result.sel(level="scenario_upper", drop=True),
            result.sel(level="internal_upper", drop=True),
        )

    def test_uncertainty_interval_decomposition_model_only(self):
        """Test with only model uncertainty (not estimating internal variability)."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"model": 17},
        ).isel(lon=0, lat=0)
        ds["temperature"] = (  # Make mean 0 at each time to simplify expected values
            ds["temperature"] - ds["temperature"].mean(dim="model")
        )
        result = ds.climepi.uncertainty_interval_decomposition(
            internal_variability_method="direct"
        )["temperature"]
        # Test that mean and lower/upper bounds for each component are correct
        lower_expected = ds["temperature"].quantile(0.05, dim="model").values
        upper_expected = ds["temperature"].quantile(0.95, dim="model").values
        npt.assert_allclose(
            result.sel(level=["baseline", "internal_lower", "internal_upper"]).values,
            0,
            atol=1e-7,
        )
        npt.assert_allclose(
            result.sel(level="model_lower").values,
            lower_expected,
        )
        npt.assert_allclose(
            result.sel(level="model_upper").values,
            upper_expected,
        )
        xrt.assert_equal(
            result.sel(level="scenario_lower", drop=True),
            result.sel(level="model_lower", drop=True),
        )
        xrt.assert_equal(
            result.sel(level="scenario_upper", drop=True),
            result.sel(level="model_upper", drop=True),
        )

    def test_uncertainty_interval_decomposition_scenario_only(self):
        """Test with only scenario uncertainty (not estimating internal variability)."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"scenario": 17},
        ).isel(lon=0, lat=0)
        ds["temperature"] = (  # Make mean 0 at each time to simplify expected values
            ds["temperature"] - ds["temperature"].mean(dim="scenario")
        )
        result = ds.climepi.uncertainty_interval_decomposition(
            internal_variability_method="direct"
        )["temperature"]
        # Test that mean and lower/upper bounds for each component are correct
        lower_expected = ds["temperature"].quantile(0.05, dim="scenario").values
        upper_expected = ds["temperature"].quantile(0.95, dim="scenario").values
        npt.assert_allclose(
            result.sel(
                level=[
                    "baseline",
                    "internal_lower",
                    "internal_upper",
                    "model_lower",
                    "model_upper",
                ]
            ).values,
            0,
            atol=1e-7,
        )
        npt.assert_allclose(result.sel(level="scenario_lower").values, lower_expected)
        npt.assert_allclose(result.sel(level="scenario_upper").values, upper_expected)


def test_plot_time_series():
    """
    Test the plot_time_series method of the ClimEpiDatasetAccessor class.

    Since this method is a thin wrapper around hvplot.line, only test that this method
    returns the same result as calling hvplot.line directly in a simple case.
    """
    ds = generate_dataset(
        data_var=["temperature", "precipitation"], extra_dims={"realization": 3}
    )
    kwargs = {"by": ["realization", "lat", "lon"]}
    result = ds.climepi.plot_time_series("precipitation", **kwargs)
    expected = ds["precipitation"].hvplot.line(x="time", **kwargs)
    hvt.assert_element_equal(result, expected)


def test_plot_time_series_gap():
    """Test that the plot_time_series method breaks lines at gaps in time."""
    ds = generate_dataset(frequency="monthly").isel(time=[0, 1, 2, 12, 13, 14])
    result = ds.climepi.plot_time_series(by=["lat", "lon"])
    expected = _core._insert_time_gaps(ds["temperature"]).hvplot.line(
        x="time", by=["lat", "lon"]
    )
    hvt.assert_element_equal(result, expected)
    curve = result.last
    assert len(curve) == 7
    assert np.isnan(curve.dimension_values("temperature")[3])


def test_plot_time_series_single_time():
    """Test that the plot_time_series method plots a single time point as a point."""
    ds = generate_dataset().isel(time=[1], lat=0, lon=0)
    result = ds.climepi.plot_time_series()
    expected = ds["temperature"].hvplot.scatter(x="time")
    hvt.assert_element_equal(result, expected)


@pytest.mark.parametrize("dim", ["realization", "model", "scenario"])
def test_boolean_data(dim):
    """
    Test that ensemble statistics and time series plots treat booleans as 0 and 1.

    Interpolated quantiles (over realizations, or models or scenarios directly) and
    plot ranges fail for booleans.
    """
    ds = generate_dataset(extra_dims={dim: 3}, dtype=bool).isel(lat=0, lon=0)
    ds_float = ds.assign(temperature=ds.temperature.astype(float))
    for method in [
        "ensemble_stats",
        "variance_decomposition",
        "uncertainty_interval_decomposition",
    ]:
        xrt.assert_identical(
            getattr(ds.climepi, method)(internal_variability_method="direct"),
            getattr(ds_float.climepi, method)(internal_variability_method="direct"),
        )
    result = ds.climepi.plot_time_series(by=dim)
    assert result.dimension_values("temperature").dtype == float
    hvt.assert_element_equal(result, ds_float.climepi.plot_time_series(by=dim))


def test_plot_map():
    """
    Test the plot_map method of the ClimEpiDatasetAccessor class.

    Since this method is a thin wrapper around hvplot.quadmesh, only test that this
    method returns the same result as calling hvplot.quadmesh directly in a simple case.
    """
    ds = generate_dataset(
        data_var=["temperature", "precipitation"], lon_0_360=False
    ).isel(time=0)
    result = ds.climepi.plot_map("temperature", rasterize=False)
    quadmesh_expected = ds["temperature"].hvplot.quadmesh(
        x="lon",
        y="lat",
        cmap="viridis",
        project=True,
        geo=True,
        rasterize=False,
    )
    hvt.add_comparison(type(result.QuadMesh.I))
    hvt.assert_element_equal(result.QuadMesh.I, quadmesh_expected)
    assert isinstance(result.Coastline.I, geoviews.element.geo.Feature)
    assert isinstance(result.Ocean.I, geoviews.element.geo.Feature)


def test_plot_map_centers_longitudes():
    """
    Test that the plot_map method plots longitudes from 0 to 360 from -180 to 180.

    The test dataset's longitudes (0, 1.875, 356.25 and 358.125) cover a region
    around the prime meridian.
    """
    ds = generate_dataset(data_var="temperature").isel(time=0)
    result = ds.climepi.plot_map(rasterize=False, project=False).QuadMesh.I.data
    assert result.lon.values.tolist() == [-3.75, -1.875, 0, 1.875]
    npt.assert_equal(
        result.temperature.values,
        ds.temperature.sel(lon=[356.25, 358.125, 0, 1.875]).values,
    )


@pytest.mark.parametrize("dim", ["lat", "lon"])
def test_plot_map_single_row(dim):
    """
    Test that the plot_map method refuses a single latitude or longitude.

    HoloViews cannot tell the extent of the cells (it draws a row at half height).
    """
    ds = generate_dataset(data_var="temperature").isel(time=0, **{dim: [1]})
    with pytest.raises(ValueError, match="Maps need at least two latitudes"):
        ds.climepi.plot_map()


@pytest.mark.parametrize(
    "lon,expected",
    [
        ([45, 135, 225, 315], [-135, -45, 45, 135]),  # global
        ([170, 180, 190], [170, 180, 190]),  # crossing the antimeridian
        ([-10, 0, 10], [-10, 0, 10]),  # already from -180 to 180
        ([200], [200]),  # a single longitude
    ],
)
def test_center_longitudes(lon, expected):
    """Test the _center_longitudes function, which keeps regions contiguous."""
    ds = xr.Dataset(
        {"temperature": ("lon", np.arange(len(lon), dtype=float))},
        coords={"lon": lon},
    )
    result = _core._center_longitudes(ds)
    assert result.lon.values.tolist() == expected
    # Values stay with their longitudes.
    original = [value if value in lon else value % 360 for value in expected]
    npt.assert_equal(result.temperature.values, ds.temperature.sel(lon=original).values)


class TestInsertTimeGaps:
    """Class for testing the _insert_time_gaps function."""

    @pytest.mark.parametrize("use_cftime", [True, False])
    def test_insert_time_gaps(self, use_cftime):
        """Test that missing values are inserted at the midpoint of a gap in time."""
        da = generate_dataset(frequency="monthly")["temperature"]
        if not use_cftime:
            da = da.convert_calendar("standard", use_cftime=False)
        # Mid-March 2000 is followed by mid-January 2001 (306 days later).
        da = da.isel(time=[0, 1, 2, 12, 13, 14])
        result = _core._insert_time_gaps(da)
        midpoint = xr.date_range(
            "2000-08-16T12:00",
            periods=1,
            calendar="noleap" if use_cftime else "standard",
            use_cftime=use_cftime,
        )[0]
        assert result["time"].values[3] == midpoint
        assert result.isel(time=3).isnull().all()
        xrt.assert_identical(result.drop_isel(time=3), da)

    @pytest.mark.parametrize(
        "frequency,time",
        [
            ("monthly", None),
            ("daily", None),
            ("yearly", None),
            (  # yearly steps of 365 and 366 days
                "monthly",
                xr.date_range("2000", periods=15, freq="YS", use_cftime=False),
            ),
            (  # every other year
                "monthly",
                xr.date_range(
                    "2000", periods=15, freq="2YS", calendar="noleap", use_cftime=True
                ),
            ),
        ],
    )
    def test_insert_time_gaps_regular(self, frequency, time):
        """Test that data without gaps in time are unchanged, including yearly data."""
        da = generate_dataset(frequency=frequency)["temperature"]
        if time is not None:
            da = da.assign_coords(time=time)
        result = _core._insert_time_gaps(da)
        xrt.assert_identical(result, da)

    @pytest.mark.parametrize(
        "time_inds,gap_after",
        [
            ([0, 1, 2, 3, 14], None),  # a point after the last gap
            ([0, 6, 7, 8, 9], None),  # a point before the first gap
            ([0, 1, 7, 13, 14], None),  # a point between two gaps
            ([0, 1, 2, 8, 9, 14], 2),  # a gap leaving two points or more on each side
        ],
    )
    def test_insert_time_gaps_lone_point(self, time_inds, gap_after):
        """
        Test that a time point that a gap would leave on its own is not cut off.

        Lines and areas cannot show a single point, so it is joined to its neighbors.
        """
        da = generate_dataset(frequency="monthly")["temperature"].isel(time=time_inds)
        result = _core._insert_time_gaps(da)
        if gap_after is None:
            xrt.assert_identical(result, da)
        else:
            assert result.sizes["time"] == da.sizes["time"] + 1
            assert result.isel(time=gap_after + 1).isnull().all()
        npt.assert_array_equal(
            _core._find_time_gaps(da), [] if gap_after is None else [gap_after + 1]
        )

    @pytest.mark.parametrize("time_inds", [0, [0], [0, 14], [2, 1, 0, 14]])
    def test_insert_time_gaps_unchanged(self, time_inds):
        """
        Test that data are unchanged if gaps cannot be found.

        This is the case for a single time point (with or without a time dimension),
        two time points, or times that do not increase.
        """
        ds = generate_dataset(frequency="monthly").isel(time=time_inds)
        result = _core._insert_time_gaps(ds)
        xrt.assert_identical(result, ds)


@pytest.mark.parametrize("fraction", [True, False])
def test_plot_variance_decomposition(fraction):
    """Test the plot_variance_decomposition method of the ClimEpiDatasetAccessor class."""
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={"scenario": 6, "model": 4, "realization": 9},
    ).isel(lon=0, lat=0)
    ds["temperature"].attrs.update(units="there", long_name="Hello")
    result = ds.climepi.plot_variance_decomposition(fraction=fraction)
    # Test that lower/upper bounds for each component are correct
    da_var_decomp = ds.climepi.variance_decomposition(fraction=fraction)["temperature"]
    internal_lower_expected = 0
    internal_upper_expected = da_var_decomp.sel(source="internal").values
    model_lower_expected = internal_upper_expected
    model_upper_expected = model_lower_expected + (
        da_var_decomp.sel(source="model").values
    )
    scenario_lower_expected = model_upper_expected
    scenario_upper_expected = scenario_lower_expected + (
        da_var_decomp.sel(source="scenario").values
    )
    npt.assert_allclose(
        result["Internal variability"].data.Baseline.values, internal_lower_expected
    )
    npt.assert_allclose(
        result["Internal variability"].data["Internal variability"].values,
        internal_upper_expected,
    )
    npt.assert_allclose(
        result["Model uncertainty"].data.Baseline.values,
        model_lower_expected,
    )
    npt.assert_allclose(
        result["Model uncertainty"].data["Model uncertainty"].values,
        model_upper_expected,
    )
    npt.assert_allclose(
        result["Scenario uncertainty"].data.Baseline.values,
        scenario_lower_expected,
    )
    npt.assert_allclose(
        result["Scenario uncertainty"].data["Scenario uncertainty"].values,
        scenario_upper_expected,
    )
    if fraction:
        assert result.opts["ylabel"] == "Fraction of variance"
    else:
        assert result.opts["ylabel"] == "Variance of hello (there²)"


def test_plot_variance_decomposition_gap():
    """
    Test the plot_variance_decomposition method with a gap in time.

    The areas should be drawn separately on each side of the gap, matching the plots of
    each part of the data.
    """
    ds = generate_dataset(
        data_var="temperature",
        frequency="monthly",
        extra_dims={"scenario": 2, "model": 2, "realization": 3},
    ).isel(lon=0, lat=0, time=[0, 1, 2, 12, 13, 14])
    result = ds.climepi.plot_variance_decomposition()
    assert isinstance(result, hv.Overlay)
    assert len(result) == 2
    for part, time_inds in zip(result, [[0, 1, 2], [3, 4, 5]], strict=True):
        expected = ds.isel(time=time_inds).climepi.plot_variance_decomposition()
        hvt.assert_element_equal(part, expected)


class TestPlotUncertaintyIntervalDecomposition:
    """Class for testing the plot_uncertainty_decomposition method."""

    def test_plot_uncertainty_interval_decomposition(self):
        """Main test."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"scenario": 6, "model": 4, "realization": 9},
        ).isel(lon=0, lat=0)
        result = ds.climepi.plot_uncertainty_interval_decomposition()
        assert list(result.data.keys()) == [
            ("Area", "Scenario_uncertainty"),
            ("Area", "I"),  # unlabelled upper portion due to scenario uncertainty
            ("Area", "Model_uncertainty"),
            ("Area", "II"),  # unlabelled upper portion due to model uncertainty
            ("Area", "Internal_variability"),
            ("Curve", "Mean"),
        ]
        # Test that mean and lower/upper bounds for each component are correct
        da_decomp = ds.climepi.uncertainty_interval_decomposition()["temperature"]
        npt.assert_allclose(
            result.Curve.Mean.data.temperature,
            da_decomp.sel(level="baseline"),
        )
        npt.assert_allclose(  # Portion due to internal variability
            result.Area.Internal_variability.data.lower,
            da_decomp.sel(level="internal_lower"),
        )
        npt.assert_allclose(
            result.Area.Internal_variability.data.upper,
            da_decomp.sel(level="internal_upper"),
        )
        npt.assert_allclose(  # Lower portion due to model uncertainty
            result.Area.Model_uncertainty.data.lower,
            da_decomp.sel(level="model_lower"),
        )
        npt.assert_allclose(
            result.Area.Model_uncertainty.data.upper,
            da_decomp.sel(level="internal_lower"),
        )
        npt.assert_allclose(  # Upper portion due to model uncertainty
            result.Area.II.data.lower,
            da_decomp.sel(level="internal_upper"),
        )
        npt.assert_allclose(
            result.Area.II.data.upper,
            da_decomp.sel(level="model_upper"),
        )
        npt.assert_allclose(  # Lower portion due to scenario uncertainty
            result.Area.Scenario_uncertainty.data.lower,
            da_decomp.sel(level="scenario_lower"),
        )
        npt.assert_allclose(
            result.Area.Scenario_uncertainty.data.upper,
            da_decomp.sel(level="model_lower"),
        )
        npt.assert_allclose(  # Upper portion due to scenario uncertainty
            result.Area.I.data.lower,
            da_decomp.sel(level="model_upper"),
        )
        npt.assert_allclose(
            result.Area.I.data.upper,
            da_decomp.sel(level="scenario_upper"),
        )

    def test_plot_uncertainty_interval_decomposition_internal_only(self):
        """Test in case where only internal variability is present."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"realization": 231},
        ).isel(lon=0, lat=0)
        result = ds.climepi.plot_uncertainty_interval_decomposition()
        assert list(result.data.keys()) == [
            ("Area", "Internal_variability"),
            ("Curve", "Mean"),
        ]

    def test_plot_uncertainty_interval_decomposition_model_only(self):
        """Test with only model uncertainty (not estimating internal variability)."""
        ds = generate_dataset(
            data_var="temperature",
            extra_dims={"model": 17},
        ).isel(lon=0, lat=0)
        result = ds.climepi.plot_uncertainty_interval_decomposition(
            internal_variability_method="direct"
        )
        assert list(result.data.keys()) == [
            ("Area", "Model_uncertainty"),
            ("Area", "I"),  # unlabelled upper portion due to model uncertainty
            ("Curve", "Mean"),
        ]

    def test_plot_uncertainty_interval_decomposition_no_model(self):
        """Test with no model uncertainty, estimating internal variability."""
        ds = generate_dataset(
            data_var="temperature",
            frequency="monthly",
            extra_dims={"scenario": 17},
        ).isel(lon=0, lat=0)
        result = ds.climepi.plot_uncertainty_interval_decomposition()
        assert list(result.data.keys()) == [
            ("Area", "Scenario_uncertainty"),
            ("Area", "I"),  # unlabelled upper portion due to scenario uncertainty
            ("Area", "Internal_variability"),
            ("Curve", "Mean"),
        ]
        # Internal variability is not estimated from too few time points to fit.
        result = ds.isel(
            time=[0, 1, 2]
        ).climepi.plot_uncertainty_interval_decomposition()
        assert list(result.data.keys()) == [
            ("Area", "Scenario_uncertainty"),
            ("Area", "I"),
            ("Curve", "Mean"),
        ]

    def test_plot_uncertainty_interval_decomposition_gap(self):
        """
        Test with a gap in time.

        Each area should be drawn separately on each side of the gap, and the baseline
        should have missing values at the gap.
        """
        ds = generate_dataset(
            data_var="temperature",
            frequency="monthly",
            extra_dims={"scenario": 2, "model": 2, "realization": 3},
        ).isel(lon=0, lat=0, time=[0, 1, 2, 12, 13, 14])
        result = ds.climepi.plot_uncertainty_interval_decomposition()
        assert list(result.data.keys()) == [
            ("Area", "Scenario_uncertainty", "I"),
            ("Area", "Scenario_uncertainty", "II"),
            ("Area", "I"),
            ("Area", "II"),
            ("Area", "Model_uncertainty", "I"),
            ("Area", "Model_uncertainty", "II"),
            ("Area", "III"),
            ("Area", "IV"),
            ("Area", "Internal_variability", "I"),
            ("Area", "Internal_variability", "II"),
            ("Curve", "Mean"),
        ]
        areas = [element for element in result if isinstance(element, hv.Area)]
        for area, time_inds in zip(
            areas, itertools.cycle([[0, 1, 2], [3, 4, 5]]), strict=False
        ):
            npt.assert_equal(
                area.dimension_values("time"), ds["time"].values[time_inds]
            )
        da_decomp = ds.climepi.uncertainty_interval_decomposition()["temperature"]
        npt.assert_allclose(
            result.Area.Internal_variability.II.data.upper,
            da_decomp.sel(level="internal_upper").isel(time=[3, 4, 5]),
        )
        baseline = result.Curve.Mean.dimension_values("temperature")
        assert np.isnan(baseline[3])
        npt.assert_allclose(
            np.delete(baseline, 3), da_decomp.sel(level="baseline").values
        )


def test__process_data_var_argument():
    """Test the _process_data_var_argument method of ClimEpiDatasetAccessor."""
    ds1 = generate_dataset(data_var="temperature")
    ds2 = generate_dataset(data_var=["temperature", "precipitation"])
    assert ds1.climepi._process_data_var_argument("temperature") == "temperature"
    assert ds1.climepi._process_data_var_argument(["temperature"], as_list=True) == [
        "temperature"
    ]
    assert ds1.climepi._process_data_var_argument() == "temperature"
    assert ds1.climepi._process_data_var_argument(as_list=True) == ["temperature"]
    with pytest.raises(ValueError):
        ds1.climepi._process_data_var_argument(["temperature"])
    assert ds2.climepi._process_data_var_argument("precipitation") == "precipitation"
    assert ds2.climepi._process_data_var_argument(
        ["temperature", "precipitation"], as_list=True
    ) == [
        "temperature",
        "precipitation",
    ]
    assert ds2.climepi._process_data_var_argument(as_list=True) == [
        "temperature",
        "precipitation",
    ]
    with pytest.raises(ValueError):
        ds2.climepi._process_data_var_argument()
    with pytest.raises(ValueError):
        ds2.climepi._process_data_var_argument(["temperature", "precipitation"])
    with pytest.raises(ValueError):
        ds2.climepi._process_data_var_argument(
            {"temperature": "precipitation"}, as_list=True
        )
