"""
Unit tests for model classes in the epimod subpackage.

The EpiModel and SuitabilityModel classes are tested.
"""

import io

import holoviews as hv
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt

import climepi  # noqa
from climepi import epimod
from climepi.testing.fixtures import generate_dataset


class TestEpiModel:
    """Class defining tests for the EpiModel base class."""

    def test_init(self):
        """Test that the EpiModel class can be instantiated."""
        model = epimod.EpiModel()
        assert model is not None

    def test_run(self):
        """
        Test that the run method raises a NotImplementedError.

        (This method should be overridden in subclasses.)
        """
        model = epimod.EpiModel()
        ds = generate_dataset()
        with pytest.raises(NotImplementedError):
            model.run(ds)


class TestSuitabilityModel:
    """Class defining tests for the SuitabilityModel class."""

    def test_init_range(self):
        """Test that the class can be instantiated with a temperature range."""
        model = epimod.SuitabilityModel(temperature_range=(0, 1))
        assert isinstance(model, epimod.EpiModel)
        assert model.temperature_range == (0, 1)
        assert model.suitability_table is None
        assert model._suitability_var_name == "suitability"
        assert model._suitability_var_long_name == "Suitability"

    def test_init_table(self):
        """Test that the class can be instantiated with a suitability table."""
        # Inferred long_name from variable name
        suitability_table1 = xr.Dataset(
            {
                "hello_there": (("general", "kenobi"), [[0.5, 0.6], [0.7, 0.8]]),
            }
        )
        model1 = epimod.SuitabilityModel(suitability_table=suitability_table1)
        xrt.assert_equal(model1.suitability_table, suitability_table1)
        assert model1.temperature_range is None
        assert model1._suitability_var_name == "hello_there"
        assert model1._suitability_var_long_name == "Hello there"
        assert model1.suitability_table["hello_there"].attrs == {
            "long_name": "Hello there"
        }
        assert suitability_table1["hello_there"].attrs == {}
        # Suitability table with long_name attribute
        suitability_table2 = suitability_table1.copy()
        suitability_table2["hello_there"].attrs["long_name"] = "Kenobi"
        model2 = epimod.SuitabilityModel(suitability_table=suitability_table2)
        xrt.assert_equal(model2.suitability_table, suitability_table2)
        assert model2.temperature_range is None
        assert model2._suitability_var_name == "hello_there"
        assert model2._suitability_var_long_name == "Kenobi"
        assert model2.suitability_table["hello_there"].attrs == {"long_name": "Kenobi"}
        # Pass suitability_var_long_name argument
        model3 = epimod.SuitabilityModel(
            suitability_table=suitability_table2,
            suitability_var_long_name="Bold one",
        )
        assert model3._suitability_var_long_name == "Bold one"
        assert model3.suitability_table["hello_there"].attrs == {
            "long_name": "Bold one"
        }
        # Error passing suitability table with multiple independent variables
        suitability_table3 = suitability_table1.copy()
        suitability_table3["you"] = suitability_table3["hello_there"]
        with pytest.raises(ValueError, match="single data variable"):
            epimod.SuitabilityModel(suitability_table=suitability_table3)
        # Error passing both temperature range and suitability table
        with pytest.raises(
            ValueError, match="temperature_range argument should not be provided"
        ):
            epimod.SuitabilityModel(
                temperature_range=(0, 1),
                suitability_table=suitability_table1,
            )
        # Error passing both suitability table and suitability_var_name
        with pytest.raises(
            ValueError, match="suitability_var_name argument should not be provided"
        ):
            epimod.SuitabilityModel(
                suitability_table=suitability_table1,
                suitability_var_name="there",
            )

    def test_run_range(self):
        """Test the run method with a temperature range."""
        model = epimod.SuitabilityModel(temperature_range=(0, 0.5))
        ds_clim = generate_dataset(data_var="temperature", frequency="monthly")
        ds_clim.attrs = {"did": "you"}
        temperature_attrs = {"long_name": "Temperature", "units": "°C"}
        ds_clim["temperature"].attrs = temperature_attrs
        ds_suitability = model.run(ds_clim)
        npt.assert_equal(
            ds_suitability["suitability"].values, ds_clim["temperature"].values < 0.5
        )
        assert ds_suitability.attrs == ds_clim.attrs
        assert ds_suitability["suitability"].dtype == bool
        assert ds_suitability["suitability"].attrs == {"long_name": "Suitability"}
        assert ds_clim["temperature"].attrs == temperature_attrs
        xrt.assert_equal(
            ds_suitability[["lon_bnds", "lat_bnds", "time_bnds"]],
            ds_clim[["lon_bnds", "lat_bnds", "time_bnds"]],
        )
        # Check that running return_yearly_portion_suitable=True gives the same result
        # as calculating months suitable from the suitability dataset.
        ds_months_suitable = model.run(ds_clim, return_yearly_portion_suitable=True)
        xrt.assert_equal(
            ds_months_suitable,
            ds_suitability.climepi.yearly_portion_suitable(),
        )

    def test_run_drop_incomplete(self):
        """
        Test the run method with drop_incomplete=True.

        The climate data cover January 2000 to March 2001, so only 2000 should be left.
        """
        model = epimod.SuitabilityModel(temperature_range=(0, 0.5))
        ds_clim = generate_dataset(data_var="temperature", frequency="monthly")
        result = model.run(
            ds_clim,
            return_yearly_portion_suitable=True,
            suitability_threshold=0.5,
            drop_incomplete=True,
        )
        expected = model.run(
            ds_clim.isel(time=slice(12)),
            return_yearly_portion_suitable=True,
            suitability_threshold=0.5,
        )
        xrt.assert_identical(result, expected)
        assert result.time.dt.year.values.tolist() == [2000]
        # drop_incomplete is ignored when returning the full suitability dataset
        xrt.assert_identical(
            model.run(ds_clim, drop_incomplete=True), model.run(ds_clim)
        )

    def test_run_temp_table(self):
        """Test the run method with a temperature-dependent suitability table."""
        suitability_table = xr.Dataset(
            {"hello": (("there", "temperature"), [[0, 0.5, 1], [1, 1, 1]])},
            coords={"temperature": [0, 1, 2], "there": [0, 1]},
        )
        suitability_table["hello"].attrs = {
            "units": "kenobi",
        }
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        ds_clim = xr.Dataset({"temperature": ("lat", [-0.5, 1, 0.51, 1.75, 2.5])})
        ds_suitability = model.run(ds_clim)
        suitability_values_expected = [  # nearest neighbor interpolation
            [0, 0.5, 0.5, 1, 1],
            [1, 1, 1, 1, 1],
        ]
        npt.assert_equal(
            ds_suitability["hello"].transpose("there", "lat").values,
            suitability_values_expected,
        )
        assert ds_suitability["hello"].attrs == {
            "long_name": "Hello",
            "units": "kenobi",
        }

    def test_run_temp_precip_table(self):
        """Test the run method with a temp/precip-dependent suitability table."""
        suitability_table = xr.Dataset(
            {
                "suitability": (
                    ("general", "temperature", "precipitation"),
                    [[[0, 0.5], [0.75, 1], [0.25, 0.69]], [[0, 0], [0, 0], [0, 0]]],
                ),
            },
            coords={
                "temperature": [0, 1, 2],
                "precipitation": [0, 1],
                "general": ["kenobi", "grievous"],
            },
        )
        suitability_table["suitability"].attrs = {
            "long_name": "hello",
            "units": "there",
        }
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        ds_clim = xr.Dataset(
            {
                "temperature": ("lat", [-0.3, 0, 1.5, 0.7, 2, 4]),
                "precipitation": ("lat", [-0.5, 1, 0.25, 0.75, 0.3, 0.8]),
            }
        )
        ds_suitability = model.run(ds_clim)
        suitability_values_expected = [  # nearest neighbor interpolation
            [0, 0.5, 0.25, 1, 0.25, 0.69],
            [0, 0, 0, 0, 0, 0],
        ]
        npt.assert_equal(
            ds_suitability["suitability"].transpose("general", "lat").values,
            suitability_values_expected,
        )
        assert ds_suitability["suitability"].attrs == {
            "long_name": "hello",
            "units": "there",
        }

    @pytest.mark.parametrize(
        "dims,dim",
        [
            (["temperature"], "temperature"),
            (["temperature", "precipitation"], "temperature"),
            (["temperature", "precipitation"], "precipitation"),
        ],
    )
    @pytest.mark.parametrize(
        "vals,message",
        [
            (None, "must have {dim} values"),
            ([0], "regular grid of at least two {dim} values"),
            ([1, 1, 1], "regular grid of at least two {dim} values"),
            ([0, 1, 1.5], "regular grid of at least two {dim} values"),
            ([0, np.inf], "regular grid of at least two {dim} values"),
        ],
    )
    def test_run_table_grid_errors(self, dims, dim, vals, message):
        """Test that running a model needs equally spaced values in its table."""
        coords = {name: [0, 1, 2] for name in dims} | {dim: vals or [0, 1, 2]}
        suitability_table = xr.Dataset(
            {"suitability": (dims, np.ones([len(coords[name]) for name in dims]))},
            coords=coords,
        )
        if vals is None:
            suitability_table = suitability_table.drop_vars(dim)
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        ds_clim = xr.Dataset({name: ("lat", [0.5, 1]) for name in dims})
        with pytest.raises(ValueError, match=message.format(dim=dim)):
            model.run(ds_clim)

    def test_plot_suitability_range(self):
        """Test the plot_suitability method with a temperature range."""
        model = epimod.SuitabilityModel(temperature_range=(0, 1))
        result = model.plot_suitability(color="red")
        assert isinstance(result, hv.Curve)
        assert result.kdims[0].pprint_label == "Temperature (°C)"
        assert result.vdims[0].pprint_label == "Suitability"
        npt.assert_allclose(
            result.data.suitability.values,
            (result.data.index.values >= 0) & (result.data.index.values <= 1),
        )

    def test_plot_suitability_temp_table(self):
        """Test plot_suitability with a temp-dependent suitability table."""
        suitability_table = xr.Dataset(
            {"suitability": ("temperature", [False, True, False])},
            coords={"temperature": [0, 1, 2]},
        )
        suitability_table["suitability"].attrs = {
            "long_name": "hello there",
            "units": "general kenobi",
        }
        suitability_table["temperature"].attrs = {
            "long_name": "Temperature",
            "units": "°C",
        }
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        result = model.plot_suitability(color="blue")
        assert isinstance(result, hv.Curve)
        assert result.kdims[0].pprint_label == "Temperature (°C)"
        assert result.vdims[0].pprint_label == "hello there (general kenobi)"

    def test_plot_suitability_threshold(self):
        """Test that plot_suitability marks a threshold on temperature-only plots."""
        suitability_table = xr.Dataset(
            {"suitability": (("temperature", "precipitation"), [[0, 0.5], [0.75, 1]])},
            coords={"temperature": [0, 1], "precipitation": [0, 1]},
        )
        model = epimod.SuitabilityModel(
            suitability_table=suitability_table.isel(precipitation=0)
        )
        result = model.plot_suitability(suitability_threshold=0.4, title="Title")
        assert isinstance(result, hv.Overlay)
        curve, line = result
        assert isinstance(curve, hv.Curve)
        assert curve.opts.get("plot").kwargs["title"] == "Title"
        assert isinstance(line, hv.HLine)
        assert line.data == 0.4
        assert line.opts.get("style").kwargs["line_dash"] == "dashed"
        # The threshold is ignored if suitability also depends on precipitation.
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        result = model.plot_suitability(suitability_threshold=0.4)
        assert isinstance(result, hv.Image)

    def test_plot_suitability_temp_precip_table(self):
        """Test plot_suitability with a temp/precip-dependent suitability table."""
        suitability_table = xr.Dataset(
            {
                "suitability": (
                    ("temperature", "precipitation"),
                    [[0, 0.5], [0.75, 1], [0.25, 0.69]],
                ),
            },
            coords={
                "temperature": [0, 1, 2],
                "precipitation": [0, 1],
            },
        )
        suitability_table["temperature"].attrs = {
            "long_name": "Temperature",
            "units": "°C",
        }
        suitability_table["precipitation"].attrs = {
            "long_name": "Precipitation",
            "units": "mm/day",
        }
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        result = model.plot_suitability()
        assert isinstance(result, hv.Image)
        assert result.kdims[0].pprint_label == "Temperature (°C)"
        assert result.kdims[1].pprint_label == "Precipitation (mm/day)"
        assert result.vdims[0].pprint_label == "Suitability"

    def test_get_max_suitability_range(self):
        """Test the get_max_suitability method with a temperature range."""
        model = epimod.SuitabilityModel(temperature_range=(0.5, 19))
        result = model.get_max_suitability()
        npt.assert_equal(result, 1)

    def test_get_max_suitability_table(self):
        """Test the get_max_suitability method with a suitability table."""
        suitability_table = xr.Dataset(
            {"hello": ("there", [0, 3.5, 1])},
            coords={"there": [0, 1, 2]},
        )
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        result = model.get_max_suitability()
        npt.assert_equal(result, 3.5)

    @pytest.mark.parametrize("format", ["NETCDF4", "NETCDF3_64BIT"])
    @pytest.mark.parametrize("stream", [False, True])
    def test_netcdf_round_trip(self, tmp_path, format, stream):
        """Test that a model saved by to_netcdf is loaded by from_file."""
        suitability_table = xr.Dataset(
            {
                "hello": (
                    ("temperature", "precipitation", "sample"),
                    np.arange(12.0).reshape(3, 2, 2),
                    {"long_name": "Hello there"},
                )
            },
            coords={
                "temperature": [10, 15, 20],
                "precipitation": [0, 0.5],
                "sample": [0, 1],
            },
        )
        suitability_table["temperature"].attrs["units"] = "°C"
        path = tmp_path / "model.nc"
        epimod.SuitabilityModel(suitability_table=suitability_table).to_netcdf(
            path, format=format
        )
        model = epimod.SuitabilityModel.from_file(
            io.BytesIO(path.read_bytes()) if stream else path
        )
        assert type(model) is epimod.SuitabilityModel
        xrt.assert_identical(model.suitability_table, suitability_table)
        assert model._suitability_var_long_name == "Hello there"
        # The file is not left open, so it can be replaced.
        model.to_netcdf(path)
        xrt.assert_identical(
            epimod.SuitabilityModel.from_file(str(path)).suitability_table,
            suitability_table,
        )

    def test_to_netcdf_range(self, tmp_path):
        """Test that to_netcdf refuses a model without a suitability table."""
        model = epimod.SuitabilityModel(temperature_range=(15, 30))
        with pytest.raises(ValueError, match="only available for suitability table"):
            model.to_netcdf(tmp_path / "model.nc")

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "text,dims,values",
        [
            # Rows are sorted, and empty ones left out.
            (
                "Temperature , my_risk\n20,0.5\n10,0\n15,1\n,\n",
                ["temperature"],
                [0, 1, 0.5],
            ),
            (
                "temperature,my_risk\n10,FALSE\n15,TRUE\n20,FALSE\n,\n",
                ["temperature"],
                [False, True, False],
            ),
            (
                "precipitation,temperature,my_risk\n"
                "0,10,1\n0,15,2\n0,20,3\n0.5,10,4\n0.5,15,5\n0.5,20,6\n",
                ["temperature", "precipitation"],
                [[1, 4], [2, 5], [3, 6]],
            ),
        ],
    )
    def test_from_file_csv(self, tmp_path, text, dims, values, stream):
        """Test loading a model from a CSV file, from its path or contents."""
        path = tmp_path / "model.csv"
        path.write_text(text)
        model = epimod.SuitabilityModel.from_file(
            io.BytesIO(text.encode()) if stream else path
        )
        coords = {
            "temperature": (
                "temperature",
                [10, 15, 20],
                {"long_name": "Temperature", "units": "°C"},
            ),
            "precipitation": (
                "precipitation",
                [0, 0.5],
                {"long_name": "Precipitation", "units": "mm/day"},
            ),
        }
        expected = xr.Dataset(
            {"my_risk": (dims, values, {"long_name": "My risk"})},
            coords={dim: coords[dim] for dim in dims},
        )
        xrt.assert_identical(model.suitability_table, expected)
        assert model.suitability_table["my_risk"].dtype == expected["my_risk"].dtype

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
    @pytest.mark.parametrize(
        "header,name",
        [("Rate at 25 °C (1/day)", "Rate_at_25_C_1_day"), ("%", "suitability")],
    )
    def test_from_file_csv_header(self, tmp_path, header, name, encoding):
        """
        Test using a CSV column whose name cannot be that of a NetCDF variable.

        The name is kept to label plots, including from a file saved by Excel. The model
        can be run and saved.
        """
        text = f"temperature,{header}\n10,0\n20,0.5\n"
        model = epimod.SuitabilityModel.from_file(io.BytesIO(text.encode(encoding)))
        assert list(model.suitability_table.data_vars) == [name]
        ds_epi = model.run(xr.Dataset({"temperature": ("time", [11, 19])}))
        npt.assert_equal(ds_epi[name].values, [0, 0.5])
        assert ds_epi[name].attrs["long_name"] == header
        ds_epi.to_netcdf(tmp_path / "output.nc")
        model.to_netcdf(tmp_path / "model.nc")
        reloaded = epimod.SuitabilityModel.from_file(tmp_path / "model.nc")
        xrt.assert_identical(reloaded.suitability_table, model.suitability_table)

    @pytest.mark.parametrize("name", ["time", "model"])
    def test_from_file_climate_coord_name(self, name):
        """Test using a file whose suitability has the name of a climate coordinate."""
        contents = f"temperature,{name}\n10,0\n20,0.5\n".encode()
        model = epimod.SuitabilityModel.from_file(io.BytesIO(contents))
        ds_clim = xr.Dataset(
            {"temperature": (("model", "time"), [[11, 19]])},
            coords={"model": ["a"], "time": [0, 1]},
        )
        ds_epi = model.run(ds_clim)
        assert list(ds_epi.data_vars) == [f"{name}_suitability"]
        npt.assert_equal(ds_epi[f"{name}_suitability"].values, [[0, 0.5]])
        xrt.assert_equal(ds_epi.coords.to_dataset(), ds_clim.coords.to_dataset())

    def test_run_unsigned_integer_table(self):
        """Test a table with decreasing coordinates of an unsigned integer type."""
        coord = np.array([30, 20, 10], dtype="uint16")
        temperature = [9, 10, 20, 31]
        ds_clim = xr.Dataset(
            {"temperature": ("time", temperature), "precipitation": ("time", [20] * 4)}
        )
        for dims in (["temperature"], ["temperature", "precipitation"]):
            suitability = np.arange(3).reshape([3] + [1] * (len(dims) - 1))
            table = xr.Dataset(
                {"risk": (dims, np.broadcast_to(suitability, [3] * len(dims)))},
                coords={dim: coord for dim in dims},
            )
            ds_epi = epimod.SuitabilityModel(suitability_table=table).run(ds_clim)
            npt.assert_equal(ds_epi["risk"].values, [2, 2, 1, 0])

    def test_netcdf_round_trip_not_finite(self, tmp_path):
        """Test that a NetCDF file can have missing or infinite suitability values."""
        suitability_table = xr.Dataset(
            {"suitability": ("temperature", [0, np.nan, np.inf])},
            coords={"temperature": [10, 20, 30]},
        )
        path = tmp_path / "model.nc"
        model = epimod.SuitabilityModel(suitability_table=suitability_table)
        model.to_netcdf(path)
        xrt.assert_identical(
            epimod.SuitabilityModel.from_file(path).suitability_table,
            model.suitability_table,
        )

    @pytest.mark.parametrize(
        "contents,message",
        [
            (b"", "not a readable NetCDF or CSV file"),
            (b"a,b\n1,2\n1,2,3\n", "not a readable NetCDF or CSV file"),
            (b"temperature,a\n10,0,0\n10,5,1\n", "more values than there are column"),
            (b"\x89PNG\r\n", "must have a temperature column"),
            (b"a,b\n1,2\n", "must have a temperature column"),
            (b"temperature\n1\n2\n", "one column of suitability values"),
            (b"temperature,a,b\n1,2,3\n", "one column of suitability values"),
            (b"temperature,a\n1,high\n2,low\n", "must be finite numbers"),
            (b"temperature,a\n1,0.5\n2,\n", "with none empty"),
            (b"temperature,a\n1,0.5\n2,inf\n", "must be finite numbers"),
            (b"temperature,a\n", "must be finite numbers"),
            (b"temperature,a\n1,0\n1,1\n", "one row for each temperature\\."),
            (
                b"temperature,precipitation,a\n1,0,0\n1,0,1\n",
                "one row for each temperature and precipitation\\.",
            ),
            (
                b"temperature,precipitation,a\n1,0,0\n1,1,1\n2,0,1\n",
                "every combination",
            ),
            (b"temperature,a\n1,0\n2,0\n4,1\n", "at least two temperature values"),
            (
                b"temperature,precipitation,a\n1,0,0\n2,0,1\n",
                "at least two precipitation values",
            ),
        ],
    )
    def test_from_file_errors(self, contents, message):
        """Test that from_file explains why a file cannot be used."""
        with pytest.raises(ValueError, match=message):
            epimod.SuitabilityModel.from_file(io.BytesIO(contents))


@pytest.mark.parametrize(
    "suitability_vals_in,suitability_threshold, stat, quantile, rescale, "
    "suitability_vals_out_expected, temperature_range_out_expected",
    [
        ([[0, 1, 3], [0, 0, 0]], 0, "mean", None, False, [2 / 3, 0], None),
        ([[0, 2, 3], [0, 0, 0]], None, "median", None, True, [1, 0], None),
        (
            [[False, False, True, True], [False, True, False, False]],
            None,
            "quantile",
            0.5,
            False,
            [True, False],
            None,
        ),
        (
            [list(range(100))],
            None,
            "quantile",
            [0.25, 0.75],
            False,
            [[24.75, 74.25]],
            None,
        ),
        (
            [[0, 2, 4], [0, 1, 0]],
            None,
            None,
            None,
            "mean",
            [[0, 1, 2], [0, 0.5, 0]],
            None,
        ),
        (
            [[False], [True], [True], [False]],
            None,
            "median",
            None,
            False,
            None,
            (0.5, 2.5),
        ),
    ],
)
def test_reduce(
    suitability_vals_in,
    suitability_threshold,
    stat,
    quantile,
    rescale,
    suitability_vals_out_expected,
    temperature_range_out_expected,
):
    """Test the reduce method of SuitabilityModel."""
    suitability_table_in = xr.Dataset(
        {
            "suitability": (("temperature", "sample"), suitability_vals_in),
        },
        coords={"temperature": range(len(suitability_vals_in))},
    )
    model = epimod.SuitabilityModel(suitability_table=suitability_table_in)
    reduced_model = model.reduce(
        suitability_threshold=suitability_threshold,
        stat=stat,
        quantile=quantile,
        rescale=rescale,
    )
    if temperature_range_out_expected is not None:
        npt.assert_equal(
            reduced_model.temperature_range,
            temperature_range_out_expected,
        )
        return
    npt.assert_equal(
        reduced_model.suitability_table["suitability"]
        .transpose("temperature", ...)
        .values,
        suitability_vals_out_expected,
    )


@pytest.mark.parametrize(
    "kwargs,units_expected",
    [
        ({"stat": "mean"}, "per day"),
        ({"stat": "mean", "rescale": True}, None),
        ({"suitability_threshold": 0.5}, None),
        ({"suitability_threshold": 0.5, "stat": "mean"}, None),
    ],
)
def test_reduce_units(kwargs, units_expected):
    """Test that the reduce method only keeps units that still apply."""
    suitability_table = xr.Dataset(
        {
            "suitability": (
                ("temperature", "sample"),
                [[0, 1], [2, 3]],
                {"long_name": "Suitability", "units": "per day"},
            ),
        },
        coords={"temperature": range(2)},
    )
    model = epimod.SuitabilityModel(suitability_table=suitability_table)
    result = model.reduce(**kwargs).suitability_table
    assert result.suitability.attrs.get("units") == units_expected
    assert result.suitability.attrs["long_name"] == "Suitability"
    assert model.suitability_table.suitability.attrs["units"] == "per day"


def test_reduce_errors():
    """Test reduce method raises errors for invalid inputs."""
    suitability_table = xr.Dataset(
        {
            "suitability": (("temperature", "sample"), [[0, 1], [0, 0]]),
        },
        coords={"temperature": range(2)},
    )
    # Error using temperature range-based model
    with pytest.raises(
        ValueError, match="only available for suitability table-based models"
    ):
        epimod.SuitabilityModel(temperature_range=(0, 1)).reduce()
    # Error passing invalid stat
    with pytest.raises(ValueError, match="stat must be one of"):
        epimod.SuitabilityModel(suitability_table=suitability_table).reduce(stat="max")
    # Error passing stat="quantile" without quantile
    with pytest.raises(ValueError, match="quantile must be specified"):
        epimod.SuitabilityModel(suitability_table=suitability_table).reduce(
            stat="quantile"
        )
    # Error passing invalid rescale argument
    with pytest.raises(ValueError, match="rescale must be one of"):
        epimod.SuitabilityModel(suitability_table=suitability_table).reduce(
            rescale="max"
        )
