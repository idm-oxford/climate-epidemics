"""
Unit tests for the _data_getter_class module of the climdata subpackage.

The ClimateDataGetter class is tested.
"""

import itertools
import pathlib
import tempfile
from contextlib import nullcontext
from unittest.mock import MagicMock, call, patch

import dask
import dask.array as da
import netCDF4  # noqa (avoids warning https://github.com/pydata/xarray/issues/7259)
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt

import climepi  # noqa
from climepi.climdata import _utils as climdata_utils
from climepi.climdata._data_getter_class import CACHE_DIR, ClimateDataGetter
from climepi.testing.fixtures import generate_dataset


class Canceled(Exception):
    """Exception raised by progress callbacks to cancel a retrieval in tests."""


def test_init():
    """Test the __init__ method of the ClimateDataGetter class."""
    data_getter = ClimateDataGetter(
        frequency="daily",
        subset={"models": ["googly"], "locations": ["gabba"]},
    )
    for attr, value in (
        ("data_source", ""),
        ("remote_open_possible", False),
        ("available_years", []),
        ("available_scenarios", []),
        ("available_models", []),
        ("available_realizations", []),
        ("lon_res", None),
        ("lat_res", None),
        ("_frequency", "daily"),
        (
            "_subset",
            {
                "years": [],
                "scenarios": [],
                "models": ["googly"],
                "realizations": [],
                "locations": ["gabba"],
                "lons": None,
                "lats": None,
                "lon_range": None,
                "lat_range": None,
            },
        ),
        ("_temp_save_dir", None),
        ("_temp_file_names", None),
        ("_ds_temp", None),
        ("_save_dir", CACHE_DIR),
        ("_file_name_da", None),
        ("_file_names", None),
    ):
        assert getattr(data_getter, attr) == value, f"Attribute {attr} is not {value}."


@pytest.mark.parametrize(
    "years,year_str_expected,warning_expected",
    [
        ([2015], "2015", False),
        ([2015, 2016], "2015_to_2016", False),
        (np.arange(2015, 2200), "2015_to_2199", False),
        ([2015, 2016, 2018, 2100], "2015_2016_2018_2100", False),
        (np.arange(2015, 2200, step=2), "2015_by_2_to_2199", False),
        (
            np.append(np.arange(2015, 2026), 3000),
            "_".join([str(y) for y in np.append(np.arange(2015, 2026), 3000)]),
            True,
        ),
    ],
)
@pytest.mark.parametrize(
    "locations,lon_range,lat_range,loc_strs_expected",
    [
        (None, None, None, ("all",)),
        (["gabba"], None, None, ("gabba",)),
        (["mcg"], None, None, ("mcg",)),
        (["gabba", "mcg", "waca"], None, [8, 15], ("gabba", "mcg", "waca")),
        (
            ["Port of Spain", "Biel/Bienne", 'a<b>c:d"e\\f|g?h*i'],
            None,
            None,
            ("Port_of_Spain", "Biel_Bienne", "a_b_c_d_e_f_g_h_i"),
        ),
        (None, [8, 15], None, ("lon_8_to_15",)),
        (None, None, [7, 44], ("lat_7_to_44",)),
        (None, [7.5, 72], [-6, 17.33], ("lon_7_5_to_72_lat_m6_to_17_33",)),
    ],
)
def test_file_name_da(
    years,
    year_str_expected,
    warning_expected,
    locations,
    lon_range,
    lat_range,
    loc_strs_expected,
):
    """Test the file_name_da property of the ClimateDataGetter class."""
    scenarios = ["overcast", "sunny"]
    models = ["length", "inswinger", "bouncer"]
    realizations = np.arange(1, 3)
    data_getter = ClimateDataGetter(
        subset={
            "scenarios": scenarios,
            "models": models,
            "realizations": realizations,
            "years": years,
            "locations": locations,
            "lon_range": lon_range,
            "lat_range": lat_range,
        },
    )
    data_getter.data_source = "broad"
    assert data_getter._file_name_da is None
    with pytest.warns(UserWarning) if warning_expected else nullcontext():
        result = data_getter.file_name_da
    xrt.assert_identical(data_getter._file_name_da, result)
    if locations is not None:
        location_dim_expected = np.atleast_1d(locations).tolist()
    else:
        location_dim_expected = list(loc_strs_expected)
    npt.assert_equal(result["location"].values, np.array(location_dim_expected))
    npt.assert_equal(result["scenario"].values, np.array(scenarios))
    npt.assert_equal(result["model"].values, np.array(models))
    npt.assert_equal(result["realization"].values, np.array(realizations))
    for (location, loc_str_expected), scenario, model, realization in itertools.product(
        zip(location_dim_expected, loc_strs_expected, strict=True),
        scenarios,
        models,
        realizations,
    ):
        file_name_result = result.sel(
            location=location, scenario=scenario, model=model, realization=realization
        ).item()
        file_name_expected = (
            f"broad_monthly_{year_str_expected}_{loc_str_expected}"
            + f"_{scenario}_{model}_{realization}.nc"
        )
        assert file_name_result == file_name_expected


def test_file_names():
    """Test the file_names property of the ClimateDataGetter class."""
    data_getter = ClimateDataGetter(
        frequency="monthly",
        subset={
            "scenarios": ["overcast", "sunny"],
            "models": ["length"],
            "realizations": np.arange(1, 3),
            "years": [2015, 2016, 2018, 2100],
            "locations": ["gabba", "mcg"],
        },
    )
    data_getter.data_source = "broad"
    assert data_getter._file_names is None
    result = data_getter.file_names
    assert data_getter._file_names == result
    expected = [
        "broad_monthly_2015_2016_2018_2100_" + comb + ".nc"
        for comb in [
            "gabba_overcast_length_1",
            "gabba_overcast_length_2",
            "gabba_sunny_length_1",
            "gabba_sunny_length_2",
            "mcg_sunny_length_1",
            "mcg_sunny_length_2",
            "mcg_overcast_length_1",
            "mcg_overcast_length_2",
        ]
    ]
    assert sorted(result) == sorted(expected)


@pytest.mark.parametrize("remote_open_possible", [True, False])
@pytest.mark.parametrize("download", [True, False])
@pytest.mark.parametrize("local_data_available", [True, False])
@pytest.mark.parametrize("force_remake", [True, False])
def test_get_data(remote_open_possible, download, local_data_available, force_remake):
    """Unit test for the get_data method of the ClimateDataGetter class."""
    subset = {
        "years": [2015],
        "scenarios": ["overcast"],
        "models": ["length"],
        "realizations": [1],
    }
    data_source = "warner"

    # Record the reported steps and the processing calls in order
    events = []
    progress = MagicMock(side_effect=lambda message, fraction: events.append(message))
    data_getter = ClimateDataGetter(subset=subset, progress=progress)
    data_getter.data_source = data_source
    data_getter.remote_open_possible = remote_open_possible

    def _open_local_data_side_effect():
        if not local_data_available and data_getter._ds is None:
            raise FileNotFoundError
        data_getter._ds = "variation"

    def _find_remote_data_side_effect():
        if data_getter.remote_open_possible:
            data_getter._ds = "stock"

    def _subset_remote_data_side_effect():
        if data_getter.remote_open_possible:
            data_getter._ds = "topspinner"

    def _open_temp_data_side_effect():
        events.append("_open_temp_data")
        data_getter._ds_temp = "googly"
        data_getter._ds = "googly"

    def _process_data_side_effect():
        events.append("_process_data")
        data_getter._ds = "flipper"

    def _delete_temp_side_effect():
        data_getter._temp_save_dir.rmdir()
        data_getter._temp_save_dir = None
        data_getter._ds_temp = "deleted"

    data_getter._open_local_data = MagicMock(side_effect=_open_local_data_side_effect)
    data_getter._find_remote_data = MagicMock(side_effect=_find_remote_data_side_effect)
    data_getter._subset_remote_data = MagicMock(
        side_effect=_subset_remote_data_side_effect
    )
    data_getter._download_remote_data = MagicMock()
    data_getter._open_temp_data = MagicMock(side_effect=_open_temp_data_side_effect)
    data_getter._process_data = MagicMock(side_effect=_process_data_side_effect)
    data_getter._save_processed_data = MagicMock()
    data_getter._delete_temporary = MagicMock(side_effect=_delete_temp_side_effect)

    if force_remake and not download:
        with pytest.raises(ValueError):
            data_getter.get_data(download=download, force_remake=force_remake)
        call_counts_expected = {
            "_open_local_data": 0,
            "_find_remote_data": 0,
            "_subset_remote_data": 0,
            "_download_remote_data": 0,
            "_open_temp_data": 0,
            "_process_data": 0,
            "_save_processed_data": 0,
            "_delete_temporary": 0,
        }
    elif not local_data_available and not download and not remote_open_possible:
        with pytest.raises(ValueError):
            data_getter.get_data(download=download, force_remake=force_remake)
        call_counts_expected = {
            "_open_local_data": 1,
            "_find_remote_data": 0,
            "_subset_remote_data": 0,
            "_download_remote_data": 0,
            "_open_temp_data": 0,
            "_process_data": 0,
            "_save_processed_data": 0,
            "_delete_temporary": 0,
        }
    else:
        result = data_getter.get_data(download=download, force_remake=force_remake)
        if force_remake:
            assert result == "variation"
            assert data_getter._ds == "variation"
            assert data_getter._ds_temp == "deleted"
            call_counts_expected = {
                "_open_local_data": 1,
                "_find_remote_data": 1,
                "_subset_remote_data": 1,
                "_download_remote_data": 1,
                "_open_temp_data": 1,
                "_process_data": 1,
                "_save_processed_data": 1,
                "_delete_temporary": 1,
            }
        elif local_data_available:
            assert result == "variation"
            assert data_getter._ds == "variation"
            assert data_getter._ds_temp is None
            call_counts_expected = {
                "_open_local_data": 1,
                "_find_remote_data": 0,
                "_subset_remote_data": 0,
                "_download_remote_data": 0,
                "_open_temp_data": 0,
                "_process_data": 0,
                "_save_processed_data": 0,
                "_delete_temporary": 0,
            }
        elif download:
            assert result == "variation"
            assert data_getter._ds == "variation"
            assert data_getter._ds_temp == "deleted"
            call_counts_expected = {
                "_open_local_data": 2,
                "_find_remote_data": 1,
                "_subset_remote_data": 1,
                "_download_remote_data": 1,
                "_open_temp_data": 1,
                "_process_data": 1,
                "_save_processed_data": 1,
                "_delete_temporary": 1,
            }
        else:
            assert result == "flipper"
            assert data_getter._ds == "flipper"
            assert data_getter._ds_temp is None
            call_counts_expected = {
                "_open_local_data": 1,
                "_find_remote_data": 1,
                "_subset_remote_data": 1,
                "_download_remote_data": 0,
                "_open_temp_data": 0,
                "_process_data": 1,
                "_save_processed_data": 0,
                "_delete_temporary": 0,
            }
    for method, count_expected in call_counts_expected.items():
        assert getattr(data_getter, method).call_count == count_expected, (
            f"Method {method} called {getattr(data_getter, method).call_count} "
            f"times, expected {count_expected}."
        )
    assert data_getter._temp_save_dir is None
    if not call_counts_expected["_find_remote_data"]:
        assert events == []
    elif call_counts_expected["_download_remote_data"]:
        assert events == [
            "Finding data on the server...",
            "Subsetting data...",
            "Processing data...",
            "_open_temp_data",
            "_process_data",
        ]
    else:
        assert events == [
            "Finding data on the server...",
            "Subsetting data...",
            "Processing data...",
            "_process_data",
        ]


@pytest.mark.parametrize("subset_before_download", [True, False])
@pytest.mark.parametrize("download", [True, False])
def test_get_data_console(subset_before_download, download, capsys):
    """
    Test the progress shown in the console by the get_data method by default.

    Each step should be printed, followed by where the data were saved (if they were
    downloaded), with the progress bars of steps closed.
    """
    data_getter = ClimateDataGetter(save_dir="outside/edge")
    data_getter.remote_open_possible = True
    data_getter._subset_before_download = subset_before_download
    for method in [
        "_find_remote_data",
        "_subset_remote_data",
        "_open_temp_data",
        "_delete_temporary",
    ]:
        setattr(data_getter, method, MagicMock())
    # The saved data are opened at the end of a download
    data_getter._open_local_data = MagicMock(side_effect=[FileNotFoundError, None])
    data_getter._download_remote_data = MagicMock(
        side_effect=lambda: data_getter._report_progress("Downloading data...", 0.5)
    )
    data_getter._process_data = MagicMock(
        side_effect=lambda: setattr(data_getter, "_ds", "flipper")
    )
    data_getter._save_processed_data = MagicMock(
        side_effect=lambda: data_getter._report_progress("Saving formatted data...", 1)
    )
    with patch.object(climdata_utils, "tqdm") as mock_tqdm:
        mock_tqdm.return_value.n = 0
        data_getter.get_data(download=download)
    steps = ["Finding data on the server..."]
    if subset_before_download:
        steps.append("Subsetting data...")
    if download:
        steps.extend(
            [
                "Downloading data...",
                "Processing data...",
                "Saving formatted data...",
                f"Formatted data saved to '{pathlib.Path('outside/edge')}'.",
            ]
        )
        assert mock_tqdm.call_count == 2
        assert mock_tqdm.return_value.close.call_count == 2
    else:
        steps.append("Processing data...")
        mock_tqdm.assert_not_called()
    assert capsys.readouterr().out.splitlines() == steps


@patch("requests.get", autospec=True)
def test_get_data_canceled(mock_get, tmp_path):
    """
    Test canceling a retrieval by raising an exception from the progress callback.

    The exception should stop the download at once and be passed on, with the
    temporary files removed and no data saved.
    """
    mock_get.return_value.headers = {"content-length": "3072"}
    mock_get.return_value.iter_content.return_value = [b"a" * 1024] * 3
    temp_dirs = []

    def _download_remote_data():
        temp_dirs.append(data_getter._temp_save_dir)
        data_getter._download_file("https://example.com/data/gabba.nc")

    def _progress(message, fraction):
        if message == "Downloading file 1 of 1..." and fraction is not None:
            raise Canceled

    data_getter = ClimateDataGetter(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
        progress=_progress,
    )
    data_getter._find_remote_data = MagicMock()
    data_getter._subset_remote_data = MagicMock()
    data_getter._download_remote_data = MagicMock(side_effect=_download_remote_data)
    data_getter._open_temp_data = MagicMock()
    with pytest.raises(Canceled):
        data_getter.get_data()
    mock_get.assert_called_once()
    data_getter._open_temp_data.assert_not_called()
    assert len(temp_dirs) == 1
    assert not temp_dirs[0].exists()
    assert data_getter._temp_save_dir is None
    assert not any(tmp_path.iterdir())


@patch("climepi.climdata._data_getter_class.time", autospec=True)
def test_wait(mock_time):
    """
    Test the _wait method of the ClimateDataGetter class.

    The step should be reported every second while waiting, so that the progress
    callback can stop the retrieval.
    """
    mock_time.monotonic.side_effect = [0, 0, 1, 2, 2.5]
    progress = MagicMock()
    data_getter = ClimateDataGetter(progress=progress)
    data_getter._wait(2.5, "Waiting...")
    assert [call.args for call in mock_time.sleep.call_args_list] == [
        (1,),
        (1,),
        (0.5,),
    ]
    assert progress.call_count == 4
    progress.assert_called_with("Waiting...", None)


@patch("requests.get", autospec=True)
def test_download_file(mock_get, tmp_path):
    """
    Test the _download_file method of the ClimateDataGetter class.

    The file should be downloaded to the temporary directory, reporting the fraction
    downloaded.
    """
    mock_get.return_value.headers = {"content-length": "2048"}
    mock_get.return_value.iter_content.return_value = [b"a" * 1024] * 2
    progress = MagicMock()
    data_getter = ClimateDataGetter(progress=progress)
    data_getter._temp_save_dir = tmp_path
    with patch.object(climdata_utils, "_REPORT_INTERVAL", 0):
        path = data_getter._download_file(
            "https://example.com/data/gabba.nc", number=2, count=3
        )
    assert path == tmp_path / "gabba.nc"
    assert path.read_bytes() == b"a" * 2048
    assert mock_get.call_args.args == ("https://example.com/data/gabba.nc",)
    assert [call.args for call in progress.call_args_list] == [
        ("Downloading file 2 of 3...", None),
        ("Downloading file 2 of 3...", 0.5),
        ("Downloading file 2 of 3...", 1),
        ("Downloading file 2 of 3...", 1),
        ("Downloading file 2 of 3...", 1),
    ]


def test_open_local_data(tmp_path):
    """Test the _open_local_data method of the ClimateDataGetter class."""
    scenarios = ["overcast", "sunny"]
    models = ["bouncer", "inswinger", "length"]
    realizations = np.arange(1, 3)
    locations = ["mcg", "gabba"]
    ds_in = generate_dataset(
        data_var="temperature",
        extra_dims={
            "scenario": scenarios,
            "model": models,
            "realization": realizations,
            "location": locations,
        },
    )
    ds_in["temperature"].attrs["units"] = "deg_C"

    def _mock_xr_open_mfdataset(file_name_list, **kwargs):
        _locations = [str(file_name).split("_")[-4] for file_name in file_name_list]
        _scenarios = [str(file_name).split("_")[-3] for file_name in file_name_list]
        _models = [str(file_name).split("_")[-2] for file_name in file_name_list]
        _realizations = [
            int(str(file_name).split("_")[-1].split(".")[0])
            for file_name in file_name_list
        ]
        _ds_list = [
            ds_in.sel(scenario=[S], model=[M], realization=[R], location=[L]).chunk(
                {"scenario": 1, "model": 1, "realization": 1, "location": 1}
            )
            for S, M, R, L in zip(
                _scenarios, _models, _realizations, _locations, strict=True
            )
        ]
        # Note data_vars="minimal" ensures correct bounds handling
        assert kwargs["data_vars"] == "minimal"
        ds = xr.combine_by_coords(_ds_list, data_vars="minimal")
        # Files opened together take the string width of the first file.
        ds["model"].encoding["dtype"] = np.dtype("<U6")
        return ds

    data_getter = ClimateDataGetter(
        subset={
            "scenarios": scenarios,
            "models": models,
            "realizations": realizations,
            "years": [2015, 2016, 2018, 2100],
            "locations": locations,
        },
        save_dir=tmp_path,
    )
    data_getter.data_source = "watto"
    for file_name in data_getter.file_names:
        (tmp_path / file_name).touch()

    with patch("xarray.open_mfdataset", _mock_xr_open_mfdataset):
        data_getter._open_local_data()

    ds_out = data_getter._ds
    xrt.assert_identical(ds_out, ds_in)
    assert "dtype" not in ds_out["model"].encoding

    # Check time bounds have been loaded into memory, but not other variables (the time
    # bounds are loaded to avoid encoding issues)
    assert isinstance(ds_out.time_bnds.data, np.ndarray)
    assert all(
        isinstance(ds_out[var].data, da.Array)
        for var in ["temperature", "lon_bnds", "lat_bnds"]
    )


@patch("xarray.open_mfdataset", autospec=True)
def test_open_local_data_missing_files(mock_xr_open_mfdataset, tmp_path):
    """
    Test the _open_local_data method of the ClimateDataGetter class without files.

    A FileNotFoundError naming the missing files should be raised without trying to
    open any file (HDF5 would print an error trace for a missing file).
    """
    data_getter = ClimateDataGetter(
        subset={
            "scenarios": ["overcast"],
            "models": ["bouncer"],
            "realizations": [0, 1],
            "years": [2015],
        },
        save_dir=tmp_path,
    )
    data_getter.data_source = "watto"
    saved, missing = data_getter.file_names
    (tmp_path / saved).touch()
    with pytest.raises(FileNotFoundError, match=f": {missing}$"):
        data_getter._open_local_data()
    mock_xr_open_mfdataset.assert_not_called()
    assert data_getter._ds is None


def test_find_remote_data():
    """
    Test the _find_remote_data method of the ClimateDataGetter.

    The method needs to be implemented in subclasses so should raise a
    NotImplementedError.
    """
    data_getter = ClimateDataGetter()
    with pytest.raises(NotImplementedError):
        data_getter._find_remote_data()


def test_subset_remote_data():
    """
    Test the _subset_remote_data method of the ClimateDataGetter.

    The method needs to be implemented in subclasses so should raise a
    NotImplementedError.
    """
    data_getter = ClimateDataGetter()
    with pytest.raises(NotImplementedError):
        data_getter._subset_remote_data()


def test_download_remote_data():
    """
    Test the _download_remote_data method of the ClimateDataGetter.

    The method needs to be implemented in subclasses so should raise a
    NotImplementedError.
    """
    data_getter = ClimateDataGetter()
    with pytest.raises(NotImplementedError):
        data_getter._download_remote_data()


@patch("xarray.open_mfdataset", autospec=True)
def test_open_temp_data(mock_xr_open_mfdataset):
    """Test the _open_temp_data method of the ClimateDataGetter class."""
    data_getter = ClimateDataGetter()
    data_getter._temp_save_dir = pathlib.Path("not/a/real/path")
    data_getter._temp_file_names = [
        "temporary_1.nc",
        "temporary_2.nc",
        "temporary_3.nc",
    ]

    open_paths_expected = [
        pathlib.Path("not/a/real/path/temporary_1.nc"),
        pathlib.Path("not/a/real/path/temporary_2.nc"),
        pathlib.Path("not/a/real/path/temporary_3.nc"),
    ]

    data_getter._open_temp_data(data_vars="all")
    mock_xr_open_mfdataset.assert_called_once_with(
        open_paths_expected,
        data_vars="all",
        chunks={"realization": 1, "model": 1, "scenario": 1, "location": 1, "time": -1},
        coords="minimal",
        compat="override",
    )

    assert data_getter._ds_temp == mock_xr_open_mfdataset.return_value
    assert data_getter._ds == mock_xr_open_mfdataset.return_value.copy.return_value


@pytest.mark.parametrize(
    "location_mode",
    ["single_named", "multiple_named", "single_lat_lon", "grid_lat_lon"],
)
@pytest.mark.parametrize("lon_res_set", [True, False])
def test_process_data(location_mode, lon_res_set):
    """
    Test the _process_data method of the ClimateDataGetter class.

    Focus on checking that longitude/latitude bounds correctly are added to the
    dataset.
    """
    # Set up the input dataset
    lon_res = 0.8
    lat_res = 0.15
    if location_mode in ["single_named", "single_lat_lon"]:
        no_lons = 1
        no_lats = 1
    elif location_mode in ["multiple_named", "grid_lat_lon"]:
        no_lons = 4
        no_lats = 4
    else:
        raise ValueError(f"Unknown location_mode: {location_mode}")
    if location_mode in ["single_lat_lon", "grid_lat_lon"]:
        lon_vals = 179 + lon_res * np.arange(no_lons)
        lat_vals = -20 + lat_res * np.arange(no_lats)
        ds_in = xr.Dataset(
            data_vars={
                "delivery": xr.DataArray(
                    np.random.rand(no_lons, no_lats), dims=["lon", "lat"]
                )
            },
            coords={
                "lon": xr.DataArray(lon_vals, dims="lon"),
                "lat": xr.DataArray(lat_vals, dims="lat"),
            },
        )
    elif location_mode in ["single_named", "multiple_named"]:
        assert no_lons == no_lats
        lon_vals = np.random.choice(np.arange(179), no_lons, replace=False)
        lat_vals = np.random.choice(np.arange(-20, 40), no_lats, replace=False)
        location_vals = np.random.choice(
            ["gabba", "mcg", "waca", "scg"], no_lons, replace=False
        )
        ds_in = xr.Dataset(
            data_vars={
                "delivery": xr.DataArray(np.random.rand(no_lons), dims=["location"])
            },
            coords={
                "location": location_vals,
                "lon": xr.DataArray(lon_vals, dims=["location"]),
                "lat": xr.DataArray(lat_vals, dims=["location"]),
            },
        )
    else:
        raise ValueError(f"Unknown location_mode: {location_mode}")
    ds_in["lon"].attrs = {"long_name": "Longitude", "units": "degrees_east"}
    ds_in["lat"].attrs = {"long_name": "Latitude", "units": "degrees_north"}
    # Run the _process_data method
    data_getter = ClimateDataGetter()
    data_getter.lat_res = lat_res
    if lon_res_set:
        data_getter.lon_res = lon_res
    data_getter._ds = ds_in
    data_getter._process_data()
    ds_out = data_getter._ds
    # Check the output dataset
    lat_bnds_vals_expected = np.stack(
        [lat_vals - lat_res / 2, lat_vals + lat_res / 2], axis=1
    )
    lon_bnds_vals_expected = np.stack(
        [lon_vals - lon_res / 2, lon_vals + lon_res / 2], axis=1
    )
    npt.assert_allclose(ds_out["lat_bnds"], lat_bnds_vals_expected)
    if lon_res_set or location_mode == "grid_lat_lon":
        npt.assert_allclose(ds_out["lon_bnds"], lon_bnds_vals_expected)
        xrt.assert_equal(ds_out.drop_vars(["lon_bnds", "lat_bnds"]), ds_in)
    else:
        assert "lon_bnds" not in ds_out
        xrt.assert_equal(ds_out.drop_vars("lat_bnds"), ds_in)
    # Check attributes of the output dataset
    assert ds_out["lat"].attrs == {
        "long_name": "Latitude",
        "units": "°N",
        "bounds": "lat_bnds",
    }
    assert ds_out["lon"].attrs["units"] == "°E"
    assert ds_out["lon"].attrs["long_name"] == "Longitude"
    if lon_res_set:
        assert ds_out["lon"].attrs["bounds"] == "lon_bnds"
        assert ds_out["lon_bnds"].attrs == {}
    elif location_mode == "grid_lat_lon":
        assert ds_out["lon"].attrs["bounds"] == "lon_bnds"
        assert ds_out["lon_bnds"].attrs == {"xcdat_bounds": "True"}
    else:
        assert "bounds" not in ds_out["lon"].attrs


@patch("climepi.climdata._data_getter_class.uuid4", return_value=MagicMock(hex="token"))
@patch.object(pathlib.Path, "replace", autospec=True)
@patch.object(pathlib.Path, "mkdir", autospec=True)
@patch.object(xr, "save_mfdataset", autospec=True)
@pytest.mark.parametrize("named_locations", [True, False])
def test_save_processed_data(
    mock_save_mfdataset, mock_mkdir, mock_replace, _, named_locations
):
    """
    Test the _save_processed_data method of the ClimateDataGetter class.

    Files are written to temporary names unique to the save, and renamed once they are
    complete.
    """
    scenarios = ["overcast", "sunny"]
    models = ["inswinger", "length"]
    realizations = np.arange(1, 3)
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={
            "scenario": scenarios,
            "model": models,
            "realization": realizations,
        },
    )
    if named_locations:
        locations = ["lords", "gabba"]
        ds = ds.climepi.sel_geo(locations)

    save_dir = "outside/edge"
    progress = MagicMock()

    data_getter = ClimateDataGetter(
        frequency="monthly",
        subset={
            "scenarios": scenarios,
            "models": models,
            "realizations": realizations,
            "years": [2015, 2016, 2018, 2100],
            "locations": locations if named_locations else None,
        },
        save_dir=save_dir,
        progress=progress,
    )
    data_getter.data_source = "broad"
    data_getter._ds = ds

    data_getter._save_processed_data()

    mock_mkdir.assert_called_once_with(
        pathlib.Path(save_dir), parents=True, exist_ok=True
    )
    mock_save_mfdataset.return_value.compute.assert_called_once()
    progress.assert_called_once_with("Saving formatted data...", None)

    if named_locations:
        mock_save_mfdataset.assert_called_once_with(
            [
                ds.sel(scenario=[s], model=[m], realization=[r], location=[ll])
                for s, m, r, ll in itertools.product(
                    scenarios, models, realizations, locations
                )
            ],
            [
                pathlib.Path(
                    "outside/edge/.broad_monthly_2015_2016_2018_2100_"
                    f"{ll}_{s}_{m}_{r}.nc.token.part"
                )
                for s, m, r, ll in itertools.product(
                    scenarios, models, realizations, locations
                )
            ],
            compute=False,
        )
    else:
        mock_save_mfdataset.assert_called_once_with(
            [
                ds.sel(scenario=[s], model=[m], realization=[r])
                for s, m, r in itertools.product(scenarios, models, realizations)
            ],
            [
                pathlib.Path(
                    "outside/edge/.broad_monthly_2015_2016_2018_2100_all_"
                    f"{s}_{m}_{r}.nc.token.part"
                )
                for s, m, r in itertools.product(scenarios, models, realizations)
            ],
            compute=False,
        )
    partial_paths = mock_save_mfdataset.call_args.args[1]
    assert mock_replace.call_args_list == [
        call(path, path.with_name(path.name[1:].removesuffix(".token.part")))
        for path in partial_paths
    ]


@pytest.mark.parametrize("unlink_fails", [False, True])
def test_save_processed_data_canceled(unlink_fails, tmp_path):
    """
    Test canceling the _save_processed_data method of the ClimateDataGetter class.

    The exception raised by the progress callback should be passed on. Partly written
    files have temporary names, so later retrievals do not open them even if they
    cannot be removed, and are removed where possible.
    """
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={"scenario": ["overcast"], "model": ["length"], "realization": [1]},
    )

    def _save_mfdataset(datasets, paths, compute):
        for path in paths:
            path.touch()
        return dask.delayed(sum)([dask.delayed(abs)(i) for i in range(10)])

    def _progress(message, fraction):
        if fraction:
            raise Canceled

    data_getter = ClimateDataGetter(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
        progress=_progress,
    )
    data_getter._ds = ds
    with (
        patch.object(xr, "save_mfdataset", side_effect=_save_mfdataset),
        patch.object(pathlib.Path, "unlink", side_effect=PermissionError)
        if unlink_fails
        else nullcontext(),
        pytest.raises(Canceled),
    ):
        data_getter._save_processed_data()
    assert any(tmp_path.iterdir()) == unlink_fails
    assert not list(tmp_path.glob("*.nc"))


def test_save_processed_data_rename_fails(tmp_path):
    """
    Test the _save_processed_data method of the ClimateDataGetter class.

    If a complete file cannot be renamed (as on Windows, if a file of the same name is
    open), the files not yet renamed are removed and the error is passed on.
    """
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={
            "scenario": ["overcast"],
            "model": ["length"],
            "realization": [1, 2],
        },
    )
    data_getter = ClimateDataGetter(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1, 2],
        },
        save_dir=tmp_path,
    )
    data_getter.data_source = "broad"
    data_getter._ds = ds
    replace = pathlib.Path.replace

    def _replace(path, target):
        if target.name.endswith("_2.nc"):
            raise PermissionError("The file is open")
        return replace(path, target)

    with (
        patch.object(pathlib.Path, "replace", autospec=True, side_effect=_replace),
        pytest.raises(PermissionError, match="The file is open"),
    ):
        data_getter._save_processed_data()
    assert [path.name for path in tmp_path.iterdir()] == [
        "broad_monthly_2015_all_overcast_length_1.nc"
    ]


def test_delete_temporary():
    """Test the _delete_temporary method of the ClimateDataGetter class."""
    temp_save_dir = pathlib.Path(tempfile.mkdtemp(suffix="_climepi_test"))
    temp_file_names = [
        "temporary_0.nc",
        "temporary_1.nc",
        "temporary_2.nc",
    ]
    temp_file_paths = [temp_save_dir / f for f in temp_file_names]
    for file_no, file_path in enumerate(temp_file_paths):
        ds = xr.Dataset(
            data_vars={"delivery": (["number"], np.random.rand(1))},
            coords={"number": ("number", [file_no])},
        )
        ds.to_netcdf(file_path)
    data_getter = ClimateDataGetter()
    data_getter._temp_save_dir = temp_save_dir
    data_getter._temp_file_names = temp_file_names
    data_getter._ds_temp = xr.open_mfdataset(temp_file_paths)

    assert any(temp_save_dir.iterdir())
    data_getter._delete_temporary()
    assert not temp_save_dir.is_dir()
    assert data_getter._temp_save_dir is None
    assert data_getter._temp_file_names is None
    assert data_getter._ds_temp is None


@pytest.mark.parametrize(
    ("longitude_origin", "lon_range", "lat_range", "lons_expected", "lats_expected"),
    [
        (0, None, None, [0, 90, 180, 270], [-45, 0, 45]),
        (0, (80, 190), (-10, 50), [90, 180], [0, 45]),
        (0, (-100, 100), None, [0, 90, 270], [-45, 0, 45]),
        (0, (0, 360), None, [0, 90, 180, 270], [-45, 0, 45]),
        (-180, (80, 280), None, [-180, -90, 90], [-45, 0, 45]),
        (0, (100, 170), None, None, None),
    ],
)
def test_subset_grid(
    longitude_origin, lon_range, lat_range, lons_expected, lats_expected
):
    """Test the _subset_grid method of the ClimateDataGetter class."""
    ds = xr.Dataset(
        coords={"lon": longitude_origin + np.arange(0, 360, 90), "lat": [-45, 0, 45]}
    )
    data_getter = ClimateDataGetter(
        subset={"lon_range": lon_range, "lat_range": lat_range}
    )
    data_getter._longitude_origin = longitude_origin
    if lons_expected is None:
        with pytest.raises(ValueError, match="no grid points"):
            data_getter._subset_grid(ds)
        return
    result = data_getter._subset_grid(ds)
    npt.assert_equal(result.lon.values, lons_expected)
    npt.assert_equal(result.lat.values, lats_expected)


@pytest.mark.parametrize("with_bounds", [True, False])
def test_process_data_wrapped_lon_range(with_bounds):
    """
    Test the _process_data method of the ClimateDataGetter class for a wrapped range.

    A range crossing the edge of the native longitudes is selected in two pieces, and
    should be returned with longitudes increasing from the western bound.
    """
    lon = np.arange(0, 360, 1.25)
    ds = xr.Dataset(
        {"temperature": (("lat", "lon"), np.tile(lon, (2, 1)))},
        coords={"lat": [50.0, 51.0], "lon": lon},
    )
    if with_bounds:
        ds["lon_bnds"] = xr.DataArray(
            np.stack([lon - 0.625, lon + 0.625], axis=1), dims=("lon", "bnds")
        )
    data_getter = ClimateDataGetter(subset={"lon_range": (-3, 1)})
    data_getter.lon_res = 1.25
    data_getter._ds = data_getter._subset_grid(ds)
    data_getter._process_data()
    ds_out = data_getter._ds
    npt.assert_allclose(ds_out.lon.values, [-2.5, -1.25, 0])
    npt.assert_allclose(ds_out.temperature.values[0], [357.5, 358.75, 0])
    npt.assert_allclose(ds_out.lon_bnds.values[0], [-3.125, -1.875])


@pytest.mark.parametrize(
    "subset",
    [
        {"lon_range": (10, 20)},
        {"lon_range": None},
        {"locations": ["gabba"], "lons": [153], "lats": [-27], "lon_range": (-3, 1)},
    ],
)
def test_process_data_lon_unchanged(subset):
    """Test that _process_data leaves longitudes alone unless a range wraps."""
    ds = xr.Dataset(coords={"lat": [50.0], "lon": [0.0, 15.0, 358.75]})
    data_getter = ClimateDataGetter(subset=subset)
    assert data_getter._make_lon_contiguous(ds) is ds


def test_year_limits():
    """Test the year_limits method of the ClimateDataGetter class."""

    class _DataGetter(ClimateDataGetter):
        available_years = [2001, 2003, 2002]

    assert _DataGetter.year_limits(["any"], [0]) == (2001, 2003)
