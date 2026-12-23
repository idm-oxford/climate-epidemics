"""
Unit tests for the _data_request_class module of the climdata subpackage.

The ClimateDataRequest class is tested.
"""

import itertools
import pathlib
import sys
import tempfile
import threading
from contextlib import nullcontext
from unittest.mock import MagicMock, call, patch

import dask
import dask.array as da
import distributed
import netCDF4  # noqa (avoids warning https://github.com/pydata/xarray/issues/7259)
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt

import climepi  # noqa
from climepi.climdata import _utils as climdata_utils
from climepi.climdata._data_request_class import (
    CACHE_DIR,
    ClimateDataRequest,
    RetrievalSize,
)
from climepi.testing.fixtures import generate_dataset


# Set by a task running on a dask.distributed worker, and by the test to let it finish.
TASK_STARTED, TASK_RELEASED = threading.Event(), threading.Event()


class Canceled(Exception):
    """Exception raised by progress callbacks to cancel a retrieval in tests."""


def test_init():
    """Test the __init__ method of the ClimateDataRequest class."""
    request = ClimateDataRequest(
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
        assert getattr(request, attr) == value, f"Attribute {attr} is not {value}."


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
    """Test the file_name_da property of the ClimateDataRequest class."""
    scenarios = ["overcast", "sunny"]
    models = ["length", "inswinger", "bouncer"]
    realizations = np.arange(1, 3)
    request = ClimateDataRequest(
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
    request.data_source = "broad"
    assert request._file_name_da is None
    with pytest.warns(UserWarning) if warning_expected else nullcontext():
        result = request.file_name_da
    xrt.assert_identical(request._file_name_da, result)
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
    """Test the file_names property of the ClimateDataRequest class."""
    request = ClimateDataRequest(
        frequency="monthly",
        subset={
            "scenarios": ["overcast", "sunny"],
            "models": ["length"],
            "realizations": np.arange(1, 3),
            "years": [2015, 2016, 2018, 2100],
            "locations": ["gabba", "mcg"],
        },
    )
    request.data_source = "broad"
    assert request._file_names is None
    result = request.file_names
    assert request._file_names == result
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
    """Unit test for the get_data method of the ClimateDataRequest class."""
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
    request = ClimateDataRequest(subset=subset, progress=progress)
    request.data_source = data_source
    request.remote_open_possible = remote_open_possible

    def _open_side_effect():
        if not local_data_available and not request._save_processed_data.called:
            raise FileNotFoundError
        return "variation"

    def _find_remote_data_side_effect():
        if request.remote_open_possible:
            request._ds = "stock"

    def _subset_remote_data_side_effect():
        if request.remote_open_possible:
            request._ds = "topspinner"

    def _open_temp_data_side_effect():
        events.append("_open_temp_data")
        request._ds_temp = "googly"
        request._ds = "googly"

    def _process_data_side_effect():
        events.append("_process_data")
        request._ds = MagicMock()
        request._ds.copy.return_value = "flipper"

    def _delete_temp_side_effect():
        request._temp_save_dir.rmdir()
        request._temp_save_dir = None
        request._ds_temp = "deleted"

    request.open = MagicMock(side_effect=_open_side_effect)
    request._find_remote_data = MagicMock(side_effect=_find_remote_data_side_effect)
    request._subset_remote_data = MagicMock(side_effect=_subset_remote_data_side_effect)
    request._get_download_size = MagicMock(return_value=8)
    request._download_remote_data = MagicMock()
    request._open_temp_data = MagicMock(side_effect=_open_temp_data_side_effect)
    request._process_data = MagicMock(side_effect=_process_data_side_effect)
    request._save_processed_data = MagicMock()
    request._delete_temporary = MagicMock(side_effect=_delete_temp_side_effect)

    steps = [
        "_find_remote_data",
        "_subset_remote_data",
        "_download_remote_data",
        "_open_temp_data",
        "_process_data",
        "_save_processed_data",
        "_delete_temporary",
    ]
    steps_expected = []
    messages = [
        "Finding data on the server...",
        "Subsetting data...",
        "Processing data...",
    ]
    if force_remake and not download:
        with pytest.raises(ValueError, match="Cannot force remake"):
            request.get_data(download=download, force_remake=force_remake)
    elif not local_data_available and not download and not remote_open_possible:
        with pytest.raises(ValueError, match="not possible to lazily load"):
            request.get_data(download=download, force_remake=force_remake)
    else:
        result = request.get_data(download=download, force_remake=force_remake)
        retrieved = force_remake or not local_data_available
        assert result == ("variation" if download or not retrieved else "flipper")
        if retrieved and not remote_open_possible:
            assert request._ds_temp == "deleted"
            steps_expected = steps
        elif retrieved:
            # Data opened remotely are saved without a temporary copy.
            steps_expected = [
                "_find_remote_data",
                "_subset_remote_data",
                "_process_data",
                *(["_save_processed_data"] if download else []),
            ]
    for step in steps:
        assert getattr(request, step).call_count == (step in steps_expected), step
    # Saved data are looked for first (unless replacing them), and opened once saved.
    assert request.open.call_count == (
        (not force_remake) + ("_save_processed_data" in steps_expected)
    )
    assert request._temp_save_dir is None
    if not steps_expected:
        assert events == []
    elif "_open_temp_data" in steps_expected:
        assert events == [*messages, "_open_temp_data", "_process_data"]
    else:
        assert events == [*messages, "_process_data"]


def test_save_and_open(tmp_path):
    """
    Test retrieving data with separate steps, from opening them remotely to the end.

    The remote data should be found once. Files already saved should be replaced by the
    save method, but not by the get_data method, which opens them.
    """
    ds = generate_dataset(
        extra_dims={"scenario": ["overcast"], "model": ["length"], "realization": [1]}
    )
    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="not possible to lazily load"):
        request.open_remote()
    request.remote_open_possible = True
    request._find_remote_data = MagicMock(
        side_effect=lambda: setattr(
            request, "_ds", ds.assign(temperature=ds.temperature.chunk())
        )
    )
    request._subset_remote_data = MagicMock()
    with request.open_remote() as remote:
        npt.assert_equal(remote.temperature.values, ds.temperature.values)
        assert remote.nbytes == request.estimate_size().saved
        [path] = request.paths
        assert path == tmp_path / request.file_names[0]
        with pytest.raises(FileNotFoundError):
            request.open()
        path.write_text("old data")
        request.save()
        with request.open() as saved:
            xrt.assert_identical(saved, remote)
    request._find_remote_data.assert_called_once()
    modified = path.stat().st_mtime_ns
    request.get_data().close()
    assert path.stat().st_mtime_ns == modified


def test_subset_unknown_keys():
    """Test that unknown keys in the subset passed to a request raise an error."""
    with pytest.raises(
        ValueError, match=r"Unknown keys in subset: \['lon', 'lat'\].*'lons', 'lats'"
    ):
        ClimateDataRequest(subset={"locations": ["gabba"], "lon": [153], "lat": [-27]})


def test_subset_copied():
    """Test that changing the subset passed to a request does not change the request."""
    subset = {"years": [2015], "scenarios": ["overcast"]}
    request = ClimateDataRequest(
        subset={**subset, "models": ["length"], "realizations": [1]}
    )
    subset["years"][0] = 2016
    subset["scenarios"].append("sunny")
    assert request._subset["years"] == [2015]
    assert request._subset["scenarios"] == ["overcast"]


def test_open_remote_copy(tmp_path):
    """
    Test that the open_remote method returns a separate dataset.

    Changing or closing it should not change the data saved, but closing it should close
    the remote files.
    """
    ds = generate_dataset(
        extra_dims={"scenario": ["overcast"], "model": ["length"], "realization": [1]}
    )
    expected = ds.copy(deep=True)
    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
    )
    request.remote_open_possible = True
    request._find_remote_data = MagicMock(
        side_effect=lambda: setattr(request, "_ds", ds)
    )
    request._subset_remote_data = MagicMock()
    request._process_data = MagicMock()
    close = MagicMock()
    ds.set_close(close)
    with request.open_remote() as remote:
        remote["temperature"][:] = 0
        remote["temperature"].attrs["units"] = "K"
        remote["extra"] = 1
        close.assert_not_called()
    close.assert_called_once()
    request.save()
    with request.open() as saved:
        xrt.assert_identical(saved.temperature.compute(), expected.temperature)
        assert "extra" not in saved


def test_steps_not_repeated(tmp_path):
    """
    Test that finding, subsetting and processing remote data are not repeated.

    Data opened remotely are saved without opening them again, and data found and
    subsetted to download are downloaded again without repeating those steps. A step
    that fails is repeated.
    """
    for remote_open_possible in (True, False):
        request = ClimateDataRequest(save_dir=tmp_path, progress=MagicMock())
        request.remote_open_possible = remote_open_possible
        for step in (
            "_find_remote_data",
            "_get_download_size",
            "_download_remote_data",
            "_open_temp_data",
            "_process_data",
            "_save_processed_data",
        ):
            setattr(request, step, MagicMock())
        request._subset_remote_data = MagicMock(side_effect=[TimeoutError, None])
        with pytest.raises(TimeoutError):
            request.save()
        request._save_processed_data.assert_not_called()
        request._process_data.side_effect = lambda request=request: setattr(
            request, "_ds", "flipper"
        )
        request.save()
        request.save()
        assert request._ds == "flipper"
        assert request._save_processed_data.call_count == 2
        assert request._subset_remote_data.call_count == 2
        # Remote data are opened again to repeat the subsetting that failed.
        assert request._find_remote_data.call_count == 1 + remote_open_possible
        assert request._process_data.call_count == 2 - remote_open_possible


def test_estimate_size(tmp_path, capsys):
    """
    Test the estimate_size method of the ClimateDataRequest class.

    For data opened remotely, the sizes of the subset and of the processed data should
    be given, without computing the data. For data to download, the size of the saved
    data is unknown. Finding the data is not repeated to estimate the size again or to
    save the data.
    """

    def _compute(*_args):
        raise AssertionError("The data should not be computed.")

    ds = generate_dataset(
        extra_dims={"scenario": ["overcast"], "model": ["length"], "realization": [1]}
    )
    subset = {
        "years": [2015],
        "scenarios": ["overcast"],
        "models": ["length"],
        "realizations": [1],
    }
    request = ClimateDataRequest(subset=subset, save_dir=tmp_path)
    request.remote_open_possible = True
    lazy = ds.chunk().map_blocks(_compute, template=ds.chunk())
    request._find_remote_data = MagicMock(
        side_effect=lambda: setattr(request, "_ds", lazy)
    )
    request._subset_remote_data = MagicMock()
    request._process_data = MagicMock(
        side_effect=lambda: setattr(request, "_ds", request._ds.isel(time=[0]))
    )
    request._save_processed_data = MagicMock()
    size = request.estimate_size()
    assert size == RetrievalSize(download=ds.nbytes, saved=ds.isel(time=[0]).nbytes)
    assert request.estimate_size() is size
    request.save()
    request._find_remote_data.assert_called_once()
    assert capsys.readouterr().out.splitlines()[:3] == [
        "Finding data on the server...",
        "Subsetting data...",
        "Processing data...",
    ]

    request = ClimateDataRequest(subset=subset, save_dir=tmp_path)
    request._find_remote_data = MagicMock()
    request._subset_remote_data = MagicMock()
    request._get_download_size = MagicMock(return_value=8)
    assert request.estimate_size() == (8, None)
    assert request.estimate_size() == (8, None)
    request._find_remote_data.assert_called_once()
    request._get_download_size.assert_called_once()
    request._subset_remote_data.assert_not_called()


@pytest.mark.parametrize("mode", ["remote", "save_remote", "download"])
def test_get_data_console(mode, tmp_path, capsys):
    """
    Test the progress shown in the console by the get_data method by default.

    Each step should be printed, followed by where the data were saved (if they were
    saved), with the progress bars of steps closed. Data that are downloaded without
    subsetting them first do not report that step.
    """
    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
    )
    request.remote_open_possible = mode != "download"
    request._subset_before_download = mode != "download"
    for method in [
        "_find_remote_data",
        "_subset_remote_data",
        "_get_download_size",
        "_open_temp_data",
        "_delete_temporary",
    ]:
        setattr(request, method, MagicMock())
    # The saved data are opened at the end of a download
    request.open = MagicMock(side_effect=[FileNotFoundError, None])
    request._download_remote_data = MagicMock(
        side_effect=lambda: request._report_progress("Downloading data...", 0.5)
    )
    request._process_data = MagicMock(
        side_effect=lambda: setattr(request, "_ds", MagicMock())
    )
    request._save_processed_data = MagicMock(
        side_effect=lambda: request._report_progress("Saving formatted data...", 1)
    )
    with (
        patch.object(climdata_utils, "tqdm") as mock_tqdm,
        patch.object(tempfile, "mkdtemp", return_value="gully") as mock_mkdtemp,
    ):
        mock_tqdm.return_value.n = 0
        request.get_data(download=mode != "remote")
    saved = ["Saving formatted data...", f"Formatted data saved to '{tmp_path}'."]
    assert (
        capsys.readouterr().out.splitlines()
        == {
            "remote": [
                "Finding data on the server...",
                "Subsetting data...",
                "Processing data...",
            ],
            "save_remote": [
                "Finding data on the server...",
                "Subsetting data...",
                "Processing data...",
                *saved,
            ],
            "download": [
                "Finding data on the server...",
                "Downloading data...",
                "Processing data...",
                *saved,
            ],
        }[mode]
    )
    bars = {"remote": 0, "save_remote": 1, "download": 2}[mode]
    assert mock_tqdm.call_count == bars
    assert mock_tqdm.return_value.close.call_count == bars
    # Data opened remotely are saved without a temporary copy.
    assert mock_mkdtemp.call_count == (mode == "download")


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
        temp_dirs.append(request._temp_save_dir)
        request._download_file("https://example.com/data/gabba.nc")

    def _progress(message, fraction):
        if message == "Downloading file 1 of 1..." and fraction is not None:
            raise Canceled

    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
        progress=_progress,
    )
    request._find_remote_data = MagicMock()
    request._subset_remote_data = MagicMock()
    request._download_remote_data = MagicMock(side_effect=_download_remote_data)
    request._open_temp_data = MagicMock()
    with pytest.raises(Canceled):
        request.get_data()
    mock_get.assert_called_once()
    request._open_temp_data.assert_not_called()
    assert len(temp_dirs) == 1
    assert not temp_dirs[0].exists()
    assert request._temp_save_dir is None
    assert not any(tmp_path.iterdir())


@patch("climepi.climdata._data_request_class.time", autospec=True)
def test_wait(mock_time):
    """
    Test the _wait method of the ClimateDataRequest class.

    The step should be reported every second while waiting, so that the progress
    callback can stop the retrieval.
    """
    mock_time.monotonic.side_effect = [0, 0, 1, 2, 2.5]
    progress = MagicMock()
    request = ClimateDataRequest(progress=progress)
    request._wait(2.5, "Waiting...")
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
    Test the _download_file method of the ClimateDataRequest class.

    The file should be downloaded to the temporary directory, reporting the fraction
    downloaded.
    """
    mock_get.return_value.headers = {"content-length": "2048"}
    mock_get.return_value.iter_content.return_value = [b"a" * 1024] * 2
    progress = MagicMock()
    request = ClimateDataRequest(progress=progress)
    request._temp_save_dir = tmp_path
    with patch.object(climdata_utils, "_REPORT_INTERVAL", 0):
        path = request._download_file(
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


def test_open(tmp_path):
    """Test the open method of the ClimateDataRequest class."""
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

    request = ClimateDataRequest(
        subset={
            "scenarios": scenarios,
            "models": models,
            "realizations": realizations,
            "years": [2015, 2016, 2018, 2100],
            "locations": locations,
        },
        save_dir=tmp_path,
    )
    request.data_source = "watto"
    for file_name in request.file_names:
        (tmp_path / file_name).touch()

    with patch("xarray.open_mfdataset", _mock_xr_open_mfdataset):
        ds_out = request.open()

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
def test_open_missing_files(mock_xr_open_mfdataset, tmp_path):
    """
    Test the open method of the ClimateDataRequest class without files.

    A FileNotFoundError naming the missing files should be raised without trying to
    open any file (HDF5 would print an error trace for a missing file).
    """
    request = ClimateDataRequest(
        subset={
            "scenarios": ["overcast"],
            "models": ["bouncer"],
            "realizations": [0, 1],
            "years": [2015],
        },
        save_dir=tmp_path,
    )
    request.data_source = "watto"
    saved, missing = request.file_names
    (tmp_path / saved).touch()
    with pytest.raises(FileNotFoundError, match=f": {missing}$"):
        request.open()
    mock_xr_open_mfdataset.assert_not_called()


def test_find_remote_data():
    """
    Test the _find_remote_data method of the ClimateDataRequest.

    The method needs to be implemented in subclasses so should raise a
    NotImplementedError.
    """
    request = ClimateDataRequest()
    with pytest.raises(NotImplementedError):
        request._find_remote_data()


def test_subset_remote_data():
    """
    Test the _subset_remote_data method of the ClimateDataRequest.

    The method needs to be implemented in subclasses so should raise a
    NotImplementedError.
    """
    request = ClimateDataRequest()
    with pytest.raises(NotImplementedError):
        request._subset_remote_data()


def test_download_remote_data():
    """
    Test the _download_remote_data method of the ClimateDataRequest.

    The method needs to be implemented in subclasses so should raise a
    NotImplementedError.
    """
    request = ClimateDataRequest()
    with pytest.raises(NotImplementedError):
        request._download_remote_data()


@patch("xarray.open_mfdataset", autospec=True)
def test_open_temp_data(mock_xr_open_mfdataset):
    """Test the _open_temp_data method of the ClimateDataRequest class."""
    request = ClimateDataRequest()
    request._temp_save_dir = pathlib.Path("not/a/real/path")
    request._temp_file_names = [
        "temporary_1.nc",
        "temporary_2.nc",
        "temporary_3.nc",
    ]

    open_paths_expected = [
        pathlib.Path("not/a/real/path/temporary_1.nc"),
        pathlib.Path("not/a/real/path/temporary_2.nc"),
        pathlib.Path("not/a/real/path/temporary_3.nc"),
    ]

    request._open_temp_data(data_vars="all")
    mock_xr_open_mfdataset.assert_called_once_with(
        open_paths_expected,
        data_vars="all",
        chunks={"realization": 1, "model": 1, "scenario": 1, "location": 1, "time": -1},
        coords="minimal",
        compat="override",
    )

    assert request._ds_temp == mock_xr_open_mfdataset.return_value
    assert request._ds == mock_xr_open_mfdataset.return_value.copy.return_value


def test_open_temp_data_chunks(tmp_path):
    """
    Test the _open_temp_data method of the ClimateDataRequest class with a file.

    Each realization should be a separate chunk, with a single chunk for the file's
    times, and the time bounds should be loaded.
    """
    ds = generate_dataset(extra_dims={"realization": [1, 2]})
    ds.to_netcdf(tmp_path / "temporary.nc")
    request = ClimateDataRequest()
    request._temp_save_dir = tmp_path
    request._temp_file_names = ["temporary.nc"]
    request._open_temp_data()
    xrt.assert_identical(request._ds, ds)
    assert request._ds.chunks["realization"] == (1, 1)
    assert request._ds.chunks["time"] == (ds.sizes["time"],)
    assert isinstance(request._ds.time_bnds.data, np.ndarray)
    request._ds_temp.close()


@pytest.mark.parametrize(
    "location_mode",
    ["single_named", "multiple_named", "single_lat_lon", "grid_lat_lon"],
)
@pytest.mark.parametrize("lon_res_set", [True, False])
def test_process_data(location_mode, lon_res_set):
    """
    Test the _process_data method of the ClimateDataRequest class.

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
    request = ClimateDataRequest()
    request.lat_res = lat_res
    if lon_res_set:
        request.lon_res = lon_res
    request._ds = ds_in
    request._process_data()
    ds_out = request._ds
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


@patch(
    "climepi.climdata._data_request_class.uuid4", return_value=MagicMock(hex="token")
)
@patch.object(pathlib.Path, "replace", autospec=True)
@patch.object(xr.Dataset, "to_netcdf", autospec=True)
@pytest.mark.parametrize("named_locations", [True, False])
def test_save_processed_data(
    mock_to_netcdf, mock_replace, _, named_locations, tmp_path
):
    """
    Test the _save_processed_data method of the ClimateDataRequest class.

    Files are written to a folder unique to the save, and moved out of it once they are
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

    save_dir = tmp_path / "outside" / "edge"
    partial_dir = save_dir / ".climepi-token.part"
    progress = MagicMock()
    write = MagicMock()
    mock_to_netcdf.return_value = dask.delayed(write)()

    request = ClimateDataRequest(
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
    request.data_source = "broad"
    request._ds = ds

    request._save_processed_data()

    assert list(save_dir.iterdir()) == []
    write.assert_called_once_with()
    assert progress.call_args_list[0] == call("Saving formatted data...", None)
    assert progress.call_args_list[-1] == call("Saving formatted data...", 1.0)

    partial_paths = []
    for (s, m, r, ll), to_netcdf_call in zip(
        itertools.product(
            scenarios, models, realizations, locations if named_locations else ["all"]
        ),
        mock_to_netcdf.call_args_list,
        strict=True,
    ):
        path = partial_dir / f"broad_monthly_2015_2016_2018_2100_{ll}_{s}_{m}_{r}.nc"
        coords = {"scenario": [s], "model": [m], "realization": [r]}
        if named_locations:
            coords["location"] = [ll]
        assert to_netcdf_call.args[1:] == (path,)
        assert to_netcdf_call.kwargs == {"compute": False}
        xrt.assert_identical(to_netcdf_call.args[0], ds.sel(coords))
        partial_paths.append(path)
    assert mock_replace.call_args_list == [
        call(path, save_dir / path.name) for path in partial_paths
    ]


@pytest.mark.parametrize("unlink_fails", [False, True])
def test_save_processed_data_canceled(unlink_fails, tmp_path):
    """
    Test canceling the _save_processed_data method of the ClimateDataRequest class.

    The exception raised by the progress callback should be passed on. Partly written
    files are in a hidden folder, so later retrievals do not open them even if they
    cannot be removed, and are removed where possible.
    """
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={"scenario": ["overcast"], "model": ["length"], "realization": [1]},
    )

    def _to_netcdf(path, compute):
        path.touch()
        return dask.delayed(sum)([dask.delayed(abs)(i) for i in range(10)])

    def _progress(message, fraction):
        if fraction:
            raise Canceled

    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
        progress=_progress,
    )
    request._ds = ds
    with (
        patch.object(xr.Dataset, "to_netcdf", side_effect=_to_netcdf),
        patch("os.unlink", side_effect=PermissionError)
        if unlink_fails
        else nullcontext(),
        pytest.raises(Canceled),
    ):
        request._save_processed_data()
    assert any(tmp_path.iterdir()) == unlink_fails
    assert not list(tmp_path.glob("*.nc"))


def _wait_for_release(block):
    # Wait on a worker until the test lets the task finish.
    TASK_STARTED.set()
    assert TASK_RELEASED.wait(30)
    return block


def test_save_processed_data_canceled_distributed(tmp_path):
    """
    Test canceling the _save_processed_data method with a dask.distributed client.

    The save should stop without waiting for the tasks running, which should not leave a
    partial file when they then finish.
    """
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={"scenario": ["overcast"], "model": ["length"], "realization": [1]},
    )
    template = ds.temperature.chunk(time=1)
    ds["temperature"] = template.copy(
        data=template.data.map_blocks(_wait_for_release, meta=template.data._meta)
    )

    def _progress(message, fraction):
        if TASK_STARTED.is_set():
            raise Canceled

    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1],
        },
        save_dir=tmp_path,
        progress=_progress,
    )
    request._ds = ds
    TASK_STARTED.clear()
    TASK_RELEASED.clear()
    # Workers with several threads open the file again to write each chunk. Closing the
    # client waits for the tasks running to finish.
    with distributed.Client(
        processes=False, n_workers=1, threads_per_worker=2, dashboard_address=None
    ):
        try:
            with pytest.raises(Canceled):
                request._save_processed_data()
            assert not TASK_RELEASED.is_set()
        finally:
            TASK_RELEASED.set()
    assert not list(tmp_path.glob("*.nc"))
    if sys.platform != "win32":  # which cannot remove a file while it is open
        assert list(tmp_path.iterdir()) == []


def test_save_processed_data_distributed_processes(tmp_path):
    """
    Test the _save_processed_data method with dask.distributed workers in processes.

    The files should not be left open (and so locked) in the main process, which would
    stop the workers from writing to them.
    """
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={
            "scenario": ["overcast"],
            "model": ["length"],
            "realization": [1, 2],
        },
    )
    temperature = ds.temperature
    ds["temperature"] = temperature.chunk(time=1)
    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1, 2],
        },
        save_dir=tmp_path,
    )
    request.data_source = "broad"
    request._ds = ds
    with distributed.Client(
        processes=True, n_workers=2, threads_per_worker=1, dashboard_address=None
    ):
        request._save_processed_data()
    for realization in [1, 2]:
        path = tmp_path / f"broad_monthly_2015_all_overcast_length_{realization}.nc"
        with xr.open_dataset(path) as ds_saved:
            xrt.assert_allclose(
                ds_saved.temperature, temperature.sel(realization=[realization])
            )


def test_save_processed_data_rename_fails(tmp_path):
    """
    Test the _save_processed_data method of the ClimateDataRequest class.

    If a complete file cannot be renamed (as on Windows, if a file of the same name is
    open), the files not yet moved are removed and the error is passed on.
    """
    ds = generate_dataset(
        data_var="temperature",
        extra_dims={
            "scenario": ["overcast"],
            "model": ["length"],
            "realization": [1, 2],
        },
    )
    request = ClimateDataRequest(
        subset={
            "years": [2015],
            "scenarios": ["overcast"],
            "models": ["length"],
            "realizations": [1, 2],
        },
        save_dir=tmp_path,
    )
    request.data_source = "broad"
    request._ds = ds
    replace = pathlib.Path.replace

    def _replace(path, target):
        if target.name.endswith("_2.nc"):
            raise PermissionError("The file is open")
        return replace(path, target)

    with (
        patch.object(pathlib.Path, "replace", autospec=True, side_effect=_replace),
        pytest.raises(PermissionError, match="The file is open"),
    ):
        request._save_processed_data()
    assert [path.name for path in tmp_path.iterdir()] == [
        "broad_monthly_2015_all_overcast_length_1.nc"
    ]


def test_delete_temporary():
    """Test the _delete_temporary method of the ClimateDataRequest class."""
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
    request = ClimateDataRequest()
    request._temp_save_dir = temp_save_dir
    request._temp_file_names = temp_file_names
    request._ds_temp = xr.open_mfdataset(temp_file_paths)

    assert any(temp_save_dir.iterdir())
    request._delete_temporary()
    assert not temp_save_dir.is_dir()
    assert request._temp_save_dir is None
    assert request._temp_file_names is None
    assert request._ds_temp is None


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
    """Test the _subset_grid method of the ClimateDataRequest class."""
    ds = xr.Dataset(
        coords={"lon": longitude_origin + np.arange(0, 360, 90), "lat": [-45, 0, 45]}
    )
    request = ClimateDataRequest(
        subset={"lon_range": lon_range, "lat_range": lat_range}
    )
    request._longitude_origin = longitude_origin
    if lons_expected is None:
        with pytest.raises(ValueError, match="no grid points"):
            request._subset_grid(ds)
        return
    result = request._subset_grid(ds)
    npt.assert_equal(result.lon.values, lons_expected)
    npt.assert_equal(result.lat.values, lats_expected)


@pytest.mark.parametrize("with_bounds", [True, False])
def test_process_data_wrapped_lon_range(with_bounds):
    """
    Test the _process_data method of the ClimateDataRequest class for a wrapped range.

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
    request = ClimateDataRequest(subset={"lon_range": (-3, 1)})
    request.lon_res = 1.25
    request._ds = request._subset_grid(ds)
    request._process_data()
    ds_out = request._ds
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
    request = ClimateDataRequest(subset=subset)
    assert request._make_lon_contiguous(ds) is ds


def test_year_limits():
    """Test the year_limits method of the ClimateDataRequest class."""

    class _DataRequest(ClimateDataRequest):
        available_years = [2001, 2003, 2002]

    assert _DataRequest.year_limits(["any"], [0]) == (2001, 2003)
