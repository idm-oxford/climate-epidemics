"""Tests for the _utils module of the climdata subpackage."""

import math
import pathlib
import sys
from unittest.mock import MagicMock, patch

import dask
import dask.array as da
import dask.base
import dask.callbacks
import distributed
import numpy as np
import pooch
import pytest
import xarray as xr
import xarray.testing as xrt

from climepi import climdata
from climepi.climdata._utils import (
    _compute_with_progress,
    _ConsoleProgress,
    _distributed_client_in_use,
    _fetch_with_progress,
    _PoochProgress,
    _ReportError,
)


class Cancelled(Exception):
    """Exception raised by progress callbacks to cancel a retrieval in tests."""


def test_get_data_version():
    """
    Test the _get_data_version method.

    Should default to "main" for development versions.
    """
    with patch.object(
        climdata._utils, "get_version_dict", return_value={"version": "4.2.0"}
    ):
        assert climdata._utils._get_data_version() == "v4.2.0"
    with patch.object(
        climdata._utils,
        "get_version_dict",
        return_value={"version": "4.2.0+10.8dl8dh9"},
    ):
        assert climdata._utils._get_data_version() == "main"


def test_drop_string_width_encodings(tmp_path):
    """Test that stale string widths are removed so saving keeps whole names."""
    ds = xr.Dataset(
        {"temperature": ("model", [1.0, 2.0])},
        coords={"model": ["gfdl-esm4", "canesm5"]},
    )
    ds["model"].encoding["dtype"] = np.dtype("<U7")
    ds["temperature"].encoding["dtype"] = np.dtype("float32")
    climdata._utils._drop_string_width_encodings(ds)
    assert "dtype" not in ds["model"].encoding
    assert ds["temperature"].encoding["dtype"] == np.dtype("float32")
    ds.to_netcdf(tmp_path / "out.nc")
    with xr.open_dataset(tmp_path / "out.nc") as reopened:
        assert reopened.model.values.tolist() == ["gfdl-esm4", "canesm5"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Cape Town", "Cape_Town"),
        ("Washington, D.C.", "Washington,_D.C."),
        ('a<b>c:d"e/f\\g|h?i*j', "a_b_c_d_e_f_g_h_i_j"),
        ("Line\tbreak\n", "Line_break_"),
        ("São Paulo", "Sao_Paulo"),
        ("São Paulo", "Sao_Paulo"),
        ("40.1249° N, 74.0° W", "40.1249_N,_74.0_W"),
        ("", ""),
    ],
)
def test_file_name_part(text, expected):
    """
    Test the _file_name_part function for text written without losing letters.

    ASCII text keeps the characters that are allowed in file names on all platforms,
    and accents are removed however they are encoded.
    """
    assert climdata._utils._file_name_part(text) == expected


def test_file_name_part_hash():
    """
    Test that the _file_name_part function appends a hash when it loses information.

    Names whose letters are dropped, or that are shortened, give different parts.
    """
    tokyo, beijing = (
        climdata._utils._file_name_part(name) for name in ("東京", "北京")
    )
    assert len(tokyo) == len(beijing) == 8
    assert tokyo != beijing
    assert int(tokyo, 16) >= 0
    strasse = climdata._utils._file_name_part("Straße")
    assert strasse.startswith("Strae_") and len(strasse) == len("Strae_") + 8
    long_names = [("x" * 150) + suffix for suffix in ("a", "b")]
    parts = [climdata._utils._file_name_part(name) for name in long_names]
    assert all(part.startswith("x" * 100 + "_") for part in parts)
    assert all(len(part) == 109 for part in parts)
    assert parts[0] != parts[1]


@patch.object(climdata._utils, "tqdm")
def test_console_progress(mock_tqdm, capsys):
    """
    Test the _ConsoleProgress class.

    Each new step should be printed once, with one progress bar for each step that
    reports fractions, closed when the step changes or progress ends.
    """
    bars = []

    def _make_bar(**kwargs):
        bar = MagicMock(n=0)
        bar.update.side_effect = lambda n: setattr(bar, "n", bar.n + n)
        bars.append(bar)
        return bar

    mock_tqdm.side_effect = _make_bar
    progress = _ConsoleProgress()
    progress("Finding data on the server...")
    progress("Finding data on the server...")
    progress("Saving formatted data...", 0)
    progress("Saving formatted data...", 0.5)
    progress("Saving formatted data...", 1)
    progress("Downloading file 1 of 2...", 0.254)
    progress("Downloading file 1 of 2...")
    assert not bars[1].close.called
    progress.close("Formatted data saved to 'pitch'.")
    progress.close()
    progress("Finding data on the server...")
    assert capsys.readouterr().out == (
        "Finding data on the server...\n"
        "Saving formatted data...\n"
        "Downloading file 1 of 2...\n"
        "Formatted data saved to 'pitch'.\n"
        "Finding data on the server...\n"
    )
    assert len(bars) == 2
    for call in mock_tqdm.call_args_list:
        assert call.kwargs["total"] == 100
    assert [bar.n for bar in bars] == [100, 25]
    for bar in bars:
        bar.close.assert_called_once_with()


@pytest.mark.parametrize("interval", [0, math.inf])
def test_compute_with_progress(interval):
    """
    Test the _compute_with_progress function with the threaded scheduler.

    The fractions of tasks completed should increase from 0 to 1, with intermediate
    fractions reported unless reports are within the minimum interval. The callback
    should not be registered globally.
    """
    ds = xr.Dataset({"temperature": ("time", np.arange(100.0))}).chunk(time=10)
    fractions = []
    with (
        patch.object(climdata._utils, "_REPORT_INTERVAL", interval),
        dask.config.set(scheduler="threads"),
    ):
        result = _compute_with_progress(ds * 2, fractions.append)
    xrt.assert_identical(result, ds.compute() * 2)
    assert fractions == sorted(fractions)
    assert fractions[0] == 0
    assert fractions[-1] == 1
    if interval == 0:
        assert len(fractions) > 10
    else:
        assert fractions == [0, 1]
    assert not dask.callbacks.Callback.active


@pytest.mark.parametrize("scheduler", ["threads", "synchronous"])
def test_compute_with_progress_exception(scheduler):
    """
    Test that an exception raised by the report function stops the computation.

    With the synchronous scheduler, no tasks should run after the exception.
    """
    tasks_run = []

    def _task(x):
        tasks_run.append(x)
        return x

    def _report(fraction):
        if fraction > 0:
            raise Cancelled

    obj = dask.delayed(sum)([dask.delayed(_task)(i) for i in range(50)])
    with (
        patch.object(climdata._utils, "_REPORT_INTERVAL", 0),
        dask.config.set(scheduler=scheduler),
        pytest.raises(Cancelled),
    ):
        _compute_with_progress(obj, _report)
    if scheduler == "synchronous":
        assert len(tasks_run) == 1
    assert not dask.callbacks.Callback.active


def test_compute_with_progress_distributed():
    """
    Test _compute_with_progress when a dask.distributed client is in use.

    Clients do not run local callbacks, so the object should be computed without them,
    reporting only the start and the end. An exception raised by the report at the end
    is passed on, so that a cancelled retrieval keeps no files.
    """
    obj = MagicMock()
    report = MagicMock()
    with patch.object(climdata._utils, "_distributed_client_in_use", return_value=True):
        result = _compute_with_progress(obj, report)
        assert result == obj.compute.return_value
        obj.compute.assert_called_once_with()
        assert [args.args for args in report.call_args_list] == [(0.0,), (1.0,)]

        def cancel_at_end(fraction):
            if fraction == 1:
                raise Cancelled

        with pytest.raises(Cancelled):
            _compute_with_progress(obj, cancel_at_end)


def test_distributed_client_in_use():
    """
    Test the _distributed_client_in_use function.

    Should detect an active dask.distributed client (unless another scheduler is
    configured), without importing distributed if it has not been imported.
    """
    assert not _distributed_client_in_use()
    with distributed.Client(
        processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
    ):
        assert _distributed_client_in_use()
        with dask.config.set(scheduler="threads"):
            assert not _distributed_client_in_use()
        assert _compute_with_progress(da.ones(10, chunks=5).sum(), MagicMock()) == 10
    assert not _distributed_client_in_use()
    with (
        patch.dict(sys.modules, {"distributed": None}),
        patch.object(dask.base, "get_scheduler") as mock_get_scheduler,
    ):
        assert not _distributed_client_in_use()
    mock_get_scheduler.assert_not_called()


@pytest.mark.parametrize("interval", [0, math.inf])
def test_pooch_progress(interval):
    """
    Test the _PoochProgress class.

    Fractions should be reported (at most every minimum interval, and at the end) as
    pooch updates the download size and count, and be None if the size is unknown.
    """
    fractions = []
    with patch.object(climdata._utils, "_REPORT_INTERVAL", interval):
        progress = _PoochProgress(fractions.append)
        progress.total = 4096
        assert progress.total == 4096
        progress.update(1024)
        progress.update(1024)
        progress.total = 4096  # A retried download starts the count again
        progress.update(1024)
        progress.reset()
        progress.update(5000)  # Counts can exceed the size of compressed responses
        progress.close()
        progress.total = 0
        progress.update(1024)
        progress.close()
    if interval == 0:
        assert fractions == [0.25, 0.5, 0.25, 1, 1, None, None]
    else:
        assert fractions == [0.25, 1, None]


def test_pooch_progress_exception():
    """Test that _PoochProgress wraps exceptions raised by the report function."""
    error = ValueError("Cancelled")
    progress = _PoochProgress(MagicMock(side_effect=error))
    progress.total = 1024
    with pytest.raises(_ReportError) as exc_info:
        progress.update(1024)
    assert exc_info.value.error is error


def _mock_response(chunks, total):
    # Return a mock streamed HTTP response with the given content chunks and length.
    response = MagicMock()
    response.headers = {"content-length": str(total)} if total is not None else {}
    response.iter_content.return_value = chunks
    return response


@pytest.mark.parametrize("total", [3072, None])
@patch("requests.get", autospec=True)
def test_fetch_with_progress(mock_get, total, tmp_path):
    """
    Test the _fetch_with_progress function.

    The fraction downloaded should be reported for each chunk (None if the server does
    not give the size).
    """
    mock_get.return_value = _mock_response([b"a" * 1024] * 3, total)
    pup = pooch.create(
        base_url="https://example.com/data/",
        path=tmp_path,
        registry={"gabba.nc": None},
        retry_if_failed=5,
    )
    fractions = []
    with patch.object(climdata._utils, "_REPORT_INTERVAL", 0):
        path = _fetch_with_progress(pup, "gabba.nc", fractions.append)
    assert pathlib.Path(path) == tmp_path / "gabba.nc"
    assert pathlib.Path(path).read_bytes() == b"a" * 3072
    if total is None:
        assert set(fractions) == {None}
    else:
        assert fractions == pytest.approx([1 / 3, 2 / 3, 1, 1, 1])


@pytest.mark.parametrize("error", [Cancelled(), ValueError("Cancelled")])
@patch("requests.get", autospec=True)
def test_fetch_with_progress_exception(mock_get, error, tmp_path):
    """
    Test that an exception raised by the report function stops a download at once.

    Pooch retries downloads that raise ValueErrors, but the download should not be
    retried, and no partial file should remain.
    """
    mock_get.return_value = _mock_response([b"a" * 1024] * 3, 3072)
    pup = pooch.create(
        base_url="https://example.com/data/",
        path=tmp_path,
        registry={"gabba.nc": None},
        retry_if_failed=5,
    )
    with pytest.raises(type(error)) as exc_info:
        _fetch_with_progress(pup, "gabba.nc", MagicMock(side_effect=error))
    assert exc_info.value is error
    mock_get.assert_called_once()
    assert not any(tmp_path.iterdir())
