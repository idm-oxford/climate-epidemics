"""Tests for the _utils module of the climdata subpackage."""

import math
import pathlib
import sys
import threading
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
    _distributed_client,
    _fetch_with_progress,
    _PoochProgress,
    _ReportError,
    _request_session,
    _total_size,
)


# Set by a task running on a dask.distributed worker, and by the test to let it finish.
TASK_STARTED, TASK_RELEASED = threading.Event(), threading.Event()


class Canceled(Exception):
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
        ("Biel/Bienne", "Biel_Bienne"),
        ('a<b>c:d"e\\f|g?h*i', "a_b_c_d_e_f_g_h_i"),
        ("Line\tbreak\n", "Line_break_"),
        ("x" * 100, "x" * 100),
        ("", ""),
    ],
)
def test_file_name_part(text, expected):
    """
    Test the _file_name_part function for ASCII text.

    Spaces, and characters not allowed in file names on all platforms, are replaced,
    without a hash, as in earlier versions.
    """
    assert climdata._utils._file_name_part(text) == expected


@pytest.mark.parametrize(
    "text,expected,same_as",
    [
        ("São Paulo", "Sao_Paulo", "Sao Paulo"),
        ("Zürich", "Zurich", "Zurich"),
        ("Straße", "Strae", "Strae"),
        ("東京", "", "北京"),
        ("40.1249° N, 74° W", "40.1249_N,_74_W", "40.1249 N, 74 W"),
        ("x" * 101, "x" * 100, "x" * 100),
    ],
)
def test_file_name_part_hash(text, expected, same_as):
    """
    Test that the _file_name_part function appends a hash when it changes the text.

    Text with non-ASCII characters, or that is shortened, gets a hash of the text, so
    that it does not share a file with text written the same way (e.g. without
    accents).
    """
    part = climdata._utils._file_name_part(text)
    prefix, digest = part[: len(expected)], part[len(expected) :].lstrip("_")
    assert prefix == expected
    assert len(digest) == 8 and int(digest, 16) >= 0
    assert part != climdata._utils._file_name_part(same_as)


def test_file_name_part_normalization():
    """
    Test that the _file_name_part function gives one part however text is encoded.

    Composed and decomposed accents (e.g. typed on different systems) are the same.
    """
    composed, decomposed = "São Paulo", "São Paulo"
    assert composed != decomposed
    part = climdata._utils._file_name_part(composed)
    assert part == climdata._utils._file_name_part(decomposed)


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


def test_compute_with_progress_global_callbacks():
    """Test that callbacks registered globally still run with _compute_with_progress."""
    finished = []
    obj = dask.delayed(sum)([dask.delayed(abs)(i) for i in range(5)])
    with dask.callbacks.Callback(posttask=lambda key, *_: finished.append(key)):
        assert _compute_with_progress(obj, lambda _fraction: None) == 10
    assert len(finished) >= 6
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
            raise Canceled

    obj = dask.delayed(sum)([dask.delayed(_task)(i) for i in range(50)])
    with (
        patch.object(climdata._utils, "_REPORT_INTERVAL", 0),
        dask.config.set(scheduler=scheduler),
        pytest.raises(Canceled),
    ):
        _compute_with_progress(obj, _report)
    if scheduler == "synchronous":
        assert len(tasks_run) == 1
    assert not dask.callbacks.Callback.active


def _wait_for_release(value):
    # Wait on a worker until the test lets the task finish.
    TASK_STARTED.set()
    assert TASK_RELEASED.wait(30)
    return value


def test_compute_with_progress_distributed():
    """
    Test _compute_with_progress when a dask.distributed client is in use.

    Clients do not run local callbacks, so the start should be reported repeatedly until
    the end. An exception raised by a report should stop the computation at once,
    without waiting for the running task, and one raised by the computation or by the
    report at the end should be passed on.
    """
    with distributed.Client(
        processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
    ) as client:
        fractions = []
        assert (
            _compute_with_progress(da.ones(10, chunks=5).sum(), fractions.append) == 10
        )
        assert fractions[0] == 0 and fractions[-1] == 1
        with pytest.raises(ZeroDivisionError):
            _compute_with_progress(dask.delayed(divmod)(1, 0), MagicMock())

        def cancel_at_end(fraction):
            if fraction == 1:
                raise Canceled

        with pytest.raises(Canceled):
            _compute_with_progress(dask.delayed(abs)(1), cancel_at_end)

        def cancel_once_started(fraction):
            if TASK_STARTED.is_set():
                raise Canceled

        TASK_STARTED.clear()
        TASK_RELEASED.clear()
        waiting = dask.delayed(_wait_for_release)(1)
        try:
            with pytest.raises(Canceled):
                _compute_with_progress(waiting, cancel_once_started)
            assert not TASK_RELEASED.is_set()
        finally:
            TASK_RELEASED.set()
        # The worker is free again once the task running has finished.
        assert client.submit(abs, -2).result(timeout=30) == 2


def test_distributed_client():
    """
    Test the _distributed_client function.

    Should find an active dask.distributed client (unless another scheduler is
    configured), without importing distributed if it has not been imported.
    """
    assert _distributed_client() is None
    with distributed.Client(
        processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
    ) as client:
        assert _distributed_client() is client
        with dask.config.set(scheduler="threads"):
            assert _distributed_client() is None
    assert _distributed_client() is None
    with (
        patch.dict(sys.modules, {"distributed": None}),
        patch.object(dask.base, "get_scheduler") as mock_get_scheduler,
    ):
        assert _distributed_client() is None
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
    error = ValueError("Canceled")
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


@pytest.mark.parametrize("error", [Canceled(), ValueError("Canceled")])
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


def test_request_session():
    """Test that the _request_session function retries failed connections."""
    with _request_session() as session:
        retries = session.get_adapter("https://data.isimip.org/").max_retries
    assert retries.total == 5
    assert {"GET", "HEAD", "POST"} <= set(retries.allowed_methods)


@pytest.mark.parametrize("sizes,total", [([], 0), ([1, 2], 3), ([1, None], None)])
def test_total_size(sizes, total):
    """Test the _total_size function, which gives None if any size is unknown."""
    assert _total_size(sizes) == total
