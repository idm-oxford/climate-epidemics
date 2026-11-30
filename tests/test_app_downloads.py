"""Unit tests for the _downloads module of the app subpackage."""

import asyncio
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import tornado.httpclient
import tornado.httpserver
import tornado.testing
import tornado.web
import xarray as xr
import xarray.testing as xrt

from climepi.app import _downloads as downloads
from climepi.app._notebook import RetrievedSource

_SOURCE = RetrievedSource("lens2", "monthly", {"years": [2020]})


def _run_async(coroutine):
    # Run a coroutine outside any event loop that other tests left running.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


async def _fetch(*urls):
    # Fetch paths from a server running DownloadHandler, returning the responses.
    route = rf"/{downloads.DOWNLOAD_ROUTE}/([\w-]+)"
    app = tornado.web.Application([(route, downloads.DownloadHandler)])
    sock, port = tornado.testing.bind_unused_port()
    server = tornado.httpserver.HTTPServer(app)
    server.add_sockets([sock])
    client = tornado.httpclient.AsyncHTTPClient()
    try:
        return [
            await client.fetch(f"http://127.0.0.1:{port}/{url}", raise_error=False)
            for url in urls
        ]
    finally:
        server.stop()


def test_download_handler_streams_archive_until_retired():
    """Retrieved files are streamed over HTTP as a ZIP archive until retired."""
    directory = TemporaryDirectory()
    paths = [Path(directory.name) / name for name in ("a.nc", "b.nc")]
    paths[0].write_bytes(bytes(range(256)) * 5000)  # larger than one streamed piece
    paths[1].write_bytes(b"second file")
    result = downloads.RetrievedData(paths, "subset", _SOURCE, directory=directory)
    (response,) = _run_async(_fetch(result.url))
    assert response.code == 200
    assert response.headers["Content-Type"] == "application/zip"
    assert response.headers["Content-Disposition"] == (
        'attachment; filename="climate_data.zip"'
    )
    with zipfile.ZipFile(io.BytesIO(response.body)) as archive:
        assert archive.testzip() is None
        infos = archive.infolist()
        assert [info.filename for info in infos] == [
            "climate_data/a.nc",
            "climate_data/b.nc",
        ]
        assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)
        for path in paths:
            assert archive.read(f"climate_data/{path.name}") == path.read_bytes()
    result.retire()
    assert result.token not in downloads._DOWNLOADS
    assert not Path(directory.name).exists()
    (retired,) = _run_async(_fetch(result.url))
    assert retired.code == 404


def test_download_failure_releases_files():
    """A download that fails does not keep the files in use."""
    directory = TemporaryDirectory()
    path = Path(directory.name) / "missing.nc"
    result = downloads.RetrievedData([path], "subset", _SOURCE, directory=directory)
    (response,) = _run_async(_fetch(result.url))
    assert response.code == 500
    result.retire()
    assert not result.use()
    assert not Path(directory.name).exists()


def test_open_dataset_in_requested_order():
    """Test that files are opened in the order requested, as climdata opens them."""
    directory = TemporaryDirectory()
    paths = []
    for scenario in ("ssp245", "sai15"):
        for realization in (8, 0):
            path = Path(directory.name) / f"{scenario}_{realization}.nc"
            xr.Dataset(
                {"temperature": (("scenario", "realization"), [[realization]])},
                coords={"scenario": [scenario], "realization": [realization]},
            ).to_netcdf(path)
            paths.append(path)
    subset = {"scenarios": ["ssp245", "sai15"], "realizations": [8, 0]}
    source = RetrievedSource("arise", "monthly", subset)
    result = downloads.RetrievedData(paths, "subset", source, directory=directory)
    with result.open_dataset() as dataset:
        xrt.assert_identical(
            dataset.compute(),
            xr.Dataset(
                {"temperature": (("scenario", "realization"), [[8, 0], [8, 0]])},
                coords={"scenario": ["ssp245", "sai15"], "realization": [8, 0]},
            ),
        )
    result.retire()
    assert not Path(directory.name).exists()


def test_open_dataset_failure_releases_files():
    """Test that files which cannot be read do not stay in use."""
    directory = TemporaryDirectory()
    path = Path(directory.name) / "subset.nc"
    time = xr.date_range("2020-01-01", periods=2, freq="YS")
    xr.Dataset(
        {"time_bnds": (("time", "bnds"), [[time[0], time[1]]] * 2)},
        coords={"time": time},
    ).to_netcdf(path)
    result = downloads.RetrievedData([path], "subset", _SOURCE, directory=directory)
    with (
        patch.object(xr.DataArray, "load", side_effect=OSError("unreadable")),
        pytest.raises(OSError, match="unreadable"),
    ):
        result.open_dataset()
    # Files without the data requested are closed once found to be so.
    source = RetrievedSource("lens2", "monthly", {"locations": ["Oxford"]})
    other = downloads.RetrievedData([path], "subset", source, directory=directory)
    with pytest.raises(KeyError, match="location"):
        other.open_dataset()
    other.retire()
    result.retire()
    assert not path.exists()
