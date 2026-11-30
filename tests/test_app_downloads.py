"""Unit tests for the _downloads module of the app subpackage."""

import asyncio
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

from climepi.app import _downloads as downloads


def _run_async(coroutine):
    # Run a coroutine outside any event loop that other tests left running.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def test_download_handler_streams_until_retired():
    """Retrieved files are streamed over HTTP until they are retired."""
    directory = TemporaryDirectory()
    path = Path(directory.name) / "subset.nc"
    path.write_bytes(bytes(range(256)) * 5000)  # larger than one streamed piece
    result = downloads.RetrievedFile(path, "subset", directory=directory)
    route = rf"/{downloads.DOWNLOAD_ROUTE}/([\w-]+)"

    async def fetch():
        app = tornado.web.Application([(route, downloads.DownloadHandler)])
        sock, port = tornado.testing.bind_unused_port()
        server = tornado.httpserver.HTTPServer(app)
        server.add_sockets([sock])
        client = tornado.httpclient.AsyncHTTPClient()
        base = f"http://127.0.0.1:{port}"
        try:
            response = await client.fetch(f"{base}/{result.url}")
            assert response.body == path.read_bytes()
            assert response.headers["Content-Disposition"] == (
                'attachment; filename="subset.nc"'
            )
            result.retire()
            retired = await client.fetch(f"{base}/{result.url}", raise_error=False)
            assert retired.code == 404
        finally:
            server.stop()

    _run_async(fetch())
    assert not path.exists()


def test_download_open_file_failure_releases_file():
    """A file that cannot be opened does not keep its directory in use."""
    directory = TemporaryDirectory()
    path = Path(directory.name) / "subset.nc"
    result = downloads.RetrievedFile(path, "subset", directory=directory)
    with pytest.raises(FileNotFoundError):
        result.open_file()
    result.retire()
    assert result.open_file() is None
    assert not Path(directory.name).exists()


def test_open_dataset_failure_releases_file(tmp_path):
    """Test that a subset which cannot be read does not keep its file in use."""
    directory = TemporaryDirectory()
    path = Path(directory.name) / "subset.nc"
    time = xr.date_range("2020-01-01", periods=2, freq="YS")
    xr.Dataset(
        {"time_bnds": (("time", "bnds"), [[time[0], time[1]]] * 2)},
        coords={"time": time},
    ).to_netcdf(path)
    result = downloads.RetrievedFile(path, "subset", directory=directory)
    with (
        patch.object(xr.DataArray, "load", side_effect=OSError("unreadable")),
        pytest.raises(OSError, match="unreadable"),
    ):
        result.open_dataset()
    result.retire()
    assert not path.exists()
