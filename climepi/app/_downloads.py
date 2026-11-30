"""Climate data files retrieved by the app, and their downloads."""

import secrets
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import BinaryIO

import tornado.web
import xarray as xr

from climepi.app._local_files import open_netcdf
from climepi.app._notebook import RetrievedSource

# Retrieved files are served from this route (see DownloadHandler and run_app).
DOWNLOAD_ROUTE = "climepi_download"

# Retrieved files that can be downloaded, by the unguessable token in their URL.
_FILES: dict[str, "RetrievedFile"] = {}


@dataclass
class RetrievedFile:
    """
    A climate data file retrieved by the app.

    A file in a temporary directory is offered for download, and removed once it is
    retired and nothing is reading it. A file saved to a folder is kept.
    """

    path: Path
    name: str
    # How the file was retrieved, so that the retrieval can be repeated in code.
    source: RetrievedSource | None = None
    # Full address found for a place name, if one was searched for.
    address: str = ""
    directory: TemporaryDirectory[str] | None = None
    # Whether the data are large enough that the user was asked before saving them.
    large: bool = False
    _users: int = 0
    _retired: bool = False
    # Session cleanup may close datasets on a worker thread.
    _lock: Lock = field(default_factory=Lock, repr=False)
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16))

    def __post_init__(self) -> None:
        if self.directory is not None:
            _FILES[self.token] = self

    @property
    def url(self) -> str:
        """Return the file's download address, relative to the app page."""
        return f"{DOWNLOAD_ROUTE}/{self.token}"

    def open_file(self) -> BinaryIO | None:
        """Open the file for a download, or return None once it is retired."""
        with self._lock:
            if self._retired:
                return None
            self._users += 1
        try:
            return self.path.open("rb")
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        """Mark a download or dataset opened from the file as finished."""
        self._update(users=-1)

    def open_dataset(self) -> xr.Dataset:
        """Open the file lazily, keeping it until the dataset is closed."""
        dataset = open_netcdf([self.path], on_close=self.release)
        self._update(users=1)
        return dataset

    def retire(self) -> None:
        """Stop offering the file, and remove it once nothing is reading it."""
        _FILES.pop(self.token, None)
        self._update(retire=True)

    def _update(self, *, users: int = 0, retire: bool = False) -> None:
        # Count readers, mark the file retired, and remove it once both allow.
        with self._lock:
            self._users += users
            self._retired = self._retired or retire
            if self._retired and not self._users and self.directory is not None:
                self.directory.cleanup()


class DownloadHandler(tornado.web.RequestHandler):
    """Stream a retrieved climate subset to the browser."""

    async def get(self, token: str) -> None:
        """Send the file for a download token, or 404 if it is no longer offered."""
        download = _FILES.get(token)
        file = download.open_file() if download is not None else None
        if download is None or file is None:
            raise tornado.web.HTTPError(404)
        try:
            self.set_header("Content-Type", "application/x-netcdf")
            self.set_header(
                "Content-Disposition", f'attachment; filename="{download.path.name}"'
            )
            self.set_header("Content-Length", str(download.path.stat().st_size))
            # Send the file in pieces so large subsets are never held in memory.
            while chunk := file.read(1 << 20):
                self.write(chunk)
                await self.flush()
        finally:
            file.close()
            download.release()
