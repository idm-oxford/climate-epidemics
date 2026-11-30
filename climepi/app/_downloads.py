"""Climate data files retrieved by the app, and their downloads."""

import secrets
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import tornado.web
import xarray as xr

from climepi.app._local_files import open_netcdf
from climepi.app._notebook import SAVE_DIR, RetrievedSource

# Retrieved files are served from this route (see DownloadHandler and run_app).
DOWNLOAD_ROUTE = "climepi_download"
# Retrieved files are downloaded in a ZIP archive of the folder a notebook opens them
# from (see RetrievedSource) once the archive is extracted next to it.
ARCHIVE_NAME = f"{SAVE_DIR}.zip"

# Retrieved files that can be downloaded, by the unguessable token in their URL.
_DOWNLOADS: dict[str, "RetrievedData"] = {}


@dataclass
class RetrievedData:
    """
    Climate data files retrieved by the app.

    Files in a temporary directory are offered for download as a ZIP archive, and
    removed once they are retired and nothing is reading them. Files saved to a folder
    are kept.
    """

    # The files saved by climdata, one per scenario, model, realization and location.
    paths: list[Path]
    name: str
    # How the files were retrieved, so that the retrieval can be repeated in code.
    source: RetrievedSource
    # Full address found for a place name, if one was searched for.
    address: str = ""
    directory: TemporaryDirectory[str] | None = None
    # Whether the data are large enough that plots of them may be slow.
    large: bool = False
    # Whether the files were saved by an earlier retrieval, and only opened by this one.
    already_saved: bool = False
    _users: int = 0
    _retired: bool = False
    # Session cleanup may close datasets on a worker thread.
    _lock: Lock = field(default_factory=Lock, repr=False)
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16))

    def __post_init__(self) -> None:
        if self.directory is not None:
            _DOWNLOADS[self.token] = self

    @property
    def url(self) -> str:
        """Return the files' download address, relative to the app page."""
        return f"{DOWNLOAD_ROUTE}/{self.token}"

    def use(self) -> bool:
        """Keep the files for a download, or return False once they are retired."""
        with self._lock:
            if self._retired:
                return False
            self._users += 1
            return True

    def release(self) -> None:
        """Mark a download or dataset using the files as finished."""
        self._update(users=-1)

    def open_dataset(self) -> xr.Dataset:
        """Open the files lazily, keeping them until the dataset is closed."""
        dataset = open_netcdf(self.paths, on_close=self.release)
        self._update(users=1)
        subset = self.source.subset
        order = {
            "scenario": subset.get("scenarios"),
            "model": subset.get("models"),
            "realization": subset.get("realizations"),
            "location": subset.get("locations"),
        }
        try:
            # Order the data as requested, as climdata.get_climate_data does.
            dataset = dataset.sel(
                {dim: values for dim, values in order.items() if values is not None}
            )
            if self.address:
                # Match sel_geo, which records the address found for a place name.
                dataset["location"].attrs["geocoded_address"] = self.address
        except BaseException:
            dataset.close()
            raise
        return dataset

    def retire(self) -> None:
        """Stop offering the files, and remove them once nothing is reading them."""
        _DOWNLOADS.pop(self.token, None)
        self._update(retire=True)

    def _update(self, *, users: int = 0, retire: bool = False) -> None:
        # Count readers, mark the files retired, and remove them once both allow.
        with self._lock:
            self._users += users
            self._retired = self._retired or retire
            if self._retired and not self._users and self.directory is not None:
                self.directory.cleanup()


class _ArchiveBuffer:
    """
    Bytes of a ZIP archive written but not yet sent.

    Without tell or seek, zipfile writes the archive as a stream, describing each file
    after its contents.
    """

    def __init__(self) -> None:
        self._data = bytearray()

    def write(self, data: bytes) -> int:
        """Keep bytes written until they are sent."""
        self._data += data
        return len(data)

    def take(self) -> bytes:
        """Return the bytes written since the last call."""
        data = bytes(self._data)
        self._data.clear()
        return data

    def flush(self) -> None:
        """Do nothing, since the bytes are sent by the download."""

    def close(self) -> None:
        """Do nothing, since the bytes are sent by the download."""


class DownloadHandler(tornado.web.RequestHandler):
    """Stream retrieved climate data files to the browser as a ZIP archive."""

    async def get(self, token: str) -> None:
        """Send the files for a download token, or 404 if they are no longer offered."""
        download = _DOWNLOADS.get(token)
        if download is None or not download.use():
            raise tornado.web.HTTPError(404)
        try:
            self.set_header("Content-Type", "application/zip")
            self.set_header(
                "Content-Disposition", f'attachment; filename="{ARCHIVE_NAME}"'
            )
            # Send the archive as it is written, in pieces, so that large data are
            # never held in memory or copied on disk. Compressing them would slow
            # large downloads.
            buffer = _ArchiveBuffer()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
                for path in download.paths:
                    info = zipfile.ZipInfo.from_file(path, f"{SAVE_DIR}/{path.name}")
                    with path.open("rb") as file, archive.open(info, "w") as entry:
                        while chunk := file.read(1 << 20):
                            entry.write(chunk)
                            self.write(buffer.take())
                            await self.flush()
            self.write(buffer.take())
        finally:
            download.release()
