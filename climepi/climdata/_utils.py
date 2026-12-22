"""Utility functions for the climdata subpackage."""

# Lazy imports activated on Python 3.15+ (PEP 810); inert on earlier versions.
__lazy_modules__ = ["requests", "requests.adapters", "urllib3.util"]

import contextlib
import hashlib
import math
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any

import dask.base
import numpy as np
import pooch
import requests
import xarray as xr
from dask.callbacks import Callback, normalize_callback
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm  # type: ignore[import-untyped]
from urllib3.util import Retry

from climepi._version import get_version_dict

FALLBACK_BRANCH = "main"
# Minimum time in seconds between reports of the fraction of a step completed, so that
# frequent updates (e.g. for each chunk of a download) do not flood the callback.
_REPORT_INTERVAL = 0.1
# Characters replaced in parts of file names written from free text (e.g. location
# names): spaces, characters some platforms do not allow, and control characters.
_UNSAFE_FILE_NAME_CHARS = re.compile(r'[ <>:"/\\|?*\x00-\x1f\x7f]')
# Longest part of a file name written from free text, leaving room for the rest.
_MAX_FILE_NAME_PART = 100


def _get_data_version() -> str:
    version = pooch.check_version(
        get_version_dict()["version"], fallback=FALLBACK_BRANCH
    )
    if version != FALLBACK_BRANCH:
        version = "v" + version
    return version


def _file_name_part(text: str) -> str:
    # Write free text (e.g. a location name) as part of a file name, in ASCII. Spaces
    # and characters that some platforms do not allow in file names are replaced with
    # "_", accents are removed, however they are encoded, and other non-ASCII
    # characters are dropped. ASCII text keeps its name (e.g. "Cape Town" gives
    # "Cape_Town"), so that files saved by earlier versions are still found. Other
    # text, or a part that is shortened, gets a short hash of the text appended (e.g.
    # "São Paulo" gives "Sao_Paulo_" and the hash), so that it does not share a file
    # with ASCII text (e.g. "Sao Paulo") or other text written the same way.
    decomposed = unicodedata.normalize("NFKD", text)
    unaccented = "".join(char for char in decomposed if not unicodedata.combining(char))
    part = _UNSAFE_FILE_NAME_CHARS.sub(
        "_", unaccented.encode("ascii", "ignore").decode()
    )
    lossy = not text.isascii()
    if len(part) > _MAX_FILE_NAME_PART:
        part, lossy = part[:_MAX_FILE_NAME_PART], True
    if not lossy:
        return part
    digest = hashlib.sha256(unicodedata.normalize("NFC", text).encode()).hexdigest()
    return f"{part}_{digest[:8]}" if part else digest[:8]


def _request_session() -> requests.Session:
    # Get a session that retries requests that fail to connect.
    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(total=5, allowed_methods={"GET", "HEAD", "POST"})
        ),
    )
    return session


def _total_size(sizes: Iterable[int | None]) -> int | None:
    # Add up the sizes of files, giving None if any is unknown.
    total = 0
    for size in sizes:
        if size is None:
            return None
        total += size
    return total


def _standardize_names_and_units(
    ds: xr.Dataset,
    temperature_var: str,
    precipitation_var: str,
    precipitation_factor: float,
) -> xr.Dataset:
    # Replace a data source's temperature (in Kelvin) and precipitation variables with
    # 'temperature' (in °C) and 'precipitation' (in mm/day) variables, where
    # precipitation_factor converts the source precipitation units to mm/day.
    return ds.assign(
        temperature=(ds[temperature_var] - 273.15).assign_attrs(
            long_name="Temperature", units="°C"
        ),
        precipitation=(ds[precipitation_var] * precipitation_factor).assign_attrs(
            long_name="Precipitation", units="mm/day"
        ),
    ).drop_vars([temperature_var, precipitation_var])


def _drop_string_width_encodings(ds: xr.Dataset) -> None:
    # Remove fixed string widths from the encoding of an opened dataset. Datasets
    # opened from several files take the width from the first file, so saving them
    # would truncate longer strings from other files (e.g. "gfdl-esm4" to "gfdl-es").
    for variable in ds.variables.values():
        encoded = variable.encoding.get("dtype")
        if encoded is not None and np.dtype(encoded).kind == "U":
            del variable.encoding["dtype"]


class _ConsoleProgress:
    """Show the steps of a retrieval in the console, with a bar for their progress."""

    def __init__(self) -> None:
        self._message: str | None = None
        self._bar: Any = None

    def __call__(self, message: str, fraction: float | None = None) -> None:
        """Print each new step, and show the fraction of a step completed in a bar."""
        if message != self._message:
            self.close()
            print(message)
            self._message = message
        if fraction is not None:
            if self._bar is None:
                self._bar = tqdm(
                    total=100, bar_format="{l_bar}{bar}| [{elapsed}<{remaining}]"
                )
            self._bar.update(round(100 * fraction) - self._bar.n)

    def close(self, message: str | None = None) -> None:
        """Close the progress bar of the current step, and print a final message."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        self._message = None
        if message is not None:
            print(message)


class _DaskProgress(Callback):
    """Dask callback passing the fraction of tasks completed to a function."""

    def __init__(self, report: Callable[[float], None]) -> None:
        super().__init__()
        self._report = report
        self._last_report = -math.inf

    def _start_state(self, dsk: Any, state: dict[str, Any]) -> None:
        # Report the start of the computation.
        self._last_report = time.monotonic()
        self._report(0.0)

    def _posttask(
        self, key: Any, result: Any, dsk: Any, state: dict[str, Any], worker_id: Any
    ) -> None:
        # Report the fraction of tasks completed, unless the last report was within
        # _REPORT_INTERVAL seconds and tasks remain.
        done = len(state["finished"])
        total = done + sum(len(state[k]) for k in ("ready", "waiting", "running"))
        now = time.monotonic()
        if done == total or now - self._last_report >= _REPORT_INTERVAL:
            self._last_report = now
            self._report(done / total)


def _compute_with_progress(obj: Any, report: Callable[[float], None]) -> Any:
    # Compute a dask object (e.g. the delayed result of xarray.Dataset.to_netcdf with
    # compute=False), passing the fraction of tasks completed to report at the start,
    # at most every _REPORT_INTERVAL seconds, and at the end. The callback is used for
    # this computation only (not registered globally), and an exception raised by
    # report stops the computation and is passed on. Callbacks registered globally
    # (e.g. a dask ProgressBar used as a context manager) are passed too, since dask
    # ignores them when callbacks are given. Dask.distributed clients do not run local
    # callbacks, so when one is in use, 0 is reported every second until the end, so
    # that report can still stop the computation. Tasks already running on the workers
    # then finish, but no others start.
    client = _distributed_client()
    if client is not None:
        report(0.0)
        future = client.compute(obj)
        try:
            while not future.done():
                with contextlib.suppress(TimeoutError):
                    sys.modules["distributed"].wait([future], timeout=1)
                report(0.0)
            result = future.result()
            report(1.0)
        except BaseException:
            future.cancel()
            raise
        return result
    callbacks = [*Callback.active, normalize_callback(_DaskProgress(report))]
    return obj.compute(callbacks=callbacks)


def _distributed_client() -> Any:
    # Get the dask.distributed client that dask computations run on, if any. No client
    # can exist unless distributed has been imported, so avoid the cost of importing it
    # (which dask.base.get_scheduler would otherwise do).
    distributed = sys.modules.get("distributed")
    if distributed is None:
        return None
    client = getattr(dask.base.get_scheduler(), "__self__", None)
    return client if isinstance(client, distributed.Client) else None


class _ReportError(Exception):
    """Wrapper for an exception raised by a progress callback during a download."""

    def __init__(self, error: Exception) -> None:
        super().__init__(error)
        self.error = error


class _PoochProgress:
    """
    Progress bar for pooch downloads, passing the fraction downloaded to a function.

    Pooch sets the total size in bytes (0 if unknown) at the start of each download
    attempt, calls `update` for each chunk downloaded, and calls `close` once the
    download completes. The fraction is reported at most every `_REPORT_INTERVAL`
    seconds and on completion, and is None if the size is unknown. Exceptions raised by
    the function are wrapped in a `_ReportError` so that pooch does not retry the
    download.
    """

    def __init__(self, report: Callable[[float | None], None]) -> None:
        self._report = report
        self._total = 0
        self._downloaded = 0
        self._last_report = -math.inf

    @property
    def total(self) -> int:
        """Size of the file in bytes (0 if unknown)."""
        return self._total

    @total.setter
    def total(self, total: int) -> None:
        self._total = total
        self._downloaded = 0

    def update(self, n: int) -> None:
        """Count n more bytes downloaded, and report the fraction downloaded."""
        self._downloaded += n
        now = time.monotonic()
        if now - self._last_report >= _REPORT_INTERVAL:
            self._last_report = now
            self._send()

    def reset(self) -> None:
        """Restart the count of bytes downloaded."""
        self._downloaded = 0

    def close(self) -> None:
        """Report the fraction downloaded at the end of the download."""
        self._send()

    def _send(self) -> None:
        # Report the fraction downloaded (the count can exceed the size, e.g. for
        # compressed responses).
        fraction = min(self._downloaded / self._total, 1) if self._total else None
        try:
            self._report(fraction)
        except Exception as exc:
            raise _ReportError(exc) from exc


def _fetch_with_progress(
    pup: pooch.Pooch, file_name: str, report: Callable[[float | None], None]
) -> str:
    # Fetch a file with pooch, passing the fraction downloaded (None if the size is
    # unknown) to report. Pooch retries downloads that raise a ValueError, so pass on
    # exceptions raised by report at once rather than letting pooch see them.
    progressbar = _PoochProgress(report)
    try:
        # Pooch accepts progress bar objects, although it annotates the argument as bool
        return pup.fetch(file_name, progressbar=progressbar)  # type: ignore[arg-type]
    except _ReportError as exc:
        raise exc.error from None
