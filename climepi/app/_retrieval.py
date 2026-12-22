"""Climate data retrieval for local app sessions."""

import asyncio
import contextlib
import html
import logging
import shutil
import time
from dataclasses import dataclass
from math import inf, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from threading import BoundedSemaphore, Event, Lock
from typing import Any, Callable, Iterable, Iterator, Literal, NamedTuple, cast

import h5py
import panel as pn
import param
import xarray as xr
from geopy.exc import GeopyError
from panel.widgets.base import CompositeWidget

from climepi.app._components import (
    CONTROL_HELP,
    format_latitude,
    format_longitude,
    LOCKED_FIELD_CSS,
    MODAL_CSS,
    Checklist,
    PlaceFinder,
    StatusMessage,
    find_place,
    name_point,
)
from climepi.app._downloads import DataExport, ExportData, RetrievedData
from climepi.app._local_files import FolderField, check_in_root, check_save_folder
from climepi.app._notebook import RetrievedSource
from climepi.climdata import (
    DATA_SOURCES,
    ClimateDataRequest,
    RetrievalSize,
    SubsetPendingError,
    get_climate_data_file_names,
    get_climate_data_request,
)
from climepi.climdata._base import ClimateDataSource
from climepi.climdata._data_request_class import SubsetPartial

_LOG = logging.getLogger(__name__)
# Plots of larger data may be slow, and retrieving larger subsets waits for the user to
# confirm it.
_LARGE_SUBSET_BYTES = 2 * 1024**3
# Seconds between updates of a retrieval's progress in the dialog.
_PROGRESS_INTERVAL = 0.5
_NO_COMMON_YEARS = (
    "The selected scenarios have no years in common. Retrieve them separately."
)
_CHOOSE_LESS = (
    "Choose fewer years, scenarios, models or realizations, or a smaller area."
)
_SAVE_PLACES = {
    "Temporary folder (removed when the session ends)": "temporary",
    "Folder on this computer": "folder",
}
_FREQUENCIES = {"Daily": "daily", "Monthly": "monthly", "Yearly": "yearly"}
_GEOMETRIES = {
    "Point by coordinates": "point",
    "Point by place name": "place",
    "Bounding box": "box",
}
# Fields share a row on wide dialogs and stack on narrow ones.
_FIELD = {"flex": "1 1 14rem", "min-width": "0"}
_FOOTER = {
    # Keep the action and its outcome in view however far the form scrolls.
    "position": "sticky",
    "bottom": "0",
    "z-index": "1",
    "background": "#fff",
    "border-top": "1px solid var(--climepi-line, #cadcf4)",
    "padding": "0.5rem 0",
    "margin-top": "0.5rem",
}


class _SourceDetails(NamedTuple):
    """How a data source is presented: its name, a description and a link."""

    name: str
    description: str = ""
    url: str = ""


# How each data source is presented. A source without an entry is still offered,
# under its identifier in capitals.
_SOURCE_DETAILS = {
    "lens2": _SourceDetails(
        "LENS2",
        "CESM2 Large Ensemble projections, combining historical simulations with "
        "SSP3-7.0.",
        "https://registry.opendata.aws/ncar-cesm2-lens/",
    ),
    "arise": _SourceDetails(
        "ARISE-SAI",
        "CESM2 simulations comparing stratospheric aerosol injection with an SSP2-4.5 "
        "reference.",
        "https://registry.opendata.aws/ncar-cesm2-arise/",
    ),
    "glens": _SourceDetails(
        "GLENS",
        "CESM1 simulations comparing stratospheric aerosol injection with an RCP8.5 "
        "reference. Full source grids are downloaded before subsetting, so start with "
        "a short period and one realization.",
        "https://gdex.ucar.edu/datasets/d651064/",
    ),
    "isimip": _SourceDetails(
        "ISIMIP3b",
        "Bias-adjusted CMIP6 projections for several climate models and scenarios.",
        "https://data.isimip.org/",
    ),
    "isimip3a": _SourceDetails(
        "ISIMIP3a",
        "Observation-based GSWP3-W5E5 historical climate, with a detrended "
        "counterfactual.",
        "https://protocol.isimip.org/",
    ),
    "isimip4a": _SourceDetails(
        "ISIMIP4a",
        "Observation-based GSWP3-ERA5 historical climate.",
        "https://protocol4.isimip.org/",
    ),
    "isimip4b": _SourceDetails(
        "ISIMIP4b",
        "Bias-adjusted CMIP7 projections, with a historical run from 1850 to 2021.",
        "https://protocol4.isimip.org/",
    ),
    "era5": _SourceDetails(
        "ERA5",
        "ECMWF global reanalysis, with daily values aggregated from hourly data.",
        "https://registry.opendata.aws/earthmover-era5/",
    ),
}


def _source_details(source: type[ClimateDataRequest]) -> _SourceDetails:
    # Get how a data source is presented, defaulting to its identifier.
    return _SOURCE_DETAILS.get(
        source.data_source, _SourceDetails(source.data_source.upper())
    )


def _source_information(source: type[ClimateDataRequest]) -> str:
    # Describe a data source, linking to its website.
    details = _source_details(source)
    if not details.url:
        return details.description
    return f"{details.description}\n\n[{details.name} source website]({details.url})"


def _row(*items: Any) -> pn.FlexBox:
    # Lay out fields side by side, stacking them on narrow dialogs.
    for item in items:
        item.param.update(sizing_mode="stretch_width", styles={**item.styles, **_FIELD})
    return pn.FlexBox(*items, gap="0 0.75rem", sizing_mode="stretch_width")


@dataclass(frozen=True)
class _SubsetRequest:
    """A request for a subset of a data source, as entered in the dialog."""

    source: type[ClimateDataRequest]
    frequency: Literal["daily", "monthly", "yearly"]
    subset: SubsetPartial
    place: str | None = None
    # Folder to save the data in, or None to keep them for the session only.
    folder: Path | None = None

    @property
    def area(self) -> str:
        """Describe the place, point or box requested."""
        subset = self.subset
        locations = subset.get("locations")
        if locations:
            return locations[0]
        parts = []
        lat_range, lon_range = subset.get("lat_range"), subset.get("lon_range")
        if lat_range is not None:
            south, north = lat_range
            parts.append(f"{format_latitude(south)} to {format_latitude(north)}")
        if lon_range is not None:
            west, east = lon_range
            parts.append(f"{format_longitude(west)} to {format_longitude(east)}")
        return ", ".join(parts) or "Global"

    @property
    def name(self) -> str:
        """Name the data by their source, area, years and frequency."""
        years = self.subset["years"]
        period = str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"
        source = _source_details(self.source).name
        return f"{source} · {self.area} · {period} · {self.frequency}"


class _SubsetUnavailable(ValueError):
    """A request that cannot be fulfilled with the selected data or folder."""


class _RetrievalCanceled(Exception):
    """A retrieval stopped because it was canceled."""


class _RetrievalTimedOut(_SubsetUnavailable):
    """A retrieval stopped because it took longer than the limit."""


class _RetrievalProgress:
    """
    The current step of a retrieval, shared by its thread and the dialog.

    Parameters
    ----------
    seconds : float, optional
        Time after which the retrieval is stopped when it next reports its progress.
        Not limited by default.
    """

    def __init__(self, seconds: float = inf) -> None:
        self._seconds = seconds
        self._lock = Lock()
        self._step: tuple[str, float | None] = ("Starting the retrieval...", None)
        self._canceled = False
        self._start = time.monotonic()
        # A question waiting for the user to continue, and the event answering it.
        self._question: str | None = None
        self._answered = Event()

    def report(self, message: str, fraction: float | None = None) -> None:
        """Record the current step, or stop a retrieval canceled or out of time."""
        self.check()
        with self._lock:
            self._step = (message, fraction)

    def check(self) -> None:
        """Stop a retrieval that has been canceled or is out of time."""
        with self._lock:
            if self._canceled:
                raise _RetrievalCanceled
            if time.monotonic() - self._start > self._seconds:
                raise _RetrievalTimedOut(
                    "The retrieval was stopped, as it took longer than this app's "
                    f"limit of {self._seconds / 60:.0f} minutes. {_CHOOSE_LESS}"
                )

    def confirm(self, question: str) -> None:
        """Wait for the user to continue, or stop the retrieval if it is canceled."""
        with self._lock:
            if self._canceled:
                raise _RetrievalCanceled
            self._question = question
            self._answered.clear()
        self._answered.wait()
        with self._lock:
            if self._canceled:
                raise _RetrievalCanceled

    @property
    def question(self) -> str | None:
        """Return the question waiting for an answer, if any."""
        with self._lock:
            return self._question

    def agree(self) -> None:
        """Continue a retrieval waiting for the user."""
        with self._lock:
            self._question = None
        self._answered.set()

    def cancel(self) -> None:
        """Stop the retrieval when it next reports its progress."""
        with self._lock:
            self._canceled = True
            self._question = None
        self._answered.set()

    def summary(self) -> tuple[str, float | None]:
        """Return the current step with the time elapsed, and the fraction done."""
        with self._lock:
            message, fraction = self._step
            if self._canceled:
                message, fraction = "Canceling after the current step...", None
        minutes, seconds = divmod(int(time.monotonic() - self._start), 60)
        return f"{message} ({minutes}:{seconds:02d})", fraction


@dataclass(frozen=True)
class RetrievalLimits:
    """Limits on online retrieval in apps that do not offer local files."""

    # Bytes of one retrieval, and of the data kept by a session.
    size: int = 2 * 1024**3
    session_size: int = 5 * 1024**3
    # Retrievals at once, by all sessions, and seconds that each can take.
    simultaneous: int = 2
    seconds: float = 30 * 60

    @property
    def description(self) -> str:
        """Describe the limits, to log them."""
        return (
            f"{_size_text(self.size)} per retrieval, {_size_text(self.session_size)} "
            f"per session, {self.simultaneous} retrievals at once and "
            f"{self.seconds / 60:.0f} minutes per retrieval"
        )


RETRIEVAL_LIMITS = RetrievalLimits()
# Held by the threads of limited retrievals while they run.
_RETRIEVAL_SLOTS = BoundedSemaphore(RETRIEVAL_LIMITS.simultaneous)


@contextlib.contextmanager
def _retrieval_slot(limits: RetrievalLimits | None) -> Iterator[None]:
    # Hold one of the limited number of retrievals at once, or refuse the retrieval if
    # none is free.
    if limits is None:
        yield
        return
    if not _RETRIEVAL_SLOTS.acquire(blocking=False):
        raise _SubsetUnavailable(
            "Other users of the app are retrieving data. Try again in a few minutes."
        )
    try:
        yield
    finally:
        _RETRIEVAL_SLOTS.release()


def _prepare_download(
    request: _SubsetRequest,
    progress: _RetrievalProgress,
    root: Path | None = None,
    limits: RetrievalLimits | None = None,
    earlier: Iterable[RetrievedData] = (),
) -> RetrievedData:
    # Retrieve a subset within the limits, if any, given the session's earlier
    # retrievals. Runs in a worker thread.
    with _retrieval_slot(limits):
        return _retrieve_subset(request, progress, root, limits, earlier)


def _retrieve_subset(
    request: _SubsetRequest,
    progress: _RetrievalProgress,
    root: Path | None,
    limits: RetrievalLimits | None,
    earlier: Iterable[RetrievedData],
) -> RetrievedData:
    # Retrieve a subset and save it as climdata.get_climate_data does, in one NetCDF
    # file per scenario, model, realization and location, reporting progress, saving
    # only in the folder that local files are limited to, if any.
    # HDF5 prints errors that it handles, such as netCDF checking whether a file it
    # creates exists, except in threads where they are silenced, as in the main one.
    # netCDF and h5py use the same HDF5 library, so silence them through h5py, whose
    # function for this is private, so that retrieval goes on if it is removed.
    with contextlib.suppress(AttributeError):
        h5py._errors.silence_errors()
    subset = request.subset.copy()
    data_source = cast(ClimateDataSource, request.source.data_source)
    # Check the folder before contacting any server. The file names do not depend on
    # the coordinates found for a place.
    saved = False
    if request.folder is not None:
        file_names = get_climate_data_file_names(data_source, request.frequency, subset)
        try:
            check_in_root(request.folder, root)
            check_save_folder(request.folder)
            # Files of the selection already in the folder are opened, or replaced,
            # so a link at one of their names must not lead out of the root.
            for file_name in file_names:
                check_in_root(request.folder / file_name, root)
        except ValueError as exc:
            raise _SubsetUnavailable(str(exc)) from exc
        saved = _check_folder(request.folder, file_names, progress)
    address = ""
    if request.place:
        progress.report("Finding the place...")
        try:
            point = find_place(request.place)
        except ValueError as exc:
            raise _SubsetUnavailable(f"{exc} Or enter coordinates.") from exc
        except GeopyError as exc:
            raise _SubsetUnavailable(
                "The place search is unavailable. Try again later, or enter "
                "coordinates."
            ) from exc
        subset["lons"] = [point.longitude]
        subset["lats"] = [point.latitude]
        address = point.address
    directory = None
    if request.folder is None:
        # Windows cannot remove a file left open by a write that was stopped, so leave
        # it rather than hide why the retrieval stopped.
        directory = TemporaryDirectory(
            prefix="climepi-retrieval-", ignore_cleanup_errors=True
        )
        save_dir, place = Path(directory.name), "for temporary files"
    else:
        save_dir, place = request.folder, f"in {request.folder}"
    try:
        data_request = get_climate_data_request(
            data_source,
            request.frequency,
            subset,
            save_dir,
            max_subset_wait_time=120,
            progress=progress.report,
        )
        if saved:
            progress.report("Opening the data already saved in the folder...")
        else:
            with contextlib.ExitStack() as stack:
                if data_request.remote_open_possible:
                    _check_not_empty(stack.enter_context(data_request.open_remote()))
                size = data_request.estimate_size()
                _check_space(size.saved, save_dir, place)
                if not data_request.remote_open_possible:
                    # The source files are first downloaded to the system's temporary
                    # folder, which may be on another drive.
                    _check_space(
                        size.download, Path(gettempdir()), "for temporary files"
                    )
                if limits is None:
                    _confirm_size(size, progress)
                else:
                    _check_limits(size, limits, _size_on_disk(earlier))
                data_request.save()
                if limits is not None:
                    # Files can be larger than estimated, as some sources only give the
                    # size of compressed files.
                    actual = _size_on_disk([data_request])
                    _check_limits(
                        RetrievalSize(actual, actual), limits, _size_on_disk(earlier)
                    )
        with data_request.open() as data:
            _check_not_empty(data)
            large = data.nbytes > _LARGE_SUBSET_BYTES
        progress.check()
    except BaseException:
        if directory is not None:
            directory.cleanup()
        raise
    source = RetrievedSource(
        request.source.data_source,
        request.frequency,
        subset,
        save_dir=None if request.folder is None else str(request.folder),
    )
    return RetrievedData(
        data_request.paths,
        request.name,
        source,
        address,
        directory=directory,
        large=large,
        already_saved=saved,
    )


def _check_folder(
    folder: Path, file_names: list[str], progress: _RetrievalProgress
) -> bool:
    # Return whether a folder has every file of a selection. Otherwise, ask before
    # replacing those of its files that it has (which may have been edited), or else
    # before saving them alongside other files, ignoring hidden ones.
    existing = [name for name in file_names if (folder / name).exists()]
    if len(existing) == len(file_names):
        return True
    if existing:
        progress.confirm(
            f"{folder} already contains {len(existing)} of the {len(file_names)} "
            "files of this selection. Retrieve the selection again, replacing them?"
        )
        return False
    others = {path.name for path in folder.iterdir()} - set(file_names)
    if any(not name.startswith(".") for name in others):
        files = "file" if len(file_names) == 1 else f"{len(file_names)} files"
        progress.confirm(
            f"{folder} already contains other files. Save the {files} of this "
            "selection alongside them?"
        )
    return False


def _check_not_empty(data: xr.Dataset) -> None:
    # Refuse data without any times or grid points.
    if any(data.sizes.get(axis, 1) == 0 for axis in ("time", "lat", "lon")):
        raise _SubsetUnavailable("The selected years or area contain no data.")


def _size_text(size: float) -> str:
    # Write a number of bytes in megabytes, or gigabytes from 1 GB.
    if size < 1024**3:
        return f"{size / 1024**2:.0f} MB"
    return f"{round(size / 1024**3, 1):g} GB"


def _check_space(size: int | None, folder: Path, place: str) -> None:
    # Refuse data that would not fit in a folder, if their size is known.
    free = shutil.disk_usage(folder).free
    if size is not None and size > free:
        raise _SubsetUnavailable(
            f"This selection needs about {_size_text(size)}, more than the "
            f"{_size_text(free)} free {place}. {_CHOOSE_LESS}"
        )


def _confirm_size(size: RetrievalSize, progress: _RetrievalProgress) -> None:
    # Ask before retrieving data that are large, or whose size is unknown.
    if size.download is None:
        progress.confirm(
            "The source does not give the size of this selection, so retrieving it may "
            "be slow. Continue?"
        )
        return
    largest = max(size.download, size.saved or 0)
    if largest > _LARGE_SUBSET_BYTES:
        progress.confirm(
            f"This selection needs about {_size_text(largest)}, so retrieving it, and "
            "plotting it in the app, may be slow. Continue?"
        )


def _check_limits(size: RetrievalSize, limits: RetrievalLimits, kept: int) -> None:
    # Refuse data over the limits on size, given the bytes that the session keeps.
    if size.download is None:
        raise _SubsetUnavailable(
            "The source does not give the size of this selection, so the app cannot "
            "check that it is within its limits. Try again later, or choose another "
            "selection."
        )
    largest = max(size.download, size.saved or 0)
    if largest > limits.size:
        raise _SubsetUnavailable(
            f"This selection needs about {_size_text(largest)}, more than this app's "
            f"limit of {_size_text(limits.size)} per retrieval. {_CHOOSE_LESS}"
        )
    if kept + largest > limits.session_size:
        raise _SubsetUnavailable(
            f"This selection needs about {_size_text(largest)}, and the data already "
            f"retrieved in this session take up {_size_text(kept)}. Together they are "
            f"over this app's limit of {_size_text(limits.session_size)} per session. "
            "Choose a smaller selection, or remove datasets from the session first."
        )


def _size_on_disk(results: Iterable[RetrievedData | ClimateDataRequest]) -> int:
    # Add up the sizes of the files of retrievals that have not been removed.
    # Files may be removed meanwhile, as datasets can be closed on other threads (and
    # Windows denies access to files that are waiting to be removed).
    size = 0
    for result in results:
        for path in result.paths:
            with contextlib.suppress(OSError):
                size += path.stat().st_size
    return size


class ClimateDownload:
    """
    Build the local app's climate data retrieval dialog.

    Parameters
    ----------
    on_open : callable
        Starts opening retrieved data in the background to use them in the app, given
        their files and a function to call with the error, or None, once the app uses
        the data or refuses them.
    allow_folders : bool, optional
        Whether data may be saved to folders on the computer running the app. If not,
        retrievals are limited (see ``RetrievalLimits``).
    on_export : callable, optional
        Starts moving retrieved files from the temporary folder to a folder (see
        ``DataExport``). Data in the temporary folder can be exported if given.
    root : pathlib.Path, optional
        A folder, with its links resolved, that saving and exporting are limited to.
    """

    def __init__(
        self,
        on_open: Callable[[RetrievedData, Callable[[Exception | None], None]], None],
        *,
        allow_folders: bool = False,
        on_export: ExportData | None = None,
        root: Path | None = None,
    ) -> None:
        self._on_open = on_open
        self._allow_folders = allow_folders
        # Apps that let users open and save files on their own computer are not limited.
        self._limits = None if allow_folders else RETRIEVAL_LIMITS
        # The data retrieved in the session, whose files count towards its limit until
        # they are removed, which can be after the dialog stops offering them.
        self._retrieved: list[RetrievedData] = []
        self._root = root
        self._sources = DATA_SOURCES
        self._result: RetrievedData | None = None
        self._progress: _RetrievalProgress | None = None
        self._working = False
        # Whether the retrieved data are being opened for use in the app.
        self._opening = False
        self._closed = False
        self._source = pn.widgets.Select(
            label="Data source",
            options={
                _source_details(source).name: key
                for key, source in self._sources.items()
            },
        )
        self._frequency = pn.widgets.Select(
            label="Time resolution", options=_FREQUENCIES, value="monthly"
        )
        self._scenarios = Checklist(label="Scenarios", styles=_FIELD)
        self._models = Checklist(label="Climate models", noun="models", styles=_FIELD)
        self._realizations = Checklist(
            label="Realizations", inline=True, styles={"flex": "1 1 100%"}
        )
        self._start = pn.widgets.IntInput(label="First year")
        self._end = pn.widgets.IntInput(label="Last year")
        self._geometry = pn.widgets.Select(
            label="Area", options=_GEOMETRIES, sizing_mode="stretch_width"
        )
        self._longitude = self._coordinate("Longitude (°)", 180)
        self._latitude = self._coordinate("Latitude (°)", 90)
        self._place = PlaceFinder(label="Place name", sizing_mode="stretch_width")
        self._west = self._coordinate("West longitude (°)", 180)
        self._east = self._coordinate("East longitude (°)", 180)
        self._south = self._coordinate("South latitude (°)", 90)
        self._north = self._coordinate("North latitude (°)", 90)
        self._save_to = pn.widgets.Select(
            label="Save to", options=_SAVE_PLACES, sizing_mode="stretch_width"
        )
        self._folder = FolderField(
            label="Folder", root=root, sizing_mode="stretch_width"
        )
        self._folder_fields = pn.Column(
            self._folder,
            pn.pane.Markdown(
                "Files already saved in the folder for the same selection are opened "
                "rather than retrieved again.",
                margin=(0, 5),
                styles=CONTROL_HELP,
            ),
            margin=0,
            sizing_mode="stretch_width",
        )
        self._point_fields = _row(self._latitude, self._longitude)
        self._place_fields = pn.Column(
            self._place,
            pn.pane.Markdown(
                "Place search uses "
                "[OpenStreetMap](https://www.openstreetmap.org/copyright).",
                margin=(0, 5),
            ),
            sizing_mode="stretch_width",
        )
        self._box_fields = pn.Column(
            _row(self._south, self._north),
            _row(self._west, self._east),
            pn.pane.Markdown(
                "Longitudes run from -180 to 180 (east positive, west negative) for "
                "every source, and are converted to the source's own convention. For "
                "a box crossing the antimeridian, enter a west longitude above the "
                "east one (e.g. 170 and -170).",
                margin=(0, 5),
                styles=CONTROL_HELP,
            ),
            margin=0,
            sizing_mode="stretch_width",
        )
        self._inputs = (
            self._source,
            self._frequency,
            self._scenarios,
            self._models,
            self._realizations,
            self._start,
            self._end,
            self._geometry,
            self._longitude,
            self._latitude,
            self._place,
            self._west,
            self._east,
            self._south,
            self._north,
            self._save_to,
            self._folder,
        )
        self._source_info = pn.pane.Markdown(
            margin=(0, 5), styles=CONTROL_HELP, sizing_mode="stretch_width"
        )
        self._years_hint = pn.pane.Markdown(
            margin=(0, 5), styles=CONTROL_HELP, sizing_mode="stretch_width"
        )
        self._status = StatusMessage(
            tone="neutral", margin=(6, 5, 0, 5), sizing_mode="stretch_width"
        )
        self._filename = pn.pane.Markdown("", margin=(5, 5, 0, 5), styles=CONTROL_HELP)
        self._prepare = pn.widgets.Button(
            label="Retrieve data",
            color="primary",
            icon="cloud-download",
            on_click=self._retrieve,
        )
        self._continue = pn.widgets.Button(
            label="Continue",
            color="primary",
            visible=False,
            on_click=self._continue_retrieval,
        )
        self._cancel = pn.widgets.Button(
            label="Cancel",
            color="danger",
            variant="outline",
            visible=False,
            on_click=self._cancel_retrieval,
        )
        # The fraction of a step done, or an animation while it is unknown.
        self._progress_bar = pn.indicators.Progress(
            value=-1,
            max=100,
            bar_color="primary",
            visible=False,
            height=8,
            margin=(6, 5, 0, 5),
            sizing_mode="stretch_width",
        )
        # Data in the temporary folder can be moved to a folder to keep them.
        self._export = (
            None
            if on_export is None
            else DataExport(on_export, self._set_status, root=root)
        )
        self._export_button = pn.widgets.Button(
            label="Export data",
            icon="folder-share",
            color="primary",
            variant="outline",
            visible=False,
            on_click=self._show_export,
        )
        self._use = pn.widgets.Button(
            label="Use dataset in app",
            color="primary",
            variant="outline",
            on_click=self._use_result,
        )
        self._actions = pn.Column(
            self._filename,
            pn.FlexBox(self._export_button, self._use, gap="0.75rem"),
            *([] if self._export is None else [self._export.panel]),
            visible=False,
            sizing_mode="stretch_width",
        )
        if self._export is not None:
            self._export.param.watch(self._lock_result, "exporting")
        if self._limits is not None:
            kept = (
                f"Each retrieval is limited to {_size_text(self._limits.size)}, and "
                f"each session to {_size_text(self._limits.session_size)}. "
                "The data are kept for this session only, so the notebook downloaded "
                "from the app retrieves them again when it runs."
            )
        else:
            kept = (
                "The notebook downloaded from the app opens data saved to a folder "
                "without retrieving them again."
            )
            if self._export is not None:
                kept += (
                    " Data kept in the temporary folder can be exported to a folder "
                    "once retrieved."
                )
        content = pn.Column(
            pn.pane.Markdown("## Retrieve online data"),
            pn.pane.Markdown(
                "Select a period and an area to retrieve. The data are saved as one "
                "NetCDF file per scenario, model and realization, as "
                f"`climepi.climdata.get_climate_data` saves them. {kept}"
            ),
            _row(self._source, self._frequency),
            self._source_info,
            pn.FlexBox(
                self._scenarios,
                self._models,
                self._realizations,
                gap="0 0.75rem",
                sizing_mode="stretch_width",
            ),
            _row(self._start, self._end),
            self._years_hint,
            self._geometry,
            self._point_fields,
            self._place_fields,
            self._box_fields,
            # Only users of their own computer may save to its folders. Leave the
            # fields out of the page otherwise, since a browser can set hidden ones.
            *((self._save_to, self._folder_fields) if allow_folders else ()),
            pn.Column(
                pn.FlexBox(self._prepare, self._continue, self._cancel, gap="0.75rem"),
                self._progress_bar,
                self._status,
                self._actions,
                margin=0,
                sizing_mode="stretch_width",
                styles=_FOOTER,
            ),
            sizing_mode="stretch_width",
        )
        self.modal = pn.Modal(content, background_close=False, stylesheets=[MODAL_CSS])
        self.button = self.modal.create_button(
            "show",
            label="Retrieve online data",
            color="primary",
            variant="outline",
            icon="cloud-download",
            margin=(6, 0),
            sizing_mode="stretch_width",
        )
        for widget in self._inputs:
            if not isinstance(widget, CompositeWidget):
                widget.stylesheets = [*widget.stylesheets, LOCKED_FIELD_CSS]
        self._update_source()
        self._update_geometry()
        self._update_save_to()
        self._source.param.watch(self._update_source, "value")
        self._save_to.param.watch(self._update_save_to, "value")
        self._scenarios.param.watch(self._update_years, "value")
        self._realizations.param.watch(self._update_years, "value")
        self._geometry.param.watch(self._update_geometry, "value")
        for widget in self._inputs:
            widget.param.watch(self._retire_result, "value")

    @staticmethod
    def _coordinate(label: str, bound: float) -> pn.widgets.FloatInput:
        # A field for a longitude or latitude. The bound is checked with a message
        # when the data are requested, rather than by the browser, which would
        # replace a value outside it silently.
        return pn.widgets.FloatInput(label=label, value=None, step=0.25, width=175)

    def _update_source(self, *_events: param.parameterized.Event) -> None:
        # Show the choices of the data source selected, selecting the first of each.
        source = self._sources[self._source.value]
        self._source_info.object = _source_information(source)
        scenarios = [*source.available_scenarios, *source.optional_scenarios]
        self._scenarios.param.update(options=scenarios, value=scenarios[:1])
        models = source.available_models
        self._models.param.update(options=models, value=models[:1])
        realizations = source.available_realizations
        self._realizations.param.update(options=realizations, value=realizations[:1])
        self._update_years(reset=True)

    def _update_years(
        self, *_events: param.parameterized.Event, reset: bool = False
    ) -> None:
        # Limit the years to those available for the selection, and say which they are.
        minimum, maximum = self._sources[self._source.value].year_limits(
            self._scenarios.value,
            self._realizations.value,
        )
        if minimum > maximum:
            # Leave the years as they are; _request also refuses the selection.
            self._years_hint.object = _NO_COMMON_YEARS
            return
        self._years_hint.object = (
            f"Available for the selected scenarios and realizations: "
            f"{minimum}–{maximum}."
        )
        if reset:
            first = max(min(2020, maximum), minimum)
            last = min(first + 4, maximum)
        else:
            first = max(min(self._start.value or minimum, maximum), minimum)
            last = max(min(self._end.value or minimum, maximum), minimum)
        # Years outside the range are refused with a message when the data are
        # requested, rather than replaced by the browser.
        self._start.value, self._end.value = first, last

    def _update_save_to(self, *_events: param.parameterized.Event) -> None:
        # Show the folder fields when saving to a folder.
        self._folder_fields.visible = self._save_to.value == "folder"

    def _update_geometry(self, *_events: param.parameterized.Event) -> None:
        # Show the fields for the kind of area selected.
        self._point_fields.visible = self._geometry.value == "point"
        self._place_fields.visible = self._geometry.value == "place"
        self._box_fields.visible = self._geometry.value == "box"

    @staticmethod
    def _coordinate_value(field: pn.widgets.FloatInput) -> float:
        # Return a coordinate entered, or explain why it is invalid.
        value = field.value
        bound = 90 if "latitude" in field.label.lower() else 180
        if value is None or not isfinite(value) or not -bound <= value <= bound:
            raise ValueError(
                f"Enter {field.label.lower()} in the range {-bound} to {bound}."
            )
        return value

    def _request(self) -> _SubsetRequest:
        # Return the request entered, or explain why it is incomplete or invalid.
        source = self._sources[self._source.value]
        start, end = self._start.value, self._end.value
        scenarios = self._scenarios.value
        models = self._models.value
        realizations = self._realizations.value
        if not scenarios or not models or not realizations:
            raise ValueError(
                "Select at least one scenario, climate model and realization."
            )
        minimum, maximum = source.year_limits(scenarios, realizations)
        if minimum > maximum:
            raise ValueError(_NO_COMMON_YEARS)
        if start is None or end is None or not minimum <= start <= end <= maximum:
            raise ValueError(f"Select years in order from {minimum} to {maximum}.")
        subset: SubsetPartial = {
            "years": list(range(start, end + 1)),
            "scenarios": scenarios.copy(),
            "models": models.copy(),
            "realizations": realizations.copy(),
        }
        place = None
        if self._geometry.value == "box":
            west, east = (
                self._coordinate_value(field) for field in (self._west, self._east)
            )
            south, north = (
                self._coordinate_value(field) for field in (self._south, self._north)
            )
            if south >= north:
                raise ValueError("Set south below north for a bounding box.")
            if west == east:
                raise ValueError(
                    "Set different west and east longitudes for a bounding box."
                )
            # A west longitude above the east one crosses the antimeridian.
            if east - west < 360:
                subset["lon_range"] = (west, east)
            if north - south < 180:
                subset["lat_range"] = (south, north)
        else:
            if self._geometry.value == "point":
                # Validate in the order the fields are shown. The point is named by
                # its coordinates, which name the files saved for it.
                latitude = self._coordinate_value(self._latitude)
                longitude = self._coordinate_value(self._longitude)
                subset["locations"] = [name_point(latitude, longitude)]
                subset["lats"], subset["lons"] = [latitude], [longitude]
            else:
                place = (self._place.value or "").strip()
                if not place:
                    raise ValueError("Enter a place name.")
                # Name the location after the place, as climepi's sel_geo would.
                subset["locations"] = [place]
        # The folder is checked in the background, as slow drives would otherwise hold
        # up every session.
        saving_to_folder = self._allow_folders and self._save_to.value == "folder"
        folder = self._folder.path() if saving_to_folder else None
        return _SubsetRequest(source, self._frequency.value, subset, place, folder)

    def _set_status(self, message: str, kind: str) -> None:
        # Show a message in the dialog, in a tone given by its kind.
        self._status.param.update(value=message, tone=kind)

    def _set_working(self, working: bool) -> None:
        # Lock the controls while retrieving, and show the progress and Cancel.
        self._working = working
        for widget in (*self._inputs, self._prepare, self._use):
            widget.disabled = working
        self._continue.visible = False
        self._cancel.param.update(visible=working, disabled=False)
        self._progress_bar.param.update(visible=working, value=-1)

    def _retire_result(self, _event: param.parameterized.Event | None = None) -> None:
        # Stop offering retrieved data once the selection changes. A field changes
        # when it loses focus, as the next click starts, so the footer keeps its
        # widgets and its height, which would otherwise move the button clicked.
        # _retrieve clears it after the click.
        if self._result is not None:
            self._result.retire()
            self._result = None
            self._use.disabled = self._export_button.disabled = True
            if self._export is not None:
                self._export.withdraw()

    def _clear_result(self) -> None:
        # Stop offering retrieved data, and clear a message about the previous
        # selection.
        self._retire_result()
        self._actions.visible = self._export_button.visible = False
        if self._export is not None:
            self._export.hide()
        self._status.param.update(value="", tone="neutral")

    async def _retrieve(self, _event: param.parameterized.Event | None = None) -> None:
        # Retrieve the data requested in a worker thread, showing its progress.
        if self._working or self._closed or self._exporting or self._opening:
            return
        self._clear_result()
        try:
            request = self._request()
        except ValueError as exc:
            self._set_status(str(exc), "warning")
            return
        self._set_working(True)
        limits = self._limits
        progress = self._progress = _RetrievalProgress(
            inf if limits is None else limits.seconds
        )
        work = asyncio.ensure_future(
            asyncio.to_thread(
                _prepare_download,
                request,
                progress,
                self._root,
                limits,
                tuple(self._retrieved),
            )
        )
        try:
            while not work.done():
                self._show_progress(progress)
                await asyncio.wait({work}, timeout=_PROGRESS_INTERVAL)
            result = work.result()
            if self._closed:
                result.retire()
                return
            self._result = result
            self._retrieved.append(result)
            if result.directory is not None:
                # Offer to keep data that are kept only for the session.
                self._export_button.param.update(
                    visible=self._export is not None, disabled=False
                )
                notes = ["Climate data ready."]
            elif result.already_saved:
                notes = [
                    "Opened the climate data already saved in "
                    f"{result.source.save_dir}."
                ]
            else:
                notes = [f"Climate data saved to {result.source.save_dir}."]
            if result.address:
                notes.append(f"Location found: {result.address}.")
            if result.large:
                notes.append("Plots of data this large may be slow.")
            # Show the name, which includes the place typed, as text.
            self._filename.object = html.escape(result.name)
            self._actions.visible = True
            self._set_status(" ".join(notes), "success")
        except _RetrievalCanceled:
            if not self._closed:
                self._set_status("Retrieval canceled.", "neutral")
        except _SubsetUnavailable as exc:
            if not self._closed:
                self._set_status(str(exc), "warning")
        except SubsetPendingError as exc:
            if not self._closed:
                self._set_status(
                    "The source is still preparing these data. Select Retrieve data "
                    "again once it has finished. Check progress at:\n"
                    + "\n".join(exc.job_urls),
                    "warning",
                )
        except OSError as exc:
            # E.g. a full disk or a lost connection.
            _LOG.exception("Climate subset retrieval failed")
            if not self._closed:
                self._set_status(
                    f"The data could not be retrieved or saved: {exc}", "danger"
                )
        except Exception:
            _LOG.exception("Climate subset retrieval failed")
            if not self._closed:
                self._set_status(
                    "Climate retrieval failed. Check the source and selection, "
                    "then try again.",
                    "danger",
                )
        finally:
            self._progress = None
            if not self._closed:
                self._set_working(False)

    def _show_progress(self, progress: _RetrievalProgress) -> None:
        # Show the current step of a retrieval, with the time elapsed and a bar, or a
        # question the retrieval is waiting on.
        question = progress.question
        self._continue.visible = question is not None
        self._progress_bar.visible = question is None
        if question is not None:
            self._set_status(question, "warning")
            return
        message, fraction = progress.summary()
        self._set_status(message, "info")
        # Animate the bar until some progress is measured.
        self._progress_bar.value = round(100 * fraction) if fraction else -1

    def _continue_retrieval(
        self, _event: param.parameterized.Event | None = None
    ) -> None:
        # Let a retrieval waiting for the user continue.
        if self._progress is not None:
            self._progress.agree()
            self._show_progress(self._progress)

    def _cancel_retrieval(
        self, _event: param.parameterized.Event | None = None
    ) -> None:
        # Stop the retrieval at its next step, keeping the controls locked until then.
        if self._progress is not None:
            self._progress.cancel()
            self._cancel.disabled = True
            self._show_progress(self._progress)

    def _use_result(self, _event: param.parameterized.Event | None = None) -> None:
        # Start opening the retrieved data in the app, keeping the selection (and so the
        # files) meanwhile, and explain if they cannot be used.
        result = self._result
        if (
            result is None
            or self._working
            or self._closed
            or self._exporting
            or self._opening
        ):
            return
        self._set_opening(True)
        self._set_status("Opening the data...", "info")
        try:
            self._on_open(result, self._opened)
        except ValueError as exc:
            # A busy session, or data the app cannot plot; the message says which.
            self._opened(exc)
        except Exception:
            _LOG.exception("Could not load retrieved climate data into the app")
            self._set_opening(False)
            self._set_status("Could not load these data into the app.", "danger")

    def _opened(self, error: Exception | None) -> None:
        # Close the dialog once the app uses the data, or explain why it cannot.
        self._set_opening(False)
        if error is not None:
            self._set_status(f"Could not use these data in the app: {error}", "warning")
            return
        self._set_status("", "neutral")
        self.modal.hide()

    def _set_opening(self, opening: bool) -> None:
        # Keep the selection while the data are opened in the app.
        self._opening = opening
        self._lock(opening)
        self._export_button.disabled = opening

    @property
    def _exporting(self) -> bool:
        # Whether retrieved data are being moved to a folder.
        return self._export is not None and self._export.exporting

    def _show_export(self, _event: param.parameterized.Event | None = None) -> None:
        # Show the form exporting the retrieved data.
        if self._result is not None and self._export is not None:
            self._export_button.visible = False
            self._export.show(self._result)

    def _lock_result(self, event: param.parameterized.Event) -> None:
        # Keep the selection, and the files, while the files are moved.
        self._lock(event.new)

    def _lock(self, locked: bool) -> None:
        # Lock or unlock the selection, and the buttons acting on it.
        for widget in (*self._inputs, self._prepare, self._use):
            widget.disabled = locked

    def discard(self, files: RetrievedData) -> None:
        """
        Stop offering retrieved data that have been removed from the app.

        Files in a temporary folder are removed once the datasets using them are closed.

        Parameters
        ----------
        files : RetrievedData
            The files of the data removed.
        """
        # Files other than those offered have already been retired.
        if files is self._result:
            self._clear_result()

    def close(self) -> None:
        """Stop any retrieval, and release the session's files once unused."""
        self._closed = True
        if self._progress is not None:
            self._progress.cancel()
        if self._result is not None:
            self._result.retire()
            self._result = None
