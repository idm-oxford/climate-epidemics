"""Climate data retrieval for local app sessions."""

import asyncio
import logging
import os
import shutil
import time
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Any, Callable, Literal, NamedTuple, cast

import panel as pn
import xarray as xr
from geopy.exc import GeopyError

from climepi.app._components import (
    CONTROL_HELP,
    format_latitude,
    format_longitude,
    format_point,
    LOCKED_FIELD_CSS,
    MODAL_CSS,
    PlaceFinder,
    StatusMessage,
    find_place,
)
from climepi.app._downloads import ARCHIVE_NAME, RetrievedData
from climepi.app._local_files import choose_paths
from climepi.app._notebook import ClimateSource, RetrievedSource
from climepi.climdata import _base
from climepi.climdata._data_getter_class import ClimateDataGetter, SubsetPartial
from climepi.climdata._isimip import SubsetPendingError

_LOG = logging.getLogger(__name__)
# Plots of larger data may be slow, and retrieving larger subsets from sources opened
# remotely waits for the user to confirm it.
_LARGE_SUBSET_BYTES = 2 * 1024**3
# Seconds between updates of a retrieval's progress in the dialog.
_PROGRESS_INTERVAL = 0.5
_NO_COMMON_YEARS = (
    "The selected scenarios have no years in common. Retrieve them separately."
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
_REALIZATION_CHOICES_CSS = """
.bk-input-group.bk-inline {
    flex-wrap: wrap;
    gap: 0.25rem 0.5rem;
    height: auto;
}
.bk-input-group.bk-inline > * {
    min-width: 2.4rem;
}
.bk-input-group.bk-inline > *:not(:first-child) { margin-left: 0; }
"""
_DOWNLOAD_LINK_CSS = """
a {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.375rem 0.75rem;
    border: 1px solid var(--design-primary-color, #1759a6);
    border-radius: 0.375rem;
    color: var(--design-primary-color, #1759a6);
    font-size: 0.875rem;
    text-decoration: none;
}
a:hover { background: var(--design-primary-color, #1759a6); color: #fff; }
a:focus-visible { outline: 2px solid var(--design-primary-color, #1759a6); }
"""
_DOWNLOAD_ICON = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2 -2v-2"/><path d="M7 11l5 5l5 -5"/>'
    '<path d="M12 4l0 12"/></svg>'
)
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
        "https://rda.ucar.edu/datasets/d651064/",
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


def _source_details(source: type[ClimateDataGetter]) -> _SourceDetails:
    # Get how a data source is presented, defaulting to its identifier.
    return _SOURCE_DETAILS.get(
        source.data_source, _SourceDetails(source.data_source.upper())
    )


def _source_information(source: type[ClimateDataGetter]) -> str:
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


def _choice_group(
    widget: pn.widgets.CheckBoxGroup, noun: str, *, wide: bool = False
) -> pn.Column:
    # Frame a group of checkboxes, with a button selecting or clearing them all.
    toggle = pn.widgets.Button(
        variant="outline", color="primary", margin=0, height=28, width=172
    )

    def update_toggle(*_events) -> None:
        selected_all = len(widget.value) == len(widget.options)
        toggle.label = f"Clear all {noun}" if selected_all else f"Select all {noun}"
        toggle.visible = len(widget.options) > 1
        toggle.disabled = widget.disabled

    def toggle_selection(_event) -> None:
        widget.value = (
            [] if len(widget.value) == len(widget.options) else list(widget.options)
        )

    update_toggle()
    widget.param.watch(update_toggle, ["options", "value", "disabled"])
    toggle.on_click(toggle_selection)
    return pn.Column(
        pn.Row(
            pn.pane.Markdown(
                f"**{widget.label}**", margin=(0, 6), stylesheets=["p { margin: 0; }"]
            ),
            pn.HSpacer(),
            toggle,
            margin=(0, 0, 4, 0),
            align="center",
            sizing_mode="stretch_width",
        ),
        pn.Column(
            widget,
            margin=0,
            sizing_mode="stretch_width",
            # Panel's max_height resolves against an auto-height parent and is
            # ignored, so set the scroll limit directly.
            styles={"max-height": "8.5rem", "overflow-y": "auto"},
        ),
        margin=(6, 0),
        sizing_mode="stretch_width",
        styles={
            "border": "1px solid var(--climepi-line)",
            "border-radius": "8px",
            "padding": "8px",
            **({"flex": "1 1 100%"} if wide else _FIELD),
        },
    )


@dataclass(frozen=True)
class _SubsetRequest:
    source: type[ClimateDataGetter]
    frequency: Literal["daily", "monthly", "yearly"]
    subset: SubsetPartial
    place: str | None = None
    # Folder to save the data in, or None to keep them for the session only.
    folder: Path | None = None

    @property
    def area(self) -> str:
        """Describe the place, point or box requested."""
        subset = self.subset
        if self.place:
            return self.place
        lats, lons = subset.get("lats"), subset.get("lons")
        if lats and lons and lats[0] is not None and lons[0] is not None:
            return format_point(lats[0], lons[0])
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
    """A valid request that cannot be fulfilled with the selected data."""


class _RetrievalCancelled(Exception):
    """A retrieval stopped because it was cancelled."""


class _RetrievalProgress:
    """The current step of a retrieval, shared by its thread and the dialog."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._step: tuple[str, float | None] = ("Starting the retrieval...", None)
        self._cancelled = False
        self._start = time.monotonic()
        # A question waiting for the user to continue, and the event answering it.
        self._question: str | None = None
        self._answered = Event()

    def report(self, message: str, fraction: float | None = None) -> None:
        """Record the current step, or stop the retrieval if it has been cancelled."""
        with self._lock:
            if self._cancelled:
                raise _RetrievalCancelled
            self._step = (message, fraction)

    def confirm(self, question: str) -> None:
        """Wait for the user to continue, or stop the retrieval if it is cancelled."""
        with self._lock:
            if self._cancelled:
                raise _RetrievalCancelled
            self._question = question
            self._answered.clear()
        self._answered.wait()
        with self._lock:
            if self._cancelled:
                raise _RetrievalCancelled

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
            self._cancelled = True
            self._question = None
        self._answered.set()

    def summary(self) -> tuple[str, float | None]:
        """Return the current step with the time elapsed, and the fraction done."""
        with self._lock:
            message, fraction = self._step
            if self._cancelled:
                message, fraction = "Cancelling after the current step...", None
        minutes, seconds = divmod(int(time.monotonic() - self._start), 60)
        return f"{message} ({minutes}:{seconds:02d})", fraction


def _prepare_download(
    request: _SubsetRequest, progress: _RetrievalProgress
) -> RetrievedData:
    # Retrieve a subset and save it as climdata.get_climate_data does, in one NetCDF
    # file per scenario, model, realization and location, reporting progress. Runs in a
    # worker thread.
    subset = request.subset.copy()
    if request.place:
        # Name the location after the place, as climepi's sel_geo would.
        subset["locations"] = [request.place]
    data_source = cast(_base.ClimateDataSource, request.source.data_source)
    # Check the folder before contacting any server. The file names do not depend on
    # the coordinates found for a place.
    saved = request.folder is not None and _check_folder(
        request.folder,
        _base.get_climate_data_file_names(data_source, request.frequency, subset),
        progress,
    )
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
        getter = _base._get_data_getter(
            data_source,
            frequency=request.frequency,
            subset=subset,
            save_dir=save_dir,
            max_subset_wait_time=120,
            progress=progress.report,
        )
        if saved:
            progress.report("Opening the data already saved in the folder...")
        elif getter.remote_open_possible:
            with getter.get_data(download=False) as data:
                _check_not_empty(data)
                _check_size(data.nbytes, save_dir, place, progress)
                # Save the data opened remotely straight to the save directory, which
                # is when they are downloaded. get_data would first copy them to a
                # temporary directory on the system drive.
                getter._save_processed_data()
        with getter.get_data() as data:
            _check_not_empty(data)
            large = data.nbytes > _LARGE_SUBSET_BYTES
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
        [save_dir / file_name for file_name in getter.file_names],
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
    # saving them alongside other files, ignoring hidden ones.
    if all((folder / file_name).exists() for file_name in file_names):
        return True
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
    return f"{size / 1024**3:.1f} GB"


def _check_size(
    size: int, folder: Path, place: str, progress: _RetrievalProgress
) -> None:
    # Refuse data that would not fit in the folder, and ask before saving large data.
    free = shutil.disk_usage(folder).free
    if size > free:
        raise _SubsetUnavailable(
            f"This selection is about {_size_text(size)}, more than the "
            f"{_size_text(free)} free {place}. Choose fewer years or realizations, "
            "or a smaller area."
        )
    if size > _LARGE_SUBSET_BYTES:
        progress.confirm(
            f"This selection is about {_size_text(size)}, so retrieving it, saving it "
            "and plotting it in the app may be slow. Continue?"
        )


class ClimateDownload:
    """Build the local app's climate data retrieval dialog."""

    def __init__(
        self,
        on_loaded: Callable[[xr.Dataset, str, ClimateSource], None],
        *,
        allow_folders: bool = False,
    ) -> None:
        self._on_loaded = on_loaded
        self._sources = _base._data_getter_classes()
        self._result: RetrievedData | None = None
        self._progress: _RetrievalProgress | None = None
        self._working = False
        self._closed = False
        self._source = pn.widgets.Select(
            label="Data source",
            options={
                _source_details(getter).name: key
                for key, getter in self._sources.items()
            },
        )
        self._frequency = pn.widgets.Select(
            label="Time resolution", options=_FREQUENCIES, value="monthly"
        )
        self._scenarios = pn.widgets.CheckBoxGroup(label="Scenarios")
        self._models = pn.widgets.CheckBoxGroup(label="Climate models")
        self._realizations = pn.widgets.CheckBoxGroup(
            label="Realizations", inline=True, stylesheets=[_REALIZATION_CHOICES_CSS]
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
        # Only users of their own computer may save to its folders.
        self._save_to = pn.widgets.Select(
            label="Save to",
            options=_SAVE_PLACES,
            visible=allow_folders,
            sizing_mode="stretch_width",
        )
        self._folder = pn.widgets.TextInput(
            label="Folder",
            placeholder="Path of a folder on this computer",
            margin=(5, 8, 5, 10),
            sizing_mode="stretch_width",
        )
        self._choose_folder = pn.widgets.Button(
            label="Choose folder",
            icon="folder",
            color="primary",
            variant="outline",
            align="end",
            on_click=self._choose_save_folder,
        )
        self._folder_fields = pn.Column(
            pn.Row(
                self._folder,
                self._choose_folder,
                margin=0,
                sizing_mode="stretch_width",
            ),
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
                "Place search uses [OpenStreetMap](https://www.openstreetmap.org/copyright).",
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
        # A link to DownloadHandler streams the files, where Panel's FileDownload
        # would send them through the session's websocket and keep them in memory.
        self._download = pn.pane.HTML(
            "", margin=(5, 5), visible=False, stylesheets=[_DOWNLOAD_LINK_CSS]
        )
        self._use = pn.widgets.Button(
            label="Use dataset in app",
            color="primary",
            variant="outline",
            on_click=self._use_result,
        )
        self._actions = pn.Column(
            self._filename,
            pn.FlexBox(self._download, self._use, gap="0.75rem"),
            visible=False,
            sizing_mode="stretch_width",
        )
        content = pn.Column(
            pn.pane.Markdown("## Retrieve online data"),
            pn.pane.Markdown(
                "Select a period and an area to retrieve. The data are saved as one "
                "NetCDF file per scenario, model and realization, as "
                "`climepi.climdata.get_climate_data` saves them, so that the notebook "
                "downloaded from the app can open them without retrieving them again."
            ),
            _row(self._source, self._frequency),
            self._source_info,
            pn.FlexBox(
                _choice_group(self._scenarios, "scenarios"),
                _choice_group(self._models, "models"),
                _choice_group(self._realizations, "realizations", wide=True),
                gap="0 0.75rem",
                sizing_mode="stretch_width",
            ),
            _row(self._start, self._end),
            self._years_hint,
            self._geometry,
            self._point_fields,
            self._place_fields,
            self._box_fields,
            self._save_to,
            self._folder_fields,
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
            if not isinstance(widget, PlaceFinder):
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
            widget.param.watch(self._clear_result, "value")

    @staticmethod
    def _coordinate(label: str, bound: float) -> pn.widgets.FloatInput:
        # A field for a longitude or latitude. The bound is checked with a message
        # when the data are requested, rather than by the browser, which would
        # replace a value outside it silently.
        return pn.widgets.FloatInput(label=label, value=None, step=0.25, width=175)

    def _update_source(self, *_events) -> None:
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

    def _update_years(self, *_events, reset: bool = False) -> None:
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

    def _update_save_to(self, *_events) -> None:
        # Show the folder fields when saving to a folder.
        self._folder_fields.visible = self._save_to.value == "folder"

    async def _choose_save_folder(self, _event=None) -> None:
        # Fill in a folder chosen in the system's dialog, showing one dialog at a time.
        self._choose_folder.disabled = True
        try:
            folders = await asyncio.to_thread(choose_paths, True)
        except OSError:
            self._set_status(
                "The app could not show a folder dialog on this computer. Enter a "
                "path instead.",
                "warning",
            )
            return
        finally:
            self._choose_folder.disabled = self._working
        if folders:
            self._folder.value = str(folders[0])

    def _update_geometry(self, *_events) -> None:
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
            subset["locations"] = ["Point"]
            if self._geometry.value == "point":
                # Validate in the order the fields are shown.
                subset["lats"] = [self._coordinate_value(self._latitude)]
                subset["lons"] = [self._coordinate_value(self._longitude)]
            else:
                place = (self._place.value or "").strip()
                if not place:
                    raise ValueError("Enter a place name.")
        folder = None
        if self._save_to.value == "folder":
            text = (self._folder.value or "").strip().strip("\"'")
            if not text:
                raise ValueError("Enter or choose a folder to save the data in.")
            folder = Path(text).expanduser().absolute()
            if not folder.is_dir():
                raise ValueError(f"There is no folder at {folder}.")
            if not os.access(folder, os.W_OK):
                raise ValueError(f"The app cannot save files in {folder}.")
        return _SubsetRequest(source, self._frequency.value, subset, place, folder)

    def _set_status(self, message: str, kind: str) -> None:
        # Show a message in the dialog, in a tone given by its kind.
        self._status.param.update(value=message, tone=kind)

    def _set_working(self, working: bool) -> None:
        # Lock the controls while retrieving, and show the progress and Cancel.
        self._working = working
        for widget in (*self._inputs, self._prepare, self._use, self._choose_folder):
            widget.disabled = working
        self._continue.visible = False
        self._cancel.param.update(visible=working, disabled=False)
        self._progress_bar.param.update(visible=working, value=-1)

    def _clear_result(self, _event=None) -> None:
        # Stop offering retrieved data once the selection changes, and clear a
        # message about the previous selection.
        if self._result is not None:
            self._result.retire()
            self._result = None
            self._download.object = ""
            self._actions.visible = False
            self._download.visible = False
        if not self._working:
            self._status.param.update(value="", tone="neutral")

    async def _retrieve(self, _event=None) -> None:
        # Retrieve the data requested in a worker thread, showing its progress.
        if self._working or self._closed:
            return
        try:
            request = self._request()
        except ValueError as exc:
            self._set_status(str(exc), "warning")
            return
        self._clear_result()
        self._set_working(True)
        progress = self._progress = _RetrievalProgress()
        work = asyncio.ensure_future(
            asyncio.to_thread(_prepare_download, request, progress)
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
            if result.directory is not None:
                # Offer a copy of data kept only for the session.
                # Link from the server root, wherever the page is.
                self._download.object = (
                    f'<a href="{pn.state.base_url}{result.url}" '
                    f'download="{ARCHIVE_NAME}">{_DOWNLOAD_ICON}Download data (ZIP)</a>'
                )
                self._download.visible = True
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
            self._filename.object = result.name
            self._actions.visible = True
            self._set_status(" ".join(notes), "success")
        except _RetrievalCancelled:
            if not self._closed:
                self._set_status("Retrieval cancelled.", "neutral")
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

    def _continue_retrieval(self, _event=None) -> None:
        # Let a retrieval waiting for the user continue.
        if self._progress is not None:
            self._progress.agree()
            self._show_progress(self._progress)

    def _cancel_retrieval(self, _event=None) -> None:
        # Stop the retrieval at its next step, keeping the controls locked until then.
        if self._progress is not None:
            self._progress.cancel()
            self._cancel.disabled = True
            self._show_progress(self._progress)

    def _use_result(self, _event=None) -> None:
        # Use the retrieved data in the app, explaining if they cannot be used.
        if self._result is None or self._working or self._closed:
            return
        dataset = None
        try:
            dataset = self._result.open_dataset()
            self._on_loaded(dataset, self._result.name, self._result.source)
        except ValueError as exc:
            # A busy session, or data the app cannot plot; the message says which.
            if dataset is not None:
                dataset.close()
            self._set_status(f"Could not use these data in the app: {exc}", "warning")
        except Exception:
            if dataset is not None:
                dataset.close()
            _LOG.exception("Could not load retrieved climate data into the app")
            self._set_status("Could not load these data into the app.", "danger")
        else:
            self.modal.hide()

    def close(self) -> None:
        """Stop any retrieval, and release the session's download once unused."""
        self._closed = True
        if self._progress is not None:
            self._progress.cancel()
        if self._result is not None:
            self._result.retire()
            self._result = None
