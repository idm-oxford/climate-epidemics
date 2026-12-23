"""Reusable widgets and styling for the climepi app."""

import asyncio
import html
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar
from urllib.parse import urlparse

import panel as pn
import param
from geopy import Location
from geopy.exc import (
    GeocoderAuthenticationFailure,
    GeocoderInsufficientPrivileges,
    GeopyError,
)
from panel.custom import JSComponent
from panel.io.resources import component_resource_path
from panel.widgets.base import CompositeWidget

from climepi._core import _IncompletePeriodsError
from climepi._geocoding import PlaceSearchTurnedOff, geocode

_LOGGER = logging.getLogger(__name__)
# DragSelect, shipped with the app so that pages load no code from elsewhere (see
# _vendor/dragselect/README.md), as a path relative to this module.
_DRAG_SELECT = "_vendor/dragselect/ds.esm.min.js"
# Credit shown wherever places found by name are, as OpenStreetMap's license requires.
OPENSTREETMAP_CREDIT = (
    '<a href="https://www.openstreetmap.org/copyright" target="_blank" '
    'rel="noopener">© OpenStreetMap contributors</a>'
)
# Coordinates entered in place of a place name, as latitude and longitude.
_COORDINATES = re.compile(r"([+-]?\d+(?:\.\d*)?)\s*,\s*([+-]?\d+(?:\.\d*)?)")
# Lists in messages name this many items.
_MAX_LISTED = 5

HEADING_CSS = """
    h2 {
        color: var(--climepi-ink, #102e55);
        font-size: 1.05rem;
        font-weight: 650;
        line-height: 1.35;
        margin: 0;
    }
"""

CARD_STYLES = {
    "background": "#fff",
    "border": "1px solid var(--climepi-line, #cadcf4)",
    "border-radius": "12px",
    "box-sizing": "border-box",
    "padding": "18px",
    "min-width": "0",
}

CONTROL_HELP = {
    "color": "var(--climepi-muted, #3e5f8b)",
    "font-size": ".83rem",
    "line-height": "1.5",
    "overflow-wrap": "anywhere",
}
LINK_CSS = """
    a {
        color: var(--climepi-accent, #1759a6);
        font-weight: 600;
    }
"""

# The summary of the climate data loaded, a list of terms and descriptions.
SUMMARY_CSS = """
    dl { margin: 0; }
    dt { font-weight: 600; }
    dd { margin: 0 0 4px; }
"""

# Fields locked while an operation runs are grayed out, rather than shown in the theme
# color.
LOCKED_FIELD_CSS = """
.bk-input:disabled {
    background-color: #eef2f7;
    color: #6b7a90;
    border-color: #d5dde8;
    opacity: 1;
}
"""

# Dialogs opened from the sidebar.
MODAL_CSS = """
.dialog-overlay { background: rgb(10 36 75 / 62%); }
.dialog-content {
    width: min(42rem, calc(100vw - 1.5rem));
    max-height: calc(100dvh - 1.5rem);
    padding: 1rem clamp(0.5rem, 3vw, 1.5rem);
    border-radius: 12px;
    color: var(--climepi-ink, #102e55);
    box-shadow: 0 12px 48px rgb(10 36 75 / 35%);
}
"""

_URL = re.compile(r"https?://[^\s<>]+")


def linkify(text: str) -> str:
    """Escape text and replace bare URLs with short links."""

    def link(match: re.Match[str]) -> str:
        url, trailing = match.group(), ""
        # Leave sentence punctuation and an enclosing bracket outside the link, but
        # keep balanced brackets such as those in some DOIs.
        while url[-1] in ".,;:" or (url[-1] == ")" and url.count(")") > url.count("(")):
            url, trailing = url[:-1], url[-1] + trailing
        host = urlparse(url).netloc.removeprefix("www.")
        label = "DOI" if host == "doi.org" else host
        return f'<a href="{url}" target="_blank" rel="noopener">{label}</a>{trailing}'

    return _URL.sub(link, html.escape(text, quote=False))


def example_label(examples: Mapping[str, Mapping[str, Any]], example_id: str) -> str:
    """Name an example (e.g. in ``climdata.EXAMPLES``), or give its ID if unnamed."""
    return str(examples.get(example_id, {}).get("name", example_id))


def status_tone(message: str) -> str:
    """Classify an operation status message for coloring."""
    text = message.strip().lower()
    # Check outcomes first, since a success message can name a dataset whose name
    # contains, e.g., "error".
    if text.startswith(
        ("data loaded", "data removed", "model run complete", "plot generated")
    ):
        return "success"
    if any(word in text for word in ("failed", "error", "need to")):
        return "danger"
    if text.endswith(("...", "…")):
        return "info"
    return "neutral"


_SOURCE_DIVIDER_CSS = """
    .source-divider {
        display: flex;
        align-items: center;
        gap: 9px;
        color: var(--climepi-muted);
        font-size: .82rem;
    }
    .source-divider::before, .source-divider::after {
        content: "";
        flex: 1;
        border-top: 1px solid var(--climepi-line);
    }
"""


def source_divider() -> pn.pane.HTML:
    """Separate two ways to load climate data."""
    return pn.pane.HTML(
        '<div class="source-divider">or</div>',
        margin=(6, 0),
        sizing_mode="stretch_width",
        stylesheets=[_SOURCE_DIVIDER_CSS],
    )


class StatusMessage(pn.custom.JSComponent):
    """
    Present operation feedback in a persistent screen-reader live region.

    Without an explicit ``tone``, the tone follows the message text.
    """

    value = param.String(default="", allow_refs=True)
    tone = param.ObjectSelector(
        default="neutral", objects=["neutral", "info", "success", "warning", "danger"]
    )

    _esm = """
    // Bare URLs become links, without trailing sentence punctuation.
    const URL_PATTERN = /https?:\\/\\/[^\\s<>]*[^\\s<>.,;:!?)]/g;

    export function render({model}) {
        const status = document.createElement('div');
        status.className = 'operation-status';
        status.setAttribute('role', 'status');
        status.setAttribute('aria-live', 'polite');
        status.setAttribute('aria-atomic', 'true');
        const update = () => {
            const text = model.value;
            const parts = [];
            let end = 0;
            for (const match of text.matchAll(URL_PATTERN)) {
                const link = document.createElement('a');
                link.href = match[0];
                link.target = '_blank';
                link.rel = 'noopener';
                link.textContent = match[0].replace(/^https?:\\/\\//, '');
                parts.push(text.slice(end, match.index), link);
                end = match.index + match[0].length;
            }
            parts.push(text.slice(end));
            // Empty text would keep the :empty rule from hiding the region.
            status.replaceChildren(...parts.filter((part) => part !== ''));
            status.dataset.tone = model.tone;
        };
        update();
        model.on(['value', 'tone'], update);
        return status;
    }
    """
    _stylesheets = [
        """
        .operation-status {
            color: var(--climepi-muted, #3e5f8b);
            font-size: .82rem;
            line-height: 1.45;
            overflow-wrap: anywhere;
            white-space: pre-wrap;
        }
        .operation-status:empty { display: none; }
        .operation-status a { color: inherit; font-weight: 600; }
        .operation-status:not([data-tone="neutral"]) {
            border-left: 3px solid;
            border-radius: 6px;
            padding: 6px 10px;
        }
        .operation-status[data-tone="info"] {
            background: #eef4fd;
            border-color: #1759a6;
            color: #1d4f8f;
        }
        .operation-status[data-tone="info"]::before {
            content: "";
            display: inline-block;
            width: .7em;
            height: .7em;
            margin-right: .5em;
            vertical-align: -.05em;
            border: 2px solid currentColor;
            border-right-color: transparent;
            border-radius: 50%;
            animation: climepi-spin .8s linear infinite;
        }
        .operation-status[data-tone="success"] {
            background: #e7f4eb;
            border-color: #2e7d46;
            color: #1e5631;
        }
        .operation-status[data-tone="warning"] {
            background: #fff4d6;
            border-color: #c48a00;
            color: #6b4a00;
        }
        .operation-status[data-tone="danger"] {
            background: #fdecea;
            border-color: #c0392b;
            color: #8a1c13;
        }
        @keyframes climepi-spin { to { transform: rotate(360deg); } }
        @media (prefers-reduced-motion: reduce) {
            .operation-status[data-tone="info"]::before { animation: none; }
        }
        """
    ]

    def __init__(self, **params: Any) -> None:
        infer_tone = "tone" not in params
        super().__init__(**params)
        if infer_tone:
            self._infer_tone()
            self.param.watch(self._infer_tone, "value")

    def _infer_tone(self, *_events: Any) -> None:
        # Color the message by the outcome its text describes.
        self.tone = status_tone(self.value)


def parameter_controls(owner: param.Parameterized, widgets: dict[str, Any]) -> pn.Param:
    """Lay out the specified widgets at the full available width."""
    return pn.Param(
        owner,
        widgets={
            name: {"sizing_mode": "stretch_width", "margin": (6, 0), **spec}
            if isinstance(spec, dict)
            else spec
            for name, spec in widgets.items()
        },
        parameters=list(widgets),
        show_name=False,
        margin=0,
        sizing_mode="stretch_width",
    )


def control_section(title: str, *controls: Any, **layout: Any) -> pn.Column:
    """Render a labeled group of sidebar controls."""
    defaults = {
        "margin": (0, 0, 14, 0),
        "sizing_mode": "stretch_width",
        "styles": CARD_STYLES,
    }
    return pn.Column(
        pn.pane.HTML(f"<h2>{title}</h2>", margin=0, stylesheets=[HEADING_CSS]),
        *controls,
        **(defaults | layout),
    )


def listed(items: Sequence[str]) -> str:
    """List the first few items, and how many more there are, e.g. "a, b and c"."""
    if len(items) > _MAX_LISTED:
        items = [*items[:_MAX_LISTED], f"{len(items) - _MAX_LISTED} more"]
    return " and ".join([", ".join(items[:-1]), items[-1]] if items[1:] else items)


def incomplete_periods_note(before: Iterable[str], after: Iterable[str]) -> str:
    """
    Say which periods were left out of averages because the data do not cover them.

    Parameters
    ----------
    before : iterable of str
        The periods in the data (e.g. years), as they should be named.
    after : iterable of str
        The periods left after leaving out incomplete ones.

    Returns
    -------
    str
        A note naming the periods left out, or an empty string if there are none.
    """
    left_out = sorted(set(before) - set(after))
    if not left_out:
        return ""
    return f"Left out {listed(left_out)}, which the data do not fully cover."


def explain_incomplete(exc: ValueError) -> ValueError:
    """
    Explain, for app users, that no complete period was left to average over.

    Parameters
    ----------
    exc : ValueError
        The error raised by an average leaving out incomplete periods.

    Returns
    -------
    ValueError
        An error suggesting a finer resolution, or the given error if it has another
        cause.
    """
    if not isinstance(exc, _IncompletePeriodsError):
        return exc
    return ValueError(
        f"The data do not fully cover any {exc.period}. Choose a finer temporal "
        "resolution, or data covering whole years."
    )


class PlaceSearchUnavailable(RuntimeError):
    """Error raised if places cannot be searched for, with a message for app users."""


def find_place(name: str) -> Location:
    """
    Find a place by name, with its address in English, or by its coordinates.

    Parameters
    ----------
    name : str
        The place name, or a latitude and longitude in degrees, e.g. "51.75, -1.26",
        which are read without searching for a place.

    Returns
    -------
    geopy.Location
        The place found. Its address is empty if coordinates are given.

    Raises
    ------
    ValueError
        If no place is found, or the coordinates are out of range.
    PlaceSearchUnavailable
        If the search fails, e.g. because the geocoding service is unavailable.
    """
    coordinates = _COORDINATES.fullmatch(name.strip())
    if coordinates is not None:
        latitude, longitude = map(float, coordinates.groups())
        if abs(latitude) > 90 or abs(longitude) > 180:
            raise ValueError(
                "Enter coordinates as a latitude from -90 to 90, then a longitude from "
                "-180 to 180."
            )
        return Location("", (latitude, longitude), {})
    try:
        return geocode(name, language="en")
    except GeopyError as exc:
        # Some of these errors are also ValueErrors, so handle them first.
        _LOGGER.warning("Place search failed: %s", exc)
        if isinstance(exc, PlaceSearchTurnedOff):
            message = "The place search is turned off. Enter coordinates"
        elif isinstance(
            exc, (GeocoderAuthenticationFailure, GeocoderInsufficientPrivileges)
        ):
            message = (
                "The place search service is refusing requests. Try again in a few "
                "hours, or enter coordinates"
            )
        else:
            message = (
                "The place search is unavailable. Try again later, or enter coordinates"
            )
        raise PlaceSearchUnavailable(f'{message}, e.g. "51.75, -1.26".') from exc
    except ValueError as exc:
        raise ValueError(
            "Place not found. Try a more specific name, or enter coordinates, e.g. "
            '"51.75, -1.26".'
        ) from exc


def format_latitude(latitude: float) -> str:
    """Write a latitude in degrees north or south, e.g. "51.75° N"."""
    return f"{abs(latitude):.2f}° {'N' if latitude >= 0 else 'S'}"


def format_longitude(longitude: float) -> str:
    """Write a longitude in degrees east or west, e.g. "1.26° W"."""
    return f"{abs(longitude):.2f}° {'E' if longitude >= 0 else 'W'}"


def format_point(latitude: float, longitude: float) -> str:
    """Write a point's coordinates, e.g. "51.75° N, 1.26° W"."""
    return f"{format_latitude(latitude)}, {format_longitude(longitude)}"


def name_point(latitude: float, longitude: float) -> str:
    """
    Name a point by its coordinates as entered, e.g. "51.7519° N, 1.2578° W".

    Unlike `format_point`, the coordinates are not rounded, so that different points
    have different names (which name the files of data retrieved for them).
    """
    north_south = "N" if latitude >= 0 else "S"
    east_west = "E" if longitude >= 0 else "W"
    return f"{abs(latitude)}° {north_south}, {abs(longitude)}° {east_west}"


class PlaceFinder(CompositeWidget):
    """
    Enter a place name and look it up, to check which place the name finds.

    Looking up a name shows the address and coordinates found, with a link to a map,
    before the name is used for data. Names are only looked up on request, as
    OpenStreetMap does not allow searching while a name is typed. Coordinates can be
    entered instead of a name (see `find_place`).
    """

    value = param.String(default="", doc="The place name entered.")

    _composite_type = pn.Column

    def __init__(
        self,
        *,
        placeholder: str = "e.g. Oxford, United Kingdom",
        description: str | None = None,
        max_length: int = 160,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        # Whether a search is running.
        self._searching = False
        self._input = pn.widgets.TextInput(
            label=self.label,
            placeholder=placeholder,
            description=description,
            max_length=max_length,
            margin=(0, 8, 0, 0),
            sizing_mode="stretch_width",
            stylesheets=[LOCKED_FIELD_CSS],
        )
        self._input.link(self, value="value", bidirectional=True)
        self._input.param.watch(self._hide_stale_result, "value_input")
        self._input.param.watch(self._find, "enter_pressed")
        self._button = pn.widgets.Button(
            label="Find",
            icon="search",
            color="primary",
            variant="outline",
            align="end",
            margin=0,
            on_click=self._find,
        )
        self._result = pn.pane.HTML(
            "",
            visible=False,
            margin=(4, 0, 0, 0),
            styles=CONTROL_HELP,
            stylesheets=[LINK_CSS],
            sizing_mode="stretch_width",
        )
        self._credit = pn.pane.HTML(
            f"Place search {OPENSTREETMAP_CREDIT}",
            margin=(4, 0, 0, 0),
            styles=CONTROL_HELP,
            stylesheets=[LINK_CSS],
            sizing_mode="stretch_width",
        )
        self._composite[:] = [
            pn.Row(self._input, self._button, margin=0, sizing_mode="stretch_width"),
            self._result,
            self._credit,
        ]

    @param.depends("disabled", watch=True)
    def _update_disabled(self) -> None:
        # Disable the name and the button together, and while a search runs.
        self._input.disabled = self._button.disabled = self.disabled or self._searching

    def _hide_stale_result(self, _event: param.parameterized.Event) -> None:
        # Hide a result once its name is edited, while typing rather than when the
        # edit is committed: that happens on the mousedown of the next click, and
        # moving the layout then would make the click miss.
        self._show("")

    @param.depends("value", watch=True)
    def _clear_result(self) -> None:
        # A result describes the name it was found for.
        self._show("")

    def _show(self, message: str) -> None:
        # Show a message under the name, or nothing if it is empty.
        self._result.object = message
        self._result.visible = bool(message)

    async def _find(self, _event: Any = None) -> None:
        # Look up the entered name and show the place found, unless the name has
        # changed in the meantime. Find and Enter do nothing while a search runs, since
        # searches queue for the geocoder that every session shares.
        if self._searching:
            return
        query = (self._input.value_input or "").strip()
        if not query:
            self._show("Enter a place name to find it.")
            return
        self._searching = self._button.loading = True
        self._update_disabled()
        try:
            point = await asyncio.to_thread(find_place, query)
        except (ValueError, PlaceSearchUnavailable) as exc:
            message = html.escape(str(exc))
        except Exception:
            _LOGGER.exception("Place search failed")
            message = "The place search is unavailable. Try again later."
        else:
            latitude, longitude = point.latitude, point.longitude
            url = (
                f"https://www.openstreetmap.org/?mlat={latitude:.5f}&mlon="
                f"{longitude:.5f}#map=10/{latitude:.5f}/{longitude:.5f}"
            )
            place = format_point(latitude, longitude)
            if point.address:
                place = f"{html.escape(point.address)} ({place})"
            message = (
                f"Found: {place} · "
                f'<a href="{url}" target="_blank" rel="noopener">View on map</a>'
            )
        finally:
            self._searching = self._button.loading = False
            self._update_disabled()
        if (self._input.value_input or "").strip() == query:
            self._show(message)


class LargeFileDownload(pn.widgets.FileDownload):
    """
    Download a file made when the button is clicked, one at a time.

    Clicks are ignored while the file is made, and the file's data are released once
    they are sent to the browser, so that large files do not stay in memory.
    """

    make_file = param.Callable(
        default=None,
        allow_refs=False,
        doc="Async function returning the file's name and the file, as a file-like "
        "object.",
    )

    # The function stays on the server.
    _rename: ClassVar[Mapping[str, str | None]] = {
        **pn.widgets.FileDownload._rename,
        "make_file": None,
    }

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._offer()

    @param.depends("make_file", watch=True)
    def _offer(self) -> None:
        # Download with the current function unless a file is being made. Panel
        # ignores clicks while no callback is set.
        self.callback = None if self.make_file is None or self.loading else self._make

    async def _make(self) -> Any:
        # Make the file with the function set when the download started, and name it
        # as that function does (the function may have been replaced meanwhile).
        # Loading, unlike disabled, does not stop the browser receiving the file, and
        # it ends before Panel sends the file.
        make_file = self.make_file
        assert make_file is not None  # see _offer
        self.param.update(callback=None, loading=True)
        try:
            name, file = await make_file()
            self.filename = name
            return file
        finally:
            self.loading = False
            self._offer()

    async def _async_sync_data(self) -> None:
        # Ignore clicks that Panel queued before the file being made took the callback
        # away (several quick clicks can be queued before the first is handled).
        if self.callback is not None:
            await super()._async_sync_data()

    @param.depends("data", watch=True)
    def _release_data(self) -> None:
        # Drop the data sent on the server's next tick, after the update telling the
        # browser to read them: in the same tick the two updates could be combined,
        # and the browser would get no data.
        doc = pn.state.curdoc
        if self.data and doc is not None and doc.session_context is not None:
            doc.add_next_tick_callback(self._clear_data)

    def _clear_data(self) -> None:
        # Release the data of the last download (Bokeh's model takes no None).
        self.data = ""


class DragCheckboxes(JSComponent):
    """
    Chips that are checked or cleared by clicking them or dragging a rectangle.

    As in a file manager, pressing a chip with a mouse and dragging draws a rectangle
    with the press and the pointer at opposite corners. The chips inside take the
    opposite state of the first chip pressed (or, from a gap, of the first chip
    reached), and chips that leave the rectangle go back to their states from before
    the drag. A click, a tap, or Space or Enter on a focused chip toggles one chip.

    The rectangle is drawn, and the list scrolled when dragging past its edges, by
    DragSelect (https://dragselect.com, GPL-3.0), which is shipped with climepi and
    served by Panel. If it cannot be loaded, clicks still toggle chips one at a time.
    """

    labels = param.List(default=[], doc="The label of each chip.")
    selected = param.List(default=[], doc="The positions of the checked chips.")
    disabled = param.Boolean(default=False, doc="Whether the chips are locked.")
    inline = param.Boolean(
        default=False, doc="Whether to lay the chips out in a grid, not a column."
    )
    drag_select_url = param.String(
        default="", doc="The URL of DragSelect, relative to the page."
    )

    # Panel serves the files listed here for the component, and no others.
    _resources: ClassVar[dict[str, dict[str, str]]] = {
        "js_modules": {"dragselect": _DRAG_SELECT}
    }

    _esm = """
    // DragSelect instances by view, so a view rendered again stops its old one.
    const instances = new WeakMap();

    export function render({ model, el, view }) {
      const list = document.createElement("div");
      list.className = "chips";
      list.setAttribute("role", "group");
      let chips = [];
      let checked = [];
      let drag = null;  // the states before a drag, and the state it gives
      let ds = null;
      let mouse = false;  // whether the last press was with a mouse
      let removed = false;

      const show = () => {
        chips.forEach((chip, index) => {
          chip.classList.toggle("on", checked[index]);
          chip.setAttribute("aria-checked", String(checked[index]));
        });
      };
      const commit = () => {
        const selected = [];
        checked.forEach((on, index) => { if (on) { selected.push(index); } });
        if (selected.join() !== model.selected.join()) { model.selected = selected; }
      };
      const toggle = (index) => {
        checked[index] = !checked[index];
        show();
        commit();
      };
      const update = () => {
        if (drag === null) {
          const selected = new Set(model.selected);
          checked = chips.map((_, index) => selected.has(index));
          show();
        }
        list.classList.toggle("inline", model.inline);
        list.classList.toggle("disabled", model.disabled);
        chips.forEach((chip) => {
          chip.tabIndex = model.disabled ? -1 : 0;
          chip.setAttribute("aria-disabled", String(model.disabled));
        });
      };
      const build = () => {
        drag = null;
        chips = model.labels.map((label, index) => {
          const chip = document.createElement("div");
          chip.className = "chip";
          chip.setAttribute("role", "checkbox");
          chip.textContent = label;
          // Show a cut-off label in full on hover.
          chip.addEventListener("mouseenter", () => {
            chip.title = chip.scrollWidth > chip.clientWidth ? label : "";
          });
          chip.addEventListener("keydown", (event) => {
            if ((event.key === " " || event.key === "Enter") && !model.disabled) {
              event.preventDefault();
              toggle(index);
            }
          });
          // Once loaded, DragSelect handles mouse presses. Other clicks (taps, or
          // from assistive technology) toggle here, unseen by DragSelect.
          chip.addEventListener("click", (event) => {
            event.stopImmediatePropagation();
            if (!model.disabled && !(ds && mouse && event.detail > 0)) {
              toggle(index);
            }
          });
          return chip;
        });
        list.replaceChildren(...chips);
        // Grid columns fit the longest label.
        const longest = Math.max(1, ...model.labels.map((label) => label.length));
        list.style.setProperty("--chars", String(longest));
        if (ds) { ds.setSettings({ selectables: chips }); }
        update();
      };

      // Leave touches to scroll the list, and taps to the click handler.
      list.addEventListener("pointerdown", (event) => {
        mouse = event.pointerType === "mouse";
      }, true);
      list.addEventListener("touchstart", (event) => {
        event.stopImmediatePropagation();
      }, { capture: true, passive: true });
      list.addEventListener("mousedown", (event) => {
        if (!ds || !mouse || event.button !== 0 || model.disabled) {
          event.stopImmediatePropagation();
          return;
        }
        event.preventDefault();  // no text selection while dragging
        // DragSelect only watches the window and the list for moves, so an
        // enclosing scroll (e.g. of a dialog) can leave its record of where the
        // list is out of date.
        ds.Area.reset();
        ds.SelectorArea.updatePos();
      }, true);

      const rectangle = document.createElement("div");
      Object.assign(rectangle.style, {
        position: "absolute",
        display: "none",
        pointerEvents: "none",
        background: "rgb(23 89 166 / 12%)",
        border: "1px solid rgb(23 89 166 / 75%)",
        borderRadius: "3px",
      });
      const stop = () => {
        removed = true;
        if (ds) { ds.stop(); }
      };
      if (view) {
        const stale = instances.get(view);
        if (stale) { stale(); }
        instances.set(view, stop);
      }
      model.on("remove", stop);
      const url = new URL(model.drag_select_url, document.baseURI);
      import(url.href).then(({ default: DragSelect }) => {
        if (removed) { return; }
        ds = new DragSelect({
          area: list,
          selectables: chips,
          selector: rectangle,
          customStyles: true,
          draggability: false,
          keyboardDrag: false,
          multiSelectKeys: [],
          useLayers: false,
          overflowTolerance: { x: 0, y: 6 },
        });
        // Give the chips in the rectangle the state set by the first, and the
        // others their states from before the drag. DragSelect's own selection
        // is kept empty.
        ds.Selection.filterSelected = ({ select }) => {
          if (drag === null) { drag = { before: [...checked], target: null }; }
          const inside = new Set();
          chips.forEach((chip, index) => {
            if (select.has(chip)) { inside.add(index); }
          });
          if (drag.target === null && inside.size) {
            drag.target = !drag.before[Math.min(...inside)];
          }
          checked = drag.before.map(
            (on, index) => (inside.has(index) ? drag.target : on)
          );
          show();
          return { select: new Map(), unselect: new Map() };
        };
        ds.subscribe("DS:end", () => {
          if (drag !== null) {
            drag = null;
            commit();
          }
        });
      }).catch((error) => {
        console.warn(`Rectangle selection is unavailable: ${error}`);
      });

      model.on("labels", build);
      model.on(["selected", "disabled", "inline"], update);
      build();
      el.append(list);
    }
    """

    _stylesheets = [
        """
        .chips {
          display: flex;
          flex-direction: column;
          gap: 3px;
          max-height: 8.5rem;
          overflow-x: hidden;
          overflow-y: auto;
          padding: 3px;
          font-size: 0.86rem;
          user-select: none;
          -webkit-user-select: none;
        }
        .chips.inline {
          display: grid;
          grid-template-columns: repeat(
            auto-fill, minmax(calc(var(--chars, 2) * 1ch + 1.2rem), 1fr)
          );
        }
        .chip {
          box-sizing: border-box;
          flex: none;  /* a long list scrolls, rather than squeezing its chips */
          padding: 4px 10px;
          border: 1px solid var(--climepi-line, #cadcf4);
          border-radius: 6px;
          background: #fff;
          color: var(--climepi-ink, #102e55);
          cursor: pointer;
          line-height: 1.3;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }
        .chips.inline .chip {
          padding: 4px 2px;
          text-align: center;
          font-variant-numeric: tabular-nums;
        }
        .chip:hover {
          background: #eef4fd;
          border-color: var(--climepi-accent, #1759a6);
        }
        .chip.on {
          background: var(--climepi-accent, #1759a6);
          border-color: var(--climepi-accent, #1759a6);
          color: #fff;
        }
        .chip.on:hover {
          background: #134b8c;
        }
        .chip:focus-visible {
          outline: 2px solid var(--climepi-accent, #1759a6);
          outline-offset: 1px;
        }
        .chips.disabled .chip {
          background: #eef2f7;
          border-color: #d5dde8;
          color: #6b7a90;
          cursor: default;
        }
        .chips.disabled .chip.on {
          background: #8d9db3;
          border-color: #8d9db3;
          color: #fff;
        }
        """
    ]

    def __init__(self, **params: Any) -> None:
        # Find DragSelect's URL from the page served in this session, which may be
        # under a prefix.
        params.setdefault(
            "drag_select_url",
            component_resource_path(
                DragCheckboxes, "_resources/js_modules", _DRAG_SELECT
            ),
        )
        super().__init__(**params)


class Checklist(CompositeWidget):
    """
    Check any of a list of values, with a button checking or clearing them all.

    The values are shown as chips, toggled by clicking them or by dragging a
    rectangle over them with a mouse (see ``DragCheckboxes``).
    """

    value = param.List(default=[], doc="The values checked.")
    options = param.ClassSelector(
        class_=(list, dict),
        default=[],
        doc="The values to choose from, or a dictionary of them by label.",
    )
    noun = param.String(
        default="", doc="What the values are, for the button (e.g. 'scenarios')."
    )
    inline = param.Boolean(
        default=False, doc="Whether to lay the chips out in a grid, not a column."
    )

    _composite_type = pn.Column

    def __init__(self, **params: Any) -> None:
        # Frame the list, keeping any other styles given.
        params["styles"] = {
            "border": "1px solid var(--climepi-line, #cadcf4)",
            "border-radius": "8px",
            "padding": "8px",
            **params.get("styles", {}),
        }
        super().__init__(**params)
        self._boxes = DragCheckboxes(margin=0, sizing_mode="stretch_width")
        self._toggle = pn.widgets.Button(
            variant="outline",
            color="primary",
            margin=0,
            height=28,
            on_click=self._toggle_all,
        )
        self._heading = pn.pane.HTML(
            margin=(0, 6), stylesheets=["div { font-weight: 600; }"]
        )
        self._composite[:] = [
            pn.Row(
                self._heading,
                pn.HSpacer(),
                self._toggle,
                margin=(0, 0, 4, 0),
                align="center",
                sizing_mode="stretch_width",
            ),
            # The chips scroll within the component, which can then scroll them
            # while dragging past their edges.
            self._boxes,
        ]
        self._boxes.param.watch(self._select_boxes, "selected")
        self._update_options()

    def _choices(self) -> tuple[list[str], list[Any]]:
        # The labels and values of the options.
        options = self.options
        if isinstance(options, dict):
            return [str(label) for label in options], list(options.values())
        return [str(value) for value in options], list(options)

    @param.depends("options", watch=True)
    def _update_options(self) -> None:
        # Show a box for each option, keeping the values still offered checked.
        labels, values = self._choices()
        self._boxes.labels = labels
        kept = [value for value in self.value if value in values]
        if kept != self.value:
            self.value = kept
        else:
            self._update_value()

    @param.depends("value", "label", "noun", "disabled", "inline", watch=True)
    def _update_value(self) -> None:
        # Check the boxes of the values, and label the button for what it will do.
        _, values = self._choices()
        selected = [index for index, value in enumerate(values) if value in self.value]
        self._boxes.param.update(
            selected=selected, disabled=self.disabled, inline=self.inline
        )
        noun = self.noun or (self.label or "").lower()
        every = len(selected) == len(values)
        self._toggle.param.update(
            name=f"Clear all {noun}" if every else f"Select all {noun}",
            visible=len(values) > 1,
            disabled=self.disabled,
        )
        self._heading.object = html.escape(self.label or "")

    def _select_boxes(self, event: param.parameterized.Event) -> None:
        # Take the values of the boxes checked in the browser, keeping the order of
        # values set in code if they are the same.
        _, values = self._choices()
        selected = sorted(event.new)
        if selected != [i for i, value in enumerate(values) if value in self.value]:
            self.value = [values[index] for index in selected]

    def _toggle_all(self, _event: Any = None) -> None:
        # Check every box, or clear them all if all are checked.
        _, values = self._choices()
        self.value = [] if len(self.value) == len(values) else values


class DialogFocusFix(JSComponent):
    """
    Let fields in Panel dialogs keep the focus given by a click.

    Panel's dialogs (`pn.Modal`) keep the focus inside them by checking where focus
    events come from, but they cannot see into the widgets' shadow DOM. After the
    focus has left the page (e.g. when a busy button is disabled), the first click on
    a field in a dialog then moves the focus to the dialog instead, so the field needs
    a second click. This stops the dialog's check for focus events inside a dialog.
    """

    _esm = """
    export function render() {
      // The listener runs before the dialog's own, which is added later.
      if (!window.climepiDialogFocusFix) {
        window.climepiDialogFocusFix = true;
        document.body.addEventListener("focus", (event) => {
          const path = event.composedPath();
          if (path.some((el) => el.classList?.contains("dialog-container"))) {
            event.stopImmediatePropagation();
          }
        }, true);
      }
      return document.createElement("span");
    }
    """
