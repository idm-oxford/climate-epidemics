"""Reusable widgets and styling for the climepi app."""

import asyncio
import html
import logging
import re
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlparse

import panel as pn
import param
from panel.custom import JSComponent
from panel.widgets.base import CompositeWidget

from climepi._geocoding import geocode

_LOGGER = logging.getLogger(__name__)
# Notes on incomplete periods left out name this many of them.
_MAX_LISTED_PERIODS = 5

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
    if text.startswith(("data loaded", "model run complete", "plot generated")):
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
    if len(left_out) > _MAX_LISTED_PERIODS:
        more = len(left_out) - _MAX_LISTED_PERIODS
        left_out = [*left_out[:_MAX_LISTED_PERIODS], f"{more} more"]
    listed = ", ".join(left_out[:-1]) + " and " if len(left_out) > 1 else ""
    return f"Left out {listed}{left_out[-1]}, which the data do not fully cover."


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
    message = str(exc)
    if "drop_incomplete" not in message:
        return exc
    return ValueError(
        message.split(", so", 1)[0] + ". Choose a finer temporal resolution, or "
        "data covering whole years."
    )


def find_place(name: str) -> Any:
    """
    Find a place by name, with its address in English.

    Parameters
    ----------
    name : str
        The place name.

    Returns
    -------
    geopy.Location
        The place found.

    Raises
    ------
    ValueError
        If no place is found.
    """
    try:
        return geocode(name, language="en")
    except ValueError as exc:
        raise ValueError("Place not found. Try a more specific name.") from exc


def format_latitude(latitude: float) -> str:
    """Write a latitude in degrees north or south, e.g. "51.75° N"."""
    return f"{abs(latitude):.2f}° {'N' if latitude >= 0 else 'S'}"


def format_longitude(longitude: float) -> str:
    """Write a longitude in degrees east or west, e.g. "1.26° W"."""
    return f"{abs(longitude):.2f}° {'E' if longitude >= 0 else 'W'}"


def format_point(latitude: float, longitude: float) -> str:
    """Write a point's coordinates, e.g. "51.75° N, 1.26° W"."""
    return f"{format_latitude(latitude)}, {format_longitude(longitude)}"


class PlaceFinder(CompositeWidget):
    """
    Enter a place name and look it up, to check which place the name finds.

    Looking up a name shows the address and coordinates found, with a link to a map,
    before the name is used for data.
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
        self._composite[:] = [
            pn.Row(self._input, self._button, margin=0, sizing_mode="stretch_width"),
            self._result,
        ]

    @param.depends("disabled", watch=True)
    def _update_disabled(self) -> None:
        # Disable the name and the button together.
        self._input.disabled = self._button.disabled = self.disabled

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
        # changed in the meantime.
        query = (self._input.value_input or "").strip()
        if not query:
            self._show("Enter a place name to find it.")
            return
        self._button.loading = True
        try:
            point = await asyncio.to_thread(find_place, query)
        except ValueError as exc:
            message = str(exc)
        except Exception:
            _LOGGER.exception("Place search failed")
            message = "The place search is unavailable. Try again later."
        else:
            latitude, longitude = point.latitude, point.longitude
            url = (
                f"https://www.openstreetmap.org/?mlat={latitude:.5f}&mlon="
                f"{longitude:.5f}#map=10/{latitude:.5f}/{longitude:.5f}"
            )
            message = (
                f"Found: {html.escape(point.address)} "
                f"({format_point(latitude, longitude)}) · "
                f'<a href="{url}" target="_blank" rel="noopener">View on map</a>'
            )
        finally:
            self._button.loading = False
        if (self._input.value_input or "").strip() == query:
            self._show(message)


class DragCheckboxes(JSComponent):
    """
    Checkboxes that can be checked or cleared by dragging over them with a mouse.

    Pressing a box with a mouse and moving over others gives each the new state of
    the first. Touch and keyboard presses toggle a single box.
    """

    labels = param.List(default=[], doc="The label of each box.")
    selected = param.List(default=[], doc="The positions of the checked boxes.")
    disabled = param.Boolean(default=False, doc="Whether the boxes are locked.")
    inline = param.Boolean(default=False, doc="Whether to lay the boxes out in rows.")

    _esm = """
    export function render({ model, el }) {
      const list = document.createElement("div");
      list.className = "checklist";
      let boxes = [];
      let dragState = null;
      let pressed = false;
      const set = (index, on) => {
        const selected = new Set(model.selected);
        if (on) { selected.add(index); } else { selected.delete(index); }
        model.selected = [...selected].sort((a, b) => a - b);
      };
      const update = () => {
        const selected = new Set(model.selected);
        boxes.forEach((box, index) => {
          box.checked = selected.has(index);
          box.disabled = model.disabled;
        });
        list.classList.toggle("inline", model.inline);
        list.classList.toggle("disabled", model.disabled);
      };
      const build = () => {
        list.replaceChildren();
        boxes = model.labels.map((label, index) => {
          const item = document.createElement("label");
          item.className = "item";
          const box = document.createElement("input");
          box.type = "checkbox";
          item.append(box, document.createTextNode(label));
          item.addEventListener("pointerdown", (event) => {
            if (event.pointerType !== "mouse" || event.button !== 0 || model.disabled) {
              return;
            }
            event.preventDefault();  // no text selection while dragging
            pressed = true;
            dragState = !box.checked;
            set(index, dragState);
          });
          item.addEventListener("pointerenter", () => {
            if (dragState !== null) { set(index, dragState); }
          });
          // A mouse press has set the box already; other presses toggle it.
          item.addEventListener("click", (event) => {
            if (pressed) { event.preventDefault(); }
          });
          box.addEventListener("change", () => set(index, box.checked));
          list.append(item);
          return box;
        });
        update();
      };
      const release = () => {
        dragState = null;
        setTimeout(() => { pressed = false; });
      };
      document.addEventListener("pointerup", release);
      document.addEventListener("pointercancel", release);
      model.on("remove", () => {
        document.removeEventListener("pointerup", release);
        document.removeEventListener("pointercancel", release);
      });
      model.on("labels", build);
      model.on("selected", update);
      model.on("disabled", update);
      model.on("inline", update);
      build();
      el.append(list);
    }
    """

    _stylesheets = [
        """
        .checklist {
          display: flex;
          flex-direction: column;
          gap: 2px;
          font-size: 0.9rem;
          user-select: none;
        }
        .checklist.inline {
          flex-direction: row;
          flex-wrap: wrap;
          column-gap: 14px;
        }
        .item {
          align-items: center;
          cursor: pointer;
          display: inline-flex;
          gap: 6px;
          min-width: 3.5rem;
        }
        .checklist.disabled .item {
          color: #6b7a90;
          cursor: default;
        }
        """
    ]


class Checklist(CompositeWidget):
    """
    Check any of a list of values, with a button checking or clearing them all.

    Dragging over the boxes with a mouse checks or clears each box passed over.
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
    inline = param.Boolean(default=False, doc="Whether to lay the boxes out in rows.")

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
            pn.Column(
                self._boxes,
                margin=0,
                sizing_mode="stretch_width",
                # Panel's max_height resolves against an auto-height parent and is
                # ignored, so set the scroll limit directly.
                styles={"max-height": "8.5rem", "overflow-y": "auto"},
            ),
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
