"""Unit tests for the _components module of the app subpackage."""

import asyncio
import hashlib
import io
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import param
import pytest
from geopy.exc import (
    GeocoderInsufficientPrivileges,
    GeocoderQueryError,
    GeocoderUnavailable,
)
from panel.io.state import set_curdoc

from climepi._core import _IncompletePeriodsError
from climepi._geocoding import PlaceSearchTurnedOff
from climepi.app import _components as app_components


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "From the ISIMIP repository (https://data.isimip.org/).",
            'From the ISIMIP repository (<a href="https://data.isimip.org/" '
            'target="_blank" rel="noopener">data.isimip.org</a>).',
        ),
        (
            "Kaye et al. (https://doi.org/10.1016/S2542-5196(24)00238-9), 2024",
            'Kaye et al. (<a href="https://doi.org/10.1016/S2542-5196(24)00238-9" '
            'target="_blank" rel="noopener">DOI</a>), 2024',
        ),
        ("Ranges <5 & >1 °C", "Ranges &lt;5 &amp; &gt;1 °C"),
    ],
)
def test_linkify(text, expected):
    """Bare URLs become short links without swallowing surrounding punctuation."""
    assert app_components.linkify(text) == expected


def test_example_label():
    """Test that examples are labeled by their names, or else their IDs."""
    examples = {"named": {"name": "A name", "doc": "Details"}, "unnamed": {}}
    assert app_components.example_label(examples, "named") == "A name"
    assert app_components.example_label(examples, "unnamed") == "unnamed"
    assert app_components.example_label(examples, "unknown") == "unknown"


@pytest.mark.parametrize(
    "message,tone",
    [
        ("Data not loaded", "neutral"),
        ("Loading data...", "info"),
        ("Data loaded: ISIMIP cities, 2030–2100 (daily)", "success"),
        ("Data loaded: error_analysis.nc", "success"),
        ("Data removed: error_analysis.nc", "success"),
        ("Data load failed: missing file", "danger"),
        ("Need to load climate data", "danger"),
        ("Model has not been run", "neutral"),
        ("Model run complete", "success"),
        ("Plot not yet generated", "neutral"),
        ("Plot generated", "success"),
    ],
)
def test_status_tone(message, tone):
    """Operation messages are colored by outcome."""
    assert app_components.status_tone(message) == tone


def test_status_message_tone():
    """The tone follows bound messages unless it is set explicitly."""

    class Source(param.Parameterized):
        status = param.String(default="Loading data...")

    source = Source()
    inferred = app_components.StatusMessage(value=source.param.status)
    assert inferred.tone == "info"
    source.status = "Data load failed: missing file"
    assert inferred.tone == "danger"

    explicit = app_components.StatusMessage(tone="neutral")
    explicit.value = "Place not found."
    assert explicit.tone == "neutral"


@pytest.mark.parametrize(
    "latitude,longitude,expected",
    [(51.752, -1.2577, "51.75° N, 1.26° W"), (-33.9, 151.2, "33.90° S, 151.20° E")],
)
def test_format_point(latitude, longitude, expected):
    """Test writing coordinates in degrees north/south and east/west."""
    assert app_components.format_point(latitude, longitude) == expected


@pytest.mark.parametrize(
    "latitude,longitude,expected",
    [
        (51.7519, -1.2578, "51.7519° N, 1.2578° W"),
        (-33.9, 151.0, "33.9° S, 151.0° E"),
    ],
)
def test_name_point(latitude, longitude, expected):
    """Test naming a point by its coordinates, without rounding them."""
    assert app_components.name_point(latitude, longitude) == expected


def _type_place(finder, name):
    # Enter a place name as a user would, updating the text as it is typed.
    finder._input.value_input = name
    finder._input.value = name


def test_place_finder_found(run_async):
    """Test that finding a place shows its address, coordinates and a map link."""
    finder = app_components.PlaceFinder(label="Place name", disabled=False)
    assert finder._input.label == "Place name"
    _type_place(finder, " Oxford ")
    assert finder.value == " Oxford "
    point = SimpleNamespace(
        latitude=51.752, longitude=-1.2577, address="Oxford, <England>"
    )
    with patch.object(app_components, "geocode", return_value=point) as geocode:
        run_async(finder._find())
    geocode.assert_called_once_with("Oxford", language="en")
    assert finder._result.visible
    assert "Found: Oxford, &lt;England&gt; (51.75° N, 1.26° W)" in (
        finder._result.object
    )
    assert "mlat=51.75200&mlon=-1.25770#map=10/51.75200/-1.25770" in (
        finder._result.object
    )
    assert not finder._button.loading
    # Changing the name clears the result.
    _type_place(finder, "Oxford, Mississippi")
    assert not finder._result.visible


@pytest.mark.parametrize(
    "error,message",
    [
        (ValueError("Could not geocode"), "Place not found"),
        (GeocoderUnavailable("Service down"), "The place search is unavailable"),
        # Also a ValueError, but not because no place was found.
        (GeocoderQueryError("Bad request"), "The place search is unavailable"),
        (GeocoderInsufficientPrivileges("403"), "is refusing requests"),
        (PlaceSearchTurnedOff("Off"), "is turned off. Enter coordinates, e.g."),
        (RuntimeError("Bug"), "The place search is unavailable"),
    ],
)
def test_place_finder_errors(error, message, run_async):
    """Test that a place that is not found, or a failed search, is explained."""
    finder = app_components.PlaceFinder(label="Place name")
    _type_place(finder, "Nowhere")
    with patch.object(app_components, "geocode", side_effect=error):
        run_async(finder._find())
    assert message in finder._result.object
    assert not finder._button.loading


def test_place_finder_coordinates(run_async):
    """Test that coordinates entered are used without searching for a place."""
    finder = app_components.PlaceFinder(label="Place name")
    _type_place(finder, "51.752, -1.2577")
    with patch.object(app_components, "geocode") as geocode:
        run_async(finder._find())
    geocode.assert_not_called()
    assert finder._result.object.startswith("Found: 51.75° N, 1.26° W · <a href=")


def test_place_finder_credit():
    """Test that OpenStreetMap is always credited."""
    finder = app_components.PlaceFinder(label="Place name")
    assert finder._credit in finder._composite.objects
    assert finder._credit.visible
    assert "https://www.openstreetmap.org/copyright" in finder._credit.object
    assert "© OpenStreetMap contributors" in finder._credit.object


@pytest.mark.parametrize(
    "name,latitude,longitude",
    [("51.75, -1.26", 51.75, -1.26), (" -90,+180 ", -90, 180), ("5.,0", 5, 0)],
)
def test_find_place_coordinates(name, latitude, longitude):
    """Test reading a latitude and longitude entered in place of a name."""
    with patch.object(app_components, "geocode") as geocode:
        place = app_components.find_place(name)
    geocode.assert_not_called()
    assert (place.latitude, place.longitude) == (latitude, longitude)
    assert place.address == ""


@pytest.mark.parametrize("name", ["90.1, 0", "0, -180.5", "151.2, -33.9"])
def test_find_place_coordinates_out_of_range(name):
    """Test that coordinates out of range are refused, not searched for."""
    with (
        patch.object(app_components, "geocode") as geocode,
        pytest.raises(ValueError, match="latitude from -90 to 90"),
    ):
        app_components.find_place(name)
    geocode.assert_not_called()


def test_place_finder_empty_and_stale(run_async):
    """Test finding without a name, and a result arriving after the name changed."""
    finder = app_components.PlaceFinder(label="Place name")
    run_async(finder._find())
    assert finder._result.object == "Enter a place name to find it."

    def geocode(_query, **_kwargs):
        finder._input.value_input = "Somewhere else"
        return SimpleNamespace(latitude=0, longitude=0, address="Null Island")

    _type_place(finder, "Null Island")
    with patch.object(app_components, "geocode", side_effect=geocode):
        run_async(finder._find())
    assert not finder._result.visible


def test_place_finder_hides_result_while_typing():
    """Test that a result is hidden as soon as its name is edited, before commit."""
    finder = app_components.PlaceFinder(label="Place name")
    finder._show("Found: Null Island")
    finder._input.value_input = "Null Isl"
    assert not finder._result.visible
    assert finder.value == ""  # not committed yet


def test_place_finder_disabled():
    """Test that disabling the finder disables the name and the button."""
    finder = app_components.PlaceFinder(label="Place name")
    finder.disabled = True
    assert finder._input.disabled and finder._button.disabled
    finder.disabled = False
    assert not finder._input.disabled and not finder._button.disabled


def test_place_finder_one_search_at_a_time(run_async):
    """
    Test that a PlaceFinder runs one search at a time.

    Find and Enter do nothing while a search runs, and the name and the button are
    disabled meanwhile, even if the finder is enabled again by the page.
    """
    finder = app_components.PlaceFinder(label="Place name")
    _type_place(finder, "Oxford")
    started, release = threading.Event(), threading.Event()
    point = SimpleNamespace(latitude=51.752, longitude=-1.2577, address="Oxford")

    def geocode(_query, **_kwargs):
        started.set()
        assert release.wait(10)
        return point

    async def search():
        first = asyncio.create_task(finder._find())
        await asyncio.to_thread(started.wait, 10)
        assert finder._input.disabled and finder._button.disabled
        assert finder._button.loading
        finder.disabled = True
        finder.disabled = False
        assert finder._input.disabled and finder._button.disabled
        await finder._find()  # ignored
        release.set()
        await first

    with patch.object(app_components, "geocode", side_effect=geocode) as mock_geocode:
        run_async(search())
    mock_geocode.assert_called_once()
    assert "Found: Oxford" in finder._result.object
    assert not finder._input.disabled and not finder._button.disabled
    assert not finder._button.loading
    # A finder disabled during a search stays disabled after it.
    started.clear()
    release.clear()

    async def search_disabled():
        task = asyncio.create_task(finder._find())
        await asyncio.to_thread(started.wait, 10)
        finder.disabled = True
        assert finder._input.disabled and finder._button.disabled
        assert finder._button.loading
        release.set()
        await task

    with patch.object(app_components, "geocode", side_effect=geocode):
        run_async(search_disabled())
    assert finder._input.disabled and finder._button.disabled


def test_large_file_download_one_at_a_time(run_async):
    """
    Test that a LargeFileDownload makes one file at a time.

    Panel ignores clicks while no callback is set, so the callback is unset while a file
    is made, and the button shows that it is busy. A download uses the function set
    when it started, for both the file and its name.
    """
    download = app_components.LargeFileDownload(label="Download")
    assert download.callback is None
    during = []

    async def make_file():
        during.append((download.loading, download.callback))
        download.make_file = other
        during.append(download.callback)
        return "a.csv", io.BytesIO(b"data")

    async def other():
        return "b.nc", io.BytesIO(b"other")

    download.make_file = make_file
    assert download.callback is not None
    run_async(download._async_sync_data())
    assert during == [(True, None), None]
    assert not download.loading
    assert download.filename == "a.csv"
    assert download.data.endswith(";base64,ZGF0YQ==")  # b"data"
    assert run_async(download.callback()).read() == b"other"
    assert download.filename == "b.nc"

    async def fail():
        raise OSError("disk full")

    download.make_file = fail
    with pytest.raises(OSError, match="disk full"):
        run_async(download.callback())
    assert not download.loading and download.callback is not None
    download.make_file = None
    assert download.callback is None


def test_large_file_download_queued_clicks(run_async):
    """
    Test that a LargeFileDownload ignores clicks queued before a file was started.

    Panel can queue a download for each of several quick clicks before handling the
    first, which then takes the callback away from the others while the file is made.
    """

    async def make_file():
        await asyncio.sleep(0)
        return "a.csv", io.BytesIO(b"data")

    download = app_components.LargeFileDownload(label="Download", make_file=make_file)

    async def clicks():
        await asyncio.gather(download._async_sync_data(), download._async_sync_data())

    run_async(clicks())
    assert download._transfers == 1
    assert download.filename == "a.csv"


def test_large_file_download_not_sent():
    """Test that a LargeFileDownload's file function is not sent to the browser."""

    async def make_file():
        return "a.csv", io.BytesIO(b"data")

    download = app_components.LargeFileDownload(label="Download", make_file=make_file)
    model = download.get_root()
    download.make_file = None
    assert not hasattr(model, "make_file")
    download._cleanup(model)


def test_large_file_download_releases_data(server_document):
    """
    Test that a LargeFileDownload releases the data of a file once sent.

    The data are dropped on the server's next tick, after the browser is told to read
    them, since the two updates could otherwise be combined.
    """
    download = app_components.LargeFileDownload(label="Download", filename="a.csv")
    download.data = "data:text/plain;base64,ZGF0YQ=="
    assert download.data is not None  # no server session
    with set_curdoc(server_document):
        download.data = "data:text/plain;base64,bmV3"
        assert download.data is not None
        server_document.tick()
        assert download.data == ""


def test_drag_checkboxes_ships_drag_select():
    """
    Test that the DragCheckboxes class loads DragSelect shipped with climepi.

    The file is DragSelect 3.2.2 as released (see _vendor/dragselect/README.md), and
    is loaded from Panel's route for the component's resources, relative to the page
    of each session, rather than from another site.
    """
    path = Path(app_components.__file__).parent / app_components._DRAG_SELECT
    assert hashlib.sha384(path.read_bytes()).hexdigest() == (
        "ab7b8afd8d1140370a007120742e19d63be6d63f7d6493331"
        "1cdb2c4ea121db09ebc230f0d217bdd4544ec058e9878ac"
    )
    assert "://" not in app_components.DragCheckboxes._esm
    resource = "DragCheckboxes/_resources/js_modules/_vendor/dragselect/ds.esm.min.js"
    checkboxes = app_components.DragCheckboxes()
    assert checkboxes.drag_select_url == (
        f"components/climepi.app._components/{resource}"
    )
    # As in a session whose page is one level below the server's root.
    with patch.object(
        type(app_components.pn.state), "rel_path", new_callable=PropertyMock
    ) as rel_path:
        rel_path.return_value = ".."
        checkboxes = app_components.DragCheckboxes()
    assert checkboxes.drag_select_url == (
        f"../components/climepi.app._components/{resource}"
    )


def test_checklist():
    """Test checking values in the browser, and checking or clearing them all."""
    checklist = app_components.Checklist(
        label="Realizations", options=[0, 1, 2], value=[2, 0], inline=True
    )
    boxes = checklist._boxes
    # The chips scroll within their own component, not an enclosing column.
    assert checklist._composite[1] is boxes
    assert boxes.labels == ["0", "1", "2"]
    assert boxes.selected == [0, 2]
    assert boxes.inline
    assert checklist._heading.object == "Realizations"
    assert checklist._toggle.name == "Select all realizations"
    # Chips checked in the browser (e.g. by dragging a rectangle) set the values, in
    # order.
    boxes.selected = [2, 1]
    assert checklist.value == [1, 2]
    checklist.value = [2, 1]  # values set in code keep their order
    assert boxes.selected == [1, 2]
    assert checklist.value == [2, 1]
    checklist._toggle.clicks += 1
    assert checklist.value == [0, 1, 2]
    assert checklist._toggle.name == "Clear all realizations"
    checklist._toggle.clicks += 1
    assert checklist.value == []
    checklist.disabled = True
    assert boxes.disabled and checklist._toggle.disabled


def test_checklist_options():
    """Test labeled options, and values kept when the options change."""
    checklist = app_components.Checklist(
        label="Scenarios",
        noun="pathways",
        options={"SSP1": "ssp1", "SSP2": "ssp2"},
        styles={"flex": "1 1 100%"},
    )
    assert checklist._composite.styles["flex"] == "1 1 100%"
    assert "border" in checklist._composite.styles
    assert checklist._boxes.labels == ["SSP1", "SSP2"]
    assert checklist._toggle.name == "Select all pathways"
    checklist.value = ["ssp2"]
    checklist.options = {"SSP2": "ssp2", "SSP3": "ssp3"}
    assert checklist.value == ["ssp2"]
    assert checklist._boxes.selected == [0]
    checklist.options = {"SSP3": "ssp3"}
    assert checklist.value == []
    assert not checklist._toggle.visible  # nothing to choose between


@pytest.mark.parametrize(
    "items,expected",
    [
        (["a"], "a"),
        (["a", "b"], "a and b"),
        (["a", "b", "c", "d", "e"], "a, b, c, d and e"),
        (["a", "b", "c", "d", "e", "f", "g"], "a, b, c, d, e and 2 more"),
    ],
)
def test_listed(items, expected):
    """Test listing the first few of several items."""
    assert app_components.listed(items) == expected


@pytest.mark.parametrize(
    "after,expected",
    [
        (["2000", "2001", "2002"], ""),
        (["2000", "2001"], "Left out 2002, which the data do not fully cover."),
        ([], "Left out 2000, 2001 and 2002, which the data do not fully cover."),
    ],
)
def test_incomplete_periods_note(after, expected):
    """Test naming the periods left out of averages."""
    assert app_components.incomplete_periods_note(["2000", "2001", "2002"], after) == (
        expected
    )


def test_incomplete_periods_note_many():
    """Test that only the first few periods left out are named."""
    years = [str(year) for year in range(2000, 2008)]
    assert app_components.incomplete_periods_note(years, []) == (
        "Left out 2000, 2001, 2002, 2003, 2004 and 3 more, which the data do not "
        "fully cover."
    )


def test_explain_incomplete():
    """Test that errors leaving out every period suggest what to do in the app."""
    error = _IncompletePeriodsError("year")
    explained = app_components.explain_incomplete(error)
    assert str(explained) == (
        "The data do not fully cover any year. Choose a finer temporal resolution, "
        "or data covering whole years."
    )
    # Other errors are passed on, even if they mention the same option.
    other = ValueError("Pass drop_incomplete=False, so that...")
    assert app_components.explain_incomplete(other) is other
