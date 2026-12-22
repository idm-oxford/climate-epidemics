"""Shared fixtures for the climepi tests."""

import asyncio
import queue
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import patch

import pytest
from geopy import Location
from geopy.geocoders import Nominatim

import climepi._geocoding as geocoding

_T = TypeVar("_T")


@pytest.fixture(autouse=True)
def no_place_searches(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Never contact the geocoding service in tests, or use places saved earlier."""
    folder = tmp_path_factory.mktemp("climepi-cache") / "places"
    error = AssertionError("Tests must not contact the geocoding service.")
    with (
        patch.object(Nominatim, "geocode", side_effect=error),
        patch.object(geocoding, "_hosted_url", side_effect=error),
        patch.object(geocoding, "_cache_dir", return_value=folder),
    ):
        yield


@pytest.fixture(autouse=True)
def mock_sel_geo_geocoding() -> Iterator[None]:
    """Use fixed coordinates when tests select grid cells by location name."""
    coordinates = {
        "cape town": (-33.9, 18.4),
        "gabba": (-27.5, 153.0),
        "lords": (51.5, -0.2),
        "los angeles": (34.1, -118.2),
        "miami": (25.8, -80.2),
        "scg": (-33.9, 151.2),
        "tokyo": (35.7, 139.7),
    }

    def get_location(name: str, **_kwargs: object) -> Location:
        return Location(name, coordinates[name.lower()], {})

    with patch("climepi._core.geocode", new=get_location):
        yield


class ServerDocument:
    """Stand-in for a Bokeh server document whose callbacks run on request."""

    session_context = object()

    def __init__(self) -> None:
        self._callbacks: queue.Queue[Callable[[], None]] = queue.Queue()

    def add_next_tick_callback(self, callback: Callable[[], None]) -> None:
        """Queue a callback, as the server would for its next tick."""
        self._callbacks.put(callback)

    def next_callback(self) -> Callable[[], None]:
        """Wait for background work to queue a callback, and return it."""
        return self._callbacks.get(timeout=10)

    def tick(self) -> None:
        """Wait for the next queued callback and run it."""
        self.next_callback()()


@pytest.fixture
def server_document() -> Iterator[ServerDocument]:
    """Run app operations in the background, as they would be in a server session."""
    document = ServerDocument()
    with patch("climepi.app._background.pn") as mock_panel:
        mock_panel.state.curdoc = document
        yield document


@pytest.fixture
def run_async() -> Callable[[Coroutine[Any, Any, _T]], _T]:
    """
    Return a function that runs a coroutine to completion and returns its result.

    The coroutine runs in a worker thread, as Playwright's browser tests leave an
    event loop running in the main thread for the rest of the session. There,
    asyncio.run fails, and Panel schedules async callbacks without running them.
    """

    def run(coroutine: Coroutine[Any, Any, _T]) -> _T:
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(asyncio.run, coroutine).result()

    return run


@pytest.fixture
def make_link() -> Callable[[Path, Path], None]:
    """
    Return a function making a symbolic link, which skips the test if it cannot.

    Windows only lets some users make symbolic links.
    """

    def make(link: Path, target: Path) -> None:
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError as exc:
            pytest.skip(f"Symbolic links cannot be made here ({exc}).")

    return make


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """
    Run the browser tests first.

    Playwright leaves an event loop running in the main thread after them, so a test
    that fails with that loop running then fails in every run, not only when run
    after them.
    """
    items.sort(key=lambda item: "playwright" not in getattr(item, "fixturenames", ()))
