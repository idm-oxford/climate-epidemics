"""Unit tests for the _geocoding module of the climepi package."""

import gc
import re
import threading
import weakref
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import pytest
import requests
from geopy import Location
from geopy.exc import (
    ConfigurationError,
    GeocoderAuthenticationFailure,
    GeocoderInsufficientPrivileges,
    GeocoderRateLimited,
    GeocoderTimedOut,
    GeocoderUnavailable,
)
from geopy.geocoders import Nominatim

import climepi._geocoding as geocoding

# The original functions, which are replaced in tests (see conftest.py).
_cache_dir = geocoding._cache_dir
_hosted_url = geocoding._hosted_url
_nominatim_geocode = Nominatim.geocode


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Forget earlier searches, and do not wait between requests."""
    monkeypatch.setattr(geocoding, "_services", {})
    monkeypatch.setattr(geocoding, "_hosted", None)
    monkeypatch.setattr(geocoding, "_MIN_DELAY", 0)
    monkeypatch.setattr(geocoding, "_hosted_url", lambda: geocoding._DEFAULT_URL)
    monkeypatch.delenv("CLIMEPI_NOMINATIM_URL", raising=False)
    geocoding._search.cache_clear()
    yield
    geocoding._search.cache_clear()


@pytest.fixture
def search():
    """Mock requests to the geocoding service, which find a place by default."""
    place = Location("Lord's, London", (51.5294, -0.1728), {"osm_id": 1})
    mock = create_autospec(_nominatim_geocode, return_value=place)
    with patch.object(Nominatim, "geocode", mock):
        yield mock


@pytest.fixture
def clock(monkeypatch):
    """Set the time by hand."""
    clock = MagicMock(return_value=1000)
    monkeypatch.setattr(geocoding, "time", SimpleNamespace(monotonic=clock))
    return clock


@pytest.fixture
def server(monkeypatch):
    """Send requests to a local server, which counts them and gives set responses."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server.paths.append(self.path)
            if server.status is None:
                return  # Close the connection without responding.
            self.send_response(server.status)
            self.send_header("Retry-After", "1")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.paths = []
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", url)
        # Do not use the computer's proxy, if any.
        monkeypatch.setattr("geopy.adapters.getproxies", dict)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        with patch.object(Nominatim, "geocode", _nominatim_geocode):
            yield server
        server.shutdown()
        thread.join()


@pytest.mark.parametrize(
    "status,error",
    [
        (403, GeocoderInsufficientPrivileges),
        (429, GeocoderRateLimited),
        (503, GeocoderTimedOut),
        (None, GeocoderUnavailable),
    ],
)
def test_requests_not_repeated(server, status, error):
    """Test that a failed search sends one request, at every level of the libraries."""
    server.status = status
    with pytest.raises(error):
        geocoding.geocode("Lords")
    assert len(server.paths) == 1


def test_service(monkeypatch):
    """Test that requests are spaced out, and identify climepi and its version."""
    monkeypatch.undo()
    monkeypatch.setattr(geocoding, "_services", {})
    with patch.object(geocoding, "Nominatim", wraps=Nominatim) as geocoder:
        service = geocoding._get_service(geocoding._DEFAULT_URL)
        assert geocoding._get_service(geocoding._DEFAULT_URL) is service
    assert service._limiter.min_delay_seconds == 1.5
    geocoder.assert_called_once()
    kwargs = geocoder.call_args.kwargs
    assert (kwargs["scheme"], kwargs["domain"]) == (
        "https",
        "nominatim.openstreetmap.org",
    )
    assert re.fullmatch(
        r"climepi/\d\S* \(\+https://github.com/idm-oxford/climate-epidemics\)",
        kwargs["user_agent"],
    )


def test_geocode(search):
    """Test that places found are remembered, separately for different options."""
    place = geocoding.geocode("Lords")
    assert place.address == "Lord's, London"
    assert geocoding.geocode("Lords") is place
    search.assert_called_once()
    geocoding.geocode("Lords", language="en")
    assert search.call_count == 2
    assert search.call_args.kwargs == {"language": "en"}


def test_geocode_saved(search):
    """Test that places found are saved, for use by other processes."""
    place = geocoding.geocode("Lords", language="en")
    (path,) = geocoding._cache_dir().iterdir()
    assert path.suffix == ".json"
    geocoding._search.cache_clear()
    saved = geocoding.geocode("Lords", language="en")
    assert saved is not place
    assert saved == place
    assert (saved.address, saved.raw) == (place.address, place.raw)
    search.assert_called_once()
    # A damaged file is replaced.
    path.write_text('{"address": "Lord')
    geocoding._search.cache_clear()
    assert geocoding.geocode("Lords", language="en") == place
    assert search.call_count == 2
    geocoding._search.cache_clear()
    geocoding.geocode("Lords", language="en")
    assert search.call_count == 2


def test_geocode_folder_not_writable(search):
    """Test that places are found if they cannot be saved."""
    geocoding._cache_dir().write_text("A file, not a folder")
    assert geocoding.geocode("Lords").address == "Lord's, London"


def test_cache_dir():
    """Test that places are saved in climepi's OS cache directory."""
    path = _cache_dir()
    assert path.name == "places"
    assert "climepi" in str(path)


def test_geocode_exactly_one_false():
    """Test that requesting multiple results raises a ValueError."""
    with pytest.raises(ValueError, match="exactly_one=False"):
        geocoding.geocode("anywhere", exactly_one=False)


def test_geocode_unresolved_query(search):
    """Test that an unresolvable query raises a ValueError, and is not repeated."""
    search.return_value = None
    for _ in range(2):
        with pytest.raises(ValueError, match="Could not geocode query 'nowhere-real'"):
            geocoding.geocode("nowhere-real")
    search.assert_called_once()


@pytest.mark.parametrize(
    "error,pause",
    [
        (GeocoderInsufficientPrivileges("Status code 403"), 3 * 60 * 60),
        (GeocoderAuthenticationFailure("Status code 401"), 3 * 60 * 60),
        (GeocoderRateLimited("Status code 429"), 60),
        (GeocoderRateLimited("Status code 429", retry_after=5), 60),
        (GeocoderRateLimited("Status code 429", retry_after=600), 600),
    ],
)
def test_geocode_refused(search, clock, error, pause):
    """Test that no requests are sent for some time after one is refused."""
    search.side_effect = error
    with pytest.raises(type(error), match="^Status code"):
        geocoding.geocode("Lords")
    search.assert_called_once()
    clock.return_value += pause - 1
    for query in ("Lords", "Gabba"):
        with pytest.raises(type(error), match=f"Not searching for '{query}'"):
            geocoding.geocode(query)
    search.assert_called_once()
    clock.return_value += 1
    search.side_effect = None
    assert geocoding.geocode("Lords").address == "Lord's, London"


def test_geocode_refused_while_waiting(search):
    """Test that a search waiting for its turn is stopped if another is refused."""
    service = geocoding._get_service(geocoding._DEFAULT_URL)
    limiter = service._limiter

    def wait(query, **kwargs):
        service._pause(60, GeocoderRateLimited("Status code 429"))
        return limiter(query, **kwargs)

    service._limiter = wait
    with pytest.raises(GeocoderRateLimited, match="Not searching for 'Lords'"):
        geocoding.geocode("Lords")
    search.assert_not_called()


def test_geocode_refused_without_waiting(search):
    """Test that searches during a pause do not wait for their turn."""
    search.side_effect = GeocoderInsufficientPrivileges("Status code 403")
    with pytest.raises(GeocoderInsufficientPrivileges):
        geocoding.geocode("Lords")
    service = geocoding._get_service(geocoding._DEFAULT_URL)
    with (
        patch.object(service, "_limiter") as limiter,
        pytest.raises(GeocoderInsufficientPrivileges, match="Not searching"),
    ):
        geocoding.geocode("Gabba")
    limiter.assert_not_called()


def test_geocode_refused_twice(clock):
    """Test that a pause is not cut short by a request that was refused later."""
    service = geocoding._get_service(geocoding._DEFAULT_URL)
    service._pause(100, GeocoderInsufficientPrivileges("Status code 403"))
    service._pause(60, GeocoderRateLimited("Status code 429"))
    clock.return_value += 99
    with pytest.raises(GeocoderInsufficientPrivileges, match="Status code 403"):
        geocoding.geocode("Lords")
    service._pause(60, GeocoderRateLimited("Status code 429"))
    clock.return_value += 59
    with pytest.raises(GeocoderRateLimited, match="Status code 429"):
        geocoding.geocode("Lords")


def test_geocode_refused_memory(search):
    """Test that a refusal does not keep the data of calling functions in memory."""
    search.side_effect = GeocoderInsufficientPrivileges("Status code 403")

    def call():
        data = MagicMock()
        with pytest.raises(GeocoderInsufficientPrivileges):
            geocoding.geocode("Lords")
        return weakref.ref(data)

    data = call()
    search.side_effect = None
    gc.collect()
    assert data() is None


def test_geocode_unavailable(search):
    """Test that a failed search is not repeated, but can be tried again."""
    search.side_effect = GeocoderTimedOut("Too slow")
    with pytest.raises(GeocoderTimedOut):
        geocoding.geocode("Lords")
    search.assert_called_once()
    search.side_effect = None
    assert geocoding.geocode("Lords").address == "Lord's, London"


@pytest.mark.parametrize("variable", ["off", " OFF ", None])
def test_geocode_off(search, monkeypatch, variable):
    """Test turning place search off, for one computer or for all."""
    geocoding.geocode("Lords")
    search.reset_mock()
    if variable is None:
        monkeypatch.setattr(geocoding, "_hosted_url", lambda: None)
    else:
        monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", variable)
    with pytest.raises(geocoding.PlaceSearchTurnedOff, match="turned off"):
        geocoding.geocode("Lords")
    search.assert_not_called()


def test_geocode_other_service(search, monkeypatch):
    """Test using another Nominatim service, set by the environment variable."""
    monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", "http://localhost:8080/nominatim/")
    geocoding.geocode("Lords")
    geocoder = search.call_args.args[0]
    assert geocoder.api == "http://localhost:8080/nominatim/search"


def test_geocode_switch_service(search, monkeypatch):
    """Test that places and refusals of one service do not apply to another."""
    first = geocoding.geocode("Lords")
    search.side_effect = GeocoderInsufficientPrivileges("Status code 403")
    with pytest.raises(GeocoderInsufficientPrivileges):
        geocoding.geocode("Gabba")
    monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", "https://example.org")
    other = Location("Lord's, elsewhere", (1, 2), {})
    search.side_effect = [other]
    assert geocoding.geocode("Lords") == other
    # Saved places are separate too.
    monkeypatch.delenv("CLIMEPI_NOMINATIM_URL")
    geocoding._search.cache_clear()
    assert geocoding.geocode("Lords") == first
    assert search.call_count == 3


@pytest.mark.parametrize("url", ["nominatim.example.org", "ftp://example.org"])
def test_geocode_invalid_service(search, monkeypatch, url):
    """Test that an invalid environment variable is explained."""
    monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", url)
    with pytest.raises(ConfigurationError, match="CLIMEPI_NOMINATIM_URL is not valid"):
        geocoding.geocode("Lords")
    search.assert_not_called()


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({"nominatim_url": "https://example.org"}, "https://example.org"),
        ({"nominatim_url": None}, None),
        # Settings that are not valid are ignored.
        ({"nominatim_url": "http://example.org"}, geocoding._DEFAULT_URL),
        ({"nominatim_url": 1}, geocoding._DEFAULT_URL),
        ({}, geocoding._DEFAULT_URL),
        ([], geocoding._DEFAULT_URL),
        (requests.JSONDecodeError("Not JSON", "", 0), geocoding._DEFAULT_URL),
    ],
)
def test_hosted_url(settings, expected):
    """Test reading the service to use from the project's settings file."""
    with patch.object(geocoding.requests, "get", autospec=True) as get:
        get.return_value.json.side_effect = [settings]
        assert _hosted_url() == expected
    get.assert_called_once_with(geocoding._SETTINGS_URL, timeout=3)


@pytest.mark.parametrize("url", ["https://example.org", None])
def test_hosted_url_read_again(clock, url):
    """Test that settings are read again in time, and kept if they cannot be."""
    with patch.object(geocoding.requests, "get", autospec=True) as get:
        get.return_value.json.return_value = {"nominatim_url": url}
        assert _hosted_url() == url
        clock.return_value += geocoding._SETTINGS_LIFETIME - 1
        assert _hosted_url() == url
        get.assert_called_once()
        clock.return_value += 1
        get.side_effect = requests.ConnectionError("Offline")
        assert _hosted_url() == url
        assert get.call_count == 2
        clock.return_value += geocoding._SETTINGS_LIFETIME
        get.side_effect = None
        get.return_value.json.return_value = {"nominatim_url": "https://example.com/"}
        assert _hosted_url() == "https://example.com"


def test_hosted_url_unavailable(monkeypatch):
    """Test that the default service is used if the settings file cannot be read."""
    with patch.object(
        geocoding.requests, "get", side_effect=requests.ConnectionError("Offline")
    ):
        assert _hosted_url() == geocoding._DEFAULT_URL
    monkeypatch.setattr(geocoding, "_hosted", None)
    with patch.object(geocoding.requests, "get", autospec=True) as get:
        get.return_value.raise_for_status.side_effect = requests.HTTPError("404")
        assert _hosted_url() == geocoding._DEFAULT_URL
