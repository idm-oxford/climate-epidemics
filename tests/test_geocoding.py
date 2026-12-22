"""Unit tests for the _geocoding module of the climepi package."""

import re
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
    GeocoderServiceError,
    GeocoderTimedOut,
)
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

import climepi._geocoding as geocoding

# The original functions, which are replaced in tests (see conftest.py).
_cache_dir = geocoding._cache_dir
_hosted_url = geocoding._hosted_url
_nominatim_geocode = Nominatim.geocode


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Forget earlier searches, and do not wait between requests."""
    monkeypatch.setattr(geocoding, "_geocode", None)
    monkeypatch.setattr(geocoding, "_refusal", None)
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


def test_initialize_geocode(monkeypatch):
    """Test that requests are spaced out, and identify climepi and its version."""
    monkeypatch.undo()
    monkeypatch.setattr(geocoding, "_geocode", None)
    monkeypatch.setattr(geocoding, "_hosted_url", lambda: geocoding._DEFAULT_URL)
    with patch.object(geocoding, "Nominatim", wraps=Nominatim) as geocoder:
        geocoding._initialize_geocode()
        limiter = geocoding._geocode
        geocoding._initialize_geocode()
    assert isinstance(limiter, RateLimiter)
    assert geocoding._geocode is limiter
    assert limiter.min_delay_seconds == 1.5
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
def test_geocode_refused(search, monkeypatch, error, pause):
    """Test that no requests are sent for some time after one is refused."""
    clock = MagicMock(return_value=1000)
    monkeypatch.setattr(geocoding, "time", SimpleNamespace(monotonic=clock))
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
    if variable is None:
        monkeypatch.setattr(geocoding, "_hosted_url", lambda: None)
    else:
        monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", variable)
    with pytest.raises(GeocoderServiceError, match="turned off"):
        geocoding.geocode("Lords")
    search.assert_not_called()


def test_geocode_other_service(search, monkeypatch):
    """Test using another Nominatim service, set by the environment variable."""
    monkeypatch.setenv("CLIMEPI_NOMINATIM_URL", "http://localhost:8080/nominatim/")
    geocoding.geocode("Lords")
    geocoder = search.call_args.args[0]
    assert geocoder.api == "http://localhost:8080/nominatim/search"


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


def test_hosted_url_unavailable():
    """Test that the default service is used if the settings file cannot be read."""
    with patch.object(
        geocoding.requests, "get", side_effect=requests.ConnectionError("Offline")
    ):
        assert _hosted_url() == geocoding._DEFAULT_URL
    with patch.object(geocoding.requests, "get", autospec=True) as get:
        get.return_value.raise_for_status.side_effect = requests.HTTPError("404")
        assert _hosted_url() == geocoding._DEFAULT_URL
