"""
Module for geocoding addresses using the Nominatim geocoder.

The public Nominatim service runs on donated servers, and its usage policy
(https://operations.osmfoundation.org/policies/nominatim/) applies to climepi: requests
identify climepi, are spaced out and are not repeated, places found are saved, and the
service can be switched without updating climepi (see _service_url).
"""

import contextlib
import hashlib
import json
import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

# Lazy imports (PEP 810) on Python 3.15+; no-op on earlier versions.
__lazy_modules__ = [
    "geopy",
    "geopy.exc",
    "geopy.extra.rate_limiter",
    "geopy.geocoders",
    "pooch",
    "requests",
]

import pooch
import requests
from geopy import Location
from geopy.exc import (
    ConfigurationError,
    GeocoderAuthenticationFailure,
    GeocoderInsufficientPrivileges,
    GeocoderRateLimited,
    GeocoderServiceError,
)
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

from climepi import _version

_LOGGER = logging.getLogger(__name__)
_REPOSITORY_URL = "https://github.com/idm-oxford/climate-epidemics"
_DEFAULT_URL = "https://nominatim.openstreetmap.org"
# A file kept by the project that names the service every copy of climepi uses, so that
# the service can be switched at OpenStreetMap's request without a software update.
_SETTINGS_URL = "https://idm-oxford.github.io/climate-epidemics/place-search.json"
_URL_VARIABLE = "CLIMEPI_NOMINATIM_URL"
# The policy allows at most one request per second.
_MIN_DELAY = 1.5
# How long no requests are sent after the service refuses one, in seconds. Blocks are
# lifted after some hours of inactivity.
_BLOCKED_PAUSE = 3 * 60 * 60
_RATE_LIMITED_PAUSE = 60

_geocode: None | RateLimiter = None
_geocode_lock = threading.Lock()
# When requests can be sent again after a refusal (in time.monotonic() seconds), and the
# error to raise until then.
_refusal: tuple[float, GeocoderServiceError] | None = None


@lru_cache(maxsize=1)
def _cache_dir() -> Path:
    # Get the folder in which places found are saved.
    return Path(pooch.os_cache("climepi")) / "places"


def _check_url(url: Any, schemes: tuple[str, ...]) -> str:
    # Return the URL of a service if it is valid, and raise a ValueError otherwise.
    parsed = urlparse(url) if isinstance(url, str) else None
    if parsed is None or parsed.scheme not in schemes or not parsed.netloc:
        raise ValueError(f"Not a valid {' or '.join(schemes)} URL: {url!r}.")
    return url


def _hosted_url() -> str | None:
    # Get the URL of the service from the project's settings file (None if place search
    # is turned off), or the default if the file cannot be read.
    try:
        response = requests.get(_SETTINGS_URL, timeout=3)
        response.raise_for_status()
        url = response.json()["nominatim_url"]
        return None if url is None else _check_url(url, ("https",))
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        _LOGGER.info("Using the default geocoding service: %s", exc)
        return _DEFAULT_URL


def _service_url() -> str | None:
    # Get the URL of the Nominatim service to use, or None if place search is turned
    # off. The environment variable takes precedence over the project's settings file.
    url = os.environ.get(_URL_VARIABLE, "").strip()
    if not url:
        return _hosted_url()
    if url.lower() == "off":
        return None
    try:
        return _check_url(url, ("https", "http"))
    except ValueError as exc:
        raise ConfigurationError(f"{_URL_VARIABLE} is not valid. {exc}") from exc


def _initialize_geocode() -> None:
    global _geocode
    with _geocode_lock:
        if _geocode is not None:
            return
        url = _service_url()
        if url is None:
            raise GeocoderServiceError(
                "Searching for places by name is turned off. Provide coordinates "
                "instead."
            )
        scheme, domain = url.split("://", 1)
        geocoder = Nominatim(
            user_agent=f"climepi/{_version.get_version_dict()['version']} "
            f"(+{_REPOSITORY_URL})",
            scheme=scheme,
            domain=domain,
            timeout=10,
        )

        def request(query: str, **kwargs: Any) -> Location | None:
            # Send a request, unless the service has recently refused one. This is
            # checked once a request's turn comes, to stop those already waiting.
            global _refusal
            if _refusal is not None and time.monotonic() < _refusal[0]:
                error = _refusal[1]
                raise type(error)(
                    f"Not searching for {query!r}, as the geocoding service recently "
                    f"refused a request ({error}). Try again later, or provide "
                    "coordinates."
                )
            try:
                return geocoder.geocode(query, **kwargs)
            except (
                GeocoderAuthenticationFailure,
                GeocoderInsufficientPrivileges,
            ) as exc:
                _refusal = (time.monotonic() + _BLOCKED_PAUSE, exc)
                raise
            except GeocoderRateLimited as exc:
                pause = max(exc.retry_after or 0, _RATE_LIMITED_PAUSE)
                _refusal = (time.monotonic() + pause, exc)
                raise

        # Failed requests are not repeated, as that could prolong a block, and errors
        # are raised: by default, they are returned as if no place was found.
        _geocode = RateLimiter(
            request,
            min_delay_seconds=_MIN_DELAY,
            max_retries=0,
            swallow_exceptions=False,
        )


def _read_place(path: Path) -> Location | None:
    # Read a place saved earlier, or return None if there is no (valid) file.
    try:
        place = json.loads(path.read_text(encoding="utf-8"))
        point = (float(place["latitude"]), float(place["longitude"]))
        return Location(place["address"], point, place["raw"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_place(path: Path, query: str, place: Location) -> None:
    # Save a place found, for this and other processes. The file is moved into place
    # once written, so that others do not read part of it. Places are still found if
    # the folder cannot be written.
    contents = {
        "query": query,
        "address": place.address,
        "latitude": place.latitude,
        "longitude": place.longitude,
        "raw": place.raw,
    }
    partial = path.with_name(f"{path.stem}-{uuid4().hex}.tmp")
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            partial.write_text(json.dumps(contents), encoding="utf-8")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


@lru_cache(maxsize=1000, typed=True)
def _search(query: str, **kwargs: Any) -> Location | None:
    # Find a place, among those saved earlier or else with the geocoding service.
    # Searches that find no place are remembered in memory only (as OpenStreetMap may
    # add it), and those that fail are not remembered.
    key = repr((query, sorted(kwargs.items())))
    path = _cache_dir() / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
    place = _read_place(path)
    if place is None:
        _initialize_geocode()
        assert _geocode is not None, "Geocode service is not initialized."
        place = _geocode(query, **kwargs)
        if place is not None:
            _save_place(path, query, place)
    return place


def geocode(query: str, **kwargs: Any) -> Location:
    """
    Geocode an address using the Nominatim geocoder.

    Uses OpenStreetMap data (https://openstreetmap.org/copyright). Always returns
    a single :class:`geopy.Location`; passing ``exactly_one=False`` is rejected,
    and unresolved queries raise :class:`ValueError`.

    By default, queries are sent to OpenStreetMap's public Nominatim service, whose
    usage policy (https://operations.osmfoundation.org/policies/nominatim/) does not
    allow bulk or systematic geocoding. Places found are saved in the OS cache
    directory, and are not requested again. No requests are sent for some time after
    the service refuses one. The ``CLIMEPI_NOMINATIM_URL`` environment variable sets
    another Nominatim service to use, or turns geocoding off if it is ``off``.

    Parameters
    ----------
    query : str
        Query string passed to the Nominatim.geocode method (see
        https://geopy.readthedocs.io/en/stable/#geopy.geocoders.Nominatim.geocode).
    **kwargs:
        Additional keyword arguments passed to the Nominatim.geocode method.

    Returns
    -------
    geopy.Location:
        Return value of the Nominatim.geocode method (see the link above).

    Raises
    ------
    ValueError
        If ``exactly_one=False`` is passed, or if the query cannot be resolved.
    geopy.exc.GeocoderServiceError
        If the geocoder is unavailable, refuses the request or is turned off.
    geopy.exc.ConfigurationError
        If ``CLIMEPI_NOMINATIM_URL`` is not valid.
    """
    if kwargs.get("exactly_one", True) is False:
        raise ValueError(
            "geocode() always returns a single Location; "
            "'exactly_one=False' is not supported."
        )
    place = _search(query, **kwargs)
    if place is None:
        raise ValueError(f"Could not geocode query {query!r}.")
    return place
