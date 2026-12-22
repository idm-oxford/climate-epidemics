"""Summaries of climate datasets for users of the climepi app to check."""

import html
from typing import Any

import numpy as np
import xarray as xr

from climepi.app._components import (
    format_latitude,
    format_longitude,
    format_point,
    listed,
)
from climepi.utils import list_non_bnd_data_vars

# Units of temperature in kelvin, and the units that models take temperature and
# precipitation to be in (the app does not convert units), as written by `units_key`.
KELVIN_UNITS = {"k", "kelvin", "kelvins", "degk", "degreek", "degreesk"}
_CELSIUS_UNITS = {
    *("°c", "℃", "c", "celsius", "degc", "degreec", "degreesc"),
    *("degcelsius", "degreecelsius", "degreescelsius"),
}
_MM_PER_DAY_UNITS = {
    *("mm/day", "mm/d", "mmperday"),
    *("mmday-1", "mmd-1", "mmday^-1", "mmd^-1", "mmday**-1", "mmd**-1"),
}
_MODEL_UNITS = {
    "temperature": ("°C", _CELSIUS_UNITS),
    "precipitation": ("mm/day", _MM_PER_DAY_UNITS),
}
# How dates are written at each temporal resolution.
_DATE_FORMATS = {"yearly": "%Y", "monthly": "%Y-%m", "daily": "%Y-%m-%d"}
_ENSEMBLE_LABELS = {
    "scenario": ("Scenario", "Scenarios"),
    "model": ("Climate model", "Climate models"),
    "realization": ("Realization", "Realizations"),
}


def units_key(units: Any) -> str:
    """Write units in lowercase without spaces or underscores, to compare them."""
    return str(units).lower().replace(" ", "").replace("_", "")


def climate_warning(ds: xr.Dataset) -> str:
    """
    Explain why models may not be able to use a climate dataset as it is.

    Parameters
    ----------
    ds : xarray.Dataset
        The climate data.

    Returns
    -------
    str
        A warning if there is no temperature variable, or if temperature or
        precipitation are in other units than models use, or else an empty string.
        Variables without units are not mentioned.
    """
    warnings = []
    if "temperature" not in ds.data_vars:
        warnings.append(
            "These data have no variable named temperature (in °C), which models need."
        )
    for name, (expected, keys) in _MODEL_UNITS.items():
        units = ds[name].attrs.get("units") if name in ds.data_vars else None
        if units and units_key(units) not in keys:
            warnings.append(
                f"Convert {name} to {expected} before running a model: it is in "
                f"{units}, and the app does not convert units."
            )
    return " ".join(warnings)


def load_point(ds: xr.Dataset) -> xr.Dataset:
    """
    Read the coordinates of data for a single place, which their summary shows.

    Parameters
    ----------
    ds : xarray.Dataset
        A dataset just opened, which is closed if its coordinates cannot be read.

    Returns
    -------
    xarray.Dataset
        The same dataset.
    """
    try:
        for name in ("lat", "lon"):
            if name in ds and ds[name].size == 1:
                ds[name].load()
    except BaseException:
        ds.close()
        raise
    return ds


def summarize_climate(ds: xr.Dataset, scope: dict[str, Any]) -> str:
    """
    Summarize the contents of a climate dataset, as HTML.

    Only coordinates and attributes are used, so no data are computed.

    Parameters
    ----------
    ds : xarray.Dataset
        The climate data. The coordinates of a single place should be in memory (see
        :func:`load_point`).
    scope : dict
        The temporal resolution and spatial extent of the data, as found for plots.

    Returns
    -------
    str
        A description list of the variables and units, times, places, scenarios,
        models and realizations.
    """
    variables = [
        f"{name} ({ds[name].attrs.get('units') or 'no units'})"
        for name in list_non_bnd_data_vars(ds)
    ]
    rows = {
        "Variable" if len(variables) == 1 else "Variables": listed(variables),
        "Time": _describe_time(ds, scope["temporal"]),
        "Area": _describe_area(ds, scope["spatial"]),
    }
    for dim, (singular, plural) in _ENSEMBLE_LABELS.items():
        values = _values(ds, dim)
        if values:
            rows[singular if len(values) == 1 else plural] = listed(values)
    # Names and units can come from the user's files, so show them as text.
    items = (
        f"<dt>{label}</dt><dd>{html.escape(text)}</dd>" for label, text in rows.items()
    )
    return f"<dl>{''.join(items)}</dl>"


def _values(ds: xr.Dataset, name: str) -> list[str]:
    # The values of a coordinate as text, or none if the data lack it.
    if name not in ds.dims and name not in ds.coords:
        return []
    return [str(value) for value in np.atleast_1d(ds[name].values).tolist()]


def _describe_time(ds: xr.Dataset, resolution: str) -> str:
    # The first and last times, resolution and number of time steps.
    time = ds.indexes["time"]
    if time.size == 1 and "time_bnds" not in ds:
        # The resolution of a single time is unknown (and taken to be yearly in plots).
        return f"{time[0].strftime(_DATE_FORMATS['daily'])} (1 time step)"
    first, last = (
        date.strftime(_DATE_FORMATS[resolution]) for date in (time.min(), time.max())
    )
    dates = first if first == last else f"{first} to {last}"
    steps = "1 time step" if time.size == 1 else f"{time.size} time steps"
    return f"{dates}, {resolution} ({steps})"


def _describe_area(ds: xr.Dataset, extent: str) -> str:
    # The size and limits of a grid, or the place or places of other data.
    if extent == "grid":
        lat = ds.lat.values
        return (
            f"{lat.size} × {ds.lon.size} grid (latitude × longitude), "
            f"{format_latitude(lat.min())} to {format_latitude(lat.max())}, "
            f"{_describe_longitudes(ds.lon.values)}"
        )
    names = _values(ds, "location")
    if len(names) > 1:
        return listed(names)
    if "lat" not in ds:
        return names[0] if names else "One place (no coordinates)"
    point = format_point(ds.lat.item(), (ds.lon.item() + 180) % 360 - 180)
    return f"{names[0]} ({point})" if names else point


def _describe_longitudes(longitudes: np.ndarray) -> str:
    # The western and eastern limits of a grid, on either side of the largest gap between
    # its longitudes going round the globe, unless they are evenly spaced all the way.
    # Small integer types could not hold 360, or negative values.
    lon = np.unique(longitudes.astype(float) % 360)
    gaps = np.diff(lon, append=lon[0] + 360)
    if lon.size > 1 and gaps.max() < 1.5 * np.median(gaps):
        return "all longitudes"
    east = int(gaps.argmax())
    west = (east + 1) % lon.size
    return " to ".join(
        format_longitude((lon[edge] + 180) % 360 - 180) for edge in (west, east)
    )
