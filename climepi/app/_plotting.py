"""Plot settings, plot generation and the plot view of the climepi app."""

import asyncio
import html
import io
import itertools
import re
from collections.abc import Callable
from datetime import timedelta
from functools import partial
from threading import Lock
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import panel as pn
import param
import xarray as xr
from panel.layout.base import ListLike

from climepi._core import ClimEpiDatasetAccessor  # noqa
from climepi._xcdat import _infer_freq
from climepi.app._background import SessionTask
from climepi.app._code import Call, Format, Loop, PlotRecipe, PlotRecord, Variable
from climepi._ensemble_stats import (
    _DEFAULT_POLYFIT_DEG,
    _resolve_internal_variability_method,
)
from climepi.app._components import (
    CONTROL_HELP,
    LINK_CSS,
    OPENSTREETMAP_CREDIT,
    Checklist,
    explain_incomplete,
    incomplete_periods_note,
    LargeFileDownload,
    PlaceFinder,
    StatusMessage,
    find_place,
    format_point,
    parameter_controls,
)
from climepi.utils import list_non_bnd_data_vars

# HoloViews and geoviews may not be thread-safe, so sessions draw one plot at a time.
_RENDER_LOCK = Lock()
_ENSEMBLE_DIMS = ("scenario", "model", "realization")
_DIM_NOUNS = {"scenario": "scenarios", "model": "models", "realization": "realizations"}
# How the scenarios, models or realizations selected are shown: pooled (in an
# uncertainty interval, a decomposition or an ensemble statistic) or each separately.
_POOLED = "<pooled>"
_SEPARATE = "<separate>"
_MODE_LABELS = {
    "time series": {"Uncertainty interval": _POOLED, "Separate lines": _SEPARATE},
    "variance decomposition": {"Variance decomposition": _POOLED},
    "map": {"Ensemble statistic": _POOLED, "Separate maps": _SEPARATE},
}
_ENSEMBLE_STATS = ["mean", "std", "var", "lower", "upper"]
_DEFAULT_UNCERTAINTY_LEVEL = 90
_DIFFERENCE = "difference between years"
# Groups plotted separately are told apart by line style if there are this few.
_LINE_STYLES = ("solid", "dashed", "dotted", "dashdot")
_TRAJECTORY_COLOR = "#1759a6"
# Separately plotted groups are colored by the uncertainty source of each band (with
# line styles telling a few groups apart), or each in its own color.
_BY_SOURCE = "source"
_BY_GROUP = "group"
_GROUP_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
_TIME_AXIS = {"responsive": True, "height": 340}
# Maps keep their aspect ratio, so they are sized by the height of the map itself.
_MAP_SIZE = {"frame_height": 340}
# Space between the edges of an options card and its contents.
_CARD_CONTENT_MARGIN = (4, 12, 12, 12)
_FULL = "Full"
_CUSTOM = "Custom"
_AUTOMATIC = "Automatic"
# The automatic color range of maps leaves out values south of this latitude, so that
# Antarctica does not stretch the colors of, e.g., temperature maps.
_COLOR_RANGE_MIN_LAT = -60
_COLORMAPS = [
    _AUTOMATIC,
    "viridis",
    "plasma",
    "cividis",
    "magma",
    "Blues",
    "YlOrRd",
    "RdBu_r",
    "coolwarm",
    "BrBG",
]
# Settings that need the plot to be generated again, and display options that only
# change how the generated data are drawn.
_SETTINGS = (
    "plot_type",
    "data_var",
    "location_string",
    "location_selection",
    "temporal_scope",
    "year_range",
    *_ENSEMBLE_DIMS,
    *(f"{dim}_mode" for dim in _ENSEMBLE_DIMS),
    "ensemble_stat",
    "uncertainty_level",
    "fit_trend",
)
_DISPLAY_OPTIONS = (
    "group_colors",
    "color_range",
    "color_min",
    "color_max",
    "colormap",
    "mask_ocean",
    "mask_lakes",
    "y_min",
    "y_max",
)


def _get_scope_dict(ds_in: xr.Dataset) -> dict[str, str]:
    # Data without latitude and longitude (e.g. a time series read from a CSV file)
    # are for a single place.
    spatial_coords = [ds_in[coord] for coord in ("lat", "lon") if coord in ds_in]
    if (
        not ds_in.sizes.get("time")
        or len(spatial_coords) == 1
        or any(not coord.size for coord in spatial_coords)
    ):
        raise ValueError(
            "Climate data must have a nonempty time coordinate, and nonempty latitude "
            "and longitude coordinates if either is present."
        )
    if not list_non_bnd_data_vars(ds_in):
        raise ValueError("No climate or suitability variables found in the dataset.")
    if ds_in.sizes["time"] == 1 and "time_bnds" in ds_in:
        # A subset can have just one timestep. Its bounds still give the resolution.
        temporal_scope_xcdat = _infer_freq(ds_in.time_bnds.isel(time=0))
    elif ds_in.sizes["time"] == 1:
        temporal_scope_xcdat = "year"
    else:
        temporal_scope_xcdat = _infer_freq(ds_in.time)
    xcdat_freq_map = {"year": "yearly", "month": "monthly", "day": "daily"}
    if temporal_scope_xcdat not in xcdat_freq_map:
        raise ValueError("Plotting requires daily, monthly or yearly data.")
    temporal_scope = xcdat_freq_map[temporal_scope_xcdat]
    if ds_in.sizes["time"] > 1:
        # Check the typical step, since, e.g., weekly data are inferred to be daily.
        # Yearly data may skip years.
        step = np.median(
            np.diff(ds_in.time.values).astype("timedelta64[ns]")
        ) / np.timedelta64(1, "D")
        low, high = {"daily": (0.9, 1.1), "monthly": (27, 32), "yearly": (359, np.inf)}[
            temporal_scope
        ]
        if not low <= step <= high:
            raise ValueError(
                "Plotting requires daily, monthly or yearly data, but these data are "
                f"about every {step:.0f} days."
            )
    spatial_scope = (
        "single"
        if all(coord.size == 1 for coord in spatial_coords)
        else "list"
        if "location" in ds_in.dims
        else "grid"
    )
    return {
        "temporal": temporal_scope,
        "spatial": spatial_scope,
        **{
            label: "multiple" if ds_in.sizes.get(dim, 0) > 1 else "single"
            for label, dim in (
                ("ensemble", "realization"),
                ("scenario", "scenario"),
                ("model", "model"),
            )
        },
    }


def _check_in_grid(grid: xr.Dataset, cell: xr.Dataset, point: Any) -> None:
    # Refuse a place further from the grid cell selected for it than the grid's reach
    # (see _grid_reach), in latitude or longitude, since it is outside the area of the
    # data (e.g. of a regional grid), whose nearest cell would be plotted.
    lat_gap = abs(point.latitude - cell.lat.item())
    lon_gap = abs((point.longitude - cell.lon.item() + 180) % 360 - 180)
    if lat_gap > _grid_reach(grid, "lat") or lon_gap > _grid_reach(grid, "lon"):
        place = point.address or format_point(point.latitude, point.longitude)
        raise ValueError(
            f"The place found ({place}) is outside the area of these data."
        )


def _grid_reach(grid: xr.Dataset, axis: str) -> float:
    # How far a place can be from the center of the nearest grid cell, along the
    # latitude or longitude axis, and still be in the area of the data. This is the
    # grid's spacing: the largest gap between neighboring latitudes, or between
    # longitudes going round the globe, leaving out the gap outside a region. A single
    # latitude or longitude reaches the width of its cell, from its bounds if given, and
    # any distance otherwise.
    values = grid[axis].values % 360 if axis == "lon" else grid[axis].values
    values = np.sort(values)
    if values.size > 1 and axis == "lat":
        return float(np.diff(values).max())
    if values.size > 1:
        return float(np.sort(np.diff(values, append=values[0] + 360))[-2])
    bounds_name = grid[axis].attrs.get("bounds", f"{axis}_bnds")
    if bounds_name not in grid:
        return np.inf
    lower, upper = grid[bounds_name].values.ravel()[:2]
    width = upper - lower
    return float(abs(width) if axis == "lat" else width % 360 or 360)


def _check_standard_dates(time: xr.DataArray) -> None:
    # Refuse dates missing from the standard calendar (e.g. 30 February in a 360-day
    # calendar), which Bokeh cannot draw on a time axis.
    year, month, day = time.dt.year, time.dt.month, time.dt.day
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    if ((month == 2) & ((day > 29) | ((day == 29) & ~leap))).any():
        raise ValueError(
            f"These data, in a {time.dt.calendar} calendar, have dates that the "
            "standard calendar lacks (e.g. 30 February), which plots over time cannot "
            "show. Choose a coarser temporal resolution."
        )


class _PlotOutput(NamedTuple):
    """A plot drawn, and a record of how it was made."""

    view: pn.viewable.Viewable
    record: PlotRecord


def _get_view_func(plotter: "_Plotter", display: dict[str, Any]) -> _PlotOutput:
    # Prepare the plotter's data (the first time only) and draw the plot.
    plotter.prepare()
    return plotter.render(display)


def _ordinal(number: float) -> str:
    # Write a number as an ordinal, e.g. 1st, 22nd, 83rd, 12th, or 2.5th.
    text = f"{number:g}"
    if not float(number).is_integer():
        return f"{text}th"
    whole = int(number)
    if whole % 100 in (11, 12, 13):
        return f"{text}th"
    return text + {1: "st", 2: "nd", 3: "rd"}.get(whole % 10, "th")


def _squared_units(units: str) -> str:
    # Write units squared: each unit of a ratio of single units (e.g. °C², mm²/day²),
    # or else the whole in brackets (e.g. (kg m-2 s-1)²).
    parts = units.split("/")
    if all(re.fullmatch(r"[^\s*^.\d+-]+", part) for part in parts):
        return "/".join(f"{part}²" for part in parts)
    return f"({units})²"


_CAPITALIZED_LABEL_CSS = """
    label { display: inline-block; }
    label::first-letter { text-transform: uppercase; }
"""


def _style_plot_widgets(widget_box: ListLike) -> None:
    # Show the chart's dimension selectors as a wrapping row of compact controls.
    widget_box.param.update(
        margin=(12, 0, 0, 0),
        stylesheets=[":host { flex-wrap: wrap; gap: 4px 16px; }"],
    )
    for widget in widget_box:
        # The pane matches widgets to dimensions by label, so capitalize the
        # dimension name (e.g. "example model") for display only.
        widget.stylesheets = [*widget.stylesheets, _CAPITALIZED_LABEL_CSS]
        if isinstance(widget, pn.widgets.Select):
            widget.width = 200


class _Plotter:
    """
    Prepare data for a plot, then draw it with the chosen display options.

    Each step is recorded as a method call, so that the plot can be reproduced in
    code.
    """

    def __init__(self, ds_in: xr.Dataset, plot_settings: dict[str, Any]) -> None:
        if plot_settings["plot_type"] not in _MODE_LABELS:
            raise ValueError(f"Unsupported plot type: {plot_settings['plot_type']}")
        self.plot_type: str = plot_settings["plot_type"]
        self.steps: list[Call] = []
        self._settings = plot_settings
        self._scope = _get_scope_dict(ds_in)
        self._ds = ds_in
        self._prepared = False
        # Full address found when a typed location is geocoded (empty if coordinates are
        # typed).
        self._address = ""
        # Coordinates of the grid cell plotted for a typed location.
        self._cell = ""
        # Note on years or months left out of averages for being incomplete.
        self._incomplete = ""
        # Dimensions with several values that are pooled or plotted separately, and
        # how internal variability is characterized.
        self._pooled: list[str] = []
        self._separate: list[str] = []
        self._method = "direct"

    def prepare(self) -> None:
        """Select and process the data to plot, unless this has been done."""
        if self._prepared:
            return
        data_var = self._settings["data_var"]
        bounds = [
            name for name in ("lat_bnds", "lon_bnds", "time_bnds") if name in self._ds
        ]
        self._call("__getitem__", [data_var, *bounds])
        self._select_location()
        self._select_years()
        for dim in _ENSEMBLE_DIMS:
            self._select_values(dim)
        self._average_in_time()
        if self.plot_type != "map":
            _check_standard_dates(self._ds.time)
        self._group_ensemble()
        self._call("compute")
        if not np.isfinite(self._ds[data_var]).any().item():
            raise ValueError(
                "This selection has no data to plot. Try a different location or "
                "year range."
            )
        self._prepared = True

    @property
    def data_file_name(self) -> str:
        """Return a file name for the plotted data: CSV, or NetCDF for maps."""
        return "climepi_plot_data." + ("nc" if self.plot_type == "map" else "csv")

    def data_file(self) -> bytes:
        """
        Return the data passed to the plotting function, as saved in a file.

        Maps are saved as NetCDF. The data of other plots, which are for one place or
        a list of places, are saved as a CSV table, leaving out bounds.
        """
        data = self._ds
        if self.plot_type == "map":
            return bytes(data.to_netcdf(engine="h5netcdf"))
        bounds = [name for name in data.data_vars if "bnds" in data[name].dims]
        return data.drop_vars(bounds).to_dataframe().to_csv().encode()

    @property
    def decomposes_uncertainty(self) -> bool:
        """Whether the plot shows uncertainty by source, computed from its data."""
        if self.plot_type == "map" or self._ds.sizes.get("time", 0) == 1:
            return False
        return bool(self._pooled) or self._method != "direct"

    @property
    def uncertainty_file_name(self) -> str:
        """Return a file name for the uncertainty results plotted."""
        if self.plot_type == "variance decomposition":
            return "climepi_variance_decomposition.csv"
        return "climepi_uncertainty_intervals.csv"

    def uncertainty_file(self) -> bytes:
        """
        Return the uncertainty by source shown in the plot, as a CSV table.

        The table has the limits of uncertainty intervals, or the variance from each
        source and its fraction of the total, for each group plotted separately.
        """
        tables = [
            self._uncertainty_results(self._ds.sel(group))
            # Name the group, which the results leave out.
            .expand_dims({dim: [value] for dim, value in group.items()})
            .to_dataframe()
            for group in self._groups()
        ]
        return pd.concat(tables).to_csv().encode()

    def _uncertainty_results(self, ds: xr.Dataset) -> xr.Dataset:
        # The uncertainty by source in a group's data, with a variable for each level
        # of the intervals, or for each source's variance and fraction of the total.
        data_var = self._settings["data_var"]
        if self.plot_type == "time series":
            intervals = ds.climepi.uncertainty_interval_decomposition(
                data_var,
                internal_variability_method=self._method,
                **self._uncertainty_level(),
            )
            return intervals[data_var].to_dataset(dim="level")
        results = {}
        for name, fraction in (("variance", False), ("fraction", True)):
            decomposition = ds.climepi.variance_decomposition(
                data_var, fraction=fraction, internal_variability_method=self._method
            )[data_var]
            for source in decomposition.source.values:
                results[f"{source}_{name}"] = decomposition.sel(
                    source=source, drop=True
                )
        return xr.Dataset(results)

    def render(self, display: dict[str, Any]) -> _PlotOutput:
        """Draw the prepared data with the given display options."""
        recipe = {
            "map": self._map_recipe,
            "time series": self._time_series_recipe,
            "variance decomposition": self._variance_recipe,
        }[self.plot_type](display)
        with _RENDER_LOCK:
            plot = recipe.apply(self._ds)
        pane = pn.pane.HoloViews(
            plot,
            center=True,
            widget_location="bottom",
            widget_layout=pn.Row,
            linked_axes=False,
            sizing_mode="stretch_width",
        )
        _style_plot_widgets(pane.widget_box)
        view = cast(pn.viewable.Viewable, pane.layout)
        # Show the match for a typed location, and the grid cell plotted for it, so a
        # user can check that it is the intended place.
        notes = []
        if self._address:
            notes.append(
                f"Location found: {html.escape(self._address)} ({OPENSTREETMAP_CREDIT})"
            )
        if self._cell:
            notes.append(f"Grid cell plotted: {html.escape(self._cell)}")
        if self._incomplete:
            notes.append(html.escape(self._incomplete))
        if notes:
            caption = pn.pane.HTML(
                "<br>".join(notes),
                margin=(8, 0, 0, 0),
                styles=CONTROL_HELP,
                stylesheets=[LINK_CSS],
                sizing_mode="stretch_width",
            )
            view = pn.Column(view, caption, margin=0, sizing_mode="stretch_width")
        return _PlotOutput(view, PlotRecord(tuple(self.steps), recipe))

    def _call(self, method: str, *args: Any, **kwargs: Any) -> None:
        # Apply a step to the data, and record it.
        call = Call(method, args, kwargs)
        self._ds = call.apply(self._ds)
        self.steps.append(call)

    def _select_location(self) -> None:
        # Select the location plotted, geocoding a typed name, unless mapping.
        spatial = self._scope["spatial"]
        if self.plot_type == "map" or spatial == "single":
            return
        if spatial == "list":
            location = self._settings["location_selection"]
            if location != "all":
                self._call("sel", location=location)
            return
        name = self._settings["location_string"].strip()
        if not name:
            raise ValueError("Enter a location for this plot.")
        # Geocode here, so that the code selects the same point without doing so.
        point = find_place(name)
        grid = self._ds
        self._call("climepi.sel_geo", name, lon=point.longitude, lat=point.latitude)
        _check_in_grid(grid, self._ds, point)
        self._address = point.address
        # Name the grid cell plotted, with its longitude from -180 to 180.
        self._cell = format_point(
            self._ds.lat.item(), (self._ds.lon.item() + 180) % 360 - 180
        )

    def _select_values(self, dim: str) -> None:
        # Select the scenarios, models or realizations chosen (all if None), keeping
        # their order in the data. A single value is selected without its dimension.
        chosen = self._settings[dim]
        if self._ds.sizes.get(dim, 1) <= 1 or chosen is None:
            return
        values = [value for value in self._ds[dim].values.tolist() if value in chosen]
        if not values:
            raise ValueError(f"Select at least one of the {_DIM_NOUNS[dim]}.")
        if len(values) == 1:
            self._call("sel", **{dim: values[0]})
        elif len(values) < self._ds.sizes[dim]:
            self._call("sel", **{dim: values})

    def _select_years(self) -> None:
        # Select the years plotted, or the two years compared.
        start, end = self._settings["year_range"]
        if self._settings["temporal_scope"] != _DIFFERENCE:
            self._call("sel", time=slice(str(start), str(end)))
            return
        years = self._ds.time.dt.year.values
        if start == end or start not in years or end not in years:
            raise ValueError(
                "Choose two different years in the dataset to plot the difference "
                "between them."
            )
        self._call("isel", time=Call("time.dt.year.isin", ([start, end],)))

    def _average_in_time(self) -> None:
        # Average to the temporal resolution plotted, or difference two years.
        temporal_scope = self._settings["temporal_scope"]
        base = self._scope["temporal"]
        if temporal_scope == _DIFFERENCE:
            if base != "yearly":
                self._average_to("yearly")
                if self._ds.sizes["time"] < 2:
                    raise ValueError(
                        f"{self._incomplete} Choose two years the data cover fully."
                    )
            if "time_bnds" in self._ds:
                self._call("drop_vars", "time_bnds")
            if self._ds[self._settings["data_var"]].dtype == bool:
                # Subtract booleans (e.g. whether each year is suitable) as 0 and 1.
                # The other variables left are latitude and longitude bounds.
                self._call("astype", "float64")
            self._call("diff", "time")
            self._call("squeeze", "time", drop=True)
        elif temporal_scope != base:
            self._average_to(temporal_scope)

    def _average_to(self, temporal_scope: str) -> None:
        # Average to yearly or monthly values, leaving out years or months that the
        # data do not fully cover, and note which.
        method = {"yearly": "yearly_average", "monthly": "monthly_average"}
        before = self._periods(temporal_scope)
        try:
            self._call(f"climepi.{method[temporal_scope]}", drop_incomplete=True)
        except ValueError as exc:
            raise explain_incomplete(exc) from exc
        self._incomplete = incomplete_periods_note(
            before, self._periods(temporal_scope)
        )

    def _periods(self, temporal_scope: str) -> set[str]:
        # The years (e.g. "2001") or months (e.g. "2001-02") of the data.
        time = self._ds.time.dt
        if temporal_scope == "yearly":
            return {str(year) for year in time.year.values}
        return {
            f"{year}-{month:02d}"
            for year, month in zip(time.year.values, time.month.values, strict=True)
        }

    def _group_ensemble(self) -> None:
        # Find which dimensions are pooled or plotted separately (maps show scenarios
        # and models separately), and whether internal variability is estimated from
        # a trend fitted to a single realization, as climepi does by default (only
        # for yearly data, which have no seasonal cycle).
        varying = [dim for dim in _ENSEMBLE_DIMS if self._ds.sizes.get(dim, 1) > 1]
        pooled = {
            dim
            for dim in varying
            if self._settings[f"{dim}_mode"] == _POOLED
            and (self.plot_type != "map" or dim == "realization")
        }
        self._pooled = [dim for dim in varying if dim in pooled]
        self._separate = [dim for dim in varying if dim not in pooled]
        if self._settings["temporal_scope"] == "yearly" and self._settings["fit_trend"]:
            self._method = _resolve_internal_variability_method(
                self._ds, None, deg=_DEFAULT_POLYFIT_DEG
            )
        if self.plot_type == "map" and "realization" not in self._separate:
            self._summarize_realizations()
        if (
            self.plot_type == "map"
            and self._settings["temporal_scope"] == "yearly"
            and "time" in self._ds.dims
        ):
            # Label the maps of each year by the year, rather than mid-year dates.
            self._call("assign_coords", time=Call("time.dt.year", call=False))

    def _summarize_realizations(self) -> None:
        # Map an ensemble statistic of the realizations.
        stat = self._settings["ensemble_stat"]
        if "realization" in self._pooled or self._method == "polyfit":
            self._call(
                "climepi.ensemble_stats",
                internal_variability_method=self._method,
                **self._uncertainty_level(),
            )
            self._call("sel", stat=stat)
        elif stat != "mean" and self._settings["temporal_scope"] == _DIFFERENCE:
            raise ValueError(
                "With one realization, statistics other than the mean are estimated "
                "from a trend over time, so cannot be mapped for a difference between "
                "years. Map the mean instead."
            )
        elif stat != "mean":
            raise ValueError(
                "With one realization, statistics other than the mean are estimated "
                "from a trend, which needs yearly data with more than "
                f"{_DEFAULT_POLYFIT_DEG + 1} years (see Advanced options)."
            )
        elif "realization" in self._ds.dims:
            self._call("squeeze", "realization", drop=True)

    def _uncertainty_level(self) -> dict[str, Any]:
        # The uncertainty level argument, unless it is climepi's default.
        level = self._settings["uncertainty_level"]
        return (
            {} if level == _DEFAULT_UNCERTAINTY_LEVEL else {"uncertainty_level": level}
        )

    def _groups(self) -> list[dict[str, Any]]:
        # Combinations of the values of the dimensions plotted separately.
        values = [self._ds[dim].values.tolist() for dim in self._separate]
        return [
            dict(zip(self._separate, combination, strict=True))
            for combination in itertools.product(*values)
        ]

    def _time_series_options(
        self, display: dict[str, Any], legend: bool = False
    ) -> list[Call]:
        # Options of a time series: its title (the place, if one is plotted), y-axis
        # range and legend position.
        options: dict[str, Any] = {}
        if legend:
            options["legend_position"] = "top_left"
        coords = self._ds.coords
        location = coords.get("location")
        if location is not None and location.size == 1:
            options["title"] = str(location.item())
        elif all(name in coords and coords[name].size == 1 for name in ("lat", "lon")):
            options["title"] = format_point(coords["lat"].item(), coords["lon"].item())
        low, high = display["y_min"], display["y_max"]
        if low is not None and high is not None and not low < high:
            raise ValueError("Enter a y-axis minimum below the maximum.")
        if (low, high) != (None, None):
            options["ylim"] = (low, high)
        return [Call("opts", kwargs=options)] if options else []

    def _time_series_recipe(self, display: dict[str, Any]) -> PlotRecipe:
        # Draw uncertainty bands, means and example trajectories, or lines, over time.
        post = self._time_series_options(display)
        if self._ds.sizes.get("time", 0) == 1:
            # Bokeh can leave a datetime scatter's range collapsed to the point, so the
            # app widens it (only for display, as dates are not written as code).
            timestamp = self._ds.indexes["time"][0]
            days = {"daily": 1, "monthly": 31, "yearly": 365}
            span = timedelta(days=days[self._settings["temporal_scope"]] / 2)
            marker: dict[str, Any] = {"size": 81}
            xlim = (timestamp - span, timestamp + span)
            # Each value pooled is drawn as a point (rather than chosen with a widget),
            # in a color for each group plotted separately.
            points: dict[str, Any] = {"groupby": []} if self._pooled else {}
            if self._separate:
                points["by"] = self._separate
                if len(self._groups()) > len(_GROUP_COLORS):
                    points["legend"] = False
            else:
                marker["color"] = _TRAJECTORY_COLOR
            plot = Call(
                "climepi.plot_time_series",
                kwargs={**points, **marker},
                display_kwargs={**_TIME_AXIS, "xlim": xlim},
            )
            return PlotRecipe([[plot]], post=post)
        by_group = display["group_colors"] == _BY_GROUP
        looks = _GROUP_COLORS if by_group else _LINE_STYLES
        groups = self._groups()
        # A few separate groups are told apart by line style or color, and many are
        # drawn alike (or in repeating colors), without a legend entry each.
        few = len(groups) <= len(looks)
        if not self.decomposes_uncertainty:
            if not self._separate:
                plot = Call("climepi.plot_time_series", display_kwargs=_TIME_AXIS)
                return PlotRecipe([[plot]], post=post)
            if not few:
                lines = {"by": self._separate, "legend": False}
                if not by_group:
                    lines["color"] = _TRAJECTORY_COLOR
                plot = Call(
                    "climepi.plot_time_series", kwargs=lines, display_kwargs=_TIME_AXIS
                )
                return PlotRecipe([[plot]], post=post)
            line = {
                "label": self._group_label(""),
                "color": _TRAJECTORY_COLOR,
                **self._group_look(by_group),
            }
            loop = self._group_loop(
                groups,
                by_group,
                few,
                [
                    [
                        Call(
                            "climepi.plot_time_series",
                            kwargs=line,
                            display_kwargs=_TIME_AXIS,
                        )
                    ]
                ],
            )
            return PlotRecipe(
                [], post=self._time_series_options(display, True), loop=loop
            )
        band: dict[str, Any] = {
            "internal_variability_method": self._method,
            **self._uncertainty_level(),
        }
        trajectory: dict[str, Any] = {
            "label": "Example trajectory",
            "color": _TRAJECTORY_COLOR,
        }
        examples = {dim: f"example {dim}" for dim in self._pooled}
        rename = [Call("rename", (examples,))] if examples else []
        band_display = {**_TIME_AXIS, "kwargs_baseline": _TIME_AXIS}
        if not self._separate:
            layers = [
                [
                    Call(
                        "climepi.plot_uncertainty_interval_decomposition",
                        kwargs=band,
                        display_kwargs=band_display,
                    )
                ],
                [
                    *rename,
                    Call(
                        "climepi.plot_time_series",
                        kwargs=trajectory,
                        display_kwargs=_TIME_AXIS,
                    ),
                ],
            ]
            return PlotRecipe(layers, post=self._time_series_options(display, True))
        look = self._group_look(by_group, few)
        band["kwargs_baseline"] = {"label": self._group_label("Mean", few), **look}
        trajectory = {
            "label": self._group_label("Example trajectory", few),
            "color": _TRAJECTORY_COLOR,
            **look,
        }
        if by_group:
            # Each group's interval in its own color, with its lines.
            band.update(
                label=self._group_label("Uncertainty interval", few),
                color=look["color"],
                alpha=0.25,
                # One band, without edges between the parts for each source.
                line_alpha=0,
            )
            trajectory.update(line_dash="dashed")
        layers = [
            [
                Call(
                    "climepi.plot_uncertainty_interval_decomposition",
                    kwargs=band,
                    display_kwargs=band_display,
                )
            ],
            [
                *rename,
                Call(
                    "climepi.plot_time_series",
                    kwargs=trajectory,
                    display_kwargs=_TIME_AXIS,
                ),
            ],
        ]
        loop = self._group_loop(groups, by_group, few, layers)
        return PlotRecipe([], post=self._time_series_options(display, True), loop=loop)

    def _group_label(self, name: str, labeled: bool = True) -> Any:
        # The legend label of a separately plotted group's line or band, naming the
        # group's values. Many groups share one label, which the legend shows once.
        if not labeled:
            return name
        values = ", ".join(f"{{{dim}}}" for dim in self._separate)
        return Format(f"{name} ({values})" if name else values)

    @staticmethod
    def _group_look(by_group: bool, few: bool = True) -> dict[str, Any]:
        # How a separately plotted group's lines are told apart: by color, or by line
        # style if there are few groups.
        if by_group:
            return {"color": Variable("color")}
        return {"line_dash": Variable("line_dash") if few else "solid"}

    def _group_loop(
        self,
        groups: list[dict[str, Any]],
        by_group: bool,
        few: bool,
        layers: list[list[Call]],
    ) -> Loop:
        # Draw layers for each group plotted separately, with the group's line style
        # or color.
        names = list(self._separate)
        values = [list(group.values()) for group in groups]
        if by_group:
            names.append("color")
            for index, group_values in enumerate(values):
                group_values.append(_GROUP_COLORS[index % len(_GROUP_COLORS)])
        elif few:
            names.append("line_dash")
            for group_values, style in zip(values, _LINE_STYLES, strict=False):
                group_values.append(style)
        select = Call("sel", kwargs={dim: Variable(dim) for dim in self._separate})
        return Loop(names, [tuple(group) for group in values], [select], layers)

    def _map_recipe(self, display: dict[str, Any]) -> PlotRecipe:
        # Draw a map with the color range, colormap and masks chosen.
        kwargs: dict[str, Any] = {}
        difference = self._settings["temporal_scope"] == _DIFFERENCE
        color_range = display["color_range"]
        clim = None
        if color_range == _AUTOMATIC:
            clim = self._automatic_color_range(symmetric=difference)
        elif color_range == _CUSTOM:
            clim = display["color_min"], display["color_max"]
            if None in clim or not clim[0] < clim[1]:
                raise ValueError(
                    "Enter a minimum below the maximum for a custom color range."
                )
        if clim is not None:
            kwargs["clim"] = clim
        colormap = display["colormap"]
        if colormap == _AUTOMATIC and difference:
            # Show increases and decreases in contrasting colors, centered on zero.
            kwargs["cmap"] = "RdBu_r"
            if clim is None:
                kwargs["symmetric"] = True
        elif colormap not in (_AUTOMATIC, "viridis"):
            kwargs["cmap"] = colormap
        for feature in ("mask_ocean", "mask_lakes"):
            if not display[feature]:
                kwargs[feature] = False
        kwargs.update(self._map_labels())
        plot = Call("climepi.plot_map", kwargs=kwargs, display_kwargs=_MAP_SIZE)
        return PlotRecipe([[plot]])

    def _map_labels(self) -> dict[str, str]:
        # A title naming the ensemble statistic and years compared, if any, and a
        # color bar label for variances and changes.
        stat = next(
            (step.kwargs["stat"] for step in self.steps if "stat" in step.kwargs),
            None,
        )
        difference = self._settings["temporal_scope"] == _DIFFERENCE
        parts = []
        if stat is not None:
            level = self._settings["uncertainty_level"]
            percentile = {"lower": (100 - level) / 2, "upper": (100 + level) / 2}
            name = {
                "mean": "Ensemble mean",
                "std": "Ensemble standard deviation",
                "var": "Ensemble variance",
            }.get(stat) or f"Ensemble {_ordinal(percentile[stat])} percentile"
            estimated = " (estimated from trends)" if self._method == "polyfit" else ""
            parts.append(name + estimated)
        if difference:
            start, end = self._settings["year_range"]
            change = f"change from {start} to {end}"
            parts.append(change if parts else change.capitalize())
        labels = {"title": ", ".join(parts)} if parts else {}
        attrs = self._ds[self._settings["data_var"]].attrs
        quantity, units = attrs.get("long_name"), attrs.get("units")
        if quantity and units and (difference or stat == "var"):
            quantity = quantity[0].lower() + quantity[1:]
            if stat == "var":
                of = f"change in {quantity}" if difference else quantity
                labels["clabel"] = f"Variance of {of} ({_squared_units(units)})"
            else:
                labels["clabel"] = f"Change in {quantity} ({units})"
        return labels

    def color_limits(self) -> tuple[float, float] | None:
        """Return the automatic color range of a map, or else its full range."""
        automatic = self._automatic_color_range(symmetric=False)
        if automatic is not None:
            return automatic
        values = self._ds[self._settings["data_var"]].values
        values = values[np.isfinite(values)]
        if not values.size or values.min() == values.max():
            return None
        return float(values.min()), float(values.max())

    def _automatic_color_range(self, symmetric: bool) -> tuple[float, float] | None:
        # The 2nd to 98th percentiles of the values mapped (in every frame) north of
        # 60° S, rounded to three significant figures, or None if they do not span a
        # range.
        values = self._ds[self._settings["data_var"]]
        values = values.where(values.lat >= _COLOR_RANGE_MIN_LAT).values
        values = values[np.isfinite(values)]
        if not values.size:
            return None
        low, high = np.percentile(values, [2, 98])
        if symmetric:
            high = max(abs(low), abs(high))
            low = -high
        low, high = float(f"{low:.3g}"), float(f"{high:.3g}")
        return (low, high) if low < high else None

    def _variance_recipe(self, _display: dict[str, Any]) -> PlotRecipe:
        # Draw the variance decomposition, in absolute terms and as fractions.
        if self._ds.sizes.get("time", 0) == 1:
            raise ValueError(
                "Variance decomposition needs at least two timestamps. "
                "Choose a finer resolution or plot a time series."
            )
        if not self.decomposes_uncertainty:
            raise ValueError(
                "Nothing varies in this selection. Select several realizations, "
                "models or scenarios, or yearly data with more than "
                f"{_DEFAULT_POLYFIT_DEG + 1} years to estimate internal variability "
                "from a trend."
            )
        layers = [
            [
                Call(
                    "climepi.plot_variance_decomposition",
                    kwargs={
                        "fraction": fraction,
                        "internal_variability_method": self._method,
                    },
                    display_kwargs=_TIME_AXIS,
                )
            ]
            for fraction in (False, True)
        ]
        post = [Call("cols", (1,)), Call("opts", kwargs={"shared_axes": False})]
        return PlotRecipe(layers, combine="+", post=post)


async def _plot_file(name: str, make: Callable[[], bytes]) -> tuple[str, io.BytesIO]:
    # Make a file for a download, on a worker thread so that the session's other
    # callbacks run meanwhile, and name the file.
    return name, io.BytesIO(await asyncio.to_thread(make))


class _PlotController(param.Parameterized):
    """Plot settings for a dataset, and the plot generated from them."""

    plot_type = param.ObjectSelector(precedence=1)
    data_var = param.ObjectSelector(precedence=1)
    location_string = param.String(default="", precedence=-1)
    location_selection = param.ObjectSelector(precedence=-1)
    temporal_scope = param.ObjectSelector(precedence=1)
    year_range = param.Range(precedence=1)
    # The scenarios, models and realizations selected, and how each is shown.
    scenario = param.ListSelector(default=[], objects=[], precedence=1)
    scenario_mode = param.ObjectSelector(precedence=1)
    model = param.ListSelector(default=[], objects=[], precedence=1)
    model_mode = param.ObjectSelector(precedence=1)
    realization = param.ListSelector(default=[], objects=[], precedence=1)
    realization_mode = param.ObjectSelector(precedence=1)
    ensemble_stat = param.ObjectSelector(
        default="mean", objects=_ENSEMBLE_STATS, precedence=1
    )
    uncertainty_level = param.Integer(
        default=_DEFAULT_UNCERTAINTY_LEVEL, bounds=(50, 99), precedence=1
    )
    fit_trend = param.Boolean(default=True, precedence=1)
    plot_initiator = param.Event(precedence=1)
    plot_generated = param.Boolean(default=False, precedence=-1)
    plot_generating = param.Boolean(default=False, precedence=-1)
    plot_status = param.String(default="Plot not yet generated", precedence=1)
    # Display options, applied to the plot shown without generating it again.
    group_colors = param.ObjectSelector(
        default=_BY_SOURCE,
        objects={
            "Uncertainty source": _BY_SOURCE,
            "Group plotted separately": _BY_GROUP,
        },
        precedence=1,
    )
    color_range = param.ObjectSelector(
        default=_AUTOMATIC, objects=[_AUTOMATIC, _FULL, _CUSTOM], precedence=1
    )
    color_min = param.Number(default=None, allow_None=True, precedence=-1)
    color_max = param.Number(default=None, allow_None=True, precedence=-1)
    colormap = param.ObjectSelector(
        default=_AUTOMATIC, objects=_COLORMAPS, precedence=1
    )
    mask_ocean = param.Boolean(default=True, precedence=1)
    mask_lakes = param.Boolean(default=True, precedence=1)
    y_min = param.Number(default=None, allow_None=True, precedence=1)
    y_max = param.Number(default=None, allow_None=True, precedence=1)
    display_status = param.String(default="", precedence=-1)

    def __init__(
        self,
        ds_in: xr.Dataset | None = None,
        *,
        task: SessionTask | None = None,
        automatic_color_range: bool = True,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        if not automatic_color_range:
            # Bounded quantities, such as suitability, read best on their full range.
            self.param.color_range.default = _FULL
        self._task = task if task is not None else SessionTask()
        self._plot_revision = 0
        self.view = pn.Row(margin=0, sizing_mode="stretch_width")
        self.controls = pn.Row(margin=0, sizing_mode="stretch_width")
        # The plot shown, and a record of how it was made.
        self._plotter: _Plotter | None = None
        self.plot_record: PlotRecord | None = None
        # The plot type, data variable and temporal resolution of the last plot
        # generated or attempted, for which the axis and color limits were chosen.
        self._limits_for: tuple[Any, ...] | None = None
        self._redraw_pending = False
        self._generate_button = pn.widgets.Button(
            label="Generate plot",
            color="primary",
            margin=(6, 0),
            sizing_mode="stretch_width",
            disabled=self._task.param.busy,
        )
        self._generate_button.on_click(
            lambda _event: self.param.trigger("plot_initiator")
        )
        self._location_finder = PlaceFinder(
            label="Location",
            description="A place name, or a latitude and longitude, e.g. 51.75, -1.26.",
            margin=(6, 0),
            sizing_mode="stretch_width",
        )
        # The data of the plot shown, as in the notebook, and the uncertainty by source
        # computed from them, for use elsewhere. Each plot shown sets the functions
        # making the files.
        self.data_download, self.uncertainty_download = (
            LargeFileDownload(
                label=label,
                icon="download",
                color="primary",
                variant="outline",
                visible=False,
                margin=(12, 0, 0, 0),
            )
            for label in ("Download plot data", "Download uncertainty results")
        )
        self.display_controls = pn.Card(
            pn.Column(
                parameter_controls(
                    self,
                    {
                        "group_colors": {
                            "label": "Color by",
                            "description": "Color each band by its source of "
                            "uncertainty, telling a few groups apart by line style, or "
                            "color each group plotted separately (e.g. each scenario).",
                        },
                        "color_range": {
                            "label": "Color range",
                            "description": "Automatic covers most values (the 2nd "
                            "to 98th percentiles) north of 60° S, so that Antarctica "
                            "does not stretch the colors.",
                        },
                        "color_min": {"label": "Color minimum"},
                        "color_max": {"label": "Color maximum"},
                        "colormap": {"label": "Colormap"},
                        "mask_ocean": {"label": "Mask oceans"},
                        "mask_lakes": {"label": "Mask lakes"},
                        "y_min": {"label": "y-axis minimum (blank for automatic)"},
                        "y_max": {"label": "y-axis maximum (blank for automatic)"},
                    },
                ),
                StatusMessage(
                    value=self.param.display_status,
                    tone="warning",
                    margin=(6, 0, 0, 0),
                    sizing_mode="stretch_width",
                ),
                margin=_CARD_CONTENT_MARGIN,
                sizing_mode="stretch_width",
            ),
            title="Display options",
            collapsed=True,
            visible=False,
            margin=(12, 0, 0, 0),
            sizing_mode="stretch_width",
        )
        # Redraws use only the plotted data, already in memory, so they run apart from
        # the session's other operations and leave its buttons enabled.
        self._display_task = SessionTask()
        self._display_task.param.watch(self._redraw_when_idle, "busy")
        self._ds_base: xr.Dataset | None = None
        self._scope_dict_base: dict[str, Any] | None = None
        self.initialize(ds_in)

    @param.depends()
    def initialize(self, ds_in: xr.Dataset | None = None, name: str = "") -> None:
        """
        Set up plot settings for a dataset, or remove them.

        Parameters
        ----------
        ds_in : xarray.Dataset, optional
            The data to plot.
        name : str, optional
            A name for the data, shown with the settings.
        """
        scope = _get_scope_dict(ds_in) if ds_in is not None else None
        self._clear_view()
        self.controls.clear()
        self._revert_plot_status()
        self._ds_base = ds_in
        self._scope_dict_base = scope
        self.param.update({name: self.param[name].default for name in _DISPLAY_OPTIONS})
        if ds_in is None:
            return
        self._initialize_params()
        widgets = {
            "plot_type": {"label": "Plot type"},
            "data_var": {"label": "Data variable"},
            "location_string": self._location_finder,
            "location_selection": {"label": "Location"},
            "temporal_scope": {"label": "Temporal resolution"},
            "year_range": {"label": "Year range"},
            **{
                name: spec
                for dim, label in (
                    ("scenario", "Scenarios"),
                    ("model", "Climate models"),
                    ("realization", "Realizations"),
                )
                for name, spec in (
                    (
                        dim,
                        {
                            "widget_type": Checklist,
                            "label": label,
                            "noun": _DIM_NOUNS[dim],
                            "inline": dim == "realization",
                        },
                    ),
                    (f"{dim}_mode", {"label": f"Show {label.lower()} as"}),
                )
            },
            "ensemble_stat": {
                "label": "Ensemble statistic",
                "description": "With one realization, estimated from a trend fitted "
                "to yearly data.",
            },
        }
        advanced = pn.Card(
            pn.Column(
                parameter_controls(
                    self,
                    {
                        "uncertainty_level": {
                            "widget_type": pn.widgets.IntSlider,
                            "label": "Uncertainty level (%)",
                        }
                    },
                ),
                pn.pane.Markdown(
                    "The coverage of uncertainty intervals, and of the lower and "
                    "upper ensemble statistics.",
                    margin=0,
                    styles=CONTROL_HELP,
                ),
                parameter_controls(
                    self,
                    {
                        "fit_trend": {
                            "widget_type": pn.widgets.Checkbox,
                            "label": "Estimate internal variability from a trend",
                        }
                    },
                ),
                pn.pane.Markdown(
                    "For one realization of yearly data, from its spread around a "
                    f"fitted polynomial of degree {_DEFAULT_POLYFIT_DEG} (needs more "
                    f"than {_DEFAULT_POLYFIT_DEG + 1} years).",
                    margin=0,
                    styles=CONTROL_HELP,
                ),
                margin=_CARD_CONTENT_MARGIN,
                sizing_mode="stretch_width",
            ),
            title="Advanced options",
            collapsed=True,
            margin=(6, 0),
            sizing_mode="stretch_width",
        )
        source = pn.pane.HTML(
            f"Plotting: {html.escape(name)}",
            visible=bool(name),
            margin=(4, 0, 0, 0),
            styles=CONTROL_HELP,
            sizing_mode="stretch_width",
        )
        self.controls.append(
            pn.Column(
                source,
                parameter_controls(self, widgets),
                advanced,
                self._generate_button,
                StatusMessage(
                    value=self.param.plot_status,
                    margin=(6, 0, 0, 0),
                    sizing_mode="stretch_width",
                ),
                margin=0,
                sizing_mode="stretch_width",
            )
        )

    @param.depends()
    def replace_dataset(self, ds_in: xr.Dataset) -> None:
        """
        Plot the same data opened from other files, keeping the settings and plot.

        Parameters
        ----------
        ds_in : xarray.Dataset
            The data, the same as those plotted so far.
        """
        self._ds_base = ds_in

    def _initialize_params(self) -> None:
        # Set the choices and defaults of the settings for a new dataset.
        ds_base = self._ds_base
        scope = self._scope_dict_base
        assert ds_base is not None and scope is not None
        # A map needs no location, so it works as soon as a grid is loaded. HoloViews
        # cannot draw a single row or column of cells, whose extent it cannot tell.
        maps = (
            scope["spatial"] == "grid" and min(ds_base.lat.size, ds_base.lon.size) > 1
        )
        self._set_choices(
            "plot_type",
            ["map", "time series", "variance decomposition"]
            if maps
            else ["time series", "variance decomposition"],
        )
        self._set_choices("data_var", list_non_bnd_data_vars(ds_base))
        if scope["spatial"] == "list":
            self._set_choices(
                "location_selection", ["all", *ds_base.location.values.tolist()]
            )
        resolutions = ["yearly", "monthly", "daily"]
        years = np.unique(ds_base.time.dt.year.values)
        self._set_choices(
            "temporal_scope",
            resolutions[: resolutions.index(scope["temporal"]) + 1],
            default=scope["temporal"] if years.size == 1 else "yearly",
        )
        year_range = self.param.year_range
        year_range.bounds = year_range.default = (years[0], years[-1])
        year_range.precedence = 1 if years.size > 1 else -1
        steps = np.unique(np.diff(years))
        year_range.step = steps[0] if steps.size == 1 else 1
        for dim in _ENSEMBLE_DIMS:
            varying = ds_base.sizes.get(dim, 0) > 1
            values = ds_base[dim].values.tolist() if varying else []
            selector = self.param[dim]
            selector.objects = {str(value): value for value in values}
            selector.default = values
            selector.precedence = 1 if varying else -1
        # The ensemble choices depend on the plot type, so set it first.
        self.plot_type = self.param.plot_type.default
        self._update_ensemble_choices()
        self.param.update({name: self.param[name].default for name in _SETTINGS})
        self._update_variable_param_choices()
        self._update_precedence()

    def _set_choices(self, name: str, choices: list[Any], default: Any = None) -> None:
        # Set a selector's choices, and its default (the first unless given).
        selector = self.param[name]
        selector.objects = choices
        selector.default = choices[0] if default is None else default

    @param.depends("plot_type", watch=True)
    def _update_ensemble_choices(self) -> None:
        # Offer the ways of showing several scenarios, models or realizations that
        # the plot type allows: maps show scenarios and models separately, and
        # variance decompositions pool everything.
        if self._ds_base is None:
            return
        for dim in _ENSEMBLE_DIMS:
            modes = _MODE_LABELS[self.plot_type]
            if self.plot_type == "map" and dim != "realization":
                modes = {"Separate maps": _SEPARATE}
            selector = self.param[f"{dim}_mode"]
            selector.objects = modes
            selector.default = next(iter(modes.values()))
            if getattr(self, f"{dim}_mode") not in modes.values():
                setattr(self, f"{dim}_mode", selector.default)

    @param.depends("plot_initiator", watch=True)
    def _update_view(self) -> None:
        # Generate a plot in the background with the settings chosen.
        ds_base = self._ds_base
        if self.plot_generated or self._task.busy or ds_base is None:
            return
        self._clear_view()  # figure sizing issue if not done before generating
        revision = self._plot_revision
        self.plot_status = "Generating plot..."
        self.plot_generating = True
        settings = {name: getattr(self, name) for name in _SETTINGS}
        limits_for = tuple(
            settings[name] for name in ("plot_type", "data_var", "temporal_scope")
        )
        if self._limits_for not in (None, limits_for):
            # Axis and color limits chosen for other data would not fit, even if the
            # plot of those data failed.
            self.param.update(
                y_min=None,
                y_max=None,
                color_min=None,
                color_max=None,
                color_range=self.param.color_range.default
                if self.color_range == _CUSTOM
                else self.color_range,
            )
        self._limits_for = limits_for

        def apply(output: _PlotOutput) -> None:
            self.plot_generating = False
            if self._plot_revision != revision:
                return
            self._show(plotter, output)
            self.plot_status = "Plot generated"
            self.plot_generated = True

        def fail(exc: Exception) -> None:
            self.plot_generating = False
            if self._plot_revision == revision:
                self.plot_status = f"Plot generation failed: {exc}"

        plotter = _Plotter(ds_base, settings)
        self._task.run(partial(_get_view_func, plotter, self._display()), apply, fail)

    def _display(self) -> dict[str, Any]:
        # The display options chosen, treating a cleared number (NaN) as blank.
        values = {name: getattr(self, name) for name in _DISPLAY_OPTIONS}
        return {
            name: None if isinstance(value, float) and np.isnan(value) else value
            for name, value in values.items()
        }

    def _show(self, plotter: _Plotter, output: _PlotOutput) -> None:
        # Show a plot, keeping how it was made for redrawing and for code. The plot
        # shown is swapped in one update, so that the layout around it does not
        # collapse in between.
        self.view.objects = [output.view]
        self._plotter = plotter
        # A download started as the plot is replaced still gets the data of this plot.
        self.data_download.make_file = partial(
            _plot_file, plotter.data_file_name, plotter.data_file
        )
        self.uncertainty_download.make_file = (
            partial(_plot_file, plotter.uncertainty_file_name, plotter.uncertainty_file)
            if plotter.decomposes_uncertainty
            else None
        )
        self.plot_record = output.record
        self.display_status = ""
        self._update_display_precedence()

    def _clear_view(self) -> None:
        # Remove the plot shown, and how it was made, releasing its data (unless a
        # download of them is running).
        self.view.clear()
        self._plotter = None
        self.data_download.make_file = None
        self.uncertainty_download.make_file = None
        self.plot_record = None
        self._update_display_precedence()

    @param.depends(*_DISPLAY_OPTIONS, watch=True)
    def _redraw(self) -> None:
        # Draw the plot shown again with the current display options.
        self._update_display_precedence()
        plotter = self._plotter
        if plotter is None:
            return
        if self.color_range == _CUSTOM and None in (self.color_min, self.color_max):
            # Start a custom range from the automatic one, which the user can adjust.
            limits = plotter.color_limits() if plotter.plot_type == "map" else None
            if limits is not None:
                self.param.update(color_min=limits[0], color_max=limits[1])
            else:
                self.display_status = (
                    "Enter a minimum and a maximum for the color range."
                )
            return
        if self._display_task.busy:
            self._redraw_pending = True
            return

        def apply(output: _PlotOutput) -> None:
            if plotter is self._plotter:
                self._show(plotter, output)

        def fail(exc: Exception) -> None:
            if plotter is self._plotter:
                self.display_status = f"Could not update the plot: {exc}"

        self._display_task.run(
            partial(_get_view_func, plotter, self._display()), apply, fail
        )

    def close(self) -> None:
        """Stop redrawing the plot, once any redraw running has finished."""
        self._display_task.close(lambda: None)

    def _redraw_when_idle(self, event: param.parameterized.Event) -> None:
        # Apply display options changed while the plot was being redrawn.
        if not event.new and self._redraw_pending:
            self._redraw_pending = False
            self._redraw()

    def _update_display_precedence(self) -> None:
        # Show the display options for the type of plot shown.
        shown = self._plotter.plot_type if self._plotter is not None else None
        for name in ("color_range", "colormap", "mask_ocean", "mask_lakes"):
            self.param[name].precedence = 1 if shown == "map" else -1
        custom = shown == "map" and self.color_range == _CUSTOM
        for name in ("color_min", "color_max"):
            self.param[name].precedence = 1 if custom else -1
        for name in ("y_min", "y_max"):
            self.param[name].precedence = 1 if shown == "time series" else -1
        groups = shown == "time series" and bool(
            self._plotter and self._plotter._separate
        )
        self.param.group_colors.precedence = 1 if groups else -1
        self.display_controls.visible = shown in ("map", "time series")
        for download in (self.data_download, self.uncertainty_download):
            download.visible = download.make_file is not None

    @param.depends("plot_type", watch=True)
    def _update_variable_param_choices(self) -> None:
        # Offer the difference between years for maps of several years only.
        selector = self.param.temporal_scope
        years = self.param.year_range.bounds
        if self.plot_type == "map" and years is not None and years[0] != years[1]:
            if _DIFFERENCE not in selector.objects:
                selector.objects = [*selector.objects, _DIFFERENCE]
        elif _DIFFERENCE in selector.objects:
            if self.temporal_scope == _DIFFERENCE:
                self.temporal_scope = selector.default
            selector.objects = [
                choice for choice in selector.objects if choice != _DIFFERENCE
            ]

    @param.depends(
        "plot_type",
        *_ENSEMBLE_DIMS,
        *(f"{dim}_mode" for dim in _ENSEMBLE_DIMS),
        watch=True,
    )
    def _update_precedence(self) -> None:
        # Show the settings that apply to the plot type and ensemble selection.
        scope = self._scope_dict_base
        assert scope is not None
        grid_series = scope["spatial"] == "grid" and self.plot_type != "map"
        self.param.location_string.precedence = 1 if grid_series else -1
        self.param.location_selection.precedence = (
            1 if scope["spatial"] == "list" else -1
        )
        # How to show the values of a dimension is asked when several are selected
        # and the plot type offers a choice.
        several = {dim: len(getattr(self, dim)) > 1 for dim in _ENSEMBLE_DIMS}
        for dim in _ENSEMBLE_DIMS:
            choice = several[dim] and len(self.param[f"{dim}_mode"].objects) > 1
            self.param[f"{dim}_mode"].precedence = 1 if choice else -1
        # A statistic is mapped unless realizations are mapped separately (for one
        # realization, it is estimated from a fitted trend).
        statistic = self.plot_type == "map" and (
            not several["realization"] or self.realization_mode == _POOLED
        )
        self.param.ensemble_stat.precedence = 1 if statistic else -1
        self._revert_plot_status()

    @param.depends(*_SETTINGS[1:], watch=True)
    def _revert_plot_status(self) -> None:
        # Revert the plot status (but retain plot view). Some degeneracy here as this
        # can be called multiple times when changing a single parameter.
        self._plot_revision += 1
        self.plot_status = "Plot not yet generated"
        self.plot_generated = False
