"""Plot settings, plot generation and the plot view of the climepi app."""

import html
from datetime import timedelta
from functools import partial
from typing import Any, cast

import numpy as np
import panel as pn
import param
import xarray as xr
from panel.layout.base import ListLike

from climepi._core import ClimEpiDatasetAccessor  # noqa
from climepi._xcdat import _infer_freq
from climepi.app._background import SessionTask
from climepi.app._components import (
    CONTROL_HELP,
    PlaceFinder,
    StatusMessage,
    parameter_controls,
)
from climepi.utils import get_data_var_and_bnds, list_non_bnd_data_vars

# A cubic fit needs more than four observations to estimate residual variance.
_MIN_FIT_TIMESTEPS = 5


def _get_scope_dict(ds_in: xr.Dataset) -> dict[str, str]:
    if not ds_in.sizes.get("time") or not all(
        coord in ds_in and ds_in[coord].size for coord in ("lat", "lon")
    ):
        raise ValueError(
            "Climate data must have nonempty time, latitude and longitude coordinates."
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
    spatial_scope = (
        "single"
        if ds_in.lon.size == 1 and ds_in.lat.size == 1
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


def _get_view_func(
    ds_in: xr.Dataset, plot_settings: dict[str, Any]
) -> pn.viewable.Viewable | pn.viewable.ServableMixin:
    plotter = _Plotter(ds_in, plot_settings)
    plotter.generate_plot()
    view = plotter.view
    assert view is not None
    return view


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
    """Class for generating plots."""

    def __init__(self, ds_in: xr.Dataset, plot_settings: dict[str, Any]) -> None:
        self.view: pn.viewable.Viewable | pn.viewable.ServableMixin | None = None
        self._ds_base = ds_in
        self._scope_dict_base = _get_scope_dict(ds_in)
        self._plot_settings = plot_settings
        self._ds_plot: xr.Dataset | None = None
        # Full address found when a typed location is geocoded.
        self._address = ""

    def generate_plot(self) -> None:
        """Generate the plot."""
        self._get_ds_plot()
        assert self._ds_plot is not None
        ds_plot = self._ds_plot.compute()
        plot_settings = self._plot_settings
        plot_type = plot_settings["plot_type"]
        if plot_type not in ("map", "time series", "variance decomposition"):
            raise ValueError(f"Unsupported plot type: {plot_type}")
        if not np.isfinite(ds_plot[plot_settings["data_var"]]).any().item():
            raise ValueError(
                "This selection has no data to plot. Try a different location or year range."
            )
        time_count = ds_plot.sizes.get("time", 0)
        can_estimate_uncertainty = (
            ds_plot.sizes.get("realization", 1) > 1 or time_count >= _MIN_FIT_TIMESTEPS
        )
        chart_size = {"responsive": True, "height": 340}
        if plot_type == "map":
            plot = ds_plot.climepi.plot_map(**chart_size)
        elif plot_type == "time series":
            time_axis = {**chart_size, "xticks": 4}
            if time_count == 1:
                # Bokeh can leave a datetime scatter's range collapsed to the point.
                timestamp = ds_plot.indexes["time"][0]
                days = {"daily": 1, "monthly": 31, "yearly": 365}
                span = timedelta(days=days[plot_settings["temporal_scope"]] / 2)
                plot = ds_plot.climepi.plot_time_series(
                    xlim=(timestamp - span, timestamp + span),
                    size=81,
                    color="#1759a6",
                    **time_axis,
                )
            elif not can_estimate_uncertainty:
                plot = ds_plot.climepi.plot_time_series(**time_axis)
            else:
                uncertainty = ds_plot.climepi.plot_uncertainty_interval_decomposition(
                    kwargs_baseline=time_axis, **time_axis
                )
                trajectory = ds_plot.rename(
                    {
                        key: f"example {key}"
                        for key in ["realization", "model", "scenario"]
                        if key in ds_plot
                    }
                ).climepi.plot_time_series(
                    label="Example trajectory", color="#1759a6", **time_axis
                )
                plot = (uncertainty * trajectory).opts(legend_position="top_left")
        else:
            if time_count == 1:
                raise ValueError(
                    "Variance decomposition needs at least two timestamps. "
                    "Choose a finer resolution or plot a time series."
                )
            if not can_estimate_uncertainty:
                raise ValueError(
                    "With one realization, variance decomposition needs at least "
                    "five timestamps. Choose a finer resolution or plot a time series."
                )
            p1 = ds_plot.climepi.plot_variance_decomposition(
                fraction=False, xticks=4, **chart_size
            )
            p2 = ds_plot.climepi.plot_variance_decomposition(
                fraction=True, xticks=4, **chart_size
            )
            plot = (p1 + p2).cols(1).opts(shared_axes=False)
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
        if self._address:
            # Show the match so a user can check it is the intended place.
            caption = pn.pane.HTML(
                f"Location found: {html.escape(self._address)}",
                margin=(8, 0, 0, 0),
                styles=CONTROL_HELP,
                sizing_mode="stretch_width",
            )
            view = pn.Column(view, caption, margin=0, sizing_mode="stretch_width")
        self.view = view

    def _get_ds_plot(self) -> None:
        self._ds_plot = self._ds_base
        self._sel_data_var_ds_plot()
        self._spatial_index_ds_plot()
        self._temporal_index_ds_plot()
        self._ensemble_index_ds_plot()
        self._temporal_ops_ds_plot()
        self._ensemble_ops_ds_plot()

    def _sel_data_var_ds_plot(self) -> None:
        data_var = self._plot_settings["data_var"]
        ds_plot = self._ds_plot
        assert ds_plot is not None
        ds_plot = get_data_var_and_bnds(ds_plot, data_var)
        self._ds_plot = ds_plot

    def _spatial_index_ds_plot(self) -> None:
        plot_type = self._plot_settings["plot_type"]
        spatial_scope_base = self._scope_dict_base["spatial"]
        ds_plot = self._ds_plot
        assert ds_plot is not None
        if spatial_scope_base == "single" or plot_type == "map":
            pass
        elif spatial_scope_base == "list":
            location = self._plot_settings["location_selection"]
            if location != "all":
                ds_plot = ds_plot.sel(location=location)
        elif spatial_scope_base == "grid" and plot_type in [
            "time series",
            "variance decomposition",
        ]:
            location = self._plot_settings["location_string"].strip()
            if not location:
                raise ValueError("Enter a location for this plot.")
            ds_plot = ds_plot.climepi.sel_geo(location)
            self._address = ds_plot["location"].attrs.get("geocoded_address", "")
        else:
            raise ValueError("Unsupported spatial base scope and plot type combination")
        self._ds_plot = ds_plot

    def _temporal_index_ds_plot(self) -> None:
        temporal_scope = self._plot_settings["temporal_scope"]
        year_range = self._plot_settings["year_range"]
        ds_plot = self._ds_plot
        assert ds_plot is not None
        if temporal_scope == "difference between years":
            if any(year not in ds_plot.time.dt.year.values for year in year_range):
                raise ValueError(
                    """Only years in the dataset can be used as a range with the
                    'difference between years' temporal scope."""
                )
            ds_plot = ds_plot.isel(time=ds_plot.time.dt.year.isin(year_range))
        else:
            ds_plot = ds_plot.sel(time=slice(str(year_range[0]), str(year_range[1])))
        self._ds_plot = ds_plot

    def _ensemble_index_ds_plot(self) -> None:
        ds_plot = self._ds_plot
        assert ds_plot is not None
        for dim in ("realization", "model", "scenario"):
            if ds_plot.sizes.get(dim, 0) > 1 and self._plot_settings[dim] != "all":
                ds_plot = ds_plot.sel({dim: self._plot_settings[dim]})
        self._ds_plot = ds_plot

    def _temporal_ops_ds_plot(self) -> None:
        temporal_scope = self._plot_settings["temporal_scope"]
        temporal_scope_base = self._scope_dict_base["temporal"]
        ds_plot = self._ds_plot
        assert ds_plot is not None
        if temporal_scope not in ["difference between years", temporal_scope_base]:
            ds_plot = ds_plot.climepi.temporal_group_average(frequency=temporal_scope)
        if temporal_scope == "difference between years":
            if temporal_scope_base != "yearly":
                ds_plot = ds_plot.climepi.yearly_average()
            if "time_bnds" in ds_plot:
                ds_plot = ds_plot.drop_vars("time_bnds")
            year_range = self._plot_settings["year_range"]
            ds_plot = ds_plot.sel(time=str(year_range[1])).squeeze(
                "time", drop=True
            ) - ds_plot.sel(time=str(year_range[0])).squeeze("time", drop=True)
        self._ds_plot = ds_plot

    def _ensemble_ops_ds_plot(self) -> None:
        plot_type = self._plot_settings["plot_type"]
        ensemble_stat = self._plot_settings["ensemble_stat"]
        ds_plot = self._ds_plot
        assert ds_plot is not None
        if plot_type == "map" and ensemble_stat != "individual realization(s)":
            if (
                ds_plot.sizes.get("time", 0) < _MIN_FIT_TIMESTEPS
                and ds_plot.sizes.get("realization", 1) <= 1
            ):
                if ensemble_stat != "mean":
                    raise ValueError(
                        "This map has one realization and too few timestamps to "
                        "estimate uncertainty. Choose Mean or individual realizations."
                    )
                if "realization" in ds_plot.dims:
                    ds_plot = ds_plot.squeeze("realization", drop=True)
            else:
                ds_plot = ds_plot.climepi.ensemble_stats().sel(stat=ensemble_stat)
        self._ds_plot = ds_plot


class _PlotController(param.Parameterized):
    """Plot controller class."""

    plot_type = param.ObjectSelector(precedence=1)
    data_var = param.ObjectSelector(precedence=1)
    location_string = param.String(default="", precedence=-1)
    location_selection = param.ObjectSelector(precedence=-1)
    temporal_scope = param.ObjectSelector(precedence=1)
    year_range = param.Range(precedence=1)
    scenario = param.ObjectSelector(precedence=1)
    model = param.ObjectSelector(precedence=1)
    realization = param.ObjectSelector(precedence=1)
    ensemble_stat = param.ObjectSelector(precedence=1)
    plot_initiator = param.Event(precedence=1)
    plot_generated = param.Boolean(default=False, precedence=-1)
    plot_generating = param.Boolean(default=False, precedence=-1)
    plot_status = param.String(default="Plot not yet generated", precedence=1)

    def __init__(
        self,
        ds_in: xr.Dataset | None = None,
        *,
        task: SessionTask | None = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self._task = task if task is not None else SessionTask()
        self._plot_revision = 0
        self.view = pn.Row(margin=0, sizing_mode="stretch_width")
        self.controls = pn.Row(margin=0, sizing_mode="stretch_width")
        self._generate_button = pn.widgets.Button(
            label="Generate plot",
            color="primary",
            margin=(6, 0),
            sizing_mode="stretch_width",
            disabled=self._task.param.busy,
        )
        self._location_finder = PlaceFinder(
            label="Location",
            description="Geocoding uses OpenStreetMap "
            "(https://openstreetmap.org/copyright).",
            margin=(6, 0),
            sizing_mode="stretch_width",
        )
        self._ds_base: xr.Dataset | None = None
        self._scope_dict_base: dict[str, Any] | None = None
        self.initialize(ds_in)

    @param.depends()
    def initialize(self, ds_in: xr.Dataset | None = None) -> None:
        """Initialize the plot controller."""
        scope = _get_scope_dict(ds_in) if ds_in is not None else None
        self.view.clear()
        self.controls.clear()
        self._revert_plot_status()
        self._ds_base = ds_in
        self._scope_dict_base = scope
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
            "scenario": {"label": "Scenario"},
            "model": {"label": "Model"},
            "realization": {"label": "Realization"},
            "ensemble_stat": {
                "label": "Ensemble statistic",
                "description": "Estimated if there is only one realization.",
            },
            "plot_initiator": self._generate_button,
        }
        self.controls.append(
            pn.Column(
                parameter_controls(self, widgets),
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
    def _initialize_params(self) -> None:
        ds_base = self._ds_base
        scope_dict_base = self._scope_dict_base
        assert ds_base is not None
        assert scope_dict_base is not None
        # Plot type choices
        if scope_dict_base["spatial"] == "grid":
            # A map needs no location, so it works as soon as a grid is loaded.
            plot_type_choices = ["map", "time series", "variance decomposition"]
        elif scope_dict_base["spatial"] in ["single", "list"]:
            plot_type_choices = ["time series", "variance decomposition"]
        else:
            raise ValueError(
                f"Unrecognised spatial scope: {scope_dict_base['spatial']}"
            )
        self.param.plot_type.objects = plot_type_choices
        self.param.plot_type.default = plot_type_choices[0]
        # Data variable choices
        data_var_choices = list_non_bnd_data_vars(ds_base)
        self.param.data_var.objects = data_var_choices
        self.param.data_var.default = data_var_choices[0]
        # Location choices
        if scope_dict_base["spatial"] == "list":
            location_values = ["all", *ds_base.location.values.tolist()]
            self.param.location_selection.objects = location_values
            self.param.location_selection.default = location_values[0]
        # Temporal resolution choices
        if scope_dict_base["temporal"] == "yearly":
            temporal_scope_choices = ["yearly"]
        elif scope_dict_base["temporal"] == "monthly":
            temporal_scope_choices = ["yearly", "monthly"]
        elif scope_dict_base["temporal"] == "daily":
            temporal_scope_choices = ["yearly", "monthly", "daily"]
        else:
            raise ValueError(
                f"Unrecognised temporal scope: {scope_dict_base['temporal']}"
            )
        data_years = np.unique(ds_base.time.dt.year.values)
        self.param.temporal_scope.objects = temporal_scope_choices
        self.param.temporal_scope.default = (
            scope_dict_base["temporal"] if data_years.size == 1 else "yearly"
        )
        # Year range choices
        self.param.year_range.bounds = (
            data_years[0],
            data_years[-1],
        )
        self.param.year_range.default = (
            data_years[0],
            data_years[-1],
        )
        self.param.year_range.precedence = 1 if data_years.size > 1 else -1
        data_year_diffs = np.diff(data_years)
        if data_year_diffs.size > 0 and np.all(data_year_diffs == data_year_diffs[0]):
            self.param.year_range.step = data_year_diffs[0]
        else:
            self.param.year_range.step = 1
        for dimension, scope_key in (
            ("scenario", "scenario"),
            ("model", "model"),
            ("realization", "ensemble"),
        ):
            selector = self.param[dimension]
            scope = scope_dict_base[scope_key]
            if scope == "multiple":
                selector.objects = ["all", *ds_base[dimension].values.tolist()]
                selector.default = "all"
                selector.precedence = 1
            elif scope == "single":
                selector.objects = []
                selector.default = None
                selector.precedence = -1
            else:
                raise ValueError(f"Unrecognised {scope_key} scope: {scope}")
        # Ensemble stat choices
        ensemble_stat_choices = [
            "mean",
            "std",
            "var",
            "lower",
            "upper",
            "individual realization(s)",
        ]
        self.param.ensemble_stat.objects = ensemble_stat_choices
        self.param.ensemble_stat.default = ensemble_stat_choices[0]
        # Set parameters to defaults
        for par in [
            "plot_type",
            "data_var",
            "location_string",
            "location_selection",
            "temporal_scope",
            "year_range",
            "scenario",
            "model",
            "realization",
            "ensemble_stat",
        ]:
            setattr(self, par, self.param[par].default)
        # Update variable parameter choices and precedence
        self._update_variable_param_choices()
        self._update_precedence()

    @param.depends("plot_initiator", watch=True)
    def _update_view(self) -> None:
        ds_base = self._ds_base
        if self.plot_generated or self._task.busy or ds_base is None:
            return
        self.view.clear()  # figure sizing issue if not done before generating new plot
        revision = self._plot_revision
        self.plot_status = "Generating plot..."
        self.plot_generating = True

        def apply(view) -> None:
            self.plot_generating = False
            if self._plot_revision != revision:
                return
            self.view.append(view)
            self.plot_status = "Plot generated"
            self.plot_generated = True

        def fail(exc: Exception) -> None:
            self.plot_generating = False
            if self._plot_revision == revision:
                self.plot_status = f"Plot generation failed: {exc}"

        self._task.run(
            partial(_get_view_func, ds_base, self.param.values()), apply, fail
        )

    @param.depends("plot_type", watch=True)
    def _update_variable_param_choices(self) -> None:
        difference = "difference between years"
        selector = self.param.temporal_scope
        years = self.param.year_range.bounds
        if self.plot_type == "map" and years is not None and years[0] != years[1]:
            if difference not in selector.objects:
                selector.objects = [*selector.objects, difference]
        elif difference in selector.objects:
            if self.temporal_scope == difference:
                self.temporal_scope = selector.default
            selector.objects = [
                choice for choice in selector.objects if choice != difference
            ]

    @param.depends("plot_type", watch=True)
    def _update_precedence(self) -> None:
        scope_dict_base = self._scope_dict_base
        assert scope_dict_base is not None
        if scope_dict_base["spatial"] == "grid" and self.plot_type != "map":
            self.param.location_string.precedence = 1
        else:
            self.param.location_string.precedence = -1
        if scope_dict_base["spatial"] == "list":
            self.param.location_selection.precedence = 1
        else:
            self.param.location_selection.precedence = -1
        if self.plot_type == "map":
            self.param.ensemble_stat.precedence = 1
        else:
            self.param.ensemble_stat.precedence = -1
        self._revert_plot_status()

    @param.depends(
        "data_var",
        "location_string",
        "location_selection",
        "temporal_scope",
        "year_range",
        "scenario",
        "model",
        "realization",
        "ensemble_stat",
        watch=True,
    )
    def _revert_plot_status(self) -> None:
        # Revert the plot status (but retain plot view). Some degeneracy here as this
        # can be called multiple times when changing a single parameter.
        self._plot_revision += 1
        self.plot_status = "Plot not yet generated"
        self.plot_generated = False
