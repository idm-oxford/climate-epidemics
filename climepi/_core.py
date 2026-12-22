"""
Core module for the climepi package.

Contains the ClimEpiDatasetAccessor class for xarray datasets.
"""

from __future__ import annotations

from typing import Any, Hashable, Literal, TypeVar, overload

# Lazy imports (PEP 810) on Python 3.15+; no-op on earlier versions.
__lazy_modules__ = ["scipy.stats", "holoviews", "xarray.plot.utils"]

import holoviews as hv
import numpy as np
import pandas as pd
import param
import scipy.stats
import xarray as xr
from xarray.plot.utils import label_from_attrs

from climepi._ensemble_stats import (
    _DEFAULT_POLYFIT_DEG,
    _ensemble_stats_direct,
    _ensemble_stats_fit,
    _resolve_internal_variability_method,
)
from climepi._geocoding import geocode
from climepi._xcdat import (
    BoundsAccessor,  # noqa
    TemporalAccessor,  # noqa
    _infer_freq,
    center_times,
)
from climepi.epimod._base_classes import EpiModel
from climepi.utils import (
    add_bnds_from_other,
    add_var_attrs_from_other,
    list_non_bnd_data_vars,
)

_T_Xarray = TypeVar("_T_Xarray", xr.Dataset, xr.DataArray)

# Time steps more than this many times the median time step are gaps in plots.
_TIME_GAP_FACTOR = 1.5


@xr.register_dataset_accessor("climepi")
class ClimEpiDatasetAccessor:
    """
    Accessor for :class:`xarray.Dataset` objects accessed via the ``climepi`` attribute.

    Provides a range of methods, including for running epidemiological models, temporal
    averaging, analyzing uncertainty, and plotting.

    Parameters
    ----------
    dataset : xarray.Dataset
        A dataset object.
    """

    def __init__(self, dataset: xr.Dataset) -> None:
        self._obj = dataset

    def run_epi_model(self, epi_model: EpiModel, **kwargs: Any) -> xr.Dataset:
        """
        Run the epidemiological model on a climate dataset.

        Parameters
        ----------
        epi_model : climepi.epimod.EpiModel
            The epidemiological model to run.
        **kwargs : dict, optional
            Keyword arguments to pass to the model's run method. For suitability models,
            passing ``return_yearly_portion_suitable=True`` will return the number of
            days/months suitable each year (depending on the resolution of the data),
            rather than the full suitability dataset. Additionally passing a value for
            ``suitability_threshold`` will then set the minimum suitability threshold
            for a day/month to be considered suitable (default is 0), and passing
            ``drop_incomplete=True`` will leave out years that the data do not fully
            cover (default is ``False``).

        Returns
        -------
        xarray.Dataset:
            The output of the model's ``run()`` method.
        """
        ds_epi = epi_model.run(self._obj, **kwargs)
        return ds_epi

    @overload
    def sel_geo(
        self,
        location: list[str],
        lon: list[float | None] | None = None,
        lat: list[float | None] | None = None,
        **kwargs: Any,
    ) -> xr.Dataset: ...
    @overload
    def sel_geo(
        self,
        location: str,
        lon: float | None = None,
        lat: float | None = None,
        **kwargs: Any,
    ) -> xr.Dataset: ...
    def sel_geo(self, location, lon=None, lat=None, **kwargs):
        """
        Get data for the nearest grid point(s) to a specified location(s).

        Finds the nearest grid point(s) using either provided longitude and latitude
        values, or if these are not provided, using geopy's
        :class:`~geopy.geocoders.Nominatim` geocoder (uses OpenStreetMap data
        https://openstreetmap.org/copyright). Returns a dataset with a new "location"
        coordinate, which is used as a dimension coordinate in place of the lon and lat
        coordinates if multiple locations are provided. When a single location is
        geocoded, the full address found is stored in the ``geocoded_address``
        attribute of the ``location`` coordinate, so that the match can be checked.

        Geocoding uses a public service whose usage policy
        (https://operations.osmfoundation.org/policies/nominatim/) does not allow looking
        up large numbers of places. Provide longitude and latitude values in that case.

        Parameters
        ----------
        location : str or list of str
            Name(s) of the location(s) to select. If ``lon`` and ``lat`` are not
            provided, the location(s) will be geocoded using geopy's
            :class:`~geopy.geocoders.Nominatim` geocoder, with the location(s) provided
            used as search strings.
        lon : float or list of float, optional
            Longitude(s) of the location(s) to select. If provided, ``lat`` must also be
            provided. If ``location`` is a list, ``lon`` and ``lat`` must also be lists
            of the same length (if provided). If not provided, the location(s) will be
            geocoded using geopy's :class:`~geopy.geocoders.Nominatim` geocoder.
        lat : float or list of float, optional
            Latitude(s) of the location(s) to select. If provided, ``lon`` must also be
            provided. If ``location`` is a list, ``lon`` and ``lat`` must also be lists
            of the same length (if provided). If not provided, the location(s) will be
            geocoded using geopy's :class:`~geopy.geocoders.Nominatim` geocoder.
        **kwargs : dict, optional
            Additional keyword arguments to pass to the geocode method of the
            :class:`~geopy.geocoders.Nominatim` geocoder.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the data for the specified location.
        """
        if isinstance(location, list):
            if lon is None and lat is None:
                lon = [None] * len(location)
                lat = [None] * len(location)
            if not (isinstance(lon, list) and isinstance(lat, list)):
                raise ValueError(
                    "If 'location' is a list, 'lon' and 'lat' must also be lists if "
                    "provided."
                )
            ds_list = [
                self.sel_geo(location_curr, lon=lon_curr, lat=lat_curr, **kwargs)
                for location_curr, lon_curr, lat_curr in zip(
                    location, lon, lat, strict=True
                )
            ]
            concat_vars = [var for var in self._obj.data_vars if var != "time_bnds"]
            ds_new = xr.concat(
                ds_list,
                dim="location_dim",  # if "location", time_bnds seems to be concatenated
                data_vars=concat_vars,
                coords=["lat", "lon", "location"],
            ).swap_dims(location_dim="location")
            # Concatenation keeps the first location's attributes, so drop its address.
            ds_new["location"].attrs.pop("geocoded_address", None)
            return ds_new
        address = None
        if lon is None and lat is None:
            location_geopy = geocode(location, **kwargs)
            lat = location_geopy.latitude
            lon = location_geopy.longitude  # in the range [-180, 180]
            address = location_geopy.address
        elif lon is None or lat is None:
            raise ValueError(
                "If 'lon' or 'lat' is provided, both 'lon' and 'lat' must be provided.",
            )
        lon_min = min(self._obj.lon)
        lon_max = max(self._obj.lon)
        if lon_max > 180.0001:
            # Deals with the case where the longitude co-ordinates of the dataset are in
            # the range [0, 360] (slightly crude)
            lon = lon % 360
        if lon > lon_max and (lon_min - (lon - 360)) < (lon - lon_max):
            lon = lon - 360
        elif lon < lon_min and ((lon + 360) - lon_max) < (lon_min - lon):
            lon = lon + 360
        ds_new = self._obj.sel(lat=lat, lon=lon, method="nearest")
        ds_new = ds_new.assign_coords(location=location)
        if address is not None:
            ds_new["location"].attrs["geocoded_address"] = address
        return ds_new

    def temporal_group_average(
        self,
        data_var: Hashable | list[Hashable] | None = None,
        frequency: Literal["daily", "monthly", "yearly"] = "yearly",
        *,
        drop_incomplete: bool = False,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Compute the group average of a data variable.

        Wraps :meth:`xcdat.temporal.group_average`.

        Parameters
        ----------
        data_var : Hashable or list of Hashable, optional
            Name(s) of the data variable(s) to compute the group average for. If not
            provided, all non-bounds data variables will be used.
        frequency : str, optional
            Frequency to compute the group average for (options are 'yearly', 'monthly'
            or 'daily'). Default is 'yearly'.
        drop_incomplete : bool, optional
            Whether to leave out each period (year, month or day) that the time bounds
            of the data do not fully cover, such as a year for which there are only
            data for some months. A period is complete if the summed lengths of the
            time steps in it (from the time bounds, which are added if not present)
            match its length. A ``ValueError`` is raised if no period is complete.
            Default is ``False``, which averages over the time steps in each period,
            however few.
        **kwargs : dict, optional
            Additional keyword arguments to pass to
            :meth:`xcdat.temporal.group_average`.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the group average of the selected data
            variable(s) at the specified frequency.
        """
        try:
            data_var = self._process_data_var_argument(data_var)
        except ValueError:
            data_var_list = self._process_data_var_argument(data_var, as_list=True)
            return xr.merge(
                [
                    self.temporal_group_average(
                        data_var_curr,
                        frequency,
                        drop_incomplete=drop_incomplete,
                        **kwargs,
                    )
                    for data_var_curr in data_var_list
                ],
                compat="no_conflicts",  # will become xarray default
            )
        if np.issubdtype(self._obj[data_var].dtype, np.integer) or np.issubdtype(
            self._obj[data_var].dtype, bool
        ):
            # Workaround for bug in xcdat temporal.group_average using integer or
            # boolean data types
            ds_copy = self._obj.copy()
            ds_copy[data_var] = ds_copy[data_var].astype("float64")
            return ds_copy.climepi.temporal_group_average(
                data_var, frequency, drop_incomplete=drop_incomplete, **kwargs
            )
        xcdat_freq_map: dict[str, Literal["year", "month", "day"]] = {
            "yearly": "year",
            "monthly": "month",
            "daily": "day",
        }
        xcdat_freq = xcdat_freq_map[frequency]
        # Add time bounds if necessary and ensure these are loaded into memory (can
        # play weirdly with Dask otherwise)
        ds_in = self._obj.bounds.add_missing_bounds(axes="T")
        if "calendar" not in ds_in.time.encoding:
            # xcdat reads the calendar from the encoding, which is only set for data
            # read from files (not, e.g., for lazily opened ERA5 data).
            time = ds_in.time.copy()
            time.encoding["calendar"] = time.dt.calendar
            ds_in = ds_in.assign_coords(time=time)
        ds_in["time_bnds"] = ds_in["time_bnds"].compute()
        # Compute the group average
        ds_m = ds_in.temporal.group_average(data_var, freq=xcdat_freq, **kwargs)
        # Add time bounds (xcdat add_time_bounds does not work for a single time point,
        # so a single time point is temporarily repeated)
        n_time = ds_m.time.size
        ds_m = (
            ds_m.isel(time=[0, 0] if n_time == 1 else slice(None))
            .bounds.add_time_bounds(method="freq", freq=xcdat_freq)
            .isel(time=slice(n_time))
        )
        # Center times. Workaround for bug in xcdat.center_times when longitude and/or
        # latitude are non-dimension singleton coordinates (otherwise, longitude and/or
        # latitude are incorrectly treated as time coordinates, leading to an error
        # being raised)
        centered_times = center_times(ds_m[["time", "time_bnds"]])
        ds_m["time"] = centered_times.time
        ds_m["time_bnds"] = centered_times.time_bnds
        if drop_incomplete:
            ds_m = _drop_incomplete_periods(ds_m, ds_in, period=xcdat_freq)
        return ds_m

    def yearly_average(
        self,
        data_var: Hashable | list[Hashable] | None = None,
        *,
        drop_incomplete: bool = False,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Compute the yearly mean of a data variable.

        Thin wrapper around :meth:`~xarray.Dataset.climepi.temporal_group_average`.

        Parameters
        ----------
        data_var : Hashable or list of Hashable, optional
            Name(s) of the data variable(s) to compute the yearly mean for. If not
            provided, all non-bounds data variables will be used.
        drop_incomplete : bool, optional
            Whether to leave out years that the time bounds of the data do not fully
            cover (see :meth:`~xarray.Dataset.climepi.temporal_group_average`). Default
            is ``False``.
        **kwargs : dict, optional
            Additional keyword arguments to pass to
            :meth:`xcdat.temporal.group_average`.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the yearly mean of the selected data variable(s).
        """
        return self.temporal_group_average(
            data_var=data_var,
            frequency="yearly",
            drop_incomplete=drop_incomplete,
            **kwargs,
        )

    def monthly_average(
        self,
        data_var: Hashable | list[Hashable] | None = None,
        *,
        drop_incomplete: bool = False,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Compute the monthly mean of a data variable.

        Thin wrapper around :meth:`~xarray.Dataset.climepi.temporal_group_average`.

        Parameters
        ----------
        data_var : Hashable or list of Hashable, optional
            Name(s) of the data variable(s) to compute the monthly mean for. If not
            provided, all non-bounds data variables will be used.
        drop_incomplete : bool, optional
            Whether to leave out months that the time bounds of the data do not fully
            cover (see :meth:`~xarray.Dataset.climepi.temporal_group_average`). Default
            is ``False``.
        **kwargs : dict, optional
            Additional keyword arguments to pass to
            :meth:`xcdat.temporal.group_average`.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the monthly mean of the selected data
            variable(s).
        """
        return self.temporal_group_average(
            data_var=data_var,
            frequency="monthly",
            drop_incomplete=drop_incomplete,
            **kwargs,
        )

    def yearly_portion_suitable(
        self,
        suitability_var_name: Hashable | None = None,
        suitability_threshold: float = 0,
        *,
        drop_incomplete: bool = False,
    ) -> xr.Dataset:
        """
        Calculate the portion of each year that is suitable given suitability data.

        Suitability data must be provided on either a monthly or daily basis; the
        suitable portion of each year is given as the number of months or days that are
        suitable in the respective cases.

        Parameters
        ----------
        suitability_var_name : Hashable, optional
            Name of the suitability variable to use. If not provided, the method will
            attempt to automatically select a suitable variable.
        suitability_threshold : float, optional
            Minimum suitability threshold for a month to be considered suitable. Default
            is 0.
        drop_incomplete : bool, optional
            Whether to leave out years that the time bounds of the data do not fully
            cover (see :meth:`~xarray.Dataset.climepi.temporal_group_average`), rather
            than counting the suitable months or days in the part of the year covered.
            Default is ``False``.

        Returns
        -------
        xarray.Dataset:
            Dataset with a single non-bounds data variable 'portion_suitable', with
            units of months (for monthly suitability data) or days (for daily
            suitability data) each year.
        """
        if suitability_var_name is None:
            non_bnd_data_vars = list_non_bnd_data_vars(self._obj)
            if len(non_bnd_data_vars) == 1:
                suitability_var_name = non_bnd_data_vars[0]
            elif "suitability" in non_bnd_data_vars:
                suitability_var_name = "suitability"
            else:
                raise ValueError(
                    """No suitability data found. To calculate the number of months
                    suitable from a climate dataset, first run the suitability model and
                    then apply this method to the output dataset. If the suitability
                    variable is not named 'suitability', specify the name using the
                    suitability_var_name argument.""",
                )
        freq_xcdat = _infer_freq(self._obj.time)
        if freq_xcdat not in ["month", "day"]:
            raise ValueError(
                "Suitability data must be provided on either a monthly or daily "
                f"basis. Inferred frequency of the time coordinate is '{freq_xcdat}'.",
            )
        da_suitability = self._obj[suitability_var_name]
        ds_suitable_bool = xr.Dataset(
            {"suitable": da_suitability > suitability_threshold}
        )
        ds_portion_suitable = (
            ds_suitable_bool.groupby("time.year")
            .sum("time")
            .rename(suitable="portion_suitable", year="time")
        )
        # Convert years to datetime objects and add bounds (leaving out incomplete years
        # if required) - note this approach involves calculating a yearly average and is
        # likely inefficient, particularly if not using Dask.
        ds_yearly_avg = self._obj.climepi.yearly_average(
            suitability_var_name, drop_incomplete=drop_incomplete
        )
        ds_portion_suitable = ds_portion_suitable.sel(
            time=ds_yearly_avg.time.dt.year.values
        ).assign_coords(time=ds_yearly_avg.time)
        ds_portion_suitable = add_bnds_from_other(ds_portion_suitable, ds_yearly_avg)
        # Add long_name attribute
        ds_portion_suitable["portion_suitable"].attrs = {
            "long_name": f"{freq_xcdat.capitalize()}s where {suitability_var_name} > "
            + str(suitability_threshold)
        }
        return ds_portion_suitable

    def ensemble_stats(
        self,
        data_var: Hashable | list[Hashable] | None = None,
        uncertainty_level: float = 90,
        internal_variability_method: Literal["direct", "polyfit", "splinefit"]
        | None = None,
        deg: int = _DEFAULT_POLYFIT_DEG,
        lam: float | None = None,
    ) -> xr.Dataset:
        """
        Compute a range of ensemble statistics for a data variable.

        Boolean data (e.g. whether each day is suitable) are treated as 0 and 1.

        Parameters
        ----------
        data_var : Hashable or list of Hashable, optional
            Name(s) of the data variable(s) to compute the ensemble statistics for.
            If not provided, all non-bounds data variables will be used.
        uncertainty_level : float, optional
            Uncertainty level (percentage) for computing ensemble percentiles. Default
            is 90.
        internal_variability_method : str, optional
            Whether to compute statistics directly at each time point ('direct') or to
            estimate them using a polynomial ('polyfit') or spline ('splinefit') fit to
            the time series, assuming the variance is constant in time. By default, the
            'direct' method is used if multiple realizations are available (i.e., the
            dataset has a non-singleton 'realization' dimension), and the 'polyfit'
            method is used if only a single realization is available, provided there are
            more than ``deg + 1`` time points to estimate the variance from (otherwise,
            internal variability is not estimated). Note that if the 'splinefit' method
            is used and the dataset has a non-singleton 'realization' dimension, then
            the spline fit is applied to the mean of the realizations at each time
            point.
        deg : int, optional
            Degree of the polynomial to fit to the time series if using the 'polyfit'
            method (ignored if using other methods). Default is 3.
        lam: float, optional
            Smoothing parameter passed to
            :meth:`scipy.interpolate.make_smoothing_spline` if using the 'splinefit'
            method (ignored if using other methods). Default is ``None``.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the computed ensemble statistics for the
            selected data variable(s).
        """
        # Process the data variable argument
        data_var_list = self._process_data_var_argument(data_var, as_list=True)
        # Drop bounds for now (re-add at end)
        ds_raw = _bool_as_float(self._obj[data_var_list])
        internal_variability_method = _resolve_internal_variability_method(
            self._obj, internal_variability_method, deg=deg
        )
        if internal_variability_method == "direct":
            ds_stat = _ensemble_stats_direct(
                ds_raw, uncertainty_level=uncertainty_level
            )
        elif internal_variability_method in ["polyfit", "splinefit"]:
            ds_stat = _ensemble_stats_fit(
                ds_raw,
                uncertainty_level=uncertainty_level,
                internal_variability_method=internal_variability_method,
                deg=deg,
                lam=lam,
            )
        else:
            raise ValueError(
                "Invalid value for internal_variability_method "
                f"'{internal_variability_method}'. Valid methods are 'direct', "
                "'polyfit' and 'splinefit'."
            )
        ds_stat.attrs = self._obj.attrs
        ds_stat = add_var_attrs_from_other(ds_stat, self._obj, var=data_var_list)
        ds_stat = add_bnds_from_other(ds_stat, self._obj)
        return ds_stat

    def variance_decomposition(
        self,
        data_var: Hashable | list[Hashable] | None = None,
        fraction: bool = False,
        internal_variability_method: Literal["direct", "polyfit", "splinefit"]
        | None = None,
        deg: int = _DEFAULT_POLYFIT_DEG,
        lam: float | None = None,
    ) -> xr.Dataset:
        """
        Decompose variance contributions from different climate uncertainty sources.

        Partitions the variance of a data variable at each time point into contributions
        from internal variability, model uncertainty and scenario uncertainty.
        Boolean data (e.g. whether each day is suitable) are treated as 0 and 1.

        Parameters
        ----------
        data_var : Hashable or list of Hashable, optional
            Name of the data variable(s) to decompose.
        fraction : bool, optional
            Whether to calculate the variance contributions as fractions of the total
            variance at each time, rather than the raw variances. Default is ``False``.
        internal_variability_method : str, optional
            Whether to characterize internal variability by computing ensemble
            statistics directly at each time point ('direct') or by estimating them
            using a polynomial ('polyfit') or spline ('splinefit') fit to the time
            series, assuming the variance is constant in time. By default, the 'direct'
            method is used if multiple realizations are available (i.e., the dataset has
            a non-singleton 'realization' dimension), and the 'polyfit' method is used
            if only a single realization is available, provided there are more than
            ``deg + 1`` time points to estimate the variance from (otherwise, internal
            variability is not estimated).
        deg : int, optional
            Degree of the polynomial to fit to the time series if using the 'polyfit'
            method (ignored if using other methods). Default is 3.
        lam: float, optional
            Smoothing parameter passed to
            :meth:`scipy.interpolate.make_smoothing_spline` if using the 'splinefit'
            method (ignored if using other methods). Default is ``None``.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the variance decomposition of the selected data
            variable(s) along a new 'source' dimension.
        """
        data_var_list = self._process_data_var_argument(data_var, as_list=True)
        for dim in ["scenario", "model"]:
            # Deal with cases with a single scenario and/or model that is not a
            # dimension
            if dim not in self._obj[data_var_list].dims:
                ds_expanded = self._obj.copy()
                for data_var_curr in data_var_list:
                    ds_expanded[data_var_curr] = ds_expanded[data_var_curr].expand_dims(
                        dim=dim
                    )
                return ds_expanded.climepi.variance_decomposition(
                    data_var_list,
                    fraction=fraction,
                    internal_variability_method=internal_variability_method,
                    deg=deg,
                    lam=lam,
                )
        # Calculate or estimate ensemble statistics characterizing internal variability
        ds_stat = self.ensemble_stats(
            data_var_list,
            internal_variability_method=internal_variability_method,
            deg=deg,
            lam=lam,
        )[data_var_list]
        # Calculate the internal, model and scenario contributions to the variance
        ds_var_internal = ds_stat.sel(stat="var", drop=True).mean(
            dim=["scenario", "model"]
        )
        ds_var_model = (
            ds_stat.sel(stat="mean", drop=True).var(dim="model").mean(dim="scenario")
        )
        ds_var_scenario = (
            ds_stat.sel(stat="mean", drop=True).mean(dim="model").var(dim="scenario")
        )
        ds_var_decomp = xr.concat(
            [ds_var_internal, ds_var_model, ds_var_scenario],
            dim=xr.Variable("source", ["internal", "model", "scenario"]),
            coords="minimal",
        )
        # Express contributions as a fraction of the total variance if required
        if fraction:
            ds_var_decomp = ds_var_decomp / ds_var_decomp.sum(dim="source")
        # Copy and update attributes and bounds
        ds_var_decomp = add_bnds_from_other(ds_var_decomp, self._obj)
        ds_var_decomp.attrs = self._obj.attrs.copy()
        if fraction:
            for data_var_curr in data_var_list:
                ds_var_decomp[data_var_curr].attrs["long_name"] = "Fraction of variance"
                ds_var_decomp[data_var_curr].attrs.pop("units", None)
        else:
            ds_var_decomp = add_var_attrs_from_other(
                ds_var_decomp, self._obj, var=data_var_list
            )
            for data_var_curr in data_var_list:
                if "units" in ds_var_decomp[data_var_curr].attrs:
                    units_in = ds_var_decomp[data_var_curr].attrs["units"]
                    if any(x in units_in for x in ["/", " ", "^"]):
                        units_in = "(" + units_in + ")"
                    ds_var_decomp[data_var_curr].attrs["units"] = units_in + "²"
                if "long_name" in ds_var_decomp[data_var_curr].attrs:
                    long_name_in = ds_var_decomp[data_var_curr].attrs["long_name"]
                    long_name_in = long_name_in[0].lower() + long_name_in[1:]
                    ds_var_decomp[data_var_curr].attrs["long_name"] = (
                        "Variance of " + long_name_in
                    )
                else:
                    ds_var_decomp[data_var_curr].attrs["long_name"] = (
                        "Variance of " + str(data_var_curr)
                    )
        return ds_var_decomp

    def uncertainty_interval_decomposition(
        self,
        data_var: Hashable | list[Hashable] | None = None,
        uncertainty_level: float = 90,
        internal_variability_method: Literal["direct", "polyfit", "splinefit"]
        | None = None,
        deg: int = _DEFAULT_POLYFIT_DEG,
        lam: float | None = None,
    ) -> xr.Dataset:
        """
        Decompose uncertainty interval contributions.

        Partitions the uncertainty interval of a data variable at each time point into
        contributions from internal variability, model uncertainty and scenario
        uncertainty. Boolean data (e.g. whether each day is suitable) are treated as 0
        and 1.

        Parameters
        ----------
        data_var : Hashable or list of Hashable, optional
            Name(s) of the data variable to decompose.
        uncertainty_level : float, optional
            Uncertainty level for the uncertainty intervals (percentage). Default is 90.
        internal_variability_method : str, optional
            Whether to characterize internal variability by computing ensemble
            statistics directly at each time point ('direct') or by estimating them
            using a polynomial ('polyfit') or spline ('splinefit') fit to the time
            series, assuming the variance is constant in time. By default, the 'direct'
            method is used if multiple realizations are available (i.e., the dataset has
            a non-singleton 'realization' dimension), and the 'polyfit' method is used
            if only a single realization is available, provided there are more than
            ``deg + 1`` time points to estimate the variance from (otherwise, internal
            variability is not estimated).
        deg : int, optional
            Degree of the polynomial to fit to the time series if using the 'polyfit'
            method (ignored if using other methods). Default is 3.
        lam: float, optional
            Smoothing parameter passed to
            :meth:`scipy.interpolate.make_smoothing_spline` if using the 'splinefit'
            method (ignored if using other methods). Default is ``None``.

        Returns
        -------
        xarray.Dataset
            A new dataset containing the uncertainty interval decomposition of the
            selected data variable(s) along a new 'level' dimension.
        """
        data_var_list = self._process_data_var_argument(data_var, as_list=True)
        internal_variability_method = _resolve_internal_variability_method(
            self._obj, internal_variability_method, deg=deg
        )
        # Drop bounds for now
        ds_raw = _bool_as_float(self._obj[data_var_list].squeeze())
        # Make "scenario", "model" and "realization" dimensions of the data variable if
        # they are not present or are (singleton) non-dimension coordinates (reduces
        # number of cases to handle; note this partially reverses the effect of the
        # squeeze operation above, which still removes other singleton dimensions).
        for dim in ["scenario", "model", "realization"]:
            if dim not in ds_raw.dims:
                ds_raw = ds_raw.expand_dims(dim)
        # Get ensemble statistics, baseline estimate, and if necessary a decomposition
        # of the variance and z value for approximate uncertainty intervals
        ds_stat = ds_raw.climepi.ensemble_stats(
            uncertainty_level=uncertainty_level,
            internal_variability_method=internal_variability_method,
            deg=deg,
            lam=lam,
        )
        ds_baseline = ds_stat.sel(stat="mean", drop=True).mean(
            dim=["scenario", "model"], keep_attrs=True
        )
        ds_var_decomp = ds_raw.climepi.variance_decomposition(
            fraction=False,
            internal_variability_method=internal_variability_method,
            deg=deg,
            lam=lam,
        )
        z = scipy.stats.norm.ppf(0.5 + uncertainty_level / 200)
        # Create a dataset for the uncertainty interval decomposition
        multiple_realizations = ds_raw.realization.size > 1
        if multiple_realizations or (internal_variability_method != "direct"):
            # Obtain uncertainty interval contribution from internal variability if there
            # are multiple realizations or if internal variability is to be estimated
            if ds_raw.scenario.size == 1 and ds_raw.model.size == 1:
                ds_internal_lower = ds_stat.squeeze(
                    ["model", "scenario"], drop=True
                ).sel(stat="lower", drop=True)
                ds_internal_upper = ds_stat.squeeze(
                    ["model", "scenario"], drop=True
                ).sel(stat="upper", drop=True)
            else:
                ds_std_internal = np.sqrt(
                    ds_var_decomp.sel(source="internal", drop=True)
                )
                ds_internal_lower = ds_baseline - z * ds_std_internal
                ds_internal_upper = ds_baseline + z * ds_std_internal
        else:
            ds_internal_lower = ds_baseline
            ds_internal_upper = ds_baseline
        if ds_raw.model.size > 1:
            # Model variability if there are multiple models
            if ds_raw.scenario.size == 1 and not (
                multiple_realizations or (internal_variability_method != "direct")
            ):
                ds_model_lower = (
                    ds_raw.squeeze(["scenario", "realization"], drop=True)
                    .quantile(0.5 - uncertainty_level / 200, dim="model")
                    .drop_vars("quantile")
                )
                ds_model_upper = (
                    ds_raw.squeeze(["scenario", "realization"], drop=True)
                    .quantile(0.5 + uncertainty_level / 200, dim="model")
                    .drop_vars("quantile")
                )
            else:
                ds_std_internal_model = np.sqrt(
                    ds_var_decomp.sel(source=["internal", "model"]).sum(dim="source")
                )
                ds_model_lower = ds_baseline - z * ds_std_internal_model
                ds_model_upper = ds_baseline + z * ds_std_internal_model
        else:
            ds_model_lower = ds_internal_lower
            ds_model_upper = ds_internal_upper
        if ds_raw.scenario.size > 1:
            # Scenario variability if there are multiple scenarios
            if ds_raw.model.size == 1 and not (
                multiple_realizations or (internal_variability_method != "direct")
            ):
                ds_scenario_lower = (
                    ds_raw.squeeze(["model", "realization"], drop=True)
                    .quantile(0.5 - uncertainty_level / 200, dim="scenario")
                    .drop_vars("quantile")
                )
                ds_scenario_upper = (
                    ds_raw.squeeze(["model", "realization"], drop=True)
                    .quantile(0.5 + uncertainty_level / 200, dim="scenario")
                    .drop_vars("quantile")
                )
            else:
                ds_std_internal_model_scenario = np.sqrt(
                    ds_var_decomp.sum(dim="source")
                )
                ds_scenario_lower = ds_baseline - z * ds_std_internal_model_scenario
                ds_scenario_upper = ds_baseline + z * ds_std_internal_model_scenario
        else:
            ds_scenario_lower = ds_model_lower
            ds_scenario_upper = ds_model_upper
        # Combine into a single dataset
        ds_decomp = xr.concat(
            [
                ds_scenario_lower,
                ds_model_lower,
                ds_internal_lower,
                ds_baseline,
                ds_internal_upper,
                ds_model_upper,
                ds_scenario_upper,
            ],
            dim=xr.Variable(
                "level",
                [
                    "scenario_lower",
                    "model_lower",
                    "internal_lower",
                    "baseline",
                    "internal_upper",
                    "model_upper",
                    "scenario_upper",
                ],
            ),
        )
        # Copy and update attributes and bounds
        ds_decomp.attrs = self._obj.attrs
        ds_decomp = add_bnds_from_other(ds_decomp, self._obj)
        ds_decomp = add_var_attrs_from_other(ds_decomp, self._obj, var=data_var_list)
        return ds_decomp

    def plot_time_series(
        self, data_var: Hashable | None = None, **kwargs: Any
    ) -> param.Parameterized:
        """
        Generate a time series plot of a data variable.

        Wraps :meth:`hvplot.hvPlot.line`, or :meth:`hvplot.hvPlot.scatter` when
        there is a single timestamp.

        Lines break at gaps in time, so that, for example, monthly data for only 2020
        and 2100 are not joined across the years between. A gap is a time step more
        than 1.5 times the median time step (so gaps are only found among three or
        more times), and a time point with missing values is inserted at its midpoint.
        A time point that a gap would leave on its own is joined to its neighbors
        instead, since a line cannot show a single point. Boolean data (e.g. whether each day is suitable) are plotted as 0 and 1.

        Parameters
        ----------
        data_var : Hashable, optional
            Name of the data variable to plot. If not provided, the function
            will attempt to automatically select a suitable variable.
        **kwargs : dict
            Additional keyword arguments to pass to the plotting method.

        Returns
        -------
        :mod:`holoviews` object
            The resulting time series plot.
        """
        import hvplot.xarray  # noqa  (registers DataArray.hvplot accessor)

        data_var = self._process_data_var_argument(data_var)
        da_plot = _bool_as_float(self._obj[data_var])
        singleton_dims = [
            dim for dim, size in da_plot.sizes.items() if dim != "time" and size == 1
        ]
        da_plot = _insert_time_gaps(da_plot.squeeze(dim=singleton_dims))
        kwargs_hvplot = {"x": "time", **kwargs}
        if da_plot.sizes.get("time") == 1:
            return da_plot.hvplot.scatter(**kwargs_hvplot)
        return da_plot.hvplot.line(**kwargs_hvplot)

    def plot_map(
        self,
        data_var: Hashable | None = None,
        mask_ocean: bool = True,
        mask_lakes: bool = True,
        **kwargs: Any,
    ) -> param.Parameterized:
        """
        Generate a map plot of a data variable.

        Wraps :meth:`hvplot.hvPlot.quadmesh`. Data with longitudes from 0 to 360 are
        plotted with longitudes from -180 to 180 (centering global maps on the prime
        meridian), unless this would split a region crossing the antimeridian. The data
        need at least two latitudes and two longitudes, from which the extent of each
        grid cell is found.

        Parameters
        ----------
        data_var : Hashable, optional
            Name of the data variable to plot. Should be provided unless there is a
            single non-bounds data variable.
        mask_ocean : bool, optional
            Whether to plot over ocean areas in white. Default is ``True``.
        mask_lakes : bool, optional
            Whether to plot over lake areas in white. Default is ``True``.
        **kwargs : dict, optional
            Additional keyword arguments to pass to :meth:`hvplot.hvPlot.quadmesh`.

        Returns
        -------
        :mod:`holoviews` object
            The resulting map plot.
        """
        import geoviews.feature as gf
        import hvplot.xarray  # noqa  (registers DataArray.hvplot accessor)

        data_var = self._process_data_var_argument(data_var)
        if min(self._obj.sizes.get("lat", 0), self._obj.sizes.get("lon", 0)) < 2:
            # HoloViews infers the extent of each cell from its neighbors, so draws a
            # single row of cells at half height and fails for a single column.
            raise ValueError(
                "Maps need at least two latitudes and two longitudes. Plot a time "
                "series instead."
            )
        da_plot = _center_longitudes(self._obj[[data_var]])[data_var]
        # quadmesh with project=True seems to require float dtype
        da_plot = da_plot.squeeze().astype(float)
        kwargs_hvplot = {
            "x": "lon",
            "y": "lat",
            "cmap": "viridis",
            "project": True,
            "geo": True,
            "rasterize": True,
            "features": ["borders", "coastline"],
            "dynamic": False,
            **kwargs,
        }
        plot_obj = da_plot.hvplot.quadmesh(**kwargs_hvplot)
        if mask_ocean:
            plot_obj *= gf.ocean(fill_color="white")
        if mask_lakes:
            plot_obj *= gf.lakes(fill_color="white")
        return plot_obj

    def plot_variance_decomposition(
        self,
        data_var: Hashable | None = None,
        fraction: bool = False,
        internal_variability_method: Literal["direct", "polyfit", "splinefit"]
        | None = None,
        deg: int = _DEFAULT_POLYFIT_DEG,
        lam: float | None = None,
        **kwargs: Any,
    ) -> param.Parameterized:
        """
        Plot decomposition of variance from different climate uncertainty sources.

        Partitions the variance of a data variable at each time point into contributions
        from internal variability, model uncertainty and scenario uncertainty, and
        creates an area plot showing these contributions over time.

        Wraps :meth:`hvplot.hvPlot.area`.

        Areas break at gaps in time, so that, for example, monthly data for only 2020
        and 2100 are not joined across the years between. A gap is a time step more
        than 1.5 times the median time step (so gaps are only found among three or
        more times). If there are gaps, the areas for each part of the data between
        gaps are drawn separately and overlaid. A time point that a gap would leave on
        its own is joined to its neighbors instead, since an area cannot show a single
        point.

        Parameters
        ----------
        data_var : Hashable, optional
            Name of the data variable to plot. Should be provided unless there is a
            single non-bounds data variable.
        fraction : bool, optional
            Whether to plot the variance contributions as fractions of the total
            variance at each time, rather than the raw variances. Default is ``False``.
        internal_variability_method : str, optional
            Whether to characterize internal variability by computing ensemble
            statistics directly at each time point ('direct') or by estimating them
            using a polynomial ('polyfit') or spline ('splinefit') fit to the time
            series, assuming the variance is constant in time. By default, the 'direct'
            method is used if multiple realizations are available (i.e., the dataset has
            a non-singleton 'realization' dimension), and the 'polyfit' method is used
            if only a single realization is available, provided there are more than
            ``deg + 1`` time points to estimate the variance from (otherwise, internal
            variability is not estimated).
        deg : int, optional
            Degree of the polynomial to fit to the time series if using the 'polyfit'
            method (ignored if using other methods). Default is 3.
        lam: float, optional
            Smoothing parameter passed to
            :meth:`scipy.interpolate.make_smoothing_spline` if using the 'splinefit'
            method (ignored if using other methods). Default is ``None``.
        **kwargs : dict, optional
            Additional keyword arguments to pass to :meth:`hvplot.hvPlot.area`.

        Returns
        -------
        :mod:`holoviews` object
            The resulting plot object.
        """
        data_var = self._process_data_var_argument(data_var)
        da_var_decomp = self.variance_decomposition(
            data_var,
            fraction=fraction,
            internal_variability_method=internal_variability_method,
            deg=deg,
            lam=lam,
        )[data_var]
        xlabel = (
            label_from_attrs(da_var_decomp.time).replace("[", "(").replace("]", ")")
        )
        ylabel = (  # Need to drop attrs to avoid issues with some versions of hvplot
            label_from_attrs(da_var_decomp)  # so first get ylabel from attrs
            .replace("[", "(")
            .replace("]", ")")
        )
        da_var_decomp = da_var_decomp.drop_attrs()
        ds_plot = xr.Dataset(
            {
                "Internal variability": da_var_decomp.sel(source="internal", drop=True),
                "Model uncertainty": da_var_decomp.sel(source="model", drop=True),
                "Scenario uncertainty": da_var_decomp.sel(source="scenario", drop=True),
            }
        ).squeeze()
        kwargs_hvplot = {
            "x": "time",
            "y": ["Internal variability", "Model uncertainty", "Scenario uncertainty"],
            "xlabel": xlabel,
            "ylabel": ylabel,
            "group_label": "Uncertainty type",
            # Cycle through three colors, so that the areas drawn on each side of a gap
            # in time match.
            "color": hv.Cycle().values[:3],
            **kwargs,
        }
        plot_obj = _plot_areas(ds_plot, **kwargs_hvplot)
        return plot_obj

    def plot_uncertainty_interval_decomposition(
        self,
        data_var: Hashable | None = None,
        uncertainty_level: float = 90,
        internal_variability_method: Literal["direct", "polyfit", "splinefit"]
        | None = None,
        deg: int = _DEFAULT_POLYFIT_DEG,
        lam: float | None = None,
        kwargs_baseline: dict[str, Any] | None = None,
        **kwargs_area: Any,
    ) -> hv.Overlay:
        """
        Plot contributions of climate uncertainty sources to uncertainty intervals.

        Generates a plume plot showing contributions of internal variability, model
        uncertainty and scenario uncertainty (as applicable) to uncertainty intervals
        for a data variable over time.

        Wraps :meth:`hvplot.hvPlot.area`.

        Areas and the baseline line break at gaps in time, so that, for example,
        monthly data for only 2020 and 2100 are not joined across the years between. A
        gap is a time step more than 1.5 times the median time step (so gaps are only
        found among three or more times). If there are gaps, each area is drawn
        separately for each part of the data between gaps, and a time point with
        missing values is inserted in the baseline at the midpoint of each gap. A time
        point that a gap would leave on its own is joined to its neighbors instead,
        since a line or area cannot show a single point.

        Parameters
        ----------
        data_var : Hashable, optional
            Name of the data variable to plot. Should be provided unless there is a
            single non-bounds data variable.
        uncertainty_level : float, optional
            Uncertainty level for the uncertainty intervals (percentage). Default is 90.
        internal_variability_method : str, optional
            Whether to characterize internal variability by computing ensemble
            statistics directly at each time point ('direct') or by estimating them
            using a polynomial ('polyfit') or spline ('splinefit') fit to the time
            series, assuming the variance is constant in time. By default, the 'direct'
            method is used if multiple realizations are available (i.e., the dataset has
            a non-singleton 'realization' dimension), and the 'polyfit' method is used
            if only a single realization is available, provided there are more than
            ``deg + 1`` time points to estimate the variance from (otherwise, internal
            variability is not estimated).
        deg : int, optional
            Degree of the polynomial to fit to the time series if using the 'polyfit'
            method (ignored if using other methods). Default is 3.
        lam: float, optional
            Smoothing parameter passed to
            :meth:`scipy.interpolate.make_smoothing_spline` if using the 'splinefit'
            method (ignored if using other methods). Default is ``None``.
        kwargs_baseline : dict, optional
            Additional keyword arguments to pass to :meth:`hvplot.hvPlot.line` for the
            baseline estimate.
        **kwargs_area : dict, optional
            Additional keyword arguments to pass to :meth:`hvplot.hvPlot.area` for the
            uncertainty interval plots.

        Returns
        -------
        :class:`holoviews.Overlay`
            The resulting plot object.
        """
        import hvplot.xarray  # noqa  (registers Dataset.hvplot accessor)

        data_var = self._process_data_var_argument(data_var)
        internal_variability_method = _resolve_internal_variability_method(
            self._obj, internal_variability_method, deg=deg
        )
        da_decomp = self.uncertainty_interval_decomposition(
            data_var,
            uncertainty_level=uncertainty_level,
            internal_variability_method=internal_variability_method,
            deg=deg,
            lam=lam,
        )[data_var]
        xlabel = label_from_attrs(da_decomp.time).replace("[", "(").replace("]", ")")
        ylabel = (  # Need to drop attrs to avoid issues with some versions of hvplot
            label_from_attrs(da_decomp)  # so first get ylabel from attrs
            .replace("[", "(")
            .replace("]", ")")
        )
        da_decomp = da_decomp.drop_attrs()
        kwargs_baseline_in = {} if kwargs_baseline is None else kwargs_baseline
        kwargs_area_in = {} if kwargs_area is None else kwargs_area
        kwargs_baseline = {
            **{
                "x": "time",
                "label": "Mean",
                "color": "black",
                "xlabel": xlabel,
                "ylabel": ylabel,
            },
            **kwargs_baseline_in,
        }
        colors = hv.Cycle().values
        kwargs_area = {
            **{
                "x": "time",
                "alpha": 0.6,
            },
            **kwargs_area_in,
        }
        kwargs_internal = {
            "label": "Internal variability",
            "color": colors[0],
            **kwargs_area,
        }
        kwargs_model = {"label": "Model uncertainty", "color": colors[1], **kwargs_area}
        kwargs_scenario = {
            "label": "Scenario uncertainty",
            "color": colors[2],
            **kwargs_area,
        }

        def plot_band(lower: str, upper: str, **kwargs: Any) -> param.Parameterized:
            # Plot the area between two levels of the decomposition.
            ds_band = xr.Dataset(
                {
                    "lower": da_decomp.sel(level=lower, drop=True),
                    "upper": da_decomp.sel(level=upper, drop=True),
                }
            )
            return _plot_areas(ds_band, y="lower", y2="upper", **kwargs)

        # Plot uncertainty intervals
        plot_obj_list = []
        if "scenario" in self._obj.dims and self._obj.scenario.size > 1:
            plot_obj_list.extend(
                [
                    plot_band("scenario_lower", "model_lower", **kwargs_scenario),
                    plot_band(
                        "model_upper",
                        "scenario_upper",
                        **{**kwargs_scenario, **{"label": None}},
                    ),
                ]
            )
        if "model" in self._obj.dims and self._obj.model.size > 1:
            plot_obj_list.extend(
                [
                    plot_band("model_lower", "internal_lower", **kwargs_model),
                    plot_band(
                        "internal_upper",
                        "model_upper",
                        **{**kwargs_model, **{"label": None}},
                    ),
                ]
            )
        if ("realization" in self._obj.dims and self._obj.realization.size > 1) or (
            internal_variability_method != "direct"
        ):
            plot_obj_list.append(
                plot_band("internal_lower", "internal_upper", **kwargs_internal)
            )
        # Plot the baseline estimate
        plot_obj_baseline = _insert_time_gaps(
            da_decomp.sel(level="baseline", drop=True)
        ).hvplot.line(**kwargs_baseline)
        plot_obj_list.append(plot_obj_baseline)
        # Collate the plots
        plot_obj = hv.Overlay(plot_obj_list).collate()
        return plot_obj

    @overload
    def _process_data_var_argument(
        self,
        data_var_in: Hashable | list[Hashable] | None = ...,
        as_list: Literal[False] = ...,
    ) -> Hashable: ...
    @overload
    def _process_data_var_argument(
        self,
        data_var_in: Hashable | list[Hashable] | None = ...,
        as_list: Literal[True] = ...,
    ) -> list[Hashable]: ...
    def _process_data_var_argument(self, data_var_in=None, as_list=False):
        # Method for processing the data_var argument in the various methods of the
        # ClimEpiDatasetAccessor class, in order to allow for automatic specification of
        # the data variable(s) if not provided, when this is possible.
        if data_var_in is not None:
            if as_list:
                if isinstance(data_var_in, list):
                    return data_var_in
                if isinstance(data_var_in, Hashable):
                    return [data_var_in]
                raise ValueError(
                    """The method only accepts a Hashable or list argument for the
                    data variable."""
                )
            if isinstance(data_var_in, Hashable):
                return data_var_in
            raise ValueError(
                """The method only accepts a Hashable argument for the data
                variable."""
            )
        non_bnd_data_vars = list_non_bnd_data_vars(self._obj)
        if as_list:
            return non_bnd_data_vars
        if len(non_bnd_data_vars) == 1:
            return non_bnd_data_vars[0]
        raise ValueError(
            """Multiple data variables present. The data variable to use must be
            specified."""
        )


class _IncompletePeriodsError(ValueError):
    """No period is fully covered by the data, so none is left to average over."""

    def __init__(self, period: str) -> None:
        super().__init__(
            f"The data do not fully cover any {period}, so no {period}s are left after "
            f"leaving out incomplete {period}s. Pass drop_incomplete=False to average "
            f"over the time steps in each {period}."
        )
        self.period = period

    def __reduce__(self) -> tuple[type, tuple[str]]:
        # Pickle the error (e.g. raised on a dask.distributed worker) by its period,
        # from which its message is written again.
        return type(self), (self.period,)


def _drop_incomplete_periods(
    ds_m: xr.Dataset, ds_in: xr.Dataset, period: Literal["year", "month", "day"]
) -> xr.Dataset:
    # Leave out each period of a temporal group average ds_m that the time bounds of the
    # averaged data ds_in do not fully cover, i.e. where the summed lengths of the time
    # steps in the period fall short of its length (with a relative tolerance allowing
    # for rounding in decoded times). Time steps are matched to periods by their year,
    # month and/or day, as in xcdat (whose output times may be cftime objects even if
    # the input times are not).
    lengths_in, lengths_m = (  # in seconds
        np.diff(ds["time_bnds"].transpose("time", ...).values, axis=1)[:, 0].astype(
            "timedelta64[ns]"
        )
        / np.timedelta64(1, "s")
        for ds in (ds_in, ds_m)
    )
    components = {
        "year": ["year"],
        "month": ["year", "month"],
        "day": ["year", "month", "day"],
    }[period]
    periods_in, periods_m = (
        pd.MultiIndex.from_arrays([getattr(ds.time.dt, c).values for c in components])
        for ds in (ds_in, ds_m)
    )
    period_inds = periods_m.get_indexer(periods_in)
    covered = np.bincount(period_inds, weights=lengths_in, minlength=len(lengths_m))
    complete = covered >= (1 - 1e-6) * lengths_m
    if not complete.any():
        raise _IncompletePeriodsError(period)
    return ds_m.isel(time=complete)


def _find_time_gaps(obj: xr.Dataset | xr.DataArray) -> np.ndarray:
    # Find gaps in time, i.e. time steps more than _TIME_GAP_FACTOR times the median
    # time step, returning the index of the time point that ends each gap. No gaps are
    # found in data with fewer than three times, or with times that do not strictly
    # increase. A gap that would leave a time point on its own (between two gaps, or a
    # gap and either end) is not counted, so the point is joined to its neighbors
    # rather than left out, as a line or area cannot show a single point.
    if "time" not in obj.indexes or obj.sizes["time"] < 3:
        return np.array([], dtype=int)
    time_deltas = np.diff(obj["time"].values).astype("timedelta64[ns]")
    if (time_deltas <= np.timedelta64(0, "ns")).any():
        return np.array([], dtype=int)
    gap_ends = (
        np.flatnonzero(time_deltas > _TIME_GAP_FACTOR * np.median(time_deltas)) + 1
    )
    # Number of time points in each part of the data between gaps.
    lengths = np.diff([0, *gap_ends, obj.sizes["time"]])
    return gap_ends[(lengths[:-1] > 1) & (lengths[1:] > 1)]


def _insert_time_gaps(obj: _T_Xarray) -> _T_Xarray:
    # Insert a time point with missing values at the midpoint of each gap in time, so
    # that plotted lines break at gaps instead of joining across them.
    gap_ends = _find_time_gaps(obj)
    if not gap_ends.size:
        return obj
    time_values = obj["time"].values
    gap_starts = time_values[gap_ends - 1]
    midpoints = gap_starts + (time_values[gap_ends] - gap_starts) / 2
    return obj.reindex(time=np.sort(np.concatenate([time_values, midpoints])))


def _bool_as_float(obj: _T_Xarray) -> _T_Xarray:
    # Convert boolean data (e.g. whether each day is suitable) to 0 and 1, since
    # interpolated quantiles and plot ranges need numbers.
    if isinstance(obj, xr.DataArray):
        return obj.astype(float) if obj.dtype == bool else obj
    return obj.assign(
        {
            name: obj[name].astype(float)
            for name in obj.data_vars
            if obj[name].dtype == bool
        }
    )


def _plot_areas(ds: xr.Dataset, **kwargs: Any) -> param.Parameterized:
    # Plot areas with hvplot.area, separately for each part of the data between gaps in
    # time (overlaid in a holoviews Overlay if there are gaps). Areas cannot be broken
    # at missing values inserted at gaps, since HoloViews then fails to draw cftime
    # times with Bokeh.
    import hvplot.xarray  # noqa  (registers Dataset.hvplot accessor)

    gap_ends = _find_time_gaps(ds)
    if not gap_ends.size:
        return ds.hvplot.area(**kwargs)
    parts = np.split(np.arange(ds.sizes["time"]), gap_ends)
    return hv.Overlay([ds.isel(time=part).hvplot.area(**kwargs) for part in parts])


def _center_longitudes(ds: xr.Dataset) -> xr.Dataset:
    # Express longitudes from -180 to 180 if any exceed 180, unless the largest gap
    # between neighboring longitudes would grow (as for a region crossing the
    # antimeridian, e.g. from 170 to 190).
    if "lon" not in ds.dims or ds.lon.size < 2 or not (ds.lon > 180).any():
        return ds
    lon = np.sort(ds.lon.values)
    swapped = np.sort((lon + 180) % 360 - 180)
    if np.diff(swapped).max() > np.diff(lon).max():
        return ds
    return ds.assign_coords(
        lon=ds.lon.copy(data=(ds.lon.values + 180) % 360 - 180)
    ).sortby("lon")
