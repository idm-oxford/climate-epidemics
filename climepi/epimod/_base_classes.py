"""
Base module of the epimod subpackage.

Provides a base epidemiological model class and a subclass for temperature- and/or
rainfall-dependent suitability models.
"""

import io
import math
import os
import re
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import pandas as pd
import param
import xarray as xr
from numpy.typing import ArrayLike

from climepi.utils import _NETCDF_SIGNATURES, add_bnds_from_other

# Coordinates of suitability tables, and their attributes in tables read from CSV files
# or constructed from fitted parameters.
_TABLE_COORD_ATTRS = {
    "temperature": {"long_name": "Temperature", "units": "°C"},
    "precipitation": {"long_name": "Precipitation", "units": "mm/day"},
}
# Names that climate data use for coordinates and their bounds, so that a suitability
# variable cannot have them.
_CLIMATE_COORDS = {
    *("time", "lat", "lon", "location", "scenario", "model", "realization"),
    *("time_bnds", "lat_bnds", "lon_bnds"),
}


class EpiModel:
    """
    Base class for epidemiological models. Intended to be subclassed.

    Subclasses must implement the ``run()`` method to run the main logic of the
    epidemiological model on a given climate dataset.
    """

    def __init__(self):
        pass

    def run(self, ds_clim: xr.Dataset) -> xr.Dataset:
        """
        Run the epidemiological model on a given climate dataset.

        Should be implemented by subclasses.

        Parameters
        ----------
        ds_clim : xarray.Dataset
            The input climate dataset.

        Returns
        -------
        xarray.Dataset
            The output epidemiological dataset.
        """
        raise NotImplementedError(
            "The run method should be implemented by subclasses of the base EpiModel "
            "class."
        )


class SuitabilityModel(EpiModel):
    """
    Generic class for suitability models.

    Attributes
    ----------
    temperature_range : list or tuple of two floats, optional
        A list or tuple of two floats defining the temperature range of suitability
        (in degrees Celsius). Only defined if the parameter ``temperature_range`` is
        provided.
    suitability_table : xarray.Dataset
        A dataset containing suitability values defined for different temperature
        values or temperature/precipitation combinations. Only defined if the parameter
        ``suitability_table`` is provided.

    Parameters
    ----------
    temperature_range : list or tuple of two floats, optional
        A list or tuple of two floats defining the temperature range of suitability
        (in degrees Celsius), where suitability is assumed to be 1 for temperatures
        within the range and 0 otherwise. Default is ``None``. Only one of
        ``temperature_range`` and ``suitability_table`` should be provided.
    suitability_table : xarray.Dataset, optional
        A dataset containing suitability values defined for different temperature
        values or temperature/precipitation combinations. The dataset should have a
        single data variable (with any desired name) with dimension(s) 'temperature'
        and, optionally, 'precipitation'. Temperatures should be in degrees Celsius and
        precipitation values in mm/day. Equispaced temperature and (where applicable)
        precipitation values should be provided, and nearest neighbor interpolation is
        used to calculate suitability values away from grid points (this is for
        performance reasons). Suitability values can be either binary (0 or 1) or
        continuous. Suitability is assumed to take the nearest endpoint value for
        temperature and/or precipitation values outside the provided range(s). May also
        have an additional dimension named 'sample' indexing equally likely possible
        suitability tables, or a dimension 'suitability_quantile' indexing quantiles of
        the suitability values. Default is ``None``. Only one of ``temperature_range``
        and ``suitability_table`` should be provided.
    suitability_var_name : str, optional
        The name of the suitability variable. Should not be provided if
        ``suitability_table`` is provided (in this case, the name of the single
        data variable in the suitability table will be used instead). If
        ``suitability_table`` is not provided, the name will default to 'suitability'.
    suitability_var_long_name : str, optional
        The long name of the suitability variable, used to label axes in plots. If not
        provided and if ``suitability_table`` is provided, the long name will be taken
        from the suitability table (either via the 'long_name' attribute of the
        suitability variable, if it exists, or otherwise by capitalizing the suitability
        variable name). If ``suitability_table`` is not provided, the long name will
        default to 'Suitability'.
    """

    def __init__(
        self,
        temperature_range: tuple[float, float] | None = None,
        suitability_table: xr.Dataset | None = None,
        suitability_var_name: str | None = None,
        suitability_var_long_name: str | None = None,
    ) -> None:
        super().__init__()
        if suitability_table is not None:
            if temperature_range is not None:
                raise ValueError(
                    "The temperature_range argument should not be provided if the "
                    "suitability_table argument is provided."
                )
            if len(suitability_table.data_vars) != 1:
                raise ValueError(
                    "The suitability table should only have a single data variable."
                )
            if suitability_var_name is not None:
                raise ValueError(
                    "The suitability_var_name argument should not be provided if the "
                    "suitability_table argument is provided (the name of the single "
                    "data variable in the suitability table will be used instead)."
                )
            suitability_var_name = str(list(suitability_table.data_vars)[0])
            suitability_var_long_name = suitability_var_long_name or suitability_table[
                suitability_var_name
            ].attrs.get(
                "long_name", suitability_var_name.capitalize().replace("_", " ")
            )
            suitability_table = suitability_table.assign(
                {
                    suitability_var_name: suitability_table[
                        suitability_var_name
                    ].assign_attrs(long_name=suitability_var_long_name)
                }
            )
        self.temperature_range = temperature_range
        self.suitability_table = suitability_table
        self._suitability_var_name = suitability_var_name or "suitability"
        self._suitability_var_long_name = suitability_var_long_name or "Suitability"

    @staticmethod
    def from_file(file: str | os.PathLike | BinaryIO) -> "SuitabilityModel":
        """
        Load a suitability model from a NetCDF or CSV file of its suitability table.

        Temperatures should be in degrees Celsius and precipitation values in mm/day,
        and both should be equally spaced (with at least two values).

        A NetCDF file should contain a table that could be passed as the
        ``suitability_table`` parameter of
        :class:`~climepi.epimod.SuitabilityModel`, such as one saved by
        :meth:`~climepi.epimod.SuitabilityModel.to_netcdf`.

        A CSV file should have a 'temperature' column, a 'precipitation' column if
        suitability also depends on precipitation, and one column of suitability values.
        The name of that column can be anything, and is used to name the suitability
        variable and label plots (names of climate data coordinates, such as 'model',
        have '_suitability' added). There should be one row for each temperature, or for
        each combination of temperature and precipitation, in any order.

        Parameters
        ----------
        file : str, os.PathLike or binary file-like object
            Path of the file, or the file opened in binary mode. The file is read into
            memory.

        Returns
        -------
        SuitabilityModel
            The suitability model.
        """
        if isinstance(file, (str, os.PathLike)):
            data = Path(file).read_bytes()
        else:
            data = file.read()
        if data.startswith(_NETCDF_SIGNATURES):
            with xr.open_dataset(io.BytesIO(data)) as ds:
                suitability_table = ds.load()
        else:
            suitability_table = _read_csv_table(data)
        suitability_table = suitability_table.rename(
            {
                name: f"{name}_suitability"
                for name in suitability_table.data_vars
                if name in _CLIMATE_COORDS
            }
        )
        _grid_step(suitability_table, "temperature")
        if "precipitation" in suitability_table.dims:
            _grid_step(suitability_table, "precipitation")
        return SuitabilityModel(suitability_table=suitability_table)

    def to_netcdf(self, path: str | os.PathLike, **kwargs: Any) -> None:
        """
        Save the suitability table to a NetCDF file.

        The model can be loaded again using
        :meth:`~climepi.epimod.SuitabilityModel.from_file`. Only available for models
        defined by a suitability table.

        Parameters
        ----------
        path : str or os.PathLike
            Path of the file to save.
        **kwargs : dict, optional
            Additional keyword arguments to pass to :meth:`xarray.Dataset.to_netcdf`.
        """
        if self.suitability_table is None:
            raise ValueError(
                "The to_netcdf() method is only available for suitability table-based "
                "models."
            )
        self.suitability_table.to_netcdf(path, **kwargs)

    def run(
        self,
        ds_clim: xr.Dataset,
        return_yearly_portion_suitable: bool = False,
        suitability_threshold: float = 0,
        *,
        drop_incomplete: bool = False,
    ) -> xr.Dataset:
        """
        Run the epidemiological model on a given climate dataset.

        Extends the parent method to include the option to return the number of
        days/months suitable each year (depending on the resolution of the climate
        data), rather than the full suitability dataset.

        Parameters
        ----------
        ds_clim : xarray.Dataset
            The input climate dataset.
        return_yearly_portion_suitable : bool, optional
            Whether to return the number of days/months suitable each year (depending on
            the resolution of the climate data), rather than the full suitability
            dataset. Default is ``False``.
        suitability_threshold : float, optional
            The minimum suitability threshold for a day/month to be considered suitable.
            Only used if ``return_yearly_portion_suitable`` is ``True``. Default is 0.
        drop_incomplete : bool, optional
            Whether to leave out years that the time bounds of the climate data do not
            fully cover (see
            :meth:`~xarray.Dataset.climepi.yearly_portion_suitable`). Only used if
            ``return_yearly_portion_suitable`` is ``True``. Default is ``False``.

        Returns
        -------
        xarray.Dataset
            The output epidemiological dataset.
        """
        suitability_var_name = self._suitability_var_name
        if self.suitability_table is None:
            da_suitability = self._run_main_temp_range(ds_clim)
        elif "precipitation" not in self.suitability_table.dims:
            da_suitability = self._run_main_temp_table(ds_clim)
        else:
            da_suitability = self._run_main_temp_precip_table(ds_clim)
        ds_epi = xr.Dataset(attrs=ds_clim.attrs)
        ds_epi[suitability_var_name] = da_suitability
        # Set the attributes afresh, as comparing temperatures with a range can keep
        # the temperature's attributes (e.g. its units).
        table_attrs = (
            self.suitability_table[suitability_var_name].attrs
            if self.suitability_table is not None
            else {}
        )
        ds_epi[suitability_var_name].attrs = {
            "long_name": self._suitability_var_long_name,
            **table_attrs,
        }
        ds_epi = add_bnds_from_other(ds_epi, ds_clim)
        if return_yearly_portion_suitable:
            ds_epi = ds_epi.climepi.yearly_portion_suitable(
                suitability_threshold=suitability_threshold,
                drop_incomplete=drop_incomplete,
            )
        return ds_epi

    def plot_suitability(
        self, *, suitability_threshold: float | None = None, **kwargs: Any
    ) -> param.Parameterized:
        """
        Plot suitability against temperature and (if relevant) precipitation.

        Parameters
        ----------
        suitability_threshold : float, optional
            Suitability threshold to mark with a dashed line. Ignored if suitability
            depends on precipitation as well as temperature. Default is ``None`` (no
            line).
        **kwargs: dict, optional
            Additional keyword arguments to pass to the plotting function
            (:meth:`hvplot.hvPlot.line()` for temperature-only suitability, or
            :meth:`hvplot.hvPlot.image()` for temperature- and
            precipitation-dependent suitability).

        Returns
        -------
        :mod:`holoviews` object
            The suitability plot.
        """
        import holoviews as hv
        import hvplot.xarray  # noqa (registers DataArray.hvplot accessor)

        suitability_table = self.suitability_table
        suitability_var_name = self._suitability_var_name
        if suitability_table is None:
            temperature_range = self.temperature_range
            assert temperature_range is not None
            temperature_vals = np.linspace(0, 1.25 * temperature_range[1], 1000)
            suitability_vals = (
                (temperature_vals >= temperature_range[0])
                & (temperature_vals <= temperature_range[1])
            ).astype(int)
            suitability_table = xr.Dataset(
                {
                    "temperature": temperature_vals,
                    suitability_var_name: (["temperature"], suitability_vals),
                },
            )
            suitability_table[suitability_var_name].attrs = {
                "long_name": self._suitability_var_long_name
            }
            suitability_table["temperature"].attrs = {
                "long_name": "Temperature",
                "units": "°C",
            }
        if suitability_table[suitability_var_name].dtype == bool:
            suitability_table = suitability_table.astype(int)
        if "precipitation" not in suitability_table.dims:
            kwargs_hvplot = {"x": "temperature", **kwargs}
            plot = suitability_table[suitability_var_name].hvplot.line(**kwargs_hvplot)
            if suitability_threshold is None:
                return plot
            return plot * hv.HLine(suitability_threshold).opts(
                color="gray", line_dash="dashed"
            )
        kwargs_hvplot = {
            "x": "temperature",
            "y": "precipitation",
            **kwargs,
        }
        return suitability_table[suitability_var_name].hvplot.image(**kwargs_hvplot)

    def get_max_suitability(self) -> float:
        """
        Return the maximum suitability value.

        Parameters
        ----------
        None

        Returns
        -------
        float
            The maximum suitability value.
        """
        if self.suitability_table is None:
            return 1
        return self.suitability_table[self._suitability_var_name].max().item()

    def _run_main_temp_range(self, ds_clim: xr.Dataset) -> xr.DataArray:
        # Run the main logic of a suitability model defined by a temperature range.
        temperature = ds_clim["temperature"]
        temperature_range = self.temperature_range
        assert temperature_range is not None
        da_suitability = (temperature >= temperature_range[0]) & (
            temperature <= temperature_range[1]
        )
        return da_suitability

    def _run_main_temp_table(self, ds_clim: xr.Dataset) -> xr.DataArray:
        # Run the main logic of a suitability model defined by a temperature suitability
        # table.
        temperature = ds_clim["temperature"]
        suitability_var_name = self._suitability_var_name
        assert self.suitability_table is not None
        da_suitability_table = self.suitability_table[suitability_var_name].transpose(
            "temperature", ...
        )
        table_suitability_vals = da_suitability_table.values
        table_temp_vals = da_suitability_table["temperature"].values.astype(float)
        table_temp_delta = _grid_step(self.suitability_table, "temperature")

        temp_inds = (temperature - table_temp_vals[0]) / table_temp_delta
        temp_inds = temp_inds.round(0).astype(int).clip(0, len(table_temp_vals) - 1)

        def suitability_func(temp_inds_curr: np.ndarray) -> np.ndarray:
            suitability_curr = table_suitability_vals[temp_inds_curr, ...]
            return suitability_curr

        output_core_dims = [list(da_suitability_table.dims)[1:]]
        output_sizes = {
            dim: size
            for dim, size in da_suitability_table.sizes.items()
            if dim != "temperature"
        }

        da_suitability = xr.apply_ufunc(
            suitability_func,
            temp_inds,
            dask="parallelized",
            output_core_dims=output_core_dims,
            dask_gufunc_kwargs={
                "output_sizes": output_sizes,
            },
        )

        if output_sizes:
            da_suitability = da_suitability.assign_coords(
                {dim: da_suitability_table[dim] for dim in output_sizes.keys()}
            )

        return da_suitability

    def _run_main_temp_precip_table(self, ds_clim: xr.Dataset) -> xr.DataArray:
        # Run the main logic of a suitability model defined by a temperature and
        # precipitation suitability table.
        temperature = ds_clim["temperature"]
        precipitation = ds_clim["precipitation"]
        suitability_var_name = self._suitability_var_name
        assert self.suitability_table is not None
        da_suitability_table = self.suitability_table[suitability_var_name].transpose(
            "temperature", "precipitation", ...
        )
        table_suitability_vals = da_suitability_table.values
        table_temp_vals = da_suitability_table["temperature"].values.astype(float)
        table_temp_delta = _grid_step(self.suitability_table, "temperature")
        table_precip_vals = da_suitability_table["precipitation"].values.astype(float)
        table_precip_delta = _grid_step(self.suitability_table, "precipitation")

        temp_inds = (temperature - table_temp_vals[0]) / table_temp_delta
        temp_inds = temp_inds.round(0).astype(int).clip(0, len(table_temp_vals) - 1)
        precip_inds = (precipitation - table_precip_vals[0]) / table_precip_delta
        precip_inds = (
            precip_inds.round(0).astype(int).clip(0, len(table_precip_vals) - 1)
        )

        def suitability_func(
            temp_inds_curr: np.ndarray, precip_inds_curr: np.ndarray
        ) -> np.ndarray:
            suitability_curr = table_suitability_vals[
                temp_inds_curr, precip_inds_curr, ...
            ]
            return suitability_curr

        output_core_dims = [list(da_suitability_table.dims)[2:]]
        output_sizes = {
            dim: size
            for dim, size in da_suitability_table.sizes.items()
            if dim not in ["temperature", "precipitation"]
        }

        da_suitability = xr.apply_ufunc(
            suitability_func,
            temp_inds,
            precip_inds,
            dask="parallelized",
            output_core_dims=output_core_dims,
            dask_gufunc_kwargs={
                "output_sizes": output_sizes,
            },
        )

        if output_sizes:
            da_suitability = da_suitability.assign_coords(
                {dim: da_suitability_table[dim] for dim in output_sizes.keys()}
            )

        return da_suitability

    def reduce(
        self,
        suitability_threshold: float | None = None,
        stat: Literal["mean", "median", "quantile"] | None = None,
        quantile: ArrayLike | None = None,
        rescale: bool | Literal["mean", "median"] | None = False,
    ) -> "SuitabilityModel":
        """
        Get a summary suitability model.

        Applies a summary statistic over the equally likely suitability tables and/or
        calculates a binary suitability model based on a threshold value. If both a
        suitability threshold and a summary statistic are provided, the suitability
        threshold is applied first, and then the statistic.

        Parameters
        ----------
        suitability_threshold : float, optional
            The threshold value (strictly) above which climate conditions are considered
            suitable in a binary suitability model. If ``None``, a binary suitability
            a binary suitability model is not computed. Default is ``None``.
        stat : str, optional
            The summary statistic to compute. Can be 'mean', 'median', or 'quantile'.
            If ``None``, no summary statistic is computed. Default is ``None``.
        quantile : array-like of floats, optional
            The quantile(s) to compute if ``stat`` is 'quantile'. Default is ``None``.
        rescale : bool or str, optional
            If ``True``, the suitability values (after applying any summary statistics)
            are rescaled so that the maximum value is one. Can also be set to 'mean'
            or 'median' such that the mean/median suitability table has max value 1.
            Has no effect if ``suitability_threshold`` is specified. Default is
            ``False``.

        Returns
        -------
        SuitabilityModel
            The summary suitability model.
        """
        if self.suitability_table is None:
            raise ValueError(
                "The reduce() method is only available for suitability table-based "
                "models."
            )
        suitability_var_name = self._suitability_var_name
        suitability_var_long_name = self._suitability_var_long_name
        da_suitability = self.suitability_table[suitability_var_name]
        if suitability_threshold is not None:
            da_suitability = da_suitability > suitability_threshold
        if da_suitability.dtype == bool and stat in ["median", "quantile"]:
            binary_suitability = True
            da_suitability = da_suitability.astype(int)
        else:
            binary_suitability = False
        suitability_stat_dict: dict[str, xr.DataArray | None] = {
            "mean": None,
            "median": None,
            "quantile": None,
        }
        if stat == "mean" or rescale == "mean":
            suitability_stat_dict["mean"] = da_suitability.mean(dim="sample")
        if stat == "median" or rescale == "median":
            suitability_stat_dict["median"] = da_suitability.median(dim="sample")
        if stat == "quantile":
            if quantile is None:
                raise ValueError("quantile must be specified if stat is 'quantile'")
            suitability_stat_dict["quantile"] = da_suitability.quantile(
                q=quantile, dim="sample"
            ).rename({"quantile": "suitability_quantile"})
        if stat is not None:
            if stat not in ["mean", "median", "quantile"]:
                raise ValueError(
                    "stat must be one of 'mean', 'median', or 'quantile' if specified."
                )
            da_stat = suitability_stat_dict.get(stat, None)
            assert da_stat is not None
            da_suitability = da_stat
        if binary_suitability:
            da_suitability = da_suitability.astype(bool)
        if rescale:
            if isinstance(rescale, str):
                if rescale not in ["mean", "median"]:
                    raise ValueError(
                        "rescale must be one of 'mean' or 'median' if a string is "
                        "provided."
                    )
                da_scale_by = suitability_stat_dict.get(rescale, None)
                assert da_scale_by is not None
                da_suitability = da_suitability / da_scale_by.max()
            else:
                da_suitability = da_suitability / da_suitability.max()
        if suitability_threshold is not None or rescale:
            # The values are no longer in the units of the original suitability.
            da_suitability.attrs.pop("units", None)
        suitability_table_new = da_suitability.to_dataset(name=suitability_var_name)
        if (
            da_suitability.dtype == bool
            and len(suitability_table_new.dims) == 1
            and "temperature" in suitability_table_new.dims
        ):
            temperature = suitability_table_new.temperature
            suitable_temperatures = temperature.where(
                suitability_table_new[suitability_var_name], drop=True
            )
            first_suitable_table_temp = suitable_temperatures.item(0)
            last_suitable_table_temp = suitable_temperatures.item(-1)
            first_suitable_loc = temperature.get_index("temperature").get_loc(
                first_suitable_table_temp
            )
            last_suitable_loc = temperature.get_index("temperature").get_loc(
                last_suitable_table_temp
            )
            if (
                first_suitable_loc
                and first_suitable_loc > 0
                and last_suitable_loc < len(temperature) - 1
                and len(suitable_temperatures)
                == last_suitable_loc - first_suitable_loc + 1
            ):
                min_temp = (  # interpolates between first suitable temperature and the
                    # temperature just below it, consistent with nearest neighbor
                    # interpolation used in _run_main_temp_table
                    0.5
                    * (
                        temperature.item(first_suitable_loc - 1)
                        + first_suitable_table_temp
                    )
                )
                max_temp = 0.5 * (
                    last_suitable_table_temp + temperature.item(last_suitable_loc + 1)
                )
                return SuitabilityModel(
                    temperature_range=(min_temp, max_temp),
                    suitability_var_name=suitability_var_name,
                    suitability_var_long_name=suitability_var_long_name,
                )
        return SuitabilityModel(
            suitability_table=suitability_table_new,
            suitability_var_long_name=suitability_var_long_name,
        )


def _read_csv_table(data: bytes) -> xr.Dataset:
    # Read a suitability table from the contents of a CSV file.
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Excel's default on Windows, which matters for column names such as "Rate (°)".
        text = data.decode("cp1252", errors="replace")
    try:
        frame = pd.read_csv(io.StringIO(text))
    except ValueError as exc:
        raise ValueError("The file is not a readable NetCDF or CSV file.") from exc
    if len(frame) and not isinstance(frame.index, pd.RangeIndex):
        # pandas has taken the first value in each row as its label.
        raise ValueError(
            "The rows of the CSV file have more values than there are column names. "
            "Decimals must be written with a point, not a comma."
        )
    # Skip empty rows, which spreadsheet programs may write as commas only.
    frame = frame.dropna(how="all").infer_objects()
    frame.columns = [
        name.lower() if name.lower() in _TABLE_COORD_ATTRS else name
        for name in frame.columns.str.strip()
    ]
    dims = [dim for dim in _TABLE_COORD_ATTRS if dim in frame]
    if "temperature" not in dims or len(frame.columns.difference(dims)) != 1:
        raise ValueError(
            "The CSV file must have a temperature column, optionally a precipitation "
            "column, and one column of suitability values."
        )
    if frame.isin([np.nan, np.inf, -np.inf]).any(axis=None) or not all(
        pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes
    ):
        raise ValueError(
            "All values in the CSV file must be finite numbers, with none empty."
        )
    if frame.duplicated(dims).any():
        raise ValueError(
            f"The CSV file must have only one row for each {' and '.join(dims)}."
        )
    if len(frame) != math.prod(frame[dims].nunique()):
        raise ValueError(
            "The CSV file must have a row for every combination of its temperature and "
            "precipitation values."
        )
    # NetCDF variables cannot be named, e.g., "Rate (1/day)", so use that as a label.
    header = frame.columns.difference(dims)[0]
    name = re.sub(r"\W+", "_", header).strip("_") or "suitability"
    frame = frame.rename(columns={header: name})
    table = frame.set_index(dims).sort_index().to_xarray()
    if name != header:
        table[name].attrs["long_name"] = header
    for dim in dims:
        table[dim].attrs = dict(_TABLE_COORD_ATTRS[dim])
    return table


def _grid_step(suitability_table: xr.Dataset, dim: str) -> float:
    # Get the step between a suitability table's temperature or precipitation values,
    # after checking that they are equally spaced.
    if dim not in suitability_table.indexes:
        raise ValueError(f"The suitability table must have {dim} values.")
    # Differences between unsigned integers could not be negative.
    values = suitability_table[dim].values.astype(float)
    steps = np.diff(values)
    if (
        not steps.size
        or not np.isfinite(values).all()
        or steps[0] == 0
        or not np.all(np.isclose(steps, steps[0], rtol=1e-3, atol=0))
    ):
        raise ValueError(
            "The suitability table must be defined on a regular grid of at least two "
            f"{dim} values."
        )
    return steps[0]
