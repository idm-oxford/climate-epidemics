import copy
import functools
import itertools
import os
import pathlib
import shutil
import tempfile
import time
import warnings
from collections.abc import Callable
from typing import Any, Literal, NamedTuple
from uuid import uuid4

import dask
import numpy as np
import pooch
import pydantic
import xarray as xr
from typing_extensions import TypedDict

from climepi.climdata._utils import (
    _compute_with_progress,
    _ConsoleProgress,
    _drop_string_width_encodings,
    _fetch_with_progress,
    _file_name_part,
)

# Cache directory for formatted data.
CACHE_DIR = pooch.os_cache("climepi")


class Subset(TypedDict):
    """Dictionary defining subsetting options for climate data retrieval."""

    years: list[int]
    scenarios: list[str]
    models: list[str]
    realizations: list[int]
    locations: list[str] | None
    lons: list[float | None] | None
    lats: list[float | None] | None
    lon_range: tuple[float, float] | None
    lat_range: tuple[float, float] | None


class SubsetPartial(TypedDict, total=False):
    """Partial dictionary defining subsetting options for climate data retrieval."""

    years: list[int]
    scenarios: list[str]
    models: list[str]
    realizations: list[int]
    locations: list[str] | None
    lons: list[float | None] | None
    lats: list[float | None] | None
    lon_range: tuple[float, float] | None
    lat_range: tuple[float, float] | None


class RetrievalSize(NamedTuple):
    """
    Estimated size of a retrieval of climate data.

    Attributes
    ----------
    download : int or None
        Size in bytes of the data to download, or None if it is unknown. Data in the
        cloud (LENS2, ARISE-SAI and ERA5) are measured uncompressed and without the
        rest of the stored chunks that they are read from.
    saved : int or None
        Size in bytes of the formatted data, without the few tens of kB that each file
        adds, or None if it is unknown before downloading the data (GLENS and ISIMIP).
    """

    download: int | None
    saved: int | None


class ClimateDataRequest:
    """
    Request for a subset of climate data from a data source.

    Create a request with :func:`climepi.climdata.get_climate_data_request`, which
    chooses the class for the data source. The `get_data` method opens the data, first
    finding, downloading and formatting them if they are not already saved, and the
    other methods do so in separate steps. The data are found on the server at most once
    per request.

    The attributes describe the data available from a source, and can be used without
    making a request, through the classes in ``climepi.climdata.DATA_SOURCES``.

    The class for each data source within climepi is a subclass, which defines these
    attributes and overrides and/or extends the private methods as necessary. These
    methods may change, so defining subclasses in other code is not supported.

    Parameters
    ----------
    frequency : str, optional
        Frequency of the data to retrieve. Should be one of 'daily', 'monthly' or
        'yearly' (default is 'monthly').
    subset: dict, optional
        Dictionary of data subsetting options. The following keys/values are available:
            years : list of int, optional
                Years for which to retrieve data within the available data range. If
                not provided, all years are retrieved.
            scenarios : list of str, optional
                Scenarios for which to retrieve data. If not provided, all available
                scenarios are retrieved.
            models : list of str, optional
                Models for which to retrieve data. If not provided, all available models
                are retrieved.
            realizations : list of int, optional
                Realizations for which to retrieve data (indexed from 0). If not
                provided, all available realizations are retrieved.
            locations : list of str, optional
                Name of one or more locations for which to retrieve data. If provided,
                and the 'lons' and 'lats' parameters are not provided, OpenStreetMap
                data (https://openstreetmap.org/copyright) is used to query
                corresponding longitude and latitudes, and data for the nearest grid
                point to each location are retrieved. Provide 'lons' and 'lats' for
                large numbers of locations, as OpenStreetMap's usage policy
                (https://operations.osmfoundation.org/policies/nominatim/) does not
                allow looking them all up by name. If 'lons' and 'lats' are also
                provided, these are used to retrieve the data (the locations parameter
                is still used as a dimension coordinate in the output dataset). If not
                provided, the 'lon_range' and 'lat_range' parameters are used instead.
            lons: list of float, optional
                Longitude(s) for which to retrieve data. If provided, both 'locations'
                and 'lats' should also be provided, and must be lists of the same
                length.
            lats: list of float, optional
                Latitude(s) for which to retrieve data. If provided, both 'locations'
                and 'lons' should also be provided, and must be lists of the same
                length.
            lon_range : tuple of two floats, optional
                Longitude range for which to retrieve data. Should comprise two values
                giving the western and eastern bounds. For example, (170, -170)
                selects a range crossing the antimeridian. Ignored if 'locations' is
                provided. If not provided, and 'locations' is also not provided, all
                longitudes are retrieved.
            lat_range : tuple of two floats, optional
                Latitude range for which to retrieve data. Should comprise two values
                giving the minimum and maximum latitudes. Ignored if 'locations' is
                provided. If not provided, and 'locations' is also not provided, all
                latitudes are retrieved.
    save_dir : str or pathlib.Path, optional
        Directory to which downloaded data are saved to and accessed from. If not
        provided, a directory within the OS cache directory is used.
    api_token : str, optional
        API token for accessing the data. Only required for some data sources.
    progress : callable, optional
        Function called during a retrieval with a short message naming the current
        step (e.g. "Downloading file 1 of 4...") and, for steps with measurable
        progress, the fraction of the step completed (between 0 and 1, otherwise
        None). It is called whenever the step changes and repeatedly during long steps.
        An exception raised by the function stops the retrieval (removing temporary
        files) and is passed on to the caller of the method. If not provided, each
        step is printed, with a progress bar for steps with measurable progress.

    Attributes
    ----------
    data_source: str
        Name of the data source (e.g. 'lens2', 'isimip').
    remote_open_possible: bool
        Whether it is possible to lazily open the remote data as an xarray dataset (i.e.
        without first downloading the data), e.g. if the data are stored in a
        cloud-based file system.
    available_years: list or array-like of int
        Available years for which data can be retrieved.
    available_scenarios: list or array-like of str
        Available scenarios for which data can be retrieved.
    optional_scenarios: list or array-like of str
        Additional scenarios that can be requested but are not retrieved by default.
    available_models: list or array-like of str
        Available models for which data can be retrieved.
    available_realizations: list or array-like of int
        Available realizations for which data can be retrieved (labeled as integers
        from 0).
    lon_res: float
        Longitude resolution of the data (degrees).
    lat_res: float
        Latitude resolution of the data (degrees).
    """

    data_source: str = ""
    available_years: list[int] = []
    available_scenarios: list[str] = []
    optional_scenarios: list[str] = []
    available_models: list[str] = []
    available_realizations: list[int] = []
    lon_res: float | None = None
    lat_res: float | None = None
    remote_open_possible = False
    # Whether to call _subset_remote_data before downloading the data, and the western
    # edge of the data's native longitude range (0 for 0 to 360, -180 for -180 to 180).
    _subset_before_download = True
    _longitude_origin = 0

    @classmethod
    def year_limits(
        cls, scenarios: list[str], realizations: list[int]
    ) -> tuple[int, int]:
        """
        Get the first and last years available for every selected run.

        Parameters
        ----------
        scenarios : list of str
            Selected scenarios.
        realizations : list of int
            Selected realizations.

        Returns
        -------
        tuple of int
            First and last available years (inclusive). The first year is later than
            the last if the selected runs share no years.
        """
        return min(cls.available_years), max(cls.available_years)

    def __init__(
        self,
        frequency: Literal["daily", "monthly", "yearly"] = "monthly",
        subset: SubsetPartial | None = None,
        save_dir: str | os.PathLike | None = None,
        api_token: str | None = None,
        *,
        progress: Callable[[str, float | None], None] | None = None,
    ) -> None:
        self._frequency = frequency
        subset_full: Subset = {
            "years": self.available_years.copy(),
            "scenarios": self.available_scenarios.copy(),
            "models": self.available_models.copy(),
            "realizations": self.available_realizations.copy(),
            "locations": None,
            "lons": None,
            "lats": None,
            "lon_range": None,
            "lat_range": None,
        }
        if subset is not None:
            unknown_keys = [key for key in subset if key not in subset_full]
            if unknown_keys:
                raise ValueError(
                    f"Unknown keys in subset: {unknown_keys}. The available keys are "
                    f"{list(subset_full)}."
                )
            # Copy the subset, as changing it later must not change this request.
            subset_full.update(copy.deepcopy(subset))
        pydantic.TypeAdapter(Subset).validate_python(subset_full)
        self._subset = subset_full
        self._ds: xr.Dataset | None = None
        # The steps of a retrieval already done, which are not repeated: finding the
        # data (and also subsetting and processing data that are opened remotely,
        # leaving them in the _ds attribute), subsetting data to download, and getting
        # sizes.
        self._found = False
        self._remote_size: int | None = None
        self._subsetted = False
        self._size: RetrievalSize | None = None
        self._temp_save_dir: pathlib.Path | None = None
        self._temp_file_names: list[str] | None = None
        self._ds_temp: xr.Dataset | None = None
        if save_dir is None:
            save_dir = CACHE_DIR
        self._save_dir = pathlib.Path(save_dir)
        self._file_name_da: xr.DataArray | None = None
        self._file_names: list[str] | None = None
        self._api_token = api_token
        self._progress = progress if progress is not None else _ConsoleProgress()

    @property
    def file_name_da(self) -> xr.DataArray:
        """
        Get an xarray DataArray defining file names for saving and retrieving the data.

        Defines an xarray DataArray mapping each scenario/model/realization combination
        to a file name for saving and retrieving the corresponding data (without the
        directory path). The file names are determined based on the provided data
        subsetting options.
        """
        if self._file_name_da is None:
            years = self._subset["years"]
            scenarios = self._subset["scenarios"]
            models = self._subset["models"]
            realizations = self._subset["realizations"]
            locations = self._subset["locations"]
            lon_range = self._subset["lon_range"]
            lat_range = self._subset["lat_range"]
            base_name_str_list = [self.data_source, self._frequency]
            if len(years) == 1:
                base_name_str_list.append(f"{years[0]}")
            elif all(np.diff(years) == 1):
                base_name_str_list.extend([f"{years[0]}", "to", f"{years[-1]}"])
            elif len(years) <= 10:
                base_name_str_list.extend([f"{year}" for year in years])
            elif all(np.diff(np.diff(years)) == 0):
                base_name_str_list.extend(
                    [f"{years[0]}", "by", f"{np.diff(years)[0]}", "to", f"{years[-1]}"]
                )
            else:
                base_name_str_list.extend([f"{year}" for year in years])
                warnings.warn(
                    "Requesting a large number of non-uniform years may lead to "
                    "invalid long file names. Consider separating the request into "
                    "smaller chunks.",
                    stacklevel=2,
                )
            if locations is None:
                location_str_list = []
                if lon_range is not None:
                    location_str_list.append(
                        f"lon_{lon_range[0]}_to_{lon_range[1]}".replace(
                            ".", "_"
                        ).replace("-", "m")
                    )
                if lat_range is not None:
                    location_str_list.append(
                        f"lat_{lat_range[0]}_to_{lat_range[1]}".replace(
                            ".", "_"
                        ).replace("-", "m")
                    )
                if lon_range is None and lat_range is None:
                    location_str_list.append("all")
                location_str = "_".join(location_str_list)
                locations = [location_str]
            file_name_da = xr.DataArray(
                data=np.empty(
                    (len(locations), len(scenarios), len(models), len(realizations)),
                    dtype=object,
                ),
                dims=["location", "scenario", "model", "realization"],
                coords={
                    "location": locations,
                    "scenario": scenarios,
                    "model": models,
                    "realization": realizations,
                },
            )
            assert isinstance(locations, list)
            for location, scenario, model, realization in itertools.product(
                locations, scenarios, models, realizations
            ):
                name_str_list = base_name_str_list + [
                    _file_name_part(location),
                    scenario,
                    model,
                    f"{realization}.nc",
                ]
                name_str = "_".join(name_str_list)
                file_name_da.loc[
                    {
                        "location": location,
                        "scenario": scenario,
                        "model": model,
                        "realization": realization,
                    }
                ] = name_str
            self._file_name_da = file_name_da
        return self._file_name_da

    @property
    def file_names(self) -> list[str]:
        """
        Get a list of file names for saving and retrieving the data.

        See the `file_name_da` attribute for details on how file names are determined.
        """
        if self._file_names is None:
            file_name_da = self.file_name_da
            self._file_names = file_name_da.values.flatten().tolist()
        return self._file_names

    @property
    def paths(self) -> list[pathlib.Path]:
        """
        Get a list of paths of the files that the data are saved to and opened from.

        These are the `file_names` in the `save_dir` directory.
        """
        return [self._save_dir / file_name for file_name in self.file_names]

    def get_data(
        self, download: bool = True, force_remake: bool = False, **kwargs: Any
    ) -> xr.Dataset:
        """
        Retrieve the data.

        First tries to open the data locally from the provided 'save_dir' directory.
        If not found locally, the remote data are located, subsetted, and processed.
        When downloading, the processed data are saved to the 'save_dir' directory (data
        that cannot be opened remotely are first downloaded to temporary files).

        Parameters
        ----------
        download : bool, optional
            Whether to download the data to the 'save_dir' directory if not found
            locally (default is True). If False and the data are not found locally,
            the remotely held data are only lazily opened and processed (provided this
            is possible).
        force_remake : bool, optional
            Whether to force re-download and re-formatting of the data even if the data
            exist locally (default is False). Can only be used if 'download' is True.
        **kwargs
            Additional keyword arguments to pass to the xarray.open_mfdataset function
            when opening downloaded data files.

        Returns
        -------
        xarray.Dataset
            Processed data (lazily opened from either local or remote files)
        """
        if not download and force_remake:
            raise ValueError("Cannot force remake if download is False.")
        if not force_remake:
            try:
                return self.open(**kwargs)
            except FileNotFoundError:
                pass
        if not download:
            return self.open_remote()
        self._save(replace=force_remake)
        return self.open(**kwargs)

    def open_remote(self) -> xr.Dataset:
        """
        Lazily open the processed data without downloading them.

        Only possible if the `remote_open_possible` attribute is True (for LENS2,
        ARISE-SAI and ERA5 data).

        Returns
        -------
        xarray.Dataset
            Processed data (lazily opened from the remote files). Changing this dataset
            does not change the data that are saved.

        Raises
        ------
        ValueError
            If the data cannot be opened remotely.
        """
        if not self.remote_open_possible:
            raise ValueError(
                "It is not possible to lazily load the remote data. Download the data "
                "instead (with download=True in get_climate_data, or the save method "
                "of a request)."
            )
        try:
            self._open_remote_data()
        finally:
            self._end_progress()
        assert self._ds is not None
        # The copy closes any remote files that the original would.
        return self._ds.copy(deep=True)

    def estimate_size(self) -> RetrievalSize:
        """
        Estimate the size of the data to download, and of the data once saved.

        The data are found on the server, but not downloaded (nor subsetted by the
        ISIMIP server). A later retrieval does not find them again.

        Returns
        -------
        RetrievalSize
            Estimated sizes in bytes (named tuple with items `download` and `saved`,
            which are None if unknown).
        """
        if self._size is None:
            try:
                self._size = self._get_size()
            finally:
                self._end_progress()
        return self._size

    def save(self) -> None:
        """
        Retrieve the data and save them to the `save_dir` directory.

        Any of the files already saved are replaced (see `get_data` to only retrieve
        data that are not saved yet).
        """
        self._save(replace=True)

    def open(self, **kwargs: Any) -> xr.Dataset:
        """
        Lazily open the data from the files saved in the `save_dir` directory.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments to pass to the xarray.open_mfdataset function.

        Returns
        -------
        xarray.Dataset
            Processed data (lazily opened from the saved files).

        Raises
        ------
        FileNotFoundError
            If any of the files is missing.
        """
        # Check for missing files without opening any, since HDF5 prints an error trace
        # when asked to open a missing file.
        paths = self.paths
        missing = [path.name for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Formatted data files not found in '{self._save_dir}': "
                f"{', '.join(missing)}"
            )
        locations = self._subset["locations"]
        scenarios = self._subset["scenarios"]
        models = self._subset["models"]
        realizations = self._subset["realizations"]
        ds = xr.open_mfdataset(
            paths,
            **{
                "data_vars": "minimal",
                "chunks": {},
                "coords": "minimal",  # will become xarray default
                "compat": "override",  # will become xarray default
                **kwargs,
            },
        )
        _drop_string_width_encodings(ds)
        if "time_bnds" in ds:
            # Load time bounds to avoid errors saving to file (since no encoding set)
            ds.time_bnds.load()
        # Ensure that the dataset is ordered as provided in the subsetting options
        ds = ds.sel(
            realization=realizations,
            scenario=scenarios,
            model=models,
        )
        if locations is not None:
            ds = ds.sel(location=locations)
        return ds

    def _get_size(self) -> RetrievalSize:
        # Find the data, and get the size of the data to download and save.
        if self.remote_open_possible:
            self._open_remote_data()
            assert self._ds is not None
            return RetrievalSize(self._remote_size, self._ds.nbytes)
        self._find_downloads()
        return RetrievalSize(self._get_download_size(), None)

    def _open_remote_data(self) -> None:
        # Lazily open, subset and process the remote data, if this has not already been
        # done, and store the processed dataset in the _ds attribute.
        if not self._found:
            self._report_progress("Finding data on the server...")
            self._find_remote_data()
            self._report_progress("Subsetting data...")
            self._subset_remote_data()
            self._remote_size = self._get_download_size()
            self._report_progress("Processing data...")
            self._process_data()
            self._found = True

    def _find_downloads(self) -> None:
        # Find the data to download, if this has not already been done.
        if not self._found:
            self._report_progress("Finding data on the server...")
            self._find_remote_data()
            self._found = True

    def _save(self, replace: bool) -> None:
        # Retrieve and save the data (see _retrieve), and end the progress shown in the
        # console.
        final_message = None
        try:
            self._retrieve(replace)
            final_message = f"Formatted data saved to '{self._save_dir}'."
        finally:
            self._end_progress(final_message)

    def _retrieve(self, replace: bool) -> None:
        # Retrieve, process and save the data. Unless replace is True, do nothing if
        # every file is already saved. Data opened remotely are saved straight to the
        # 'save_dir' directory, which is when they are downloaded. Other data are first
        # downloaded to a temporary directory.
        if not replace and all(path.exists() for path in self.paths):
            return
        if self.remote_open_possible:
            self._open_remote_data()
            self._save_processed_data()
            return
        self._find_downloads()
        if self._subset_before_download and not self._subsetted:
            self._report_progress("Subsetting data...")
            self._subset_remote_data()
            self._subsetted = True
        self._temp_save_dir = pathlib.Path(tempfile.mkdtemp(suffix="_climepi"))
        try:
            self._download_remote_data()
            self._report_progress("Processing data...")
            self._open_temp_data()
            self._process_data()
            self._save_processed_data()
        finally:
            self._delete_temporary()

    def _report_progress(self, message: str, fraction: float | None = None) -> None:
        # Report the current step of a retrieval (a short message, usually ending in
        # "...") and, for steps with measurable progress, the fraction of the step
        # completed (0 to 1) to the progress callback, which shows them in the console
        # by default. An exception raised by the callback stops the retrieval.
        self._progress(message, fraction)

    def _end_progress(self, message: str | None = None) -> None:
        # Close the progress bar shown in the console (if progress is shown there) at
        # the end of a retrieval, and print a final message if one is given.
        if isinstance(self._progress, _ConsoleProgress):
            self._progress.close(message)

    def _wait(self, seconds: float, message: str) -> None:
        # Wait for the given time, reporting the given step every second so that the
        # progress callback can stop the retrieval while it waits.
        end = time.monotonic() + seconds
        while True:
            self._report_progress(message)
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 1))

    def _find_remote_data(self) -> None:
        # Method for finding the data on the remote server to be implemented in
        # subclasses. The expected behavior depends on the data source.
        raise NotImplementedError

    def _subset_remote_data(self) -> None:
        # Method for subsetting the remotely held data to be implemented in subclasses.
        # The expected behavior depends on the data source.
        raise NotImplementedError

    def _get_download_size(self) -> int | None:
        # Method for getting the size in bytes of the data to download, or None if it is
        # unknown. Gives the size of the remotely opened and subsetted dataset. Should
        # be overridden in subclasses for data that cannot be opened remotely, for which
        # it is called once the data have been found.
        assert self._ds is not None
        return self._ds.nbytes

    def _download_remote_data(self) -> None:
        # Method for downloading the remotely held data, to be implemented in subclasses
        # for data that cannot be opened remotely.
        # Should download the data to temporary netCDF file(s), reporting progress, and
        # store the file name(s) in the _temp_file_names attribute.
        raise NotImplementedError

    def _download_file(
        self,
        url: str,
        known_hash: str | None = None,
        *,
        number: int = 1,
        count: int = 1,
    ) -> pathlib.Path:
        # Download a file (number `number` of `count` files to download) to this
        # request's temporary directory, reporting the fraction downloaded.
        assert self._temp_save_dir is not None
        base_url, file_name = url.rsplit("/", maxsplit=1)
        downloader = pooch.create(
            base_url=base_url,
            path=self._temp_save_dir,
            registry={file_name: known_hash},
            retry_if_failed=5,
        )
        message = f"Downloading file {number} of {count}..."
        self._report_progress(message)
        return pathlib.Path(
            _fetch_with_progress(
                downloader,
                file_name,
                functools.partial(self._report_progress, message),
            )
        )

    def _open_temp_data(self, **kwargs: Any) -> None:
        # Open the downloaded data from the temporary file(s), and store the dataset in
        # both the _ds attribute and the _ds_temp attribute (the latter is used for
        # closing the temporary file(s) before they are deleted). The 'kwargs' argument
        # is included to allow for different options to be passed to
        # xarray.open_mfdataset by subclasses which extend this method.
        temp_save_dir = self._temp_save_dir
        assert temp_save_dir is not None
        temp_file_names = self._temp_file_names
        assert temp_file_names is not None
        temp_file_paths = [
            temp_save_dir / temp_file_name for temp_file_name in temp_file_names
        ]
        self._ds_temp = xr.open_mfdataset(
            temp_file_paths,
            **{
                "data_vars": "minimal",
                "chunks": {
                    "realization": 1,
                    "model": 1,
                    "scenario": 1,
                    "location": 1,
                    "time": -1,
                },
                "coords": "minimal",  # will become xarray default
                "compat": "override",  # will become xarray default
                **kwargs,
            },
        )
        _drop_string_width_encodings(self._ds_temp)
        self._ds = self._ds_temp.copy()
        if "time_bnds" in self._ds:
            # Load time bounds to avoid errors saving to file (since no encoding set)
            self._ds.time_bnds.load()

    def _process_data(self) -> None:
        # Process the downloaded dataset, and store the processed dataset in the _ds
        # attribute. Processing common to all data sources is implemented here; this
        # method can be extended (or overridden) by subclasses to include data source-
        # specific processing.
        assert self._ds is not None
        ds_processed = self._make_lon_contiguous(self._ds.copy())
        # Add latitude and longitude bounds (use provided resolution if available, with
        # latitude bounds clipped at the poles, else use the xcdat `add_missing_bounds`
        # method to infer bounds from the coordinate values (which is not possible for
        # single-value coordinates).
        lon_res = self.lon_res
        lat_res = self.lat_res
        if "lon_bnds" not in ds_processed and lon_res is not None:
            ds_processed["lon_bnds"] = xr.concat(
                [ds_processed.lon - lon_res / 2, ds_processed.lon + lon_res / 2],
                dim="bnds",
                combine_attrs="drop",
            ).T
            ds_processed["lon"].attrs.update(bounds="lon_bnds")
        if "lat_bnds" not in ds_processed and lat_res is not None:
            ds_processed["lat_bnds"] = xr.concat(
                [ds_processed.lat - lat_res / 2, ds_processed.lat + lat_res / 2],
                dim="bnds",
                combine_attrs="drop",
            ).T.clip(-90, 90)
            ds_processed["lat"].attrs.update(bounds="lat_bnds")
        ds_processed = ds_processed.bounds.add_missing_bounds(axes=["X", "Y"])
        ds_processed["lon"].attrs.update(units="°E")
        ds_processed["lat"].attrs.update(units="°N")
        self._ds = ds_processed

    def _save_processed_data(self) -> None:
        # Save the data for each scenario/model/realization combination to a separate
        # file in the 'save_dir' directory.
        scenarios = self._subset["scenarios"]
        models = self._subset["models"]
        realizations = self._subset["realizations"]
        locations = self._subset["locations"]
        save_dir = self._save_dir
        file_name_da = self.file_name_da
        ds_all = self._ds
        assert ds_all is not None
        save_dir.mkdir(parents=True, exist_ok=True)
        loop_coord_names = ["scenario", "model", "realization"]
        loop_coord_vals: list[list[str] | list[int]] = [scenarios, models, realizations]
        datasets = []
        save_paths = []
        if locations is not None:
            loop_coord_names.append("location")
            loop_coord_vals.append(locations)
        for coord_comb in itertools.product(*loop_coord_vals):
            coord_dict = dict(zip(loop_coord_names, coord_comb, strict=True))
            ds_curr = ds_all.sel({k: [v] for k, v in coord_dict.items()})
            save_path_curr = (
                save_dir
                / file_name_da.sel(
                    coord_dict,
                ).values.flatten()[0]
            )
            datasets.append(ds_curr)
            save_paths.append(save_path_curr)
        message = "Saving formatted data..."
        self._report_progress(message)
        # Write to a hidden folder and move the files out of it once all are complete,
        # so that a stopped save never leaves a partial file that later retrievals would
        # open as complete data. Its name is unique to this save, so that saves of the
        # same data at the same time (e.g. by two app sessions) do not write to the same
        # file. Removing the folder also stops tasks still running on dask.distributed
        # workers from making a file again. Removal can fail on Windows while a file is
        # still open.
        partial_dir = save_dir / f".climepi-{uuid4().hex}.part"
        partial_dir.mkdir()
        try:
            partial_paths = [partial_dir / path.name for path in save_paths]
            # Unlike xarray.save_mfdataset, this does not leave the files open here,
            # which would lock them for dask.distributed workers in other processes.
            delayed_obj = dask.delayed(
                [
                    ds.to_netcdf(path, compute=False)
                    for ds, path in zip(datasets, partial_paths, strict=True)
                ]
            )
            _compute_with_progress(
                delayed_obj, functools.partial(self._report_progress, message)
            )
            for partial_path, save_path in zip(partial_paths, save_paths, strict=True):
                partial_path.replace(save_path)
        finally:
            shutil.rmtree(partial_dir, ignore_errors=True)

    def _delete_temporary(self) -> None:
        # Close and remove temporary files even when retrieval fails partway through.
        assert self._temp_save_dir is not None
        if self._ds_temp is not None:
            self._ds_temp.close()
        shutil.rmtree(self._temp_save_dir)
        self._ds_temp = None
        self._temp_save_dir = None
        self._temp_file_names = None

    def _get_lon_range(self) -> tuple[float, float]:
        # Express a longitude range in the data's native longitude convention.
        lon_range = self._subset["lon_range"]
        origin = self._longitude_origin
        if lon_range is None or abs(lon_range[1] - lon_range[0]) >= 360:
            return origin, origin + 360
        west, east = lon_range
        return (west - origin) % 360 + origin, (east - origin) % 360 + origin

    def _make_lon_contiguous(self, ds: xr.Dataset) -> xr.Dataset:
        # A longitude range crossing the edge of the native longitudes is selected in
        # two pieces (e.g. 0 to 1 and 357 to 360 for -3 to 1). Express its longitudes
        # from the requested western bound so that they increase across the range.
        lon_range = self._subset["lon_range"]
        if self._subset["locations"] is not None or lon_range is None:
            return ds
        west, east = self._get_lon_range()
        if west <= east or "lon" not in ds.dims:
            return ds
        lon = ds.lon.values
        offset = (lon - lon_range[0]) % 360 + lon_range[0] - lon
        ds = ds.assign_coords(lon=("lon", lon + offset, ds.lon.attrs))
        if "lon_bnds" in ds:
            ds["lon_bnds"] = (
                ds.lon_bnds + xr.DataArray(offset, dims="lon")
            ).assign_attrs(ds.lon_bnds.attrs)
        return ds.sortby("lon")

    def _subset_grid(self, ds: xr.Dataset) -> xr.Dataset:
        # Select points or ranges while preserving the grid's coordinate order.
        locations = self._subset["locations"]
        if locations is not None:
            return ds.climepi.sel_geo(
                locations, lon=self._subset["lons"], lat=self._subset["lats"]
            )
        if self._subset["lon_range"] is not None:
            west, east = self._get_lon_range()
            if west > east:
                ds = ds.isel(lon=(ds.lon >= west) | (ds.lon <= east))
            else:
                ds = ds.isel(lon=(ds.lon >= west) & (ds.lon <= east))
        lat_range = self._subset["lat_range"]
        if lat_range is not None:
            south, north = lat_range
            ds = ds.isel(lat=(ds.lat >= south) & (ds.lat <= north))
        if ds.lon.size == 0 or ds.lat.size == 0:
            raise ValueError("The requested ranges contain no grid points.")
        return ds
