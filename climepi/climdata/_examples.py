"""
Module for creating and accessing example climate datasets.

Running this module as a script will create all example datasets by downloading and
formatting the relevant data.
"""

import os
import pathlib
from typing import Any

import numpy as np
import pooch
import xarray as xr

from climepi._core import ClimEpiDatasetAccessor  # noqa
from climepi.climdata._base import get_climate_data, get_climate_data_file_names
from climepi.climdata._utils import _get_data_version

# Dictionary of example datasets. Each key gives the example dataset name used in code
# (e.g. passed to get_example_dataset), and the corresponding value should be a
# dictionary with the following keys/values:
#   name: Optional, short readable name shown in the app instead of the key (e.g.
#       "ERA5 London, 2020 (daily)"). If not specified, the app shows the key.
#   doc: Optional, description of the dataset, shown in the app.
#   data_source: Data source to retrieve data from (see get_climate_data).
#   frequency: Frequency of the data to retrieve. Should be one of 'daily', 'monthly' or
#       'yearly' (default is 'monthly').
#   subset: Dictionary of options for subsetting the dataset to pass to
#       climepi.climdata.get_climate_data as keyword arguments (see the docstring of
#       climepi.climdata.get_climate_data for details).
#   formatted_data_downloadable: Optional, boolean indicating whether the formatted
#       example dataset is available for direct download. If not specified, it is
#       assumed to be False.
_EXAMPLE_CITY_NAME_LIST = ["London", "Paris", "Istanbul", "Cape Town", "Los Angeles"]
_EXAMPLE_CITY_LON_LIST = [
    -0.08,  # for Tower of London
    2.35,  # for Hotel de Ville, Paris
    28.98,  # for Topkapi Palace, Istanbul
    18.42,  # for Cape Town City Hall
    -118.42,  # for Los Angeles International Airport
]
_EXAMPLE_CITY_LAT_LIST = [51.51, 48.86, 41.01, -33.93, 33.94]
EXAMPLES = {
    "isimip_cities_daily": {
        "name": "ISIMIP cities, 2030–2100 (daily)",
        "data_source": "isimip",
        "frequency": "daily",
        "subset": {
            "years": np.arange(2030, 2101),
            "locations": _EXAMPLE_CITY_NAME_LIST,
            "lons": _EXAMPLE_CITY_LON_LIST,
            "lats": _EXAMPLE_CITY_LAT_LIST,
        },
        "formatted_data_downloadable": True,
        "doc": "Daily temperature and precipitation projections for London, Paris, "
        "Istanbul, Cape Town and Los Angeles for 2030-2100 from the ISIMIP repository "
        "(https://data.isimip.org/).",
    },
    "lens2_2020_2100_monthly": {
        "name": "LENS2 global, 2020 and 2100 (monthly)",
        "data_source": "lens2",
        "frequency": "monthly",
        "subset": {"years": [2020, 2100]},
        "formatted_data_downloadable": True,
        "doc": "Monthly global temperature and precipitation projections for 2020 and "
        "2100 from the CESM2 LENS project "
        "(https://registry.opendata.aws/ncar-cesm2-lens/).",
    },
    "lens2_2020_2100_monthly_one_realization": {
        "name": "LENS2 global, one realization, 2020 and 2100 (monthly)",
        "data_source": "lens2",
        "frequency": "monthly",
        "subset": {"years": [2020, 2100], "realizations": [0]},
        "formatted_data_downloadable": True,
        "doc": "Monthly global temperature and precipitation projections for 2020 and "
        "2100 from a single CESM2 LENS ensemble member "
        "(https://registry.opendata.aws/ncar-cesm2-lens/).",
    },
    "era5_london_2020_daily": {
        "name": "ERA5 London, 2020 (daily)",
        "data_source": "era5",
        "frequency": "daily",
        "subset": {
            "years": [2020],
            "locations": ["London"],
            "lons": [-0.08],
            "lats": [51.51],
        },
        "formatted_data_downloadable": True,
        "doc": "Daily temperature and precipitation for London in 2020 from the "
        "ERA5 reanalysis "
        "(https://doi.org/10.24381/cds.adbb2d47).",
    },
}
EXAMPLE_NAMES = list(EXAMPLES.keys())


def get_example_dataset(
    name: str,
    base_dir: str | os.PathLike | None = None,
    force_remake: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Retrieve an example climate dataset.

    Loads the example climate dataset if it exists locally, otherwise downloads the
    formatted dataset if possible, or retrieves/downloads/formats the raw underlying
    data from the relevant server.

    Please note the terms of use of the underlying ISIMIP
    (https://www.isimip.org/gettingstarted/terms-of-use/terms-use-publicly-available-isimip-data-after-embargo-period/)
    and CESM2 LENS (https://www.ucar.edu/terms-of-use/data) data. The ERA5 example
    uses Copernicus Climate Change Service data from Earthmover's public Icechunk
    archive (https://registry.opendata.aws/earthmover-era5/).

    Parameters
    ----------
    name : str
        Name of the example dataset to load. Currently available examples are:
        'isimip_cities_daily' (ISIMIP daily projections for London, Paris, Los
        Angeles, Cape Town and Istanbul for 2030-2100), 'lens2_2020_2100_monthly'
        (CESM LENS2 monthly projections for 2020 and 2100),
        'lens2_2020_2100_monthly_one_realization' (a single-realization subset of
        the above), and 'era5_london_2020_daily' (daily ERA5 reanalysis for one
        grid point in London in 2020). A short readable name (shown in the app) and a
        description of each example can be accessed via the
        ``climepi.climdata.EXAMPLES`` dictionary (e.g.,
        ``climepi.climdata.EXAMPLES['isimip_cities_daily']['name']`` and
        ``climepi.climdata.EXAMPLES['isimip_cities_daily']['doc']``).
    base_dir : str or pathlib.Path, optional
        Base directory in which example datasets are stored. The example dataset will be
        downloaded to and accessed from a subdirectory of this directory with the same
        name as the ``name`` argument. If not specified, a directory within the OS cache
        will be used.
    force_remake : bool, optional
        If ``True``, force the download/formatting of the raw underlying data, even if
        the formatted dataset already exists locally and/or is available for direct
        download (default is ``False``).
    **kwargs
        Additional keyword arguments to pass to :func:`xarray.open_mfdataset` when
        opening downloaded data files.

    Returns
    -------
    xarray.Dataset
        Example dataset.
    """
    data_dir = _get_data_dir(name, base_dir)
    example_details = _get_example_details(name)
    # If the formatted example dataset is available for direct download, download it
    # if necessary
    if example_details.get("formatted_data_downloadable", False) and not force_remake:
        _fetch_formatted_example_dataset(name, data_dir)
    # Download and format the raw underlying data if necessary, and return the dataset
    data_source = example_details["data_source"]
    frequency = example_details["frequency"]
    subset = example_details["subset"]
    ds_example = get_climate_data(
        data_source=data_source,
        frequency=frequency,
        subset=subset,
        save_dir=data_dir,
        download=True,
        force_remake=force_remake,
        **kwargs,
    )
    return ds_example


def _get_example_details(name: str) -> dict[str, Any]:
    # Helper function for extracting the details of an example dataset from the
    # EXAMPLES dictionary in this module, and raising a customized error message
    # listing the available examples if the requested example is not found.
    try:
        example_details = EXAMPLES[name]
    except KeyError as exc:
        raise ValueError(
            f"Example data '{name}' not found. Available examples are: "
            f"{', '.join(EXAMPLES.keys())}"
        ) from exc
    return example_details


def _get_data_dir(name: str, base_dir: str | os.PathLike | None = None) -> pathlib.Path:
    # Helper function for getting the directory where the example dataset is to be
    # downloaded/accessed. If no directory is specified, the datasets will be downloaded
    # to and accessed from the OS cache (unless a version of the source code including
    # a data directory in its parent directory is being used).
    if base_dir is None:
        base_dir = pathlib.Path(__file__).parents[2] / "data/examples"
        if not base_dir.exists():
            version = _get_data_version()
            base_dir = pooch.os_cache(f"climepi/{version}/examples")
    data_dir = pathlib.Path(base_dir) / name
    return data_dir


def _fetch_formatted_example_dataset(name: str, data_dir: os.PathLike) -> None:
    # Helper function for fetching the formatted example dataset if available for direct
    # download.
    example_details = _get_example_details(name)
    data_source = example_details["data_source"]
    frequency = example_details["frequency"]
    subset = example_details["subset"]
    file_names = get_climate_data_file_names(
        data_source=data_source,
        frequency=frequency,
        subset=subset,
    )
    version = _get_data_version()
    url = (
        "https://raw.githubusercontent.com/idm-oxford/climate-epidemics/"
        f"{version}/data/examples/{name}"
    )
    pup = pooch.create(
        base_url=url,
        path=data_dir,
        retry_if_failed=3,
    )
    registry_file_path = _get_registry_file_path(name)
    pup.load_registry(registry_file_path)
    _ = [pup.fetch(file_name) for file_name in file_names]


def _get_registry_file_path(name: str) -> pathlib.Path:
    # Helper function for getting the path to the registry file for the example dataset.
    return pathlib.Path(__file__).parent / "_example_registry_files" / f"{name}.txt"


def _make_example_registry(
    name: str, base_dir: str | os.PathLike | None = None
) -> None:
    # Create a registry file for the example dataset to be used by a pooch instance for
    # downloading the dataset.
    data_dir = _get_data_dir(name, base_dir)
    registry_file_path = _get_registry_file_path(name)
    pooch.make_registry(data_dir, registry_file_path, recursive=False)


def _make_all_examples(
    base_dir: str | os.PathLike | None = None, force_remake: bool = False
) -> None:
    # Create all example datasets by downloading and formatting the relevant data.
    timed_out = []
    for example_name in EXAMPLES:
        try:
            get_example_dataset(
                example_name, base_dir=base_dir, force_remake=force_remake
            )
            _make_example_registry(example_name, base_dir=base_dir)
        except TimeoutError as exc:
            print(
                f"Timeout error creating example '{example_name}': {exc}\n"
                "Continuing with any remaining examples."
            )
            timed_out.append(example_name)
    # Raise a TimeoutError if any of the datasets failed to download
    if timed_out:
        raise TimeoutError(
            f"Downloads for the following examples timed out: {', '.join(timed_out)}."
            "\n Please check the output above for more information."
        )
