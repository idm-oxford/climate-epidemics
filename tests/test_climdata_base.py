"""Unit tests for the _base module of the climdata subpackage."""

from unittest.mock import MagicMock, patch

import pytest

from climepi import climdata


@pytest.mark.parametrize(
    "data_source", ["test", "lens2", "arise", "glens", "isimip", "era5"]
)
def test_get_climate_data(data_source):
    """Unit test for the get_climate_data function."""
    frequency = "hourly"
    subset = {
        "scenarios": ["overcast", "sunny"],
        "models": ["length", "inswinger"],
        "realizations": [1, 2],
        "years": [2015, 2016, 2018, 2100],
        "locations": "gabba",
        "lon_range": None,
        "lat_range": None,
    }
    save_dir = "."
    download = "probably"
    force_remake = "perhaps"
    max_subset_wait_time = 30
    progress = MagicMock()

    kwargs_in = {
        "data_source": data_source,
        "frequency": frequency,
        "subset": subset,
        "save_dir": save_dir,
        "download": download,
        "force_remake": force_remake,
        "max_subset_wait_time": max_subset_wait_time,
        "progress": progress,
    }

    if data_source == "test":
        with pytest.raises(ValueError):
            climdata.get_climate_data(**kwargs_in)
        return

    mock_request = MagicMock()
    with patch.dict(climdata.DATA_SOURCES, {data_source: mock_request}):
        result = climdata.get_climate_data(**kwargs_in)
        if data_source in ["lens2", "arise", "era5"]:
            mock_request.assert_called_once_with(
                frequency=frequency,
                subset=subset,
                save_dir=save_dir,
                progress=progress,
            )
        elif data_source == "glens":
            mock_request.assert_called_once_with(
                frequency=frequency,
                subset=subset,
                save_dir=save_dir,
                progress=progress,
            )
        elif data_source == "isimip":
            mock_request.assert_called_once_with(
                frequency=frequency,
                subset=subset,
                save_dir=save_dir,
                subset_check_interval=10,
                max_subset_wait_time=max_subset_wait_time,
                subset_method="remote",
                progress=progress,
            )
        else:
            raise ValueError("Should not be here.")
        mock_request.return_value.get_data.assert_called_once_with(
            download=download, force_remake=force_remake
        )
        assert result == mock_request.return_value.get_data.return_value


def test_get_climate_data_file_names():
    """Test the get_climate_data_file_names function."""
    data_source = "isimip"
    frequency = "monthly"
    subset = {
        "scenarios": ["overcast"],
        "models": ["length", "inswinger"],
        "realizations": [3],
        "years": [2015],
        "locations": ["gabba", "mcg"],
    }
    result = climdata.get_climate_data_file_names(
        data_source, frequency=frequency, subset=subset
    )
    expected = [
        "isimip_monthly_2015_" + comb + ".nc"
        for comb in [
            "gabba_overcast_length_3",
            "gabba_overcast_inswinger_3",
            "mcg_overcast_length_3",
            "mcg_overcast_inswinger_3",
        ]
    ]
    assert sorted(result) == sorted(expected)


@pytest.mark.parametrize("data_source", ["lens2", "isimip", "test"])
def test_get_climate_data_request(data_source):
    """Test the get_climate_data_request function."""
    frequency = "hourly"
    subset = {
        "scenarios": ["overcast", "sunny"],
        "models": ["length", "inswinger"],
        "realizations": [1, 2],
        "years": [2015, 2016, 2018, 2100],
        "locations": ["gabba"],
        "lons": [153],
        "lats": [-27],
        "lon_range": None,
        "lat_range": None,
    }
    save_dir = "."
    max_subset_wait_time = 30
    if data_source == "test":
        with pytest.raises(ValueError):
            climdata.get_climate_data_request(
                data_source,
                frequency=frequency,
                subset=subset,
                save_dir=save_dir,
                max_subset_wait_time=max_subset_wait_time,
            )
        return
    result = climdata.get_climate_data_request(
        data_source,
        frequency=frequency,
        subset=subset,
        save_dir=save_dir,
        max_subset_wait_time=max_subset_wait_time,
    )
    if data_source == "lens2":
        assert isinstance(result, climdata._cesm.CESMDataRequest)
        assert (
            getattr(result, "_max_subset_wait_time", "should not be here")
            == "should not be here"
        )
    elif data_source == "isimip":
        assert isinstance(result, climdata._isimip.ISIMIPDataRequest)
        assert result._max_subset_wait_time == max_subset_wait_time
    else:
        raise ValueError("Should not be here.")
    assert result._frequency == frequency
    assert result._subset == subset
    assert str(result._save_dir) == save_dir


def test_get_climate_data_request_progress():
    """Test that get_climate_data_request passes on the progress callback."""
    for data_source in climdata.DATA_SOURCES:
        progress = MagicMock()
        result = climdata.get_climate_data_request(data_source, progress=progress)
        assert result._progress is progress
        result._report_progress("Doing something...", 0.5)
        progress.assert_called_once_with("Doing something...", 0.5)
    result = climdata.get_climate_data_request("lens2")
    assert isinstance(result._progress, climdata._utils._ConsoleProgress)


def test_get_climate_data_request_subset_method():
    """Test that only ISIMIP data sources accept a non-default subset_method."""
    result = climdata.get_climate_data_request("isimip4a", subset_method="local")
    assert isinstance(result, climdata._isimip.ISIMIP4aDataRequest)
    assert not result._subset_before_download
    with pytest.raises(ValueError, match="only available for ISIMIP"):
        climdata.get_climate_data_request("era5", subset_method="local")


def test_data_sources():
    """Test that DATA_SOURCES describes each source under its own name."""
    for data_source, request_class in climdata.DATA_SOURCES.items():
        assert issubclass(request_class, climdata.ClimateDataRequest)
        assert request_class.data_source == data_source
    lens2 = climdata.DATA_SOURCES["lens2"]
    assert lens2.available_scenarios == ["ssp370"]
    assert lens2.year_limits(["ssp370"], [0]) == (1850, 2100)
