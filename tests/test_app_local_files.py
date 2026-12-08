"""Unit tests for opening climate data files saved on the app's machine."""

import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import numpy.testing as npt
import panel as pn
import pytest
import xarray as xr
import xarray.testing as xrt

from climepi.app import _local_files as local_files
from climepi.testing.fixtures import generate_dataset


@pytest.fixture
def dialog():
    """Return a local files dialog that records the data opened, as the app would."""
    received = []

    def on_open(opener, name, done):
        try:
            dataset, source = opener()
        except Exception as exc:
            done(exc)
            return
        received.append((dataset, name, source))
        done(None)

    result = local_files.LocalFiles(on_open)
    result.received = received
    yield result
    for dataset, _name, _source in received:
        dataset.close()


@pytest.fixture
def folder(tmp_path):
    """Return a folder of NetCDF files, with the dataset they hold."""
    ds = generate_dataset(data_var=["temperature", "precipitation"])
    bounds = ["time_bnds", "lat_bnds", "lon_bnds"]
    path = tmp_path / "london"
    path.mkdir()
    ds[["temperature", *bounds]].to_netcdf(path / "temperature.nc")
    ds[["precipitation", *bounds]].to_netcdf(path / "precipitation.nc")
    (path / "README.txt").write_text("Not climate data")
    return path, ds


def test_open_netcdf_combines_files(tmp_path):
    """Test that open_netcdf combines files and reports when it is closed."""
    ds = generate_dataset(data_var=["temperature", "precipitation"])
    paths = [tmp_path / "temperature.nc", tmp_path / "precipitation.nc"]
    bounds = ["time_bnds", "lat_bnds", "lon_bnds"]
    ds[["temperature", *bounds]].to_netcdf(paths[0])
    ds[["precipitation", *bounds]].to_netcdf(paths[1])
    closed = []
    result = local_files.open_netcdf(paths, on_close=lambda: closed.append(True))
    try:
        xrt.assert_allclose(result.compute(), ds)
        assert not result.time_bnds.chunks  # loaded for writing results
        assert result.temperature.chunks
    finally:
        result.close()
        result.close()
    assert closed == [True]


@patch.object(xr, "open_mfdataset", autospec=True)
def test_open_netcdf_drops_string_widths(mock_open_mfdataset):
    """Test that open_netcdf keeps longer names from being truncated when saved."""
    source = xr.Dataset(coords={"model": ("model", ["gfdl-esm4"])})
    source["model"].encoding["dtype"] = np.dtype("<U9")
    mock_open_mfdataset.return_value = source
    result = local_files.open_netcdf(["a.nc"])
    assert "dtype" not in result["model"].encoding
    mock_open_mfdataset.assert_called_once_with(
        ["a.nc"], chunks={}, data_vars="minimal", coords="minimal", compat="override"
    )
    result.close()


def test_open_netcdf_failure_closes_files(tmp_path):
    """Test that open_netcdf closes the files if the bounds cannot be read."""
    path = tmp_path / "data.nc"
    generate_dataset().to_netcdf(path)
    closed = []
    with (
        patch.object(xr.DataArray, "load", side_effect=OSError("unreadable")),
        pytest.raises(OSError, match="unreadable"),
    ):
        local_files.open_netcdf([path], on_close=lambda: closed.append(True))
    assert not closed
    path.unlink()  # possible on Windows only once the file is closed


def test_folder_field_choose(tmp_path):
    """Browse to a folder, fill in its path, and honor a busy parent form."""
    field = local_files.FolderField(label="Folder")
    browser = field._browser
    browser._start = tmp_path
    assert not browser.view.visible
    assert browser._selector is None
    browser.show()
    assert browser._selector.directory == str(tmp_path)
    assert (
        browser._selector.only_files
    )  # folders can be entered without selecting files
    assert not browser._confirm.disabled
    field.disabled = True
    assert field._input.disabled and field._button.disabled
    assert browser._selector.disabled and browser._confirm.disabled
    browser._choose()
    assert not field.value
    field.disabled = False
    browser._choose()
    assert field.value == field._input.value == str(tmp_path)
    assert not browser.view.visible


def test_path_browser_switches_drives(tmp_path):
    """Create a new root-scoped selector when switching drives."""
    with (
        patch.object(local_files.sys, "platform", "win32"),
        patch.object(
            local_files.os, "listdrives", return_value=[str(tmp_path)], create=True
        ),
    ):
        browser = local_files._PathBrowser(lambda _: None)
    assert browser._drive.visible
    with patch.object(browser, "_list_directory") as list_directory:
        browser._drive.value = str(tmp_path)
    list_directory.assert_called_once_with(tmp_path)


def test_path_browser_classic_selector(tmp_path, monkeypatch):
    """Use the classic widget when Material UI's FileSelector is unavailable."""
    monkeypatch.setattr(pn, "ui", object(), raising=False)
    browser = local_files._PathBrowser(lambda _: None)
    browser._start = tmp_path
    browser.show()
    assert isinstance(browser._selector, pn.widgets.FileSelector)


def test_path_browser_unavailable_directory(tmp_path):
    """Offer path entry when the selector cannot open a location."""
    browser = local_files._PathBrowser(lambda _: None)
    browser._start = tmp_path
    with patch.object(pn.ui, "FileSelector", side_effect=OSError):
        browser.show()
    assert browser._selector is None
    assert browser._message.visible
    assert (
        browser._message.value == "Could not open this location. Enter a path instead."
    )
    assert browser._confirm.disabled
    browser._choose()
    browser.show()
    assert browser._selector is not None
    assert not browser._message.visible


def test_folder_field_path(tmp_path, monkeypatch):
    """Test the path method of the FolderField class, which does not check it."""
    monkeypatch.chdir(tmp_path)
    field = local_files.FolderField(label="Folder")
    for value in ("", "  "):
        field.value = value
        with pytest.raises(ValueError, match="Enter or choose a folder."):
            field.path()
    # A path copied from a file manager may be quoted.
    field.value = ' "missing" '
    assert field.path() == tmp_path / "missing"


def test_check_save_folder(tmp_path):
    """Test the check_save_folder function."""
    local_files.check_save_folder(tmp_path)
    with pytest.raises(
        ValueError, match=re.escape(f"There is no folder at {tmp_path / 'missing'}")
    ):
        local_files.check_save_folder(tmp_path / "missing")
    with (
        patch.object(local_files.os, "access", return_value=False),
        pytest.raises(ValueError, match="The app cannot save files in"),
    ):
        local_files.check_save_folder(tmp_path)


def test_netcdf_files(tmp_path):
    """Test that chosen files and folders give NetCDF files, after checks."""
    for name in ["b.nc", "A.NC4", ".hidden.nc"]:
        generate_dataset().to_netcdf(tmp_path / name)
    (tmp_path / "notes.txt").write_text("Not climate data")
    (tmp_path / "folder.nc").mkdir()
    assert local_files._netcdf_files([tmp_path]) == [
        tmp_path / "A.NC4",
        tmp_path / "b.nc",
    ]
    assert local_files._netcdf_files([tmp_path / "b.nc"]) == [tmp_path / "b.nc"]

    with pytest.raises(ValueError, match="There are no NetCDF \\(.nc\\) files in"):
        local_files._netcdf_files([tmp_path / "folder.nc"])
    with pytest.raises(ValueError, match="There is no file or folder at"):
        local_files._netcdf_files([tmp_path / "missing.nc"])
    (tmp_path / "notes.nc").write_text("Not climate data")
    with pytest.raises(ValueError, match="notes.nc is not a NetCDF file"):
        local_files._netcdf_files([tmp_path])


@pytest.mark.parametrize(
    "paths,expected",
    [
        (["/data/a.nc"], "a.nc"),
        (["/data/london"], "london"),
        (["/"], str(Path("/"))),
        (["/data/a.nc", "/data/b.nc"], "a.nc and b.nc"),
        (["/data/a.nc", "/data/b.nc", "/data/c.nc"], "a.nc and 2 more"),
    ],
)
def test_data_name(paths, expected):
    """Test that the data are named after the chosen files or folders."""
    assert local_files._data_name([Path(path) for path in paths]) == expected


def test_local_files_choose_folder(dialog, folder):
    """Open a folder selected in Panel where it is saved."""
    path, ds = folder
    dialog.modal.show()
    dialog._browser._start = path.parent
    dialog._browser.show()
    dialog._browser._selector.value = [str(path)]
    dialog._browser._choose()
    assert not dialog._browser.view.visible
    assert not dialog.modal.open
    assert dialog._status.value == ""
    [(dataset, name, source)] = dialog.received
    assert name == "london"
    assert source == local_files.NetcdfSource(
        (str(path / "precipitation.nc"), str(path / "temperature.nc"))
    )
    xrt.assert_allclose(dataset.compute(), ds)
    assert sorted(child.name for child in path.iterdir()) == [
        "README.txt",
        "precipitation.nc",
        "temperature.nc",
    ]


def test_local_files_choose_files(dialog, folder):
    """Open selected files and clear the selection if the browser is dismissed."""
    path, _ds = folder
    files = [str(path / "temperature.nc"), str(path / "precipitation.nc")]
    browser = dialog._browser
    browser._start = path
    browser.show()
    assert browser._confirm.disabled
    browser._choose()
    assert not dialog.received
    browser._selector.value = files
    browser.hide()
    assert not browser._selector.value
    browser.show()
    browser._selector.value = files
    assert not browser._confirm.disabled
    browser._choose()
    [(_dataset, name, _source)] = dialog.received
    assert name == "temperature.nc and precipitation.nc"


def test_local_files_typed_path(dialog, folder, monkeypatch):
    """Test opening a path entered by the user, as copied from a file manager."""
    path, _ds = folder
    dialog._open_typed()
    assert (
        dialog._status.value == "Enter the path of a NetCDF or CSV file, or a folder."
    )
    assert dialog._status.tone == "warning"

    dialog._path.value_input = "missing"
    dialog._path.param.trigger("enter_pressed")
    # Paths are checked in the background, where the files are opened.
    assert dialog._status.value.startswith(
        "Could not open the data: There is no file or folder at"
    )
    assert not dialog.received

    monkeypatch.chdir(path.parent)
    dialog.modal.show()
    dialog._path.value_input = ' "london" '
    dialog._open_typed()
    assert not dialog.modal.open
    assert dialog._status.value == ""
    [(_dataset, name, _source)] = dialog.received
    assert name == "london"


def test_local_files_refused():
    """Test that files the app cannot take now are explained in the dialog."""

    def refuse(_opener, _name, _done):
        raise ValueError("Wait for the current operation to finish and try again.")

    dialog = local_files.LocalFiles(refuse, busy=False)
    dialog.modal.show()
    dialog._open([Path("data.nc")])
    assert dialog.modal.open
    assert dialog._status.value == (
        "Wait for the current operation to finish and try again."
    )


def _write_csv(path, text):
    # Write a CSV file, returning its path.
    path.write_text(text)
    return path


def test_csv_source(tmp_path):
    """
    Test reading a CSV time series, and the code that reads it in the same way.

    Empty rows are skipped.
    """
    path = _write_csv(
        tmp_path / "station.csv",
        " Date ,Temperature,notes,PRECIPITATION\n"
        "2000-03-01,12.5,mild,0.2\n"
        "2000-01-01,3.0,,1.5\n"
        "2000-02-01,4.25,cold,\n"
        ",,,\n",  # an empty row, as spreadsheet programs may write
    )
    source = local_files.CsvSource.from_file(path)
    assert source.columns == {
        " Date ": "time",
        "Temperature": "temperature",
        "PRECIPITATION": "precipitation",
    }
    dataset = source.open()
    assert list(dataset.data_vars) == ["temperature", "precipitation"]
    assert dataset.time.dt.month.values.tolist() == [1, 2, 3]  # sorted
    npt.assert_allclose(dataset.temperature, [3.0, 4.25, 12.5])
    npt.assert_allclose(dataset.precipitation, [1.5, np.nan, 0.2])
    assert dataset.temperature.attrs == {"long_name": "Temperature", "units": "°C"}
    assert dataset.precipitation.attrs["units"] == "mm/day"
    namespace = {}
    exec("import pandas as pd\nimport xarray as xr\n" + source.code("ds"), namespace)
    xrt.assert_identical(namespace["ds"], dataset)
    assert source.packages == ("import pandas as pd", "import xarray as xr")


def test_csv_source_temperature_only(tmp_path):
    """Test a CSV time series with dates in another format and no precipitation."""
    path = _write_csv(
        tmp_path / "t.csv", "time,temperature\n1 Jan 2001,1\n1 Jan 2002,2\n"
    )
    dataset = local_files.CsvSource.from_file(path).open()
    assert list(dataset.data_vars) == ["temperature"]
    assert dataset.time.dt.year.values.tolist() == [2001, 2002]


@pytest.mark.parametrize(
    "dates,options,months",
    [
        (["2001-02-01", "2001-03-01"], {"format": "ISO8601"}, [2, 3]),
        (["12/01/2001", "13/01/2001"], {"dayfirst": True}, [1, 1]),
        (["01/01/2001", "01/01/2002"], {}, [1, 1]),
        (["1 Feb 2001", "1 Mar 2001"], {}, [2, 3]),
        ([2001, 2002], {"format": "ISO8601"}, [1, 1]),
    ],
)
def test_csv_source_dates(tmp_path, dates, options, months):
    """Test reading ISO dates, whole years, and other dates in a sensible order."""
    path = _write_csv(
        tmp_path / "t.csv",
        "date,temperature\n" + "".join(f"{date},1\n" for date in dates),
    )
    source = local_files.CsvSource.from_file(path)
    assert source.date_options == options
    dataset = source.open()
    assert dataset.time.dt.month.values.tolist() == months
    namespace = {}
    exec("import pandas as pd\nimport xarray as xr\n" + source.code("ds"), namespace)
    xrt.assert_identical(namespace["ds"], dataset)


@pytest.mark.parametrize(
    "text,match",
    [
        ("temperature\n1\n", "needs a date column, named date or time"),
        ("date,precipitation\n2000-01-01,1\n", "needs a temperature column"),
        ("date,time,temperature\n2000,2000,1\n", "more than one time column"),
        ("date,temperature\nnot a date,1\n", "Could not read the dates in bad.csv"),
        (
            "date,temperature\n2001-01-01T00:00Z,1\n",
            "The dates in bad.csv have a time zone",
        ),
        (
            "date,temperature\n01/01/2001,1\n01/02/2001,2\n",
            "could be read day first or month first",
        ),
        ("", "bad.csv is empty"),
    ],
)
def test_csv_source_columns_explained(tmp_path, text, match):
    """
    Test that missing or repeated columns, and unreadable dates, are explained.

    Dates with a time zone are refused, since xarray cannot store them.
    """
    path = _write_csv(tmp_path / "bad.csv", text)
    with pytest.raises(ValueError, match=match):
        local_files.CsvSource.from_file(path)


@pytest.mark.parametrize(
    "text,match",
    [
        (
            "date,temperature\n2000-01-01,1\n2000-01-01,2\n",
            "more than one row for some dates",
        ),
        (
            "date,temperature\n2000-01-01,warm\n",
            "temperature values in bad.csv must be numbers",
        ),
        ("date,temperature\n2000-01-01,1\n,2\n", "Some rows of bad.csv have values"),
    ],
)
def test_csv_source_values_explained(tmp_path, text, match):
    """Test that repeated or missing dates, and values not numbers, are explained."""
    path = _write_csv(tmp_path / "bad.csv", text)
    with pytest.raises(ValueError, match=match):
        local_files.CsvSource.from_file(path).open()


def test_local_files_open_failure(tmp_path):
    """Test that data the app cannot use are explained in the dialog, kept open."""

    def on_open(_opener, _name, done):
        done(ValueError("Climate data must have a nonempty time coordinate."))

    dialog = local_files.LocalFiles(on_open)
    path = _write_csv(tmp_path / "t.csv", "date,temperature\n2001-01-01,1\n")
    dialog.modal.show()
    dialog._open([path])
    assert dialog.modal.open
    assert dialog._status.value == (
        "Could not open the data: Climate data must have a nonempty time coordinate."
    )


def test_netcdf_source_code(folder):
    """Test the code opening NetCDF files, which gives the dataset the app opens."""
    path, ds = folder
    paths = (str(path / "precipitation.nc"), str(path / "temperature.nc"))
    source = local_files.NetcdfSource(paths)
    namespace = {}
    exec("import xarray as xr\n" + source.code("ds"), namespace)
    xrt.assert_allclose(namespace["ds"].compute(), ds)
    namespace["ds"].close()
    assert source.packages == ("import xarray as xr",)


def test_local_files_open_csv(dialog, tmp_path):
    """Test opening a CSV file from the dialog, on its own only."""
    path = _write_csv(tmp_path / "series.csv", "date,temperature\n2000-01-01,1\n")
    dialog._open([path, tmp_path / "other.nc"])
    assert dialog._status.value == "Open a CSV file on its own."
    assert not dialog.received
    dialog._open([path])
    [(dataset, name, source)] = dialog.received
    assert name == "series.csv"
    assert source == local_files.CsvSource(
        str(path), source.columns, {"format": "ISO8601"}
    )
    assert dataset.temperature.values.tolist() == [1.0]
    # The file is checked when it is opened, in the background.
    dialog.modal.show()
    dialog._open([tmp_path / "missing.csv"])
    assert dialog.modal.open
    assert dialog._status.value.startswith("Could not open the data:")
    assert "missing.csv" in dialog._status.value
    bad = _write_csv(tmp_path / "bad.csv", "date,precipitation\n2000-01-01,1\n")
    dialog._open([bad])
    assert dialog._status.value == (
        "Could not open the data: bad.csv needs a temperature column."
    )
    assert len(dialog.received) == 1
