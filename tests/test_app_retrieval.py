"""Unit tests for the _retrieval module of the app subpackage."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import panel as pn
import pytest
import xarray as xr
import xarray.testing as xrt
from geopy.exc import GeocoderUnavailable

from climepi.app import _components as app_components
from climepi.app import _downloads as downloads
from climepi.app import _retrieval as retrieval
from climepi.climdata._data_getter_class import ClimateDataGetter
from climepi.climdata._isimip import SubsetPendingError


def _run_async(coroutine):
    # Playwright keeps its own loop running in the main thread.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


@pytest.fixture
def dialog():
    """Create and release a local climate download dialog."""
    picker = retrieval.ClimateDownload(lambda *_: None, allow_folders=True)
    yield picker
    picker.close()


def test_source_selection_and_year_constraints(dialog):
    """Available scenarios and years follow the current source combination."""
    assert list(dialog._source.options) == [
        "LENS2",
        "ARISE-SAI",
        "GLENS",
        "ISIMIP3b",
        "ISIMIP3a",
        "ISIMIP4a",
        "ISIMIP4b",
        "ERA5",
    ]
    assert (
        "https://registry.opendata.aws/ncar-cesm2-lens/" in dialog._source_info.object
    )
    dialog._source.value = "isimip"
    assert dialog._scenarios.options == ["ssp126", "ssp370", "ssp585", "ssp245"]
    assert len(dialog._models.options) == 10

    dialog._source.value = "isimip4b"
    dialog._scenarios.value = ["esm-hist"]
    assert dialog._years_hint.object.endswith("1850–2021.")
    assert dialog._years_hint.object == (
        "Available for the selected scenarios and realizations: 1850–2021."
    )
    dialog._start.value, dialog._end.value = 2000, 2001
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._scenarios.value = ["esm-hist", "esm-scen7-vl"]
    assert (dialog._start.value, dialog._end.value) == (2000, 2001)
    assert dialog._years_hint.object == retrieval._NO_COMMON_YEARS
    with pytest.raises(ValueError, match="no years in common"):
        dialog._request()

    dialog._source.value = "era5"
    assert dialog._scenarios.options == ["historical"]
    assert dialog._models.value == ["era5"]
    assert dialog._realizations.value == [0]
    assert dialog._realizations.label == "Realizations"

    dialog._source.value = "arise"
    assert dialog._years_hint.object.endswith("2015–2100.")
    dialog._realizations.value = [0, 8]
    assert dialog._years_hint.object.endswith("2015–2069.")
    dialog._scenarios.value = ["ssp245", "sai15"]
    assert dialog._years_hint.object.endswith("2035–2069.")

    dialog._source.value = "glens"
    assert "https://rda.ucar.edu/datasets/d651064/" in dialog._source_info.object
    dialog._scenarios.value = ["sai"]
    assert dialog._years_hint.object.endswith("2020–2099.")
    dialog._scenarios.value = ["sai", "rcp85"]
    dialog._realizations.value = [7]
    assert dialog._years_hint.object.endswith("2020–2030.")


def test_unlisted_source_details():
    """A data source without display details is shown under its identifier."""

    class _NewDataGetter(ClimateDataGetter):
        data_source = "new"

    assert retrieval._source_details(_NewDataGetter).name == "NEW"
    assert retrieval._source_information(_NewDataGetter) == ""


def test_climate_geometry_validation(dialog):
    """Check required coordinates and preserve the requested bounding box."""
    with pytest.raises(ValueError, match="latitude"):
        dialog._request()
    dialog._longitude.value = -1.25
    dialog._latitude.value = 51.75
    assert dialog._request().subset["locations"] == ["Point"]
    assert dialog._request().subset["lons"] == [-1.25]

    dialog._geometry.value = "box"
    dialog._west.value = 10
    dialog._east.value = 10
    dialog._south.value = 58
    dialog._north.value = 49
    with pytest.raises(ValueError, match="south below north"):
        dialog._request()
    dialog._south.value = 49
    dialog._north.value = 58
    with pytest.raises(ValueError, match="different west and east"):
        dialog._request()
    dialog._west.value = -15
    dialog._east.value = -5
    assert dialog._request().subset["lon_range"] == (-15, -5)
    assert dialog._request().subset["lat_range"] == (49, 58)
    # A box crossing the antimeridian.
    dialog._west.value = 170
    dialog._east.value = -170
    assert dialog._request().subset["lon_range"] == (170, -170)

    dialog._west.value = -180
    dialog._east.value = 180
    assert "lon_range" not in dialog._request().subset


def test_retrieve_named_subset_and_keep_adopted_file(dialog, monkeypatch):
    """Export the requested data and retain its file while used by the app."""
    provider_started = threading.Event()
    finish_provider = threading.Event()
    captured = {}
    location = "../../Oxford, United Kingdom"

    def get_data(self, *, download):
        captured.update(self._subset)
        assert not download
        self._report_progress("Finding data on the server...")
        provider_started.set()
        assert finish_provider.wait(10)
        return xr.Dataset(
            {"temperature": ("location", [15.2])},
            coords={"location": self._subset["locations"]},
        )

    monkeypatch.setattr(retrieval._base.LENS2DataGetter, "get_data", get_data)
    address = "Oxford, Oxfordshire, England, United Kingdom"
    monkeypatch.setattr(
        app_components,
        "geocode",
        lambda _name, **_kwargs: SimpleNamespace(
            latitude=51.75, longitude=-1.25, address=address
        ),
    )
    dialog._geometry.value = "place"
    dialog._place.value = location
    received = []
    dialog._on_loaded = lambda dataset, label, source: received.append(
        (dataset, label, source)
    )

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        try:
            assert await asyncio.to_thread(provider_started.wait, 10)
            await asyncio.sleep(2 * retrieval._PROGRESS_INTERVAL)
            # The step reported by the data source is shown, with the time taken.
            assert dialog._status.value.startswith("Finding data on the server... (0:0")
            assert dialog._status.tone == "info"
            assert dialog._progress_bar.visible and dialog._progress_bar.value == -1
            assert dialog._cancel.visible
            assert dialog._prepare.disabled
            await dialog._retrieve()
        finally:
            finish_provider.set()
            await task

    _run_async(retrieve())
    # The address found is shown so the user can check it is the intended place.
    assert dialog._status.value == f"Climate data ready. Location found: {address}."
    assert not dialog._prepare.disabled
    assert not dialog._cancel.visible and not dialog._progress_bar.visible
    assert captured["locations"] == [location]
    assert captured["lats"] == [51.75]
    assert captured["lons"] == [-1.25]
    assert dialog._result is not None
    path = dialog._result.path
    assert path.name == ("climepi-lens2-monthly-2020-2024-oxford-united-kingdom.nc")
    assert f'href="/{dialog._result.url}"' in dialog._download.object

    dialog._use_result()
    dataset, label, source = received[0]
    # The source records the retrieval, to repeat it in a notebook.
    requested = {key: value for key, value in captured.items() if value is not None}
    assert source == retrieval.RetrievedSource("lens2", "monthly", requested)
    try:
        assert label == "LENS2 · ../../Oxford, United Kingdom · 2020–2024 · monthly"
        dialog.close()
        assert path.is_file()
        assert dataset.location.item() == location
        assert dataset.location.attrs["geocoded_address"] == address
        assert float(dataset.temperature.compute().item()) == 15.2
    finally:
        dataset.close()
        dataset.close()  # a repeated close must not release the file twice
    assert not path.parent.exists()


def test_retry_after_provider_failure_and_retire_unused_subset(dialog, monkeypatch):
    """Allow a provider retry and release the file when an adoption is rejected."""

    def time_out(self, *, download):
        assert download
        raise SubsetPendingError(
            "source still processing", ["https://files.isimip.org/api/v2/1"]
        )

    monkeypatch.setattr(retrieval._base.ISIMIPDataGetter, "get_data", time_out)
    dialog._source.value = "isimip"
    dialog._longitude.value = 1
    dialog._latitude.value = 52
    _run_async(dialog._retrieve())
    assert dialog._status.value.endswith(
        "Check progress at:\nhttps://files.isimip.org/api/v2/1"
    )
    assert not dialog._prepare.disabled

    def successful_retry(self, *, download):
        return xr.Dataset({"temperature": ("time", [10.0])})

    monkeypatch.setattr(retrieval._base.ISIMIPDataGetter, "get_data", successful_retry)
    _run_async(dialog._retrieve())
    assert dialog._status.value == "Climate data ready."
    assert dialog._result is not None
    path = dialog._result.path

    def reject(dataset, label, source):
        raise RuntimeError("other job active")

    dialog._on_loaded = reject
    dialog._use_result()
    assert "Could not load these data" in dialog._status.value
    dialog.close()
    assert not path.parent.exists()


def test_editing_selection_invalidates_previous_download(dialog, monkeypatch):
    """A failed replacement request cannot export the old selection."""
    monkeypatch.setattr(
        retrieval._base.LENS2DataGetter,
        "get_data",
        lambda self, *, download: xr.Dataset({"temperature": ("time", [10.0])}),
    )
    dialog._longitude.value = 1
    dialog._latitude.value = 52
    _run_async(dialog._retrieve())
    assert dialog._result is not None
    previous_file = dialog._result.path
    assert dialog._actions.visible

    dialog._longitude.value = 2
    assert not dialog._actions.visible
    assert not previous_file.exists()

    def fail(self, *, download):
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(retrieval._base.LENS2DataGetter, "get_data", fail)
    _run_async(dialog._retrieve())
    assert "Climate retrieval failed" in dialog._status.value
    assert dialog._result is None
    assert dialog._download.object == ""
    assert not dialog._actions.visible


def _small_lens2(monkeypatch):
    # Make LENS2 retrievals give a small dataset without contacting the source.
    monkeypatch.setattr(
        retrieval._base.LENS2DataGetter,
        "get_data",
        lambda self, *, download: xr.Dataset({"temperature": ("time", [1.0, 2.0])}),
    )


def test_subset_too_large_for_disk(dialog, monkeypatch):
    """A selection larger than the free disk space is refused before it is saved."""
    _small_lens2(monkeypatch)
    monkeypatch.setattr(
        retrieval.shutil, "disk_usage", lambda _path: SimpleNamespace(free=8)
    )
    dialog._longitude.value, dialog._latitude.value = 1, 52
    _run_async(dialog._retrieve())
    assert dialog._status.value.startswith("This selection is about 0 MB, more than")
    assert "free for temporary files" in dialog._status.value
    assert dialog._status.tone == "warning"
    assert dialog._result is None
    assert not dialog._actions.visible


@pytest.mark.parametrize("answer", ["continue", "cancel"])
def test_large_subset_waits_for_user(dialog, monkeypatch, answer):
    """A large selection waits for the user to continue or cancel before saving."""
    _small_lens2(monkeypatch)
    monkeypatch.setattr(retrieval, "_LARGE_SUBSET_BYTES", 8)
    dialog._longitude.value, dialog._latitude.value = 1, 52

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        for _ in range(100):
            await asyncio.sleep(0.1)
            if dialog._continue.visible:
                break
        assert dialog._status.value.startswith("This selection is about 0 MB")
        assert dialog._status.tone == "warning"
        assert not dialog._progress_bar.visible
        if answer == "continue":
            dialog._continue.clicks += 1
        else:
            dialog._cancel.clicks += 1
        assert not dialog._continue.visible
        await task

    _run_async(retrieve())
    if answer == "continue":
        assert dialog._status.value == (
            "Climate data ready. Plots of data this large may be slow."
        )
        assert dialog._result.large
    else:
        assert dialog._status.value == "Retrieval cancelled."
        assert dialog._result is None


def test_save_to_folder(dialog, monkeypatch, tmp_path):
    """Data saved to a folder are named uniquely, used in place and kept."""
    _small_lens2(monkeypatch)
    stem = "climepi-lens2-monthly-2020-2024-52-00-n-1-00-e"
    (tmp_path / f"{stem}.nc").write_text("earlier data")
    dialog._longitude.value, dialog._latitude.value = 1, 52
    assert not dialog._folder_fields.visible
    dialog._save_to.value = "folder"
    assert dialog._folder_fields.visible
    dialog._folder.value = f' "{tmp_path}" '
    _run_async(dialog._retrieve())
    path = tmp_path / f"{stem}-2.nc"
    assert dialog._status.value == f"Climate data saved to {path}."
    assert dialog._result.path == path
    assert dialog._result.directory is None
    assert dialog._result.token not in downloads._FILES
    assert not dialog._download.visible
    assert sorted(child.name for child in tmp_path.iterdir()) == [
        f"{stem}-2.nc",
        f"{stem}.nc",
    ]
    received = []
    dialog._on_loaded = lambda dataset, name, source: received.append(dataset)
    dialog._use_result()
    xrt.assert_identical(
        received[0].compute(), xr.Dataset({"temperature": ("time", [1.0, 2.0])})
    )
    received[0].close()
    dialog.close()
    assert path.exists()  # kept after the session


def test_failed_save_to_folder_leaves_no_file(dialog, monkeypatch, tmp_path):
    """A retrieval that fails while saving to a folder leaves no partial file."""

    def fail(*_args, **_kwargs):
        raise RuntimeError("Connection lost")

    _small_lens2(monkeypatch)
    monkeypatch.setattr(retrieval, "_compute_with_progress", fail)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)
    _run_async(dialog._retrieve())
    assert dialog._status.tone == "danger"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "folder,message",
    [("  ", "Enter or choose a folder"), ("missing", "There is no folder at")],
)
def test_save_folder_validation(dialog, monkeypatch, tmp_path, folder, message):
    """Test that a missing or empty folder is explained before retrieving."""
    monkeypatch.chdir(tmp_path)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = folder
    with pytest.raises(ValueError, match=message):
        dialog._request()


def test_save_to_folder_needs_local_files():
    """Test that saving to a folder is only offered with local files enabled."""
    dialog = retrieval.ClimateDownload(lambda *_: None)
    assert not dialog._save_to.visible
    assert dialog._save_to.value == "temporary"
    dialog.close()


def test_unwritable_save_folder(dialog, tmp_path):
    """Test that a folder the app cannot write to is explained before retrieving."""
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)
    with (
        patch.object(retrieval.os, "access", return_value=False),
        pytest.raises(ValueError, match="cannot save files in"),
    ):
        dialog._request()


def test_retrieval_os_error_explained(dialog, monkeypatch):
    """Test that a failure to read or write data (e.g. a full disk) is explained."""

    def fail(self, *, download):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(retrieval._base.LENS2DataGetter, "get_data", fail)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    _run_async(dialog._retrieve())
    assert dialog._status.value == (
        "The data could not be retrieved or saved: [Errno 28] No space left on device"
    )
    assert dialog._status.tone == "danger"


def test_place_search_unavailable(dialog, monkeypatch):
    """Test that an unavailable place search is explained."""

    def geocode(_name, **_kwargs):
        raise GeocoderUnavailable("Service down")

    monkeypatch.setattr(app_components, "geocode", geocode)
    dialog._geometry.value = "place"
    dialog._place.value = "Oxford"
    _run_async(dialog._retrieve())
    assert dialog._status.value.startswith("The place search is unavailable")


@pytest.mark.parametrize("downloaded", [False, True])
def test_large_subset_question(downloaded):
    """Test the question asked before saving large data, which may be downloaded."""
    asked = []
    progress = SimpleNamespace(confirm=asked.append)
    large = retrieval._check_size(
        3 * 1024**3, Path("."), "here", progress, downloaded=downloaded
    )
    assert large
    start = (
        "The data downloaded are about 3.0 GB, so saving them"
        if downloaded
        else "This selection is about 3.0 GB, so retrieving it, saving it"
    )
    assert asked[0].startswith(start)


def test_choose_save_folder(dialog, tmp_path):
    """Test choosing a folder in the system's dialog, or explaining if none shows."""

    def choose(folders):
        # Only one folder dialog is shown at a time.
        assert dialog._choose_folder.disabled
        return [tmp_path]

    with patch.object(retrieval, "choose_paths", side_effect=choose) as mock_choose:
        _run_async(dialog._choose_save_folder())
    mock_choose.assert_called_once_with(True)
    assert not dialog._choose_folder.disabled
    assert dialog._folder.value == str(tmp_path)
    with patch.object(retrieval, "choose_paths", return_value=[]):
        _run_async(dialog._choose_save_folder())
    assert dialog._folder.value == str(tmp_path)
    with patch.object(retrieval, "choose_paths", side_effect=FileNotFoundError):
        _run_async(dialog._choose_save_folder())
    assert dialog._status.value.startswith("The app could not show a folder dialog")


@pytest.mark.parametrize(
    "size,text", [(5 * 1024**2, "5 MB"), (3 * 1024**3 // 2, "1.5 GB")]
)
def test_size_text(size, text):
    """Test writing sizes in megabytes, or gigabytes from 1 GB."""
    assert retrieval._size_text(size) == text


def test_retrieval_progress_confirm():
    """Test waiting for the user to continue, or stopping if the user cancels."""
    progress = retrieval._RetrievalProgress()
    progress.agree()  # nothing waiting
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiting = executor.submit(progress.confirm, "Continue?")
        for _ in range(100):
            if progress.question:
                break
            threading.Event().wait(0.01)
        assert progress.question == "Continue?"
        progress.agree()
        waiting.result(timeout=10)
        assert progress.question is None
        waiting = executor.submit(progress.confirm, "Continue again?")
        for _ in range(100):
            if progress.question:
                break
            threading.Event().wait(0.01)
        progress.cancel()
        with pytest.raises(retrieval._RetrievalCancelled):
            waiting.result(timeout=10)
    with pytest.raises(retrieval._RetrievalCancelled):
        progress.confirm("Too late?")


def test_use_result_explains_rejected_subset(dialog, monkeypatch):
    """The app's reason for rejecting a subset is shown to the user."""
    monkeypatch.setattr(
        retrieval._base.LENS2DataGetter,
        "get_data",
        lambda self, *, download: xr.Dataset({"temperature": ("time", [10.0])}),
    )
    dialog._longitude.value = 1
    dialog._latitude.value = 52
    _run_async(dialog._retrieve())
    assert dialog._result is not None
    path = dialog._result.path

    def busy(dataset, label, source):
        raise ValueError("Wait for the current operation to finish and try again.")

    dialog._on_loaded = busy
    dialog._use_result()
    assert dialog._status.value == (
        "Could not use these data in the app: "
        "Wait for the current operation to finish and try again."
    )
    dialog.close()
    assert not path.parent.exists()


def test_choice_group_toggle():
    """Test selecting and clearing every option of a choice group."""
    realizations = pn.widgets.CheckBoxGroup(
        label="Realizations", options=[0, 1, 2], value=[0]
    )
    toggle = retrieval._choice_group(realizations, "realizations")[0][2]
    assert toggle.label == "Select all realizations"
    toggle.clicks += 1
    assert realizations.value == [0, 1, 2]
    assert toggle.label == "Clear all realizations"
    toggle.clicks += 1
    assert realizations.value == []


def test_request_validation(dialog):
    """Test that incomplete requests are explained before anything is retrieved."""
    dialog._latitude.value, dialog._longitude.value = 52, 1
    dialog._scenarios.value = []
    with pytest.raises(ValueError, match="scenario, climate model and realization"):
        dialog._request()
    dialog._scenarios.value = ["ssp370"]
    dialog._start.value, dialog._end.value = 2030, 2025
    with pytest.raises(ValueError, match="Select years in order"):
        dialog._request()
    dialog._start.value = 2020
    dialog._geometry.value = "place"
    dialog._place.value = "  "
    with pytest.raises(ValueError, match="Enter a place name"):
        dialog._request()
    _run_async(dialog._retrieve())
    assert dialog._status.value == "Enter a place name."
    assert dialog._status.tone == "warning"
    dialog._use_result()  # nothing has been retrieved yet
    assert dialog._status.value == "Enter a place name."


@pytest.mark.parametrize(
    "geocode_error,data,message",
    [
        (True, None, "Place not found"),
        (False, xr.Dataset({"temperature": ("time", [])}), "contain no data"),
    ],
)
def test_unavailable_subset(dialog, monkeypatch, geocode_error, data, message):
    """Test that a place that cannot be found, or an empty subset, is explained."""

    def geocode(_name, **_kwargs):
        if geocode_error:
            raise ValueError("Could not geocode query")
        return SimpleNamespace(latitude=0, longitude=0, address="Null Island")

    monkeypatch.setattr(app_components, "geocode", geocode)
    monkeypatch.setattr(
        retrieval._base.LENS2DataGetter, "get_data", lambda self, *, download: data
    )
    dialog._geometry.value = "place"
    dialog._place.value = "Nowhere"
    _run_async(dialog._retrieve())
    assert message in dialog._status.value
    assert dialog._result is None


def test_downloaded_source_files_removed(dialog, monkeypatch):
    """Test that source files downloaded for a subset are removed afterwards."""
    save_dirs = []

    def get_data(self, *, download):
        assert download
        self._save_dir.mkdir(parents=True)
        save_dirs.append(self._save_dir)
        time = xr.date_range("2020-01-01", periods=2, freq="YS")
        return xr.Dataset(
            {
                "temperature": ("time", [1.0, 2.0]),
                "time_bnds": (("time", "bnds"), [[time[0], time[1]]] * 2),
            },
            coords={"time": time},
        )

    monkeypatch.setattr(retrieval._base.ISIMIPDataGetter, "get_data", get_data)
    dialog._source.value = "isimip"
    dialog._latitude.value, dialog._longitude.value = 52, 1
    _run_async(dialog._retrieve())
    assert not save_dirs[0].exists()
    assert dialog._result is not None
    with dialog._result.open_dataset() as dataset:
        assert isinstance(dataset.time_bnds.data, np.ndarray)


@pytest.mark.parametrize("cancelled", [True, False])
def test_close_during_retrieval(dialog, monkeypatch, cancelled):
    """Test that closing the session cancels a retrieval, or removes its subset."""
    started, release = threading.Event(), threading.Event()
    outcomes = []
    prepare = retrieval._prepare_download

    def prepare_download(request, progress):
        started.set()
        assert release.wait(10)
        if not cancelled:
            # A retrieval that reports no more steps still finishes.
            progress = retrieval._RetrievalProgress()
        try:
            result = prepare(request, progress)
        except retrieval._RetrievalCancelled:
            outcomes.append("cancelled")
            raise
        outcomes.append(result.path)
        return result

    monkeypatch.setattr(retrieval, "_prepare_download", prepare_download)
    monkeypatch.setattr(
        retrieval._base.LENS2DataGetter,
        "get_data",
        lambda self, *, download: xr.Dataset({"temperature": ("time", [1.0])}),
    )
    dialog._latitude.value, dialog._longitude.value = 52, 1

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        assert await asyncio.to_thread(started.wait, 10)
        dialog.close()
        release.set()
        await task

    _run_async(retrieve())
    assert dialog._result is None
    if cancelled:
        assert outcomes == ["cancelled"]
    else:
        assert not outcomes[0].exists()


def test_cancel_retrieval(dialog, monkeypatch):
    """Test cancelling a retrieval at its next step, and removing its files."""
    started, release = threading.Event(), threading.Event()
    directories = []

    def get_data(self, *, download):
        directories.append(self._save_dir.parent)
        started.set()
        assert release.wait(10)
        self._report_progress("Downloading data...", 0.5)

    monkeypatch.setattr(retrieval._base.LENS2DataGetter, "get_data", get_data)
    dialog._latitude.value, dialog._longitude.value = 52, 1
    dialog._cancel_retrieval()  # nothing to cancel

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        assert await asyncio.to_thread(started.wait, 10)
        dialog._cancel.clicks += 1
        assert dialog._cancel.disabled
        assert dialog._status.value.startswith("Cancelling after the current step...")
        assert dialog._progress_bar.value == -1
        release.set()
        await task

    _run_async(retrieve())
    assert dialog._status.value == "Retrieval cancelled."
    assert dialog._result is None
    assert not dialog._prepare.disabled and not dialog._cancel.visible
    assert not directories[0].exists()


def test_retrieval_progress():
    """Test recording a retrieval's steps, and the time and fraction shown."""
    progress = retrieval._RetrievalProgress()
    assert progress.summary() == ("Starting the retrieval... (0:00)", None)
    progress.report("Downloading data...", 0.25)
    progress._start -= 75
    assert progress.summary() == ("Downloading data... (1:15)", 0.25)
    progress.cancel()
    assert progress.summary()[0].startswith("Cancelling after the current step...")
    with pytest.raises(retrieval._RetrievalCancelled):
        progress.report("Saving the NetCDF file...")


def test_progress_fraction_shown(dialog):
    """Test that the fraction of a step done is shown in the progress bar."""
    progress = retrieval._RetrievalProgress()
    progress.report("Downloading data...", 0.426)
    dialog._show_progress(progress)
    assert dialog._progress_bar.value == 43
    assert dialog._status.value.startswith("Downloading data... (0:00)")


def test_out_of_range_entries_explained(dialog):
    """Out-of-range coordinates and years are refused with a message, not replaced."""
    dialog._latitude.value, dialog._longitude.value = 95, 1
    with pytest.raises(ValueError, match="latitude .* in the range -90 to 90"):
        dialog._request()
    dialog._latitude.value, dialog._longitude.value = 52, 200
    with pytest.raises(ValueError, match="longitude .* in the range -180 to 180"):
        dialog._request()
    dialog._longitude.value = 1
    dialog._start.value = 1700
    with pytest.raises(ValueError, match="Select years in order from 1850 to 2100"):
        dialog._request()


def test_stale_message_cleared(dialog):
    """A message about the previous selection is cleared when it changes."""
    _run_async(dialog._retrieve())
    assert dialog._status.value.startswith("Enter latitude")
    dialog._geometry.value = "place"
    assert dialog._status.value == ""


@pytest.mark.parametrize(
    "subset,area",
    [
        ({"lats": [-33.9], "lons": [151.2]}, "33.90° S, 151.20° E"),
        (
            {"lat_range": (49, 58), "lon_range": (170, -170)},
            "49.00° N to 58.00° N, 170.00° E to 170.00° W",
        ),
        ({"lat_range": (-10, 10)}, "10.00° S to 10.00° N"),
        ({}, "Global"),
    ],
)
def test_request_area(subset, area):
    """Test describing the area of a request, used to name its data."""
    request = retrieval._SubsetRequest(
        retrieval._base.LENS2DataGetter, "monthly", {"years": [2020], **subset}
    )
    assert request.area == area
    assert request.name == f"LENS2 · {area} · 2020 · monthly"
