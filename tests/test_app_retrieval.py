"""Unit tests for the _retrieval module of the app subpackage."""

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt
from geopy.exc import GeocoderUnavailable

from climepi import climdata
from climepi.app import _components as app_components
from climepi.app import _local_files as local_files
from climepi.app import _retrieval as retrieval
from climepi.climdata import _data_request_class as data_request_class
from climepi.testing.fixtures import generate_dataset

LENS2 = climdata.DATA_SOURCES["lens2"]
ISIMIP = climdata.DATA_SOURCES["isimip"]


def _export_now(files, folder, done):
    # Move retrieved files at once, as the app does when no dataset uses them.
    files.export(folder)
    done(None)


def _receive(received):
    # Open retrieved data as the app would, recording the dataset and its files.
    def on_open(files, done):
        received.append((files.open_dataset(), files))
        done(None)

    return on_open


@pytest.fixture
def dialog():
    """Create and release a local climate download dialog."""
    picker = retrieval.ClimateDownload(
        lambda *_: None, allow_folders=True, on_export=_export_now
    )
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
    assert "https://gdex.ucar.edu/datasets/d651064/" in dialog._source_info.object
    dialog._scenarios.value = ["sai"]
    assert dialog._years_hint.object.endswith("2020–2099.")
    dialog._scenarios.value = ["sai", "rcp85"]
    dialog._realizations.value = [7]
    assert dialog._years_hint.object.endswith("2020–2030.")


def test_unlisted_source_details():
    """A data source without display details is shown under its identifier."""

    class _NewDataRequest(climdata.ClimateDataRequest):
        data_source = "new"

    assert retrieval._source_details(_NewDataRequest).name == "NEW"
    assert retrieval._source_information(_NewDataRequest) == ""


def test_climate_geometry_validation(dialog):
    """Check required coordinates and preserve the requested bounding box."""
    with pytest.raises(ValueError, match="latitude"):
        dialog._request()
    dialog._longitude.value = -1.25
    dialog._latitude.value = 51.75
    assert dialog._request().subset["locations"] == ["51.75° N, 1.25° W"]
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


def _fake_source(monkeypatch, request_class, find=None):
    # Make retrievals from a source give small data, saved and opened as climdata
    # saves and opens them, without contacting the source. If given, find is called
    # with the data request when it looks for the data.
    def find_remote_data(self):
        if find is not None:
            find(self)
        dims = {
            "scenario": self._subset["scenarios"],
            "model": self._subset["models"],
            "realization": self._subset["realizations"],
        }
        data = generate_dataset(frequency="monthly", extra_dims=dims, random=False)
        self._ds = self._subset_grid(data)

    for name, method in [
        ("_find_remote_data", find_remote_data),
        ("_subset_remote_data", lambda self: None),
        ("_get_download_size", lambda self: self._ds.nbytes),
        ("_download_remote_data", lambda self: None),
        ("_open_temp_data", lambda self: None),
        ("_process_data", lambda self: None),
    ]:
        monkeypatch.setattr(request_class, name, method)


def test_retrieve_named_subset_and_keep_adopted_file(dialog, monkeypatch, run_async):
    """Save the requested data as climdata does and keep them while in use."""
    provider_started = threading.Event()
    finish_provider = threading.Event()
    captured = {}
    # A name that is not a safe file name, or safe to show as HTML.
    location = "../../<b>Oxford</b>, United Kingdom"

    def find(request):
        captured.update(request._subset)
        request._report_progress("Finding data on the server...")
        provider_started.set()
        assert finish_provider.wait(10)

    _fake_source(monkeypatch, LENS2, find)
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
    dialog._realizations.value = [3, 1]
    received = []
    dialog._on_open = _receive(received)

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

    run_async(retrieve())
    # The address found is shown so the user can check it is the intended place.
    assert dialog._status.value == f"Climate data ready. Location found: {address}."
    assert not dialog._prepare.disabled
    assert not dialog._cancel.visible and not dialog._progress_bar.visible
    assert captured["locations"] == [location]
    assert captured["lats"] == [51.75]
    assert captured["lons"] == [-1.25]
    result = dialog._result
    assert result is not None
    requested = {key: value for key, value in captured.items() if value is not None}
    # One file per realization, named as get_climate_data names them.
    file_names = climdata.get_climate_data_file_names(
        "lens2", "monthly", subset=requested
    )
    assert [path.name for path in result.paths] == file_names
    directory = result.paths[0].parent
    assert directory.name.startswith("climepi-retrieval-")
    assert sorted(child.name for child in directory.iterdir()) == sorted(file_names)
    # Data kept for the session only can be exported to a folder.
    assert dialog._export_button.visible

    dialog._use_result()
    dataset, files = received[0]
    label, source = files.name, files.source
    assert files is result
    # The source records the retrieval, to repeat it in a notebook.
    assert source == retrieval.RetrievedSource("lens2", "monthly", requested)
    assert source.save_dir is None
    try:
        assert label == f"LENS2 · {location} · 2020–2024 · monthly"
        assert dialog._filename.object == (
            "LENS2 · ../../&lt;b&gt;Oxford&lt;/b&gt;, United Kingdom · 2020–2024 · "
            "monthly"
        )
        dialog.close()
        assert directory.is_dir()
        assert dataset.location.item() == location
        assert dataset.location.attrs["geocoded_address"] == address
        # The realizations are in the order requested, as get_climate_data gives them.
        assert dataset.realization.values.tolist() == [3, 1]
        npt.assert_allclose(dataset.temperature.compute(), 1)
    finally:
        dataset.close()
        dataset.close()  # a repeated close must not release the files twice
    assert not directory.exists()


def test_retry_after_provider_failure_and_retire_unused_subset(
    dialog, monkeypatch, run_async
):
    """Allow a provider retry and release the files when an adoption is rejected."""

    def time_out(self, **_kwargs):
        raise climdata.SubsetPendingError(
            "source still processing", ["https://files.isimip.org/api/v2/1"]
        )

    _fake_source(monkeypatch, ISIMIP)
    monkeypatch.setattr(ISIMIP, "_subset_remote_data", time_out)
    dialog._source.value = "isimip"
    dialog._longitude.value = 1
    dialog._latitude.value = 52
    run_async(dialog._retrieve())
    assert dialog._status.value.endswith(
        "Check progress at:\nhttps://files.isimip.org/api/v2/1"
    )
    assert not dialog._prepare.disabled

    monkeypatch.undo()
    _fake_source(monkeypatch, ISIMIP)
    run_async(dialog._retrieve())
    assert dialog._status.value == "Climate data ready."
    assert dialog._result is not None
    directory = dialog._result.paths[0].parent

    def reject(files, done):
        raise RuntimeError("other job active")

    dialog._on_open = reject
    dialog._use_result()
    assert "Could not load these data" in dialog._status.value
    assert not dialog._use.disabled
    dialog.close()
    assert not directory.exists()


def test_editing_selection_invalidates_previous_download(
    dialog, monkeypatch, run_async
):
    """A failed replacement request cannot export the old selection."""
    _fake_source(monkeypatch, LENS2)
    dialog._longitude.value = 1
    dialog._latitude.value = 52
    run_async(dialog._retrieve())
    assert dialog._result is not None
    previous_directory = dialog._result.paths[0].parent
    assert dialog._actions.visible

    dialog._longitude.value = 2
    assert dialog._use.disabled
    assert not previous_directory.exists()

    def fail(self, **_kwargs):
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(LENS2, "open_remote", fail)
    run_async(dialog._retrieve())
    assert "Climate retrieval failed" in dialog._status.value
    assert dialog._result is None
    assert not dialog._export_button.visible
    assert not dialog._actions.visible


@pytest.mark.parametrize("source,full", [("lens2", "folder"), ("isimip", "temporary")])
def test_subset_too_large_for_disk(
    dialog, monkeypatch, tmp_path, source, full, run_async
):
    """
    Test refusing a selection larger than the free disk space before retrieving it.

    Data are checked against the space in the folder they are saved in, and source files
    that are first downloaded against the space for temporary files.
    """
    _fake_source(monkeypatch, climdata.DATA_SOURCES[source])

    def disk_usage(path):
        is_full = (path == tmp_path) == (full == "folder")
        return SimpleNamespace(free=8 if is_full else 1024**4)

    monkeypatch.setattr(retrieval.shutil, "disk_usage", disk_usage)
    dialog._source.value = source
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)
    run_async(dialog._retrieve())
    place = f"in {tmp_path}" if full == "folder" else "for temporary files"
    assert dialog._status.value == (
        f"This selection needs about 0 MB, more than the 0 MB free {place}. Choose "
        "fewer years, scenarios, models or realizations, or a smaller area."
    )
    assert dialog._status.tone == "warning"
    assert dialog._result is None
    assert not dialog._actions.visible
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "source,known", [("lens2", True), ("isimip", True), ("isimip", False)]
)
@pytest.mark.parametrize("answer", ["continue", "cancel"])
def test_large_subset_waits_for_user(
    dialog, monkeypatch, source, known, answer, run_async
):
    """
    Test asking before retrieving a large selection, or one of unknown size.

    Nothing is saved until the user continues.
    """
    request_class = climdata.DATA_SOURCES[source]
    _fake_source(monkeypatch, request_class)
    monkeypatch.setattr(retrieval, "_LARGE_SUBSET_BYTES", 8)
    if not known:
        monkeypatch.setattr(request_class, "_get_download_size", lambda self: None)
    dialog._source.value = source
    dialog._longitude.value, dialog._latitude.value = 1, 52

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        for _ in range(100):
            await asyncio.sleep(0.1)
            if dialog._continue.visible:
                break
        assert dialog._status.value == (
            "This selection needs about 0 MB, so retrieving it, and plotting it in the "
            "app, may be slow. Continue?"
            if known
            else "The source does not give the size of this selection, so retrieving "
            "it may be slow. Continue?"
        )
        assert dialog._status.tone == "warning"
        assert not dialog._progress_bar.visible
        save.assert_not_called()
        if answer == "continue":
            dialog._continue.clicks += 1
        else:
            dialog._cancel.clicks += 1
        assert not dialog._continue.visible
        await task

    with patch.object(
        request_class, "save", autospec=True, side_effect=request_class.save
    ) as save:
        run_async(retrieve())
    if answer == "continue":
        save.assert_called_once()
        assert dialog._status.value == (
            "Climate data ready. Plots of data this large may be slow."
        )
        assert dialog._result.large
        assert all(path.is_file() for path in dialog._result.paths)
    else:
        save.assert_not_called()
        assert dialog._status.value == "Retrieval canceled."
        assert dialog._result is None


def test_save_to_folder(dialog, monkeypatch, tmp_path, run_async):
    """
    Test saving data to a folder, where they are kept and opened again.

    The data are saved as get_climate_data saves them, so that it opens them rather
    than retrieving them again, as does a retrieval of the same selection.
    """
    _fake_source(monkeypatch, LENS2)
    (tmp_path / ".DS_Store").write_text("hidden files are ignored")
    dialog._longitude.value, dialog._latitude.value = 1, 52
    assert not dialog._folder_fields.visible
    dialog._save_to.value = "folder"
    assert dialog._folder_fields.visible
    dialog._folder.value = f' "{tmp_path}" '
    run_async(dialog._retrieve())
    assert dialog._status.value == f"Climate data saved to {tmp_path}."
    result = dialog._result
    assert result.directory is None
    # Data saved to a folder need no export.
    assert not dialog._export_button.visible
    source = result.source
    assert source.save_dir == str(tmp_path)
    file_names = climdata.get_climate_data_file_names(
        "lens2", "monthly", subset=source.subset
    )
    assert result.paths == [tmp_path / file_name for file_name in file_names]
    received = []
    dialog._on_open = _receive(received)
    dialog._use_result()
    [(dataset, _files)] = received
    with patch.object(LENS2, "_find_remote_data", autospec=True) as find:
        # The notebook's code opens the saved files, as does retrieving them again.
        with climdata.get_climate_data(
            "lens2", "monthly", subset=source.subset, save_dir=source.save_dir
        ) as expected:
            xrt.assert_identical(dataset.compute(), expected.compute())
        dataset.close()
        dialog._longitude.value = 2
        dialog._longitude.value = 1
        run_async(dialog._retrieve())
    find.assert_not_called()
    assert (
        dialog._status.value == f"Opened the climate data already saved in {tmp_path}."
    )
    assert dialog._result.already_saved
    dialog.close()
    assert all(path.exists() for path in result.paths)  # kept after the session


@pytest.mark.parametrize("answer", ["continue", "cancel"])
def test_save_to_folder_with_other_files(
    dialog, monkeypatch, tmp_path, answer, run_async
):
    """Test asking before saving data in a folder with other files in it."""
    _fake_source(monkeypatch, LENS2)
    (tmp_path / "notes.txt").write_text("other files")
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._realizations.value = [0, 1]
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        for _ in range(100):
            await asyncio.sleep(0.1)
            if dialog._continue.visible:
                break
        assert dialog._status.value == (
            f"{tmp_path} already contains other files. Save the 2 files of this "
            "selection alongside them?"
        )
        if answer == "continue":
            dialog._continue.clicks += 1
        else:
            dialog._cancel.clicks += 1
        await task

    with patch.object(
        LENS2,
        "_find_remote_data",
        autospec=True,
        side_effect=LENS2._find_remote_data,
    ) as find:
        run_async(retrieve())
    names = sorted(child.name for child in tmp_path.iterdir())
    if answer == "continue":
        assert dialog._status.value == f"Climate data saved to {tmp_path}."
        assert names == sorted(
            ["notes.txt", *(path.name for path in dialog._result.paths)]
        )
    else:
        # Nothing is retrieved before the user answers.
        find.assert_not_called()
        assert dialog._status.value == "Retrieval canceled."
        assert names == ["notes.txt"]


def test_check_folder_questions(tmp_path):
    """
    Test the questions asked before saving files in a folder.

    The app asks before saving one file alongside other files, and before replacing
    some of a selection's files (which may have been edited) by retrieving it again.
    """
    asked = []
    (tmp_path / "other.nc").touch()
    progress = SimpleNamespace(confirm=asked.append)
    assert not retrieval._check_folder(tmp_path, ["data.nc"], progress)
    assert asked == [
        f"{tmp_path} already contains other files. Save the file of this selection "
        "alongside them?"
    ]
    (tmp_path / "data.nc").touch()
    assert retrieval._check_folder(tmp_path, ["data.nc"], progress)
    assert len(asked) == 1
    assert not retrieval._check_folder(tmp_path, ["data.nc", "more.nc"], progress)
    assert asked[1:] == [
        f"{tmp_path} already contains 1 of the 2 files of this selection. Retrieve "
        "the selection again, replacing them?"
    ]


def test_failed_save_to_folder_leaves_no_file(dialog, monkeypatch, tmp_path, run_async):
    """A retrieval that fails while saving to a folder leaves no partial file."""

    def fail(*_args, **_kwargs):
        raise RuntimeError("Connection lost")

    _fake_source(monkeypatch, LENS2)
    monkeypatch.setattr(data_request_class, "_compute_with_progress", fail)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)
    run_async(dialog._retrieve())
    assert dialog._status.tone == "danger"
    # Windows cannot remove a partial file that the stopped write still holds open,
    # but it is never named as complete data.
    left = [path.name for path in tmp_path.iterdir()]
    assert all(name.startswith(".") and name.endswith(".part") for name in left)
    if sys.platform != "win32":
        assert left == []


@pytest.mark.parametrize(
    "folder,message",
    [("  ", "Enter or choose a folder"), ("missing", "There is no folder at")],
)
def test_save_folder_validation(
    dialog, monkeypatch, tmp_path, folder, message, run_async
):
    """
    Test that a missing or empty folder is explained before retrieving.

    The folder is checked in a worker thread, as slow drives would otherwise hold up
    the event loop.
    """
    monkeypatch.chdir(tmp_path)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = folder
    threads = []
    check = retrieval.check_save_folder

    def record(path):
        threads.append(threading.current_thread())
        return check(path)

    with patch.object(retrieval, "check_save_folder", side_effect=record):
        run_async(dialog._retrieve())
    assert dialog._status.value.startswith(message)
    assert dialog._status.tone == "warning"
    assert all(thread.name.startswith("asyncio") for thread in threads)
    assert len(threads) == (folder != "  ")


def test_save_to_folder_needs_local_files(tmp_path):
    """
    Test that saving to a folder is only possible with local files enabled.

    The folder fields are left out of the page, and a folder set in them anyway (as a
    browser could) is ignored. Data are then kept for the session only, and cannot be
    exported, so the notebook retrieves them again.
    """
    dialog = retrieval.ClimateDownload(lambda *_: None)
    page = dialog.modal.select()
    assert dialog._save_to not in page
    assert dialog._folder not in page
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)
    dialog._longitude.value = -1.25
    dialog._latitude.value = 51.75
    assert dialog._request().folder is None
    assert dialog._export is None
    intro = dialog.modal[0][1].object
    assert intro.endswith(
        "Each retrieval is limited to 2 GB, and each session to 5 GB. The data are "
        "kept for this session only, so the notebook downloaded from the app retrieves "
        "them again when it runs."
    )
    dialog.close()
    # Without an export, data saved to folders are still opened by the notebook.
    dialog = retrieval.ClimateDownload(lambda *_: None, allow_folders=True)
    assert dialog._save_to in dialog.modal.select()
    assert dialog.modal[0][1].object.endswith("without retrieving them again.")
    assert "limited" not in dialog.modal[0][1].object
    dialog.close()


@pytest.fixture
def limited_dialog(monkeypatch):
    """Create and release the retrieval dialog of an app without local files."""
    picker = retrieval.ClimateDownload(lambda *_: None)
    assert picker._limits is retrieval.RETRIEVAL_LIMITS
    # Limited apps never ask a question, which nobody might answer.
    monkeypatch.setattr(
        retrieval._RetrievalProgress, "confirm", MagicMock(side_effect=AssertionError)
    )
    picker._longitude.value, picker._latitude.value = 1, 52
    yield picker
    picker.close()
    # Every retrieval has given up its slot.
    slots = retrieval._RETRIEVAL_SLOTS
    free = [slots.acquire(blocking=False) for _ in range(3)]
    slots.release(2)
    assert free == [True, True, False]


def test_retrieval_limits():
    """Test describing the limits of apps without local files."""
    assert retrieval.RETRIEVAL_LIMITS.description == (
        "2 GB per retrieval, 5 GB per session, 2 retrievals at once and 30 minutes per "
        "retrieval"
    )


@pytest.mark.parametrize(
    "source,download,message",
    [
        ("lens2", 0, "This selection needs about 0 MB, more than this app's limit of"),
        ("isimip", 9, "This selection needs about 0 MB, more than this app's limit of"),
        ("isimip", None, "The source does not give the size of this selection"),
    ],
)
def test_size_limit(limited_dialog, monkeypatch, source, download, message, run_async):
    """
    Test refusing selections over the limit, or of unknown size, without asking.

    The larger of the sizes to download and to save counts, where both are known.
    """
    dialog = limited_dialog
    request_class = climdata.DATA_SOURCES[source]
    _fake_source(monkeypatch, request_class)
    monkeypatch.setattr(request_class, "_get_download_size", lambda self: download)
    save = MagicMock()
    monkeypatch.setattr(request_class, "save", save)
    dialog._limits = retrieval.RetrievalLimits(size=8)
    dialog._source.value = source
    run_async(dialog._retrieve())
    assert dialog._status.value.startswith(message)
    assert dialog._status.tone == "warning"
    assert dialog._result is None
    save.assert_not_called()


def test_session_limit(limited_dialog, monkeypatch, run_async):
    """
    Test that data still kept by the session count towards its limit.

    They count while the app uses them, after the dialog stops offering them, and no
    longer once their files are removed.
    """
    dialog = limited_dialog
    _fake_source(monkeypatch, LENS2)
    received = []
    dialog._on_open = _receive(received)
    run_async(dialog._retrieve())
    assert dialog._status.value == "Climate data ready."
    dialog._use_result()
    [(dataset, files)] = received
    size = sum(path.stat().st_size for path in files.paths)
    assert retrieval._size_on_disk(dialog._retrieved) == size
    dialog._limits = retrieval.RetrievalLimits(session_size=size + 8)
    dialog._longitude.value = 2
    run_async(dialog._retrieve())
    assert dialog._status.value == (
        "This selection needs about 0 MB, and the data already retrieved in this "
        "session take up 0 MB. Together they are over this app's limit of 0 MB per "
        "session. Choose a smaller selection, or remove datasets from the session "
        "first."
    )
    assert dialog._status.tone == "warning"
    dataset.close()
    assert retrieval._size_on_disk(dialog._retrieved) == 0
    run_async(dialog._retrieve())
    assert dialog._status.value == "Climate data ready."


@pytest.mark.parametrize("limit", ["size", "session_size"])
def test_actual_size_limit(limited_dialog, monkeypatch, limit, run_async):
    """
    Test refusing data that are over a limit once saved, although estimated to be under.

    ISIMIP only gives the size of compressed files. The files are removed.
    """
    dialog = limited_dialog
    isimip = climdata.DATA_SOURCES["isimip"]
    directories = []
    _fake_source(
        monkeypatch, isimip, lambda request: directories.append(request._save_dir)
    )
    monkeypatch.setattr(isimip, "_get_download_size", lambda self: 1)
    dialog._source.value = "isimip"
    dialog._limits = retrieval.RetrievalLimits(**{limit: 8})
    run_async(dialog._retrieve())
    assert "this app's limit of 0 MB per " in dialog._status.value
    assert dialog._status.tone == "warning"
    assert dialog._result is None
    assert len(directories) == 1 and not directories[0].exists()


def test_size_on_disk_unavailable_file(tmp_path):
    """Test that files that cannot be read (e.g. being removed) are not counted."""
    path = tmp_path / "data.nc"
    path.write_bytes(b"data")
    results = [SimpleNamespace(paths=[path, tmp_path / "removed.nc"])]
    assert retrieval._size_on_disk(results) == 4
    with patch.object(type(path), "stat", side_effect=PermissionError):
        assert retrieval._size_on_disk(results) == 0


def test_simultaneous_limit(limited_dialog, dialog, monkeypatch, run_async):
    """
    Test refusing a retrieval while the server's two others run.

    It is refused before contacting any server. Apps with local files are not limited.
    """
    found = []
    _fake_source(monkeypatch, LENS2, found.append)
    slots = retrieval._RETRIEVAL_SLOTS
    with slots, slots:
        run_async(limited_dialog._retrieve())
        assert limited_dialog._status.value == (
            "Other users of the app are retrieving data. Try again in a few minutes."
        )
        assert limited_dialog._status.tone == "warning"
        assert found == []
        dialog._longitude.value, dialog._latitude.value = 1, 52
        run_async(dialog._retrieve())
        assert dialog._status.value == "Climate data ready."
    run_async(limited_dialog._retrieve())
    assert limited_dialog._status.value == "Climate data ready."


@pytest.mark.parametrize("step", ["_find_remote_data", "open"])
@pytest.mark.parametrize("reason", ["time", "cancel", "error"])
def test_stopped_retrieval_releases_slot(
    limited_dialog, monkeypatch, reason, step, run_async
):
    """
    Test stopping a retrieval at the time limit, or if it is canceled or fails.

    It should be stopped even if this happens in the last step, opening the saved data.
    Its files are removed, and its slot is released (as the fixture checks).
    """
    dialog = limited_dialog
    directories = []

    def run_step(request):
        directories.append(request._save_dir)
        assert not retrieval._RETRIEVAL_SLOTS.acquire(blocking=False)
        if reason == "time":
            dialog._progress._start -= 30 * 60
        elif reason == "cancel":
            dialog._progress.cancel()
        else:
            raise RuntimeError("source unavailable")
        return original(request)

    _fake_source(monkeypatch, LENS2)
    original = getattr(LENS2, step)
    monkeypatch.setattr(LENS2, step, run_step)
    with retrieval._RETRIEVAL_SLOTS:
        run_async(dialog._retrieve())
    message, tone = {
        "time": (
            "The retrieval was stopped, as it took longer than this app's limit of 30 "
            "minutes. Choose fewer years, scenarios, models or realizations, or a "
            "smaller area.",
            "warning",
        ),
        "cancel": ("Retrieval canceled.", "neutral"),
        "error": (
            "Climate retrieval failed. Check the source and selection, then try again.",
            "danger",
        ),
    }[reason]
    assert (dialog._status.value, dialog._status.tone) == (message, tone)
    assert dialog._result is None
    assert len(directories) == 1 and not directories[0].exists()


def test_save_folder_root(monkeypatch, tmp_path, make_link, run_async):
    """
    Test that retrieved data are only saved in the folder that local files are limited to.

    A relative folder is taken from it. A folder outside it, or a link at the name of
    one of the selection's files leading out of it, is refused before contacting any
    server, with the same message whether or not what it leads to exists.
    """
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "data.nc").write_text("other data")
    found = []
    _fake_source(monkeypatch, LENS2, found.append)
    dialog = retrieval.ClimateDownload(
        lambda *_: None, allow_folders=True, on_export=_export_now, root=root
    )
    try:
        assert dialog._folder._input.placeholder == f"Path of a folder in {root}"
        assert dialog._export._folder._input.placeholder == (
            f"Path of a folder in {root}"
        )
        dialog._longitude.value, dialog._latitude.value = 1, 52
        dialog._save_to.value = "folder"
        refused = (
            f"The app can only use files and folders in {root}; links from there to "
            "other places are not allowed."
        )
        checked = []
        with patch.object(retrieval, "check_save_folder", side_effect=checked.append):
            for folder in ("../outside", "../missing", str(tmp_path)):
                dialog._folder.value = folder
                run_async(dialog._retrieve())
                assert dialog._status.value == refused
                assert dialog._status.tone == "warning"
        assert not checked
        dialog._folder.value = "results"
        request = dialog._request()
        assert request.folder == root / "results"
        [file_name] = climdata.get_climate_data_file_names(
            "lens2", request.frequency, request.subset
        )
        link = root / "results" / file_name
        for target in (tmp_path / "outside" / "data.nc", tmp_path / "outside" / "x.nc"):
            make_link(link, target)
            run_async(dialog._retrieve())
            assert dialog._status.value == refused
            link.unlink()
        assert not found
        run_async(dialog._retrieve())
        assert dialog._status.value == f"Climate data saved to {root / 'results'}."
        assert dialog._result.paths == [link]
    finally:
        dialog.close()


def test_unwritable_save_folder(dialog, tmp_path, run_async):
    """Test that a folder the app cannot write to is explained before retrieving."""
    dialog._longitude.value, dialog._latitude.value = 1, 52
    dialog._save_to.value = "folder"
    dialog._folder.value = str(tmp_path)
    with patch.object(local_files.os, "access", return_value=False):
        run_async(dialog._retrieve())
    assert dialog._status.value == f"The app cannot save files in {tmp_path}."
    assert dialog._status.tone == "warning"


def test_retrieval_os_error_explained(dialog, monkeypatch, run_async):
    """Test that a failure to read or write data (e.g. a full disk) is explained."""

    def fail(self, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(LENS2, "open_remote", fail)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    run_async(dialog._retrieve())
    assert dialog._status.value == (
        "The data could not be retrieved or saved: [Errno 28] No space left on device"
    )
    assert dialog._status.tone == "danger"


def test_place_search_unavailable(dialog, monkeypatch, run_async):
    """Test that an unavailable place search is explained."""

    def geocode(_name, **_kwargs):
        raise GeocoderUnavailable("Service down")

    monkeypatch.setattr(app_components, "geocode", geocode)
    dialog._geometry.value = "place"
    dialog._place.value = "Oxford"
    run_async(dialog._retrieve())
    assert dialog._status.value.startswith("The place search is unavailable")
    assert "or enter coordinates" in dialog._status.value


def test_retrieve_coordinates_as_place(dialog, monkeypatch, run_async):
    """Test entering coordinates as a place, for which no address is recorded."""
    _fake_source(monkeypatch, LENS2)
    dialog._geometry.value = "place"
    dialog._place.value = "51.75, -1.25"
    received = []
    dialog._on_open = _receive(received)
    run_async(dialog._retrieve())
    assert dialog._status.value == "Climate data ready."
    dialog._use_result()
    dataset, files = received[0]
    assert (files.source.subset["lats"], files.source.subset["lons"]) == (
        [51.75],
        [-1.25],
    )
    assert "geocoded_address" not in dataset.location.attrs
    dataset.close()


def test_save_folder_locked_while_retrieving(dialog):
    """Test that the folder cannot be changed or chosen while retrieving."""
    dialog._set_working(True)
    assert dialog._folder._input.disabled and dialog._folder._button.disabled
    dialog._set_working(False)
    assert not dialog._folder._input.disabled and not dialog._folder._button.disabled


@pytest.mark.parametrize(
    "size,text",
    [(5 * 1024**2, "5 MB"), (3 * 1024**3 // 2, "1.5 GB"), (2 * 1024**3, "2 GB")],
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
        with pytest.raises(retrieval._RetrievalCanceled):
            waiting.result(timeout=10)
    with pytest.raises(retrieval._RetrievalCanceled):
        progress.confirm("Too late?")


def test_use_result_explains_rejected_subset(dialog, monkeypatch, run_async):
    """The app's reason for rejecting a subset is shown to the user."""
    _fake_source(monkeypatch, LENS2)
    dialog._longitude.value = 1
    dialog._latitude.value = 52
    run_async(dialog._retrieve())
    assert dialog._result is not None
    directory = dialog._result.paths[0].parent

    def busy(files, done):
        raise ValueError("Wait for the current operation to finish and try again.")

    dialog._on_open = busy
    dialog._use_result()
    assert dialog._status.value == (
        "Could not use these data in the app: "
        "Wait for the current operation to finish and try again."
    )
    dialog.close()
    assert not directory.exists()


def test_use_result_in_background(dialog, monkeypatch, run_async):
    """
    Test using retrieved data, which the app opens in the background.

    The selection, and so the files, are kept until the app uses or refuses the data,
    and the dialog closes once they are used.
    """
    _fake_source(monkeypatch, LENS2)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    run_async(dialog._retrieve())
    pending = []
    dialog._on_open = lambda files, done: pending.append(done)
    locked = (dialog._prepare, dialog._use, dialog._longitude, dialog._export_button)
    dialog.modal.show()
    dialog._use_result()
    assert dialog._status.value == "Opening the data..."
    assert all(widget.disabled for widget in locked)
    # Nothing else starts meanwhile.
    dialog._use_result()
    run_async(dialog._retrieve())
    assert len(pending) == 1
    pending.pop()(ValueError("Climate data must have a nonempty time coordinate."))
    assert dialog._status.value == (
        "Could not use these data in the app: Climate data must have a nonempty time "
        "coordinate."
    )
    assert dialog.modal.open
    assert not any(widget.disabled for widget in locked)
    dialog._use_result()
    pending.pop()(None)
    assert not dialog.modal.open
    assert dialog._status.value == ""


def test_request_validation(dialog, run_async):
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
    run_async(dialog._retrieve())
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
def test_unavailable_subset(
    dialog, monkeypatch, geocode_error, data, message, run_async
):
    """Test that a place that cannot be found, or an empty subset, is explained."""

    def geocode(_name, **_kwargs):
        if geocode_error:
            raise ValueError("Could not geocode query")
        return SimpleNamespace(latitude=0, longitude=0, address="Null Island")

    monkeypatch.setattr(app_components, "geocode", geocode)
    monkeypatch.setattr(LENS2, "open_remote", lambda self: data)
    dialog._geometry.value = "place"
    dialog._place.value = "Nowhere"
    run_async(dialog._retrieve())
    assert message in dialog._status.value
    assert dialog._result is None


@pytest.mark.parametrize("canceled", [True, False])
def test_close_during_retrieval(dialog, monkeypatch, canceled, run_async):
    """Test that closing the session cancels a retrieval, or removes its subset."""
    started, release = threading.Event(), threading.Event()
    outcomes = []
    prepare = retrieval._prepare_download

    def prepare_download(request, progress, root, limits, earlier):
        started.set()
        assert release.wait(10)
        if not canceled:
            # A retrieval that reports no more steps still finishes.
            progress = retrieval._RetrievalProgress()
        try:
            result = prepare(request, progress, root, limits, earlier)
        except retrieval._RetrievalCanceled:
            outcomes.append("canceled")
            raise
        outcomes.append(result.paths[0])
        return result

    monkeypatch.setattr(retrieval, "_prepare_download", prepare_download)
    _fake_source(monkeypatch, LENS2)
    dialog._latitude.value, dialog._longitude.value = 52, 1

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        assert await asyncio.to_thread(started.wait, 10)
        dialog.close()
        release.set()
        await task

    run_async(retrieve())
    assert dialog._result is None
    if canceled:
        assert outcomes == ["canceled"]
    else:
        assert not outcomes[0].exists()


def test_cancel_retrieval(dialog, monkeypatch, run_async):
    """Test canceling a retrieval at its next step, and removing its files."""
    started, release = threading.Event(), threading.Event()
    directories = []

    def open_remote(self):
        directories.append(self._save_dir)
        started.set()
        assert release.wait(10)
        self._report_progress("Downloading data...", 0.5)

    monkeypatch.setattr(LENS2, "open_remote", open_remote)
    dialog._latitude.value, dialog._longitude.value = 52, 1
    dialog._cancel_retrieval()  # nothing to cancel

    async def retrieve():
        task = asyncio.create_task(dialog._retrieve())
        assert await asyncio.to_thread(started.wait, 10)
        dialog._cancel.clicks += 1
        assert dialog._cancel.disabled
        assert dialog._status.value.startswith("Canceling after the current step...")
        assert dialog._progress_bar.value == -1
        release.set()
        await task

    run_async(retrieve())
    assert dialog._status.value == "Retrieval canceled."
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
    assert progress.summary()[0].startswith("Canceling after the current step...")
    with pytest.raises(retrieval._RetrievalCanceled):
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


def test_stale_message_replaced(dialog, run_async):
    """
    Test that a message about the previous selection stays until the next click.

    A field changes when it loses focus, as the next click starts, so clearing the
    message then would move the button clicked.
    """
    run_async(dialog._retrieve())
    assert dialog._status.value.startswith("Enter latitude")
    dialog._geometry.value = "place"
    assert dialog._status.value.startswith("Enter latitude")
    run_async(dialog._retrieve())
    assert dialog._status.value == "Enter a place name."


def test_points_named_by_coordinates(dialog):
    """
    Test that points requested by their coordinates are named by them.

    The names are not rounded, since they name the files saved, so that points close
    together are not saved to the same files.
    """
    dialog._latitude.value = 51.75
    file_names = []
    for longitude in (-1.25, -1.2549):
        dialog._longitude.value = longitude
        request = dialog._request()
        file_names.append(
            climdata.get_climate_data_file_names(
                request.source.data_source, request.frequency, request.subset
            )
        )
    assert request.area == "51.75° N, 1.2549° W"
    assert set(file_names[0]).isdisjoint(file_names[1])
    assert all("_51.75_N,_1.2549_W_" in name for name in file_names[1])


@pytest.mark.parametrize(
    "subset,area",
    [
        (
            {"locations": ["33.9° S, 151.2° E"], "lats": [-33.9], "lons": [151.2]},
            "33.9° S, 151.2° E",
        ),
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
    request = retrieval._SubsetRequest(LENS2, "monthly", {"years": [2020], **subset})
    assert request.area == area
    assert request.name == f"LENS2 · {area} · 2020 · monthly"


def test_export_retrieved_data(dialog, monkeypatch, tmp_path, run_async):
    """
    Test exporting data retrieved to the temporary folder.

    The files are moved to the folder, where the app opens them, and the dialog is
    locked while they are moved.
    """
    _fake_source(monkeypatch, LENS2)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    run_async(dialog._retrieve())
    result = dialog._result
    directory = result.paths[0].parent
    names = [path.name for path in result.paths]
    assert dialog._export_button.visible and not dialog._export.panel.visible
    dialog._export_button.clicks += 1
    assert dialog._export.panel.visible and not dialog._export_button.visible
    locked = []

    def export(files, folder, done):
        locked.append(
            [
                widget.disabled
                for widget in (dialog._prepare, dialog._use, dialog._longitude)
            ]
        )
        # Nothing else starts while the files are moved.
        run_async(dialog._retrieve())
        dialog._use_result()
        _export_now(files, folder, done)

    dialog._export._export = export
    received = []
    dialog._on_open = _receive(received)
    dialog._export._folder.value = str(tmp_path)
    run_async(dialog._export._move())
    assert locked == [[True, True, True]]
    assert received == []
    assert not any(
        widget.disabled for widget in (dialog._prepare, dialog._use, dialog._longitude)
    )
    assert dialog._status.value.startswith(f"Climate data moved to {tmp_path}.")
    assert dialog._status.tone == "success"
    assert not dialog._export.panel.visible and not dialog._export_button.visible
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(names)
    assert not directory.exists()
    assert result.source.save_dir == str(tmp_path)
    dialog._use_result()
    dataset, files = received[0]
    assert files is result and files.source.save_dir == str(tmp_path)
    dataset.close()
    # A new selection does not offer the exported data.
    dialog._longitude.value = 2
    assert dialog._result is None
    dialog.close()
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(names)


@pytest.mark.parametrize("form_shown", [False, True])
def test_editing_field_keeps_footer_in_place(
    dialog, monkeypatch, tmp_path, form_shown, run_async
):
    """
    Test that editing a field after a result keeps the footer's widgets in place.

    A field changes when it loses focus, as the next click starts, so the footer
    keeps its height, which would otherwise move the button clicked. The actions for
    the previous result are disabled, and cleared once Retrieve data is selected.
    """
    _fake_source(monkeypatch, LENS2)
    dialog._longitude.value, dialog._latitude.value = 1, 52
    run_async(dialog._retrieve())
    directory = dialog._result.paths[0].parent
    if form_shown:
        dialog._show_export()
        dialog._export._folder.value = str(tmp_path)

    def shown():
        # The footer's widgets shown, with their messages.
        widgets = (
            dialog._status,
            dialog._actions,
            dialog._filename,
            dialog._export_button,
            dialog._use,
            dialog._export.panel,
        )
        return [widget.visible for widget in widgets], dialog._status.value

    before = shown()
    dialog._longitude.value = 2
    assert shown() == before
    assert not dialog._prepare.disabled
    assert dialog._result is None and not directory.exists()
    assert dialog._use.disabled and dialog._export_button.disabled
    assert dialog._export._button.disabled and dialog._export._folder.disabled
    dialog._use_result()
    dialog._show_export()  # nothing to export
    assert dialog._export._button.disabled
    assert list(tmp_path.iterdir()) == []

    run_async(dialog._retrieve())
    assert dialog._status.value == "Climate data ready."
    assert not dialog._export.panel.visible
    assert dialog._export_button.visible and not dialog._export_button.disabled
    assert not dialog._use.disabled
