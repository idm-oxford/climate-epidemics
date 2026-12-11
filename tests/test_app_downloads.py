"""Unit tests for the _downloads module of the app subpackage."""

import asyncio
import io
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import xarray as xr
import xarray.testing as xrt

from climepi.app import _downloads as downloads
from climepi.app._notebook import RetrievedSource

_SOURCE = RetrievedSource("lens2", "monthly", {"years": [2020]})


def _run_async(coroutine):
    # Playwright keeps its own loop running in the main thread.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def _retrieved(names=("a.nc", "b.nc"), source=_SOURCE, name="subset"):
    # Retrieved data in a temporary directory, one file per realization.
    directory = TemporaryDirectory()
    paths = []
    for realization, file_name in enumerate(names):
        path = Path(directory.name) / file_name
        xr.Dataset(
            {"temperature": ("realization", [float(realization)])},
            coords={"realization": [realization]},
        ).to_netcdf(path)
        paths.append(path)
    return downloads.RetrievedData(paths, name, source, directory=directory)


def test_open_dataset_in_requested_order():
    """Test that files are opened in the order requested, as climdata opens them."""
    directory = TemporaryDirectory()
    paths = []
    for scenario in ("ssp245", "sai15"):
        for realization in (8, 0):
            path = Path(directory.name) / f"{scenario}_{realization}.nc"
            xr.Dataset(
                {"temperature": (("scenario", "realization"), [[realization]])},
                coords={"scenario": [scenario], "realization": [realization]},
            ).to_netcdf(path)
            paths.append(path)
    subset = {"scenarios": ["ssp245", "sai15"], "realizations": [8, 0]}
    source = RetrievedSource("arise", "monthly", subset)
    result = downloads.RetrievedData(paths, "subset", source, directory=directory)
    with result.open_dataset() as dataset:
        xrt.assert_identical(
            dataset.compute(),
            xr.Dataset(
                {"temperature": (("scenario", "realization"), [[8, 0], [8, 0]])},
                coords={"scenario": ["ssp245", "sai15"], "realization": [8, 0]},
            ),
        )
    result.retire()
    assert not Path(directory.name).exists()


def test_open_dataset_failure_releases_files():
    """Test that files which cannot be read do not stay in use."""
    directory = TemporaryDirectory()
    path = Path(directory.name) / "subset.nc"
    time = xr.date_range("2020-01-01", periods=2, freq="YS")
    xr.Dataset(
        {"time_bnds": (("time", "bnds"), [[time[0], time[1]]] * 2)},
        coords={"time": time},
    ).to_netcdf(path)
    result = downloads.RetrievedData([path], "subset", _SOURCE, directory=directory)
    with (
        patch.object(xr.DataArray, "load", side_effect=OSError("unreadable")),
        pytest.raises(OSError, match="unreadable"),
    ):
        result.open_dataset()
    # Files without the data requested are closed once found to be so.
    source = RetrievedSource("lens2", "monthly", {"locations": ["Oxford"]})
    other = downloads.RetrievedData([path], "subset", source, directory=directory)
    with pytest.raises(KeyError, match="location"):
        other.open_dataset()
    other.retire()
    result.retire()
    assert not path.exists()


def test_open_dataset_keeps_files_retired_meanwhile():
    """
    Test that files retired while they are opened are kept until the data are closed.

    The app opens retrieved data on a worker thread, while the dialog may retire them.
    """
    result = _retrieved()
    directory = Path(result.paths[0].parent)
    open_netcdf = downloads.open_netcdf

    def retire_then_open(paths, on_close=None):
        result.retire()
        return open_netcdf(paths, on_close=on_close)

    with patch.object(downloads, "open_netcdf", side_effect=retire_then_open):
        dataset = result.open_dataset()
    assert directory.exists()
    assert dataset.temperature.values.tolist() == [0.0, 1.0]
    dataset.close()
    assert not directory.exists()


def test_export_moves_files_and_keeps_them(tmp_path):
    """
    Test the export method of the RetrievedData class.

    The files are moved to the folder under their names, and kept there once retired,
    and the temporary directory is removed. The datasets opened from the files are
    closed first.
    """
    result = _retrieved()
    directory = Path(result.directory.name)
    dataset = result.open_dataset()
    expected = dataset.compute()
    # The data stay retired, but in use, until they are moved.
    result.retire()
    with patch.object(downloads.shutil, "move", side_effect=shutil.move) as move:
        result.export(tmp_path, [dataset])
    assert [call.args[1] for call in move.call_args_list] == [
        tmp_path / "a.nc",
        tmp_path / "b.nc",
    ]
    assert dataset._close is None  # closed before the files were moved
    assert result.paths == [tmp_path / "a.nc", tmp_path / "b.nc"]
    assert result.directory is None
    assert result.source == RetrievedSource(
        "lens2", "monthly", {"years": [2020]}, save_dir=str(tmp_path)
    )
    assert not directory.exists()
    with result.open_dataset() as reopened:
        xrt.assert_identical(reopened.compute(), expected)
    result.retire()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.nc", "b.nc"]


def test_check_export(tmp_path):
    """Test the check_export method of the RetrievedData class."""
    result = _retrieved(names=("a.nc", "b.nc", "c.nc"))
    result.check_export(tmp_path)
    (tmp_path / "b.nc").write_text("other data")
    with pytest.raises(ValueError, match=r"already has files .* \(b\.nc\)\. The app"):
        result.check_export(tmp_path)
    (tmp_path / "c.nc").write_text("other data")
    with pytest.raises(ValueError, match=r"\(b\.nc and 1 more\)"):
        result.check_export(tmp_path)
    inside = Path(result.directory.name) / "inside"
    inside.mkdir()
    with pytest.raises(ValueError, match="outside the temporary folder"):
        result.check_export(inside)
    # Nothing is moved from a refused folder.
    with pytest.raises(ValueError, match="already has files"):
        result.export(tmp_path)
    assert all(path.exists() for path in result.paths)
    result.retire()
    saved = downloads.RetrievedData(
        [tmp_path / "a.nc"], "subset", RetrievedSource("lens2", "monthly", {}, "/data")
    )
    with pytest.raises(ValueError, match="already saved in /data"):
        saved.check_export(tmp_path)


def test_check_export_root(tmp_path, make_link):
    """
    Test that retrieved data are only exported to the folder local files are limited to.

    A link at the name of one of the files, which a file moved there would follow, is
    refused if it leads out of the folder, whether or not what it leads to exists. The
    export itself checks again, and moves nothing from a refused folder.
    """
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    result = _retrieved()
    result.check_export(root / "data", root)
    refused = "The app can only use files and folders in"
    for folder in (tmp_path / "outside", tmp_path / "missing"):
        with pytest.raises(ValueError, match=refused):
            result.check_export(folder, root)
    for target in (tmp_path / "outside", tmp_path / "outside" / "a.nc"):
        make_link(root / "data" / "a.nc", target)
        with pytest.raises(ValueError, match=refused):
            result.export(root / "data", root=root)
        (root / "data" / "a.nc").unlink()
    assert all(path.exists() for path in result.paths)
    assert not any((tmp_path / "outside").iterdir())
    result.export(root / "data", root=root)
    assert result.paths == [root / "data" / "a.nc", root / "data" / "b.nc"]


@pytest.mark.parametrize("partial", [False, True])
def test_failed_export_moves_files_back(tmp_path, partial):
    """
    Test that the files moved are moved back if one cannot be moved.

    A copy to another drive that stops part way is removed.
    """
    result = _retrieved(names=("a.nc", "b.nc", "c.nc"))
    paths = list(result.paths)
    contents = [path.read_bytes() for path in paths]
    move = shutil.move

    def fail_on_second(source, target):
        if Path(source).name == "b.nc":
            if partial:
                Path(target).write_bytes(b"part")
            raise OSError(28, "No space left on device")
        return move(source, target)

    with (
        patch.object(downloads.shutil, "move", side_effect=fail_on_second),
        pytest.raises(OSError, match="No space left"),
    ):
        result.export(tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert result.paths == paths
    assert [path.read_bytes() for path in paths] == contents
    assert result.source.save_dir is None
    result.retire()
    assert not paths[0].parent.exists()


class _Form:
    """A host of the export form, recording its messages and exports."""

    def __init__(self, error=None, refuse=False):
        self.messages = []
        self.exports = []
        self.done = None
        self._error = error
        self._refuse = refuse

    def report(self, message, tone):
        """Record a message."""
        self.messages.append((message, tone))

    def export(self, files, folder, done):
        """Record an export, which the test finishes by calling done."""
        if self._refuse:
            raise ValueError("Wait for the current operation to finish and try again.")
        self.exports.append((files, folder))
        self.done = done


def test_data_export(tmp_path):
    """
    Test exporting retrieved data with the DataExport form.

    The folder is checked in a worker thread, as slow drives would otherwise hold up
    the event loop.
    """
    host = _Form()
    exported = []
    form = downloads.DataExport(
        host.export, host.report, on_exported=lambda: exported.append(True)
    )
    result = _retrieved()
    _run_async(form._move())  # nothing to export yet
    assert not form.panel.visible
    form.show(result)
    assert form.panel.visible
    _run_async(form._move())
    assert host.messages[-1] == ("Enter or choose a folder.", "warning")
    (tmp_path / "a.nc").write_text("other data")
    form._folder.value = str(tmp_path)
    _run_async(form._move())
    assert "already has files" in host.messages[-1][0]
    (tmp_path / "a.nc").unlink()
    threads = []
    check = downloads.check_save_folder

    def record(path):
        threads.append(threading.current_thread())
        return check(path)

    with patch.object(downloads, "check_save_folder", side_effect=record):
        _run_async(form._move())
    assert [thread.name.startswith("asyncio") for thread in threads] == [True]
    assert host.exports == [(result, tmp_path)]
    assert host.messages[-1] == (f"Moving the data to {tmp_path}...", "info")
    # The form is locked, and kept, while the data are moved.
    assert form.exporting
    assert form._button.disabled and form._folder.disabled
    _run_async(form._move())
    form.hide()
    other = _retrieved()
    form.show(other)
    assert form.panel.visible and form._files is result
    assert len(host.exports) == 1
    other.retire()
    host.done(OSError("disk full"))
    assert host.messages[-1] == ("The data could not be moved: disk full", "danger")
    assert form.panel.visible and not form.exporting and not form._button.disabled
    assert exported == []
    _run_async(form._move())
    result.export(tmp_path)
    host.done(None)
    assert host.messages[-1] == (
        f"Climate data moved to {tmp_path}. The app, and notebooks downloaded from "
        "it, now open them there.",
        "success",
    )
    assert not form.panel.visible
    assert exported == [True]
    # Data saved in a folder are not offered for export.
    form.show(result)
    assert host.messages[-1] == (f"These data are saved in {tmp_path}.", "neutral")
    assert not form.panel.visible
    result.retire()


def test_data_export_root(tmp_path):
    """
    Test a DataExport form limited to a folder.

    A relative folder is taken from it, and a folder outside it is refused before it is
    checked further.
    """
    host = _Form()
    form = downloads.DataExport(host.export, host.report, root=tmp_path)
    assert form._folder._input.placeholder == f"Path of a folder in {tmp_path}"
    result = _retrieved()
    form.show(result)
    checked = []
    with patch.object(downloads, "check_save_folder", side_effect=checked.append):
        form._folder.value = ".."
        _run_async(form._move())
        assert host.messages[-1] == (
            f"The app can only use files and folders in {tmp_path}; links from there "
            "to other places are not allowed.",
            "warning",
        )
        assert not checked
        (tmp_path / "data").mkdir()
        form._folder.value = "data"
        _run_async(form._move())
    assert checked == [tmp_path / "data"]
    assert host.exports == [(result, tmp_path / "data")]
    result.retire()
    notebook = downloads.NotebookDownload(io.BytesIO, export=host.export, root=tmp_path)
    assert notebook._export._folder._input.placeholder == (
        f"Path of a folder in {tmp_path}"
    )


def test_data_export_refused_while_busy(tmp_path):
    """Test that an export the app refuses is explained, and the form unlocked."""
    host = _Form(refuse=True)
    form = downloads.DataExport(host.export, host.report)
    result = _retrieved()
    form.show(result)
    form._folder.value = str(tmp_path)
    _run_async(form._move())
    assert host.messages[-1] == (
        "Wait for the current operation to finish and try again.",
        "warning",
    )
    assert not form.exporting
    result.retire()


def test_notebook_download(tmp_path):
    """
    Test the NotebookDownload class.

    The notebook is downloaded directly unless the data in use are temporary, when a
    dialog first offers to export them.
    """
    host = _Form()
    notebooks = []

    def notebook():
        notebooks.append(True)
        return b"notebook"

    download = downloads.NotebookDownload(notebook, export=host.export)
    assert download.download.visible and not download.button.visible
    assert download.download.filename == "climepi_session.ipynb"
    download._show()  # nothing to export
    assert not download.modal.open
    # The name, which includes a place typed, is shown as text.
    result = _retrieved(name="<b>subset</b>")
    download.update(result)
    assert download.button.visible and not download.download.visible
    download._show()
    assert download.modal.open
    assert download._message.object == (
        "The climate data in use (&lt;b&gt;subset&lt;/b&gt;) are in a temporary "
        "folder, removed when the session ends. Unless you export them to a folder first, the notebook "
        "downloads them again when it runs."
    )
    assert download._notebook.label == "Download notebook anyway"
    assert not download._export.panel.visible
    download._show_export()
    assert download._export.panel.visible and not download._open_export.visible
    download._export._folder.value = str(tmp_path)
    _run_async(download._export._move())
    # The notebook depends on where the data end up.
    assert download._notebook.disabled
    download.modal.hide()
    download._show()
    assert download.modal.open and download._export.panel.visible
    result.export(tmp_path)
    host.done(None)
    assert not download._notebook.disabled
    assert download._notebook.label == "Download notebook"
    assert download._notebook.variant == "solid"
    assert download._message.object == (
        "The notebook opens the climate data from their folder."
    )
    assert download._status.value.startswith(f"Climate data moved to {tmp_path}.")
    download.update(result)
    assert download.download.visible and not download.button.visible
    # The dialog starts again for other temporary data.
    other = _retrieved()
    download.update(other)
    download._show()
    assert download._open_export.visible and download._status.value == ""
    assert download._notebook.label == "Download notebook anyway"
    assert download._notebook.variant == "outline"
    download.update(None)
    assert download.download.visible and not download.button.visible
    assert download.download.callback is notebook
    result.retire()
    other.retire()


def test_notebook_download_without_export():
    """Test that the notebook is downloaded directly if data cannot be exported."""
    download = downloads.NotebookDownload(lambda: b"notebook")
    result = _retrieved()
    download.update(result)
    assert download.download.visible and not download.button.visible
    assert download._export is None
    download._show_export()
    result.retire()
