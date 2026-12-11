"""Unit tests for opening climate data files saved on the app's machine."""

import re
import asyncio
import base64
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
import xarray.testing as xrt

from climepi.app import _local_files as local_files
from climepi.testing.fixtures import generate_dataset


def _run_async(coroutine):
    # Playwright keeps its own loop running in the main thread.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def _recording_dialog(root=None):
    # Make a local files dialog that records the data opened, as the app would.
    received = []

    def on_open(opener, name, done):
        try:
            dataset, source = opener()
        except Exception as exc:
            done(exc)
            return
        received.append((dataset, name, source))
        done(None)

    result = local_files.LocalFiles(on_open, root=root)
    result.received = received
    return result


@pytest.fixture
def dialog():
    """Return a local files dialog that records the data opened, as the app would."""
    result = _recording_dialog()
    yield result
    for dataset, _name, _source in result.received:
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


@pytest.mark.parametrize("start", [None, Path('/data/it\'s "here"')])
@pytest.mark.parametrize("folders", [False, True])
def test_dialog_command_macos(folders, start):
    """
    Test the AppleScript dialog that lists chosen paths on macOS.

    The folder the dialog starts in is passed to the script as an argument, rather than
    written into it.
    """
    with patch.object(local_files.sys, "platform", "darwin"):
        [command] = local_files._dialog_commands(folders, start=start)
    assert command[0] == "osascript"
    lines = command[1:] if start is None else command[1:-1]
    assert lines[::2] == ["-e"] * (len(lines) // 2)
    script = lines[1::2]
    assert script[:2] == ["on run argv", "activate"]
    assert script[2].startswith(
        "set chosen to choose folder" if folders else "set chosen to choose file"
    )
    assert script[2].endswith("with multiple selections allowed")
    assert ('of type {"nc", "nc4", "csv"}' in script[2]) is not folders
    assert ("default location (POSIX file (item 1 of argv))" in script[2]) is not (
        start is None
    )
    assert script[-2:] == ["return chosenPaths", "end run"]
    if start is not None:
        assert command[-1] == str(start)
        assert not any(str(start) in line for line in script)


@pytest.mark.parametrize(
    "folders,pwsh,dialog_class,selection",
    [
        (False, True, "OpenFileDialog", "FileNames"),
        (True, True, "FolderBrowserDialog", "SelectedPath"),
        (True, False, "FolderBrowserDialog", "SelectedPath"),
    ],
)
def test_dialog_command_windows(
    folders, pwsh, dialog_class, selection, tmp_path, monkeypatch
):
    """
    Test the PowerShell dialog that lists chosen paths on Windows.

    PowerShell is run by its full path, and PowerShell 7 (for folders) is only found
    in absolute folders on PATH, so that a program saved in the current folder, which
    Windows would otherwise search first, is not run.
    """
    installed = tmp_path / "PowerShell 7"
    installed.mkdir()
    if pwsh:
        (installed / "pwsh.exe").touch()
    # Programs saved in the current folder, and a folder within it, on PATH.
    (tmp_path / "data").mkdir()
    for folder in (tmp_path, tmp_path / "data"):
        (folder / "pwsh.exe").touch()
    monkeypatch.chdir(tmp_path)
    path = os.pathsep.join([".", "data", f'"{installed}"'])
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("SystemRoot", "D:\\Windows")
    with patch.object(local_files.sys, "platform", "win32"):
        commands = local_files._dialog_commands(folders)
    windows_powershell = (
        "D:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"
    )
    # Windows PowerShell is tried if PowerShell 7 fails.
    expected_shells = (
        [str(installed / "pwsh.exe"), windows_powershell]
        if folders and pwsh
        else [windows_powershell]
    )
    assert [command[0] for command in commands] == expected_shells
    for command in commands:
        assert command[1:] == commands[0][1:]
    command = commands[0]
    assert command[1:4] == ["-NoProfile", "-STA", "-EncodedCommand"]
    script = base64.b64decode(command[4]).decode("utf-16-le")
    assert "[Text.Encoding]::UTF8" in script
    assert f"System.Windows.Forms.{dialog_class}" in script
    assert "ShowInTaskbar = $true" in script
    assert script.index("$owner.Show()") < script.index("ShowDialog($owner)")
    assert f"$dialog.{selection}" in script
    assert "$owner.Dispose()" in script
    # The folder to start in is read from the environment, rather than written here.
    assert "$dialog.InitialDirectory = $env:CLIMEPI_DIALOG_FOLDER" in script
    if folders:
        # The folder dialog of PowerShell 7 opens the parent of SelectedPath, so that is
        # set only where there is no InitialDirectory (Windows PowerShell).
        assert "$dialog.PSObject.Properties['InitialDirectory']" in script
        assert "$dialog.SelectedPath = $env:CLIMEPI_DIALOG_FOLDER" in script


@pytest.mark.parametrize(
    "platform,expected",
    [("win32", "climepi file picker on the Windows taskbar"), ("darwin", "behind")],
)
def test_dialog_prompt(platform, expected):
    """Test that the prompt points to the taskbar entry on Windows only."""
    with patch.object(local_files.sys, "platform", platform):
        assert expected in local_files._dialog_prompt()


def test_dialog_command_linux():
    """Test the zenity dialog that lists chosen paths on other systems."""
    with (
        patch.object(local_files.sys, "platform", "linux"),
        patch.object(local_files.shutil, "which", return_value="/usr/bin/zenity"),
    ):
        [files] = local_files._dialog_commands(False)
        [folders] = local_files._dialog_commands(True)
        [started] = local_files._dialog_commands(True, start=Path("/data/my data"))
    with (
        patch.object(local_files.sys, "platform", "linux"),
        patch.object(local_files.shutil, "which", return_value=None),
    ):
        [missing] = local_files._dialog_commands(False)
    start = ["/usr/bin/zenity", "--file-selection", "--multiple", "--separator=\n"]
    assert files[:4] == start
    assert "--file-filter=Climate data | *.nc *.nc4 *.csv" in files
    assert "--directory" not in files
    assert folders[:4] == start
    assert "--directory" in folders
    assert not any(arg.startswith("--filename=") for arg in files + folders)
    # A trailing separator opens the folder itself.
    assert f"--filename={os.path.join(Path('/data/my data'), '')}" in started
    assert missing[0] == "zenity"


@pytest.mark.parametrize(
    "platform,returncode,stderr,expected",
    [
        ("darwin", 0, "", [Path("/data/a.nc"), Path("/my data/b.nc")]),
        # Canceling is error -128, reported in the user's language.
        ("darwin", 1, "0:17: execution error: User canceled. (-128)", []),
        ("darwin", 1, "0:17: execution error: Not authorized. (-1743)", OSError),
        ("linux", 0, "", [Path("/data/a.nc"), Path("/my data/b.nc")]),
        # GTK may print warnings even when the dialog works.
        ("linux", 1, "Gtk-WARNING **: GtkDialog mapped without a transient parent", []),
        ("linux", 5, "", OSError),
        ("linux", 255, "", OSError),
        ("win32", 0, "", [Path("/data/a.nc"), Path("/my data/b.nc")]),
        ("win32", 1, "Add-Type: Cannot add type.", OSError),
    ],
)
def test_choose_paths(platform, returncode, stderr, expected, monkeypatch):
    """
    Test the choose_paths function.

    The paths printed by the file dialog are returned, none if the dialog is canceled,
    and an error is raised if the dialog cannot be shown, which on macOS and Linux exits
    with an error code as a cancel does.
    """
    monkeypatch.setenv("DISPLAY", ":0")
    stdout = "/data/a.nc\n/my data/b.nc\n\n" if returncode == 0 else ""
    with (
        patch.object(local_files.sys, "platform", platform),
        patch.object(local_files.subprocess, "run", autospec=True) as mock_run,
    ):
        mock_run.return_value = subprocess.CompletedProcess(
            [], returncode, stdout=stdout, stderr=stderr
        )
        command = local_files._dialog_commands(False)[0]
        if expected is OSError:
            with pytest.raises(
                OSError, match=f"file dialog exited with code {returncode}"
            ):
                local_files.choose_paths(False)
        else:
            assert local_files.choose_paths(False) == expected
    mock_run.assert_called_once_with(
        command,
        env={**os.environ, "CLIMEPI_DIALOG_FOLDER": ""},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_choose_paths_start(platform, tmp_path, monkeypatch):
    """Test that the dialog starts in a folder given, set in the environment too."""
    monkeypatch.setenv("DISPLAY", ":0")
    with (
        patch.object(local_files.sys, "platform", platform),
        patch.object(local_files.subprocess, "run", autospec=True) as mock_run,
    ):
        mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="")
        assert local_files.choose_paths(True, tmp_path) == []
        command = local_files._dialog_commands(True, start=tmp_path)[0]
    mock_run.assert_called_once_with(
        command,
        env={**os.environ, "CLIMEPI_DIALOG_FOLDER": str(tmp_path)},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_choose_paths_without_display(monkeypatch):
    """Test that the dialog is not started on Linux without a display."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with (
        patch.object(local_files.sys, "platform", "linux"),
        patch.object(local_files.subprocess, "run", autospec=True) as mock_run,
    ):
        with pytest.raises(OSError, match="No display"):
            local_files.choose_paths(True)
        mock_run.assert_not_called()
        mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="/data\n")
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        assert local_files.choose_paths(True) == [Path("/data")]


def test_choose_paths_windows_fallback(tmp_path, monkeypatch):
    """Test that Windows PowerShell shows the folder dialog if PowerShell 7 fails."""
    (tmp_path / "pwsh.exe").touch()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("SystemRoot", "D:\\Windows")
    failed = subprocess.CompletedProcess([], 1, stdout="", stderr="No Windows Forms")
    chosen = subprocess.CompletedProcess([], 0, stdout="D:\\data\n", stderr="")
    with (
        patch.object(local_files.sys, "platform", "win32"),
        patch.object(local_files.subprocess, "run", autospec=True) as mock_run,
    ):
        mock_run.side_effect = [failed, chosen]
        assert local_files.choose_paths(True) == [Path("D:\\data")]
        shells = [call.args[0][0] for call in mock_run.call_args_list]
        assert shells == [
            str(tmp_path / "pwsh.exe"),
            "D:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        ]
        mock_run.reset_mock()
        mock_run.side_effect = None
        mock_run.return_value = failed
        with pytest.raises(OSError, match="code 1: No Windows Forms"):
            local_files.choose_paths(True)
        assert mock_run.call_count == 2
        # The file dialog is shown by Windows PowerShell only.
        mock_run.reset_mock()
        with pytest.raises(OSError):
            local_files.choose_paths(False)
        mock_run.assert_called_once()
        # A PowerShell that cannot start is passed over too.
        mock_run.reset_mock()
        mock_run.return_value = None
        mock_run.side_effect = [PermissionError("Blocked by policy"), chosen]
        assert local_files.choose_paths(True) == [Path("D:\\data")]
        assert mock_run.call_count == 2
        mock_run.reset_mock()
        mock_run.side_effect = [failed, PermissionError("Blocked by policy")]
        with pytest.raises(PermissionError, match="Blocked by policy"):
            local_files.choose_paths(True)


def test_folder_field_choose(tmp_path):
    """Test choosing a folder in the system's dialog, or explaining if none shows."""
    field = local_files.FolderField(label="Folder")
    during = []

    def choose(folders, start):
        # Only one folder dialog is shown at a time.
        during.append((folders, start, field._button.disabled, field._message.visible))
        return [tmp_path]

    with patch.object(local_files, "choose_paths", side_effect=choose):
        _run_async(field._choose())
    assert during == [(True, None, True, True)]
    assert not field._button.disabled
    assert not field._message.visible
    assert field.value == field._input.value == str(tmp_path)
    with patch.object(local_files, "choose_paths", return_value=[]):
        _run_async(field._choose())
    assert field.value == str(tmp_path)
    assert not field._message.visible
    field.disabled = True
    assert field._input.disabled
    with patch.object(local_files, "choose_paths", side_effect=FileNotFoundError):
        _run_async(field._choose())
    # A locked field stays locked.
    assert field._button.disabled
    assert field._message.visible
    assert field._message.object.startswith("The app could not show a folder dialog")
    field.disabled = False
    assert not field._input.disabled and not field._button.disabled
    field._input.value = "elsewhere"
    assert field.value == "elsewhere"
    assert not field._message.visible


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
    # A path starting with ~ and a user name that does not exist is kept as it is.
    field.value = "~nobody/data"
    with patch.object(local_files.Path, "expanduser", side_effect=RuntimeError):
        assert field.path() == tmp_path / "~nobody" / "data"


def test_folder_field_root(tmp_path):
    """
    Test a FolderField limited to a folder.

    Paths entered are taken from the folder, without expanding ~, and the dialog starts
    there. Paths are not checked here (see `check_in_root`).
    """
    field = local_files.FolderField(label="Folder", root=tmp_path)
    assert field._input.placeholder == f"Path of a folder in {tmp_path}"
    field.value = "results"
    assert field.path() == tmp_path / "results"
    field.value = "~"
    assert field.path() == tmp_path / "~"
    field.value = str(tmp_path.parent)
    assert field.path() == tmp_path.parent
    with patch.object(
        local_files, "choose_paths", return_value=[tmp_path]
    ) as mock_choose:
        _run_async(field._choose())
    mock_choose.assert_called_once_with(True, tmp_path)
    assert field.value == str(tmp_path)


def test_check_in_root(tmp_path):
    """
    Test the check_in_root function.

    Paths in the folder pass whether or not they exist, and paths outside it are refused
    with the same message whether or not they exist.
    """
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    (tmp_path / "root-other").mkdir()
    (tmp_path / "outside.nc").touch()
    local_files.check_in_root(tmp_path / "outside.nc", None)
    for path in (root, root / "data", root / "missing.nc", root / "data/../x.nc"):
        local_files.check_in_root(path, root)
    messages = set()
    for path in (
        tmp_path / "outside.nc",
        tmp_path / "missing.nc",
        root / "../outside.nc",
        # Not a subfolder, though its path starts with the folder's.
        tmp_path / "root-other",
        Path(tmp_path.anchor),
    ):
        with pytest.raises(ValueError) as info:
            local_files.check_in_root(path, root)
        messages.add(str(info.value))
    assert messages == {
        f"The app can only use files and folders in {root}; links from there to "
        "other places are not allowed."
    }
    # Links that cannot be followed, such as a loop, are refused.
    for error in (OSError, RuntimeError):
        with (
            patch.object(local_files.Path, "resolve", side_effect=error),
            pytest.raises(ValueError, match="The app can only use files and folders"),
        ):
            local_files.check_in_root(root / "data", root)


def test_check_in_root_links(tmp_path, make_link):
    """
    Test that check_in_root follows links before checking paths.

    Links leading out of the folder are refused with the same message whether or not
    what they lead to exists, while links leading into it are allowed.
    """
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "a.nc").touch()
    make_link(root / "file.nc", outside / "a.nc")
    make_link(root / "dangling.nc", outside / "missing.nc")
    make_link(root / "folder", outside)
    make_link(root / "inside.nc", root / "real.nc")
    make_link(tmp_path / "into", root)
    messages = set()
    for path in (
        root / "file.nc",
        root / "dangling.nc",
        root / "folder",
        root / "folder" / "a.nc",
        root / "folder" / "missing.nc",
    ):
        with pytest.raises(ValueError) as info:
            local_files.check_in_root(path, root)
        messages.add(str(info.value))
    assert len(messages) == 1
    local_files.check_in_root(root / "inside.nc", root)
    local_files.check_in_root(tmp_path / "into" / "a.nc", root)


def test_check_in_root_same_folder(tmp_path, make_link):
    """
    Test that check_in_root compares folders where their names differ.

    A folder given by another name, such as a link to it, is the same folder.
    """
    folder = tmp_path / "folder"
    (folder / "data").mkdir(parents=True)
    root = tmp_path / "root"
    make_link(root, folder)
    for path in (folder, folder / "data", folder / "missing.nc"):
        local_files.check_in_root(path, root)
    for path in (tmp_path, tmp_path / "missing" / "a.nc"):
        with pytest.raises(ValueError, match="The app can only use files and folders"):
            local_files.check_in_root(path, root)
    with pytest.raises(ValueError, match="The app can only use files and folders"):
        local_files.check_in_root(folder, tmp_path / "missing")


def test_check_in_root_letter_case(tmp_path):
    """
    Test that check_in_root accepts a folder named in another letter case.

    On file systems that ignore letter case (as usual on macOS and Windows), the
    folder given in another case is the same folder.
    """
    (tmp_path / "Data").mkdir()
    root = (tmp_path / "data").resolve()
    if not root.is_dir():
        pytest.skip("The file system keeps letter case apart.")
    local_files.check_in_root(tmp_path / "Data" / "a.nc", root)
    with pytest.raises(ValueError, match="The app can only use files and folders"):
        local_files.check_in_root(tmp_path / "a.nc", root)


def test_check_in_root_other_share():
    """
    Test that check_in_root refuses a path on another network share without reading it.

    On Windows, reading a network share would sign in to its host as the app's user.
    The paths here cannot be read on any system, so reading them would fail the test.
    """
    for root, text in [
        ("C:\\data", "\\\\host\\share\\a.nc"),
        ("C:\\data", "\\\\?\\C:\\data\\a.nc"),
        ("\\\\server\\share\\data", "\\\\host\\share\\data\\a.nc"),
    ]:
        with pytest.raises(ValueError, match="The app can only use files and folders"):
            local_files.check_in_root(PureWindowsPath(text), PureWindowsPath(root))


def test_check_in_root_mapped_drive():
    """
    Test that check_in_root accepts a path on a drive mapped to the folder's share.

    The folder's links were resolved, which turns a mapped drive into its share.
    """
    root = PureWindowsPath("\\\\server\\share\\data")
    path = SimpleNamespace(drive="Z:", resolve=lambda: root / "a.nc")
    local_files.check_in_root(path, root)
    path = SimpleNamespace(drive=root.drive, resolve=lambda: root / "a.nc")
    local_files.check_in_root(path, root)


def test_check_in_root_no_file_ids(tmp_path):
    """
    Test that check_in_root compares names only, where files have no IDs.

    Some file systems give every file the ID 0, so any folder would match the root.
    """
    root = tmp_path / "root"
    root.mkdir()
    no_id = os.stat_result((0o40755, 0, 1, 1, 0, 0, 0, 0, 0, 0))
    with (
        patch.object(local_files.Path, "stat", return_value=no_id),
        patch.object(local_files.Path, "lstat", return_value=no_id),
    ):
        local_files.check_in_root(root / "a.nc", root)
        with pytest.raises(ValueError, match="The app can only use files and folders"):
            local_files.check_in_root(tmp_path / "a.nc", root)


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
    """Test that a folder chosen in the file dialog is opened where it is."""
    path, ds = folder
    during = []

    def choose(folders, start):
        during.append(
            (folders, start, dialog.choosing, dialog._choose_files_button.disabled)
        )
        return [path]

    dialog.modal.show()
    with patch.object(local_files, "choose_paths", side_effect=choose):
        _run_async(dialog._choose_folders())
    assert during == [(True, None, True, True)]
    assert not dialog.choosing
    assert not dialog._choose_files_button.disabled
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
    """Test that files chosen in the file dialog are opened, or nothing if none."""
    path, _ds = folder
    files = [path / "temperature.nc", path / "precipitation.nc"]
    with patch.object(local_files, "choose_paths", return_value=[]) as mock_choose:
        _run_async(dialog._choose_files())
    mock_choose.assert_called_once_with(False, None)
    assert dialog._status.value == ""
    assert not dialog.received

    with patch.object(local_files, "choose_paths", return_value=files):
        _run_async(dialog._choose_files())
    [(_dataset, name, _source)] = dialog.received
    assert name == "temperature.nc and precipitation.nc"


def test_local_files_no_dialog(dialog):
    """Test that the dialog suggests entering a path if no file dialog shows."""
    with patch.object(
        local_files, "choose_paths", side_effect=FileNotFoundError("zenity")
    ):
        _run_async(dialog._choose_files())
    assert not dialog.choosing
    assert dialog._status.value == (
        "The app could not show a file dialog on this computer. Enter a path instead."
    )
    assert dialog._status.tone == "warning"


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


def test_local_files_root(folder, tmp_path, monkeypatch):
    """
    Test that a LocalFiles dialog limited to a folder opens files in it only.

    Paths entered are taken from the folder, without expanding ~, the dialogs start
    there, and paths outside it are refused with the same message whether or not they
    exist, before anything else is learned about them.
    """
    root, _ds = folder
    (tmp_path / "outside.csv").write_text("date,temperature\n2001-01-01,1\n")
    (tmp_path / "outside.nc").write_text("not a NetCDF file")
    monkeypatch.chdir(tmp_path)
    dialog = _recording_dialog(root=root)
    try:
        assert dialog._path.placeholder == (
            f"Or enter the path of a file or folder in {root}"
        )
        dialog._path.value_input = "temperature.nc"
        dialog._open_typed()
        assert dialog._status.value == ""
        [(_dataset, _name, source)] = dialog.received
        assert source == local_files.NetcdfSource((str(root / "temperature.nc"),))
        dialog._path.value_input = "~"
        dialog._open_typed()
        assert dialog._status.value == (
            f"Could not open the data: There is no file or folder at {root / '~'}."
        )
        refused = (
            f"Could not open the data: The app can only use files and folders in "
            f"{root}; links from there to other places are not allowed."
        )
        for text in (
            "../outside.csv",
            "../missing.csv",
            "../outside.nc",
            "../missing.nc",
            str(tmp_path),
        ):
            dialog._path.value_input = text
            dialog._open_typed()
            assert dialog._status.value == refused
        with patch.object(
            local_files, "choose_paths", return_value=[tmp_path / "outside.csv"]
        ) as mock_choose:
            _run_async(dialog._choose_files())
        mock_choose.assert_called_once_with(False, root)
        assert dialog._status.value == refused
        assert len(dialog.received) == 1
    finally:
        for dataset, _name, _source in dialog.received:
            dataset.close()


def test_netcdf_files_root(folder, tmp_path, make_link):
    """
    Test that the NetCDF files in a chosen folder are checked against the root.

    A link to a file outside the folder is refused whether or not the file exists, so
    that the app does not reveal which.
    """
    root, _ds = folder
    (tmp_path / "outside.nc").write_text("not a NetCDF file")
    assert local_files._netcdf_files([root], root) == [
        root / "precipitation.nc",
        root / "temperature.nc",
    ]
    for target in (tmp_path / "outside.nc", tmp_path / "missing.nc"):
        make_link(root / "linked.nc", target)
        with pytest.raises(ValueError, match="The app can only use files and folders"):
            local_files._netcdf_files([root], root)
        (root / "linked.nc").unlink()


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
