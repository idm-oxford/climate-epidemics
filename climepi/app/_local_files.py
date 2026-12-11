"""Opening climate data files saved on the machine running a local app session."""

import asyncio
import base64
import contextlib
import ntpath
import os
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import panel as pn
import param
import xarray as xr
from panel.widgets.base import CompositeWidget

from climepi.app._code import Call, Expression, assignment, literal_code
from climepi.app._components import (
    CONTROL_HELP,
    LOCKED_FIELD_CSS,
    MODAL_CSS,
    StatusMessage,
)
from climepi.app._notebook import ClimateSource
from climepi.climdata._utils import _drop_string_width_encodings

# How NetCDF classic and NetCDF-4 (HDF5) files begin.
_NETCDF_SIGNATURES = (b"CDF", b"\x89HDF\r\n\x1a\n")
_NETCDF_SUFFIXES = (".nc", ".nc4")
_CSV_SUFFIX = ".csv"
# Columns of a CSV time series, matched ignoring case and surrounding spaces, and the
# attributes of the variables made from them, in climepi's standard units.
_CSV_DATE_COLUMNS = ("date", "time")
_CSV_VARIABLES = {
    "temperature": {"long_name": "Temperature", "units": "°C"},
    "precipitation": {"long_name": "Precipitation", "units": "mm/day"},
}
_LOCAL_NOTE = "The data are read from the files on the computer that ran the app."
_FILES_TITLE = "Choose NetCDF files, or a CSV file"
_FOLDERS_TITLE = "Choose folders of NetCDF files"
# The folder a dialog starts in, passed to PowerShell as data rather than code.
_DIALOG_FOLDER_VARIABLE = "CLIMEPI_DIALOG_FOLDER"
# Show a taskbar entry for the dialog even if Windows keeps the browser active.
_WINDOWS_DIALOG_START = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form -Property @{
    Text = 'climepi file picker'
    ShowInTaskbar = $true
    TopMost = $true
    Opacity = 0
    StartPosition = 'CenterScreen'
}
"""
_WINDOWS_FILES_DIALOG = f"""
$dialog = New-Object System.Windows.Forms.OpenFileDialog -Property @{{
    Multiselect = $true
    Title = '{_FILES_TITLE}'
    Filter = 'Climate data (*.nc, *.nc4, *.csv)|*.nc;*.nc4;*.csv|All files (*.*)|*.*'
}}
if ($env:{_DIALOG_FOLDER_VARIABLE}) {{
    $dialog.InitialDirectory = $env:{_DIALOG_FOLDER_VARIABLE}
}}
"""
_WINDOWS_FOLDER_DIALOG = f"""
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog -Property @{{
    Description = 'Choose a folder of NetCDF files'
}}
if ($env:{_DIALOG_FOLDER_VARIABLE}) {{
    if ($dialog.PSObject.Properties['InitialDirectory']) {{
        $dialog.InitialDirectory = $env:{_DIALOG_FOLDER_VARIABLE}
    }} else {{
        $dialog.SelectedPath = $env:{_DIALOG_FOLDER_VARIABLE}
    }}
}}
"""
_WINDOWS_DIALOG_SHOW = """
try {
    $owner.Show()
    $owner.Activate()
    if ($dialog.ShowDialog($owner) -eq 'OK') { $dialog.%s }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"""


def open_netcdf(
    paths: Sequence[Path], on_close: Callable[[], None] | None = None
) -> xr.Dataset:
    """
    Open NetCDF files lazily as one dataset.

    Parameters
    ----------
    paths : sequence of pathlib.Path
        Files to open. Several files are combined by their coordinates.
    on_close : callable, optional
        Called once the returned dataset is closed (not if opening fails).

    Returns
    -------
    xarray.Dataset
        The combined dataset.
    """
    source = xr.open_mfdataset(
        paths, chunks={}, data_vars="minimal", coords="minimal", compat="override"
    )
    try:
        # Results written from the data would otherwise truncate longer names.
        _drop_string_width_encodings(source)
        # Bounds must be in memory when results are written to file.
        if "time_bnds" in source:
            source.time_bnds.load()
        dataset = source.copy(deep=False)
    except BaseException:
        source.close()
        raise

    def close() -> None:
        try:
            source.close()
        finally:
            if on_close is not None:
                on_close()

    # xarray runs this at most once per dataset.
    dataset.set_close(close)
    return dataset


@dataclass(frozen=True)
class NetcdfSource:
    """
    NetCDF files opened where they are saved.

    Parameters
    ----------
    paths : tuple of str
        The files, combined by their coordinates.
    """

    paths: tuple[str, ...]

    packages: ClassVar[tuple[str, ...]] = ("import xarray as xr",)
    modules: ClassVar[tuple[str, ...]] = ()
    note: ClassVar[str] = _LOCAL_NOTE

    def code(self, target: str) -> str:
        """Write code opening the files."""
        call = Call(
            "open_mfdataset",
            ([*self.paths],),
            {"data_vars": "minimal", "coords": "minimal", "compat": "override"},
        )
        return assignment(target, "xr", call)


@dataclass(frozen=True)
class CsvSource:
    """
    A time series for one place, read from a CSV file where it is saved.

    Parameters
    ----------
    path : str
        The file.
    columns : dict
        The columns read, mapped to the names of the coordinate ("time") and data
        variables ("temperature" and optionally "precipitation") made from them.
    date_options : dict, optional
        Keyword arguments to :func:`pandas.to_datetime` reading the dates (e.g.
        ``{"format": "ISO8601"}``, or ``{"dayfirst": True}``).
    """

    path: str
    columns: dict[str, str] = field(hash=False)
    date_options: dict[str, Any] = field(default_factory=dict, hash=False)

    packages: ClassVar[tuple[str, ...]] = ("import pandas as pd", "import xarray as xr")
    modules: ClassVar[tuple[str, ...]] = ()
    note: ClassVar[str] = (
        f"{_LOCAL_NOTE} Temperature is in °C and precipitation in mm/day."
    )

    @classmethod
    def from_file(cls, path: Path) -> "CsvSource":
        """
        Find the columns to read from a CSV time series.

        Parameters
        ----------
        path : pathlib.Path
            The file.

        Returns
        -------
        CsvSource
            The file and its columns.
        """
        columns: dict[str, str] = {}
        try:
            header = pd.read_csv(path, nrows=0).columns
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"{path.name} is empty.") from exc
        for column in header:
            name = str(column).strip().lower()
            name = "time" if name in _CSV_DATE_COLUMNS else name
            if name not in ("time", *_CSV_VARIABLES):
                continue
            if name in columns.values():
                raise ValueError(f"{path.name} has more than one {name} column.")
            columns[str(column)] = name
        if "time" not in columns.values():
            raise ValueError(f"{path.name} needs a date column, named date or time.")
        if "temperature" not in columns.values():
            raise ValueError(f"{path.name} needs a temperature column.")
        date_column = next(key for key, name in columns.items() if name == "time")
        dates = pd.read_csv(path, usecols=[date_column], dtype=str)[date_column]
        return cls(str(path), columns, _date_options(dates, path.name))

    def open(self) -> xr.Dataset:
        """
        Read the time series.

        Returns
        -------
        xarray.Dataset
            Temperature, and optionally precipitation, along a time coordinate.
        """
        name = Path(self.path).name
        table = pd.read_csv(self.path, usecols=list(self.columns), dtype=self._dtypes)
        table = table.rename(columns=self.columns)
        # Skip empty rows, which spreadsheet programs may write as commas only.
        table = table.dropna(how="all")
        table["time"] = pd.to_datetime(table["time"], **self.date_options)
        if table["time"].isna().any():
            raise ValueError(f"Some rows of {name} have values but no date.")
        if table["time"].duplicated().any():
            raise ValueError(f"{name} has more than one row for some dates.")
        for variable in self._variables:
            if not pd.api.types.is_numeric_dtype(table[variable]):
                raise ValueError(f"The {variable} values in {name} must be numbers.")
        dataset = xr.Dataset.from_dataframe(table.set_index("time").sort_index())
        dataset["time"].attrs = {"long_name": "Time"}
        for variable in self._variables:
            dataset[variable].attrs = dict(_CSV_VARIABLES[variable])
        return dataset

    def code(self, target: str) -> str:
        """Write code reading the time series, as `open` does."""
        read = Call(
            "read_csv",
            (self.path,),
            {"usecols": list(self.columns), "dtype": self._dtypes},
        )
        renames = {key: name for key, name in self.columns.items() if key != name}
        lines = [
            assignment("table", "pd", read),
            *(
                [
                    assignment(
                        "table", "table", Call("rename", kwargs={"columns": renames})
                    )
                ]
                if renames
                else []
            ),
            assignment("table", "table", Call("dropna", kwargs={"how": "all"})),
            assignment(
                'table["time"]',
                "pd",
                Call("to_datetime", (Expression('table["time"]'),), self.date_options),
            ),
            f"{target} = xr.Dataset.from_dataframe("
            'table.set_index("time").sort_index())',
            f'{target}["time"].attrs = {{"long_name": "Time"}}',
            *(
                f"{target}[{literal_code(variable)}].attrs = "
                f"{literal_code(_CSV_VARIABLES[variable])}"
                for variable in self._variables
            ),
        ]
        return "\n".join(lines)

    @property
    def _dtypes(self) -> dict[str, str]:
        # Read the dates as text, which pandas parses with the date options.
        return {key: "str" for key, name in self.columns.items() if name == "time"}

    @property
    def _variables(self) -> list[str]:
        # Names of the data variables read (the columns other than the dates).
        return [name for name in self.columns.values() if name != "time"]


def _open_netcdf_paths(
    paths: Iterable[Path], root: Path | None = None
) -> tuple[xr.Dataset, NetcdfSource]:
    # Find the NetCDF files chosen, directly or in chosen folders, and open them,
    # refusing any outside the folder local files are limited to, if any.
    files = _netcdf_files(paths, root)
    return open_netcdf(files), NetcdfSource(tuple(str(file) for file in files))


def _open_csv(path: Path, root: Path | None = None) -> tuple[xr.Dataset, CsvSource]:
    # Find the columns and date format of a CSV time series, then read it, refusing a
    # file outside the folder local files are limited to, if any.
    check_in_root(path, root)
    source = CsvSource.from_file(path)
    return source.open(), source


def _date_options(dates: pd.Series, name: str) -> dict[str, Any]:
    # Find how to read a CSV file's dates: ISO dates (e.g. 2001-02-28, or 2001 for a
    # year), or other dates (e.g. 28/02/2001) in whichever order of day and month
    # makes sense. Refuse dates that make different sense in both orders, and dates
    # with a time zone, which xarray cannot store.
    readings = _date_readings(dates)
    if not readings:
        raise ValueError(f"Could not read the dates in {name}.")
    if len(readings) == 2 and not readings[0][1].equals(readings[1][1]):
        raise ValueError(
            f"The dates in {name} could be read day first or month first (e.g. "
            "01/02/2001). Write them year first, such as 2001-02-01."
        )
    options, read = readings[0]
    if isinstance(read.dtype, pd.DatetimeTZDtype):
        raise ValueError(
            f"The dates in {name} have a time zone, which the app does not support. "
            "Write them without one, such as 2001-02-28 or 2001-02-28T12:00."
        )
    return options


def _date_readings(dates: pd.Series) -> list[tuple[dict[str, Any], pd.Series]]:
    # Read dates as ISO dates if they are, or else both month first and day first,
    # giving the options of each reading that succeeds.
    with contextlib.suppress(TypeError, ValueError):
        return [({"format": "ISO8601"}, pd.to_datetime(dates, format="ISO8601"))]
    readings = []
    orders: tuple[dict[str, Any], ...] = ({}, {"dayfirst": True})
    for options in orders:
        with contextlib.suppress(TypeError, ValueError), warnings.catch_warnings():
            # Pandas warns when it reads each date separately, as it may here.
            warnings.simplefilter("ignore", UserWarning)
            readings.append((options, pd.to_datetime(dates, **options)))
    return readings


def _dialog_commands(folders: bool, *, start: Path | None = None) -> list[list[str]]:
    # Return commands showing the system's dialog for choosing files or folders, to try
    # in turn until one shows it, each printing every chosen path on its own line. The
    # dialog starts in the given folder, which is passed to it as data rather than
    # written into a script (on Windows, in an environment variable that choose_paths
    # sets).
    if sys.platform == "darwin":
        choose = (
            f'choose folder with prompt "{_FOLDERS_TITLE}"'
            if folders
            else f'choose file with prompt "{_FILES_TITLE}" '
            'of type {"nc", "nc4", "csv"}'
        )
        if start is not None:
            choose += " default location (POSIX file (item 1 of argv))"
        script = [
            "on run argv",
            "activate",
            f"set chosen to {choose} with multiple selections allowed",
            'set chosenPaths to ""',
            "repeat with chosenItem in chosen",
            "set chosenPaths to chosenPaths & POSIX path of chosenItem & linefeed",
            "end repeat",
            "return chosenPaths",
            "end run",
        ]
        command = ["osascript", *(arg for line in script for arg in ("-e", line))]
        return [command if start is None else [*command, str(start)]]
    if sys.platform == "win32":
        dialog = _WINDOWS_FOLDER_DIALOG if folders else _WINDOWS_FILES_DIALOG
        selected = "SelectedPath" if folders else "FileNames"
        script = _WINDOWS_DIALOG_START + dialog + (_WINDOWS_DIALOG_SHOW % selected)
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        return [
            [shell, "-NoProfile", "-STA", "-EncodedCommand", encoded]
            for shell in _windows_powershells(folders)
        ]
    command = [
        shutil.which("zenity") or "zenity",
        "--file-selection",
        "--multiple",
        "--separator=\n",
    ]
    if start is not None:
        # A trailing separator opens the folder itself.
        command.append(f"--filename={os.path.join(start, '')}")
    if folders:
        return [[*command, "--directory", f"--title={_FOLDERS_TITLE}"]]
    return [
        [
            *command,
            f"--title={_FILES_TITLE}",
            "--file-filter=Climate data | *.nc *.nc4 *.csv",
            "--file-filter=All files | *",
        ]
    ]


def _windows_powershells(folders: bool) -> list[str]:
    # Return the full paths of the PowerShell programs to try, since Windows would
    # otherwise look for them in the current folder first, where a program of the same
    # name may have been saved. For folders, PowerShell 7 is tried first if it is in a
    # folder on PATH, since it shows the Explorer-style folder dialog on modern .NET,
    # then Windows PowerShell, which also covers a pwsh lacking Windows Forms (as
    # PowerShell 6 does).
    system_root = os.environ.get("SystemRoot", "C:\\Windows")
    windows_powershell = ntpath.join(
        system_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
    )
    if folders:
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            folder = Path(entry.strip('"'))
            if folder.is_absolute() and (folder / "pwsh.exe").is_file():
                return [str(folder / "pwsh.exe"), windows_powershell]
    return [windows_powershell]


def _dialog_failed(result: subprocess.CompletedProcess[str]) -> bool:
    # Return whether a dialog command failed to show the dialog. Canceling exits with
    # code 0 from PowerShell, with error -128 from osascript (reported on stderr, in
    # the user's language apart from the number), and with code 1 from zenity, which
    # exits with 5 on a timeout and 255 (-1) on other errors.
    if sys.platform == "win32":
        return result.returncode != 0
    if sys.platform == "darwin":
        return result.returncode != 0 and "(-128)" not in result.stderr
    return result.returncode not in (0, 1)


def choose_paths(folders: bool, start: Path | None = None) -> list[Path]:
    """
    Show the system's dialog for choosing files or folders, and wait for a choice.

    Parameters
    ----------
    folders : bool
        Whether to choose folders rather than files.
    start : pathlib.Path, optional
        A folder for the dialog to start in. Paths elsewhere can still be chosen, so
        check those returned.

    Returns
    -------
    list of pathlib.Path
        The paths chosen (none if the dialog was canceled).

    Raises
    ------
    OSError
        If the dialog cannot be shown (e.g. on Linux without a display).
    """
    if sys.platform not in ("darwin", "win32") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        # Zenity cannot open a window without a display (e.g. over SSH), and would
        # exit as if the dialog was canceled.
        raise OSError("No display is available for the file dialog.")
    env = {**os.environ, _DIALOG_FOLDER_VARIABLE: "" if start is None else str(start)}
    error = None
    for command in _dialog_commands(folders, start=start):
        try:
            result = subprocess.run(
                command,
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError as exc:
            # E.g. a PowerShell that cannot start: try the next command.
            error = exc
            continue
        if not _dialog_failed(result):
            return [Path(line) for line in result.stdout.splitlines() if line.strip()]
        error = OSError(
            f"The file dialog exited with code {result.returncode}: "
            f"{result.stderr.strip()}"
        )
    assert error is not None  # there is always a command to try
    raise error


def _dialog_prompt() -> str:
    # Point to the taskbar entry if the browser stays in front of the dialog.
    if sys.platform == "win32":
        return (
            "Choose in the file dialog. If it opens behind the browser, select "
            "climepi file picker on the Windows taskbar."
        )
    return "Choose in the file dialog, which may open behind this window."


class FolderField(CompositeWidget):
    """Enter a folder's path on this computer, or choose it in the system's dialog."""

    value = param.String(default="", doc="The path entered.")

    _composite_type = pn.Column

    def __init__(self, *, root: Path | None = None, **params: Any) -> None:
        super().__init__(**params)
        # The folder local files are limited to, if any.
        self._root = root
        self._input = pn.widgets.TextInput(
            label=self.label,
            placeholder="Path of a folder on this computer"
            if root is None
            else f"Path of a folder in {root}",
            margin=(5, 8, 5, 10),
            sizing_mode="stretch_width",
            stylesheets=[LOCKED_FIELD_CSS],
        )
        self._input.link(self, value="value", bidirectional=True)
        self._button = pn.widgets.Button(
            label="Choose folder",
            icon="folder",
            color="primary",
            variant="outline",
            align="end",
            on_click=self._choose,
        )
        self._message = pn.pane.Markdown(
            "", visible=False, margin=(0, 5), styles=CONTROL_HELP
        )
        self._composite[:] = [
            pn.Row(self._input, self._button, margin=0, sizing_mode="stretch_width"),
            self._message,
        ]

    @param.depends("disabled", watch=True)
    def _update_disabled(self) -> None:
        # Disable the path and the button together.
        self._input.disabled = self._button.disabled = self.disabled

    @param.depends("value", watch=True)
    def _clear_message(self) -> None:
        # A message about the dialog is out of date once a path is entered.
        self._message.visible = False

    async def _choose(self, _event: Any = None) -> None:
        # Fill in a folder chosen in the system's dialog, showing one dialog at a time.
        self._button.disabled = True
        self._message.param.update(object=_dialog_prompt(), visible=True)
        try:
            folders = await asyncio.to_thread(choose_paths, True, self._root)
        except OSError:
            self._message.param.update(
                object="The app could not show a folder dialog on this computer. "
                "Enter a path instead.",
                visible=True,
            )
            return
        finally:
            self._button.disabled = self.disabled
        self._message.visible = False
        if folders:
            self.value = str(folders[0])

    def path(self) -> Path:
        """
        Return the folder entered, without checking it.

        See `check_in_root` and `check_save_folder` for the checks.

        A relative path is taken from the folder that local files are limited to, if
        any, or else from the app's working folder.

        Returns
        -------
        pathlib.Path
            The folder's absolute path.

        Raises
        ------
        ValueError
            If no folder is entered.
        """
        # Paths copied from a file manager may be quoted.
        text = (self.value or "").strip().strip("\"'")
        if not text:
            raise ValueError("Enter or choose a folder.")
        return _entered_path(text, self._root)


def _entered_path(text: str, root: Path | None) -> Path:
    # Return the absolute path of a file or folder entered. With a folder that local
    # files are limited to, a relative path is taken from it, and "~" is not expanded,
    # since an error would reveal whether the user named exists. Otherwise, a relative
    # path is taken from the app's working folder, and "~" is expanded unless it names
    # no user.
    if root is not None:
        return (root / text).absolute()
    path = Path(text)
    with contextlib.suppress(RuntimeError):
        path = path.expanduser()
    return path.absolute()


def check_in_root(path: Path, root: Path | None) -> None:
    """
    Check that a path is in the folder that local files are limited to, if any.

    Links are followed first, so that a link in the folder cannot reach outside it. A
    path on another network share is refused without reading it. The path
    need not exist, and the error is the same whether or not it does, so that it does
    not reveal what exists outside the folder. This reads the file system, so call
    it outside the event loop, which a slow drive would otherwise hold up for every
    session.

    Parameters
    ----------
    path : pathlib.Path
        The absolute path.
    root : pathlib.Path, optional
        The folder, with its links resolved, or None if local files are not limited.

    Raises
    ------
    ValueError
        If the path is outside the folder, or its links cannot be followed.
    """
    if root is None:
        return
    # Refuse another network share before reading anything there: on Windows, reading
    # \\host\share would sign in to that host as the app's user. A drive letter is
    # read, since one mapped to a share resolves to the share's path.
    other_share = path.drive.startswith("\\\\") and os.path.normcase(
        path.drive
    ) != os.path.normcase(root.drive)
    try:
        inside = not other_share and _in_folder(path.resolve(), root)
    except (OSError, RuntimeError):
        # E.g. a loop of links, which Python 3.12 reports as RuntimeError.
        inside = False
    if not inside:
        raise ValueError(
            f"The app can only use files and folders in {root}; links from there to "
            "other places are not allowed."
        )


def _in_folder(path: Path, folder: Path) -> bool:
    # Whether a path, with its links resolved, is in a folder. One folder can have
    # several names, e.g. in other letter cases on macOS and Windows, so where the
    # names differ compare the folders themselves. Links are not followed, so that a
    # link swapped in outside the folder after the path was resolved is not taken for it.
    if path.parts[: len(folder.parts)] == folder.parts:
        return True
    folder_stat = folder.stat()
    if not folder_stat.st_ino:
        # The file system gives files no IDs, so any folder would match.
        return False
    for parent in (path, *path.parents):
        with contextlib.suppress(OSError):
            if os.path.samestat(parent.lstat(), folder_stat):
                return True
    return False


def check_save_folder(folder: Path) -> None:
    """
    Check that the app can save files in a folder.

    This reads the file system, so call it outside the event loop, which a slow drive
    would otherwise hold up for every session.

    Parameters
    ----------
    folder : pathlib.Path
        The folder.

    Raises
    ------
    ValueError
        If there is no folder at the path, or the app cannot save files in it.
    """
    if not folder.is_dir():
        raise ValueError(f"There is no folder at {folder}.")
    if not os.access(folder, os.W_OK):
        raise ValueError(f"The app cannot save files in {folder}.")


def _netcdf_files(paths: Iterable[Path], root: Path | None = None) -> list[Path]:
    # Collect chosen files, and the NetCDF files directly in chosen folders, after
    # checking that each is a NetCDF file. With a folder that local files are limited
    # to, every path is checked before anything else is learned about it, including
    # the files in a chosen folder, since a link there could reach outside it.
    files: list[Path] = []
    for path in paths:
        check_in_root(path, root)
        if path.is_dir():
            candidates = [
                child
                for child in path.iterdir()
                if child.suffix.lower() in _NETCDF_SUFFIXES
                and not child.name.startswith(".")
            ]
            for child in candidates:
                check_in_root(child, root)
            found = sorted(
                (child for child in candidates if child.is_file()),
                key=lambda child: child.name.casefold(),
            )
            if not found:
                raise ValueError(
                    f"There are no NetCDF (.nc) files in {path.name or path}."
                )
            files.extend(found)
        elif path.exists():
            files.append(path)
        else:
            raise ValueError(f"There is no file or folder at {path}.")
    for file in files:
        with file.open("rb") as stream:
            if not stream.read(8).startswith(_NETCDF_SIGNATURES):
                raise ValueError(f"{file.name} is not a NetCDF file.")
    return files


def _data_name(paths: Sequence[Path]) -> str:
    # Name the data after the chosen files or folders.
    names = [path.name or str(path) for path in paths]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{names[0]} and {len(names) - 1} more"


# Starts opening climate data in the background to use them in the app, given a
# function opening them (and giving where they came from), their name, and a function to
# call with the error, or None, once the app uses the data or refuses them.
OpenData = Callable[
    [
        Callable[[], tuple[xr.Dataset, ClimateSource]],
        str,
        Callable[[Exception | None], None],
    ],
    None,
]


class LocalFiles(param.Parameterized):
    """Build the local app's dialog for opening NetCDF files where they are saved."""

    choosing = param.Boolean(default=False, doc="Whether a file dialog is open.")

    def __init__(
        self,
        on_open: OpenData,
        *,
        busy: Any = False,
        root: Path | None = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self._on_open = on_open
        # The folder local files are limited to, if any.
        self._root = root
        unavailable = pn.bind(
            lambda busy, choosing: busy or choosing, busy, self.param.choosing
        )
        self._choose_files_button = pn.widgets.Button(
            label="Choose files",
            icon="file",
            color="primary",
            variant="outline",
            margin=(5, 5, 5, 10),
            disabled=unavailable,
            on_click=self._choose_files,
        )
        self._choose_folder_button = pn.widgets.Button(
            label="Choose folder",
            icon="folder",
            color="primary",
            variant="outline",
            margin=5,
            disabled=unavailable,
            on_click=self._choose_folders,
        )
        self._path = pn.widgets.TextInput(
            placeholder="Or enter the path of a file or folder"
            if root is None
            else f"Or enter the path of a file or folder in {root}",
            sizing_mode="stretch_width",
        )
        self._path.param.watch(self._open_typed, "enter_pressed")
        self._open_path = pn.widgets.Button(
            label="Open",
            color="primary",
            variant="outline",
            disabled=unavailable,
            on_click=self._open_typed,
        )
        self._status = StatusMessage(
            tone="neutral", margin=(6, 5, 0, 5), sizing_mode="stretch_width"
        )
        content = pn.Column(
            pn.pane.Markdown("## Open local files"),
            pn.pane.Markdown(
                "Choose NetCDF (.nc) files, or a folder containing them, on this "
                "computer. Several files are combined into one dataset by their "
                "coordinates, such as one file per variable or period. The data need "
                "a time coordinate, and latitude and longitude coordinates for "
                "maps.\n\n"
                "Or choose a CSV (.csv) file with a time series for one place: a "
                "column of dates named **date** or **time** (without a time zone, "
                "in any format pandas can read, ideally year-month-day such as "
                "2001-02-28), a "
                "**temperature** column in °C and, optionally, a "
                "**precipitation** column in mm/day. Other columns are ignored.\n\n"
                "The app reads the files where they are, so nothing is copied or "
                "changed. Files saved with **Retrieve online data** can be opened here."
            ),
            pn.FlexBox(
                self._choose_files_button, self._choose_folder_button, gap="0.75rem"
            ),
            pn.Row(self._path, self._open_path, sizing_mode="stretch_width"),
            self._status,
            sizing_mode="stretch_width",
        )
        self.modal = pn.Modal(content, stylesheets=[MODAL_CSS])
        self.button = self.modal.create_button(
            "show",
            label="Open local files",
            color="primary",
            variant="outline",
            icon="folder-open",
            margin=(6, 0),
            sizing_mode="stretch_width",
        )

    def _set_status(self, message: str, tone: str) -> None:
        # Show a message in the dialog, in a tone given by its kind.
        self._status.param.update(value=message, tone=tone)

    async def _choose_files(self, _event: Any = None) -> None:
        # Open NetCDF files chosen in the system's file dialog.
        await self._choose(folders=False)

    async def _choose_folders(self, _event: Any = None) -> None:
        # Open the NetCDF files in folders chosen in the system's file dialog.
        await self._choose(folders=True)

    async def _choose(self, *, folders: bool) -> None:
        # The dialog belongs to the app's process, which runs on this computer, so
        # it gives the files' paths where a browser would give only their contents.
        self.choosing = True
        self._set_status(_dialog_prompt(), "info")
        try:
            paths = await asyncio.to_thread(choose_paths, folders, self._root)
        except OSError:
            self._set_status(
                "The app could not show a file dialog on this computer. Enter a "
                "path instead.",
                "warning",
            )
            return
        finally:
            self.choosing = False
        if paths:
            self._open(paths)
        else:
            self._set_status("", "neutral")

    def _open_typed(self, _event: Any = None) -> None:
        # Open the file or folder at the path entered, as copied from a file manager.
        text = (self._path.value_input or "").strip().strip("\"'")
        if not text:
            self._set_status(
                "Enter the path of a NetCDF or CSV file, or a folder.", "warning"
            )
            return
        self._open([_entered_path(text, self._root)])

    def _open(self, paths: list[Path]) -> None:
        # Hand the chosen files to the app to open in the background, where the files
        # in chosen folders are found and a CSV file's dates are read, since slow
        # drives would otherwise hold up every session.
        try:
            if any(path.suffix.lower() == _CSV_SUFFIX for path in paths):
                if len(paths) > 1:
                    raise ValueError("Open a CSV file on its own.")
                self._set_status("Opening the file...", "info")
                self._on_open(
                    partial(_open_csv, paths[0], self._root),
                    paths[0].name,
                    self._opened,
                )
            else:
                self._set_status("Opening the files...", "info")
                self._on_open(
                    partial(_open_netcdf_paths, paths, self._root),
                    _data_name(paths),
                    self._opened,
                )
        except ValueError as exc:
            self._set_status(str(exc), "warning")

    def _opened(self, error: Exception | None) -> None:
        # Close the dialog once the app uses the data, or explain why it cannot.
        if error is not None:
            self._set_status(f"Could not open the data: {error}", "warning")
            return
        self._set_status("", "neutral")
        self.modal.hide()
