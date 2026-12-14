"""Climate data files retrieved by the app, their export, and notebook downloads."""

import asyncio
import contextlib
import html
import io
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

import panel as pn
import param
import xarray as xr

from climepi.app._components import CONTROL_HELP, MODAL_CSS, StatusMessage
from climepi.app._local_files import (
    FolderField,
    check_in_root,
    check_save_folder,
    open_netcdf,
)
from climepi.app._notebook import RetrievedSource

_NOTEBOOK_NAME = "climepi_session.ipynb"


@dataclass
class RetrievedData:
    """
    Climate data files retrieved by the app.

    Files in a temporary directory are removed once they are retired and nothing is
    reading them, unless they have been exported to a folder. Files saved or exported
    to a folder are kept.
    """

    # The files saved by climdata, one per scenario, model, realization and location.
    paths: list[Path]
    name: str
    # How the files were retrieved, so that the retrieval can be repeated in code.
    source: RetrievedSource
    # Full address found for a place name, if one was searched for.
    address: str = ""
    directory: TemporaryDirectory[str] | None = None
    # Whether the data are large enough that plots of them may be slow.
    large: bool = False
    # Whether the files were saved by an earlier retrieval, and only opened by this one.
    already_saved: bool = False
    _users: int = 0
    _retired: bool = False
    # Session cleanup may close datasets on a worker thread.
    _lock: Lock = field(default_factory=Lock, repr=False)

    def release(self) -> None:
        """Mark a dataset using the files as closed."""
        self._update(users=-1)

    @contextlib.contextmanager
    def kept(self) -> Iterator[None]:
        """Keep the files while the block runs, even if they are retired meanwhile."""
        self._update(users=1)
        try:
            yield
        finally:
            self._update(users=-1)

    def open_dataset(self) -> xr.Dataset:
        """Open the files lazily, keeping them until the dataset is closed."""
        # Count the dataset before opening the files, which may run on a worker thread,
        # so that they are kept if they are retired meanwhile.
        self._update(users=1)
        try:
            dataset = open_netcdf(self.paths, on_close=self.release)
        except BaseException:
            self.release()
            raise
        subset = self.source.subset
        order = {
            "scenario": subset.get("scenarios"),
            "model": subset.get("models"),
            "realization": subset.get("realizations"),
            "location": subset.get("locations"),
        }
        try:
            # Order the data as requested, as climdata.get_climate_data does.
            dataset = dataset.sel(
                {dim: values for dim, values in order.items() if values is not None}
            )
            if self.address:
                # Match sel_geo, which records the address found for a place name.
                dataset["location"].attrs["geocoded_address"] = self.address
        except BaseException:
            dataset.close()
            raise
        return dataset

    def check_export(self, folder: Path, root: Path | None = None) -> None:
        """
        Explain why the files cannot be exported to a folder, if they cannot.

        Parameters
        ----------
        folder : pathlib.Path
            The folder.
        root : pathlib.Path, optional
            The folder that local files are limited to, with its links resolved, if
            any (see :func:`check_in_root`).

        Raises
        ------
        ValueError
            If the files are already saved in a folder, the folder or a link at the name
            of one of the files is outside the root, the folder is in the temporary
            directory, or it has files of the same names, which are not replaced.
        """
        if self.directory is None:
            raise ValueError(f"These data are already saved in {self.source.save_dir}.")
        # A file moved onto a link would be moved to where the link leads.
        for path in (folder, *(folder / path.name for path in self.paths)):
            check_in_root(path, root)
        if folder.resolve().is_relative_to(Path(self.directory.name).resolve()):
            raise ValueError("Choose a folder outside the temporary folder.")
        existing = [path.name for path in self.paths if (folder / path.name).exists()]
        if existing:
            shown = (
                existing[0]
                if len(existing) == 1
                else f"{existing[0]} and {len(existing) - 1} more"
            )
            raise ValueError(
                f"{folder} already has files with the names of this selection's files "
                f"({shown}). The app does not replace them: choose another folder, or "
                "move them first."
            )

    def export(
        self,
        folder: Path,
        datasets: Sequence[xr.Dataset] = (),
        *,
        root: Path | None = None,
    ) -> None:
        """
        Move the files from the temporary directory to a folder, where they are kept.

        The files keep their names, so that :func:`climepi.climdata.get_climate_data`
        opens them from the folder. If a file cannot be moved, those already moved are
        moved back.

        Parameters
        ----------
        folder : pathlib.Path
            The folder, which must not have files of the same names.
        datasets : sequence of xarray.Dataset, optional
            Datasets opened from the files. They are closed before the files are moved,
            since Windows cannot move open files, and must be opened again afterwards.
            Open them again within :meth:`kept`, so that the files are not removed in
            between if they are retired and cannot be moved.
        root : pathlib.Path, optional
            The folder that local files are limited to, with its links resolved, if
            any. The folder is checked again here, since it may have changed since it
            was chosen.
        """
        self.check_export(folder, root)
        directory = self.directory
        assert directory is not None
        # Keep the files while the datasets are closed, which may leave nothing else
        # using them.
        with self.kept():
            for dataset in datasets:
                dataset.close()
            paths = _move_files(self.paths, folder)
            with self._lock:
                self.paths = paths
                self.directory = None
                self.source = replace(self.source, save_dir=str(folder))
            directory.cleanup()

    def retire(self) -> None:
        """Stop offering the files, and remove them once nothing is reading them."""
        self._update(retire=True)

    def _update(self, *, users: int = 0, retire: bool = False) -> None:
        # Count readers, mark the files retired, and remove them once both allow.
        with self._lock:
            self._users += users
            self._retired = self._retired or retire
            if self._retired and not self._users and self.directory is not None:
                self.directory.cleanup()


def _move_files(paths: Sequence[Path], folder: Path) -> list[Path]:
    # Move files to a folder, copying them to another drive if need be. If one cannot
    # be moved, move back those moved, leaving no partial copy.
    moved: list[Path] = []
    try:
        for path in paths:
            target = folder / path.name
            try:
                shutil.move(path, target)
            except BaseException:
                if path.exists():
                    # A copy to another drive may have stopped part way.
                    with contextlib.suppress(OSError):
                        target.unlink(missing_ok=True)
                raise
            moved.append(target)
    except BaseException:
        for path, target in zip(paths, moved, strict=False):
            shutil.move(target, path)
        raise
    return moved


# Starts moving retrieved files to a folder, and calls the last argument with the
# error, or None, once the app uses the files there.
ExportData = Callable[[RetrievedData, Path, Callable[[Exception | None], None]], None]


class DataExport(param.Parameterized):
    """
    A form moving retrieved data from the temporary folder to a folder chosen.

    The app then opens the files there, as does a notebook downloaded afterwards.
    """

    exporting = param.Boolean(default=False, doc="Whether data are being moved.")

    def __init__(
        self,
        export: ExportData,
        report: Callable[[str, str], None],
        *,
        on_exported: Callable[[], None] | None = None,
        root: Path | None = None,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self._export = export
        self._report = report
        self._on_exported = on_exported
        # The folder local files are limited to, if any.
        self._root = root
        self._files: RetrievedData | None = None
        self._folder = FolderField(
            label="Export to folder", root=root, sizing_mode="stretch_width"
        )
        self._button = pn.widgets.Button(
            label="Move data to folder",
            icon="folder-share",
            color="primary",
            margin=(5, 10),
            on_click=self._move,
        )
        self.panel = pn.Column(
            pn.pane.Markdown(
                "The files are moved out of the temporary folder and kept after the "
                "session. The app, and notebooks downloaded from it, then open them "
                "there.",
                margin=(5, 10, 0, 10),
                styles=CONTROL_HELP,
            ),
            self._folder,
            self._button,
            visible=False,
            margin=0,
            sizing_mode="stretch_width",
        )

    def show(self, files: RetrievedData) -> None:
        """
        Offer to export retrieved files, unless they are already saved in a folder.

        Parameters
        ----------
        files : RetrievedData
            The files.
        """
        if self.exporting:
            return
        if files.directory is None:
            self._report(f"These data are saved in {files.source.save_dir}.", "neutral")
            return
        self._files = files
        self._folder.disabled = self._button.disabled = False
        self.panel.visible = True

    def withdraw(self) -> None:
        """Stop offering an export, unless one is underway, leaving the form locked."""
        if not self.exporting:
            self._files = None
            self._folder.disabled = self._button.disabled = True

    def hide(self) -> None:
        """Stop offering an export, unless one is underway."""
        if not self.exporting:
            self.withdraw()
            self.panel.visible = False

    @param.depends("exporting", watch=True)
    def _update_disabled(self) -> None:
        # Lock the form while the data are moved.
        self._folder.disabled = self._button.disabled = self.exporting

    async def _move(self, _event: Any = None) -> None:
        # Check the folder entered in a worker thread, as slow drives would otherwise
        # hold up every session, then start moving the files there.
        files = self._files
        if files is None or self.exporting:
            return
        # Lock the form while the folder is checked. The export may also finish before
        # it returns.
        self.exporting = True
        try:
            folder = self._folder.path()
            await asyncio.to_thread(_check_export_folder, files, folder, self._root)
            self._report(f"Moving the data to {folder}...", "info")
            self._export(files, folder, self._done)
        except ValueError as exc:
            # A folder that cannot be used, or a busy session.
            self.exporting = False
            self._report(str(exc), "warning")

    def _done(self, error: Exception | None) -> None:
        # Report the outcome, leaving the form for another try after a failure.
        files = self._files
        assert files is not None
        self.exporting = False
        if error is not None:
            self._report(f"The data could not be moved: {error}", "danger")
            return
        self.hide()
        self._report(
            f"Climate data moved to {files.source.save_dir}. The app, and notebooks "
            "downloaded from it, now open them there.",
            "success",
        )
        if self._on_exported is not None:
            self._on_exported()


def _check_export_folder(
    files: RetrievedData, folder: Path, root: Path | None = None
) -> None:
    # Check that retrieved files can be exported to a folder, in the folder that local
    # files are limited to, if any.
    check_in_root(folder, root)
    check_save_folder(folder)
    files.check_export(folder, root)


class NotebookDownload:
    """
    Download a notebook of the session, first offering to export temporary data.

    A notebook retrieves data that the app kept in a temporary folder again when it
    runs, unless they are exported to a folder, which it opens them from.
    """

    def __init__(
        self,
        notebook: Callable[[], io.BytesIO],
        *,
        export: ExportData | None = None,
        root: Path | None = None,
    ) -> None:
        self._files: RetrievedData | None = None
        sidebar = {
            "label": "Download notebook",
            "icon": "notebook",
            "color": "primary",
            "variant": "outline",
            "margin": (6, 0),
            "sizing_mode": "stretch_width",
        }
        # The notebook is downloaded directly unless the data in use are temporary.
        # The browser downloads it as soon as the button is clicked, so a button
        # opening the dialog takes its place for temporary data.
        self.download = pn.widgets.FileDownload(
            callback=notebook, filename=_NOTEBOOK_NAME, **sidebar
        )
        self.button = pn.widgets.Button(visible=False, on_click=self._show, **sidebar)
        self._message = pn.pane.Markdown(margin=(0, 10))
        self._status = StatusMessage(
            tone="neutral", margin=(6, 10, 0, 10), sizing_mode="stretch_width"
        )
        self._export = (
            None
            if export is None
            else DataExport(
                export, self._set_status, on_exported=self._exported, root=root
            )
        )
        self._open_export = pn.widgets.Button(
            label="Export data…",
            icon="folder-share",
            color="primary",
            on_click=self._show_export,
        )
        self._notebook = pn.widgets.FileDownload(
            callback=notebook,
            filename=_NOTEBOOK_NAME,
            label="Download notebook anyway",
            icon="notebook",
            color="primary",
            variant="outline",
        )
        content = pn.Column(
            pn.pane.Markdown("## Download notebook", margin=(5, 10)),
            self._message,
            pn.FlexBox(self._open_export, self._notebook, gap="0.75rem", margin=(5, 5)),
            *([] if self._export is None else [self._export.panel]),
            self._status,
            sizing_mode="stretch_width",
        )
        self.modal = pn.Modal(content, stylesheets=[MODAL_CSS])
        if self._export is not None:
            self._export.param.watch(self._lock_download, "exporting")

    def update(self, files: RetrievedData | None) -> None:
        """
        Offer the dialog before a download if the climate data in use are temporary.

        Parameters
        ----------
        files : RetrievedData, optional
            The files of the climate data in use, if they were retrieved.
        """
        temporary = (
            self._export is not None
            and files is not None
            and files.directory is not None
        )
        self._files = files if temporary else None
        self.download.visible = not temporary
        self.button.visible = temporary

    def _show(self, _event: Any = None) -> None:
        # Open the dialog, offering to export the data in use.
        files = self._files
        if files is None:
            return
        assert self._export is not None
        if self._export.exporting:
            # Show the export underway.
            self.modal.show()
            return
        self._message.object = (
            f"The climate data in use ({html.escape(files.name)}) are in a temporary "
            "folder, removed when the session ends. Unless you export them to a folder "
            "first, the notebook downloads them again when it runs."
        )
        self._open_export.visible = True
        self._notebook.param.update(label="Download notebook anyway", variant="outline")
        self._export.hide()
        self._set_status("", "neutral")
        self.modal.show()

    def _show_export(self, _event: Any = None) -> None:
        # Show the form exporting the data in use.
        if self._files is not None and self._export is not None:
            self._open_export.visible = False
            self._export.show(self._files)

    def _exported(self) -> None:
        # Offer the notebook, which now opens the files where they were moved.
        self._message.object = "The notebook opens the climate data from their folder."
        self._notebook.param.update(label="Download notebook", variant="solid")

    def _lock_download(self, event: param.parameterized.Event) -> None:
        # The notebook depends on where the data end up.
        self._notebook.disabled = event.new

    def _set_status(self, message: str, tone: str) -> None:
        # Show a message in the dialog, in a tone given by its kind.
        self._status.param.update(value=message, tone=tone)
