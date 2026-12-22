"""Session state and workflow (climate data, model and runs) of the climepi app."""

import contextlib
import html
import io
import math
import os
import pathlib
import tempfile
from collections.abc import Callable
from functools import partial
from hashlib import sha256
from threading import Lock
from typing import Any, NamedTuple
from uuid import uuid4

import numpy as np
import panel as pn
import param
import xarray as xr

from climepi import climdata, epimod
from climepi._core import ClimEpiDatasetAccessor  # noqa
from climepi.app._background import SessionTask
from climepi.app._components import (
    CONTROL_HELP,
    LINK_CSS,
    SUMMARY_CSS,
    StatusMessage,
    control_section,
    example_label,
    explain_incomplete,
    incomplete_periods_note,
    linkify,
    parameter_controls,
    source_divider,
)
from climepi.app._downloads import NotebookDownload, RetrievedData
from climepi.app._local_files import LocalFiles
from climepi.app._notebook import (
    ClimateSource,
    EpiRun,
    ExampleSource,
    ModelSpec,
    session_notebook,
)
from climepi.app._plotting import _get_scope_dict, _PlotController
from climepi.app._retrieval import ClimateDownload
from climepi.app._summary import (
    KELVIN_UNITS,
    climate_warning,
    load_point,
    summarize_climate,
    units_key,
)
from climepi.utils import _NETCDF_SIGNATURES

_EXAMPLE_LOAD_LOCK = Lock()
_EXAMPLE_DATA = "Example dataset"
# Options added once the user retrieves climate data or opens local files.
# Retrieved and local datasets are offered as options named, e.g., "Local: data.nc".
_RETRIEVED_DATA = "Retrieved"
_LOCAL_DATA = "Local"
_YEARLY_PORTION = "Suitable portion of each year"
_SUITABILITY = "Suitability values"
_MODEL_FILE = "Custom model from file"
_MAX_MODEL_FILE_MB = 20
_MAX_MODEL_TABLE_MB = 100  # once decompressed
_MODEL_FILE_HELP = (
    "A NetCDF file saved by climepi, or a CSV file with a temperature column (°C), "
    "optionally a precipitation column (mm/day), and one column of suitability values, "
    f"up to {_MAX_MODEL_FILE_MB} MB. Temperatures and precipitation must be equally "
    "spaced."
)
# Leave room for the name of the file, shown once it is chosen. The page's styles for
# inputs would otherwise hide it.
_MODEL_FILE_CSS = """
    .bk-input.filepond--root {
        min-height: 76px;
        margin-bottom: 0;
        font-size: .9rem;
    }
"""
# Style of the reason a file cannot be used, like an error's StatusMessage.
_MODEL_FILE_ERROR_STYLE = (
    "background: #fdecea; border-left: 3px solid #c0392b; border-radius: 6px; "
    "color: #8a1c13; margin-bottom: 6px; padding: 6px 10px;"
)


class _OwnClimate(NamedTuple):
    # A retrieved or local dataset, its name, where it came from and, if retrieved,
    # its files.
    dataset: xr.Dataset
    name: str
    source: ClimateSource
    files: RetrievedData | None = None


def _load_clim_data_func(
    clim_example_name: str, clim_example_base_dir: str | os.PathLike | None = None
) -> xr.Dataset:
    # Pooch's on-disk example cache is shared by all sessions.
    with _EXAMPLE_LOAD_LOCK:
        return climdata.get_example_dataset(
            clim_example_name, base_dir=clim_example_base_dir
        )


def _get_epi_model_func(
    example_name: str | None = None,
    temperature_range: tuple[float, float] | None = None,
) -> epimod.SuitabilityModel:
    # Get an example model, or one suitable in a temperature range.
    if example_name is not None and temperature_range is None:
        # Get the example model.
        epi_model = epimod.get_example_model(example_name)
    elif example_name is None and temperature_range is not None:
        # Create a new suitability model.
        epi_model = epimod.SuitabilityModel(temperature_range=temperature_range)
    else:
        raise ValueError(
            "Exactly one of example_name and temperature_range must be provided"
        )
    return epi_model


def _read_model_file(data: bytes) -> epimod.SuitabilityModel:
    # Load a suitability model from an uploaded file, refusing those that the app
    # cannot plot and run, or that could use up the server's memory.
    if len(data) > _MAX_MODEL_FILE_MB * 1024**2:
        # The upload also checks this, but in the browser.
        raise ValueError(f"The file is larger than {_MAX_MODEL_FILE_MB} MB.")
    if data.startswith(_NETCDF_SIGNATURES):
        # Without indexes, no values are loaded, not even those of coordinates.
        with xr.open_dataset(io.BytesIO(data), create_default_indexes=False) as ds:
            if ds.nbytes > _MAX_MODEL_TABLE_MB * 1024**2:
                raise ValueError(
                    f"The file has more than {_MAX_MODEL_TABLE_MB} MB of values once "
                    "decompressed."
                )
    epi_model = epimod.SuitabilityModel.from_file(io.BytesIO(data))
    assert epi_model.suitability_table is not None
    da_suitability = epi_model.suitability_table[epi_model._suitability_var_name]
    for dim in da_suitability.dims:
        if dim not in ("temperature", "precipitation"):
            reduction = (
                'average the samples using reduce(stat="mean")'
                if dim == "sample"
                else f"select one value of {dim}"
            )
            raise ValueError(
                "Suitability can only depend on temperature and precipitation, not "
                f"{dim}. In Python, {reduction}, then save the model using to_netcdf()."
            )
    units = da_suitability["temperature"].attrs.get("units")
    if units_key(units) in KELVIN_UNITS:
        raise ValueError(f"Temperatures must be in °C, but are in {units}.")
    if not np.isfinite(da_suitability).all():
        raise ValueError("Some suitability values are missing or infinite.")
    if epi_model.get_max_suitability() <= 0:
        raise ValueError("There are no suitability values above 0.")
    return epi_model


def _run_epi_model_func(
    ds_clim: xr.Dataset,
    epi_model: epimod.SuitabilityModel,
    *,
    save_path: pathlib.Path,
    return_yearly_portion_suitable: bool = False,
    suitability_threshold: float = 0,
) -> xr.Dataset:
    # Get and run the epidemiological model.
    ds_suitability = ds_clim.climepi.run_epi_model(epi_model)
    if not return_yearly_portion_suitable:
        return _compute_to_file_reopen(ds_suitability, save_path)
    save_path_suitability = save_path.with_name("ds_suitability.nc")
    try:
        with _compute_to_file_reopen(ds_suitability, save_path_suitability) as ds:
            try:
                ds_portion_suitable = ds.climepi.yearly_portion_suitable(
                    suitability_threshold=suitability_threshold, drop_incomplete=True
                )
            except ValueError as exc:
                raise explain_incomplete(exc) from exc
            return _compute_to_file_reopen(ds_portion_suitable, save_path)
    finally:
        _remove(save_path_suitability)


def _remove(path: pathlib.Path) -> None:
    # Remove a file if possible. Windows cannot remove a file that is still open (e.g.
    # after a failed write), and the session's temporary directory is removed later.
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _compute_to_file_reopen(
    ds_in: xr.Dataset, save_path: str | os.PathLike
) -> xr.Dataset:
    # Write a dataset to a file and open it again lazily, so that it is computed once.
    chunks = dict(ds_in.chunksizes)
    ds_in.to_netcdf(save_path, engine="h5netcdf", compute=False).compute()
    return xr.open_dataset(save_path, engine="h5netcdf", chunks=chunks)


class Controller(param.Parameterized):
    """Main controller class for the dashboard."""

    clim_data_option = param.ObjectSelector(
        default=_EXAMPLE_DATA, objects=[_EXAMPLE_DATA], precedence=-1
    )
    clim_example_name = param.ObjectSelector(precedence=1)
    clim_example_doc = param.String(precedence=1)
    clim_data_load_initiator = param.Event(default=False, precedence=1)
    clim_data_remove_initiator = param.Event(default=False, precedence=-1)
    clim_data_loaded = param.Boolean(default=False, precedence=-1)
    clim_data_status = param.String(default="Data not loaded", precedence=1)
    # What the data loaded contain (as HTML), and why models may not be able to use them.
    clim_data_summary = param.String(precedence=1)
    clim_data_warning = param.String(precedence=1)
    epi_model_option = param.ObjectSelector(
        default="Example model",
        objects=[
            "Example model",
            "Custom temperature-dependent suitability model",
            _MODEL_FILE,
        ],
        precedence=-1,
    )
    epi_example_name = param.ObjectSelector(precedence=1)
    epi_example_doc = param.String(precedence=1)
    epi_temperature_range = param.Range(
        default=(15, 30), bounds=(0, 50), step=0.25, precedence=-1
    )
    # The name and contents of the uploaded file.
    epi_model_file = param.Tuple(default=None, length=2, allow_None=True, precedence=-1)
    epi_model_file_help = param.String(default=_MODEL_FILE_HELP, precedence=-1)
    epi_output_choice = param.ObjectSelector(
        objects=[_YEARLY_PORTION, _SUITABILITY],
        default=_YEARLY_PORTION,
        precedence=1,
    )
    suitability_threshold = param.Number(
        default=0, bounds=(0, 1), step=0.01, precedence=-1
    )
    epi_model_run_initiator = param.Event(default=False, precedence=1)
    epi_model_ran = param.Boolean(default=False, precedence=-1)
    epi_model_status = param.String(default="Model has not been run", precedence=1)

    def __init__(
        self,
        clim_dataset_example_base_dir: str | os.PathLike | None = None,
        clim_dataset_example_names: list[str] | None = None,
        epi_model_example_names: list[str] | None = None,
        enable_custom_epi_model: bool = True,
        enable_climate_download: bool = False,
        enable_local_files: bool = False,
        local_files_root: pathlib.Path | None = None,
        **params: Any,
    ) -> None:
        self._task = SessionTask()
        self._clim_revision = 0
        self._epi_revision = 0
        super().__init__(**params)
        self.clim_plot_controller = _PlotController(task=self._task)
        self.epi_plot_controller = _PlotController(
            task=self._task, automatic_color_range=False
        )
        # Dropdowns show the examples' names, and their values are the IDs.
        clim_example_ids = clim_dataset_example_names or climdata.EXAMPLE_NAMES
        self.param.clim_example_name.objects = {
            example_label(climdata.EXAMPLES, example_id): example_id
            for example_id in clim_example_ids
        }
        self.param.clim_example_name.default = clim_example_ids[0]
        self.clim_example_name = self.param.clim_example_name.default
        self._update_clim_example_name_doc()
        epi_example_ids = epi_model_example_names or epimod.EXAMPLE_NAMES
        self.param.epi_example_name.objects = {
            example_label(epimod.EXAMPLES, example_id): example_id
            for example_id in epi_example_ids
        }
        self.param.epi_example_name.default = epi_example_ids[0]
        self.epi_example_name = self.param.epi_example_name.default
        if enable_custom_epi_model:
            self.param.epi_model_option.precedence = 1
        self._update_epi_example_doc()
        self._clim_dataset_example_base_dir = clim_dataset_example_base_dir
        # Notebooks load examples from the app's folder only if they run on the same
        # computer, as with local files, since the folders of a server are elsewhere.
        self._notebook_example_dir = (
            str(clim_dataset_example_base_dir)
            if enable_local_files and clim_dataset_example_base_dir is not None
            else None
        )
        self._ds_clim: xr.Dataset | None = None
        # Retrieved or local datasets, by climate data option.
        self._own_climate: dict[str, _OwnClimate] = {}
        self._epi_model: epimod.SuitabilityModel | None = None
        self._ds_epi: xr.Dataset | None = None
        # Where the climate data in use came from, the model selected and the run
        # shown, which a notebook reproduces.
        self._clim_source: ClimateSource | None = None
        self._clim_name = ""
        self._model_spec: ModelSpec | None = None
        self._epi_run: EpiRun | None = None
        self._temp_dir = tempfile.TemporaryDirectory(
            suffix="_climepi_app", ignore_cleanup_errors=True
        )
        self._ds_epi_path = pathlib.Path(self._temp_dir.name) / "ds_epi.nc"
        self.climate_download: ClimateDownload | None = None
        # Retrieved data kept for the session only can be moved to a folder on the
        # computer running the app.
        export = self._export_retrieved if enable_local_files else None
        # The folder local files are limited to, if any.
        self._local_files_root = local_files_root
        if enable_climate_download:
            self.climate_download = ClimateDownload(
                self._use_retrieved_climate,
                allow_folders=enable_local_files,
                on_export=export,
                root=local_files_root,
            )
        self.local_files: LocalFiles | None = None
        if enable_local_files:
            self.local_files = LocalFiles(
                self._load_local_climate,
                busy=self._task.param.busy,
                root=local_files_root,
            )
        self.notebook_download = NotebookDownload(
            self._notebook_file, export=export, root=local_files_root
        )
        self.data_controls = self._build_controls()
        self._get_epi_model()

    def _action_button(self, label: str, **options: Any) -> pn.widgets.Button:
        # A button starting an operation, unavailable while one runs.
        defaults = {
            "color": "primary",
            "margin": (6, 0),
            "sizing_mode": "stretch_width",
            "disabled": self._task.param.busy,
        }
        return pn.widgets.Button(label=label, **(defaults | options))

    def _build_controls(self) -> pn.Column:
        # Lay out the sidebar's climate data, model and notebook sections.
        help_widget = {
            "widget_type": pn.widgets.StaticText,
            "label": "",
            "styles": CONTROL_HELP,
            "stylesheets": [LINK_CSS],
        }
        clim_widgets = {
            "clim_data_option": {"label": "Climate data option"},
            "clim_example_name": {"label": "Example dataset"},
            "clim_example_doc": help_widget,
            "clim_data_load_initiator": self._action_button("Load data"),
            "clim_data_remove_initiator": self._action_button(
                "Remove dataset", color="danger", variant="outline"
            ),
        }
        # This uploads files in parts, so that they can be larger than the server's
        # limit on messages, and explains if they are too large. It is not limited to
        # some file types, since browsers do not know the type of NetCDF files, and
        # Windows can give CSV files that of Excel files.
        self._epi_model_upload = pn.widgets.FileDropper(
            label="Suitability model file",
            max_file_size=f"{_MAX_MODEL_FILE_MB}MB",
            previews=[],
            visible=False,
            margin=(6, 0),
            sizing_mode="stretch_width",
            stylesheets=[_MODEL_FILE_CSS],
        )
        self._epi_model_upload.param.watch(self._receive_epi_model_file, "value")
        model_widgets = {
            "epi_model_option": {"label": "Model option"},
            "epi_example_name": {"label": "Example model"},
            "epi_example_doc": help_widget,
            "epi_temperature_range": {"label": "Suitable temperature range (°C)"},
        }
        run_widgets = {
            "epi_model_file_help": help_widget,
            "epi_output_choice": {"label": "Model output"},
            "suitability_threshold": {
                "label": "Suitability threshold",
                "throttled": True,
                # Show as many decimals as there are, since models' ranges vary.
                "format": "0[.][00000000]",
            },
            "epi_model_run_initiator": self._action_button("Run model"),
        }
        climate_section = control_section(
            "Climate data", parameter_controls(self, clim_widgets)
        )
        dialogs = [
            dialog
            for dialog in (self.climate_download, self.local_files)
            if dialog is not None
        ]
        if dialogs:
            climate_section.extend(
                [source_divider(), *(dialog.button for dialog in dialogs)]
            )
        climate_section.extend(
            [
                StatusMessage(
                    value=self.param.clim_data_status,
                    margin=(6, 0, 0, 0),
                    sizing_mode="stretch_width",
                ),
                pn.Column(
                    StatusMessage(
                        value=self.param.clim_data_warning,
                        tone="warning",
                        margin=(6, 0, 0, 0),
                        sizing_mode="stretch_width",
                    ),
                    pn.pane.HTML(
                        self.param.clim_data_summary,
                        margin=(6, 0, 0, 0),
                        styles=CONTROL_HELP,
                        stylesheets=[SUMMARY_CSS],
                        sizing_mode="stretch_width",
                    ),
                    visible=self.param.clim_data_loaded,
                    margin=0,
                    sizing_mode="stretch_width",
                ),
            ]
        )
        return pn.Column(
            climate_section,
            control_section(
                "Suitability model",
                parameter_controls(self, model_widgets),
                self._epi_model_upload,
                parameter_controls(self, run_widgets),
                StatusMessage(
                    value=self.param.epi_model_status,
                    margin=(6, 0, 0, 0),
                    sizing_mode="stretch_width",
                ),
            ),
            control_section(
                "Reproduce in Python",
                pn.pane.Markdown(
                    "Download a Jupyter notebook with the code for the data, model "
                    "and plots in this session.",
                    margin=(6, 0, 0, 0),
                    styles=CONTROL_HELP,
                ),
                self.notebook_download.download,
                self.notebook_download.button,
            ),
            margin=0,
            sizing_mode="stretch_width",
        )

    @property
    def _threshold_used(self) -> float:
        # The suitability threshold, or zero if the model output does not use it.
        if self.epi_output_choice == _YEARLY_PORTION:
            return self.suitability_threshold
        return 0

    @param.depends("_get_epi_model", "epi_output_choice", "suitability_threshold")
    def epi_model_plot_view(self) -> pn.Row:
        """Return the epidemiological model plot."""
        epi_model = self._epi_model
        if epi_model is None:
            if self.epi_model_option == _MODEL_FILE:
                return pn.Row(
                    "Upload a suitability model file to see its suitability curve."
                )
            if self.epi_model_option != "Example model":
                low, high = self.epi_temperature_range
                if not low < high:
                    return pn.Row(
                        "Choose a temperature range with its minimum below its maximum."
                    )
            return pn.Row(
                "Select a valid epidemiological model to see its suitability curve."
            )
        if self.epi_model_option == "Example model":
            title = example_label(epimod.EXAMPLES, self.epi_example_name)
        elif self.epi_model_option == _MODEL_FILE:
            assert self.epi_model_file is not None  # the model is from the file
            title = f"Custom model: {self.epi_model_file[0]}"
        else:
            low, high = self.epi_temperature_range
            title = f"Custom model: suitable from {low:g} to {high:g} °C"
        try:
            plot = epi_model.plot_suitability(
                suitability_threshold=self._threshold_used or None,
                responsive=True,
                height=340,
                title=title,
            )
            view = pn.Row(plot, sizing_mode="stretch_width")
        except Exception as exc:
            view = pn.Row(f"Error generating plot: {exc}")
        return view

    @param.depends("clim_data_load_initiator", watch=True)
    def _load_clim_data(self) -> None:
        # Load the example dataset, or use the retrieved or local data, selected.
        if self.clim_data_loaded or self._task.busy:
            return
        if self.clim_data_option != _EXAMPLE_DATA:
            own = self._own_climate[self.clim_data_option]
            self._set_climate_dataset(own.dataset, name=own.name, source=own.source)
            return
        example_name = self.clim_example_name
        base_dir = self._clim_dataset_example_base_dir
        self._load_in_background(
            lambda: (
                _load_clim_data_func(example_name, base_dir),
                ExampleSource(example_name, self._notebook_example_dir),
            ),
            name=example_label(climdata.EXAMPLES, example_name),
        )

    def _load_in_background(
        self,
        open_dataset: Callable[[], tuple[xr.Dataset, ClimateSource]],
        *,
        name: str,
        keep_as: str | None = None,
        files: RetrievedData | None = None,
        done: Callable[[Exception | None], None] | None = None,
    ) -> None:
        # Open climate data, and find where they came from, on a worker thread, then
        # use them unless the selection changed meanwhile. Retrieved and local data are
        # kept as a climate data option of the kind given by keep_as (with their files,
        # if retrieved). If given, done is called with the error, or None, once the
        # data are used or refused. Retrieved and local data that cannot be opened leave
        # the data in use, and their status, since the dialog explains the failure.
        revision = self._clim_revision
        previous_status = self.clim_data_status
        self.clim_data_status = "Loading data..."

        def work() -> tuple[xr.Dataset, ClimateSource]:
            ds_clim, source = open_dataset()
            # Read the coordinates shown here, rather than while other sessions wait.
            return load_point(ds_clim), source

        def apply(result: tuple[xr.Dataset, ClimateSource]) -> None:
            ds_clim, source = result
            if self._clim_revision != revision:
                ds_clim.close()
                if done is not None:
                    done(ValueError("The climate data selection changed. Try again."))
                return
            option, label = None, name
            if keep_as is not None:
                option, label = self._own_option(keep_as, name, source)
            try:
                self._set_climate_dataset(ds_clim, name=label, source=source)
            except Exception:
                ds_clim.close()
                raise
            if option is not None:
                self._keep_own_climate(
                    option, _OwnClimate(ds_clim, label, source, files)
                )
            if done is not None:
                done(None)

        def fail(exc: Exception) -> None:
            if self._clim_revision == revision:
                self.clim_data_status = (
                    previous_status
                    if keep_as is not None
                    else f"Data load failed: {exc}"
                )
            if done is not None:
                done(exc)

        def discard(result: tuple[xr.Dataset, ClimateSource]) -> None:
            result[0].close()

        self._task.run(work, apply, fail, discard=discard)

    def _set_climate_dataset(
        self, ds_clim: xr.Dataset, *, name: str, source: ClimateSource
    ) -> None:
        # Validate and summarize the dataset before any of it is adopted, since the
        # caller closes a dataset that is refused.
        scope = _get_scope_dict(ds_clim)
        summary, warning = summarize_climate(ds_clim, scope), climate_warning(ds_clim)
        self.clim_plot_controller.initialize(ds_clim, name=name)
        self.epi_plot_controller.initialize()
        self._clear_epi_output()
        self._clim_source = source
        previous, self._ds_clim = self._ds_clim, ds_clim
        self._clim_name = name
        self._close_if_unused(previous)
        if scope["temporal"] != "yearly" and ds_clim.sizes["time"] > 1:
            self.param.epi_output_choice.objects = [_YEARLY_PORTION, _SUITABILITY]
        else:
            self.epi_output_choice = _SUITABILITY
            self.param.epi_output_choice.objects = [_SUITABILITY]
        self.clim_data_summary, self.clim_data_warning = summary, warning
        self.clim_data_status = f"Data loaded: {name}"
        self.clim_data_loaded = True
        self._revert_epi_model_run_status()
        self._update_notebook_download()

    def _use_retrieved_climate(
        self, files: RetrievedData, done: Callable[[Exception | None], None]
    ) -> None:
        # Open data retrieved online in the background, offering them as a climate data
        # option, and report the outcome to the dialog.
        if self._task.busy:
            raise ValueError("Wait for the current operation to finish and try again.")
        self._load_in_background(
            lambda: (files.open_dataset(), files.source),
            name=files.name,
            keep_as=_RETRIEVED_DATA,
            files=files,
            done=done,
        )

    def _export_retrieved(
        self,
        files: RetrievedData,
        folder: pathlib.Path,
        done: Callable[[Exception | None], None],
    ) -> None:
        # Move retrieved files to a folder in the background, then use the data there
        # wherever they were used. Windows cannot move open files, so the datasets
        # opened from them are closed, and the data opened again once moved (or from
        # where they were, if they could not be moved).
        if self._task.busy:
            raise ValueError("Wait for the current operation to finish and try again.")
        owners = {
            option: own
            for option, own in self._own_climate.items()
            if own.files is files
        }

        def work() -> tuple[dict[str, xr.Dataset], Exception | None]:
            error = None
            # Keep the files until the data are opened again, since files that were
            # retired and could not be moved would otherwise be removed in between.
            with files.kept():
                try:
                    files.export(
                        folder,
                        [own.dataset for own in owners.values()],
                        root=self._local_files_root,
                    )
                except Exception as exc:
                    error = exc
                return {
                    option: load_point(files.open_dataset()) for option in owners
                }, error

        def apply(result: tuple[dict[str, xr.Dataset], Exception | None]) -> None:
            reopened, error = result
            for option, dataset in reopened.items():
                old = owners[option].dataset
                # The plots shown and their settings are kept, since the data are the
                # same.
                self._own_climate[option] = owners[option]._replace(
                    dataset=dataset, source=files.source
                )
                if self._ds_clim is old:
                    self._ds_clim = dataset
                    self._clim_source = files.source
                    self.clim_plot_controller.replace_dataset(dataset)
                old.close()
            self._update_notebook_download()
            done(error)

        def discard(result: tuple[dict[str, xr.Dataset], Exception | None]) -> None:
            for dataset in result[0].values():
                dataset.close()

        self._task.run(work, apply, done, discard=discard)

    @property
    def _files_in_use(self) -> RetrievedData | None:
        # The files of the climate data in use, if they were retrieved.
        for own in self._own_climate.values():
            if own.dataset is self._ds_clim:
                return own.files
        return None

    def _update_notebook_download(self) -> None:
        # Offer to export the climate data in use before downloading a notebook if
        # they are kept for the session only.
        self.notebook_download.update(self._files_in_use)

    def _load_local_climate(
        self,
        open_dataset: Callable[[], tuple[xr.Dataset, ClimateSource]],
        name: str,
        done: Callable[[Exception | None], None],
    ) -> None:
        # Open local files in the background, offering them as a climate data option,
        # and report the outcome to the dialog.
        if self._task.busy:
            raise ValueError("Wait for the current operation to finish and try again.")
        self._load_in_background(
            open_dataset, name=name, keep_as=_LOCAL_DATA, done=done
        )

    def _own_option(
        self, kind: str, name: str, source: ClimateSource
    ) -> tuple[str, str]:
        # Choose the climate data option, and the name, of retrieved or local data:
        # those of earlier data from the same source, which they replace, or else ones
        # not yet used, numbered if need be (e.g. "Local: data.nc (2)").
        for option, own in self._own_climate.items():
            if own.source == source:
                return option, own.name
        label, number = name, 1
        while f"{kind}: {label}" in self._own_climate:
            number += 1
            label = f"{name} ({number})"
        return f"{kind}: {label}", label

    def _keep_own_climate(self, option: str, own: _OwnClimate) -> None:
        # Offer the dataset in use as a climate data option, replacing an earlier one.
        previous = self._own_climate.get(option)
        self._own_climate[option] = own
        if previous is not None:
            self._close_if_unused(previous.dataset)
        selector = self.param.clim_data_option
        if option not in selector.objects:
            selector.objects = [*selector.objects, option]
            selector.precedence = 1
        # Switching the option reverts the load status, so restore it afterwards.
        self.clim_data_option = option
        self.clim_data_status = f"Data loaded: {own.name}"
        self.clim_data_loaded = True
        self._update_notebook_download()

    @param.depends("clim_data_remove_initiator", watch=True)
    def _remove_clim_data(self) -> None:
        # Remove the retrieved or local dataset selected from the session, with its
        # plots and model output if it is in use. Only temporary files are deleted.
        option = self.clim_data_option
        if self._task.busy or option not in self._own_climate:
            return
        own = self._own_climate.pop(option)
        # Select another option before taking this one off the list.
        self.clim_data_option = _EXAMPLE_DATA
        selector = self.param.clim_data_option
        selector.objects = [other for other in selector.objects if other != option]
        if not self._own_climate:
            selector.precedence = -1
        if self._ds_clim is own.dataset:
            self.clim_plot_controller.initialize()
            self.epi_plot_controller.initialize()
            self._clear_epi_output()
            self._ds_clim = self._clim_source = None
            self._clim_name = ""
            self._update_notebook_download()
        self._close_if_unused(own.dataset)
        if own.files is not None:
            assert self.climate_download is not None
            self.climate_download.discard(own.files)
        # Switching the option reverts the load status, so set it afterwards.
        self.clim_data_status = f"Data removed: {own.name}"

    def _close_if_unused(self, dataset: xr.Dataset | None) -> None:
        # Retrieved and local datasets stay open so they can be selected again.
        kept = [self._ds_clim, *(own.dataset for own in self._own_climate.values())]
        if dataset is not None and all(dataset is not other for other in kept):
            dataset.close()

    @param.depends(
        "epi_model_option",
        "epi_example_name",
        "epi_temperature_range",
        "epi_model_file",
        watch=True,
    )
    def _get_epi_model(self) -> None:
        # Get the suitability model selected, and what it is for notebooks.
        self._epi_model = None
        self._model_spec = None
        if self.epi_model_option == "Example model":
            example_name = self.epi_example_name
            temperature_range = None
        elif self.epi_model_option == "Custom temperature-dependent suitability model":
            example_name = None
            temperature_range = self.epi_temperature_range
            if not temperature_range[0] < temperature_range[1]:
                # A model suitable at no temperatures is refused.
                return
        elif self.epi_model_option == _MODEL_FILE:
            self._get_uploaded_epi_model()
            return
        else:
            self.epi_model_status = (
                f"Unrecognized epidemiological model option: {self.epi_model_option}"
            )
            raise ValueError(self.epi_model_status)
        try:
            epi_model = _get_epi_model_func(
                example_name=example_name, temperature_range=temperature_range
            )
        except Exception as exc:
            self.epi_model_status = f"Error getting epidemiological model: {exc}"
            raise
        self._epi_model = epi_model
        self._model_spec = ModelSpec(
            example_name=example_name,
            temperature_range=(
                None
                if temperature_range is None
                else (temperature_range[0], temperature_range[1])
            ),
        )
        self._update_suitability_threshold()

    def _receive_epi_model_file(self, _event: param.parameterized.Event) -> None:
        # Use the file uploaded, or none if it was removed or is being replaced.
        files = self._epi_model_upload.value
        epi_model_file = None
        if files:
            # Panel keeps files that were not removed first, so take each as it arrives.
            file_name, contents = files.popitem()
            if isinstance(contents, str):
                # Panel decodes text files if they are in UTF-8.
                contents = contents.encode("utf-8")
            epi_model_file = (file_name, contents)
        if self.epi_model_option == _MODEL_FILE:
            self.epi_model_file = epi_model_file
        else:
            # An upload that finishes after another option was selected must not affect
            # that model. The file is read if its option is selected again.
            with param.parameterized.discard_events(self):
                self.epi_model_file = epi_model_file

    def _get_uploaded_epi_model(self) -> None:
        # Get the model in the uploaded file, if any, or explain why it cannot be used.
        error = ""
        if self.epi_model_file is not None:
            file_name, contents = self.epi_model_file
            try:
                self._epi_model = _read_model_file(contents)
            except Exception as exc:
                error = (
                    f'<div role="alert" style="{_MODEL_FILE_ERROR_STYLE}">'
                    f"{html.escape(f'Could not use {file_name}. {exc}')}</div>"
                )
            else:
                self._model_spec = ModelSpec(
                    file_name=file_name,
                    file_sha256=sha256(contents).hexdigest(),
                )
        self.epi_model_file_help = error + _MODEL_FILE_HELP
        self._update_suitability_threshold()

    @param.depends("epi_model_run_initiator", watch=True)
    def _run_epi_model(self) -> None:
        # Run the suitability model on the climate data in the background.
        if self.epi_model_ran or self._task.busy:
            return
        ds_clim = self._ds_clim
        if not self.clim_data_loaded or ds_clim is None:
            self.epi_model_status = "Need to load climate data"
            return
        epi_model, model_spec = self._epi_model, self._model_spec
        if epi_model is None or model_spec is None:
            self.epi_model_status = "Need to select a valid epidemiological model"
            return
        if "temperature" not in ds_clim.data_vars:
            self.epi_model_status = (
                "Need temperature data: the climate data have no variable named "
                "temperature (in °C)"
            )
            return
        units = str(ds_clim["temperature"].attrs.get("units", ""))
        if units_key(units) in KELVIN_UNITS:
            # The app does not convert units, so refuse kelvin rather than read it as °C.
            self.epi_model_status = (
                "Need to convert temperature to °C: the climate data's temperature is "
                f"in {units}"
            )
            return
        revision = self._epi_revision
        save_path = self._ds_epi_path
        if self._ds_epi is not None:
            save_path = save_path.with_name(f"ds_epi_{uuid4().hex}.nc")
        self.epi_model_status = "Running model..."
        projection_name = f"{model_spec.label}, run on {self._clim_name}"
        run = EpiRun(
            model_spec,
            return_yearly_portion_suitable=self.epi_output_choice == _YEARLY_PORTION,
            suitability_threshold=self._threshold_used,
        )

        def discard(ds_epi: xr.Dataset) -> None:
            ds_epi.close()
            _remove(save_path)

        def apply(ds_epi: xr.Dataset) -> None:
            if self._epi_revision != revision:
                discard(ds_epi)
                return
            try:
                self.epi_plot_controller.initialize(ds_epi, name=projection_name)
            except Exception:
                discard(ds_epi)
                raise
            self._clear_epi_output()
            self._ds_epi = ds_epi
            self._ds_epi_path = save_path
            self._epi_run = run
            years = [str(year) for year in np.unique(ds_clim.time.dt.year.values)]
            note = (
                incomplete_periods_note(
                    years, [str(year) for year in ds_epi.time.dt.year.values]
                )
                if run.return_yearly_portion_suitable
                else ""
            )
            self.epi_model_status = (
                f"Model run complete. {note}" if note else "Model run complete"
            )
            self.epi_model_ran = True

        def fail(exc: Exception) -> None:
            if self._epi_revision == revision:
                self.epi_model_status = f"Model run failed: {exc}"
            _remove(save_path)

        self._task.run(
            partial(
                _run_epi_model_func,
                ds_clim,
                epi_model,
                return_yearly_portion_suitable=run.return_yearly_portion_suitable,
                suitability_threshold=run.suitability_threshold,
                save_path=save_path,
            ),
            apply,
            fail,
            discard=discard,
        )

    def _notebook_file(self) -> io.BytesIO:
        # A notebook reproducing the data, model, run and plots shown.
        files = self._files_in_use
        notebook = session_notebook(
            climate=self._clim_source,
            climate_plot=self.clim_plot_controller.plot_record,
            model=self._model_spec,
            suitability_threshold=self._threshold_used,
            run=self._epi_run,
            suitability_plot=self.epi_plot_controller.plot_record,
            address=files.address if files is not None else "",
            file_names=[path.name for path in files.paths] if files is not None else [],
        )
        return io.BytesIO(notebook.encode("utf-8"))

    def _clear_epi_output(self) -> None:
        # Close and remove the model output shown, and forget its run.
        self._epi_run = None
        if self._ds_epi is not None:
            self._ds_epi.close()
            self._ds_epi = None
            _remove(self._ds_epi_path)

    @param.depends("clim_data_option", "clim_example_name", watch=True)
    def _revert_clim_data_load_status(self) -> None:
        # Revert the climate data load status (but retain data for plotting).
        self._clim_revision += 1
        self.clim_data_status = "Data not loaded"
        self.clim_data_loaded = False

    @param.depends(
        "clim_data_option",
        "clim_example_name",
        "epi_model_option",
        "epi_example_name",
        "epi_temperature_range",
        "epi_model_file",
        "epi_output_choice",
        "suitability_threshold",
        watch=True,
    )
    def _revert_epi_model_run_status(self) -> None:
        # Revert the epi model run status (but retain data for plotting).
        self._epi_revision += 1
        self.epi_model_status = "Model has not been run"
        self.epi_model_ran = False

    @param.depends("clim_data_option", "clim_example_name", watch=True)
    def _update_clim_example_name_doc(self) -> None:
        # Name and details of the climate dataset, or a button to remove the user's own.
        if self.clim_data_option == _EXAMPLE_DATA:
            self.param.clim_data_remove_initiator.precedence = -1
            self.param.clim_example_name.precedence = 1
            self.clim_example_doc = linkify(
                str(climdata.EXAMPLES[self.clim_example_name].get("doc", ""))
            )
            self.param.clim_example_doc.precedence = 1
        else:
            self.param.clim_data_remove_initiator.precedence = 1
            self.param.clim_example_name.precedence = -1
            self.param.clim_example_doc.precedence = -1

    @param.depends("epi_model_option", "epi_example_name", watch=True)
    def _update_epi_example_doc(self) -> None:
        # Details of the epidemiological model.
        if self.epi_model_option == "Example model":
            self.epi_example_doc = linkify(
                epimod.EXAMPLES[self.epi_example_name].get("doc", "")
            )
            self.param.epi_example_doc.precedence = 1
        else:
            self.param.epi_example_doc.precedence = -1

    @param.depends("epi_model_option", watch=True)
    def _update_epi_example_model_temperature_range_precedence(self) -> None:
        # Show only the parameters of the model option selected.
        option_parameters = {
            "Example model": ["epi_example_name"],
            "Custom temperature-dependent suitability model": ["epi_temperature_range"],
            _MODEL_FILE: ["epi_model_file_help"],
        }
        if self.epi_model_option not in option_parameters:
            raise ValueError(
                f"Unrecognized epidemiological model option: {self.epi_model_option}"
            )
        for option, names in option_parameters.items():
            for name in names:
                self.param[name].precedence = (
                    1 if option == self.epi_model_option else -1
                )
        self._epi_model_upload.visible = self.epi_model_option == _MODEL_FILE

    @param.depends("epi_output_choice", watch=True)
    def _update_suitability_threshold(self) -> None:
        # Update the suitability threshold parameter.
        if self.epi_output_choice == _SUITABILITY:
            self.param.suitability_threshold.precedence = -1
        elif self.epi_output_choice == _YEARLY_PORTION:
            self.suitability_threshold = 0
            epi_model = self._epi_model
            if (
                epi_model is None
                or epi_model.temperature_range is not None
                or (
                    epi_model.suitability_table is not None
                    and np.issubdtype(
                        epi_model.suitability_table[
                            epi_model._suitability_var_name
                        ].dtype,
                        bool,
                    )
                )
            ):
                self.param.suitability_threshold.precedence = -1
            else:
                max_suitability = epi_model.get_max_suitability()
                self.param.suitability_threshold.bounds = (0, max_suitability)
                # Between 100 and 1000 steps, each a power of ten (0.01 up to 1).
                self.param.suitability_threshold.step = 10.0 ** (
                    math.floor(math.log10(max_suitability)) - 2
                )
                self.param.suitability_threshold.precedence = 1
        else:
            raise ValueError("Unrecognized epidemiological model output choice.")

    def close(self) -> None:
        """
        Stop the session's retrieval, and release its datasets and temporary files.

        Datasets and files in use by a running operation are released once it ends.
        """
        if self.climate_download is not None:
            self.climate_download.close()
        self.clim_plot_controller.close()
        self.epi_plot_controller.close()
        self._task.close(self._cleanup_datasets)

    def _cleanup_datasets(self) -> None:
        # Close the session's datasets and remove its temporary files.
        try:
            self._clear_epi_output()
            # Closing an xarray dataset twice is harmless if both refer to one.
            for dataset in (
                self._ds_clim,
                *(own.dataset for own in self._own_climate.values()),
            ):
                if dataset is not None:
                    dataset.close()
        finally:
            self._temp_dir.cleanup()
