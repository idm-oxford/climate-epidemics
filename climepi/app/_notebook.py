"""Jupyter notebooks reproducing the steps carried out in an app session."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar, Protocol

import nbformat
import numpy as np

import climepi
from climepi import epimod
from climepi.app._code import Call, Expression, PlotRecord, assignment, literal_code
from climepi.app._components import example_label
from climepi.climdata._data_request_class import SubsetPartial

_INDENT = "    "
# Where data retrieved for the session only are saved, relative to the notebook.
SAVE_DIR = "climate_data"


class ClimateSource(Protocol):
    """Where a session's climate data came from, and how to load them in code."""

    #: Import statements for packages other than climepi used by the code.
    packages: ClassVar[tuple[str, ...]]
    #: climepi subpackages used by the code.
    modules: ClassVar[tuple[str, ...]]

    @property
    def note(self) -> str:
        """A note on loading the data, shown above the code."""
        ...

    def code(self, target: str) -> str:
        """Write code loading the data into a variable."""
        ...


@dataclass(frozen=True)
class ExampleSource:
    """
    An example climate dataset.

    Parameters
    ----------
    name : str
        Identifier of the example dataset (a key of ``climdata.EXAMPLES``).
    base_dir : str, optional
        Folder the example dataset is saved in, if not climepi's default cache.
    """

    name: str
    base_dir: str | None = None

    packages: ClassVar[tuple[str, ...]] = ()
    modules: ClassVar[tuple[str, ...]] = ("climdata",)
    note: ClassVar[str] = (
        "Example datasets are downloaded the first time they are used."
    )

    def code(self, target: str) -> str:
        """Write code loading the example dataset into a variable."""
        kwargs = {} if self.base_dir is None else {"base_dir": self.base_dir}
        return assignment(
            target, "climdata", Call("get_example_dataset", (self.name,), kwargs)
        )


@dataclass(frozen=True)
class RetrievedSource:
    """
    Climate data retrieved from a data source supported by climdata.

    Parameters
    ----------
    data_source : str
        Identifier of the data source (e.g. "lens2").
    frequency : str
        Frequency of the data ("daily", "monthly" or "yearly").
    subset : dict
        The subset retrieved, as passed to :func:`climepi.climdata.get_climate_data`.
    save_dir : str, optional
        Absolute path of the folder the data were saved in, or None if they were kept
        for the session only (the code then saves them next to the notebook).
    """

    data_source: str
    frequency: str
    subset: SubsetPartial = field(hash=False)
    save_dir: str | None = None

    packages: ClassVar[tuple[str, ...]] = ()
    modules: ClassVar[tuple[str, ...]] = ("climdata",)

    @property
    def note(self) -> str:
        """Say where the data are opened from, or retrieved to."""
        if self.save_dir is not None:
            return (
                "The data are opened from the files the app saved in "
                f"`{self.save_dir}`, and retrieved to that folder again if they are no "
                "longer there."
            )
        return (
            "The app kept these data for its session only, so they are downloaded "
            f"again, to the `{SAVE_DIR}` folder, the first time this cell runs, and "
            "opened from there after that. To open the files the app retrieved "
            "instead, export them to a folder in the app before downloading the "
            "notebook."
        )

    def code(self, target: str) -> str:
        """Write code retrieving the data, or opening them once saved."""
        lines = [
            f"{target} = climdata.get_climate_data(",
            f"{_INDENT}{literal_code(self.data_source)},",
            f"{_INDENT}frequency={literal_code(self.frequency)},",
            f"{_INDENT}subset={{",
        ]
        for key, value in self.subset.items():
            years = np.asarray(value) if key == "years" else None
            if years is not None and years.size > 2 and np.all(np.diff(years) == 1):
                value = Expression(f"list(range({years[0]}, {years[-1] + 1}))")
            lines.append(f"{_INDENT * 2}{literal_code(key)}: {literal_code(value)},")
        save_dir = literal_code(self.save_dir or SAVE_DIR)
        lines += [f"{_INDENT}}},", f"{_INDENT}save_dir={save_dir},"]
        if self.data_source.startswith("isimip"):
            # ISIMIP prepares subsets on its server, which can take several minutes.
            lines.append(f"{_INDENT}max_subset_wait_time=600,")
        return "\n".join([*lines, ")"])


@dataclass(frozen=True)
class ModelSpec:
    """
    A suitability model: an example, one with a temperature range or one from a file.

    Parameters
    ----------
    example_name : str, optional
        Identifier of the example model (a key of ``epimod.EXAMPLES``).
    temperature_range : tuple of float, optional
        Temperatures (°C) between which conditions are suitable.
    file_name : str, optional
        Name of an uploaded file with the model's suitability table.
    file_sha256 : str, optional
        SHA-256 hash of the uploaded file, which identifies its contents.
    """

    example_name: str | None = None
    temperature_range: tuple[float, float] | None = None
    file_name: str | None = None
    file_sha256: str | None = None

    @property
    def label(self) -> str:
        """Name the model readably, e.g. for plots of its results."""
        if self.example_name is not None:
            return example_label(epimod.EXAMPLES, self.example_name)
        if self.file_name is not None:
            return f"custom model from {self.file_name}"
        assert self.temperature_range is not None
        low, high = self.temperature_range
        return f"custom model suitable from {low:g} to {high:g} °C"

    @property
    def note(self) -> str:
        """A note on defining the model, shown above the code, if one is needed."""
        if self.file_name is None:
            return ""
        return (
            f"The model was uploaded to the app from the file `{self.file_name}`. Save "
            "that file in the same folder as this notebook before running this cell."
        )

    def code(self, target: str = "suitability_model") -> str:
        """Write code defining the model."""
        if self.example_name is not None:
            call = Call("get_example_model", (self.example_name,))
        elif self.file_name is not None:
            call = Call("SuitabilityModel.from_file", (self.file_name,))
        else:
            assert self.temperature_range is not None
            call = Call(
                "SuitabilityModel",
                kwargs={"temperature_range": tuple(self.temperature_range)},
            )
        return assignment(target, "epimod", call)


@dataclass(frozen=True)
class EpiRun:
    """
    A run of a suitability model on the climate data.

    Parameters
    ----------
    model : ModelSpec
        The model run.
    return_yearly_portion_suitable : bool
        Whether the portion of each year that is suitable was computed.
    suitability_threshold : float
        Suitability above which conditions count as suitable for the portion.
    """

    model: ModelSpec
    return_yearly_portion_suitable: bool
    suitability_threshold: float = 0

    def code(self) -> str:
        """Write code running the model on the climate data."""
        kwargs: dict[str, Any] = {}
        if self.return_yearly_portion_suitable:
            kwargs["return_yearly_portion_suitable"] = True
            if self.suitability_threshold:
                kwargs["suitability_threshold"] = self.suitability_threshold
            # As in the app, years the data do not fully cover are left out.
            kwargs["drop_incomplete"] = True
        call = Call("climepi.run_epi_model", (Expression("suitability_model"),), kwargs)
        return assignment("ds_suitability", "ds_clim", call)


def _imports(
    climate: ClimateSource | None, plots: list[PlotRecord], *, model: bool = True
) -> str:
    # Import statements for the packages and climepi subpackages the code uses.
    packages = sorted(
        {
            *(climate.packages if climate is not None else ()),
            *(package for plot in plots for package in plot.packages),
        }
    )
    modules = sorted(
        {
            *(["epimod"] if model else []),
            *(climate.modules if climate is not None else ()),
        }
    )
    lines = [
        *packages,
        *([""] if packages else []),
        "import climepi  # noqa (registers the climepi accessor for xarray datasets)",
        *([f"from climepi import {', '.join(modules)}"] if modules else []),
    ]
    return "\n".join(lines)


def _provenance(
    model: ModelSpec | None, address: str, file_names: Sequence[str]
) -> str:
    # Record what the notebook's code does not show about where its results came from.
    created = datetime.now(timezone.utc)
    lines = [
        f"- Created on {created:%Y-%m-%d at %H:%M} UTC, using climepi "
        f"{climepi.__version__}"
    ]
    if address:
        lines.append(f"- Address found for the place name: {address}")
    if file_names:
        files = ", ".join(f"`{name}`" for name in file_names)
        lines.append(f"- Climate data files retrieved: {files}")
    if model is not None and model.file_name is not None:
        lines.append(
            f"- Suitability model file uploaded: `{model.file_name}` (SHA-256: "
            f"`{model.file_sha256}`)"
        )
    return "## Provenance\n\n" + "\n".join(lines)


def session_notebook(
    *,
    climate: ClimateSource | None,
    climate_plot: PlotRecord | None,
    model: ModelSpec | None,
    run: EpiRun | None,
    suitability_plot: PlotRecord | None,
    suitability_threshold: float = 0,
    address: str = "",
    file_names: Sequence[str] = (),
) -> str:
    """
    Write a Jupyter notebook reproducing the steps carried out in an app session.

    Parameters
    ----------
    climate : ClimateSource, optional
        Where the climate data came from, if they were loaded.
    climate_plot : PlotRecord, optional
        How the climate data plot shown was made, if any.
    model : ModelSpec, optional
        The suitability model shown, if any (if a run is given, the model run is used
        instead).
    run : EpiRun, optional
        The model run, if any.
    suitability_plot : PlotRecord, optional
        How the suitability plot shown was made, if any.
    suitability_threshold : float, optional
        Suitability threshold marked on the plot of the model if above 0 (if a run is
        given, its threshold is marked instead). Default is 0.
    address : str, optional
        Address found for the place name the climate data were retrieved for, if any.
    file_names : sequence of str, optional
        Names of the climate data files retrieved, if any.

    Returns
    -------
    str
        The notebook, in Jupyter's JSON format.
    """
    if run is not None:
        model, suitability_threshold = run.model, run.suitability_threshold
    v4 = nbformat.v4
    cells = [
        v4.new_markdown_cell(
            "# climepi app session\n\n"
            "This notebook reproduces the steps carried out in the climepi app. See the "
            "climepi documentation (https://climate-epidemics.readthedocs.io/en/latest/) "
            "for more options."
        ),
        v4.new_code_cell(
            _imports(
                climate,
                [plot for plot in (climate_plot, suitability_plot) if plot is not None],
                model=model is not None,
            )
        ),
    ]
    if climate is not None:
        cells += [
            v4.new_markdown_cell(f"## Climate data\n\n{climate.note}"),
            v4.new_code_cell(climate.code("ds_clim") + "\nds_clim"),
        ]
        if climate_plot is not None:
            cells += [
                v4.new_markdown_cell("## Climate data plot"),
                v4.new_code_cell(
                    climate_plot.code("ds_clim", "ds_clim_plot", "climate_plot")
                ),
            ]
    if model is not None:
        plot_model = Call(
            "plot_suitability",
            kwargs={"suitability_threshold": suitability_threshold}
            if suitability_threshold
            else {},
        )
        cells += [
            v4.new_markdown_cell(f"## Suitability model\n\n{model.note}".rstrip()),
            v4.new_code_cell(f"{model.code()}\nsuitability_model{plot_model.code()}"),
        ]
    if climate is not None and run is not None:
        cells += [
            v4.new_markdown_cell("## Suitability projections"),
            v4.new_code_cell(run.code() + "\nds_suitability"),
        ]
        if suitability_plot is not None:
            cells += [
                v4.new_markdown_cell("## Suitability projections plot"),
                v4.new_code_cell(
                    suitability_plot.code(
                        "ds_suitability", "ds_suitability_plot", "suitability_plot"
                    )
                ),
            ]
    cells.append(v4.new_markdown_cell(_provenance(model, address, file_names)))
    notebook = v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    return nbformat.writes(notebook)
