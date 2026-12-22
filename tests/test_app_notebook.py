"""Unit tests for the _notebook module of the app subpackage."""

from datetime import datetime, timezone
from hashlib import sha256
from unittest.mock import patch

import nbformat
import pytest
import xarray.testing as xrt

import climepi  # noqa
import climepi.app._controller as app_controller
from climepi import epimod
from climepi.app import _notebook as notebook
from climepi.app._code import Call, Loop, PlotRecipe, PlotRecord
from climepi.app._local_files import CsvSource
from climepi.testing.fixtures import generate_dataset


def _run(code, namespace=None):
    # Run code, returning the variables it defines.
    namespace = {} if namespace is None else namespace
    exec(code, namespace)
    return namespace


def _code_cells(text):
    # The code of each code cell of a notebook, after checking it is valid.
    nb = nbformat.reads(text, as_version=4)
    nbformat.validate(nb)
    return [cell.source for cell in nb.cells if cell.cell_type == "code"]


def test_example_source():
    """Test the code loading an example dataset."""
    source = notebook.ExampleSource("isimip_cities_daily")
    assert source.code("ds") == (
        'ds = climdata.get_example_dataset("isimip_cities_daily")'
    )
    assert source.modules == ("climdata",)
    source = notebook.ExampleSource("isimip_cities_daily", base_dir="some/dir")
    assert source.code("ds") == (
        'ds = climdata.get_example_dataset("isimip_cities_daily", base_dir="some/dir")'
    )


@pytest.mark.parametrize(
    "data_source,years,years_code",
    [
        ("lens2", [2020, 2021, 2022, 2023], "list(range(2020, 2024))"),
        ("isimip", [2020, 2030], "[2020, 2030]"),
        ("arise", [2035, 2036], "[2035, 2036]"),
    ],
)
@pytest.mark.parametrize("save_dir", [None, r"C:\Users\me\climate data"])
def test_retrieved_source(data_source, years, years_code, save_dir):
    """
    Test the code retrieving data, which saves them to open later.

    Data the app saved or exported to a folder are opened from there. Data it kept for
    the session only are retrieved again, to a folder next to the notebook.
    """
    subset = {
        "years": years,
        "scenarios": ["ssp370"],
        "locations": ["Oxford, United Kingdom"],
        "lons": [-1.25],
        "lats": [51.75],
    }
    source = notebook.RetrievedSource(data_source, "monthly", subset, save_dir)
    code = source.code("ds")
    assert f'        "years": {years_code},' in code.splitlines()
    assert ("max_subset_wait_time=600" in code) == (data_source == "isimip")
    with patch.object(climepi.climdata, "get_climate_data") as get_climate_data:
        _run(code, {"climdata": climepi.climdata})
    kwargs = {"max_subset_wait_time": 600} if data_source == "isimip" else {}
    get_climate_data.assert_called_once_with(
        data_source,
        frequency="monthly",
        subset=subset,
        save_dir=save_dir or "climate_data",
        **kwargs,
    )
    if save_dir is None:
        assert source.note == (
            "The app kept these data for its session only, so they are downloaded "
            "again, to the `climate_data` folder, the first time this cell runs, and "
            "opened from there after that. To open the files the app retrieved "
            "instead, export them to a folder in the app before downloading the "
            "notebook."
        )
    else:
        assert f"saved in `{save_dir}`" in source.note
        assert "export" not in source.note


def test_model_spec():
    """Test the code defining example and custom suitability models."""
    example = notebook.ModelSpec(example_name="mordecai_ae_aegypti_niche")
    assert example.code() == (
        'suitability_model = epimod.get_example_model("mordecai_ae_aegypti_niche")'
    )
    custom = notebook.ModelSpec(temperature_range=(15.0, 30.0))
    assert custom.code("model") == (
        "model = epimod.SuitabilityModel(temperature_range=(15.0, 30.0))"
    )
    model = _run(custom.code("model"), {"epimod": epimod})["model"]
    assert model.temperature_range == (15.0, 30.0)
    assert example.note == custom.note == ""
    uploaded = notebook.ModelSpec(file_name="curve.csv")
    assert uploaded.code() == (
        'suitability_model = epimod.SuitabilityModel.from_file("curve.csv")'
    )
    assert "`curve.csv`" in uploaded.note


@patch.dict(epimod.EXAMPLES, {"unnamed": {}})
def test_model_spec_label():
    """Test that models are labeled by their example's name, ID or temperatures."""
    example = notebook.ModelSpec(example_name="mordecai_ae_aegypti_niche")
    assert example.label == "Ae. aegypti niche (Mordecai et al.)"
    assert notebook.ModelSpec(example_name="unnamed").label == "unnamed"
    custom = notebook.ModelSpec(temperature_range=(15.0, 30.0))
    assert custom.label == "custom model suitable from 15 to 30 °C"
    uploaded = notebook.ModelSpec(file_name="curve.csv")
    assert uploaded.label == "custom model from curve.csv"


@pytest.mark.parametrize(
    "yearly,threshold,arguments",
    [
        (False, 0, ""),
        (True, 0, ", return_yearly_portion_suitable=True, drop_incomplete=True"),
        (
            True,
            0.5,
            ", return_yearly_portion_suitable=True, suitability_threshold=0.5, "
            "drop_incomplete=True",
        ),
    ],
)
def test_epi_run(yearly, threshold, arguments):
    """Test the code running a model, with only the options that apply."""
    run = notebook.EpiRun(notebook.ModelSpec(example_name="m"), yearly, threshold)
    code = run.code().replace("\n", "").replace("    ", " ").replace(",)", ")")
    code = code.replace("( ", "(").replace(", )", ")")
    assert code == (
        f"ds_suitability = ds_clim.climepi.run_epi_model(suitability_model{arguments})"
    )


def _record(name):
    # A plot record whose plot is a call on the dataset.
    return PlotRecord((Call("compute"),), PlotRecipe([[Call(name)]]))


def test_session_notebook_steps():
    """Test that a notebook includes only the steps carried out."""
    model = notebook.ModelSpec(example_name="model")
    text = notebook.session_notebook(
        climate=None,
        climate_plot=None,
        model=model,
        run=None,
        suitability_plot=None,
    )
    cells = _code_cells(text)
    assert cells == [
        "import climepi  # noqa (registers the climepi accessor for xarray datasets)\n"
        "from climepi import epimod",
        'suitability_model = epimod.get_example_model("model")\n'
        "suitability_model.plot_suitability()",
    ]

    run = notebook.EpiRun(notebook.ModelSpec(temperature_range=(1, 2)), True)
    text = notebook.session_notebook(
        climate=notebook.ExampleSource("data"),
        climate_plot=_record("plot_climate"),
        model=model,
        run=run,
        suitability_plot=_record("plot_suitability"),
    )
    cells = _code_cells(text)
    assert cells[0].endswith("from climepi import climdata, epimod")
    assert cells[1].endswith("\nds_clim")
    assert cells[2] == (
        "ds_clim_plot = ds_clim.compute()\n"
        "climate_plot = ds_clim_plot.plot_climate()\n"
        "climate_plot"
    )
    # The model run is shown, rather than the model selected since.
    assert "SuitabilityModel(temperature_range=(1, 2))" in cells[3]
    assert cells[3].endswith("\nsuitability_model.plot_suitability()")
    assert cells[4].endswith("\nds_suitability")
    assert cells[5].startswith("ds_suitability_plot = ds_suitability.compute()")

    # A run is only shown with its climate data, and plots only once drawn.
    text = notebook.session_notebook(
        climate=notebook.ExampleSource("data"),
        climate_plot=None,
        model=model,
        run=None,
        suitability_plot=None,
    )
    assert len(_code_cells(text)) == 3


def test_session_notebook_provenance():
    """Test that a notebook ends with the details that its code does not show."""

    def provenance(model, **kwargs):
        with patch.object(notebook, "datetime", autospec=True) as mock_datetime:
            mock_datetime.now.return_value = datetime(2026, 1, 2, 3, 4)
            text = notebook.session_notebook(
                climate=None,
                climate_plot=None,
                model=model,
                run=None,
                suitability_plot=None,
                **kwargs,
            )
        mock_datetime.now.assert_called_once_with(timezone.utc)
        cell = nbformat.reads(text, as_version=4).cells[-1]
        assert cell.cell_type == "markdown"
        return cell.source.splitlines()

    created = (
        "- Created on 2026-01-02 at 03:04 UTC, using climepi " + climepi.__version__
    )
    assert provenance(notebook.ModelSpec(example_name="model")) == [
        "## Provenance",
        "",
        created,
    ]
    assert provenance(
        notebook.ModelSpec(file_name="curve.csv", file_sha256="abc"),
        address="Oxford, England",
        file_names=["a.nc", "b.nc"],
    ) == [
        "## Provenance",
        "",
        created,
        "- Address found for the place name: Oxford, England",
        "- Climate data files retrieved: `a.nc`, `b.nc`",
        "- Suitability model file uploaded: `curve.csv` (SHA-256: `abc`)",
    ]


@pytest.mark.parametrize("with_run", [False, True])
def test_session_notebook_threshold(with_run):
    """Test that the threshold of the run, or else the app, is marked on the plot."""
    model = notebook.ModelSpec(example_name="model")
    text = notebook.session_notebook(
        climate=None,
        climate_plot=None,
        model=model,
        run=notebook.EpiRun(model, True, 0.2) if with_run else None,
        suitability_plot=None,
        suitability_threshold=0.3,
    )
    threshold = 0.2 if with_run else 0.3
    assert _code_cells(text)[-1].endswith(
        f"\nsuitability_model.plot_suitability(suitability_threshold={threshold})"
    )


@pytest.mark.parametrize("climate", [None, notebook.ExampleSource("data")])
def test_session_notebook_without_model(climate):
    """Test that a notebook leaves out the model if the app shows none."""
    text = notebook.session_notebook(
        climate=climate, climate_plot=None, model=None, run=None, suitability_plot=None
    )
    cells = _code_cells(text)
    assert cells[0].splitlines()[1:] == (
        [] if climate is None else ["from climepi import climdata"]
    )
    assert len(cells) == (1 if climate is None else 2)
    assert "uitability model" not in text
    assert "## Provenance" in text


def test_imports_for_local_files():
    """Test that notebooks import the packages their data sources use."""
    source = CsvSource("series.csv", {"date": "time", "temperature": "temperature"})
    plot = PlotRecord((), PlotRecipe([], loop=Loop(["x"], [(1,)], [], [])))
    assert notebook._imports(source, [plot]).splitlines() == [
        "import holoviews as hv",
        "import pandas as pd",
        "import xarray as xr",
        "",
        "import climepi  # noqa (registers the climepi accessor for xarray datasets)",
        "from climepi import epimod",
    ]


@patch("climepi.app._controller.climdata.get_example_dataset", autospec=True)
@patch.dict(
    "climepi.app._controller.climdata.EXAMPLES", {"data": {"name": "Named data"}}
)
def test_session_notebook_reproduces_app(mock_get_example_dataset):
    """
    Test that a notebook downloaded from the app reproduces its results.

    The notebook loads examples by their IDs, rather than the names the app shows.
    """
    ds = generate_dataset(frequency="monthly", extra_dims={"realization": [0, 1, 2]})
    ds = ds.climepi.sel_geo("SCG")
    mock_get_example_dataset.return_value = ds
    controller = app_controller.Controller(clim_dataset_example_names=["data"])
    try:
        controller.param.trigger("clim_data_load_initiator")
        controller.clim_plot_controller.param.trigger("plot_initiator")
        controller.epi_model_option = "Custom temperature-dependent suitability model"
        controller.epi_temperature_range = (0, 0.5)
        controller.param.trigger("epi_model_run_initiator")
        controller.epi_plot_controller.param.trigger("plot_initiator")
        assert controller.epi_plot_controller.plot_generated
        cells = _code_cells(controller._notebook_file().read().decode("utf-8"))
        assert controller.clim_data_status == "Data loaded: Named data"
        assert "Named data" not in "\n".join(cells)
        namespace = _run("\n".join(cells))
        mock_get_example_dataset.assert_called_with("data")
        xrt.assert_identical(
            namespace["ds_clim_plot"], controller.clim_plot_controller._plotter._ds
        )
        xrt.assert_allclose(
            namespace["ds_suitability"].compute(), controller._ds_epi.compute()
        )
        xrt.assert_allclose(
            namespace["ds_suitability_plot"],
            controller.epi_plot_controller._plotter._ds,
        )
    finally:
        controller.close()


def test_session_notebook_reproduces_uploaded_model(tmp_path, monkeypatch):
    """Test that a notebook loads an uploaded model from the file saved beside it."""
    data = b"temperature,risk\n10,0\n20,0.8\n30,0.4\n"
    controller = app_controller.Controller()
    try:
        controller.epi_model_option = "Custom model from file"
        controller._epi_model_upload.value = {"curve.csv": data}
        controller.suitability_threshold = 0.5
        text = controller._notebook_file().read().decode("utf-8")
        expected = controller._epi_model
    finally:
        controller.close()
    nb = nbformat.reads(text, as_version=4)
    assert any("Save that file in the same folder" in cell.source for cell in nb.cells)
    assert sha256(data).hexdigest() in nb.cells[-1].source
    (tmp_path / "curve.csv").write_bytes(data)
    monkeypatch.chdir(tmp_path)
    cells = _code_cells(text)
    assert "suitability_threshold=0.5" in cells[-1]
    namespace = _run("\n".join(cells))
    xrt.assert_identical(
        namespace["suitability_model"].suitability_table, expected.suitability_table
    )
