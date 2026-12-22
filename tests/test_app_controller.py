"""Unit tests for the _controller module of the app subpackage."""

import hashlib
import json
import pathlib
import tempfile
from unittest.mock import MagicMock, patch

import dask
import netCDF4  # noqa (avoids warning https://github.com/pydata/xarray/issues/7259)
import numpy as np
import numpy.testing as npt
import panel as pn
import pytest
import xarray as xr
import xarray.testing as xrt
import holoviews as hv
import holoviews.testing as hvt
from geopy.location import Location

import climepi  # noqa
import climepi.app._controller as app_controller
from climepi.app._code import literal_code
import climepi.app._downloads as app_downloads
import climepi.app._local_files as app_local_files
from climepi import epimod
from climepi.app._downloads import RetrievedData
from climepi.app._local_files import NetcdfSource
from climepi.app._notebook import ExampleSource, ModelSpec, RetrievedSource
from climepi.testing.fixtures import generate_dataset

# Where test datasets supposedly came from.
LOCAL = NetcdfSource(("local.nc",))

dask.config.set(scheduler="synchronous")  # enforce synchronous scheduler


@pytest.fixture(autouse=True)
def cache_cleanup():
    """Clean up the cache after each test."""
    pn.state.clear_caches()


@pytest.fixture(autouse=True)
def offline_geocoding():
    """Keep app plot tests independent of the OpenStreetMap geocoder."""
    coordinates = {
        "gabba": (-27.4858, 153.0381),
        "lords": (51.5294, -0.1728),
        "scg": (-33.8915, 151.2247),
    }

    def geocode(query, **kwargs):
        return Location(query, coordinates[query.lower()], {})

    with patch("climepi._core.geocode", side_effect=geocode):
        yield


original_plot_map = climepi.ClimEpiDatasetAccessor.plot_map


def _plot_map(self, *args, **kwargs):
    """
    Run dataset.climepi.plot_map method but imposing rasterize=False.

    This is needed because the default rasterize=True option seems to cause an error
    when in debug mode.
    """
    return original_plot_map(self, *args, **{**kwargs, "rasterize": False})


def _retrieved_source(name):
    # Where test data with the given name were supposedly retrieved from.
    return RetrievedSource("lens2", "monthly", {"years": [2020], "scenarios": [name]})


def _retrieved(dataset, name, source=None):
    # Retrieved files, which open as the given dataset.
    files = RetrievedData([], name, source or _retrieved_source(name))
    files.open_dataset = lambda: dataset
    return files


def _refuse_to_compute(*_args, **_kwargs):
    # A Dask scheduler for operations that should not compute anything.
    raise AssertionError("Data were computed")


def _ignore(_error):
    # Ignore the outcome of opening climate data.
    pass


def _plotting_label(plot_controller):
    # The "Plotting: ..." label shown with a plot controller's settings.
    return next(
        pane.object
        for pane in plot_controller.controls.select(pn.pane.HTML)
        if str(pane.object).startswith("Plotting: ")
    )


@patch("climepi.app._controller.climdata.get_example_dataset", autospec=True)
def test_load_clim_data_func(mock_get_example_dataset):
    """Unit test for the _load_clim_data_func function."""
    mock_get_example_dataset.return_value = "mocked_example_dataset"
    result = app_controller._load_clim_data_func("some_example_name", "some/dir")
    mock_get_example_dataset.assert_called_once_with(
        "some_example_name", base_dir="some/dir"
    )
    assert result == "mocked_example_dataset"
    # A new session needs an independent dataset handle to the cached files.
    mock_get_example_dataset.return_value = "new_dataset_handle"
    result_reopened = app_controller._load_clim_data_func(
        "some_example_name", "some/dir"
    )
    assert result_reopened == "new_dataset_handle"
    assert mock_get_example_dataset.call_count == 2


@patch("climepi.app._controller.climdata.get_example_dataset", autospec=True)
@pytest.mark.parametrize("local_files", [False, True])
def test_example_source_folder(mock_get_example_dataset, local_files):
    """
    Test that notebooks load example data from the app's folder for a local app.

    A server's folder is not on the computer running the notebook, so the notebook
    uses climepi's default cache unless local files are enabled.
    """
    mock_get_example_dataset.return_value = generate_dataset(data_var="temperature")
    controller = app_controller.Controller(
        clim_dataset_example_base_dir="some/dir", enable_local_files=local_files
    )
    try:
        controller.param.trigger("clim_data_load_initiator")
        assert controller.clim_data_loaded
        assert controller._clim_source == ExampleSource(
            controller.clim_example_name, "some/dir" if local_files else None
        )
    finally:
        controller.close()


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_get_epi_model_func(mock_get_example_model):
    """Unit test for the _get_epi_model_func function."""
    # Test with example_name provided
    mock_get_example_model.return_value = "mocked_model"
    result_named = app_controller._get_epi_model_func(example_name="some_example_name")
    mock_get_example_model.assert_called_once_with("some_example_name")
    assert result_named == "mocked_model"
    # Test with temperature_range provided
    result_temp_range = app_controller._get_epi_model_func(temperature_range=(15, 30))
    assert isinstance(result_temp_range, epimod.SuitabilityModel)
    assert result_temp_range.temperature_range == (15, 30)
    # Check error if either both or neither of example_name and temperature_range are
    # provided
    with pytest.raises(
        ValueError,
        match="Exactly one of example_name and temperature_range must be provided",
    ):
        app_controller._get_epi_model_func(
            example_name="another_name", temperature_range=(0, 10)
        )
    with pytest.raises(
        ValueError,
        match="Exactly one of example_name and temperature_range must be provided",
    ):
        app_controller._get_epi_model_func()


def test_read_model_file(tmp_path):
    """Test that _read_model_file loads models, and refuses ones the app cannot use."""
    table = xr.Dataset(
        {"suitability": (("temperature", "sample"), [[0, 0.5], [1, 0.5]])},
        coords={"temperature": [10, 20]},
    )
    averaged = table.mean("sample")
    kelvin = averaged.copy()
    kelvin["temperature"].attrs["units"] = "deg_K"

    def read(suitability_table):
        path = tmp_path / "model.nc"
        epimod.SuitabilityModel(suitability_table=suitability_table).to_netcdf(path)
        return app_controller._read_model_file(path.read_bytes())

    xrt.assert_equal(read(averaged).suitability_table, averaged)
    for refused, message in [
        (
            table,
            r'not sample. In Python, average the samples using reduce\(stat="mean"',
        ),
        (
            table.rename(sample="suitability_quantile"),
            "not suitability_quantile. In Python, select one value of suitability_quan",
        ),
        (kelvin, "must be in °C, but are in deg_K"),
        (averaged * 0, "no suitability values above 0"),
        (averaged * np.nan, "missing or infinite"),
        (averaged.where(averaged < 0.5, np.inf), "missing or infinite"),
    ]:
        with pytest.raises(ValueError, match=message):
            read(refused)


@pytest.mark.parametrize("large", ["suitability", "temperature"])
def test_read_model_file_too_large(large, monkeypatch):
    """
    Test that _read_model_file refuses large files before loading them.

    A small file can have many values, of suitability or its coordinates, as they are
    compressed.
    """
    sizes = {"temperature": 2, "sample": 2}
    sizes["temperature" if large == "temperature" else "sample"] = 200_000
    table = xr.Dataset(
        {"suitability": (list(sizes), np.zeros(list(sizes.values()), dtype="int8"))},
        coords={"temperature": np.zeros(sizes["temperature"])},
    )
    contents = bytes(
        table.to_netcdf(
            engine="h5netcdf",
            encoding={name: {"zlib": True} for name in table.variables},
        )
    )
    assert len(contents) < 50_000
    from_file = MagicMock()
    monkeypatch.setattr(epimod.SuitabilityModel, "from_file", from_file)
    monkeypatch.setattr(app_controller, "_MAX_MODEL_TABLE_MB", 0.2)
    with pytest.raises(ValueError, match="more than 0.2 MB of values once decompr"):
        app_controller._read_model_file(contents)
    monkeypatch.setattr(app_controller, "_MAX_MODEL_FILE_MB", 0.001)
    for data in (contents, b"temperature,a\n" + b"1,2\n" * 1000):
        with pytest.raises(ValueError, match="larger than 0.001 MB"):
            app_controller._read_model_file(data)
    from_file.assert_not_called()


@patch("climepi.app._controller._compute_to_file_reopen", autospec=True)
@patch.object(pathlib.Path, "unlink", autospec=True)
def test_run_epi_model_func(mock_path_unlink, mock_compute_to_file_reopen):
    """Unit test for the _run_epi_model_func function."""

    def _mock_compute_to_file_reopen(ds_in, save_path):
        return ds_in

    mock_compute_to_file_reopen.side_effect = _mock_compute_to_file_reopen

    ds_clim = generate_dataset(data_var="temperature", frequency="monthly")
    ds_clim["temperature"].values = 30 * np.random.rand(*ds_clim["temperature"].shape)
    epi_model = epimod.SuitabilityModel(temperature_range=(15, 30))

    result = app_controller._run_epi_model_func(
        ds_clim,
        epi_model,
        return_yearly_portion_suitable=True,
        save_path=pathlib.Path("some/dir/ds_out.nc"),
    )
    xrt.assert_identical(
        result,
        epi_model.run(
            ds_clim, return_yearly_portion_suitable=True, drop_incomplete=True
        ),
    )
    assert mock_compute_to_file_reopen.call_count == 2
    mock_path_unlink.assert_called_once_with(
        pathlib.Path("some/dir/ds_suitability.nc"), missing_ok=True
    )
    # Data covering no whole year are explained for app users.
    ds_days = generate_dataset(data_var="temperature", frequency="daily")
    with pytest.raises(ValueError, match="Choose a finer temporal resolution"):
        app_controller._run_epi_model_func(
            ds_days,
            epi_model,
            return_yearly_portion_suitable=True,
            save_path=pathlib.Path("some/dir/ds_out.nc"),
        )


def test_remove(tmp_path):
    """Test that files are removed if possible, as Windows refuses open files."""
    path = tmp_path / "result.nc"
    path.write_text("data")
    app_controller._remove(path)
    assert not path.exists()
    app_controller._remove(path)  # already removed
    path.write_text("data")
    with patch.object(pathlib.Path, "unlink", side_effect=PermissionError):
        app_controller._remove(path)
    assert path.exists()


def test_compute_to_file_reopen():
    """Unit test for the _compute_to_file_reopen function."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ds_in = generate_dataset(data_var="temperature", frequency="monthly")
        ds_in["temperature"] = ds_in["temperature"].chunk(
            {"time": 2, "lat": 1, "lon": 1}
        )
        save_path = pathlib.Path(tmpdir) / "test.nc"

        ds_out = app_controller._compute_to_file_reopen(ds_in, save_path)
        ds_out["time_bnds"] = ds_out["time_bnds"].compute()

        assert pathlib.Path(save_path).exists(), "File not saved."
        xrt.assert_identical(ds_in, ds_out)
        for var in ["time", "lat", "lon"]:
            assert ds_out.chunks[var] == ds_in.chunks[var], f"Chunks for {var} differ."

        ds_out.close()


class TestController:
    """Unit tests for the Controller class."""

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {
            "data1": {"name": "Data one", "doc": "data1_doc"},
            "data2": {"doc": "data2_doc"},
        },
    )
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {
            "model1": {"name": "Model one", "doc": "model1_doc"},
            "model2": {"doc": "model2_doc"},
        },
    )
    def test_init(self, mock_get_example_model):
        """Unit test for the __init__ method."""

        def _mock_get_example_model(example_name):
            return epimod.SuitabilityModel(temperature_range=(1, 2))

        mock_get_example_model.side_effect = _mock_get_example_model

        controller = app_controller.Controller(
            clim_dataset_example_base_dir="some/dir",
            clim_dataset_example_names=["data1", "data2"],
            epi_model_example_names=["model1", "model2"],
            enable_custom_epi_model=True,
            enable_climate_download=True,
            enable_local_files=True,
        )
        for attr, value in [
            ("clim_data_option", "Example dataset"),
            ("clim_example_name", "data1"),
            ("clim_example_doc", "data1_doc"),
            ("clim_data_load_initiator", False),
            ("clim_data_loaded", False),
            ("clim_data_status", "Data not loaded"),
            ("epi_model_option", "Example model"),
            ("epi_example_name", "model1"),
            ("epi_example_doc", "model1_doc"),
            ("epi_temperature_range", (15, 30)),
            ("epi_output_choice", "Suitable portion of each year"),
            ("suitability_threshold", 0),
            ("epi_model_run_initiator", False),
            ("epi_model_ran", False),
            ("epi_model_status", "Model has not been run"),
            ("_clim_dataset_example_base_dir", "some/dir"),
            ("_ds_clim", None),
            ("_ds_epi", None),
        ]:
            assert getattr(controller, attr) == value, (
                f"Unexpected value for {attr}: expected {value}, "
                f"got {getattr(controller, attr)}"
            )
        # The example dropdowns show names (or IDs, for examples without one), and
        # their values are the IDs.
        selects = {
            select.name: select
            for select in controller.data_controls.select(pn.widgets.Select)
        }
        assert selects["Example dataset"].options == {
            "Data one": "data1",
            "data2": "data2",
        }
        assert selects["Example dataset"].value == "data1"
        assert selects["Example model"].options == {
            "Model one": "model1",
            "model2": "model2",
        }
        assert selects["Example model"].value == "model1"
        selects["Example dataset"].value = "data2"
        assert controller.clim_example_name == "data2"
        assert controller.clim_example_doc == "data2_doc"
        # The option selector appears once retrieved or local data are kept.
        assert controller.param.clim_data_option.objects == ["Example dataset"]
        assert controller.param.clim_data_option.precedence == -1
        assert controller._ds_epi_path.parents[1] == pathlib.Path(tempfile.gettempdir())
        assert controller._ds_epi_path.name == "ds_epi.nc"
        assert controller._epi_model.temperature_range == (1, 2)
        assert controller.param.epi_model_option.precedence == 1
        assert controller.param.suitability_threshold.precedence == -1
        assert isinstance(
            controller.clim_plot_controller, app_controller._PlotController
        )
        assert controller.clim_plot_controller._ds_base is None
        assert isinstance(
            controller.epi_plot_controller, app_controller._PlotController
        )
        assert controller.epi_plot_controller._ds_base is None
        assert isinstance(controller.data_controls, pn.Column)
        assert len(controller.data_controls) == 3
        climate_section = list(controller.data_controls[0])
        assert controller.climate_download is not None
        assert controller.local_files is not None
        assert climate_section.index(controller.climate_download.button) + 1 == (
            climate_section.index(controller.local_files.button)
        )
        # Files cannot be chosen while another operation uses the data.
        assert not controller.local_files._choose_files_button.disabled
        controller._task.busy = True
        assert controller.local_files._choose_files_button.disabled
        controller._task.busy = False
        controller.close()

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model1": {"name": "Model one"}, "model2": {}, "model3": {}},
    )
    def test_epi_model_plot_view(self, mock_get_example_model):
        """
        Unit test for the epi_model_plot_view method.

        Tests that the view is updated when expected when passed to a Panel app.
        """
        model1 = epimod.SuitabilityModel(temperature_range=(1, 2))
        model2 = epimod.SuitabilityModel(temperature_range=(3, 4))
        model3 = "not a supported model"

        def _mock_get_example_model(example_name):
            if example_name == "model1":
                return model1
            if example_name == "model2":
                return model2
            if example_name == "model3":
                return model3
            raise ValueError(f"Unexpected example_name: {example_name}")

        mock_get_example_model.side_effect = _mock_get_example_model

        controller = app_controller.Controller(
            epi_model_example_names=["model1", "model2", "model3"]
        )
        # Create a panel object as would be done in the app
        view_panel = pn.panel(controller.epi_model_plot_view)
        hvt.assert_element_equal(view_panel._pane[0].object, model1.plot_suitability())
        title = view_panel._pane[0].object.opts.get("plot").kwargs["title"]
        assert title == "Model one"  # the example's name, rather than its ID
        # Updating epi_model_name should update the view panel by triggering
        # _get_epi_model
        controller.epi_example_name = "model2"
        hvt.assert_element_equal(view_panel._pane[0].object, model2.plot_suitability())
        # An example without a name is titled by its ID.
        assert view_panel._pane[0].object.opts.get("plot").kwargs["title"] == "model2"
        # Check case where epi_model.plot_suitability raises an error
        controller.epi_output_choice = "Suitability values"
        controller.epi_example_name = "model3"
        assert (
            view_panel._pane[0].object
            == "Error generating plot: 'str' object has no attribute "
            "'plot_suitability'"
        )
        controller.epi_model_option = "Custom temperature-dependent suitability model"
        assert (
            view_panel._pane[0].object.opts.get("plot").kwargs["title"]
            == "Custom model: suitable from 15 to 30 °C"
        )

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict("climepi.app._controller.epimod.EXAMPLES", {"model": {}})
    def test_epi_model_plot_view_threshold(self, mock_get_example_model):
        """
        Test that the threshold is marked on the suitability chart, and in notebooks.

        It is marked only if it is above zero and the model output uses it.
        """
        mock_get_example_model.return_value = epimod.SuitabilityModel(
            suitability_table=xr.Dataset(
                {"suitability": ("temperature", [0.1, 0.9, 0.3])},
                coords={"temperature": [10, 20, 30]},
            )
        )
        controller = app_controller.Controller(epi_model_example_names=["model"])
        view_panel = pn.panel(controller.epi_model_plot_view)

        def check_threshold(threshold):
            plot = view_panel._pane[0].object
            notebook_text = controller._notebook_file().read().decode()
            if threshold is None:
                assert isinstance(plot, hv.Curve)
                assert "suitability_threshold" not in notebook_text
            else:
                assert [line.data for line in plot.traverse(specs=[hv.HLine])] == [
                    threshold
                ]
                assert f"suitability_threshold={threshold}" in notebook_text

        check_threshold(None)
        controller.suitability_threshold = 0.5
        check_threshold(0.5)
        controller.suitability_threshold = 0.6
        check_threshold(0.6)
        controller.epi_output_choice = "Suitability values"
        check_threshold(None)
        controller.close()

    @patch(
        "climepi.app._controller.climdata.get_example_dataset",
        autospec=True,
    )
    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {"data1": {"name": "Data one"}, "data2": {}, "data3": {}},
    )
    @patch.dict("climepi.app._controller.epimod.EXAMPLES", {"model": {}})
    def test_load_clim_data(self, mock_get_example_model, mock_get_example_dataset):
        """
        Unit test for the _load_clim_data method.

        The method is triggered via the "clim_data_load_initiator" event parameter.
        """
        # Mock methods
        ds1 = generate_dataset(
            data_var="temperature", frequency="monthly", extra_dims={"realization": 2}
        ).climepi.sel_geo("SCG")
        ds2 = generate_dataset(
            data_var="precipitation", frequency="daily", extra_dims={"realization": 2}
        ).climepi.sel_geo("Lords")

        def _mock_get_example_dataset(clim_example_name, base_dir=None):
            assert str(base_dir) == "some/dir"
            if clim_example_name == "data1":
                return ds1
            if clim_example_name == "data2":
                return ds2
            raise ValueError("Dataset not available")

        mock_get_example_dataset.side_effect = _mock_get_example_dataset

        epi_model = epimod.SuitabilityModel(temperature_range=(1, 2))
        mock_get_example_model.return_value = epi_model

        # Create controller

        controller = app_controller.Controller(
            clim_dataset_example_base_dir="some/dir",
            clim_dataset_example_names=["data1", "data2", "data3"],
            epi_model_example_names=["model"],
        )

        # Test loading the first dataset

        assert controller.clim_example_name == "data1"  # should be default
        assert not controller.clim_data_loaded
        assert controller.clim_data_status == "Data not loaded"
        controller.param.trigger("clim_data_load_initiator")

        assert controller.clim_data_loaded
        # The data are loaded by ID, and shown by name.
        assert controller.clim_data_status == "Data loaded: Data one"
        assert _plotting_label(controller.clim_plot_controller) == "Plotting: Data one"
        xrt.assert_identical(controller._ds_clim, ds1)
        xrt.assert_identical(controller.clim_plot_controller._ds_base, ds1)
        assert controller.clim_plot_controller.plot_status == "Plot not yet generated"

        # Run an epi model and generate some plots to test loading a different dataset
        # resets things as expected

        controller.param.trigger("epi_model_run_initiator")
        assert controller.epi_plot_controller._ds_base is not None
        controller.clim_plot_controller.param.trigger("plot_initiator")
        controller.epi_plot_controller.param.trigger("plot_initiator")
        assert controller.clim_plot_controller.plot_generated
        assert controller.epi_plot_controller.plot_generated

        # Test triggering the clim_data_load_initiator event again does not reload the
        # data
        with patch(
            "climepi.app._controller._load_clim_data_func",
            side_effect=ValueError,
        ):
            controller.param.trigger("clim_data_load_initiator")
        assert controller.clim_data_loaded
        assert controller.clim_data_status == "Data loaded: Data one"
        xrt.assert_identical(controller._ds_clim, ds1)

        # Test loading a different dataset

        controller.clim_example_name = "data2"
        assert not controller.clim_data_loaded
        assert controller.clim_data_status == "Data not loaded"

        controller.param.trigger("clim_data_load_initiator")

        assert controller.clim_data_loaded
        assert controller.clim_data_status == "Data loaded: data2"  # no name
        assert _plotting_label(controller.clim_plot_controller) == "Plotting: data2"
        xrt.assert_identical(controller._ds_clim, ds2)
        xrt.assert_identical(controller.clim_plot_controller._ds_base, ds2)
        assert controller.epi_plot_controller._ds_base is None
        assert not controller.clim_plot_controller.plot_generated
        assert not controller.epi_plot_controller.plot_generated

        # Test loading local files

        outcomes = []
        controller._load_local_climate(
            lambda: (ds1, LOCAL), "local.nc", outcomes.append
        )
        assert outcomes == [None]  # the dialog is told the data are used
        assert controller.clim_data_option == "Local: local.nc"
        assert controller.clim_data_loaded
        assert controller.clim_data_status == "Data loaded: local.nc"
        assert _plotting_label(controller.clim_plot_controller) == "Plotting: local.nc"
        xrt.assert_identical(controller._ds_clim, ds1)
        xrt.assert_identical(controller.clim_plot_controller._ds_base, ds1)

        # Check error handling
        controller.clim_data_option = "Example dataset"
        controller.clim_example_name = "data3"
        with pytest.raises(ValueError, match="Dataset not available"):
            controller.param.trigger("clim_data_load_initiator")
        assert not controller.clim_data_loaded
        assert controller.clim_data_status == "Data load failed: Dataset not available"

        # Run cleanup on temp file
        controller.close()

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model1": {}, "model2": {}, "model3": {}},
    )
    def test_get_epi_model(self, mock_get_example_model):
        """
        Unit test for the _get_epi_model method.

        The method is triggered via changing any of the "epi_model_option",
        "epi_example_name", or "epi_temperature_range" parameters.
        """
        temperature_range1 = (1, 2)
        suitability_table2 = xr.Dataset(
            {"suitability": ("temperature", [0.1, 0.2])},
            coords={"temperature": [15, 30]},
        )

        def _mock_get_example_model(example_name):
            if example_name == "model1":
                return epimod.SuitabilityModel(temperature_range=temperature_range1)
            if example_name == "model2":
                return epimod.SuitabilityModel(suitability_table=suitability_table2)
            raise ValueError("Some error")

        mock_get_example_model.side_effect = _mock_get_example_model

        controller = app_controller.Controller(
            epi_model_example_names=["model1", "model2", "model3"],
            enable_custom_epi_model=True,
        )

        # model1 should be used by default
        assert controller.epi_model_option == "Example model"
        assert controller.epi_example_name == "model1"
        assert controller.param.epi_example_name.precedence == 1
        assert controller.param.epi_temperature_range.precedence == -1
        assert controller._epi_model.temperature_range == temperature_range1
        assert controller._epi_model.suitability_table is None
        assert controller.param.suitability_threshold.precedence == -1

        # Change to model2
        controller.epi_example_name = "model2"

        assert controller._epi_model.temperature_range is None
        xrt.assert_equal(controller._epi_model.suitability_table, suitability_table2)
        assert controller.param.suitability_threshold.precedence == 1
        assert controller.param.suitability_threshold.bounds == (0, 0.2)

        # Change to model that raises an error
        with pytest.raises(ValueError, match="Some error"):
            controller.epi_example_name = "model3"
        assert (
            controller.epi_model_status
            == "Error getting epidemiological model: Some error"
        )
        assert controller._epi_model is None

        # Change to a custom model
        controller.epi_model_option = "Custom temperature-dependent suitability model"
        # controller.epi_temperature_range = (10, 20)
        assert controller.epi_temperature_range == (15, 30)
        assert controller.param.epi_example_name.precedence == -1
        assert controller.param.epi_temperature_range.precedence == 1
        assert controller._epi_model.temperature_range == (15, 30)
        assert controller._epi_model.suitability_table is None
        assert controller.param.suitability_threshold.precedence == -1

        # Change to another custom model
        controller.epi_temperature_range = (10, 20)
        assert controller._epi_model.temperature_range == (10, 20)

        # A range suitable at no temperatures is explained.
        controller.epi_temperature_range = (20, 20)
        assert controller._epi_model is None
        assert "minimum below its maximum" in controller.epi_model_plot_view()[0].object
        assert "uitability model" not in controller._notebook_file().read().decode()
        controller.epi_temperature_range = (10, 20)

        # Provide an unsupported epi_model_option value
        controller.param.epi_model_option.objects.append("Some unsupported option")
        with pytest.raises(
            ValueError,
            match="Unrecognized epidemiological model option: Some unsupported option",
        ):
            controller.epi_model_option = "Some unsupported option"
        assert (
            controller.epi_model_status
            == "Unrecognized epidemiological model option: Some unsupported option"
        )

    @patch(
        "climepi.app._controller.climdata.get_example_dataset",
        autospec=True,
    )
    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {"data": {"name": "Data"}},
    )
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model1": {"name": "Model one"}, "model2": {}, "model3": {}},
    )
    def test_run_epi_model(self, mock_get_example_model, mock_get_example_dataset):
        """
        Unit test for the _load_clim_data method.

        The method is triggered via the "epi_model_run_initiator" event parameter.
        """
        ds = generate_dataset(
            data_var="temperature", frequency="monthly", extra_dims={"realization": 2}
        ).climepi.sel_geo("SCG")
        mock_get_example_dataset.return_value = ds

        epi_model1 = epimod.SuitabilityModel(temperature_range=(0, 0.5))
        epi_model2 = epimod.SuitabilityModel(
            suitability_table=xr.Dataset(
                {"suitability": ("temperature", [0.1, 0.9, 0.3])},
                coords={"temperature": [0.25, 0.5, 0.75]},
            )
        )
        epi_model3 = "Not a supported model"

        def _mock_get_example_model(example_name):
            if example_name == "model1":
                return epi_model1
            if example_name == "model2":
                return epi_model2
            if example_name == "model3":
                return epi_model3
            raise ValueError(f"Unexpected example_name: {example_name}")

        mock_get_example_model.side_effect = _mock_get_example_model

        controller = app_controller.Controller(
            clim_dataset_example_names=["data"],
            epi_model_example_names=["model1", "model2", "model3"],
        )

        # First try without climate data loaded
        controller.param.trigger("epi_model_run_initiator")
        assert not controller.epi_model_ran
        assert controller.epi_model_status == "Need to load climate data"
        assert controller._ds_epi is None
        assert controller.epi_plot_controller._ds_base is None

        # Load climate data
        controller.param.trigger("clim_data_load_initiator")
        assert controller.clim_data_loaded

        # Check that triggering with epi_model_ran = True does not run the model (this
        # is mainly to prevent re-running but for simplicity of testing we just check
        # that it isn't run at all if not actually run before)
        controller.epi_model_ran = True
        controller.param.trigger("epi_model_run_initiator")
        assert controller._ds_epi is None
        assert controller.epi_plot_controller._ds_base is None

        # Run model1, returning raw suitability values
        controller.epi_model_ran = False
        assert controller.epi_example_name == "model1"
        controller.epi_output_choice = "Suitability values"
        controller.param.trigger("epi_model_run_initiator")
        assert controller.epi_model_ran
        assert controller.epi_model_status == "Model run complete"
        xrt.assert_identical(
            controller._ds_epi, controller.epi_plot_controller._ds_base
        )
        xrt.assert_allclose(
            controller._ds_epi,
            epi_model1.run(ds, return_yearly_portion_suitable=False),
        )
        assert (
            _plotting_label(controller.epi_plot_controller)
            == "Plotting: Model one, run on Data"
        )

        # Run model2, returning yearly portion suitable
        controller.epi_example_name = "model2"
        controller.epi_output_choice = "Suitable portion of each year"
        controller.suitability_threshold = 0.5
        assert not controller.epi_model_ran
        assert controller.epi_model_status == "Model has not been run"
        controller.param.trigger("epi_model_run_initiator")
        assert controller.epi_model_ran
        # The monthly data end in March 2001, so 2001 is left out.
        assert (
            controller.epi_model_status
            == "Model run complete. Left out 2001, which the data do not fully cover."
        )
        xrt.assert_allclose(
            controller._ds_epi,
            epi_model2.run(
                ds,
                return_yearly_portion_suitable=True,
                suitability_threshold=0.5,
                drop_incomplete=True,
            ),
        )
        assert (
            _plotting_label(controller.epi_plot_controller)
            == "Plotting: model2, run on Data"  # the model has no name
        )
        xrt.assert_identical(
            controller._ds_epi, controller.epi_plot_controller._ds_base
        )

        # A failed rerun leaves the previous projection available.
        previous_path = controller._ds_epi_path
        # Reset the threshold first, as Panel cannot update a throttled slider after an
        # error raised by an event (which happens only here, as the app's operations
        # otherwise run in the background).
        controller.suitability_threshold = 0
        controller.epi_output_choice = "Suitability values"
        controller.epi_example_name = "model3"
        with pytest.raises(AttributeError, match="'str' object has no attribute 'run'"):
            controller.param.trigger("epi_model_run_initiator")
        assert not controller.epi_model_ran
        assert (
            controller.epi_model_status
            == "Model run failed: 'str' object has no attribute 'run'"
        )
        assert previous_path.is_file()

        controller.epi_example_name = "model1"  # check a valid model can be run again
        controller.epi_output_choice = "Suitable portion of each year"
        controller.param.trigger("epi_model_run_initiator")
        assert controller.epi_model_ran
        assert (
            controller.epi_model_status
            == "Model run complete. Left out 2001, which the data do not fully cover."
        )
        xrt.assert_allclose(
            controller._ds_epi,
            epi_model1.run(
                ds,
                return_yearly_portion_suitable=True,
                suitability_threshold=0,
                drop_incomplete=True,
            ),
        )

        controller.epi_model_ran = False
        controller._epi_model = None  # mimic case where model not obtained properly
        controller.param.trigger("epi_model_run_initiator")
        assert not controller.epi_model_ran
        assert (
            controller.epi_model_status
            == "Need to select a valid epidemiological model"
        )

        # Data without a temperature variable are explained before running.
        controller._get_epi_model()
        controller._ds_clim = controller._ds_clim.rename(temperature="tas")
        controller.param.trigger("epi_model_run_initiator")
        assert not controller.epi_model_ran
        assert controller.epi_model_status.startswith("Need temperature data")

        # Temperature in kelvin is refused rather than read as °C, while other units
        # are left to the user.
        for units in ("K", "degrees_K", "Kelvin"):
            controller._ds_clim = controller._ds_clim.rename(tas="temperature")
            controller._ds_clim["temperature"].attrs["units"] = units
            controller.param.trigger("epi_model_run_initiator")
            assert not controller.epi_model_ran
            assert controller.epi_model_status == (
                "Need to convert temperature to °C: the climate data's temperature is "
                f"in {units}"
            )
            controller._ds_clim = controller._ds_clim.rename(temperature="tas")

        # Run cleanup on temp file
        controller.close()

    def test_own_climate_ownership(self):
        """
        Test keeping retrieved and local datasets as climate data options.

        Datasets are kept by name, numbered if datasets from other sources have the
        same name. They close when replaced by data from the same source, or when the
        session ends.
        """
        closed = []

        def tracked(label):
            dataset = generate_dataset(data_var="temperature", frequency="monthly")
            dataset.set_close(lambda: closed.append(label))
            return dataset

        controller = app_controller.Controller(enable_climate_download=True)
        selector = controller.param.clim_data_option
        try:
            with pytest.raises(ValueError, match="nonempty time"):
                controller._use_retrieved_climate(
                    _retrieved(tracked("invalid").isel(time=[]), "empty"), _ignore
                )
            assert closed.pop() == "invalid"  # data that cannot be used are closed
            assert controller._own_climate == {}
            assert controller.clim_data_option == "Example dataset"
            assert selector.precedence == -1

            first, second = tracked("first"), tracked("second")
            controller._use_retrieved_climate(_retrieved(first, "first"), _ignore)
            controller._use_retrieved_climate(_retrieved(second, "second"), _ignore)
            assert closed == []  # each retrieval is kept under its own name
            assert controller._ds_clim is second
            assert selector.precedence == 1
            # Data retrieved again by the same request replace the earlier data.
            replacement = tracked("first again")
            controller._use_retrieved_climate(_retrieved(replacement, "first"), _ignore)
            assert closed == ["first"]
            # Data from another request with the same name are kept apart.
            other_source = RetrievedSource(
                "lens2", "monthly", {"years": [2020], "scenarios": ["ssp370"]}
            )
            controller._use_retrieved_climate(
                _retrieved(tracked("first, other"), "first", other_source), _ignore
            )
            assert controller.clim_data_option == "Retrieved: first (2)"
            assert controller.clim_data_status == "Data loaded: first (2)"
            assert _plotting_label(controller.clim_plot_controller) == (
                "Plotting: first (2)"
            )
            assert closed == ["first"]

            controller.clim_data_option = "Example dataset"
            controller._set_climate_dataset(
                tracked("example"), name="example", source=ExampleSource("example")
            )
            assert closed == ["first"]  # the retrieved data stay available
            controller._load_local_climate(
                lambda: (tracked("local"), LOCAL), "local.nc", _ignore
            )
            assert closed == ["first", "example"]
            # Files of the same name in another folder are kept apart.
            elsewhere = NetcdfSource(("elsewhere/local.nc",))
            controller._load_local_climate(
                lambda: (tracked("local elsewhere"), elsewhere), "local.nc", _ignore
            )
            assert selector.objects == [
                "Example dataset",
                "Retrieved: first",
                "Retrieved: second",
                "Retrieved: first (2)",
                "Local: local.nc",
                "Local: local.nc (2)",
            ]
            assert controller.clim_data_status == "Data loaded: local.nc (2)"

            controller.clim_data_option = "Retrieved: second"
            controller.param.trigger("clim_data_load_initiator")
            assert controller._ds_clim is second
            assert controller.clim_data_status == "Data loaded: second"
            assert closed == ["first", "example"]  # the local data stay available

            # Data opened again keep their option, even if its name could now be shorter,
            # while the option removed is free for other data.
            controller.clim_data_option = "Local: local.nc"
            controller.param.trigger("clim_data_remove_initiator")
            controller._load_local_climate(
                lambda: (tracked("local elsewhere again"), elsewhere),
                "local.nc",
                _ignore,
            )
            assert closed == ["first", "example", "local", "local elsewhere"]
            assert selector.objects[-2:] == [
                "Retrieved: first (2)",
                "Local: local.nc (2)",
            ]
            assert controller.clim_data_option == "Local: local.nc (2)"
            assert controller.clim_data_status == "Data loaded: local.nc (2)"
            controller._load_local_climate(
                lambda: (tracked("local again"), LOCAL), "local.nc", _ignore
            )
            assert controller.clim_data_option == "Local: local.nc"
        finally:
            controller.close()
        assert sorted(closed) == [
            "example",
            "first",
            "first again",
            "first, other",
            "local",
            "local again",
            "local elsewhere",
            "local elsewhere again",
            "second",
        ]

    def test_climate_summary(self, tmp_path):
        """
        Test that data loaded are summarized, with a warning if models cannot use them.

        The coordinates of a point are read as its files are opened, and showing the
        summary computes nothing. It is hidden once the option selected is not in use.
        """
        path = tmp_path / "point.nc"
        ds = generate_dataset(data_var="temperature", frequency="monthly")
        point = ds.sel(lat=[90], lon=[0], method="nearest").rename(temperature="tas")
        point = point.stack(location=["lat", "lon"], create_index=False)
        point.assign_coords(location=["Pole"]).to_netcdf(path)
        controller = app_controller.Controller(enable_local_files=True)
        shown = controller.data_controls[0][-1]
        try:
            assert not shown.visible
            controller._load_local_climate(
                lambda: (app_local_files.open_netcdf([path]), LOCAL), "point", _ignore
            )
            opened = controller._ds_clim
            assert opened.lat.chunks is None and opened.tas.chunks is not None
            controller.clim_data_option = "Example dataset"
            assert not shown.visible
            controller.clim_data_option = "Local: point"
            with dask.config.set(scheduler=_refuse_to_compute):
                controller.param.trigger("clim_data_load_initiator")
            assert shown.visible
            warning, summary = shown
            assert warning.value.startswith("These data have no variable named temp")
            assert "<dd>Pole (90.00° N, 0.00° E)</dd>" in summary.object
            controller._load_local_climate(lambda: (ds, LOCAL), "other", _ignore)
            assert warning.value == "" and "grid" in summary.object
        finally:
            controller.close()

    def test_climate_summary_failure(self):
        """Test that data that cannot be summarized leave the data in use as they are."""
        closed = []
        current, refused = (
            generate_dataset(data_var="temperature", frequency="monthly")
            for _ in range(2)
        )
        current.set_close(lambda: closed.append("current"))
        refused.set_close(lambda: closed.append("refused"))
        controller = app_controller.Controller(enable_local_files=True)
        plots = controller.clim_plot_controller
        try:
            controller._load_local_climate(lambda: (current, LOCAL), "current", _ignore)
            summary = controller.clim_data_summary
            with (
                patch.object(
                    app_controller, "summarize_climate", side_effect=OSError("lost")
                ),
                pytest.raises(OSError, match="lost"),
            ):
                controller._load_local_climate(
                    lambda: (refused, LOCAL), "refused", _ignore
                )
            assert closed == ["refused"]
            assert controller._ds_clim is current and plots._ds_base is current
            assert _plotting_label(plots) == "Plotting: current"
            assert controller.clim_data_loaded
            assert controller.clim_data_status == "Data loaded: current"
            assert controller.clim_data_summary == summary
            assert list(controller._own_climate) == ["Local: current"]
        finally:
            controller.close()

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    def test_use_yearly_download(self, mock_get_example_model):
        """A retrieved yearly subset can run a model with its supported output."""
        mock_get_example_model.return_value = epimod.SuitabilityModel(
            temperature_range=(-5, 55)
        )
        dataset = generate_dataset(data_var="temperature", frequency="yearly")
        controller = app_controller.Controller(enable_climate_download=True)
        try:
            controller._use_retrieved_climate(
                _retrieved(dataset, "LENS2 subset"), _ignore
            )
            assert controller.clim_data_option == "Retrieved: LENS2 subset"
            assert controller.clim_data_status == "Data loaded: LENS2 subset"
            assert controller.clim_plot_controller._ds_base is dataset
            assert controller.epi_output_choice == "Suitability values"
            controller.param.trigger("epi_model_run_initiator")
            assert controller.epi_model_status == "Model run complete"
            assert "suitability" in controller.epi_plot_controller._ds_base
        finally:
            controller.close()

    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {"data1": {}, "data2": {}},
    )
    def test_revert_clim_data_load_status(self):
        """
        Unit test for the _revert_clim_data_load_status method.

        The method is triggered by changing the 'clim_example_name' parameter.
        """
        controller = app_controller.Controller(
            clim_dataset_example_names=["data1", "data2"]
        )
        assert controller.clim_example_name == "data1"
        controller.clim_data_loaded = True
        controller.clim_data_status = "Data loaded"
        controller.clim_example_name = "data2"
        assert not controller.clim_data_loaded
        assert controller.clim_data_status == "Data not loaded"
        # Check that reselecting the current dataset does not revert the status
        controller.clim_data_loaded = True
        controller.clim_data_status = "Data loaded"
        controller.clim_example_name = "data2"
        assert controller.clim_data_loaded
        assert controller.clim_data_status == "Data loaded"

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {"data1": {}, "data2": {}},
    )
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model1": {}, "model2": {}},
    )
    def test_revert_epi_model_run_status(self, _):
        """
        Unit test for the _revert_epi_model_run_status method.

        The method is triggered by changing the 'clim_example_name', 'epi_model_option',
        'epi_example_name', 'epi_temperature_range', 'epi_model_file',
        'epi_output_choice', or 'suitability_threshold' parameters.
        """
        controller = app_controller.Controller(
            clim_dataset_example_names=["data1", "data2"],
            epi_model_example_names=["model1", "model2"],
        )
        assert controller.clim_example_name == "data1"
        assert controller.epi_model_option == "Example model"
        assert controller.epi_example_name == "model1"
        assert controller.epi_temperature_range == (15, 30)
        assert controller.epi_output_choice == "Suitable portion of each year"
        assert controller.suitability_threshold == 0
        assert not controller.epi_model_ran
        assert controller.epi_model_status == "Model has not been run"
        for attr, new_value in [
            ("clim_example_name", "data2"),
            ("epi_example_name", "model2"),
            ("epi_model_option", "Custom temperature-dependent suitability model"),
            ("epi_temperature_range", (10, 20)),
            ("epi_model_file", ("a.csv", b"temperature,suitability\n10,0\n20,1\n")),
            ("epi_output_choice", "Suitability values"),
            ("suitability_threshold", 0.5),
        ]:
            controller.epi_model_ran = True
            controller.epi_model_status = "Model run complete"
            setattr(controller, attr, new_value)
            assert not controller.epi_model_ran
            assert controller.epi_model_status == "Model has not been run"

    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {"data1": {"doc": "doc1"}, "data2": {"doc": "doc2"}, "data3": {}},
    )
    def test_update_clim_example_name_doc(self):
        """
        Unit test for the _update_clim_example_name_doc method.

        The method is triggered by changing the 'clim_example_name' parameter.
        """
        controller = app_controller.Controller(
            clim_dataset_example_names=["data1", "data2"]
        )
        assert controller.clim_example_doc == "doc1"
        assert controller.param.clim_example_name.precedence == 1
        assert controller.param.clim_example_doc.precedence == 1
        # Change to another dataset with doc string
        controller.clim_example_name = "data2"
        assert controller.clim_example_doc == "doc2"
        assert controller.param.clim_example_name.precedence == 1
        assert controller.param.clim_example_doc.precedence == 1
        # Change to dataset without doc string
        controller.clim_example_name = "data3"
        assert controller.clim_example_doc == ""
        assert controller.param.clim_example_name.precedence == 1
        assert controller.param.clim_example_doc.precedence == 1
        # Change to retrieved data
        controller._use_retrieved_climate(
            _retrieved(
                generate_dataset(data_var="temperature", frequency="monthly"), "subset"
            ),
            _ignore,
        )
        assert controller.clim_data_option == "Retrieved: subset"
        assert controller.param.clim_example_name.precedence == -1
        assert controller.param.clim_example_doc.precedence == -1
        assert controller.param.clim_data_remove_initiator.precedence == 1
        # Change back to example dataset
        controller.clim_data_option = "Example dataset"
        assert controller.clim_example_name == "data3"
        assert controller.clim_example_doc == ""
        assert controller.param.clim_example_name.precedence == 1
        assert controller.param.clim_example_doc.precedence == 1
        assert controller.param.clim_data_remove_initiator.precedence == -1
        controller.close()

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model1": {"doc": "doc1"}, "model2": {}},
    )
    def test_update_epi_model_doc(self, _):
        """
        Unit test for the _update_epi_model_doc method.

        The method is triggered by changing the 'epi_example_name' and
        'epi_model_option' parameters.
        """
        controller = app_controller.Controller(
            epi_model_example_names=["model1", "model2"]
        )
        assert controller.epi_example_doc == "doc1"
        assert controller.param.epi_example_doc.precedence == 1
        controller.epi_example_name = "model2"
        assert controller.epi_example_doc == ""
        assert controller.param.epi_example_doc.precedence == 1
        controller.epi_model_option = "Custom temperature-dependent suitability model"
        assert controller.param.epi_example_doc.precedence == -1
        # Test changing epi_example_name when an example model is not actually being
        # used (maybe unnecessary as this shouldn't actually be possible in the app)
        controller.epi_example_name = "model1"
        assert controller.epi_example_doc == ""
        assert controller.param.epi_example_doc.precedence == -1
        controller.epi_model_option = "Example model"
        assert controller.epi_example_doc == "doc1"
        assert controller.param.epi_example_doc.precedence == 1

    def test_update_epi_example_model_temperature_range_precedence(self):
        """
        Unit test for the _update_epi_example_model_temperature_range_precedence method.

        The method is triggered by changing the 'epi_model_option' parameter.
        """
        controller = app_controller.Controller()
        assert controller.epi_model_option == "Example model"
        assert controller.param.epi_example_name.precedence == 1
        assert controller.param.epi_temperature_range.precedence == -1
        controller.epi_model_option = "Custom temperature-dependent suitability model"
        assert controller.param.epi_example_name.precedence == -1
        assert controller.param.epi_temperature_range.precedence == 1
        assert not controller._epi_model_upload.visible
        controller.epi_model_option = "Custom model from file"
        assert controller.param.epi_example_name.precedence == -1
        assert controller.param.epi_temperature_range.precedence == -1
        assert controller._epi_model_upload.visible
        assert controller.param.epi_model_file_help.precedence == 1
        controller.epi_model_option = "Example model"
        assert not controller._epi_model_upload.visible
        assert controller.param.epi_model_file_help.precedence == -1
        assert controller.param.epi_example_name.precedence == 1
        assert controller.param.epi_temperature_range.precedence == -1
        controller.param.epi_model_option.objects.append("Some unsupported option")
        with pytest.raises(ValueError):
            # Error actually first raised by _get_epi_model when trying an unsupported
            # option
            controller.epi_model_option = "Some unsupported option"
        with pytest.raises(
            ValueError,
            match="Unrecognized epidemiological model option: Some unsupported option",
        ):
            controller._update_epi_example_model_temperature_range_precedence()
        assert controller.param.epi_example_name.precedence == 1
        assert controller.param.epi_temperature_range.precedence == -1

    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model1": {}, "model2": {}, "model3": {}},
    )
    def test_update_suitability_threshold(self, mock_get_example_model):
        """
        Unit test for the _update_suitability_threshold method.

        The method is triggered by changing the 'epi_output_choice' parameter.
        """
        # Note suitability is binary for models 1 and 3, so threshold precedence should
        # only be positive for model 2
        epi_model1 = epimod.SuitabilityModel(temperature_range=(0, 0.5))
        epi_model2 = epimod.SuitabilityModel(
            suitability_table=xr.Dataset(
                {"suitability": ("temperature", [0.1, 0.9, 0.3])},
                coords={"temperature": [0.25, 0.5, 0.75]},
            )
        )
        epi_model3 = epimod.SuitabilityModel(
            suitability_table=xr.Dataset(
                {"suitability": ("temperature", [False, True, False])},
                coords={"temperature": [0.25, 0.5, 0.75]},
            )
        )

        def _mock_get_example_model(example_name):
            if example_name == "model1":
                return epi_model1
            if example_name == "model2":
                return epi_model2
            if example_name == "model3":
                return epi_model3
            raise ValueError(f"Unexpected example_name: {example_name}")

        mock_get_example_model.side_effect = _mock_get_example_model

        controller = app_controller.Controller(
            epi_model_example_names=["model1", "model2", "model3"]
        )
        assert controller.epi_example_name == "model1"
        assert controller.epi_output_choice == "Suitable portion of each year"
        assert controller.suitability_threshold == 0
        assert controller.param.suitability_threshold.precedence == -1

        controller.epi_example_name = "model2"
        assert controller.suitability_threshold == 0
        assert controller.param.suitability_threshold.precedence == 1
        assert controller.param.suitability_threshold.bounds == (0, 0.9)
        assert controller.param.suitability_threshold.step == 0.001

        controller.epi_output_choice = "Suitability values"
        assert controller.param.suitability_threshold.precedence == -1
        controller.epi_output_choice = "Suitable portion of each year"
        assert controller.param.suitability_threshold.precedence == 1

        controller.epi_example_name = "model3"
        assert controller.param.suitability_threshold.precedence == -1

        controller.param.epi_output_choice.objects.append("Some unsupported option")
        with pytest.raises(
            ValueError, match="Unrecognized epidemiological model output choice"
        ):
            controller.epi_output_choice = "Some unsupported option"

    @pytest.mark.parametrize(
        "max_suitability,step", [(1, 0.01), (0.008, 1e-5), (0.3, 0.001), (250, 1)]
    )
    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict("climepi.app._controller.epimod.EXAMPLES", {"model": {}})
    def test_suitability_threshold_step(
        self, mock_get_example_model, max_suitability, step
    ):
        """Test that the threshold slider's step suits the range of the model."""
        mock_get_example_model.return_value = epimod.SuitabilityModel(
            suitability_table=xr.Dataset(
                {"suitability": ("temperature", [0, max_suitability])},
                coords={"temperature": [10, 20]},
            )
        )
        controller = app_controller.Controller(epi_model_example_names=["model"])
        assert controller.param.suitability_threshold.step == step
        slider = next(
            slider
            for slider in controller.data_controls.select(pn.widgets.FloatSlider)
            if slider.label == "Suitability threshold"
        )
        assert (slider.end, slider.step) == (max_suitability, step)
        controller.close()

    @patch(
        "climepi.app._controller.climdata.get_example_dataset",
        autospec=True,
    )
    @patch("climepi.app._controller.epimod.get_example_model", autospec=True)
    @patch.dict(
        "climepi.app._controller.climdata.EXAMPLES",
        {"data": {}},
    )
    @patch.dict(
        "climepi.app._controller.epimod.EXAMPLES",
        {"model": {}},
    )
    def test_close(self, mock_get_example_model, mock_get_example_dataset):
        """Unit test for the close method."""
        ds = generate_dataset(
            data_var="temperature", frequency="monthly", extra_dims={"realization": 2}
        ).climepi.sel_geo("SCG")
        mock_get_example_dataset.return_value = ds

        epi_model = epimod.SuitabilityModel(temperature_range=(0, 0.5))
        mock_get_example_model.return_value = epi_model

        controller = app_controller.Controller(
            clim_dataset_example_names=["data"], epi_model_example_names=["model"]
        )

        # Load climate data and run epi model to create temp file
        controller.param.trigger("clim_data_load_initiator")
        controller.param.trigger("epi_model_run_initiator")

        # Generate plots using dataset from temp file to ensure this doesn't interfere
        # with cleanup
        controller.epi_plot_controller.param.trigger("plot_initiator")
        assert controller.epi_plot_controller.plot_generated

        assert controller._ds_epi is not None
        assert controller._ds_epi_path.exists()
        controller.close()
        assert not controller._ds_epi_path.exists()
        assert not controller._ds_epi_path.parent.exists()


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
@patch("climepi.app._controller.climdata.get_example_dataset", autospec=True)
@patch.dict("climepi.app._controller.climdata.EXAMPLES", {"data1": {}, "data2": {}})
@patch.dict("climepi.app._controller.epimod.EXAMPLES", {"model": {}})
def test_controller_results_in_server(
    mock_get_example_dataset, mock_get_example_model, server_document
):
    """Test the controller's handling of late or unusable results in a server."""
    mock_get_example_model.return_value = epimod.SuitabilityModel(
        temperature_range=(0, 0.5)
    )
    closed = []

    def get_example_dataset(name, base_dir=None):
        ds = generate_dataset(data_var="temperature", frequency="monthly")
        ds = ds.climepi.sel_geo("SCG")
        ds.set_close(lambda: closed.append(name))
        return ds

    mock_get_example_dataset.side_effect = get_example_dataset
    controller = app_controller.Controller(
        clim_dataset_example_names=["data1", "data2"], epi_model_example_names=["model"]
    )
    try:
        # A dataset loaded for a previous selection is closed and not used.
        controller.param.trigger("clim_data_load_initiator")
        controller.clim_example_name = "data2"
        server_document.tick()
        assert closed == ["data1"]
        assert controller._ds_clim is None

        # A dataset that cannot be adopted is closed and the failure reported.
        with patch.object(
            controller, "_set_climate_dataset", side_effect=ValueError("unusable")
        ):
            controller.param.trigger("clim_data_load_initiator")
            server_document.tick()
        assert closed == ["data1", "data2"]
        assert controller.clim_data_status == "Data load failed: unusable"

        controller.param.trigger("clim_data_load_initiator")
        server_document.tick()
        assert controller.clim_data_loaded

        # A subset cannot replace the data while an operation is running.
        controller.param.trigger("epi_model_run_initiator")
        with pytest.raises(ValueError, match="Wait for the current operation"):
            controller._use_retrieved_climate(
                _retrieved(controller._ds_clim, "subset"), _ignore
            )
        with pytest.raises(ValueError, match="Wait for the current operation"):
            controller._load_local_climate(
                lambda: (controller._ds_clim, LOCAL), "local", _ignore
            )
        # A model result for previous settings is discarded.
        controller.epi_output_choice = "Suitability values"
        server_document.tick()
        assert controller._ds_epi is None
        assert not list(pathlib.Path(controller._temp_dir.name).glob("*.nc"))

        # A model result that cannot be shown is discarded and the failure reported.
        with patch.object(
            controller.epi_plot_controller,
            "initialize",
            side_effect=ValueError("unplottable"),
        ):
            controller.param.trigger("epi_model_run_initiator")
            server_document.tick()
        assert controller.epi_model_status == "Model run failed: unplottable"
        assert not list(pathlib.Path(controller._temp_dir.name).glob("*.nc"))
    finally:
        controller.close()


def test_upload_epi_model():
    """
    Test using a suitability model from an uploaded file.

    A file that cannot be used is explained, leaving no model, without raising an
    error, and the last file uploaded is used again if its option is selected again.
    """
    controller = app_controller.Controller()
    upload = controller._epi_model_upload
    view_panel = pn.panel(controller.epi_model_plot_view)
    help_text = controller.epi_model_file_help
    # Panel gives the contents of text files as text if they are in UTF-8.
    text = "temperature,risk (°)\n10,0\n20,0.8\n30,0.4\n"

    def check_used(file_name):
        npt.assert_equal(
            controller._epi_model.suitability_table["risk"].values, [0, 0.8, 0.4]
        )
        assert controller._model_spec == ModelSpec(
            file_name=file_name,
            file_sha256=hashlib.sha256(controller.epi_model_file[1]).hexdigest(),
        )
        plot = view_panel._pane[0].object
        assert plot.opts.get("plot").kwargs["title"] == f"Custom model: {file_name}"
        assert plot.vdims[0].label == "risk (°)"
        assert controller.param.suitability_threshold.precedence == 1
        assert controller.param.suitability_threshold.bounds == (0, 0.8)
        assert controller.epi_model_file_help == help_text

    def check_no_model():
        assert controller._epi_model is None
        assert controller._model_spec is None
        assert "Upload a suitability model" in view_panel._pane[0].object
        assert controller.suitability_threshold == 0
        assert controller.param.suitability_threshold.precedence == -1
        assert controller.epi_model_status == "Model has not been run"

    try:
        controller.suitability_threshold = 0.5
        controller.epi_model_option = "Custom model from file"
        check_no_model()
        assert controller.epi_model_file_help == help_text

        upload.value = {"curve.csv": text}
        check_used("curve.csv")
        assert controller.epi_model_file == ("curve.csv", text.encode("utf-8"))

        # The same contents under another name, and in another encoding.
        upload.value = {"renamed.csv": text}
        check_used("renamed.csv")
        upload.value = {"excel.csv": text.encode("cp1252")}
        check_used("excel.csv")

        # Removing the file, as when it is replaced.
        upload.param.trigger("value")
        check_no_model()
        assert controller.epi_model_file_help == help_text

        # An unusable file, with the reason escaped as the help is shown as HTML.
        upload.value = {"<b>bad</b>.csv": "temperature\n10\n"}
        check_no_model()
        assert (
            "Could not use &lt;b&gt;bad&lt;/b&gt;.csv. The CSV file must have"
            in controller.epi_model_file_help
        )
        assert controller.epi_model_file_help.endswith(help_text)

        # The same file once corrected, then switching to another option and back.
        upload.value = {"<b>bad</b>.csv": text}
        check_used("<b>bad</b>.csv")
        controller.epi_model_option = "Example model"
        assert controller._model_spec.example_name == controller.epi_example_name
        controller.epi_model_option = "Custom model from file"
        check_used("<b>bad</b>.csv")

        # An upload that finishes after switching does not affect the other model.
        controller.epi_model_option = "Example model"
        controller.suitability_threshold = 0.1
        controller.epi_model_ran = True
        epi_model = controller._epi_model
        upload.value = {"late.csv": text}
        assert controller._epi_model is epi_model
        assert controller.suitability_threshold == 0.1
        assert controller.epi_model_ran
        controller.epi_model_option = "Custom model from file"
        check_used("late.csv")
    finally:
        controller.close()


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_epi_model_plot_view_without_model(_):
    """Test the suitability chart placeholder when no model is available."""
    controller = app_controller.Controller()
    controller._epi_model = None
    assert "Select a valid" in controller.epi_model_plot_view()[0].object


def test_local_load_outcomes(server_document):
    """Test that the local files dialog is told when data fail or are overtaken."""
    controller = app_controller.Controller(enable_local_files=True)
    outcomes = []
    try:

        def fail():
            raise ValueError("unreadable")

        controller._load_local_climate(fail, "bad.nc", outcomes.append)
        assert controller.clim_data_status == "Loading data..."
        server_document.tick()
        assert str(outcomes.pop()) == "unreadable"
        # The dialog explains the failure, and the status of the data in use is kept.
        assert controller.clim_data_status == "Data not loaded"

        ds = generate_dataset(data_var="temperature", frequency="monthly")
        controller._load_local_climate(lambda: (ds, LOCAL), "late.nc", outcomes.append)
        example_ids = list(controller.param.clim_example_name.objects)
        controller.clim_example_name = example_ids[-1]
        controller._clim_revision += 1  # the selection changes while loading
        server_document.tick()
        assert str(outcomes.pop()) == "The climate data selection changed. Try again."
        assert controller._ds_clim is None
    finally:
        controller.close()


def test_load_closed_with_session(server_document):
    """Test that climate data opened as the session closes are closed, not kept."""
    controller = app_controller.Controller(enable_local_files=True)
    closed, outcomes = [], []
    ds = generate_dataset(data_var="temperature", frequency="monthly")
    ds.set_close(lambda: closed.append("late"))
    controller._load_local_climate(lambda: (ds, LOCAL), "late.nc", outcomes.append)
    late_tick = server_document.next_callback()
    controller.close()
    assert closed == ["late"]
    late_tick()  # the data have already been closed
    assert not outcomes
    assert not controller._own_climate


def _retrieved_files(name):
    # Climate data retrieved to a temporary directory, as the retrieval dialog saves
    # them.
    directory = tempfile.TemporaryDirectory()
    path = pathlib.Path(directory.name) / "lens2_monthly_2020.nc"
    dataset = generate_dataset(data_var="temperature", frequency="monthly")
    dataset["temperature"] = dataset["temperature"].expand_dims(scenario=[name])
    dataset.isel(lat=[0], lon=[0]).to_netcdf(path)
    return RetrievedData([path], name, _retrieved_source(name), directory=directory)


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_export_retrieved(_, tmp_path):
    """
    Test the _export_retrieved method of the Controller class.

    The files are moved to the folder, and the data opened again from there wherever
    they were used, keeping the plot shown and its settings.
    """
    controller = app_controller.Controller(
        enable_climate_download=True, enable_local_files=True
    )
    assert controller.climate_download._export is not None
    unused, other, files = (_retrieved_files(name) for name in ("unused", "2", "1"))
    notebook = controller.notebook_download
    plots = controller.clim_plot_controller
    try:
        controller._use_retrieved_climate(other, _ignore)
        controller._use_retrieved_climate(files, _ignore)
        assert notebook.button.visible and not notebook.download.visible
        plots.temporal_scope = "monthly"
        plots.param.trigger("plot_initiator")
        assert plots.plot_generated
        record, view = plots.plot_record, plots.view.objects
        old = controller._ds_clim
        expected = old.compute()
        outcomes = []
        controller._export_retrieved(files, tmp_path, outcomes.append)
        assert outcomes == [None]
        ds = controller._ds_clim
        assert ds is not old and old._close is None
        xrt.assert_identical(ds.compute(), expected)
        assert files.paths == [tmp_path / "lens2_monthly_2020.nc"]
        own = controller._own_climate["Retrieved: 1"]
        assert own.dataset is ds and own.files is files and own.name == "1"
        assert own.source.save_dir == str(tmp_path)
        assert controller._clim_source is own.source
        # The plot shown and its settings are kept, and display options still apply.
        assert plots._ds_base is ds
        assert plots.plot_generated and plots.temporal_scope == "monthly"
        assert plots.plot_record is record and plots.view.objects == view
        plots.y_max = 100
        assert plots.display_status == "" and plots.plot_record is not record
        # The notebook opens the files where they were moved.
        files.address = "Oxford, England"
        assert notebook.download.visible and not notebook.button.visible
        notebook_cells = json.loads(controller._notebook_file().read())["cells"]
        code = "".join("".join(cell["source"]) for cell in notebook_cells)
        assert f"save_dir={literal_code(str(tmp_path))}" in code
        # It names the files retrieved, and the address found for a place name.
        assert "retrieved: `lens2_monthly_2020.nc`" in code
        assert "place name: Oxford, England" in code

        # Data not in use are opened again from their folder, leaving the data in use.
        folder = tmp_path / "other"
        folder.mkdir()
        previous = controller._own_climate["Retrieved: 2"].dataset
        controller._export_retrieved(other, folder, outcomes.append)
        assert outcomes == [None, None]
        assert previous._close is None
        reopened = controller._own_climate["Retrieved: 2"].dataset
        assert reopened is not previous and other.paths[0].parent == folder
        assert controller._ds_clim is ds and plots._ds_base is ds
        controller.clim_data_option = "Retrieved: 2"
        controller.param.trigger("clim_data_load_initiator")
        assert controller._ds_clim is reopened
        assert controller._clim_source.save_dir == str(folder)
        assert notebook.download.visible

        # Data that no dataset uses are only moved, and files are not replaced.
        controller._export_retrieved(unused, tmp_path, outcomes.append)
        assert "already has files" in str(outcomes.pop())
        empty = tmp_path / "empty"
        empty.mkdir()
        controller._export_retrieved(unused, empty, outcomes.append)
        assert outcomes.pop() is None and unused.paths[0].parent == empty
        assert len(controller._own_climate) == 2
    finally:
        controller.close()
    for retrieved in (unused, other, files):
        retrieved.retire()
        assert retrieved._users == 0 and retrieved.paths[0].exists()


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_local_files_root(_, tmp_path):
    """
    Test that a Controller limits local files to a folder, if given one.

    Its dialogs take paths from the folder, and exporting retrieved data elsewhere is
    refused, leaving them in the temporary folder.
    """
    root = tmp_path / "root"
    root.mkdir()
    controller = app_controller.Controller(
        enable_climate_download=True, enable_local_files=True, local_files_root=root
    )
    files = _retrieved_files("1")
    try:
        placeholder = f"Path of a folder in {root}"
        assert controller.climate_download._folder._input.placeholder == placeholder
        export = controller.notebook_download._export
        assert export._folder._input.placeholder == placeholder
        assert controller.local_files._path.placeholder.endswith(f" in {root}")
        controller._use_retrieved_climate(files, _ignore)
        outcomes = []
        controller._export_retrieved(files, tmp_path, outcomes.append)
        assert "The app can only use files and folders in" in str(outcomes.pop())
        assert files.directory is not None and files.paths[0].exists()
        controller._export_retrieved(files, root, outcomes.append)
        assert outcomes == [None]
        assert files.paths == [root / "lens2_monthly_2020.nc"]
    finally:
        controller.close()
    files.retire()


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_unreadable_coordinates_release_files(_, tmp_path):
    """
    Test that retrieved files are released if their coordinates cannot be read.

    This applies when the files are first opened, and when they are opened again after
    an export.
    """
    controller = app_controller.Controller(
        enable_climate_download=True, enable_local_files=True
    )
    first, exported = _retrieved_files("first"), _retrieved_files("exported")
    load = xr.DataArray.load

    def fail_for_latitude(array):
        # Fail once the files are open, whose time bounds are read as they are opened.
        if array.name == "lat":
            raise OSError("lost")
        return load(array)

    failure = patch.object(xr.DataArray, "load", new=fail_for_latitude)
    try:
        with failure, pytest.raises(OSError, match="lost"):
            controller._use_retrieved_climate(first, _ignore)
        assert first._users == 0 and controller._own_climate == {}
        first.retire()
        assert not first.paths[0].exists()

        controller._use_retrieved_climate(exported, _ignore)
        assert exported._users == 1
        with failure, pytest.raises(OSError, match="lost"):
            controller._export_retrieved(exported, tmp_path, _ignore)
        assert exported._users == 0
    finally:
        controller.close()


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_remove_clim_data(mock_get_example_model, tmp_path):
    """
    Test the _remove_clim_data method of the Controller class.

    Removing data in use clears their plots and model output, while removing other data
    leaves the plots shown. Temporary files are deleted, and files in a folder are kept.
    """
    mock_get_example_model.return_value = epimod.SuitabilityModel(
        temperature_range=(-5, 55)
    )
    controller = app_controller.Controller(
        enable_climate_download=True, enable_local_files=True
    )
    selector = controller.param.clim_data_option
    dialog = controller.climate_download
    plots, epi_plots = controller.clim_plot_controller, controller.epi_plot_controller
    in_use, saved, offered = (_retrieved_files(name) for name in ("1", "2", "3"))
    saved.export(tmp_path)
    dialog._result = offered
    dialog._actions.visible = True
    try:
        # Only the session's own data can be removed.
        controller.param.trigger("clim_data_remove_initiator")
        assert controller.clim_data_status == "Data not loaded"

        for files in (offered, saved, in_use):
            controller._use_retrieved_climate(files, _ignore)
        # The dialog retires each result once another selection is retrieved.
        in_use.retire()
        datasets = {
            name: controller._own_climate[f"Retrieved: {name}"].dataset
            for name in ("1", "2", "3")
        }
        controller.epi_output_choice = "Suitability values"
        controller.param.trigger("epi_model_run_initiator")
        plots.param.trigger("plot_initiator")
        epi_plots.param.trigger("plot_initiator")
        assert plots.plot_generated and epi_plots.plot_generated
        epi_path = controller._ds_epi_path
        assert epi_path.exists()
        assert controller.notebook_download.button.visible

        # Data not in use, saved in a folder: the plots and files are kept.
        controller.clim_data_option = "Retrieved: 2"
        controller._task.busy = True
        controller.param.trigger("clim_data_remove_initiator")
        assert "Retrieved: 2" in controller._own_climate
        controller._task.busy = False
        controller.param.trigger("clim_data_remove_initiator")
        assert controller.clim_data_status == "Data removed: 2"
        assert controller.clim_data_option == "Example dataset"
        assert selector.objects == ["Example dataset", "Retrieved: 3", "Retrieved: 1"]
        assert selector.precedence == 1
        assert datasets["2"]._close is None and saved.paths[0].exists()
        assert controller._ds_clim is datasets["1"]
        assert plots.view.objects and epi_plots.view.objects and epi_path.exists()
        assert dialog._result is offered and dialog._actions.visible

        # Data in use: the plots, model output and temporary files are removed.
        controller.clim_data_option = "Retrieved: 1"
        controller.param.trigger("clim_data_load_initiator")
        controller.param.trigger("epi_model_run_initiator")
        plots.param.trigger("plot_initiator")
        epi_path = controller._ds_epi_path
        assert controller.epi_model_ran and epi_path.exists()
        assert in_use.paths[0].exists()
        controller.param.trigger("clim_data_remove_initiator")
        assert controller.clim_data_status == "Data removed: 1"
        assert not controller.clim_data_loaded and not controller.epi_model_ran
        assert controller._ds_clim is None and controller._ds_epi is None
        for plot_controller in (plots, epi_plots):
            assert plot_controller._ds_base is None
            assert not plot_controller.view.objects
            assert not plot_controller.controls.objects
        assert datasets["1"]._close is None
        assert not epi_path.exists() and not in_use.paths[0].exists()
        assert controller.notebook_download.download.visible
        notebook = json.loads(controller._notebook_file().read())
        assert "lens2" not in json.dumps(notebook)
        controller.param.trigger("epi_model_run_initiator")
        assert controller.epi_model_status == "Need to load climate data"

        # The last of the session's own data, which the dialog still offers.
        controller.clim_data_option = "Retrieved: 3"
        controller.param.trigger("clim_data_remove_initiator")
        assert controller._own_climate == {}
        assert selector.objects == ["Example dataset"] and selector.precedence == -1
        assert datasets["3"]._close is None and not offered.paths[0].exists()
        assert dialog._result is None and not dialog._actions.visible

        # Local files are closed.
        closed = []
        local = generate_dataset(data_var="temperature", frequency="monthly")
        local.set_close(lambda: closed.append("local"))
        controller._load_local_climate(lambda: (local, LOCAL), "local.nc", _ignore)
        controller.param.trigger("clim_data_remove_initiator")
        assert controller.clim_data_status == "Data removed: local.nc"
        assert closed == ["local"] and controller._ds_clim is None
    finally:
        controller.close()


def test_export_retrieved_in_server(server_document, tmp_path):
    """
    Test exports that are refused, fail, or finish once the session has ended.

    Data that cannot be moved are opened again where they are, even if they were
    retired while in use (as when a retrieval field is changed).
    """
    controller = app_controller.Controller(
        enable_climate_download=True, enable_local_files=True
    )
    files = _retrieved_files("subset")
    outcomes = []
    try:
        controller._use_retrieved_climate(files, outcomes.append)
        server_document.tick()
        assert outcomes.pop() is None
        old = controller._ds_clim
        expected = old.compute()
        files.retire()
        with patch.object(
            app_downloads.shutil, "move", side_effect=OSError("disk full")
        ):
            controller._export_retrieved(files, tmp_path, outcomes.append)
            # Nothing else runs while the files are moved.
            with pytest.raises(ValueError, match="Wait for the current operation"):
                controller._export_retrieved(files, tmp_path, outcomes.append)
            server_document.tick()
        assert str(outcomes.pop()) == "disk full"
        assert controller._ds_clim is not old and old._close is None
        xrt.assert_identical(controller._ds_clim.compute(), expected)
        assert files.directory is not None and files.paths[0].exists()
        assert controller._clim_source.save_dir is None
        assert controller.notebook_download.button.visible
        # Data opened again once the session has ended are closed.
        controller._export_retrieved(files, tmp_path, outcomes.append)
        server_document.next_callback()
        controller.close()
        assert outcomes == []
        assert files._users == 0
        assert (tmp_path / "lens2_monthly_2020.nc").exists()
    finally:
        controller.close()
