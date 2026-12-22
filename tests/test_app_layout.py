"""Unit tests for the _layout module of the app subpackage."""

from unittest.mock import patch

import panel as pn
import param
import pytest

import climepi.app._controller as app_controller
import climepi.app._layout as layout
from climepi.app._components import DialogFocusFix


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
def test_build_page(_):
    """Unit test for the build_page function."""
    controller = app_controller.Controller(enable_custom_epi_model=False)
    template = layout.build_page(controller)
    assert isinstance(template, pn.template.BootstrapTemplate)
    assert template.sidebar[0] == controller.data_controls
    controller.close()

    controller = app_controller.Controller(
        enable_climate_download=True, enable_local_files=True
    )
    template = layout.build_page(
        controller, enable_climate_download=True, enable_local_files=True
    )
    assert controller.climate_download is not None
    assert controller.local_files is not None
    assert template.main[-4:-1] == [
        controller.climate_download.modal,
        controller.local_files.modal,
        controller.notebook_download.modal,
    ]
    # Fields in the dialogs keep the focus given by a click.
    assert isinstance(template.main[-1], DialogFocusFix)
    controller.close()


@pytest.mark.parametrize(
    "download,local,expected",
    [
        (False, False, "Choose a climate dataset and select **Load data**."),
        (True, False, "Load an example dataset or retrieve online data."),
        (False, True, "Load an example dataset or open local files."),
        (
            True,
            True,
            "Load an example dataset, retrieve online data or open local files.",
        ),
    ],
)
def test_climate_prompt(download, local, expected):
    """Test the instructions shown before climate data are loaded."""
    assert layout._climate_prompt(download, local) == expected


def test_plot_workspace_shows_generation():
    """The chart card explains that a plot is on its way."""

    class Controller(param.Parameterized):
        plot_generating = param.Boolean(default=False)

    controller = Controller()
    controller.controls = pn.Row()
    controller.view = pn.Row()
    controller.data_download = pn.widgets.FileDownload()
    controller.uncertainty_download = pn.widgets.FileDownload()
    controller.display_controls = pn.Card()
    workspace = layout.plot_workspace(controller, "Load data first.")
    assert list(workspace[1][2]) == [
        controller.data_download,
        controller.uncertainty_download,
    ]
    assert workspace[1][3] is controller.display_controls
    prompt = workspace[1][0]
    heading, spinner = prompt[0][1], prompt[0][0]
    instructions = prompt[1]
    assert "No plot yet" in heading.object
    assert instructions.object == "Load data first."
    assert not spinner.visible

    controller.controls.append(pn.pane.Markdown("settings"))
    controller.plot_generating = True
    assert "Generating plot" in heading.object
    assert spinner.visible
    assert prompt.visible

    controller.plot_generating = False
    controller.view.append(pn.pane.Markdown("plot"))
    assert not prompt.visible
