"""Page layout of the climepi app."""

from pathlib import Path
from typing import Any

import panel as pn
import param

from climepi.app._components import (
    CARD_STYLES,
    CONTROL_HELP,
    HEADING_CSS,
    DialogFocusFix,
    control_section,
)
from climepi.app._controller import Controller

TEMPLATE_CSS = Path(__file__).with_name("_app.css").read_text(encoding="utf-8")

TAB_CSS = """
    .bk-header {
        margin-bottom: 16px;
        border-bottom-color: var(--climepi-line, #cadcf4) !important;
    }
    .bk-headers-wrapper {
        width: 100%;
        gap: 6px;
    }
    .bk-tab {
        font-size: .91rem;
        font-weight: 600;
        color: var(--climepi-ink, #102e55);
        padding: 10px 15px;
        white-space: normal;
        align-content: center;
    }
    :host(.bk-above) .bk-tab {
        border-radius: 8px 8px 0 0;
    }
    :host(.bk-above) .bk-tab.bk-active {
        background: #fff;
        border-color: var(--climepi-line, #cadcf4);
        border-top-color: var(--climepi-accent, #1759a6);
        box-shadow: inset 0 2px var(--climepi-accent, #1759a6);
        color: var(--climepi-accent, #1759a6);
    }
    .bk-tab:focus-visible {
        outline: 2px solid var(--climepi-accent, #1759a6);
    }
    @media (max-width: 575px) {
        .bk-tab {
            flex: 1 1 0;
            font-size: .83rem;
            line-height: 1.25;
            padding: 8px 5px;
        }
    }
"""


def build_page(
    controller: Controller,
    *,
    enable_climate_download: bool = False,
    enable_local_files: bool = False,
) -> pn.template.BootstrapTemplate:
    """Lay out a session's page around its controller."""
    template = pn.template.BootstrapTemplate(
        title="climepi app",
        header_background="#123f78",
        header_color="#fff",
        sidebar_width=328,
        main_max_width="1440px",
    )
    template.config.raw_css = [TEMPLATE_CSS]

    assert template.sidebar is not None
    template.sidebar.append(controller.data_controls)

    assert template.main is not None
    template.main.append(
        pn.Tabs(
            (
                "Climate data",
                plot_workspace(
                    controller.clim_plot_controller,
                    _climate_prompt(enable_climate_download, enable_local_files),
                ),
            ),
            (
                "Suitability model",
                model_workspace(controller.epi_model_plot_view),
            ),
            (
                "Suitability projections",
                plot_workspace(
                    controller.epi_plot_controller,
                    "Load climate data and select **Run model**.",
                ),
            ),
            margin=0,
            sizing_mode="stretch_width",
            stylesheets=[TAB_CSS],
        )
    )
    dialogs = [
        dialog
        for dialog in (
            controller.climate_download,
            controller.local_files,
            controller.notebook_download,
        )
        if dialog is not None
    ]
    for dialog in dialogs:
        template.main.append(dialog.modal)
    if dialogs:
        template.main.append(DialogFocusFix(visible=False))

    return template


def _climate_prompt(enable_climate_download: bool, enable_local_files: bool) -> str:
    # Instructions shown until a climate dataset is loaded.
    sources = ["Load an example dataset"]
    if enable_climate_download:
        sources.append("retrieve online data")
    if enable_local_files:
        sources.append("open local files")
    if len(sources) == 1:
        return "Choose a climate dataset and select **Load data**."
    return ", ".join(sources[:-1]) + f" or {sources[-1]}."


def plot_workspace(plot_controller: Any, prerequisites: str) -> pn.FlexBox:
    """Place plot controls and the resulting chart in a wrapping layout."""
    controls, plot_view = plot_controller.controls, plot_controller.view
    options = control_section(
        "Plot settings",
        controls,
        margin=0,
        styles={**CARD_STYLES, "flex": "1 1 16rem"},
    )
    heading = pn.pane.HTML(margin=(0, 0, 8, 0), stylesheets=[HEADING_CSS])
    spinner = pn.indicators.LoadingSpinner(
        value=True, size=20, color="primary", margin=(0, 10, 8, 0), align="center"
    )
    instructions = pn.pane.Markdown(margin=0, styles=CONTROL_HELP)
    prompt = pn.Column(
        pn.Row(spinner, heading, margin=0),
        instructions,
        margin=0,
        sizing_mode="stretch_width",
    )

    def update_state(_event: param.parameterized.Event | None = None) -> None:
        generating = plot_controller.plot_generating
        options.visible = bool(controls)
        prompt.visible = generating or not plot_view
        spinner.visible = generating
        heading.object = (
            "<h2>Generating plot…</h2>" if generating else "<h2>No plot yet</h2>"
        )
        instructions.object = (
            "Large selections can take a minute."
            if generating
            else "Set the plot options and select **Generate plot**."
            if options.visible
            else prerequisites
        )

    update_state()
    controls.param.watch(update_state, "objects")
    plot_view.param.watch(update_state, "objects")
    plot_controller.param.watch(update_state, "plot_generating")
    plot = pn.Column(
        prompt,
        plot_view,
        pn.FlexBox(
            plot_controller.data_download,
            plot_controller.uncertainty_download,
            gap="0 0.75rem",
        ),
        plot_controller.display_controls,
        margin=0,
        sizing_mode="stretch_width",
        styles={**CARD_STYLES, "flex": "3 1 20rem", "overflow-x": "auto"},
    )
    return pn.FlexBox(options, plot, gap="16px", sizing_mode="stretch_width")


def model_workspace(plot_view: Any) -> pn.Column:
    """Render the selected model's suitability chart."""
    return pn.Column(
        plot_view,
        sizing_mode="stretch_width",
        margin=0,
        styles={**CARD_STYLES, "overflow-x": "auto"},
    )
