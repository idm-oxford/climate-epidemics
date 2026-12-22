"""Unit tests for the _server module of the app subpackage."""

import os
import re
import runpy
import signal
import socket
import sys
import threading
import time
import warnings
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Event
from unittest.mock import DEFAULT, MagicMock, call, patch

import dask

# Build Matplotlib's font cache, if it is not built yet, before the browser tests run
# (first, see conftest.py). The app's first page would otherwise build it while it
# loads, which on a fresh CI runner can take longer than the page's timeout.
import matplotlib.font_manager  # noqa: F401
import panel as pn
import pytest
from dask.distributed import LocalCluster
from playwright.sync_api import expect

import climepi.app._components as app_components
import climepi.app._controller as app_controller
import climepi.app._plotting as app_plotting
import climepi.app._server as app_server
from climepi import epimod
from climepi.testing.fixtures import generate_dataset

dask.config.set(scheduler="synchronous")  # enforce synchronous scheduler

PORT = [6000]


def _wait_for_server_startup(port, timeout=5, connect_timeout=0.1, poll_interval=0.1):
    """
    Wait for a local TCP server to start accepting connections.

    Guards against a race condition where the threaded panel/bokeh server has not
    yet started listening on its port by the time the browser navigation is attempted.

    Parameters
    ----------
    port : int
        Port on localhost to probe.
    timeout : float, default=5
        Maximum number of seconds to keep retrying before giving up.
    connect_timeout : float, default=0.1
        Maximum number of seconds to wait for each individual connection attempt.
    poll_interval : float, default=0.1
        Number of seconds to wait between retries.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection(("localhost", port), timeout=connect_timeout):
                return
        except OSError:
            if time.monotonic() >= deadline:
                pytest.fail(f"Timed out waiting for app server on localhost:{port}")
            time.sleep(poll_interval)


def _wait_for_server_shutdown(server, timeout=5):
    """
    Wait for a threaded server to stop.

    Parameters
    ----------
    server
        Threaded Panel server object exposing ``join()`` and ``is_alive()`` methods.
    timeout : float, default=5
        Maximum number of seconds to wait for the server thread to stop.
    """
    deadline = time.monotonic() + timeout

    if hasattr(server, "join"):
        server.join(timeout=max(0, deadline - time.monotonic()))

    alive = server.is_alive()
    if not alive:
        return

    while alive and time.monotonic() < deadline:
        time.sleep(0.01)
        alive = server.is_alive()

    if alive:
        msg = "Timed out waiting for the app server to stop"
        if sys.exc_info()[0] is not None:
            # Already handling an exception (e.g. called from finally); warn so we
            # don't replace the original failure with a shutdown-timeout failure.
            warnings.warn(msg, stacklevel=2)
        else:
            pytest.fail(msg)


@contextmanager
def _run_threaded_app(page, **kwargs):
    """Run the app in a thread and always clean it up."""
    server = None
    try:
        server = app_server.run_app(threaded=True, show=False, **kwargs)
        yield server
    finally:
        if server is not None and server.is_alive():
            server.stop()
            _wait_for_server_shutdown(server)
        if not page.is_closed():
            page.close()


@pytest.fixture
def port():
    """
    Return a port number.

    (Taken from https://panel.holoviz.org/how_to/test/uitests.html)
    """
    PORT[0] += 1
    return PORT[0]


@pytest.fixture(autouse=True)
def server_cleanup():
    """
    Clean up server state after each test.

    (Taken from https://panel.holoviz.org/how_to/test/uitests.html)
    """
    try:
        yield
    finally:
        pn.state.reset()


@pytest.fixture(autouse=True)
def cache_cleanup():
    """Clean up the cache after each test."""
    pn.state.clear_caches()


@pytest.fixture(autouse=True)
def restore_signal_handlers():
    """Restore SIGINT/SIGTERM handlers after each test.

    run_app() always mutates these handlers via _set_shutdown(). This fixture
    ensures the original handlers are restored regardless of which test called
    run_app(), preventing leakage between tests.
    """
    original_sigint = signal.getsignal(signal.SIGINT)
    original_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original_sigint)
        signal.signal(signal.SIGTERM, original_sigterm)


@patch("climepi.app._controller.epimod.get_example_model", autospec=True)
@patch("climepi.app._controller.climdata.get_example_dataset", autospec=True)
@patch("climepi.app._controller.climdata.EXAMPLE_NAMES", ["data"])
@patch.dict(
    "climepi.app._controller.climdata.EXAMPLES",
    {"data": {"name": "Test data"}},
)
@patch(
    "climepi.app._controller.epimod.EXAMPLE_NAMES",
    ["model"],
)
@patch.dict(
    "climepi.app._controller.epimod.EXAMPLES",
    {"model": {"name": "Test model"}},
)
def test_run_app(mock_get_example_dataset, mock_get_example_model, capsys, port, page):
    """
    Test the run_app method.

    Uses the Playwright library to test the app, which shows examples by name and
    loads them by ID.
    """
    ds = generate_dataset(
        data_var="temperature", frequency="monthly", extra_dims={"realization": 2}
    ).isel(lat=[0], lon=[0])
    page_errors = []
    page.on("pageerror", lambda error: page_errors.append(str(error)))
    controls = {name: Event() for name in ("load", "model", "plot")}

    def wait_for_browser(operation):
        if not controls[operation].wait(15):
            raise TimeoutError(f"Browser did not display progress for {operation}")

    def load_dataset(*args, **kwargs):
        wait_for_browser("load")
        return ds

    def slow_operation(operation, func):
        def run(*args, **kwargs):
            wait_for_browser(operation)
            return func(*args, **kwargs)

        return run

    mock_get_example_dataset.side_effect = load_dataset
    mock_get_example_model.return_value = epimod.SuitabilityModel(
        temperature_range=[-5, 55]
    )

    with (
        patch.object(
            app_controller,
            "_run_epi_model_func",
            slow_operation("model", app_controller._run_epi_model_func),
        ),
        patch.object(
            app_plotting,
            "_get_view_func",
            slow_operation("plot", app_plotting._get_view_func),
        ),
        _run_threaded_app(page, port=port) as server,
    ):
        _wait_for_server_startup(port)

        captured = capsys.readouterr()
        assert "Setting up the app" in captured.out
        assert "Using the Dask single-machine scheduler" in captured.out
        assert "Set-up complete. Press Ctrl+C to stop the app" in captured.out

        page.goto(f"http://localhost:{port}/climepi_app")
        page.get_by_role("button", name="Load data").wait_for()
        captured = capsys.readouterr()
        assert "Session created" in captured.out
        expect(page).to_have_title("climepi app")

        try:
            for label, name in [
                ("Example dataset", "Test data"),
                ("Example model", "Test model"),
            ]:
                expect(page.get_by_label(label, exact=True)).to_have_value(name)
            page.get_by_role("button", name="Load data").click()
            expect(page.get_by_text("Loading data...", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Run model")).to_be_disabled()
            controls["load"].set()
            expect(
                page.get_by_text("Data loaded: Test data", exact=True)
            ).to_be_visible()
            expect(page.get_by_text("Plotting: Test data", exact=True)).to_be_visible()

            page.get_by_text("Suitability model", exact=True).last.click()
            page.get_by_role("button", name="Run model").click()
            expect(page.get_by_text("Running model...", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Load data")).to_be_disabled()
            controls["model"].set()
            expect(page.get_by_text(re.compile("^Model run complete"))).to_be_visible()

            page.get_by_text("Suitability projections", exact=True).click()
            expect(
                page.get_by_text("Plotting: Test model, run on Test data", exact=True)
            ).to_be_visible()
            page.get_by_role("button", name="Generate plot").click()
            expect(page.get_by_text("Generating plot...", exact=True)).to_be_visible()
            controls["plot"].set()
            expect(page.get_by_text("Plot generated", exact=True)).to_be_visible()
            expect(page.locator("canvas:visible").first).to_be_visible()

            # The plot's data are downloaded, and released once sent to the browser.
            with page.expect_download() as download_info:
                page.get_by_role("button", name="Download plot data").filter(
                    visible=True
                ).click()
            download = download_info.value
            assert download.suggested_filename == "climepi_plot_data.csv"
            header = Path(download.path()).read_text().splitlines()[0]
            assert header == "time,realization,lat,lon,portion_suitable"
            controller = next(iter(pn.state.cache["controllers"].values()))
            data_download = controller.epi_plot_controller.data_download
            deadline = time.monotonic() + 5
            while data_download.data and time.monotonic() < deadline:
                time.sleep(0.05)
            assert data_download.data == ""
            assert not page_errors
        finally:
            for control in controls.values():
                control.set()
        mock_get_example_dataset.assert_called_once_with("data", base_dir=None)
        mock_get_example_model.assert_called_with("model")

        assert len(pn.state.cache["controllers"]) == 1
        server.stop()
        _wait_for_server_shutdown(server)

    assert "controllers" not in pn.state.cache
    captured = capsys.readouterr()
    assert "Cleaning up sessions" in captured.out
    assert (
        "Session closed (its temporary files are removed once unused)" in captured.out
    )
    assert "Stopping app" in captured.out


@pytest.mark.parametrize("prefix", ["", "/climepi"])
def test_drag_select_served_with_app(port, page, prefix):
    """
    Test selecting chips by dragging a rectangle, with DragSelect served by Panel.

    The page loads nothing from other sites, including when served under a prefix.
    """
    made = []

    def chips_page():
        chips = app_components.DragCheckboxes(labels=[f"chip {i}" for i in range(6)])
        made.append(chips)
        return chips

    urls = []
    page.on("request", lambda request: urls.append(request.url))
    server = pn.serve(
        {"/chips": chips_page}, port=port, prefix=prefix, threaded=True, show=False
    )
    try:
        _wait_for_server_startup(port)
        with page.expect_response(re.compile("dragselect/ds.esm.min.js")) as loaded:
            page.goto(f"http://localhost:{port}{prefix}/chips")
        assert loaded.value.ok
        page.wait_for_load_state("networkidle")
        first = page.get_by_text("chip 0", exact=True).bounding_box()
        last = page.get_by_text("chip 3", exact=True).bounding_box()
        page.mouse.move(first["x"] + 5, first["y"] + 5)
        page.mouse.down()
        page.mouse.move(last["x"] + 20, last["y"] + 5, steps=10)
        page.mouse.up()
        for _ in range(50):
            if made[-1].selected == [0, 1, 2, 3]:
                break
            page.wait_for_timeout(100)
        assert made[-1].selected == [0, 1, 2, 3]
    finally:
        server.stop()
        _wait_for_server_shutdown(server)
    site = f"http://localhost:{port}/"
    assert [url for url in urls if not url.startswith((site, "blob:" + site))] == []


@patch("climepi.app._server.pn.serve", autospec=True)
@patch("climepi.app._server.Client", autospec=True)
@patch("climepi.app._server.LocalCluster", autospec=True)
@patch("climepi.app._server.Security", autospec=True)
@pytest.mark.parametrize(
    "start,threaded,dask_distributed",
    [
        (False, False, False),
        (True, False, True),
        (False, True, False),
        (True, True, True),
    ],
)
def test_run_app_opts(
    _mock_security,
    mock_cluster,
    mock_client,
    mock_serve,
    start,
    threaded,
    dask_distributed,
    capsys,
):
    """Unit test for the run_app method with different keyword arguments."""
    server = app_server.run_app(
        start=start, threaded=threaded, dask_distributed=dask_distributed
    )
    mock_serve.assert_called_once()
    mock_serve_kwargs = mock_serve.call_args[1]
    if threaded:
        # serve called without start kwarg (since threaded server always started
        # immediately, and passing start can cause unexpected behavior)
        assert mock_serve_kwargs == {"threaded": True}
        assert server.start.call_count == 0
        assert server.io_loop.start.call_count == 0
    else:
        # serve always called with start=False and server started later if requested
        assert mock_serve_kwargs == {"start": False, "threaded": False}
        assert server.start.call_count == (1 if start else 0)
        assert server.io_loop.start.call_count == (1 if start else 0)
    captured = capsys.readouterr()
    assert "Setting up the app" in captured.out
    assert "Set-up complete. Press Ctrl+C to stop the app" in captured.out
    if dask_distributed:
        assert pn.state.cache["dask_client"] == mock_client.return_value
        assert pn.state.cache["dask_cluster"] == mock_cluster.return_value
        assert "Dask local cluster started" in captured.out
    else:
        assert "dask_client" not in pn.state.cache
        assert "Using the Dask single-machine scheduler" in captured.out
    mock_client.return_value.futures = "some futures"
    server.stop()
    captured = capsys.readouterr()
    assert "Cleaning up sessions" in captured.out
    assert "Stopping app" in captured.out
    if dask_distributed:
        mock_client.return_value.cancel.assert_called_once_with(
            "some futures", force=True
        )
        mock_client.return_value.close.assert_called_once()
        mock_cluster.return_value.close.assert_called_once()
        assert "dask_client" not in pn.state.cache
        assert "dask_cluster" not in pn.state.cache
        assert "Closing Dask client" in captured.out
        assert "Stopping the Dask local cluster" in captured.out
    else:
        mock_cluster.assert_not_called()
        mock_client.assert_not_called()
        assert "Closing Dask client" not in captured.out


@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_interrupted(mock_serve, capsys):
    """
    Test that Ctrl+C stops the run_app method without a KeyboardInterrupt.

    The sessions are closed once, and the server is stopped, freeing its port.
    """
    signal.signal(signal.SIGINT, signal.default_int_handler)
    server = mock_serve.return_value
    original_stop = server.stop
    server.io_loop.start.side_effect = lambda: signal.raise_signal(signal.SIGINT)
    assert app_server.run_app() is server
    server.io_loop.start.assert_called_once_with()
    original_stop.assert_called_once_with()
    assert capsys.readouterr().out.count("Stopping app") == 1


@patch("climepi.app._server.pn.serve", autospec=True)
@patch("climepi.app._server.Client", autospec=True)
@patch("climepi.app._server.LocalCluster", autospec=True)
@patch("climepi.app._server.Security", autospec=True)
def test_run_app_serve_failure(_mock_security, mock_cluster, mock_client, mock_serve):
    """Test that the Dask cluster is stopped if the app cannot be served."""
    mock_client.return_value.futures = {}
    mock_serve.side_effect = OSError("Address already in use")
    with pytest.raises(OSError, match="Address already in use"):
        app_server.run_app(dask_distributed=True)
    mock_cluster.return_value.close.assert_called_once_with()
    directory = Path(mock_cluster.call_args.kwargs["local_directory"])
    assert not directory.exists()
    assert pn.state.cache == {}


@pytest.mark.parametrize(
    "options",
    [
        {"enable_custom_clim_dataset": True},
        {"custom_clim_data_dir": "data"},
    ],
)
@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_removed_options(mock_serve, options):
    """
    Test that the removed custom dataset options raise an error.

    They allowed opening files from one directory, and their replacement opens files
    from any folder, so callers must choose it.
    """
    with pytest.raises(ValueError, match="enable_local_files=True"):
        app_server.run_app(start=False, **options)
    mock_serve.assert_not_called()
    with pytest.raises(TypeError):
        app_server.run_app(None, None, True)  # options after the first two are keywords


@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_removed_options_default(mock_serve):
    """
    Test that passing the former defaults of the removed options changes nothing.

    The app is served without local files, as by default.
    """
    server = app_server.run_app(
        start=False, enable_custom_clim_dataset=False, custom_clim_data_dir=None
    )
    assert "address" not in mock_serve.call_args.kwargs
    server.stop()


@patch("climepi.app._server._session", autospec=True)
@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_local_files_root(mock_serve, mock_session, tmp_path, capsys):
    """
    Test limiting local files to a folder.

    Its links are resolved once, at launch, it is logged, and each session is given it.
    """
    (tmp_path / "data").mkdir()
    server = app_server.run_app(
        start=False, enable_local_files=True, local_files_root=tmp_path / "data" / ".."
    )
    out = capsys.readouterr().out
    assert f"Local files are enabled, limited to {tmp_path}: app users" in out
    mock_serve.call_args.args[0]["/climepi_app"]()
    assert mock_session.call_args.kwargs["local_files_root"] == tmp_path
    server.stop()


@pytest.mark.parametrize(
    "options,message",
    [
        ({"local_files_root": "."}, "it needs 'enable_local_files=True'"),
        (
            {"enable_local_files": True, "local_files_root": "missing"},
            "must be a folder, and there is no folder at missing",
        ),
        (
            {"enable_local_files": True, "local_files_root": "data.nc"},
            "must be a folder, and there is no folder at data.nc",
        ),
    ],
)
@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_local_files_root_errors(
    mock_serve, options, message, tmp_path, monkeypatch
):
    """Test that local files can only be limited to a folder, with local files on."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.nc").touch()
    with pytest.raises(ValueError, match=message):
        app_server.run_app(start=False, **options)
    mock_serve.assert_not_called()


@pytest.mark.parametrize(
    "options,address,limited,warns",
    [
        ({}, None, False, False),
        ({"enable_local_files": True}, "localhost", False, False),
        ({"enable_local_files": True, "address": "0.0.0.0"}, "0.0.0.0", False, False),
        ({"enable_climate_download": True}, "localhost", True, False),
        (
            {"enable_climate_download": True, "address": "0.0.0.0"},
            "0.0.0.0",
            True,
            False,
        ),
        (
            {
                "enable_climate_download": True,
                "enable_local_files": True,
                "address": "::1",
            },
            "::1",
            False,
            False,
        ),
        (
            {
                "enable_climate_download": True,
                "enable_local_files": True,
                "address": "0.0.0.0",
            },
            "0.0.0.0",
            False,
            True,
        ),
    ],
)
@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_address(mock_serve, options, address, limited, warns, capsys):
    """
    Test the address the app listens on.

    With local files or retrieval, the app listens on localhost only, unless an address
    is given. Local files bring a suggestion of a password for shared computers.
    Without them, retrieval is limited, and the limits are logged. With them, retrieval
    on another address brings a warning.
    """
    server = app_server.run_app(start=False, **options)
    assert mock_serve.call_args.kwargs.get("address") == address
    out = capsys.readouterr().out
    local_files = options.get("enable_local_files", False)
    assert ("Local files are enabled" in out) == local_files
    assert ("On a shared computer, run the app with a password" in out) == local_files
    assert (
        "INFO | setup | Online data retrieval is limited: 2 GB per retrieval, 5 GB per "
        "session, 2 retrievals at once and 30 minutes per retrieval\n" in out
    ) == limited
    assert ("WARNING | setup | Online data retrieval is enabled" in out) == warns
    server.stop()


@patch("climepi.app._server.pn.serve", autospec=True)
def test_run_app_password(mock_serve, capsys):
    """
    Test the password option of run_app.

    A new password and cookie secret are made each time the app starts, and the
    password is shown, unless the caller chooses one.
    """
    passwords = []
    for _ in range(2):
        server = app_server.run_app(start=False, enable_local_files=True, password=True)
        kwargs = mock_serve.call_args.kwargs
        assert len(kwargs["basic_auth"]) >= 12 and len(kwargs["cookie_secret"]) >= 32
        passwords.append(kwargs["basic_auth"])
        out = capsys.readouterr().out
        assert f"any user name and the password {kwargs['basic_auth']}\n" in out
        assert "Local files are enabled" in out and "On a shared computer" not in out
        server.stop()
    assert passwords[0] != passwords[1]

    server = app_server.run_app(start=False, password=True, basic_auth="chosen")
    assert mock_serve.call_args.kwargs["basic_auth"] == "chosen"
    assert "cookie_secret" not in mock_serve.call_args.kwargs
    assert "password" not in capsys.readouterr().out
    server.stop()


def test_run_app_password_login(port, page, capsys):
    """Test that the app opens only with the password shown when it starts."""
    with _run_threaded_app(page, port=port, password=True):
        _wait_for_server_startup(port)
        password = re.search(r"the password (\S+)", capsys.readouterr().out).group(1)
        page.goto(f"http://localhost:{port}/climepi_app")
        for attempt in ("wrong", password):
            page.get_by_label("Username").fill("anyone")
            page.get_by_label("Password").fill(attempt)
            page.get_by_role("button", name="Log in").click()
            if attempt == "wrong":
                expect(page.get_by_text("Invalid username or password")).to_be_visible()
        expect(page.get_by_role("button", name="Load data")).to_be_visible()


@pytest.mark.parametrize(
    "argv,options",
    [
        ([], (False, True, True, None, False)),
        (
            [
                "--dask-distributed",
                "--no-climate-download",
                "--no-local-files",
                "--password",
            ],
            (True, False, False, None, True),
        ),
        (["--local-files-root", "data"], (False, True, True, "data", False)),
    ],
)
@patch("climepi.app._server.run_app", autospec=True)
def test_main(mock_run_app, argv, options):
    """
    Test the command-line launcher.

    Retrieval and local files are enabled unless turned off, local files are limited to
    a folder only if one is given, no password is asked for unless requested, and the
    app listens on localhost only.
    """
    with patch.object(sys, "argv", ["climepi.app", *argv]):
        runpy.run_module("climepi.app", run_name="__main__")
    names = (
        "dask_distributed",
        "enable_climate_download",
        "enable_local_files",
        "local_files_root",
        "password",
    )
    mock_run_app.assert_called_once_with(
        **dict(zip(names, options, strict=True)), address="localhost"
    )


def test_cleanup_session_failure(capsys):
    """Test that a session that cannot be closed does not stop others closing."""
    failing, other = MagicMock(), MagicMock()
    failing.close.side_effect = PermissionError("in use")
    pn.state.cache["controllers"] = {"failing": failing, "other": other}
    app_server._shutdown()
    other.close.assert_called_once()
    captured = capsys.readouterr()
    assert "Could not close a session" in captured.out
    assert captured.out.count("Session closed") == 1


def test_get_logger(capsys):
    """Unit test for the get_logger method."""
    logger = app_server.get_logger("test")
    logger.info("Test message")
    captured = capsys.readouterr()
    assert "INFO | test | Test message" in captured.out
    cached_logger = app_server.get_logger("test")
    assert cached_logger is logger


@patch("climepi.app._server.build_page", autospec=True)
@patch("climepi.app._server.Controller", autospec=True)
@patch("climepi.app._server.pn", autospec=True)
def test_session(mock_panel, mock_controller, mock_build_page):
    """Unit test for the _session method."""
    mock_panel.state = MagicMock()
    mock_panel.state.curdoc.session_context.id = "an_id"
    mock_panel.state.cache = {}
    mock_build_page.return_value = "a template"
    template = app_server._session(
        clim_dataset_example_base_dir=None,
        clim_dataset_example_names=["data"],
        epi_model_example_names=["model"],
        enable_custom_epi_model=False,
        enable_local_files=True,
        local_files_root=Path("/data"),
    )
    assert template == "a template"
    mock_controller.assert_called_once_with(
        clim_dataset_example_base_dir=None,
        clim_dataset_example_names=["data"],
        epi_model_example_names=["model"],
        enable_custom_epi_model=False,
        enable_climate_download=False,
        enable_local_files=True,
        local_files_root=Path("/data"),
    )
    mock_build_page.assert_called_once_with(
        mock_controller.return_value,
        enable_climate_download=False,
        enable_local_files=True,
    )
    controllers = mock_panel.state.cache["controllers"]
    assert controllers["an_id"] is mock_controller.return_value
    mock_panel.state.on_session_destroyed.assert_called_once_with(
        app_server._session_destroyed
    )


@patch("climepi.app._server.Client", autospec=True)
@patch("climepi.app._server.LocalCluster", autospec=True)
@patch("climepi.app._server.Security", autospec=True)
def test_setup_dask(mock_security, mock_cluster, mock_client, capsys):
    """
    Test the _setup_dask function.

    With the distributed scheduler, the app starts a Dask local cluster on this
    computer only, whose connections need credentials made for this run, which the
    client uses. Its worker processes start ignoring Ctrl+C, which the app handles.
    """
    app_server._setup_dask(dask_distributed=False)
    mock_cluster.assert_not_called()
    mock_client.assert_not_called()
    assert "dask_client" not in pn.state.cache
    assert "Using the Dask single-machine scheduler" in capsys.readouterr().out

    handler = signal.getsignal(signal.SIGINT)
    handlers = []

    def start_cluster(**_kwargs):
        handlers.append(signal.getsignal(signal.SIGINT))
        return DEFAULT

    mock_cluster.side_effect = start_cluster
    mock_cluster.return_value.dashboard_link = "http://127.0.0.1:8787/status"
    app_server._setup_dask(dask_distributed=True)
    directory = Path(pn.state.cache["dask_directory"].name)
    mock_cluster.assert_called_once_with(
        host="127.0.0.1",
        security=mock_security.temporary.return_value,
        dashboard_address="127.0.0.1:0",
        local_directory=str(directory),
        scheduler_kwargs={"local_directory": str(directory)},
    )
    # The cluster's files are kept in a new folder that only this user can open.
    assert directory.name.startswith("climepi-dask-")
    if os.name == "posix":
        assert directory.stat().st_mode & 0o777 == 0o700
    assert handlers == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGINT) is handler
    mock_client.assert_called_once_with(mock_cluster.return_value)
    assert pn.state.cache["dask_cluster"] is mock_cluster.return_value
    assert pn.state.cache["dask_client"] is mock_client.return_value
    assert (
        "Dask local cluster started, with its dashboard at "
        "http://127.0.0.1:8787/status" in capsys.readouterr().out
    )
    mock_client.return_value.futures = {}
    app_server._close_dask()
    assert not directory.exists()
    assert pn.state.cache == {}


@patch("climepi.app._server.LocalCluster", autospec=True)
@patch("climepi.app._server.Security", autospec=True)
def test_setup_dask_no_cryptography(mock_security, mock_cluster):
    """Test the error when the cryptography package, needed for TLS, is missing."""
    mock_security.temporary.side_effect = ImportError(
        "Using `Security.temporary` requires `cryptography`"
    )
    with pytest.raises(ImportError, match="needs the cryptography package"):
        app_server._setup_dask(dask_distributed=True)
    mock_cluster.assert_not_called()


@patch("climepi.app._server.Client", autospec=True)
@patch("climepi.app._server.LocalCluster", autospec=True)
@patch("climepi.app._server.Security", autospec=True)
def test_setup_dask_client_failure(_mock_security, mock_cluster, mock_client):
    """Test that the cluster is stopped if the app cannot connect to it."""
    mock_client.side_effect = OSError("refused")
    with pytest.raises(OSError, match="refused"):
        app_server._setup_dask(dask_distributed=True)
    mock_cluster.return_value.close.assert_called_once()
    assert not Path(mock_cluster.call_args.kwargs["local_directory"]).exists()
    assert pn.state.cache == {}
    # The workers' folder is removed if the cluster cannot start.
    mock_cluster.reset_mock()
    mock_cluster.side_effect = OSError("no workers")
    with pytest.raises(OSError, match="no workers"):
        app_server._setup_dask(dask_distributed=True)
    mock_cluster.return_value.close.assert_not_called()
    assert not Path(mock_cluster.call_args.kwargs["local_directory"]).exists()
    assert pn.state.cache == {}


def test_setup_dask_cluster():
    """
    Test the Dask local cluster that the app starts, with workers in threads.

    It listens on this computer only, with TLS, and the client can use it.
    """
    try:
        with patch.object(
            app_server,
            "LocalCluster",
            partial(LocalCluster, n_workers=1, processes=False),
        ):
            app_server._setup_dask(dask_distributed=True)
        cluster = pn.state.cache["dask_cluster"]
        assert cluster.scheduler_address.startswith("tls://127.0.0.1:")
        assert cluster.dashboard_link.startswith("http://127.0.0.1:")
        client = pn.state.cache["dask_client"]
        assert client.submit(sum, [1, 2]).result() == 3
        # The scheduler and the workers keep their files in the cluster's own folder.
        directory = Path(pn.state.cache["dask_directory"].name)
        [worker] = cluster.workers.values()
        assert Path(worker.local_directory).is_relative_to(directory)
        assert Path(cluster.scheduler.local_directory).is_relative_to(directory)
    finally:
        app_server._shutdown()
    assert "dask_cluster" not in pn.state.cache
    assert not directory.exists()


def test_ignoring_interrupts_outside_main_thread():
    """Test that Ctrl+C is left alone outside the main thread, where it cannot be set."""
    handler = signal.getsignal(signal.SIGINT)
    handlers = []

    def run():
        with app_server._ignoring_interrupts():
            handlers.append(signal.getsignal(signal.SIGINT))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert handlers == [handler]


@pytest.mark.parametrize("limited", [False, True])
def test_open_local_files(port, page, tmp_path, limited):
    """
    Test opening a folder of NetCDF files where it is saved, and removing the data.

    The dialog starts in the folder that local files are limited to, if any.
    """
    ds = generate_dataset(data_var=["temperature", "precipitation"])
    ds["temperature"].attrs["units"] = "K"
    bounds = ["time_bnds", "lat_bnds", "lon_bnds"]
    folder = tmp_path / "london"
    folder.mkdir()
    ds[["temperature", *bounds]].to_netcdf(folder / "temperature.nc")
    ds[["precipitation", *bounds]].to_netcdf(folder / "precipitation.nc")
    (folder / "README.txt").write_text("Not climate data")
    with (
        # The system's file dialog cannot be driven from the browser.
        patch(
            "climepi.app._local_files.choose_paths", return_value=[folder]
        ) as mock_choose_paths,
        _run_threaded_app(
            page,
            port=port,
            enable_local_files=True,
            local_files_root=tmp_path if limited else None,
        ),
    ):
        _wait_for_server_startup(port)
        page.goto(f"http://localhost:{port}/climepi_app")
        page.get_by_role("button", name="Open local files").click()
        page.get_by_role("button", name="Choose folder").click()
        expect(
            page.get_by_role("status").filter(has_text="Data loaded: london")
        ).to_be_visible()
        mock_choose_paths.assert_called_once_with(True, tmp_path if limited else None)
        expect(page.get_by_label("Climate data option")).to_have_value("Local: london")
        expect(page.get_by_role("button", name="Choose folder")).to_be_hidden()
        controller = next(iter(pn.state.cache["controllers"].values()))
        assert set(controller._ds_clim.data_vars) >= {"temperature", "precipitation"}
        # The data are summarized, with a warning that models would not take kelvin.
        expect(
            page.get_by_text("2000 to 2002, yearly (3 time steps)", exact=True)
        ).to_be_visible()
        expect(page.get_by_text("Convert temperature to °C")).to_be_visible()
        # Only the session's own data can be removed, which leaves their files.
        remove = page.get_by_role("button", name="Remove dataset")
        expect(page.get_by_text("Plotting: london", exact=True)).to_be_visible()
        remove.click()
        expect(
            page.get_by_role("status").filter(has_text="Data removed: london")
        ).to_be_visible()
        expect(remove).to_be_hidden()
        expect(page.get_by_label("Climate data option")).to_be_hidden()
        expect(page.get_by_text("Plotting: london", exact=True)).to_be_hidden()
        expect(page.get_by_text("Convert temperature to °C")).to_be_hidden()
    assert sorted(path.name for path in folder.iterdir()) == [
        "README.txt",
        "precipitation.nc",
        "temperature.nc",
    ]


def test_upload_epi_model(port, page, tmp_path):
    """
    Test uploading suitability models in the browser, and marking a threshold.

    A corrected file at the same path, and the same contents under another name, replace
    the file before. A file that is too large is explained.
    """
    path = tmp_path / "model.csv"
    path.write_text("temperature\n10\n20\n")
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    with _run_threaded_app(page, port=port):
        _wait_for_server_startup(port)
        page.goto(f"http://localhost:{port}/climepi_app")
        page.get_by_text("Suitability model", exact=True).last.click()
        page.get_by_label("Model option").select_option("Custom model from file")
        expect(page.get_by_text("to see its suitability curve")).to_be_visible()
        controller = next(iter(pn.state.cache["controllers"].values()))

        def wait_for_model(file_name):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                spec = controller._model_spec
                if (spec and spec.file_name) == file_name:
                    return
                time.sleep(0.05)
            pytest.fail(f"The model in use is not from {file_name}")

        upload = page.locator("input[type=file]")
        upload.set_input_files(path)
        expect(page.get_by_text("Could not use model.csv.")).to_be_visible()

        path.write_text("temperature,risk\n10,0\n20,0.8\n30,0.4\n")
        upload.set_input_files(path)
        wait_for_model("model.csv")
        expect(page.locator("canvas:visible").first).to_be_visible()
        expect(page.get_by_text("Could not use model.csv.")).to_be_hidden()
        # The file's name can be seen, rather than cut off (see _MODEL_FILE_CSS).
        root = page.locator(".filepond--root").bounding_box()
        name = page.locator(".filepond--file-info-main").bounding_box()
        assert root["y"] < name["y"] and (
            name["y"] + name["height"] < root["y"] + root["height"]
        )

        renamed = path.rename(tmp_path / "renamed.csv")
        upload.set_input_files(renamed)
        wait_for_model("renamed.csv")

        # The threshold is used once its slider is moved.
        page.locator(".noUi-handle:visible").press("ArrowRight")
        deadline = time.monotonic() + 5
        while not controller.suitability_threshold and time.monotonic() < deadline:
            time.sleep(0.05)
        assert controller.suitability_threshold == 0.001

        # The file before is removed once its upload is shown as complete.
        expect(page.get_by_text("Upload complete", exact=True)).to_be_visible()
        with (tmp_path / "large.nc").open("wb") as file:
            file.truncate(21_000_000)
        upload.set_input_files(tmp_path / "large.nc")
        expect(page.get_by_text("File is too large", exact=True)).to_be_visible()
        expect(
            page.get_by_text("Maximum file size is 20 MB", exact=True)
        ).to_be_visible()
        wait_for_model(None)
        upload.set_input_files(renamed)
        wait_for_model("renamed.csv")
        # The upload box works without internet access.
        box_requests = [url for url in requests if "filepond" in url]
        assert box_requests
        assert all(url.startswith(f"http://localhost:{port}/") for url in box_requests)


def test_mobile_layout(port, page):
    """Keep data controls and the active workspace visible on a narrow screen."""
    page.set_viewport_size({"width": 390, "height": 844})
    with _run_threaded_app(page, port=port):
        _wait_for_server_startup(port)
        page.goto(f"http://localhost:{port}/climepi_app")

        expect(page.get_by_role("heading", name="Climate data")).to_be_visible()
        expect(page.get_by_role("button", name="Load data")).to_be_visible()
        expect(page.get_by_role("heading", name="No plot yet")).to_be_visible()
        expect(
            page.get_by_role("status").filter(has_text="Data not loaded")
        ).to_be_visible()
        sidebar = page.locator("#sidebar").bounding_box()
        main = page.locator("#main").bounding_box()
        assert sidebar is not None and main is not None
        assert sidebar["width"] == 390
        assert main["y"] >= sidebar["y"] + sidebar["height"]
        assert page.evaluate("document.documentElement.scrollWidth") == 390


def test_cleanup_session(capsys):
    """Unit test for the _cleanup_session method."""
    mock_controller = MagicMock()
    pn.state.cache["controllers"] = {"an_id": mock_controller}
    app_server._cleanup_session("an_id")
    mock_controller.close.assert_called_once()
    captured = capsys.readouterr()
    assert (
        "Session closed (its temporary files are removed once unused)" in captured.out
    )


def test_session_destroyed(capsys):
    """Unit test for the _session_destroyed method."""
    mock_controller = MagicMock()
    pn.state.cache["controllers"] = {"an_id": mock_controller}
    session_context = MagicMock()
    session_context.id = "an_id"
    app_server._session_destroyed(session_context)
    mock_controller.close.assert_called_once()
    captured = capsys.readouterr()
    assert (
        "Session closed (its temporary files are removed once unused)" in captured.out
    )


def test_shutdown(capsys):
    """Unit test for the _shutdown method."""
    mock_controller1 = MagicMock()
    mock_controller2 = MagicMock()
    pn.state.cache["controllers"] = {"id1": mock_controller1, "id2": mock_controller2}
    scheduler = MagicMock()
    pn.state.cache["dask_client"] = scheduler.client
    pn.state.cache["dask_cluster"] = scheduler.cluster
    pn.state.cache["dask_directory"] = scheduler.directory
    app_server._shutdown()
    mock_controller1.close.assert_called_once()
    mock_controller2.close.assert_called_once()
    # The client's work is canceled, and it is closed, before the cluster stops and
    # its folder is removed.
    assert scheduler.mock_calls == [
        call.client.cancel(scheduler.client.futures, force=True),
        call.client.close(),
        call.cluster.close(),
        call.directory.cleanup(),
    ]
    captured = capsys.readouterr()
    assert captured.out.count("Session closed") == 2
    assert "Closing Dask client" in captured.out
    assert "Stopping the Dask local cluster" in captured.out
    assert "Stopping app" in captured.out
    assert pn.state.cache == {}


def test_close_dask_failure():
    """Test that the Dask cluster is stopped, and its folder removed, if a step fails."""
    scheduler = MagicMock()
    scheduler.client.close.side_effect = OSError("closed already")
    pn.state.cache["dask_client"] = scheduler.client
    pn.state.cache["dask_cluster"] = scheduler.cluster
    pn.state.cache["dask_directory"] = scheduler.directory
    with pytest.raises(OSError, match="closed already"):
        app_server._close_dask()
    assert scheduler.mock_calls[-2:] == [call.cluster.close(), call.directory.cleanup()]
    assert pn.state.cache == {}


@patch("climepi.app._server.signal", autospec=True)
@patch("climepi.app._server._shutdown", autospec=True)
def test_set_shutdown(mock_shutdown, mock_signal):
    """Unit test for the _set_shutdown method."""
    server = MagicMock()
    server.is_alive.return_value = True

    def _original_stop():
        server.is_alive.return_value = False
        return "stopped"

    server.stop.side_effect = _original_stop

    mock_original_sigint = MagicMock()
    mock_original_sigterm = MagicMock()

    def _getsignal(signalnum):
        if signalnum == mock_signal.SIGINT:
            return mock_original_sigint
        if signalnum == mock_signal.SIGTERM:
            return mock_original_sigterm
        raise ValueError(f"Unexpected argument {signalnum} passed to signal.getsignal")

    mock_signal.getsignal.side_effect = _getsignal

    def _signal(signalnum, handler):
        if signalnum == mock_signal.SIGINT:
            mock_signal.SIGINT = handler
        elif signalnum == mock_signal.SIGTERM:
            mock_signal.SIGTERM = handler
        else:
            raise ValueError(f"Unexpected argument {signalnum} passed to signal.signal")

    mock_signal.signal.side_effect = _signal

    app_server._set_shutdown(server, threaded=True)
    assert server.is_alive()
    out = server.stop()
    assert out == "stopped"
    assert not server.is_alive()
    mock_shutdown.assert_called_once()

    out2 = server.stop()
    assert out2 == "stopped"
    mock_shutdown.assert_called_once()

    mock_signal.SIGINT("some signum", "some frame")
    mock_original_sigint.assert_called_once_with("some signum", "some frame")
    mock_signal.SIGTERM("another signum", "another frame")
    mock_original_sigterm.assert_called_once_with("another signum", "another frame")
    # The sessions are closed once, here when the server stopped.
    mock_shutdown.assert_called_once()
    # Interrupted first, the server then stops without closing them again.
    other = MagicMock()
    app_server._set_shutdown(other, threaded=False)
    mock_signal.SIGINT("some signum", "some frame")
    assert mock_shutdown.call_count == 2
    other.stop()
    assert mock_shutdown.call_count == 2


@patch("climepi.app._server.signal", autospec=True)
def test_set_shutdown_outside_main_thread(mock_signal):
    """Test that signal handlers are only installed from the main thread."""
    thread = threading.Thread(target=app_server._set_shutdown, args=(MagicMock(), True))
    thread.start()
    thread.join()
    mock_signal.signal.assert_not_called()


@patch("climepi.app._server.os.kill", autospec=True)
@patch("climepi.app._server.os.getpid", return_value=1234)
def test_extend_signal_handler(_, mock_kill):
    """Unit test for the _extend_signal_handler function."""
    original_handler = MagicMock()
    extension = MagicMock()
    new_handler = app_server._extend_signal_handler(original_handler, extension)
    new_handler("a signum", "a frame")
    extension.assert_called_once_with()
    original_handler.assert_called_once_with("a signum", "a frame")
    mock_kill.assert_not_called()
    # Check case where extension raises an exception doesn't cause the exception to be
    # raised
    original_handler.reset_mock()
    extension.reset_mock()
    extension.side_effect = ValueError("an error")
    new_handler("a signum", "a frame")
    extension.assert_called_once_with()
    original_handler.assert_called_once_with("a signum", "a frame")
    mock_kill.assert_not_called()
    # Check case where original is SIG_DFL
    extension.reset_mock()
    new_handler2 = app_server._extend_signal_handler(signal.SIG_DFL, extension)
    new_handler2(signal.SIGTERM, "a frame")
    extension.assert_called_once_with()
    mock_kill.assert_called_once_with(1234, signal.SIGTERM)
    # Check case where original is signal.SIG_IGN
    extension.reset_mock()
    mock_kill.reset_mock()
    new_handler3 = app_server._extend_signal_handler(signal.SIG_IGN, extension)
    new_handler3("a signum", "a frame")
    extension.assert_called_once_with()
    mock_kill.assert_not_called()


def test_quiet_known_messages():
    """Test that library messages needing no action are left out of the output."""
    param_logger = app_server.param.get_logger()
    handler = param_logger.handlers[0]
    filters = list(handler.filters)
    known = app_server._KnownMessageFilter
    handler.filters[:] = [item for item in filters if not isinstance(item, known)]
    records = []
    try:
        with warnings.catch_warnings():
            app_server._quiet_known_messages()
            app_server._quiet_known_messages()  # filters are added once
            assert not param_logger.propagate
            assert sum(isinstance(item, known) for item in handler.filters) == 1
            with patch.object(handler, "emit", side_effect=records.append):
                logger = param_logger.getChild("CurvePlot01")
                logger.warning(
                    "Converting cftime.datetime from a non-standard calendar (noleap)"
                )
                logger.warning(
                    "sizing_mode=None on Row is overridden by a child's sizing"
                )
                logger.warning("Something else")
            assert [record.getMessage() for record in records] == ["Something else"]
            with warnings.catch_warnings(record=True) as caught:
                warnings.warn(
                    "invalid value encountered in create_collection",
                    RuntimeWarning,
                    stacklevel=2,
                )
            assert not caught
    finally:
        param_logger.propagate = True
        handler.filters[:] = filters
