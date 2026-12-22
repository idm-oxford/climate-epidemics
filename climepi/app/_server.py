"""Module defining the layout of the climepi app and providing a method to run it."""

import logging
import os
import secrets
import signal
import sys
import tempfile
import traceback
import warnings
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import current_thread, main_thread
from typing import Any, Callable, Literal, overload

import bokeh
import panel as pn
import param
from dask.distributed import Client, LocalCluster, Security

from climepi.app._controller import Controller
from climepi.app._layout import build_page
from climepi.app._retrieval import RETRIEVAL_LIMITS


def run_app(
    clim_dataset_example_base_dir: str | os.PathLike | None = None,
    clim_dataset_example_names: list[str] | None = None,
    *,
    epi_model_example_names: list[str] | None = None,
    enable_custom_epi_model: bool = True,
    dask_distributed: bool = False,
    enable_climate_download: bool = False,
    enable_local_files: bool = False,
    local_files_root: str | os.PathLike | None = None,
    password: bool = False,
    enable_custom_clim_dataset: bool | None = None,
    custom_clim_data_dir: str | os.PathLike | None = None,
    **kwargs: Any,
) -> pn.io.server.Server | pn.io.threads.StoppableThread:
    """
    Run the `climepi` front-end application locally.

    Parameters
    ----------
    clim_dataset_example_base_dir: str or pathlib.Path
        Base directory for the example climate datasets, optional. If ``None``, the
        datasets will be downloaded to and accessed from the OS cache.
    clim_dataset_example_names: list of str
        List of example names for climate datasets, optional. If None, the default list
        in ``climdata.EXAMPLE_NAMES`` is used. These are the keys of
        ``climdata.EXAMPLES``; the app shows each example's ``"name"`` entry instead.
    epi_model_example_names: list of str
        List of example names for epidemiological models, optional. If None, the default
        list in ``epimod.EXAMPLE_NAMES`` is used. These are the keys of
        ``epimod.EXAMPLES``; the app shows each example's ``"name"`` entry instead.
    enable_custom_epi_model: bool
        Whether to enable the options to specify a custom temperature range in which
        transmission can occur, and to upload a file with a table of suitability values
        (which is read into the session's memory). Default is ``True``.
    dask_distributed: bool
        Whether to use the Dask distributed scheduler. Default is ``False``, which uses
        the Dask single-machine scheduler with threads. If ``True``, the app starts a
        Dask local cluster of worker processes, and stops it when the app stops. The
        cluster's connections are encrypted with credentials made each time the app
        starts (which needs the ``cryptography`` package), so other users of the
        machine cannot connect to it. Its dashboard, whose address is shown in the
        app's output, listens on ``127.0.0.1`` only and has no password, so other
        users of the machine can see there the progress of computations, the code
        running and the workers' logs, but cannot run code. The workers keep their
        files in a new folder that only the app's user can open. The worker processes
        import the script that started the app, so a script must call ``run_app``
        under ``if __name__ == "__main__":``.
    enable_climate_download: bool
        Enable retrieving climate data from the sources supported by
        :func:`~climepi.climdata.get_climate_data` and saving it as NetCDF, in a
        temporary folder or (if ``enable_local_files`` is also ``True``) a folder on the
        machine running the app, to which data in the temporary folder can also be
        exported. Unless ``enable_local_files`` is ``True``, retrieval is limited to 2
        GB per retrieval, 5 GB per session (counting data that the session still
        keeps), 2 retrievals at once and 30 minutes per retrieval, so that the app can
        be served to others. With ``enable_local_files``, app users can download any
        amount of data to the machine. Unless an ``address`` is passed (see
        :func:`panel.serve()`), the app listens on ``localhost`` only, and a warning is
        logged if another address is passed and retrieval is not limited. The
        command-line launcher enables this option unless ``--no-climate-download`` is
        given.
    enable_local_files: bool
        Enable opening NetCDF files, or CSV time series, saved on the machine running
        the app as climate data, and saving retrieved data to its folders. App users can
        then open any such file that you can read, and save data to any folder that you
        can write, so only enable this when running the app for yourself, or pass
        ``local_files_root`` to share one folder only. Unless an ``address`` is passed
        (see :func:`panel.serve()`), the app then listens on ``localhost`` only, so that
        only that machine can open it. Other users of a shared machine (e.g. an HPC
        login node) can still open it, so also pass ``password=True`` there. The
        command-line launcher enables this option unless ``--no-local-files`` is given.
    local_files_root: str or pathlib.Path, optional
        A folder to limit local files to (with ``enable_local_files=True``): app users
        can then only open files in it and its subfolders, and only save or export
        retrieved data there. Links are followed before paths are checked, so a link in
        the folder cannot reach outside it, and the app's messages do not reveal what
        exists outside it. Paths entered are taken from the folder, and the file dialogs
        start there (files chosen elsewhere are refused). Anyone who can open the app
        can still read every file in the folder that you can, and write there if
        retrieval is enabled. Someone who can change the folder's contents could swap a
        checked folder for a link in between the check and its use, so only offer
        folders that app users cannot change outside the app. The command-line launcher
        takes it as ``--local-files-root PATH``.
    password: bool
        Ask for a password before opening the app, made at random each time the app
        starts and shown in its output. Use this on a shared machine with
        ``enable_local_files`` or ``enable_climate_download``. Default is ``False``. To
        choose the password, pass ``basic_auth`` instead (see :func:`panel.serve()`).
    enable_custom_clim_dataset: bool, optional
        No longer supported, and an error is raised if it is True. It allowed loading
        NetCDF files from one directory; use ``enable_local_files``, which lets app
        users open files from any folder, instead, with ``local_files_root`` to limit
        them to one folder.
    custom_clim_data_dir: str or pathlib.Path, optional
        No longer supported, and an error is raised if it is given (see
        ``enable_custom_clim_dataset``).
    **kwargs
        Additional keyword arguments to pass to :func:`panel.serve()`.

    Returns
    -------
    panel.io.server.Server or panel.io.threads.StoppableThread
        The server or thread running the app (return value of :func:`panel.serve()`).
        Unless ``threaded`` or ``start=False`` is passed, this is returned once the app
        has been stopped with Ctrl+C.
    """
    if enable_custom_clim_dataset or custom_clim_data_dir is not None:
        # The replacement opens files from any folder, so callers must choose it.
        # Passing False, the former default, changes nothing.
        raise ValueError(
            "'enable_custom_clim_dataset' and 'custom_clim_data_dir' are no longer "
            "supported. Pass 'enable_local_files=True' instead, which lets app users "
            "open files from any folder on the computer running the app, with "
            "'local_files_root' to limit them to one folder."
        )
    root = _local_files_root(local_files_root, enable_local_files=enable_local_files)
    if enable_local_files or enable_climate_download:
        # App users can open any file on this computer, or download data to it, so
        # serve the app to this computer only, unless told otherwise.
        kwargs.setdefault("address", "localhost")
    generated_password = None
    if password and "basic_auth" not in kwargs:
        # A new password and cookie secret each time, so that only people shown this
        # run's output can sign in.
        generated_password = kwargs["basic_auth"] = secrets.token_urlsafe(9)
        kwargs.setdefault("cookie_secret", secrets.token_urlsafe(32))
    logger = get_logger(name="setup")
    logger.info("Setting up the app")
    if root is not None:
        logger.info(
            f"Local files are enabled, limited to {root}: app users can open NetCDF "
            "and CSV files in it that you can read, and save data to its folders that "
            "you can write"
        )
    elif enable_local_files:
        logger.info(
            "Local files are enabled: app users can open NetCDF and CSV files that you "
            "can read, and save data to folders that you can write"
        )
    if enable_local_files:
        if "basic_auth" not in kwargs and "oauth_provider" not in kwargs:
            logger.info(
                "On a shared computer, run the app with a password (password=True, or "
                "--password on the command line)"
            )
    if generated_password is not None:
        logger.info(f"Sign in with any user name and the password {generated_password}")
    if enable_climate_download and not enable_local_files:
        logger.info(f"Online data retrieval is limited: {RETRIEVAL_LIMITS.description}")
    elif enable_climate_download and kwargs["address"] not in _LOCAL_ADDRESSES:
        logger.warning(
            "Online data retrieval is enabled without limits, as local files are "
            "enabled too, and the app does not listen on localhost only. App users can "
            "download large amounts of data to this computer, so turn off local files "
            "in an app served to others"
        )
    _quiet_known_messages()

    _setup_dask(dask_distributed=dask_distributed)

    def session() -> pn.template.BootstrapTemplate:
        return _session(
            clim_dataset_example_base_dir=clim_dataset_example_base_dir,
            clim_dataset_example_names=clim_dataset_example_names,
            epi_model_example_names=epi_model_example_names,
            enable_custom_epi_model=enable_custom_epi_model,
            enable_climate_download=enable_climate_download,
            enable_local_files=enable_local_files,
            local_files_root=root,
        )

    start = kwargs.get("start", True)
    threaded = kwargs.get("threaded", False)

    kwargs_serve = kwargs.copy()
    if threaded:
        kwargs_serve.pop("start", None)  # remove start from kwargs
    else:
        kwargs_serve["start"] = False  # don't start until later
    try:
        server = pn.serve({"/climepi_app": session}, **kwargs_serve)
    except BaseException:
        # E.g. the port is in use: stop the Dask cluster rather than leave it running.
        _close_dask()
        raise

    _set_shutdown(server, threaded=threaded)

    logger.info("Set-up complete. Press Ctrl+C to stop the app")

    if start and not threaded:
        server.start()
        try:
            server.io_loop.start()
        except KeyboardInterrupt:
            # Ctrl+C has closed the sessions (see _set_shutdown). Stop the server too,
            # freeing its port, and return without a traceback.
            server.stop()
    return server


# Addresses on which the app accepts connections from this computer only.
_LOCAL_ADDRESSES = ("localhost", "127.0.0.1", "::1")


# Library messages that need no action in the app: Bokeh draws dates in the standard
# calendar, and Panel lays out each plot in two steps.
_KNOWN_LOG_MESSAGES = (
    "Converting cftime.datetime from a non-standard calendar",
    "by a child's sizing",
)


class _KnownMessageFilter(logging.Filter):
    """Leave out log messages that need no action in the app."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Return whether to show a record."""
        message = record.getMessage()
        return not any(text in message for text in _KNOWN_LOG_MESSAGES)


def _local_files_root(
    local_files_root: str | os.PathLike | None, *, enable_local_files: bool
) -> Path | None:
    # Check the folder that local files are limited to, if any, and resolve its links
    # once, so that changing a link later does not move it.
    if local_files_root is None:
        return None
    if not enable_local_files:
        raise ValueError(
            "'local_files_root' limits local files to one folder, so it needs "
            "'enable_local_files=True'."
        )
    root = Path(local_files_root).expanduser()
    if not root.is_dir():
        raise ValueError(
            f"'local_files_root' must be a folder, and there is no folder at {root}."
        )
    return root.resolve()


def _quiet_known_messages() -> None:
    # Leave library warnings that need no action out of the app's output. Param's
    # own handler shows its messages, so they are not also passed to the handler
    # that the server adds to the root logger.
    param_logger = param.get_logger()
    param_logger.propagate = False
    for handler in param_logger.handlers:
        if not any(isinstance(item, _KnownMessageFilter) for item in handler.filters):
            handler.addFilter(_KnownMessageFilter())
    # Cartopy projects map boundaries through geometries that shapely warns about.
    warnings.filterwarnings(
        "ignore",
        message="invalid value encountered in create_collection",
        category=RuntimeWarning,
    )


@pn.cache()
def get_logger(name: str) -> logging.Logger:
    """
    Set up logger (see https://panel.holoviz.org/how_to/logging/index.html).

    Parameters
    ----------
    name: str
        Name of the logger.

    Returns
    -------
    logging.Logger
        Logger with the specified name.
    """
    logger = logging.getLogger(name)
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setStream(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger


def _setup_dask(dask_distributed: bool) -> None:
    # Start a Dask local cluster for the app, if requested. Its connections are
    # encrypted with credentials made for this run, which only the app's processes
    # have, so that other users of the computer cannot use it, and its dashboard
    # listens on this computer only, on a free port.
    logger = get_logger(name="setup")
    if not dask_distributed:
        logger.info("Using the Dask single-machine scheduler")
        return
    try:
        security = Security.temporary()
    except ImportError as exc:
        raise ImportError(
            "The Dask distributed scheduler needs the cryptography package, which the "
            "app uses to encrypt connections to its Dask cluster. Install "
            "cryptography, or run the app without the distributed scheduler."
        ) from exc
    logger.info("Starting a Dask local cluster")
    # The scheduler and workers keep their files (e.g. data spilled to disk) in a
    # folder only this user can open. By default they would share one in the system's
    # temporary folder, which another user could make first and then change the files
    # in, and Dask adds each process's folder to the paths Python imports modules from.
    directory = tempfile.TemporaryDirectory(
        prefix="climepi-dask-", ignore_cleanup_errors=True
    )
    pn.state.cache["dask_directory"] = directory
    try:
        with _ignoring_interrupts():
            cluster = LocalCluster(
                host="127.0.0.1",
                security=security,
                dashboard_address="127.0.0.1:0",
                local_directory=directory.name,
                scheduler_kwargs={"local_directory": directory.name},
            )
        pn.state.cache["dask_cluster"] = cluster
        # The client uses the cluster's credentials.
        pn.state.cache["dask_client"] = Client(cluster)
    except BaseException:
        _close_dask()
        raise
    logger.info(
        "Dask local cluster started, with its dashboard at %s", cluster.dashboard_link
    )


@contextmanager
def _ignoring_interrupts() -> Iterator[None]:
    # Ignore Ctrl+C meanwhile, so that processes started then ignore it too (on POSIX,
    # where an ignored signal stays ignored in a new program). Ctrl+C then stops the
    # app, which stops the Dask workers, rather than interrupting each worker with a
    # traceback. Signal handlers can only be set in the main thread.
    if current_thread() is not main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _session(
    *,
    clim_dataset_example_base_dir: str | os.PathLike | None,
    clim_dataset_example_names: list[str] | None,
    epi_model_example_names: list[str] | None,
    enable_custom_epi_model: bool,
    enable_climate_download: bool = False,
    enable_local_files: bool = False,
    local_files_root: Path | None = None,
) -> pn.template.BootstrapTemplate:
    # Create a session's controller and page, and clean up when it ends.
    get_logger(name="session").info("Session created")
    controller = Controller(
        clim_dataset_example_base_dir=clim_dataset_example_base_dir,
        clim_dataset_example_names=clim_dataset_example_names,
        epi_model_example_names=epi_model_example_names,
        enable_custom_epi_model=enable_custom_epi_model,
        enable_climate_download=enable_climate_download,
        enable_local_files=enable_local_files,
        local_files_root=local_files_root,
    )
    template = build_page(
        controller,
        enable_climate_download=enable_climate_download,
        enable_local_files=enable_local_files,
    )

    assert pn.state.curdoc is not None
    assert pn.state.curdoc.session_context is not None
    session_id = pn.state.curdoc.session_context.id
    pn.state.cache.setdefault("controllers", {})[session_id] = controller

    # Ensure temp files are cleaned up when a session is closed

    pn.state.on_session_destroyed(_session_destroyed)

    return template


def _cleanup_session(session_id: str) -> None:
    # Close a session's controller, if it is still open.
    controller = pn.state.cache.get("controllers", {}).pop(session_id, None)
    if controller is None:
        return
    logger = get_logger(name="session")
    try:
        controller.close()
    except Exception:
        # Keep closing other sessions, e.g. when the app stops.
        logger.exception("Could not close a session")
        return
    logger.info("Session closed (its temporary files are removed once unused)")


def _session_destroyed(
    session_context: bokeh.application.application.SessionContext,
) -> None:
    # Close the controller of a session that has ended.
    _cleanup_session(session_id=session_context.id)


def _shutdown() -> None:
    # Close all sessions, the Dask client and the Dask cluster when the app stops.
    logger = get_logger(name="stop")
    logger.info("Cleaning up sessions")
    session_ids = list(pn.state.cache.get("controllers", {}).keys())
    for session_id in session_ids:
        _cleanup_session(session_id=session_id)
    pn.state.cache.pop("controllers", None)
    _close_dask()
    logger.info("Stopping app")


def _close_dask() -> None:
    # Close the Dask client, then stop the Dask cluster and remove its folder, if the
    # app started them. Each step runs even if one before it fails.
    logger = get_logger(name="stop")
    with ExitStack() as steps:  # runs the steps added last first
        directory = pn.state.cache.pop("dask_directory", None)
        if directory is not None:
            steps.callback(directory.cleanup)
        cluster = pn.state.cache.pop("dask_cluster", None)
        if cluster is not None:
            steps.callback(cluster.close)
            steps.callback(logger.info, "Stopping the Dask local cluster")
        client = pn.state.cache.pop("dask_client", None)
        if client is not None:
            steps.callback(client.close)
            steps.callback(client.cancel, client.futures, force=True)
            steps.callback(logger.info, "Closing Dask client")


@overload
def _set_shutdown(server: pn.io.server.Server, threaded: Literal[False]) -> None: ...
@overload
def _set_shutdown(
    server: pn.io.threads.StoppableThread, threaded: Literal[True]
) -> None: ...
def _set_shutdown(server, threaded):
    # Close the sessions when the server stops or the process is interrupted, once.
    original_stop = server.stop
    closed = False

    def _shutdown_once() -> None:
        # Close the sessions, unless they are closed already.
        nonlocal closed
        if not closed:
            closed = True
            _shutdown()

    def _stop() -> None:
        # Close the sessions before stopping the server.
        if not threaded or server.is_alive():
            _shutdown_once()
        return original_stop()

    server.stop = _stop

    if current_thread() is not main_thread():
        return
    original_sigint = signal.getsignal(signal.SIGINT)
    original_sigterm = signal.getsignal(signal.SIGTERM)

    signal.signal(
        signal.SIGINT, _extend_signal_handler(original_sigint, _shutdown_once)
    )
    signal.signal(
        signal.SIGTERM, _extend_signal_handler(original_sigterm, _shutdown_once)
    )


def _extend_signal_handler(
    original_handler: Any, extension: Callable[[], None]
) -> Callable[[Any, Any], None]:
    # Run an extra function on a signal, then the original handler.
    def new_handler(signum: int, frame: Any) -> None:
        try:
            extension()
        except Exception:
            traceback.print_exc()
        if callable(original_handler):
            original_handler(signum, frame)
        elif original_handler is signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    return new_handler
