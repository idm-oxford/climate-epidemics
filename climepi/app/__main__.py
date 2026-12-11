"""Entry point for the application. Run with ``python -m climepi.app``."""

import argparse

from climepi.app._server import run_app

parser = argparse.ArgumentParser(
    description="Run the climepi app locally. The app listens on localhost only, so "
    "only this computer can open it."
)
parser.add_argument(
    "--dask-distributed",
    action="store_true",
    default=False,
    help="Use the Dask distributed scheduler. If not specified, the Dask "
    "single-machine scheduler using threads will be used. To use the distributed "
    "scheduler, a Dask local cluster must be started from a separate terminal by "
    "running ``python -m climepi.app.cluster`` before starting the app. Other users "
    "of this computer can connect to that cluster without the app's password, so do "
    "not use this on a shared computer.",
)
parser.add_argument(
    "--local-files",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Let app users open NetCDF and CSV files on this computer, and save "
    "retrieved data to its folders (on unless --no-local-files is given).",
)
parser.add_argument(
    "--local-files-root",
    metavar="PATH",
    default=None,
    help="Limit local files to this folder: app users can then only open files in it "
    "and its subfolders, and only save data there.",
)
parser.add_argument(
    "--climate-download",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Let app users retrieve climate data online (on unless "
    "--no-climate-download is given).",
)
parser.add_argument(
    "--password",
    action="store_true",
    default=False,
    help="Ask for a password, made at random and shown when the app starts. Use this "
    "on a shared computer, where other users could otherwise open the app and your "
    "files.",
)

args = parser.parse_args()
run_app(
    dask_distributed=args.dask_distributed,
    enable_climate_download=args.climate_download,
    enable_local_files=args.local_files,
    local_files_root=args.local_files_root,
    password=args.password,
    address="localhost",
)
