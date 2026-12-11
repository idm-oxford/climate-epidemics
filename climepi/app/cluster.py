"""
Former command starting a Dask cluster for the app, which now starts its own.

Run with ``--dask-distributed`` (``python -m climepi.app --dask-distributed``), the app
starts a Dask local cluster, whose connections only the app's processes can make, and
stops it when the app stops.
"""

import sys

_MESSAGE = (
    "python -m climepi.app.cluster is no longer needed: the app starts its own Dask "
    "cluster when run with --dask-distributed (python -m climepi.app "
    "--dask-distributed)."
)


def _main() -> None:
    # Explain that the app starts its own cluster, and exit with an error code.
    sys.exit(_MESSAGE)


if __name__ == "__main__":
    _main()  # pragma: no cover
