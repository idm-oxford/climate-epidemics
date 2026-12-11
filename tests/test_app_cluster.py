"""Unit tests for the cluster module of the app subpackage."""

import pytest

from climepi.app import cluster


def test_main():
    """Test that the former command explains that the app starts its own cluster."""
    with pytest.raises(SystemExit, match="--dask-distributed") as info:
        cluster._main()
    assert info.value.code == cluster._MESSAGE
