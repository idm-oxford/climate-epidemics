"""Unit tests for the _components module of the app subpackage."""

import param
import pytest

from climepi.app import _components as app_components


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "From the ISIMIP repository (https://data.isimip.org/).",
            'From the ISIMIP repository (<a href="https://data.isimip.org/" '
            'target="_blank" rel="noopener">data.isimip.org</a>).',
        ),
        (
            "Kaye et al. (https://doi.org/10.1016/S2542-5196(24)00238-9), 2024",
            'Kaye et al. (<a href="https://doi.org/10.1016/S2542-5196(24)00238-9" '
            'target="_blank" rel="noopener">DOI</a>), 2024',
        ),
        ("Ranges <5 & >1 °C", "Ranges &lt;5 &amp; &gt;1 °C"),
    ],
)
def test_linkify(text, expected):
    """Bare URLs become short links without swallowing surrounding punctuation."""
    assert app_components.linkify(text) == expected


@pytest.mark.parametrize(
    "message,tone",
    [
        ("Data not loaded", "neutral"),
        ("Loading data...", "info"),
        ("Data loaded: isimip_cities_daily", "success"),
        ("Data load failed: missing file", "danger"),
        ("Need to load climate data", "danger"),
        ("Model has not been run", "neutral"),
        ("Model run complete", "success"),
        ("Plot not yet generated", "neutral"),
        ("Plot generated", "success"),
    ],
)
def test_status_tone(message, tone):
    """Operation messages are colored by outcome."""
    assert app_components.status_tone(message) == tone


def test_status_message_tone():
    """The tone follows bound messages unless it is set explicitly."""

    class Source(param.Parameterized):
        status = param.String(default="Loading data...")

    source = Source()
    inferred = app_components.StatusMessage(value=source.param.status)
    assert inferred.tone == "info"
    source.status = "Data load failed: missing file"
    assert inferred.tone == "danger"

    explicit = app_components.StatusMessage(tone="neutral")
    explicit.value = "Place not found."
    assert explicit.tone == "neutral"
