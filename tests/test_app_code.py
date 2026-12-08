"""Unit tests for the _code module of the app subpackage."""

import ast

import numpy as np
import pytest
import xarray as xr

from climepi.app._code import Call, Format, Loop, PlotRecipe, PlotRecord, Variable


@pytest.mark.parametrize(
    "value",
    [
        "Oxford",
        "O'Neil",
        'Say "hi"',
        "Both ' and \"",
        "Tab\tand newline\n",
        1,
        -2.5,
        True,
        None,
        [1, "a"],
        (1,),
        (1, 2.0),
        {"realization": "example realization"},
    ],
)
def test_literal_round_trip(value):
    """Test that values are written as code that rebuilds them exactly."""
    code = Call("f", (value,)).code()
    assert code.startswith(".f(") and code.endswith(")")
    assert ast.literal_eval(code[3:-1]) == value


def test_strings_use_double_quotes():
    """Test that strings are written with double quotes where possible."""
    assert (
        Call("sel", kwargs={"scenario": "ssp245"}).code() == '.sel(scenario="ssp245")'
    )
    assert Call("f", ("O'Neil",)).code() == '.f("O\'Neil")'
    assert Call("f", ('Say "hi"',)).code() == ".f('Say \"hi\"')"


def test_numpy_values_and_slices():
    """Test that numpy values become Python values, and slices are written."""
    call = Call(
        "sel",
        (np.array([1, 2]),),
        {"time": slice(np.str_("2000"), "2010"), "step": slice(0, 10, 2)},
    )
    assert call.args == ([1, 2],)
    assert call.code() == (
        '.sel([1, 2], time=slice("2000", "2010"), step=slice(0, 10, 2))'
    )
    assert type(Call("f", (np.int64(3),)).args[0]) is int


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object(), {1, 2}])
def test_unwritable_values_rejected(value):
    """Test that values that cannot be written as code are rejected early."""
    with pytest.raises(TypeError, match="Cannot write"):
        Call("f", (value,))


def test_apply_and_nested_calls():
    """Test applying calls along dotted paths, with nested calls and indexing."""
    ds = xr.Dataset(
        {"a": ("time", [1.0, 2.0, 3.0]), "b": ("time", [0.0, 0.0, 0.0])},
        coords={"time": [2000, 2001, 2002]},
    )
    nested = Call("time.isin", ([2000, 2002],))
    select = Call("isel", kwargs={"time": nested})
    assert select.code("ds") == ".isel(time=ds.time.isin([2000, 2002]))"
    assert select.apply(ds).time.values.tolist() == [2000, 2002]
    in_list = Call("f", ([nested],), {"options": {"key": nested}})
    assert in_list.code("ds") == (
        ".f([ds.time.isin([2000, 2002])], options={'key': ds.time.isin([2000, 2002])})"
    ).replace("'", '"')
    index = Call("__getitem__", (["a"],))
    assert index.code() == '[["a"]]'
    assert list(index.apply(ds).data_vars) == ["a"]
    total = Call("a.sum")
    assert total.apply(ds).item() == 6.0
    assert total.code() == ".a.sum()"


def test_display_kwargs():
    """Test that display options are applied, merged into dicts, but not written."""
    received = {}

    class Target:
        def plot(self, **kwargs):
            received.update(kwargs)

    call = Call(
        "plot",
        kwargs={"label": "Mean", "style": {"color": "black"}},
        display_kwargs={
            "height": 340,
            "style": {"width": 2, "color": "grey"},
            "label": "x",
        },
    )
    call.apply(Target())
    assert received == {
        "label": "Mean",
        "style": {"width": 2, "color": "black"},
        "height": 340,
    }
    assert call.code() == '.plot(label="Mean", style={"color": "black"})'


def test_plot_recipe():
    """Test drawing and writing plots of overlaid or adjacent layers."""
    recipe = PlotRecipe(
        layers=[[Call("upper")], [Call("lower"), Call("center", (" x ",))]],
        post=[Call("strip")],
    )
    assert recipe.code("text") == [
        "plot = text.upper()",
        'plot *= text.lower().center(" x ")',
        "plot = plot.strip()",
        "plot",
    ]
    side_by_side = PlotRecipe([[Call("upper")], [Call("lower")]], combine="+")
    assert side_by_side.apply("Ab") == "ABab"
    assert side_by_side.code("text")[1] == "plot += text.lower()"


def test_plot_recipe_overlay():
    """Test that overlaid layers are multiplied."""

    class Layer:
        def __init__(self, name):
            self.name = name

        def __mul__(self, other):
            return Layer(f"{self.name}*{other.name}")

    class Source:
        def first(self):
            return Layer("first")

        def second(self):
            return Layer("second")

    plot = PlotRecipe([[Call("first")], [Call("second")]]).apply(Source())
    assert plot.name == "first*second"


def test_plot_record_code():
    """Test writing data steps and a plot, wrapping long calls."""
    record = PlotRecord(
        steps=(
            Call("__getitem__", (["temperature", "time_bnds"],)),
            Call(
                "climepi.sel_geo",
                ("Oxford, Oxfordshire, England, United Kingdom",),
                {"lon": -1.2577, "lat": 51.752},
            ),
        ),
        recipe=PlotRecipe(
            [
                [
                    Call(
                        "climepi.plot_uncertainty_interval_decomposition",
                        kwargs={
                            "internal_variability_method": "polyfit",
                            "kwargs_baseline": {"label": "Mean (a, b)"},
                        },
                    )
                ]
            ],
            post=[Call("opts", kwargs={"legend_position": "top_left"})],
        ),
    )
    assert record.code("ds_clim", "ds_plot") == "\n".join(
        [
            'ds_plot = ds_clim[["temperature", "time_bnds"]]',
            "ds_plot = ds_plot.climepi.sel_geo(",
            '    "Oxford, Oxfordshire, England, United Kingdom",',
            "    lon=-1.2577,",
            "    lat=51.752,",
            ")",
            "plot = ds_plot.climepi.plot_uncertainty_interval_decomposition(",
            '    internal_variability_method="polyfit",',
            '    kwargs_baseline={"label": "Mean (a, b)"},',
            ")",
            'plot = plot.opts(legend_position="top_left")',
            "plot",
        ]
    )
    for line in record.code("ds_clim", "ds_plot").splitlines():
        assert len(line) <= 88
    # A long call with escaped quotes in a string is split between arguments.
    long = PlotRecord(
        steps=(),
        recipe=PlotRecipe(
            [
                [
                    Call(
                        "f",
                        ('A long "quoted, string", with commas' + " " * 40, 1),
                        item="a variable",
                    )
                ]
            ]
        ),
    )
    assert long.code("ds", "unused").splitlines()[0] == 'plot = ds["a variable"].f('
    assert long.code("ds", "unused").splitlines()[1:3] == [
        '    \'A long "quoted, string", with commas' + " " * 40 + "',",
        "    1,",
    ]
    # Plots drawn from the dataset itself use its name.
    assert PlotRecord((), PlotRecipe([[Call("f")]])).code("ds", "x") == (
        "plot = ds.f()\nplot"
    )


def test_plot_recipe_loop():
    """Test drawing layers for each group in a loop, and writing the loop as code."""
    ds = xr.Dataset(
        {"temperature": (("scenario", "time"), np.arange(6.0).reshape(2, 3))},
        coords={"scenario": ["low", "a much longer scenario name"], "time": [1, 2, 3]},
    )
    loop = Loop(
        ["scenario", "line_dash"],
        [("low", "solid"), ("a much longer scenario name", "dashed")],
        [
            Call("sel", kwargs={"scenario": Variable("scenario")}),
            Call("isel", kwargs={"time": Call("time.isin", ([1, 2],))}),
        ],
        [
            [
                Call(
                    "hvplot.line",
                    kwargs={
                        "x": "time",
                        "label": Format("Mean ({scenario})"),
                        "line_dash": Variable("line_dash"),
                        "hover_cols": [Variable("scenario")],
                    },
                )
            ]
        ],
    )
    recipe = PlotRecipe([], loop=loop)
    assert recipe.packages == ("import holoviews as hv",)
    code = recipe.code("ds", "plot")
    # A long list of groups is written one group per line.
    assert code[:5] == [
        "plot = hv.Overlay()",
        "for scenario, line_dash in [\n"
        '    ("low", "solid"),\n'
        '    ("a much longer scenario name", "dashed"),\n'
        "]:",
        "    ds_group = ds.sel(scenario=scenario).isel(time=ds.time.isin([1, 2]))",
        "    plot *= ds_group.hvplot.line(\n"
        '        x="time",\n'
        '        label=f"Mean ({scenario})",\n'
        "        line_dash=line_dash,\n"
        "        hover_cols=[scenario],\n"
        "    )",
        "plot",
    ]
    import hvplot.xarray  # noqa

    plot = recipe.apply(ds)
    namespace = {"ds": ds}
    exec("import holoviews as hv\n" + "\n".join(code), namespace)
    assert [curve.label for curve in plot] == [
        "Mean (low)",
        "Mean (a much longer scenario name)",
    ]
    assert [curve.label for curve in namespace["plot"]] == [
        curve.label for curve in plot
    ]
    # Layers drawn before the loop start the plot instead of an empty overlay.
    first = [
        Call("isel", kwargs={"scenario": 0}),
        Call("hvplot.line", kwargs={"x": "time", "label": "All"}),
    ]
    recipe = PlotRecipe([first], loop=loop)
    assert recipe.packages == ()
    assert recipe.code("ds", "plot")[0].startswith(
        "plot = ds.isel(scenario=0).hvplot.line("
    )
    assert [curve.label for curve in recipe.apply(ds)][0] == "All"
