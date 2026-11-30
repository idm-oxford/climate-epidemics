"""Operations that the app both carries out and writes as Python code."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# Generated code is wrapped to the line length used for climepi itself.
_LINE_LENGTH = 88
_INDENT = "    "


@dataclass(frozen=True)
class Expression:
    """
    Code written as it is, such as the name of a variable, in place of a value.

    Parameters
    ----------
    code : str
        The code.
    """

    code: str


def _literal(value: Any) -> Any:
    # Convert a value to one that can be written as Python code, so that the code
    # rebuilds the value exactly.
    if isinstance(value, (Call, Expression)):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"Cannot write the non-finite number {value} as code.")
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_literal(item) for item in value)
    if isinstance(value, dict):
        return {_literal(key): _literal(item) for key, item in value.items()}
    if isinstance(value, slice):
        return slice(_literal(value.start), _literal(value.stop), _literal(value.step))
    raise TypeError(f"Cannot write {type(value).__name__} values as code.")


def _value_code(value: Any, receiver: str) -> str:
    # Write a value as code, with strings in double quotes as ruff would format them.
    if isinstance(value, Call):
        return receiver + value.code(receiver)
    if isinstance(value, Expression):
        return value.code
    if isinstance(value, str):
        text = repr(value)
        if text.startswith("'") and '"' not in value:
            text = '"' + text[1:-1].replace("\\'", "'") + '"'
        return text
    if isinstance(value, list):
        return "[" + ", ".join(_value_code(item, receiver) for item in value) + "]"
    if isinstance(value, tuple):
        items = [_value_code(item, receiver) for item in value]
        return "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"
    if isinstance(value, dict):
        pairs = (
            f"{_value_code(key, receiver)}: {_value_code(item, receiver)}"
            for key, item in value.items()
        )
        return "{" + ", ".join(pairs) + "}"
    if isinstance(value, slice):
        bounds = [value.start, value.stop] + ([value.step] if value.step else [])
        return "slice(" + ", ".join(_value_code(b, receiver) for b in bounds) + ")"
    return repr(value)


def literal_code(value: Any) -> str:
    """
    Write a value as Python code that rebuilds it.

    Parameters
    ----------
    value : Any
        A value that can be written as code (see `Call`), or an `Expression`.

    Returns
    -------
    str
        The code, e.g. ``["ssp245", "sai15"]``.
    """
    return _value_code(_literal(value), "")


def _resolve(value: Any, obj: Any) -> Any:
    # Evaluate the calls nested in a value on the object being operated on.
    if isinstance(value, Call):
        return value.apply(obj)
    if isinstance(value, (list, tuple)):
        return type(value)(_resolve(item, obj) for item in value)
    if isinstance(value, dict):
        return {key: _resolve(item, obj) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class Call:
    """
    A method call on a dataset or plot, which can be applied or written as code.

    Parameters
    ----------
    method : str
        Name of the method, as a dotted path from the object it is called on (e.g.
        "climepi.yearly_average"). "__getitem__" is written as indexing.
    args : tuple, optional
        Positional arguments. These, and the keyword arguments, must be values that
        can be written as code (or calls on the same object, which are evaluated on
        it).
    kwargs : dict, optional
        Keyword arguments.
    display_kwargs : dict, optional
        Keyword arguments that only change how the app shows a plot (e.g. its size),
        which are applied but not written as code. A dictionary value is merged into
        the keyword argument of the same name.
    call : bool, optional
        Whether to call the method. If False, the attribute at the path is taken
        instead (e.g. "time.dt.year"), without arguments. Default is True.
    """

    method: str
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    display_kwargs: Mapping[str, Any] = field(default_factory=dict)
    call: bool = True

    def __post_init__(self) -> None:
        # Store arguments as code-compatible values, and fail early for others.
        object.__setattr__(self, "args", tuple(_literal(arg) for arg in self.args))
        object.__setattr__(
            self, "kwargs", {key: _literal(arg) for key, arg in self.kwargs.items()}
        )

    def apply(self, obj: Any) -> Any:
        """Call the method on an object, and return the result."""
        method = obj
        for name in self.method.split("."):
            method = getattr(method, name)
        if not self.call:
            return method
        kwargs = _resolve(dict(self.kwargs), obj)
        for key, value in self.display_kwargs.items():
            if isinstance(value, dict) and isinstance(kwargs.get(key), dict):
                kwargs[key] = {**value, **kwargs[key]}
            else:
                kwargs.setdefault(key, value)
        return method(*_resolve(self.args, obj), **kwargs)

    def code(self, receiver: str = "") -> str:
        """
        Write the call as code, following the code for the object it is called on.

        Parameters
        ----------
        receiver : str, optional
            Code for the object, used for calls nested in the arguments.

        Returns
        -------
        str
            Code for the call, e.g. ``.sel(time=slice("2000", "2010"))``.
        """
        if not self.call:
            return f".{self.method}"
        arguments = self._arguments(receiver)
        if self.method == "__getitem__":
            return "[" + ", ".join(arguments) + "]"
        return f".{self.method}(" + ", ".join(arguments) + ")"

    def _arguments(self, receiver: str) -> list[str]:
        # Code for each argument, positional then keyword.
        return [_value_code(arg, receiver) for arg in self.args] + [
            f"{key}={_value_code(arg, receiver)}" for key, arg in self.kwargs.items()
        ]


def _statement(target: str, operator: str, receiver: str, calls: Sequence[Call]) -> str:
    # Write an assignment of calls chained on an object, with the last call's
    # arguments one per line if the line is long.
    line = f"{target} {operator} {receiver}" + "".join(
        call.code(receiver) for call in calls
    )
    # Indexing and calls without arguments are not wrapped.
    arguments = calls[-1]._arguments(receiver) if calls else []
    if len(line) <= _LINE_LENGTH or not arguments or calls[-1].method == "__getitem__":
        return line
    head = receiver + "".join(call.code(receiver) for call in calls[:-1])
    body = "".join(f"{_INDENT}{argument},\n" for argument in arguments)
    return f"{target} {operator} {head}.{calls[-1].method}(\n{body})"


def assignment(target: str, receiver: str, call: Call) -> str:
    """
    Write a statement assigning the result of a call on an object to a variable.

    Parameters
    ----------
    target : str
        Name of the variable assigned to.
    receiver : str
        Code for the object the method is called on (e.g. a module or variable name).
    call : Call
        The call.

    Returns
    -------
    str
        The statement, with the arguments one per line if it is long.
    """
    return _statement(target, "=", receiver, [call])


@dataclass(frozen=True)
class PlotRecipe:
    """
    The calls that draw a plot from a dataset.

    Parameters
    ----------
    layers : sequence of sequences of Call
        Each layer is a chain of calls on the dataset that draws part of the plot.
    combine : {"*", "+"}, optional
        Whether layers are overlaid ("*") or placed side by side ("+").
    post : sequence of Call, optional
        Calls on the combined plot (e.g. to set options).
    """

    layers: Sequence[Sequence[Call]]
    combine: Literal["*", "+"] = "*"
    post: Sequence[Call] = ()

    def apply(self, ds: Any) -> Any:
        """Draw the plot from a dataset."""
        plot = None
        for layer in self.layers:
            part = ds
            for call in layer:
                part = call.apply(part)
            if plot is None:
                plot = part
            else:
                plot = plot * part if self.combine == "*" else plot + part
        for call in self.post:
            plot = call.apply(plot)
        return plot

    def code(self, source: str, target: str = "plot") -> list[str]:
        """
        Write the statements that draw the plot.

        Parameters
        ----------
        source : str
            Name of the dataset variable.
        target : str, optional
            Name of the plot variable. Default is "plot".

        Returns
        -------
        list of str
            Statements drawing the plot, followed by the plot variable (so that a
            notebook displays it).
        """
        statements = []
        for index, layer in enumerate(self.layers):
            operator = "=" if index == 0 else f"{self.combine}="
            statements.append(_statement(target, operator, source, layer))
        if self.post:
            statements.append(_statement(target, "=", target, self.post))
        return [*statements, target]


@dataclass(frozen=True)
class PlotRecord:
    """
    The steps taken to plot a dataset, which can be written as code.

    Parameters
    ----------
    steps : sequence of Call
        Calls preparing the data for plotting, applied in turn.
    recipe : PlotRecipe
        Calls drawing the plot from the prepared data.
    """

    steps: Sequence[Call]
    recipe: PlotRecipe

    def code(self, source: str, target: str, plot: str = "plot") -> str:
        """
        Write code preparing the data in one variable and plotting it.

        Parameters
        ----------
        source : str
            Name of the variable holding the dataset (e.g. "ds_clim").
        target : str
            Name of the variable for the prepared data (e.g. "ds_clim_plot").
        plot : str, optional
            Name of the plot variable. Default is "plot".

        Returns
        -------
        str
            The code.
        """
        statements = []
        receiver = source
        for step in self.steps:
            statements.append(_statement(target, "=", receiver, [step]))
            receiver = target
        statements.extend(self.recipe.code(receiver, plot))
        return "\n".join(statements)
