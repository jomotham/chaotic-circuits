from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import HashableList
from numpy.typing import ArrayLike

from circuit_models import LogisticCircuit, LogisticRegime
from plotting import (
    CIRCUIT_STYLE,
    REFERENCE_STYLE,
    SIM_STYLE,
    draw_bifurcation,
    format_generation_axes,
    format_parameter_axes,
    format_unit_axes,
    label_panel,
    mark_regimes,
    ramp_colors,
)
from process_data import CircuitRun
from simulation import logistic_map, logistic_simulation, settled_populations
from style import DOUBLE

SECTION_HEIGHTS = (4.725, 3.245)  # Figure section heights (in)
SECTION_GAP = 0.04  # Extra space between sections
COBWEB_ROW, GENERATION_ROW, BIFURCATION_ROW = 1.38, 0.7, 0.9  # Relative row heights
NUMERICAL_ROWS = (GENERATION_ROW, COBWEB_ROW, BIFURCATION_ROW)  # (a), (b), (c)
CIRCUIT_ROWS = (GENERATION_ROW, COBWEB_ROW)  # (d), (e)

SIM_SERIES_STYLE: Mapping[str, Any] = {**SIM_STYLE, "marker": "o", "markersize": 2.5}


# --- Data -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RegimeColumn:
    """One regime column in the figure."""

    regime: LogisticRegime
    color: str
    simulated: np.ndarray
    measured: np.ndarray
    trace_generation: np.ndarray
    trace_population: np.ndarray


@dataclass(frozen=True, eq=False)
class LogisticFigureData:
    """All data for the overview figure."""

    columns: tuple[RegimeColumn, ...]
    ngens: int
    alpha1_range: tuple[float, float]
    alpha1s: np.ndarray
    settled: np.ndarray


def _regime_column(
    regime: LogisticRegime, run: CircuitRun, color: str, ngens: int
) -> RegimeColumn:
    complete = int(np.nanmax(run.generation_axis) - 0.5)  # last whole generation
    if complete < ngens:
        raise ValueError(
            f"{regime.label}: capture {run.capture.sources} has only "
            f"{complete} complete generations, need {ngens}"
        )
    measured = run.generation_medians.loc[1:ngens].to_numpy()
    in_view = run.generation_axis <= ngens + 0.5
    return RegimeColumn(
        regime=regime,
        color=color,
        simulated=logistic_simulation(
            regime.alpha1, regime.alpha2, ngens, run.initial_population
        ),
        measured=measured,
        trace_generation=run.generation_axis[in_view],
        trace_population=run.capture["Population"].to_numpy()[in_view],
    )


def build_logistic_figure_data(
    circuit: LogisticCircuit,
    runs: Mapping[str, CircuitRun],
    *,
    ngens: int = 28,
    alpha1_range: tuple[float, float] = (2.4, 4.0),
    alpha1_step: float = 0.0002,
    bifurcation_ngens: int = 1000,
    bifurcation_nkeep: int = 300,
    bifurcation_x0: float = 0.2,
) -> LogisticFigureData:
    """Simulate and collect every panel's data, one column per regime of `circuit`."""
    regimes = circuit.regimes
    colors = ramp_colors([regime.label for regime in regimes])
    columns = tuple(
        _regime_column(regime, runs[regime.label], colors[regime.label], ngens)
        for regime in regimes
    )
    alpha1s = np.arange(*alpha1_range, alpha1_step)
    settled = settled_populations(
        alpha1s,
        circuit.alpha2_from_alpha1(alpha1s),
        bifurcation_ngens,
        bifurcation_nkeep,
        bifurcation_x0,
    )
    return LogisticFigureData(columns, ngens, alpha1_range, alpha1s, settled)


# --- Drawing --------------------------------------------------------------------------


def cobweb_segments(populations: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The cobweb of `populations` as x and y coordinates, ready for `ax.plot`.

    Each segment is its own NaN-separated subpath so dash patterns restart on every
    segment. As one polyline, a settled cycle retraces the same segments with shifted
    dashes, which fill each other's gaps and look solid.
    """
    p = np.asarray(populations)
    x = np.repeat(p, 2)[:-1]
    y = np.concatenate([[0], np.repeat(p[1:], 2)])
    gaps = np.full(len(x) - 1, np.nan)
    return (
        np.column_stack([x[:-1], x[1:], gaps]).ravel(),
        np.column_stack([y[:-1], y[1:], gaps]).ravel(),
    )


def draw_cobweb(
    ax: Axes,
    alpha1: float,
    alpha2: float,
    populations: ArrayLike,
    **style: Any,
) -> None:
    """Cobweb of `populations` over the map curve and the diagonal x[n+1] = x[n].

    `style` goes to the cobweb line only.
    """
    xs = np.linspace(0, 1, 200)
    ax.plot(xs, xs, **REFERENCE_STYLE)
    ax.plot(xs, logistic_map(xs, alpha1, alpha2), **REFERENCE_STYLE)
    ax.plot(*cobweb_segments(populations), **style)


def _draw_column(
    axes: Mapping[str, Axes], j: int, col: RegimeColumn, ngens: int
) -> None:
    """Draw panels (a), (b), (d) and (e) for one regime."""

    def left(label: str) -> str | None:
        """Only the leftmost column gets y labels."""
        return label if j == 0 else None

    alpha1, alpha2 = col.regime.alpha1, col.regime.alpha2

    ax = axes[f"a{j}"]
    generations = np.arange(1, ngens + 1)
    ax.plot(generations, col.simulated, color=col.color, **SIM_SERIES_STYLE)
    format_generation_axes(ax, ngens, ylabel=left(r"$x_n$"))
    ax.set_title(rf"{col.regime.label} ($\alpha_1 = {alpha1:.3f}$)")

    ax = axes[f"b{j}"]
    draw_cobweb(ax, alpha1, alpha2, col.simulated, color=col.color, **SIM_STYLE)
    format_unit_axes(ax, xlabel=r"$x_n$", ylabel=left(r"$x_{n+1}$"))

    ax = axes[f"d{j}"]
    ax.plot(
        col.trace_generation, col.trace_population, color=col.color, **CIRCUIT_STYLE
    )
    format_generation_axes(ax, ngens, ylabel=left(r"$x_n$ (V)"))

    ax = axes[f"e{j}"]
    draw_cobweb(ax, alpha1, alpha2, col.measured, color=col.color)
    format_unit_axes(ax, xlabel=r"$x_n$ (V)", ylabel=left(r"$x_{n+1}$ (V)"))


def make_logistic_overview(data: LogisticFigureData) -> Figure:
    """Draw the two-column overview: numerical rows (a)-(c), circuit rows (d)-(e)."""
    ncols = len(data.columns)
    fig = plt.figure(figsize=(DOUBLE, sum(SECTION_HEIGHTS)), layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=SECTION_HEIGHTS, hspace=SECTION_GAP)
    numerical = fig.add_subfigure(rows[0])
    circuit = fig.add_subfigure(rows[1])

    def row(panel: str) -> HashableList[str]:
        return [f"{panel}{j}" for j in range(ncols)]

    top = numerical.subplot_mosaic(
        [row("a"), row("b"), ["c"] * ncols], height_ratios=NUMERICAL_ROWS
    )
    bottom = circuit.subplot_mosaic([row("d"), row("e")], height_ratios=CIRCUIT_ROWS)
    axes = top | bottom

    for j, col in enumerate(data.columns):
        _draw_column(axes, j, col, data.ngens)

    ax = axes["c"]
    draw_bifurcation(ax, data.alpha1s, data.settled)
    mark_regimes(ax, [(c.regime.label, c.regime.alpha1, c.color) for c in data.columns])
    format_parameter_axes(ax, data.alpha1_range, xlabel=r"$\alpha_1$", ylabel=r"$x$")

    for key in ("a0", "b0", "c", "d0", "e0"):
        label_panel(axes[key], f"({key[0]})")
    return fig
