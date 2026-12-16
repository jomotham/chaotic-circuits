from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from circuit_models import LogisticCircuit, LogisticRegime
from plotting import (
    CIRCUIT_STYLE,
    REFERENCE_STYLE,
    SIM_STYLE,
    UNIT_TICKS,
    draw_bifurcation,
    format_generation_axes,
    format_unit_axes,
    label_panel,
    mark_regimes,
    ramp_colors,
)
from process_data import CircuitRun
from simulation import (
    cobweb_path,
    logistic_map,
    logistic_simulation,
    settled_populations,
)
from style import DOUBLE

# Panel heights in inches
SECTION_HEIGHTS = (4.725, 3.245)  # in: numerical, circuit
NUMERICAL_ROWS = (1.38, 0.7, 0.9)  # (a) cobwebs, (b) generations, (c) bifurcation
CIRCUIT_ROWS = (0.7, 1.38)  # (d) generations, (e) cobwebs
SIM_MARKER_SIZE = 2.5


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


def draw_cobweb(
    ax: Axes,
    alpha1: float,
    alpha2: float,
    populations: np.typing.ArrayLike,
    **style: Any,
) -> None:
    """Cobweb of `populations` over the map curve and the diagonal x[n+1] = x[n].

    `style` goes to the cobweb line only.
    """
    xs = np.linspace(0, 1, 200)
    ax.plot(xs, xs, **REFERENCE_STYLE)
    ax.plot(xs, logistic_map(xs, alpha1, alpha2), **REFERENCE_STYLE)
    ax.plot(*cobweb_path(populations), **style)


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


def make_logistic_overview(data: LogisticFigureData) -> Figure:
    """Draw the two-column overview: numerical rows (a)-(c), circuit rows (d)-(e)."""
    ncols = len(data.columns)
    fig = plt.figure(figsize=(DOUBLE, sum(SECTION_HEIGHTS)), layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=SECTION_HEIGHTS)
    numerical = fig.add_subfigure(rows[0])
    circuit = fig.add_subfigure(rows[1])
    numerical.supylabel("Numerical")
    circuit.supylabel("Circuit")

    top = numerical.subplot_mosaic(
        [
            [f"a{j}" for j in range(ncols)],
            [f"b{j}" for j in range(ncols)],
            ["c"] * ncols,
        ],
        height_ratios=NUMERICAL_ROWS,
    )
    bottom = circuit.subplot_mosaic(
        [[f"d{j}" for j in range(ncols)], [f"e{j}" for j in range(ncols)]],
        height_ratios=CIRCUIT_ROWS,
    )

    generations = np.arange(1, data.ngens + 1)
    for j, col in enumerate(data.columns):
        first = j == 0
        alpha1, alpha2 = col.regime.alpha1, col.regime.alpha2

        ax = top[f"a{j}"]
        draw_cobweb(ax, alpha1, alpha2, col.simulated, color=col.color)
        format_unit_axes(ax, xlabel=r"$x_n$", ylabel=r"$x_{n+1}$" if first else None)
        ax.set_title(rf"{col.regime.label} ($\alpha_1 = {alpha1:.3f}$)")

        ax = top[f"b{j}"]
        ax.plot(
            generations,
            col.simulated,
            color=col.color,
            marker="o",
            markersize=SIM_MARKER_SIZE,
            **SIM_STYLE,
        )
        format_generation_axes(ax, data.ngens, ylabel=r"$x_n$" if first else None)

        ax = bottom[f"d{j}"]
        ax.plot(
            col.trace_generation, col.trace_population, color=col.color, **CIRCUIT_STYLE
        )
        format_generation_axes(ax, data.ngens, ylabel=r"$x_n$ (V)" if first else None)

        ax = bottom[f"e{j}"]
        draw_cobweb(ax, alpha1, alpha2, col.measured, color=col.color)
        format_unit_axes(
            ax, xlabel=r"$x_n$ (V)", ylabel=r"$x_{n+1}$ (V)" if first else None
        )

    ax = top["c"]
    draw_bifurcation(ax, data.alpha1s, data.settled)
    mark_regimes(
        ax,
        {col.regime.label: col.regime.alpha1 for col in data.columns},
        {col.regime.label: col.color for col in data.columns},
    )
    ax.set(
        xlim=data.alpha1_range,
        ylim=(0, 1),
        yticks=UNIT_TICKS,
        xlabel=r"$\alpha_1$",
        ylabel=r"$x$",
    )

    for letter, ax in zip(
        "abcde",
        [top["a0"], top["b0"], top["c"], bottom["d0"], bottom["e0"]],
        strict=True,
    ):
        label_panel(ax, f"({letter})")
    return fig
