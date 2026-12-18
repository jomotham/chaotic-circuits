from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from circuit_models import PredPreyCircuit, PredPreyRegime
from plotting import (
    draw_bifurcation,
    format_parameter_axes,
    label_panel,
    mark_regimes,
    ramp_colors,
)
from simulation import settled_predprey_pops
from style import DOUBLE

BIFURCATION_HEIGHT = 2.8  # Figure height (in)
PREDATOR_YLIM = (0.0, 2.5)
PREDATOR_TICKS = (0.0, 1.0, 2.0)


# --- Data -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PredPreyBifurcationData:
    """Settled populations over a sweep of d, with the circuit's regimes to mark."""

    regimes: tuple[PredPreyRegime, ...]
    colors: Mapping[str, str]  # keyed by regime label
    d_range: tuple[float, float]
    ds: np.ndarray
    prey: np.ndarray  # shape (nkeep, len(ds))
    predator: np.ndarray  # shape (nkeep, len(ds))


def build_predprey_bifurcation_data(
    circuit: PredPreyCircuit,
    *,
    d_range: tuple[float, float] = (2.0, 3.9),  # measured circuit diverges past ~3.905
    d_step: float = 0.0002,
    ngens: int = 1000,
    nkeep: int = 300,
    x0: tuple[float, float] = (0.6, 0.35),
) -> PredPreyBifurcationData:
    """Sweep d with the other parameters of `circuit` fixed, and mark its regimes.

    `x0` is the initial (prey, predator) population.
    """
    regimes = tuple(circuit.regimes)
    ds = np.arange(*d_range, d_step)
    prey, predator = settled_predprey_pops(
        circuit.a1, circuit.a2, circuit.b, circuit.c, ds, ngens, nkeep, x0
    )
    colors = ramp_colors([regime.label for regime in regimes])
    return PredPreyBifurcationData(regimes, colors, d_range, ds, prey, predator)


# --- Drawing --------------------------------------------------------------------------


def draw_predprey_bifurcation(
    prey_ax: Axes, predator_ax: Axes, data: PredPreyBifurcationData
) -> None:
    """Prey and predator bifurcation diagrams over d, each regime's d marked on both.

    `prey_ax` is drawn as the upper panel, so its x tick labels are hidden.
    """
    D_RANGE = (2, 4)
    regimes = [(r.label, r.d, data.colors[r.label]) for r in data.regimes]

    draw_bifurcation(prey_ax, data.ds, data.prey)
    mark_regimes(prey_ax, regimes)
    format_parameter_axes(prey_ax, data.d_range, xlabel="", ylabel=r"Prey, $x$")
    prey_ax.tick_params(labelbottom=False)

    draw_bifurcation(predator_ax, data.ds, data.predator)
    mark_regimes(predator_ax, regimes, labeled=False)
    format_parameter_axes(
        predator_ax,
        D_RANGE,
        xlabel=r"$d$",
        ylabel=r"Predator, $y$",
        ylim=PREDATOR_YLIM,
        yticks=PREDATOR_TICKS,
    )


def make_predprey_bifurcation(data: PredPreyBifurcationData) -> Figure:
    """Draw the prey bifurcation diagram above the predator one, sharing d."""
    fig, (prey_ax, predator_ax) = plt.subplots(
        2, 1, figsize=(DOUBLE, BIFURCATION_HEIGHT), sharex=True, layout="constrained"
    )
    draw_predprey_bifurcation(prey_ax, predator_ax, data)
    fig.align_ylabels()
    for letter, ax in zip("ab", (prey_ax, predator_ax), strict=True):
        label_panel(ax, f"({letter})")
    return fig
