from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from circuit_models import LogisticCircuit, LogisticRegime
from plotting import ramp_colors
from process_data import CircuitRun
from simulation import logistic_simulation, settled_populations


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
    """ "All data for the overview figure."""

    columns: tuple[RegimeColumn, ...]
    ngens: int
    alpha1s: np.ndarray
    settled: np.ndarray


def _regime_column(
    regime: LogisticRegime, run: CircuitRun, color: str, ngens: int
) -> RegimeColumn:
    measured = run.generation_medians.loc[1:ngens].to_numpy()
    if len(measured) < ngens:
        raise ValueError(
            f"{regime.label}: capture {run.capture.sources} has only "
            f"{len(measured)} generations, need {ngens}"
        )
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
    ngens: int = 30,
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
    return LogisticFigureData(columns, ngens, alpha1s, settled)
