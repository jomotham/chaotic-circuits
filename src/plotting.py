from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

# Line styles
SIM_STYLE: Mapping[str, Any] = {"linestyle": "--"}
CIRCUIT_STYLE: Mapping[str, Any] = {"linestyle": "-"}
REFERENCE_STYLE: Mapping[str, Any] = {
    "color": "black",
    "linewidth": 0.6,
}
BIFURCATION_STYLE: Mapping[str, Any] = {
    "linestyle": "none",
    "marker": ".",
    "markersize": 0.5,
    "markeredgewidth": 0,
    "color": "black",
    "alpha": 0.2,
    "rasterized": True,
}
REGIME_LINE_STYLE: Mapping[str, Any] = {"linewidth": 1.0}

# Ticks for axes running 0 to 1
UNIT_TICKS = (0.0, 0.5, 1.0)


def ramp_colors(
    labels: Sequence[str], cmap: str = "plasma", stop: float = 0.65
) -> dict[str, str]:
    """Colours for ordered categories, from dark to light along `cmap`."""
    colors = plt.get_cmap(cmap)(np.linspace(0, stop, len(labels)))
    return {label: to_hex(color) for label, color in zip(labels, colors, strict=True)}


# --- Axes formatting ------------------------------------------------------------------


def _set_ylabel(ax: Axes, ylabel: str | None) -> None:
    """Label the y axis, or hide its tick labels for panels that aren't leftmost."""
    if ylabel is None:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel(ylabel)


def format_unit_axes(ax: Axes, *, xlabel: str, ylabel: str | None = None) -> None:
    """Axes from 0 to 1 (cobweb panels)."""
    ax.set(
        xlim=(0, 1), ylim=(0, 1), xticks=UNIT_TICKS, yticks=UNIT_TICKS, xlabel=xlabel
    )
    _set_ylabel(ax, ylabel)


def format_generation_axes(
    ax: Axes,
    ngens: int,
    *,
    ylabel: str | None = None,
    ylim: tuple[float, float] = (0, 1),
    yticks: Sequence[float] = UNIT_TICKS,
) -> None:
    """Generation 1 to `ngens` on x, populations on y (0 to 1 unless given)."""
    ax.set(xlim=(0.5, ngens + 0.5), ylim=ylim, yticks=yticks, xlabel="Generation")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=[1, 2, 5, 10]))
    _set_ylabel(ax, ylabel)


def format_parameter_axes(
    ax: Axes,
    xlim: tuple[float, float],
    *,
    xlabel: str,
    ylabel: str | None = None,
    ylim: tuple[float, float] = (0, 1),
    yticks: Sequence[float] = UNIT_TICKS,
) -> None:
    """A swept parameter on x, populations on y (0 to 1 unless given).

    For bifurcation panels.
    """
    ax.set(xlim=xlim, ylim=ylim, yticks=yticks, xlabel=xlabel)
    _set_ylabel(ax, ylabel)


# --- Drawing and annotation -----------------------------------------------------------


def draw_bifurcation(
    ax: Axes, params: ArrayLike, settled: ArrayLike, **style: Any
) -> None:
    """Plot settled populations against a swept parameter as small, faint dots.

    `settled` has shape (n_plotted, len(params)). `style` overrides BIFURCATION_STYLE.
    """
    settled = np.asarray(settled)
    params = np.broadcast_to(np.asarray(params), settled.shape)
    ax.plot(params.ravel(), settled.ravel(), **{**BIFURCATION_STYLE, **style})


def mark_regimes(
    ax: Axes,
    regimes: Iterable[tuple[str, float, str]],
    *,
    labeled: bool = True,
    **style: Any,
) -> None:
    """Draw a vertical line at each position, labelled directly just above the axes.

    With `labeled` False, only the lines are drawn (for panels below a labelled one).
    """
    for label, x, color in regimes:
        line_style: dict[str, Any] = {"color": color, **REGIME_LINE_STYLE, **style}
        ax.axvline(x, **line_style)
        if not labeled:
            continue
        ax.annotate(
            label,
            xy=(x, 1),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=plt.rcParams["xtick.labelsize"],
        )


def label_panel(ax: Axes, text: str, offset: tuple[float, float] = (-30, 4)) -> None:
    """Write a panel label such as "(a)" just above the top-left corner of `ax`."""
    ax.annotate(
        text,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=offset,
        textcoords="offset points",
        ha="left",
        va="bottom",
    )
