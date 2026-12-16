from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.ticker import MaxNLocator

__all__ = [
    "BIFURCATION_STYLE",
    "CIRCUIT_STYLE",
    "REFERENCE_STYLE",
    "REGIME_LINE_STYLE",
    "SIM_STYLE",
    "UNIT_TICKS",
    "draw_bifurcation",
    "format_generation_axes",
    "format_unit_axes",
    "label_panel",
    "mark_regimes",
    "ramp_colors",
]


# Line styles
SIM_STYLE: dict[str, Any] = {"linestyle": "--"}
CIRCUIT_STYLE: dict[str, Any] = {"linestyle": "-"}
REFERENCE_STYLE: dict[str, Any] = {
    "color": "black",
    "linewidth": 0.6,
}
BIFURCATION_STYLE: dict[str, Any] = {
    "linestyle": "none",
    "marker": ".",
    "markersize": 0.5,
    "markeredgewidth": 0,
    "color": "black",
    "alpha": 0.2,
    "rasterized": True,
}
REGIME_LINE_STYLE: dict[str, Any] = {"linewidth": 1.0}

# Ticks for axes running 0 to 1
UNIT_TICKS = (0.0, 0.5, 1.0)


def _set_ylabel(ax: Axes, ylabel: str | None) -> None:
    """Label the y axis, or hide its tick labels for panels that aren't leftmost."""
    if ylabel is None:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel(ylabel)


def format_unit_axes(ax: Axes, *, xlabel: str, ylabel: str | None = None) -> None:
    """Axes from 0 to 1 (cobweb panels)."""
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=UNIT_TICKS, yticks=UNIT_TICKS)
    ax.set_xlabel(xlabel)
    _set_ylabel(ax, ylabel)


def format_generation_axes(ax: Axes, ngens: int, *, ylabel: str | None = None) -> None:
    """Generation 1 to `ngens` on x, populations 0 to 1 on y."""
    ax.set(xlim=(0.5, ngens + 0.5), ylim=(0, 1), yticks=UNIT_TICKS)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Generation")
    _set_ylabel(ax, ylabel)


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
        fontsize=9,
    )


def ramp_colors(
    labels: Sequence[str], cmap: str = "plasma", stop: float = 0.65
) -> dict[str, str]:
    """Colours for ordered categories, from dark to light along `cmap`."""
    colors = plt.get_cmap(cmap)(np.linspace(0, stop, len(labels)))
    return {label: to_hex(color) for label, color in zip(labels, colors, strict=True)}


def draw_bifurcation(
    ax: Axes, alpha1s: np.typing.ArrayLike, settled: np.typing.ArrayLike, **style: Any
) -> None:
    """Plot settled populations against alpha1 as small, semi-transparent dots.

    `settled` has shape (n_plotted, len(alpha1s)). `style` overrides BIFURCATION_STYLE.
    """
    settled = np.asarray(settled)
    alpha1s = np.broadcast_to(np.asarray(alpha1s), settled.shape)
    ax.plot(alpha1s.ravel(), settled.ravel(), **(BIFURCATION_STYLE | style))


def mark_regimes(
    ax: Axes,
    positions: Mapping[str, float],
    colors: Mapping[str, str] | None = None,
    **style: Any,
) -> None:
    """Draw a vertical line at each position, labelled directly just above the axes."""
    for label, x in positions.items():
        color = colors[label] if colors is not None else "black"
        ax.axvline(x, color=color, **(REGIME_LINE_STYLE | style))
        ax.annotate(
            label,
            xy=(x, 1),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
