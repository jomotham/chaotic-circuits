import shutil
import subprocess
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text

STYLE_DIR = Path(__file__).parent
LATEX_COMMANDS = ("latex", "dvipng", "kpsewhich")
LATEX_PACKAGES = ("amsmath.sty", "newtxtext.sty", "newtxmath.sty")

# Print widths (in)
SINGLE, DOUBLE = 3.375, 7.0


def latex_available() -> bool:
    """Whether matplotlib can render text with LaTeX and the newtx (Times) fonts."""
    if not all(shutil.which(command) for command in LATEX_COMMANDS):
        return False
    found = subprocess.run(
        ["kpsewhich", *LATEX_PACKAGES], capture_output=True, text=True, check=False
    ).stdout.split()
    return len(found) == len(LATEX_PACKAGES)


def use_ajp_style(*, usetex: bool = True) -> bool:
    """Apply the AJP figure style and return whether LaTeX text rendering is on.

    Defaults to trying to use LaTeX.
    """
    if usetex:
        usetex = latex_available()
        if not usetex:
            warnings.warn(
                "LaTeX with the newtx fonts was not found. Rendering text with "
                "matplotlib's Times-like fonts instead.",
                stacklevel=2,
            )
    styles = [STYLE_DIR / "ajp.mplstyle"]
    if usetex:
        styles.append(STYLE_DIR / "ajp-latex.mplstyle")
    plt.style.use(styles)
    return usetex


def percent() -> str:
    """A percent sign that renders correctly with or without LaTeX."""
    return r"\%" if plt.rcParams["text.usetex"] else "%"


def check_min_fontsize(fig: Figure, minimum: float = 8) -> None:
    """Raise ValueError if any visible text in `fig` is smaller than `minimum` pt."""
    fig.canvas.draw()  # creates the tick labels
    too_small: list[tuple[str, float]] = [
        (text.get_text(), float(text.get_fontsize()))
        for text in fig.findobj(Text)
        if text.get_visible()
        and text.get_text()
        and float(text.get_fontsize()) < minimum
    ]
    if too_small:
        raise ValueError(f"Text smaller than {minimum} pt: {too_small}")
