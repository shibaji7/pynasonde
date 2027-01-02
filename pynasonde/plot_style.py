"""One plotting style for all figures: colors, sizes and axes in one place.

:func:`plot_style` changes the Matplotlib settings only inside its ``with`` block.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

import matplotlib.pyplot as plt
from matplotlib.axis import Axis
from matplotlib.ticker import MaxNLocator

LAYER_COLORS = {"F2": "#2a78d6", "F1": "#1baf7a", "E": "#eda100"}
OTHER_COLOR = "#52514e"  # values of another source, and text-like marks
ECHO_COLOR = "#c9c8c2"  # raw echoes behind a trace
GRID_COLOR = "#e6e5e0"
IMAGE_CMAP = "Blues"

WIDTH_IN = 7.6  # readable on A4 at 100 %
DPI = 170
FONT_SIZE = 8.0
TITLE_SIZE = 8.5
LINE_WIDTH, OTHER_LINE_WIDTH = 1.3, 1.0
MARKER_SIZE = 4.0

OWN_MARKER = dict(marker="o", ls="", ms=MARKER_SIZE, mec="white", mew=0.4, zorder=2)
OTHER_MARKER = dict(
    marker="x", ls="", ms=MARKER_SIZE, mew=1, color=OTHER_COLOR, zorder=3
)


def plot_style(font_size: float = FONT_SIZE) -> AbstractContextManager:
    """Return a context in which figures get the style.

    Args:
        font_size: Base font size in points.

    Returns:
        A ``matplotlib.pyplot.rc_context``; the settings before it come back after it.
    """
    return plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.titlesize": font_size * TITLE_SIZE / FONT_SIZE,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "legend.fontsize": font_size,
            "mathtext.default": "regular",
            "savefig.dpi": DPI,
        }
    )


def open_frame(ax: plt.Axes) -> None:
    """Take away the top and the right frame of an axis.

    Args:
        ax: The axis.
    """
    ax.spines[["top", "right"]].set_visible(False)


def horizontal_grid(ax: plt.Axes) -> None:
    """Draw light horizontal grid lines behind the data.

    Args:
        ax: The axis.
    """
    ax.grid(axis="y", color=GRID_COLOR, lw=0.6)
    ax.set_axisbelow(True)


def even_ticks(*axes: Axis, most: int = 7) -> None:
    """Put ticks at steps of 1, 2 or 5 times a power of ten.

    Unlike the usual ticks they do not depend on the settings when a figure is saved.

    Args:
        *axes: ``ax.xaxis`` or ``ax.yaxis`` of linear axes.
        most: Largest number of steps.
    """
    for axis in axes:
        axis.set_major_locator(MaxNLocator(nbins=most, steps=[1, 2, 5, 10]))


def legend_above(fig: plt.Figure, handles: list, labels: list[str]) -> None:
    """Put one legend for the whole figure above all panels, and tighten the layout.

    Args:
        fig: The figure.
        handles: Legend handles.
        labels: Their texts.
    """
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.24 / fig.get_figheight()))
