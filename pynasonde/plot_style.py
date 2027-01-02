"""One plotting style for all figures: colors, sizes and axes in one place.

:func:`plot_style` changes the Matplotlib settings only inside its ``with`` block.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

import matplotlib as mpl
from matplotlib.axis import Axis
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

LAYER_COLORS = {"F2": "#2a78d6", "F1": "#1baf7a", "E": "#eda100"}
OTHER_COLOR = "#52514e"  # values of another source, and text-like marks
ECHO_COLOR = "#c9c8c2"  # raw echoes behind a trace
GRID_COLOR = "#e6e5e0"
IMAGE_CMAP = "Blues"
WARN_COLOR = "#d6452a"  # limits, and what a filter takes out
MODE_COLORS = {
    "O": "#2a78d6",
    "X": WARN_COLOR,
    "ambiguous": "#a3a199",
    "unknown": OTHER_COLOR,
}
# Its light end still shows on white paper, unlike that of "Blues".
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "pynasonde_sequential", ["#c6ddf5", "#2a78d6", "#0f3a70"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "pynasonde_diverging", [WARN_COLOR, "#bdbbb4", "#2a78d6"]
)

WIDTH_IN = 7.6  # readable on A4 at 100 %
DPI = 170
FONT_SIZE = 8.0
TITLE_SIZE = 8.5
TIME_FORMAT = "%H:%M"
LINE_WIDTH, OTHER_LINE_WIDTH = 1.3, 1.0
MARKER_SIZE = 4.0

OWN_MARKER = dict(marker="o", ls="", ms=MARKER_SIZE, mec="white", mew=0.4, zorder=2)
OTHER_MARKER = dict(
    marker="x", ls="", ms=MARKER_SIZE, mew=1, color=OTHER_COLOR, zorder=3
)


def style_settings(font_size: float = FONT_SIZE) -> dict[str, object]:
    """Return the Matplotlib settings of the style.

    Args:
        font_size: Base font size in points.

    Returns:
        Values for ``matplotlib.rcParams``.
    """
    return {
        "font.family": "DejaVu Sans",
        "font.size": font_size,
        "axes.titlesize": font_size * TITLE_SIZE / FONT_SIZE,
        "axes.titlelocation": "left",
        "axes.labelsize": font_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "legend.edgecolor": "none",
        "mathtext.default": "regular",
    }


def plot_style(font_size: float = FONT_SIZE) -> AbstractContextManager:
    """Return a context in which figures get the style.

    Args:
        font_size: Base font size in points.

    Returns:
        A ``matplotlib.rc_context``; the settings before it come back after it.
    """
    return mpl.rc_context(style_settings(font_size))


def styled(method: Callable) -> Callable:
    """Make a method draw in the style.

    Args:
        method: A method. If its object has a ``font_size``, that is the base size.

    Returns:
        The method, which now leaves the Matplotlib settings as they were.
    """

    @functools.wraps(method)
    def draw(self, *args, **kwargs):
        with plot_style(getattr(self, "font_size", FONT_SIZE)):
            return method(self, *args, **kwargs)

    return draw


def layer_color(name: str) -> str | None:
    """Return the color of the layer that a parameter belongs to.

    Args:
        name: A name such as ``foF2``, ``hmF1`` or ``foEs``.

    Returns:
        The color, or None if the name holds no layer.
    """
    layer = re.search(r"(?:^|[a-z'`])(F2|F1|E)", name)
    return LAYER_COLORS[layer.group(1)] if layer else None


def text_color_on(cmap: str | Colormap) -> str:
    """Return a text color that is readable on the low end of a color map.

    Args:
        cmap: The color map or its name.

    Returns:
        White on a dark color, black on a light one.
    """
    if isinstance(cmap, str):
        cmap = mpl.colormaps[cmap]
    red, green, blue, _ = cmap(0.0)
    return "white" if 0.3 * red + 0.59 * green + 0.11 * blue < 0.5 else "black"


def light_legend(ax: Axes, **kwargs) -> None:
    """Add a legend for what an axis shows; nothing if it shows nothing with a name.

    Args:
        ax: The axis.
        **kwargs: Passed on to ``ax.legend``.
    """
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kwargs)


def open_frame(ax: Axes) -> None:
    """Take away the top and the right frame of an axis.

    Args:
        ax: The axis.
    """
    ax.spines[["top", "right"]].set_visible(False)


def horizontal_grid(ax: Axes) -> None:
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


def legend_above(fig: Figure, handles: list, labels: list[str]) -> None:
    """Put one legend for the whole figure above all panels, and tighten the layout.

    Args:
        fig: The figure.
        handles: Legend handles.
        labels: Their texts.
    """
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.24 / fig.get_figheight()))
