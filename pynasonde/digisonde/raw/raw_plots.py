"""Plotting helpers for DPS4D raw IQ recordings.

This module provides figure classes that visualise the output of the raw
IQ processing pipeline in :mod:`pynasonde.digisonde.raw.raw_parse`.

Classes:
    RawPlots: Base figure/axes manager for stack plots derived from ``.bin``
        recordings. Provides axis formatting, title handling, and ``save`` /
        ``close`` helpers mirroring those in
        :class:`pynasonde.digisonde.digi_plots.DigiPlots`.
    AFRLPlots: Subclass of :class:`RawPlots` with additional methods tailored
        to AFRL/VIPIR-style ionogram presentations.

Typical usage::

    from pynasonde.digisonde.raw.raw_plots import RawPlots
    rp = RawPlots(nrows=2, ncols=1, figsize=(6, 6))
    ax = rp.axes[0]
    # … populate ax …
    rp.save("ionogram_raw.png")
    rp.close()
"""

import datetime as dt
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap

DATE_FORMAT: str = r"$%H^{%M}$"

from pynasonde import plot_style as ps


class RawPlots(object):
    """
    A class to plot a summary stack plots using the data obtained from .bin
    """

    def __init__(
        self,
        fig_title: str = "",
        nrows: int = 1,
        ncols: int = 1,
        font_size: float = ps.FONT_SIZE,
        figsize: tuple = (3, 3),
        date: dt.datetime = None,
        date_lims: List[dt.datetime] = [],
        subplot_kw: dict = None,
        draw_local_time: bool = False,
    ):
        """Create a raw-IQ plotting canvas.

        Args:
            fig_title: Text drawn above the first subplot.
            nrows: Number of subplot rows.
            ncols: Number of subplot columns.
            font_size: Base font size for labels and ticks.
            figsize: Per-subplot figure size in inches.
            date: Optional reference date.
            date_lims: Optional datetime axis limits.
            subplot_kw: Optional subplot keyword arguments.
            draw_local_time: If True, prefer local-time columns when available.
        """
        self.fig_title = fig_title
        self.nrows = nrows
        self.ncols = ncols
        self.date = date
        self.font_size = font_size
        self.figsize = figsize
        self.date_lims = date_lims
        self.subplot_kw = subplot_kw
        self.n_sub_plots = 0
        self.draw_local_time = draw_local_time
        with ps.plot_style(font_size):
            self.fig, self.axes = plt.subplots(
                figsize=(figsize[0] * nrows, figsize[1] * ncols),
                dpi=300,
                nrows=nrows,
                ncols=ncols,
                subplot_kw=self.subplot_kw,
            )  # Size for website
        if type(self.axes) == list or type(self.axes) == np.ndarray:
            self.axes = self.axes.ravel()
        return

    @ps.styled
    def get_axes(self, del_ticks=True):
        """Return the next plotting axes and optionally remove ticks.

        Args:
            del_ticks: Remove the ticks.
        """
        ax = (
            self.axes[self.n_sub_plots]
            if type(self.axes) == np.ndarray or type(self.axes) == list
            else self.axes
        )
        if del_ticks:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.tick_params(labelsize=self.font_size)
        if self.n_sub_plots == 0:
            ax.set_title(self.fig_title, loc="left")
        self.n_sub_plots += 1
        return ax

    def save(self, filepath):
        """Save the current figure to ``filepath``.

        Args:
            filepath: File to write.
        """
        self.fig.savefig(filepath, bbox_inches="tight")
        return

    def close(self) -> None:
        """Close the Matplotlib figure."""
        self.fig.clf()
        plt.close()
        return

    def add_colorbar(
        self,
        im,
        fig,
        ax,
        label: str = "",
        mpos: List[float] = [0.025, 0.0125, 0.015, 0.5],
    ):
        """
        Add a colorbar to the right of an axis.

        Args:
            im: Plot that the color bar explains.
            fig: Figure of the plot.
            ax: Axes of the plot.
            label: Label of the color bar.
            mpos: Gap to the right of the axes, gap above their bottom, width, and
                height as a fraction of theirs.
        """
        pos = ax.get_position()
        cpos = [
            pos.x1 + mpos[0],
            pos.y0 + mpos[1],
            mpos[2],
            pos.height * mpos[3],
        ]  # this list defines (left, bottom, width, height
        cax = fig.add_axes(cpos)
        cb = fig.colorbar(im, ax=ax, cax=cax)
        cb.set_label(label)
        cb.outline.set_visible(False)
        return

    @ps.styled
    def add_pcolor(
        self,
        ax,
        X: np.array,
        Y: np.array,
        zz: np.array,
        add_cbar: bool = True,
        label: str = "",
        cmap: str | LinearSegmentedColormap = ps.SEQUENTIAL,
        prange: List[float] = [1, 15],
        ylabel: str = "",
        xlabel: str = "",
        ylim: List = [],
        xlim: List = [],
        cbar_label: str = "",
    ):
        """Add a pseudocolor mesh to an axes.

        Args:
            ax: Target Matplotlib axes.
            X: X-coordinate grid.
            Y: Y-coordinate grid.
            zz: Z values to plot.
            add_cbar: If True, add a colorbar.
            label: Reserved label parameter.
            cmap: Matplotlib colormap name.
            prange: Reserved plotting range.
            ylabel: Reserved y-axis label.
            xlabel: Reserved x-axis label.
            ylim: Reserved y-axis limits.
            xlim: Reserved x-axis limits.
            cbar_label: Colorbar label.
        """
        im = ax.pcolormesh(
            X,
            Y,
            zz.T,
            lw=0.01,
            edgecolors="None",
            cmap=cmap,
            # vmax=prange[1],
            # vmin=prange[0],
            zorder=3,
        )
        if add_cbar:
            self.add_colorbar(im, self.fig, ax, label=cbar_label)
        return


class AFRLPlots(RawPlots):
    """Raw IQ plotting helpers for AFRL/VIPIR-style displays."""

    def __init__(
        self,
        fig_title: str = "",
        nrows: int = 1,
        ncols: int = 1,
        font_size: float = ps.FONT_SIZE,
        figsize: tuple = (3, 3),
        date: dt.datetime = None,
        date_lims: List[dt.datetime] = [],
        subplot_kw: dict = None,
        draw_local_time: bool = False,
    ):
        """Create an AFRL raw-IQ plotting canvas.

        Args:
            fig_title: Text above the first subplot.
            nrows: Number of subplot rows.
            ncols: Number of subplot columns.
            font_size: Font size of labels and ticks in points.
            figsize: Size of one subplot (width, height) in inches.
            date: Date of the data.
            date_lims: Limits of the time axis.
            subplot_kw: Options for the subplots of Matplotlib.
            draw_local_time: Time axis in local time instead of UT.
        """
        super().__init__(
            fig_title,
            nrows,
            ncols,
            font_size,
            figsize,
            date,
            date_lims,
            subplot_kw,
            draw_local_time,
        )
        return

    @ps.styled
    def draw_psd(
        self,
        f: np.array,
        psd: np.array,
        color: str = ps.LAYER_COLORS["F2"],
        ylabel: str = "Power spectral density",
        xlabel: str = "Frequency (MHz)",
        ylim: List = [],
        xlim: List = [],
        ls: str = "-",
        lw: float = 0.6,
        alpha: float = 0.7,
        title: str = None,
        ax=None,
    ):
        """Draw a power spectral density line plot.

        Args:
            f: Frequencies.
            psd: Power spectral density.
            color: Color of the line.
            ylabel: Label of the y axis.
            xlabel: Label of the x axis.
            ylim: Limits of the y axis. Default: the range of the data.
            xlim: Limits of the x axis. Default: the range of the data.
            ls: Line style.
            lw: Line width.
            alpha: Opacity, 0 to 1.
            title: Title at the right.
            ax: Axes to draw in. Default: the next free ones.
        """
        ax = ax if ax else self.get_axes(del_ticks=False)
        xlim = xlim if len(xlim) == 2 else [f.min(), f.max()]
        ylim = ylim if len(ylim) == 2 else [psd.min(), psd.max()]
        ax.set_xlim(xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(ylim)
        if title:
            ax.set_title(title, loc="right")
        ax.plot(
            f,
            psd,
            ls=ls,
            color=color,
            lw=lw,
            alpha=alpha,
        )
        ax.set_yscale("log")
        return

    @ps.styled
    def draw_psd_scan(
        self,
        f: np.array,
        t_spec: np.array,
        psd: np.array,
        color: str = "r",
        ylabel: str = "Time (µs)",
        xlabel: str = "Frequency (MHz)",
        ylim: List = [],
        xlim: List = [],
        alpha: float = 0.7,
        title: str = None,
        ax=None,
    ):
        """Draw a PSD time-frequency scan as a pseudocolor mesh.

        Args:
            f: Frequencies, along the x axis.
            t_spec: Times, along the y axis.
            psd: Power spectral density.
            color: Not used.
            ylabel: Label of the y axis.
            xlabel: Label of the x axis.
            ylim: Limits of the y axis. Default: the range of the data.
            xlim: Limits of the x axis. Default: the range of the data.
            alpha: Not used.
            title: Title at the right.
            ax: Axes to draw in. Default: the next free ones.
        """
        ax = ax if ax else self.get_axes(del_ticks=False)
        xlim = xlim if len(xlim) == 2 else [f.min(), f.max()]
        ylim = ylim if len(ylim) == 2 else [t_spec.min(), t_spec.max()]
        ax.set_xlim(xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(ylim)
        if title:
            ax.set_title(title, loc="right")
        # self.add_pcolor(
        #     ax,
        #     f,
        #     t_spec,
        #     psd,
        # )
        im = ax.pcolormesh(
            f,
            t_spec,
            psd.T,
            lw=0.01,
            edgecolors="None",
            cmap=ps.SEQUENTIAL,
            # vmax=prange[1],
            # vmin=prange[0],
            zorder=3,
        )
        # if add_cbar:
        self.add_colorbar(im, self.fig, ax, label="")
        logger.debug(f"t_spec range: {t_spec.min()} – {t_spec.max()}")
        return
