"""The plots share one style and leave the Matplotlib settings alone (made-up data)."""

from __future__ import annotations

import datetime as dt

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from pynasonde import plot_style as ps
from pynasonde.digisonde.digi_plots import (
    COLOR_MAPS,
    CadiIonogram,
    SaoSummaryPlots,
    SkySummaryPlots,
)
from pynasonde.digisonde.digi_utils import setsize

HOURS = np.arange(0, 24, 0.5)
TIMES = [dt.datetime(2024, 4, 9) + dt.timedelta(hours=h) for h in HOURS]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def day() -> pd.DataFrame:
    wave = np.sin((HOURS - 8) / 24 * 2 * np.pi)
    return pd.DataFrame(
        dict(
            datetime=TIMES,
            foF2=6 + 3 * wave,
            foE=3.0,
            foEs=4.0,
            hmF2=280 - 40 * wave,
            MUFD=20.0,
        )
    )


def profiles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            dict(datetime=t, th=h, pf=f * np.exp(-(((h - 280) / 90) ** 2)))
            for t, f in zip(TIMES, day().foF2)
            for h in np.arange(90.0, 500.0, 10.0)
        ]
    )


def test_plots_leave_the_settings_of_matplotlib_alone():
    before = dict(plt.rcParams)
    plot = SaoSummaryPlots("Station", ncols=2, font_size=13)
    plot.plot_TS(day(), left_yparams=["foF2"], right_yparams=["hmF2"])
    plot.add_TS(profiles())
    assert dict(plt.rcParams) == before


def test_font_size_of_one_figure_does_not_reach_the_next():
    big = SaoSummaryPlots(font_size=20)
    big.plot_TS(day(), left_yparams=["foF2"], right_yparams=["hmF2"])
    plot = SaoSummaryPlots()
    ax, _ = plot.plot_TS(day(), left_yparams=["foF2"], right_yparams=[])
    plot.fig.canvas.draw()  # outside the style, as when a user saves the figure
    assert {t.get_fontsize() for t in ax.get_yticklabels()} == {ps.FONT_SIZE}
    assert ax.yaxis.label.get_fontsize() == ps.FONT_SIZE


def test_axes_are_open_and_the_title_is_left():
    plot = SaoSummaryPlots("Station")
    ax, right = plot.plot_TS(day(), left_yparams=["foF2"], right_yparams=["hmF2"])
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert right.spines["right"].get_visible()  # it has the height axis
    assert ax.get_title(loc="left") == "Station"


def test_time_series_have_the_colors_of_their_layers():
    plot = SaoSummaryPlots()
    ax, right = plot.plot_TS(
        day(), left_yparams=["foF2", "foE", "foEs", "MUFD"], right_yparams=["hmF2"]
    )
    color = {x.get_label(): to_hex(x.get_color()) for x in ax.lines + right.lines}
    assert color["foF2"] == color["hmF2"] == ps.LAYER_COLORS["F2"]
    assert color["foE"] == color["foEs"] == ps.LAYER_COLORS["E"]
    assert color["MUFD"] == ps.OTHER_COLOR
    face = {x.get_label(): x.get_markerfacecolor() for x in ax.lines}
    assert face["foEs"] == "white" and face["foE"] != "white"  # told apart


def test_time_series_with_a_color_map_are_repeatable_and_complete():
    def colors():
        plot = SaoSummaryPlots()
        ax, right = plot.plot_TS(
            day(),
            left_yparams=["foF2"],
            right_yparams=["hmF2", "foE"],
            color_map=COLOR_MAPS.RedBlackBlue,
        )
        assert len(right.lines) == 2  # also with more series right than left
        return [x.get_color() for x in ax.lines + right.lines]

    assert colors() == colors()


def test_isodensity_contours_lie_in_the_time_range():
    plot = SaoSummaryPlots()
    plot.add_isodensity_contours(profiles())
    ax = plot.axes
    lines = ax.collections[1]
    x = np.concatenate([p.vertices[:, 0] for p in lines.get_paths()])
    first, last = mdates.date2num([TIMES[0], TIMES[-1]])
    assert x.size and first - 1e-9 <= x.min() and x.max() <= last + 1e-9
    assert ax.texts  # the lines have labels
    assert all(first <= t.get_position()[0] <= last for t in ax.texts)


def test_text_on_a_color_map_is_readable():
    assert ps.text_color_on("inferno") == "white"
    assert ps.text_color_on(ps.SEQUENTIAL) == "black"
    block = pd.DataFrame(
        [
            dict(block_idx=0, doppler_bin=b, height_km=h, amplitude=b + h)
            for b in range(-4, 4)
            for h in (100.0, 200.0, 300.0)
        ]
    )
    for cmap, color in (("inferno", "white"), (ps.SEQUENTIAL, "black")):
        plot = SkySummaryPlots(subplot_kw=None)
        plot.plot_doppler_waterfall(block, cmap=cmap, text="note")
        assert plot.axes.texts[0].get_color() == color


def test_modes_have_their_colors():
    echoes = pd.DataFrame(
        dict(frequency_mhz=[3.0, 4.0], height_km=[200.0, 220.0], mode=["O", "X"])
    )
    _, handles = CadiIonogram().add_mode_ionogram(echoes)
    drawn = [to_hex(h.get_facecolor()[0]) for h in handles]
    assert drawn == [ps.MODE_COLORS["O"], ps.MODE_COLORS["X"]]


@pytest.mark.parametrize(
    "name, layer",
    [("foF2p", "F2"), ("hmF1", "F1"), ("foEs", "E"), ("MUFD", None), ("TEC", None)],
)
def test_layer_color(name, layer):
    assert ps.layer_color(name) == (ps.LAYER_COLORS[layer] if layer else None)


def test_setsize_gives_own_figures_the_style():
    with plt.rc_context():
        setsize(12)
        assert plt.rcParams["font.size"] == 12
        assert not plt.rcParams["axes.spines.top"]
