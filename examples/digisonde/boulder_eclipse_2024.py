"""The 8 April 2024 eclipse at Boulder: from raw ionograms to layer values.

Downloads the raw ionograms of the day from NOAA, scales foE, foF1, foF2, hmE, hmF1 and
hmF2 with OpenCV, a Viterbi search and physics, and compares them with the values that
ARTIST scaled at the station.

    pip install "pynasonde[digisonde-scaler]" PyIRI
    python examples/digisonde/boulder_eclipse_2024.py

Outputs:
    tmp/boulder_eclipse_2024.csv
    docs/examples/figures/boulder_eclipse_overview.png  (home page of the docs)
    docs/examples/figures/boulder_eclipse_day.png
    docs/examples/figures/boulder_eclipse_steps.png
"""

from pathlib import Path

import boulder
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

from pynasonde import plot_style as ps
from pynasonde.digisonde.digi_plots import plot_day_comparison, plot_ionogram_steps
from pynasonde.digisonde.parsers.mmm import ModMaxExtractor
from pynasonde.digisonde.parsers.sao import SaoExtractor
from pynasonde.digisonde.scaler.vision import (
    gyro_and_dip,
    read_echo_grid,
    scale_day,
    trace_ionogram,
)

FIRST, LAST = 13.0, 24.0  # daylight (UT hours)
FIGURES = Path("docs/examples/figures")
LAYERS = ["foE", "foF1", "foF2", "hmE", "hmF1", "hmF2"]


def scale() -> pd.DataFrame:
    """Scale every raw ionogram of the day."""
    gyro, dip = gyro_and_dip(boulder.LAT, boulder.LON, 2024.3)
    return scale_day(
        boulder.download("MMM", FIRST, LAST),
        gyro_mhz=gyro,
        dip_deg=dip,
        lat_deg=boulder.LAT,
        lon_deg=boulder.LON,
        height_offset_km=boulder.HEIGHT_OFFSET_KM,
    )


def autoscaled() -> pd.DataFrame:
    """Values of ARTIST, every 15 minutes."""
    files = boulder.download("SAO", FIRST, LAST)[::3]
    rows = [SaoExtractor.extract_SAO(f, func_name="scaled") for f in files]
    table = pd.concat(rows, ignore_index=True)
    time = pd.to_datetime(table["datetime"])
    table["hour"] = time.dt.hour + time.dt.minute / 60
    table = table[["hour"] + [name for name in LAYERS if name in table]]
    return table.where(table < 999)  # 9999: no value


def shade_eclipse(ax: plt.Axes) -> None:
    """Shade the eclipse and mark its maximum."""
    ax.axvspan(boulder.ECLIPSE_START, boulder.ECLIPSE_END, color="0.93", lw=0, zorder=0)
    ax.axvline(boulder.ECLIPSE_MAX, color="0.6", lw=0.8, ls="--", zorder=0)


def plot_overview(file: str, trace, values: dict, day: pd.DataFrame) -> plt.Figure:
    """Draw one raw ionogram with its trace, and the critical frequencies of the day."""
    mmm = ModMaxExtractor(file, extract_time_from_name=True)
    mmm.extract()
    raw = mmm.to_pandas()
    usual = raw.groupby("frequency_mhz")["amplitude_dB"].transform("median")
    raw["above_dB"] = raw["amplitude_dB"] - usual
    echoes = raw[raw["above_dB"] >= 12].sort_values("above_dB")
    layers = {"foE": "E", "foF1": "F1", "foF2": "F2"}
    good = {"foE": "good_E", "foF1": "good_F1", "foF2": "good_F2"}
    with ps.plot_style():
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(ps.WIDTH_IN, 3.1), constrained_layout=True
        )
        left.scatter(
            echoes["frequency_mhz"],
            echoes["range_km"],
            c=echoes["above_dB"],
            s=2.5,
            marker="s",
            lw=0,
            cmap=ps.SEQUENTIAL,
            vmin=0,
            vmax=40,
            rasterized=True,
        )
        left.plot(trace.frequency_mhz, trace.height_km, color=ps.WARN_COLOR, lw=1.4)
        k = int(np.nanargmin(np.abs(trace.frequency_mhz - 7.0)))
        left.annotate(
            "Trace found",
            (trace.frequency_mhz[k], trace.height_km[k]),
            xytext=(-20, -20),
            textcoords="offset points",
            color=ps.WARN_COLOR,
        )
        left.text(10.1, 450, "X mode", color=ps.OTHER_COLOR, va="center")
        for name, value in values.items():
            color = ps.LAYER_COLORS[layers[name]]
            left.axvline(value, color=color, lw=1.2, ls="--", zorder=0)
            left.text(value, 655, name, color=color, ha="center", va="bottom")
        left.set(xlim=(1.5, 12), ylim=(80, 650))
        left.set(xlabel="Frequency (MHz)", ylabel="Virtual height (km)")
        left.set_title(f"One raw ionogram, {mmm.date:%H:%M} UT", loc="left", pad=16)
        for name, layer in layers.items():
            value = day[name].where(day[good[name]].astype(bool))
            color = ps.LAYER_COLORS[layer]
            right.plot(day["hour"], value, color=color, **ps.OWN_MARKER)
            last = value.last_valid_index()
            right.annotate(
                name,
                (LAST, value[last]),
                xytext=(4, 0),
                textcoords="offset points",
                color=color,
                va="center",
                annotation_clip=False,
            )
        shade_eclipse(right)
        right.text(boulder.ECLIPSE_MAX, 12.15, "Eclipse", ha="center", va="bottom")
        right.set(xlim=(FIRST, LAST), ylim=(0, 12), xticks=range(13, 25, 2))
        right.set(xlabel="UT (hours)", ylabel="Critical frequency (MHz)")
        right.set_title("The day, every 15 minutes", loc="left", pad=16)
        ps.horizontal_grid(right)
        for ax in (left, right):
            ps.open_frame(ax)
    return fig


def main() -> None:
    """Scale the day, save the table and draw the figures."""
    Path("tmp").mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    day = scale()
    day.to_csv("tmp/boulder_eclipse_2024.csv", index=False, float_format="%.3f")
    logger.info(f"Scaled {len(day)} quarter hours")

    title = "Boulder, 8 April 2024"
    fig = plot_day_comparison(
        {title: day},
        {title: autoscaled()},
        own_label="Pynasonde",
        other_label="ARTIST",
        hour_lim=(FIRST, LAST),
    )
    for ax in fig.axes:
        shade_eclipse(ax)
    fig.savefig(FIGURES / "boulder_eclipse_day.png", dpi=170)

    gyro, _ = gyro_and_dip(boulder.LAT, boulder.LON, 2024.3)
    show = {"Before": 16.9, "Maximum": 18.65, "After": 21.4}
    files = [boulder.download("MMM", h, h + 0.09)[0] for h in show.values()]
    echoes = [read_echo_grid(file) for file in files]
    traces = [
        trace_ionogram(e, gyro_mhz=gyro, height_offset_km=boulder.HEIGHT_OFFSET_KM)
        for e in echoes
    ]
    values = []
    for e in echoes:
        row = day.iloc[(day.time - e.time).abs().argmin()]
        good = {"foE": row.good_E, "foF1": row.good_F1, "foF2": row.good_F2}
        values.append({name: row[name] for name, ok in good.items() if ok})
    titles = [f"{name}\n{e.time:%H:%M} UT" for name, e in zip(show, echoes)]
    fig = plot_ionogram_steps(echoes, traces, titles, values)
    fig.savefig(FIGURES / "boulder_eclipse_steps.png", dpi=170)
    fig = plot_overview(files[1], traces[1], values[1], day)
    fig.savefig(FIGURES / "boulder_eclipse_overview.png", dpi=200)


if __name__ == "__main__":
    main()
