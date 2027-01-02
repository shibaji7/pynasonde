"""The 8 April 2024 eclipse at Boulder: from raw ionograms to layer values.

Downloads the raw ionograms of the day from NOAA, scales foE, foF1, foF2, hmE, hmF1 and
hmF2 with OpenCV, a Viterbi search and physics, and compares them with the values that
ARTIST scaled at the station.

    pip install "pynasonde[digisonde-scaler]"
    python examples/digisonde/boulder_eclipse_2024.py

Outputs:
    tmp/boulder_eclipse_2024.csv
    docs/examples/figures/boulder_eclipse_day.png
    docs/examples/figures/boulder_eclipse_steps.png
"""

from pathlib import Path

import boulder
import matplotlib

matplotlib.use("Agg")
import pandas as pd
from loguru import logger

from pynasonde.digisonde.digi_plots import plot_day_comparison, plot_ionogram_steps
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


def main() -> None:
    """Scale the day, save the table and draw both figures."""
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
        ax.axvspan(
            boulder.ECLIPSE_START, boulder.ECLIPSE_END, color="0.93", lw=0, zorder=0
        )
        ax.axvline(boulder.ECLIPSE_MAX, color="0.6", lw=0.8, ls="--", zorder=0)
    fig.savefig(FIGURES / "boulder_eclipse_day.png", dpi=170)

    gyro, _ = gyro_and_dip(boulder.LAT, boulder.LON, 2024.3)
    show = {"Before": 16.9, "Maximum": 18.65, "After": 21.4}
    echoes = [
        read_echo_grid(boulder.download("MMM", h, h + 0.09)[0]) for h in show.values()
    ]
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


if __name__ == "__main__":
    main()
