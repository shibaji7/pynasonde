"""Scale a day of ionograms with OpenCV, a Viterbi search and physics.

Without settings the example makes its own ionograms, so that the true values are known.
For your own RSF or MMM files of one day set, for example:

    VISION_GLOB="/path/to/day/*.RSF" VISION_LAT=40 VISION_LON=0 \
    VISION_GYRO=1.2 VISION_DIP=60 python examples/digisonde/vision_scaler.py

Outputs:
    tmp/vision_scaled_example.csv
    docs/examples/figures/vision_steps.png   (made-up ionograms only, else tmp/)
    docs/examples/figures/vision_day.png     (made-up ionograms only, else tmp/)
"""

from __future__ import annotations

import datetime as dt
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from pynasonde.digisonde.digi_plots import plot_day_comparison, plot_ionogram_steps
from pynasonde.digisonde.scaler.vision import read_echo_grid, scale_day, trace_ionogram
from pynasonde.digisonde.scaler.vision.synthetic import make_ionogram

DATA_GLOB = os.environ.get("VISION_GLOB", "")
PLACE = dict(
    gyro_mhz=float(os.environ.get("VISION_GYRO", "1.3")),
    dip_deg=float(os.environ.get("VISION_DIP", "65")),
    lat_deg=float(os.environ.get("VISION_LAT", "40")),
    lon_deg=float(os.environ.get("VISION_LON", "0")),
)
OFFSET_KM = float(os.environ.get("VISION_OFFSET_KM", "0"))


def made_up_day() -> tuple[list, pd.DataFrame]:
    """Ionograms every 15 minutes, with different disturbances, and the true values."""
    rng = np.random.default_rng(7)
    kinds = [(), ("x",), ("far",), ("noise",), ("block",), ("rfi",)]
    echoes, truth = [], []
    for n, hour in enumerate(np.arange(7.0, 17.01, 0.25)):
        sun = np.sin(np.pi * (hour - 5) / 14)
        row = {
            "hour": hour,
            "foE": 1.6 + 1.8 * sun,
            "foF1": 3.6 + 1.3 * sun,
            "foF2": 5.5 + 3.5 * sun - 1.5 * np.exp(-(((hour - 12.5) / 0.8) ** 2)),
            "hmE": 108.0,
            "hmF1": 185.0,
            "hmF2": 290 - 35 * sun,
        }
        grid, _, _ = make_ionogram(
            rng,
            row["foE"],
            row["foF2"],
            row["hmF2"],
            row["foF1"],
            row["hmF1"],
            disturbances=kinds[n % len(kinds)],
            time=dt.datetime(2030, 6, 1) + dt.timedelta(hours=float(hour)),
        )
        echoes.append(grid)
        truth.append(row)
    return echoes, pd.DataFrame(truth)


def main() -> None:
    """Scale the day, save the table and draw both figures."""
    if DATA_GLOB:
        every = [read_echo_grid(f) for f in sorted(glob.glob(DATA_GLOB))]
        echoes, truth = [e for e in every if e is not None], None
        folder, title = Path("tmp"), "Station"
    else:
        echoes, truth = made_up_day()
        folder, title = Path("docs/examples/figures"), "Made-up ionograms"
    Path("tmp").mkdir(exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)

    day = scale_day(echoes, height_offset_km=OFFSET_KM, **PLACE)
    day.to_csv("tmp/vision_scaled_example.csv", index=False, float_format="%.3f")

    fig = plot_day_comparison(
        {title: day},
        None if truth is None else {title: truth},
        own_label="scaled",
        other_label="True value",
        hour_lim=(np.floor(day.hour.min()), np.ceil(day.hour.max())),
    )
    fig.savefig(folder / "vision_day.png", dpi=170)

    show = [echoes[i] for i in np.linspace(1, len(echoes) - 1, 3).astype(int)]
    traces = [trace_ionogram(e, gyro_mhz=PLACE["gyro_mhz"]) for e in show]
    values = []
    for e in show:
        row = day.iloc[(day.time - e.time).abs().argmin()]
        good = {"foE": row.good_E, "foF1": row.good_F1, "foF2": row.good_F2}
        values.append({name: row[name] for name, ok in good.items() if ok})
    titles = [f"{title}\n{e.time:%Y-%m-%d %H:%M} UT" for e in show]
    fig = plot_ionogram_steps(show, traces, titles, values)
    fig.savefig(folder / "vision_steps.png", dpi=170)


if __name__ == "__main__":
    main()
