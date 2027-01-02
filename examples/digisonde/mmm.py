"""Read a Digisonde MMM (ModMax) file and draw its ionogram.

The file is the sounding of Boulder nearest to the maximum of the 8 April 2024 eclipse,
downloaded from NOAA by `boulder.py`. Set `MMM_FILE` to read your own.

Each height bin holds one amplitude and a status with the polarization (O or X) and the
Doppler channel. Noise differs from frequency to frequency, so only echoes well above the
usual amplitude of their frequency are shown.

Outputs:
    docs/examples/figures/mmm_ionogram.png
    docs/examples/figures/mmm_ionogram_OX.png
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pynasonde.digisonde.parsers.mmm import ModMaxExtractor
from pynasonde.plot_style import DPI, SEQUENTIAL, open_frame, plot_style

FIGURES = Path("docs/examples/figures")
ABOVE_NOISE_DB = 12  # show echoes this much stronger than usual at their frequency

file = os.environ.get("MMM_FILE")
name = "Own file"
if not file:
    import boulder

    name = "Boulder"
    file = boulder.download(
        "MMM", boulder.ECLIPSE_MAX - 0.05, boulder.ECLIPSE_MAX + 0.1
    )[0]

mmm = ModMaxExtractor(file, extract_time_from_name=True, extract_stn_from_name=True)
mmm.extract()
df = mmm.to_pandas()
usual = df.groupby("frequency_mhz")["amplitude_dB"].transform("median")
df["above_dB"] = df["amplitude_dB"] - usual
df = df[df["above_dB"] >= ABOVE_NOISE_DB]
title = f"{name}, {mmm.date:%Y-%m-%d %H:%M} UT"
mhz = np.sort(df["frequency_mhz"].unique())
km = np.sort(df["range_km"].unique())


def draw(ax: plt.Axes, echoes, title: str):
    """Draw the strongest echo at each frequency and height."""
    grid = echoes.pivot_table(
        index="range_km", columns="frequency_mhz", values="above_dB", aggfunc="max"
    ).reindex(index=km, columns=mhz)
    image = ax.pcolormesh(
        mhz, km, grid, cmap=SEQUENTIAL, vmin=0, vmax=40, shading="nearest"
    )
    ax.set(xlim=(1, 14), ylim=(80, 650), xlabel="Frequency (MHz)")
    ax.set_title(title, loc="left")
    open_frame(ax)
    return image


FIGURES.mkdir(parents=True, exist_ok=True)
with plot_style():
    fig, ax = plt.subplots(figsize=(5, 3.2), constrained_layout=True)
    image = draw(ax, df, title)
    ax.set_ylabel("Virtual height (km)")
    fig.colorbar(image, ax=ax, label="Above noise (dB)")
    fig.savefig(FIGURES / "mmm_ionogram.png", dpi=DPI)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, 2, figsize=(7.6, 3.2), sharey=True, constrained_layout=True
    )
    for ax, mode in zip(axes, "OX"):
        image = draw(ax, df[df["polarization"] == mode], f"{mode} mode, {title}")
    axes[0].set_ylabel("Virtual height (km)")
    fig.colorbar(image, ax=axes, label="Above noise (dB)")
    fig.savefig(FIGURES / "mmm_ionogram_OX.png", dpi=DPI)
    plt.close(fig)
