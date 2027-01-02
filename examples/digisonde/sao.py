"""Electron density and F2 layer of a day from SAO files.

The files are those of Boulder on 8 April 2024, downloaded from NOAA by `boulder.py`.
For your own files give their folder to `SaoExtractor.load_SAO_files`.

Outputs:
    docs/examples/figures/stack_sao_ne.png
    docs/examples/figures/stack_sao_F2.png
"""

import datetime as dt
from pathlib import Path

import boulder
import matplotlib.dates as mdates

from pynasonde.digisonde.digi_plots import SaoSummaryPlots
from pynasonde.digisonde.parsers.sao import SaoExtractor

FIGURES = Path("docs/examples/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
folder = str(Path(boulder.download("SAO")[0]).parent)
day = [boulder.DAY, boulder.DAY + dt.timedelta(days=1)]


def day_axis(plot: SaoSummaryPlots) -> None:
    """Show one day with a label every four hours."""
    plot.axes.set_xlim(day)
    plot.axes.xaxis.set_major_locator(mdates.HourLocator(interval=4))


# Height profiles
df = SaoExtractor.load_SAO_files(
    folders=[folder], func_name="height_profile", n_procs=4
)
df["ed"] = df["ed"] / 1e6  # 10^6 per cm^3
plot = SaoSummaryPlots(figsize=(7, 2.8), fig_title="Boulder, 8 April 2024")
plot.add_TS(
    df,
    zparam="ed",
    prange=[0, 1.5],
    zparam_lim=10,
    ylim=[80, 500],
    cbar_label=r"Electron density ($10^6$ cm$^{-3}$)",
    plot_type="scatter",
    scatter_ms=8,
)
day_axis(plot)
plot.save(str(FIGURES / "stack_sao_ne.png"))
plot.close()

# Scaled values
df = SaoExtractor.load_SAO_files(folders=[folder], func_name="scaled", n_procs=4)
plot = SaoSummaryPlots(figsize=(7, 2.8), fig_title="Boulder, 8 April 2024")
plot.plot_TS(
    df,
    left_yparams=["foF2"],
    right_yparams=["hmF2"],
    left_ylim=[1, 15],
    right_ylim=[100, 450],
)
day_axis(plot)
plot.save(str(FIGURES / "stack_sao_F2.png"))
plot.close()
