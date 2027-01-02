"""Read an SAO file that holds many soundings (a day file).

1. `mode="auto"` reads all soundings of the file.
2. `mode="single"` with `record_index` reads one of them; -1 is the last.

The day file is made by putting the SAO files of Boulder on 8 April 2024 one after the
other. `boulder.py` downloads them from NOAA.

Outputs:
    docs/examples/figures/stack_sao_multi_ne.png
    docs/examples/figures/stack_sao_multi_F2.png
    docs/examples/figures/stack_sao_multi_indexed.png
"""

import datetime as dt
from pathlib import Path

import boulder
import matplotlib.dates as mdates
import pandas as pd

from pynasonde.digisonde.digi_plots import SaoSummaryPlots
from pynasonde.digisonde.parsers.sao import SaoExtractor

FIGURES = Path("docs/examples/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
TITLE = "Boulder, 8 April 2024"
SOUNDING = 224  # of 288, near the maximum of the eclipse

files = boulder.download("SAO")
folder = Path(files[0]).parent.parent / "day_file"
folder.mkdir(exist_ok=True)
(folder / "BC840_20240408(099).SAO").write_text(
    "".join(Path(f).read_text().rstrip("\n") + "\n" for f in files)
)


def load(**kwargs) -> pd.DataFrame:
    """Read the day file."""
    return SaoExtractor.load_SAO_files(folders=[str(folder)], n_procs=1, **kwargs)


def finish(plot: SaoSummaryPlots, name: str) -> None:
    """Show the whole day and save the figure."""
    plot.axes.set_xlim([boulder.DAY, boulder.DAY + dt.timedelta(days=1)])
    plot.axes.xaxis.set_major_locator(mdates.HourLocator(interval=4))
    plot.save(str(FIGURES / name))
    plot.close()


profiles = load(func_name="height_profile", mode="auto")
profiles["ed"] = profiles["ed"] / 1e6  # 10^6 per cm^3
plot = SaoSummaryPlots(figsize=(7, 2.8), fig_title=TITLE)
plot.add_TS(
    profiles,
    zparam="ed",
    prange=[0, 1.5],
    zparam_lim=10,
    ylim=[80, 500],
    cbar_label=r"Electron density ($10^6$ cm$^{-3}$)",
    plot_type="scatter",
    scatter_ms=8,
)
finish(plot, "stack_sao_multi_ne.png")

look = dict(
    left_yparams=["foF2"],
    right_yparams=["hmF2"],
    left_ylim=[1, 15],
    right_ylim=[100, 450],
)
plot = SaoSummaryPlots(figsize=(7, 2.8), fig_title=TITLE)
plot.plot_TS(load(func_name="scaled", mode="auto"), **look)
finish(plot, "stack_sao_multi_F2.png")

two = [load(func_name="scaled", mode="single", record_index=n) for n in (SOUNDING, -1)]
plot = SaoSummaryPlots(figsize=(7, 2.8), fig_title=f"{TITLE}: two soundings")
plot.plot_TS(pd.concat(two, ignore_index=True), ms=5, **look)
finish(plot, "stack_sao_multi_indexed.png")
