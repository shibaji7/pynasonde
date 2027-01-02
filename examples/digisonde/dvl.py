"""Draw the drift velocities of a day from DVL files.

1. `DvlExtractor.load_DVL_files` reads all `.DVL` files of a folder.
2. `SkySummaryPlots.plot_dvl_drift_velocities` draws the three components.
3. The height of the layer is added to the second panel.

The files are made up by `made_up_files.py`. Set `DVL_DIR` to use your own day.

Output:
    docs/examples/figures/stackplots_dvl.png
"""

import datetime as dt
import os
from pathlib import Path

import matplotlib.dates as mdates

from pynasonde.digisonde.digi_plots import SkySummaryPlots
from pynasonde.digisonde.parsers.dvl import DvlExtractor

FIGURES = Path("docs/examples/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
folder = os.environ.get("DVL_DIR")
if not folder:
    from made_up_files import write_day

    folder = str(Path(write_day("DVL")[0]).parent)

df = DvlExtractor.load_DVL_files([folder], n_procs=4)
start = df.datetime.min().normalize()
plot = SkySummaryPlots.plot_dvl_drift_velocities(df)
for ax in plot.axes:
    ax.set_xlim([start, start + dt.timedelta(days=1)])
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))

height = plot.axes[1].twinx()
height.plot(df.datetime, (df.Hb + df.Ht) / 2, "D", ms=2, color="0.4")
height.set(ylabel="Virtual height (km)", ylim=[200, 500])
plot.axes[2].set_ylim(-20, 20)
plot.save(str(FIGURES / "stackplots_dvl.png"))
plot.close()
