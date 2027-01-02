"""Draw one sky map, and four sky maps side by side.

1. `SkyExtractor` reads a `.SKY` file, and `to_pandas()` gives a table of its echoes.
2. `SkySummaryPlots.plot_skymap` draws them, colored by their Doppler shift.

The files are made up by `made_up_files.py`. For your own set `SKY_GLOB`, for example
`SKY_GLOB="/path/to/day/*.SKY"`.

Outputs:
    docs/examples/figures/single_skymap.png
    docs/examples/figures/panel_skymaps.png
"""

import datetime as dt
import glob
import os
from pathlib import Path

from pynasonde.digisonde.digi_plots import SkySummaryPlots
from pynasonde.digisonde.parsers.sky import SkyExtractor

FIGURES = Path("docs/examples/figures")
FIGURES.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(os.environ.get("SKY_GLOB", "")))
name = "Own files" if files else "Made-up echoes"
if not files:
    from made_up_files import DAY, write_sky

    start = DAY + dt.timedelta(hours=16)
    files = [
        str(write_sky(time=start + dt.timedelta(minutes=12 * n))) for n in range(4)
    ]
files = files[:4]


def read(file: str) -> SkyExtractor:
    """Read one file."""
    sky = SkyExtractor(file, extract_time_from_name=True, extract_stn_from_name=True)
    sky.extract()
    return sky


look = dict(
    zparam="spect_dop_freq", clim=[-0.25, 0.25], rlim=3, ms=6, txt_loc=(-0.08, 1.0)
)

sky = read(files[0])
plot = SkySummaryPlots(figsize=(3.4, 3.2))
plot.plot_skymap(sky.to_pandas(), text=f"{sky.date:%H:%M} UT", **look)
plot.save(str(FIGURES / "single_skymap.png"))
plot.close()

plot = SkySummaryPlots(fig_title=name, nrows=2, ncols=2, figsize=(3, 2.9))
for n, file in enumerate(files):
    sky = read(file)
    plot.plot_skymap(
        sky.to_pandas(),
        text=f"{sky.date:%H:%M} UT",
        cbar=n == len(files) - 1,
        **look,
    )
plot.save(str(FIGURES / "panel_skymaps.png"))
plot.close()
