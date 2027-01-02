"""Isodensity contours of a day, and the Doppler spectra of a DFT file.

The SAO files are those of Boulder on 8 April 2024, downloaded from NOAA by `boulder.py`.
The DFT file is made up by `made_up_files.py`; set `DFT_FILE` to use your own.

Outputs:
    docs/examples/figures/sao_isodensity.png
    docs/examples/figures/dft_doppler_waterfall.png
    docs/examples/figures/dft_doppler_spectra.png
"""

import os
from pathlib import Path

import boulder
import pandas as pd

from pynasonde.digisonde.digi_plots import SaoSummaryPlots, SkySummaryPlots
from pynasonde.digisonde.parsers.dft import DftExtractor
from pynasonde.digisonde.parsers.sao import SaoExtractor

FIGURES = Path("docs/examples/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

# 1. Isodensity contours
folder = str(Path(boulder.download("SAO")[0]).parent)
df = SaoExtractor.load_SAO_files(
    folders=[folder], func_name="height_profile", n_procs=4
).reset_index(drop=True)
df["datetime"] = pd.to_datetime(df["datetime"])
plot = SaoSummaryPlots(figsize=(7.6, 3.2))
plot.add_isodensity_contours(df, ylim=[50, 500], text="Boulder, 8 April 2024")
plot.save(str(FIGURES / "sao_isodensity.png"))
plot.close()

# 2. Doppler spectra at all heights
file = os.environ.get("DFT_FILE")
name = "Own file" if file else "Made-up spectra"
if not file:
    from made_up_files import write_dft

    file = str(write_dft())
dft = DftExtractor(file, extract_time_from_name=True, extract_stn_from_name=True)
dft.extract()
spectra = dft.to_pandas()
title = f"{name}, {dft.date:%Y-%m-%d %H:%M} UT"

plot = SkySummaryPlots(figsize=(5, 3.2), subplot_kw={})
plot.plot_doppler_waterfall(spectra, text=title)
plot.save(str(FIGURES / "dft_doppler_waterfall.png"))
plot.close()

# 3. Doppler spectra, one line per height
plot = SkySummaryPlots(figsize=(6, 3.2), subplot_kw={})
plot.plot_doppler_spectra(spectra, n_heights=6, text=title)
plot.save(str(FIGURES / "dft_doppler_spectra.png"))
plot.close()
