"""RSF direction ionogram and daily directogram.

Produces two figures:
1. Direction-coded ionogram  – single ionogram, frequency vs height,
   colored by echo direction (mimics Figure 3-8).
2. Daily directogram         – the RSF files of a day stacked by time,
   X = ground distance D_i (km), Y = UT time (mimics Figure 3-12).

The files are made up by ``made_up_files.py``. For your own day of RSF files:

    RSF_EXAMPLE_DIR=/path/to/day python examples/digisonde/rsf_direction_ionogram.py

Environment variables: ``RSF_EXAMPLE_DIR`` (directory with the ``.RSF`` files),
``RSF_EXAMPLE_MAX_FILES`` (``0`` = every file, the default) and
``RSF_EXAMPLE_N_PROCS`` (parallel workers; default 1).

Outputs:
    docs/examples/figures/rsf_direction_ionogram.png
    docs/examples/figures/rsf_directogram_daily.png
"""

import glob
import os

import pandas as pd
from joblib import Parallel, delayed
from loguru import logger

from pynasonde.digisonde.digi_plots import RsfIonogram
from pynasonde.digisonde.parsers.rsf import RsfExtractor

RSF_DIR = os.environ.get("RSF_EXAMPLE_DIR")
NAME = "Own files" if RSF_DIR else "Made-up echoes"
if RSF_DIR:
    all_files = sorted(glob.glob(os.path.join(RSF_DIR, "*.RSF")))
else:
    from made_up_files import write_day

    all_files = write_day("RSF", minutes=30)
if not all_files:
    raise FileNotFoundError(f"No .RSF files found under {RSF_DIR!r}")
os.makedirs("docs/examples/figures", exist_ok=True)
RSF_ONE = all_files[len(all_files) // 2]

# ── 1. Single ionogram: direction-coded plot ─────────────────────────────────
extractor = RsfExtractor(
    RSF_ONE, extract_time_from_name=True, extract_stn_from_name=True
)
extractor.extract()
df_one = extractor.to_pandas()

h = extractor.rsf_data.rsf_data_units[0].header
title_one = f"{NAME}, {h.date:%Y-%m-%d %H:%M} UT"

r = RsfIonogram(figsize=(5, 3.8), fig_title=title_one)
r.add_direction_ionogram(
    df_one,
    ylim=[80, 600],
    xlim=[1, 15],
    xticks=[1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0],
    lower_plimit=5,
    ms=1.0,
)
r.save("docs/examples/figures/rsf_direction_ionogram.png")
r.close()

# ── 2. Daily directogram: all RSF files for the day ─────────────────────────
max_files = int(os.environ.get("RSF_EXAMPLE_MAX_FILES", "0"))
if max_files > 0:
    all_files = all_files[:max_files]
logger.info(f"Loading {len(all_files)} RSF files for daily directogram")


def _load_rsf(fpath: str) -> pd.DataFrame | None:
    """Parse one RSF file and return its DataFrame, or None on failure."""
    try:
        ex = RsfExtractor(fpath, extract_time_from_name=True)
        ex.extract()
        df = ex.to_pandas()
        return df[df.amplitude >= 30]
    except Exception as e:
        logger.warning(f"Skipped {fpath}: {e}")
        return None


N_PROCS = int(os.environ.get("RSF_EXAMPLE_N_PROCS", "1"))
results = Parallel(n_jobs=N_PROCS, backend="loky")(
    delayed(_load_rsf)(fpath) for fpath in all_files
)

frames = [df for df in results if df is not None]

df_day = pd.concat(frames, ignore_index=True)
logger.info(f"Total records for daily directogram: {len(df_day)}")

r = RsfIonogram(figsize=(5, 5.5), fig_title=f"{NAME}, {h.date:%Y-%m-%d}")
r.add_directogram(
    df_day,
    dlim=[-800, 800],
    lower_plimit=10,
    ms=1.5,
)
r.save("docs/examples/figures/rsf_directogram_daily.png")
r.close()
