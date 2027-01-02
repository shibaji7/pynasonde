"""Batch-scale RSF ionograms with the generic Digisonde scaler.

This example demonstrates the DataFrame-native scaler workflow:

1. Read one or more RSF files with ``RsfExtractor``.
2. Convert each parsed file to a pandas DataFrame.
3. Run the generic Viterbi scaler on O-mode echoes.
4. Save a scaled-parameter CSV and a Viterbi diagnostic figure.

The files are made up by ``made_up_files.py``.  To run on your own files, set
``RSF_SCALER_GLOB`` and the position of the station before execution, for example:

    RSF_SCALER_GLOB="/path/to/day/*.RSF" RSF_SCALER_LAT_DEG=40 \\
        RSF_SCALER_LON_DEG=-105.3 python examples/digisonde/rsf_scaler.py

Outputs:
    tmp/rsf_scaled_example.csv
    docs/examples/figures/rsf_scaler_viterbi.png
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
from loguru import logger

from pynasonde import plot_style as ps
from pynasonde.digisonde.parsers.rsf import RsfExtractor
from pynasonde.digisonde.scaler import (
    normalize_echo_dataframe,
    scale_dataframe_with_preset,
)

DATA_GLOB = os.environ.get("RSF_SCALER_GLOB", "")
N_JOBS = int(os.environ.get("RSF_SCALER_N_JOBS", "1"))
OUT_CSV = Path("tmp/rsf_scaled_example.csv")
OUT_FIG = Path("docs/examples/figures/rsf_scaler_viterbi.png")
STATION_LAT_DEG = float(os.environ.get("RSF_SCALER_LAT_DEG", "40"))
STATION_LON_DEG = float(os.environ.get("RSF_SCALER_LON_DEG", "0"))
TUNING_PRESET = os.environ.get("RSF_SCALER_TUNING_PRESET", "balanced")
E_LAYER_MAX_SZA = float(os.environ.get("RSF_SCALER_E_LAYER_MAX_SZA", "100.0"))


def _process_one_file(fpath: str) -> dict | None:
    """Parse and scale one RSF file."""
    try:
        ext = RsfExtractor(
            fpath,
            extract_time_from_name=True,
            extract_stn_from_name=True,
        )
        ext.extract()
        raw_df = ext.to_pandas()
        if raw_df.empty:
            logger.warning(f"Skipping empty RSF file: {fpath}")
            return None

        normalized_all = normalize_echo_dataframe(raw_df)

        result, details = scale_dataframe_with_preset(
            raw_df,
            time=getattr(ext, "date", None),
            lat_deg=STATION_LAT_DEG,
            lon_deg=STATION_LON_DEG,
            tuning_preset=TUNING_PRESET,
            e_layer_max_sza=E_LAYER_MAX_SZA,
            mode="O",
            return_details=True,
        )

        row = result.to_series()
        row["time"] = getattr(ext, "date", pd.NaT)
        row["source_file"] = Path(fpath).name
        row["n_raw_echoes"] = len(raw_df)
        row["n_cleaned_echoes_E"] = len(
            details["per_layer"].get("E", {}).get("cleaned", pd.DataFrame())
        )
        row["n_cleaned_echoes_F2"] = len(
            details["per_layer"].get("F2", {}).get("cleaned", pd.DataFrame())
        )
        row["station"] = Path(fpath).name.split("_")[0]
        row["sza_deg"] = details["preset"].sza_deg
        row["sza_regime"] = details["preset"].regime
        row["tuning_preset"] = details["preset"].tuning_preset
        row["e_layer_enabled"] = details["preset"].enabled["E"]
        for key, value in details["preset"].metadata.items():
            row[key] = value

        return {
            "row": row.to_dict(),
            "normalized": normalized_all,
            "cleaned": details["cleaned"],
            "traces": details["traces"],
        }
    except Exception as exc:
        logger.warning(f"Failed to scale {fpath}: {exc}")
        return None


def _plot_viterbi_ionogram(
    results: list[dict],
    scaled: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a raw O-mode/Viterbi and raw O/X diagnostic figure."""
    if not results:
        raise ValueError("No scaler results available for plotting.")

    first = max(
        results,
        key=lambda item: len(item["traces"].get("E", pd.DataFrame())),
    )
    norm = first["normalized"]
    traces = first["traces"]
    time_label = pd.to_datetime(first["row"]["time"]).strftime("%Y-%m-%d %H:%M UT")

    raw_modes = norm[norm["mode"].isin(["O", "X"]) & (norm["amplitude_db"] > 0)]
    with ps.plot_style():
        fig, axes = plt.subplots(
            1, 2, figsize=(ps.WIDTH_IN, 3), sharey=True, constrained_layout=True
        )
        for ax in axes:
            for mode, echoes in raw_modes.groupby("mode"):
                ax.scatter(
                    echoes["frequency_mhz"],
                    echoes["height_km"],
                    s=1.5,
                    color=ps.MODE_COLORS[mode],
                    alpha=0.35 if ax is axes[0] else 1,
                    linewidths=0,
                    rasterized=True,
                    label=f"{mode} mode",
                )
            ax.set(xlim=(1, 13), ylim=(80, 560), xlabel="Frequency (MHz)")
            ps.open_frame(ax)
        for layer, trace in traces.items():
            if not trace.empty:
                color = ps.layer_color(layer) or ps.OTHER_COLOR
                axes[0].plot(
                    trace["frequency_mhz"],
                    trace["height_km"],
                    color=color,
                    lw=2.4,
                    label=f"{layer} trace",
                )
        axes[0].set_ylabel("Virtual height (km)")
        axes[0].set_title(f"Viterbi traces, {time_label}", loc="left")
        axes[1].set_title("All echoes", loc="left")
        for ax in axes:
            ax.legend(loc="upper right", markerscale=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=ps.DPI)
    plt.close(fig)
    logger.info(f"Saved figure: {out_path}")


if __name__ == "__main__":
    if DATA_GLOB:
        files = sorted(glob.glob(DATA_GLOB))
    else:
        from made_up_files import DAY, write_rsf

        hours = (10, 12, 14)
        files = [str(write_rsf(time=DAY + pd.Timedelta(hours=h))) for h in hours]
    if not files:
        raise FileNotFoundError(
            f"No RSF files matched {DATA_GLOB!r}. Set RSF_SCALER_GLOB to a "
            "directory containing Digisonde .RSF files."
        )

    logger.info(f"Processing {len(files)} RSF files with N_JOBS={N_JOBS}")
    results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
        delayed(_process_one_file)(fpath) for fpath in files
    )
    results = [result for result in results if result is not None]

    scaled = pd.DataFrame([result["row"] for result in results])
    if not scaled.empty and "time" in scaled.columns:
        scaled = scaled.sort_values("time").reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    scaled.to_csv(OUT_CSV, index=False, float_format="%g")
    logger.info(f"Saved {len(scaled)} scaled rows: {OUT_CSV}")

    _plot_viterbi_ionogram(results, scaled, OUT_FIG)
