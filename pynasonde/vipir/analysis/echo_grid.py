"""Scale VIPIR ionograms with OpenCV, a Viterbi search and physics.

The steps in :mod:`pynasonde.digisonde.scaler.vision` need only an
:class:`~pynasonde.digisonde.scaler.vision.grid.EchoGrid`. The two functions here make
one from a VIPIR sounding, either from the echoes of a RIQ file
(:func:`echo_grid_from_riq`) or from an NGI file (:func:`echo_grid_from_ngi`). Then
``trace_ionogram`` and ``scale_day`` work as for a Digisonde.

A VIPIR steps its frequencies by a share of the frequency and its heights more finely
than a pulse is long. Both functions therefore put the echoes on even steps and keep only
the strongest part of each pulse.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from pynasonde.digisonde.scaler.vision.critical import E_RANGE_KM
from pynasonde.digisonde.scaler.vision.grid import ABOVE_USUAL_DB, EchoGrid
from pynasonde.digisonde.scaler.vision.image import STEP_MHZ
from pynasonde.vipir.analysis.polarization import PolarizationClassifier

if TYPE_CHECKING:
    from pynasonde.vipir.ngi.source import Dataset
    from pynasonde.vipir.riq.echo import EchoExtractor

STEP_KM = 2.5  # as a Digisonde with fine steps
PULSE_KM = 10.0  # heights this close belong to one pulse
PULSE_DB = 6.0  # its flanks are weaker than this below its top
TWICE_KM, TWICE_DB = 12.0, 6.0  # as in the search for foE


def _without_second_e(db: np.ndarray, km: np.ndarray, offset_km: float) -> np.ndarray:
    """Take away E echoes that went up twice; they look like a flat F trace."""
    low = (km >= E_RANGE_KM[0]) & (km <= E_RANGE_KM[1])
    first = np.where(low, db, 0)
    height, strong = km[first.argmax(1)][:, None], first.max(1)[:, None]
    there = abs(km - (2 * height - offset_km)) <= TWICE_KM
    return np.where((strong > 0) & there & (db <= strong - TWICE_DB), 0, db)


def _even_grid(
    frequency_mhz: np.ndarray,
    height_km: np.ndarray,
    above_db: np.ndarray,
    wanted: np.ndarray,
    offset_km: float,
    time: dt.datetime | None,
    source: str,
) -> EchoGrid:
    """Put a sounding on even steps.

    Args:
        frequency_mhz: Frequencies that were sent, ascending.
        height_km: Heights, ascending and even.
        above_db: Level above the noise, shape ``(frequency, height)``.
        wanted: Which of these cells are echoes of the wanted mode.
        offset_km: Height offset of the sounder.
        time: Time of the sounding (UTC).
        source: Label of the sounding.

    Returns:
        The echoes.
    """
    own_step = float(np.median(np.diff(height_km)))
    size = 2 * int(round(PULSE_KM / own_step)) + 1
    top = maximum_filter1d(above_db, size, axis=1)
    db = np.where(wanted & (above_db >= top - PULSE_DB), above_db, 0.0)

    step = max(own_step, STEP_KM)
    j = np.round((height_km - height_km[0]) / step).astype(int)
    low = np.zeros((len(frequency_mhz), j[-1] + 1))
    np.maximum.at(low.T, j, db.T)

    first, last = np.round(frequency_mhz[[0, -1]] / STEP_MHZ).astype(int)
    mhz = np.arange(first, last + 1) * STEP_MHZ
    out = np.zeros((len(mhz), low.shape[1]))
    sent = np.zeros(len(mhz), bool)
    i = np.round(frequency_mhz / STEP_MHZ).astype(int) - first
    np.maximum.at(out, i, low)
    sent[i] = True
    # where the sounder steps further than the grid, its nearest frequency stands in
    for n in np.flatnonzero(~sent):
        near = int(abs(frequency_mhz - mhz[n]).argmin())
        if abs(frequency_mhz[near] - mhz[n]) <= STEP_MHZ:
            out[n], sent[n] = low[near], True
    km = height_km[0] + step * np.arange(low.shape[1])
    out = _without_second_e(out, km, offset_km)
    return EchoGrid(np.round(mhz, 3), km, out, sent, time, source)


def _naive_utc(time) -> dt.datetime | None:
    if time is None or pd.isna(time):
        return None
    time = pd.Timestamp(time)
    time = time.tz_convert("UTC").tz_localize(None) if time.tz else time
    return time.to_pydatetime()


def echo_grid_from_riq(
    echoes: EchoExtractor | pd.DataFrame,
    *,
    o_mode_sign: int = -1,
    height_offset_km: float = 0.0,
    above_noise_db: float = ABOVE_USUAL_DB,
    frequencies_khz: Sequence[float] | None = None,
    time: dt.datetime | pd.Timestamp | None = None,
    source: str = "RIQ",
) -> EchoGrid:
    """Build an :class:`EchoGrid` from the O-mode echoes of one RIQ sounding.

    The extractor must keep all echoes, so make it with ``max_echoes_per_pulset=None``:
    by default it keeps the five strongest heights of a frequency, which are often all
    from one pulse.

    Args:
        echoes: The extractor after ``extract()``, or its table with
            ``frequency_khz``, ``height_km``, ``snr_db`` and ``polarization_deg``.
        o_mode_sign: Sign of the polarization angle of the O mode, see
            ``PolarizationClassifier``.
        height_offset_km: Height offset of the sounder. It only helps to recognise second
            echoes of the E layer; the heights stay as they are. Give the same value to
            ``trace_ionogram`` or ``scale_day``.
        above_noise_db: Least signal-to-noise ratio of an echo.
        frequencies_khz: All frequencies that were sent. Taken from the extractor; for a
            table without them, the frequencies with any echo.
        time: Time of the sounding; that of the first echo if None.
        source: Label of the sounding.

    Returns:
        The echoes.

    Raises:
        ValueError: If there are no echoes.
    """
    if isinstance(echoes, pd.DataFrame):
        table = echoes
    else:
        table = echoes.to_dataframe()
        if frequencies_khz is None:
            frequencies_khz = [p.pcts[0].frequency for p in echoes.pulsets if p.pcts]
    if table.empty:
        raise ValueError("the sounding holds no echoes")
    if frequencies_khz is None:
        frequencies_khz = table["frequency_khz"]
    if time is None and "time" in table:
        time = table["time"].min()

    table = PolarizationClassifier(o_mode_sign).fit(table).annotated_df
    khz = np.unique(np.asarray(frequencies_khz, float))
    heights = np.unique(np.round(table["height_km"].to_numpy(float), 3))
    if len(heights) < 2:
        raise ValueError("the sounding holds echoes at one height only")
    step = np.diff(heights).min()
    km = heights[0] + step * np.arange(
        int(round((heights[-1] - heights[0]) / step)) + 1
    )
    i = np.searchsorted(khz, table["frequency_khz"]).clip(0, len(khz) - 1)
    j = np.round((table["height_km"].to_numpy(float) - heights[0]) / step).astype(int)
    above = np.zeros((len(khz), len(km)))
    wanted = np.zeros(above.shape, bool)
    above[i, j] = table["snr_db"]
    wanted[i, j] = table["mode"] == "O"
    wanted &= above >= above_noise_db
    offset = height_offset_km
    return _even_grid(khz / 1e3, km, above, wanted, offset, _naive_utc(time), source)


def echo_grid_from_ngi(
    dataset: Dataset,
    *,
    height_offset_km: float = 0.0,
    above_noise_db: float = ABOVE_USUAL_DB,
) -> EchoGrid:
    """Build an :class:`EchoGrid` from the O-mode power of one NGI sounding.

    The noise of a frequency is the median of its power over all heights. A height where
    the X mode is stronger than the O mode holds no O echo.

    Args:
        dataset: One item of ``DataSource.datasets``.
        height_offset_km: Height offset of the sounder. It only helps to recognise second
            echoes of the E layer; the heights stay as they are. Give the same value to
            ``trace_ionogram`` or ``scale_day``.
        above_noise_db: Least distance of an echo from the noise.

    Returns:
        The echoes.
    """
    khz = np.asarray(dataset.Frequency, float)
    km = np.asarray(dataset.Range, float)
    power = np.asarray(dataset.O_mode_power, float)
    order = np.argsort(khz)
    above = np.nan_to_num(power - np.nanmedian(power, axis=1)[:, None], nan=0.0)
    wanted = above >= above_noise_db
    if dataset.X_mode_power is not None:
        wanted &= ~(np.asarray(dataset.X_mode_power, float) > power)
    return _even_grid(
        khz[order] / 1e3,
        km,
        above[order],
        wanted[order],
        height_offset_km,
        _naive_utc(getattr(dataset, "time", None)),
        str(getattr(dataset, "URSI", None) or "NGI"),
    )
