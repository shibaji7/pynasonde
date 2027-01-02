"""Echo amplitudes of one ionogram on its own frequency and height steps.

:class:`EchoGrid` is the only input of the steps in
:mod:`pynasonde.digisonde.scaler.vision`, so that nothing after this module depends
on a file format. It comes from a raw file (:func:`read_echo_grid`, a few
milliseconds) or from any echo table (:func:`echo_grid_from_dataframe`).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pynasonde.digisonde.scaler.schema import (
    detect_echo_schema,
    normalize_echo_dataframe,
    normalize_mode_values,
)

BLOCK_BYTES = 4096
HEADER_BYTES = 60
ABOVE_USUAL_DB = 12.0  # an echo stands this far above the usual level of its frequency
NOT_SENT = 15  # code of the frequency search: nothing was transmitted
RSF_SHAPES = {128: (15, 128), 256: (8, 249), 512: (4, 501)}  # groups, heights kept
RSF_HEIGHT_STEP_KM = {2: 2.5, 5: 5.0, 10: 10.0}
MMM_HEIGHT_STEP_KM = {0: 2.5, 1: 5.0, 2: 10.0, 8: 2.5, 9: 5.0}
MMM_HEIGHT_START_KM = {1: 10.0, 2: 60.0, 3: 160.0}
MMM_TRIM = (6, 12)  # heights without data at the lower and the upper end


@dataclass
class EchoGrid:
    """O-mode echoes of one ionogram.

    Attributes:
        frequency_mhz: Sounding frequencies, ascending.
        height_km: Virtual heights, ascending and evenly spaced.
        amplitude_db: Amplitudes, shape ``(frequency, height)``; 0 where no echo is.
        sent: Whether the sounder really transmitted on each frequency.
        time: Time of the sounding (UTC, naive).
        source: File or label the echoes come from.
    """

    frequency_mhz: np.ndarray
    height_km: np.ndarray
    amplitude_db: np.ndarray
    sent: np.ndarray
    time: dt.datetime | None = None
    source: str = ""

    def to_dataframe(self) -> pd.DataFrame:
        """Return the echoes as a canonical table, one row for each echo."""
        i, j = np.nonzero(self.amplitude_db > 0)
        return pd.DataFrame(
            {
                "time": self.time,
                "frequency_mhz": self.frequency_mhz[i],
                "height_km": self.height_km[j],
                "amplitude_db": self.amplitude_db[i, j],
                "mode": "O",
            }
        )


def _bcd(byte: np.ndarray) -> np.ndarray:
    return (byte >> 4).astype(int) * 10 + (byte & 15)


def _blocks(file: str | Path) -> np.ndarray:
    raw = np.fromfile(file, np.uint8)
    raw = raw[: len(raw) // BLOCK_BYTES * BLOCK_BYTES].reshape(-1, BLOCK_BYTES)
    if not len(raw):
        raise ValueError(f"{file} holds no complete block of {BLOCK_BYTES} bytes")
    return raw


def _time_from_name(file: str | Path) -> dt.datetime | None:
    found = re.search(r"_(\d{13})", Path(file).stem)
    return dt.datetime.strptime(found.group(1), "%Y%j%H%M%S") if found else None


def _merge(mhz, height_km, db, sent, time, source) -> EchoGrid:
    """One row for each frequency: the strongest of its groups."""
    frequency, at = np.unique(np.round(mhz, 2), return_inverse=True)
    out = np.zeros((len(frequency), len(height_km)))
    np.maximum.at(out, at, db)
    was_sent = np.zeros(len(frequency), bool)
    was_sent[at[sent]] = True
    return EchoGrid(frequency, height_km, out, was_sent, time, source)


def read_rsf_grid(file: str | Path) -> EchoGrid | None:
    """Read the O-mode echoes of an RSF file.

    Args:
        file: Path of the file. The time comes from the name if it has the usual form
            ``<station>_<year><day of year><HHMMSS>``, else from the header.

    Returns:
        The echoes, or None for an oblique sounding (another station transmitted).
    """
    raw = _blocks(file)
    head = _bcd(raw[0, :HEADER_BYTES])
    if not (raw[0, 11:14] == raw[0, 14:17]).all():
        return None
    groups, bins = RSF_SHAPES[int(head[38] * 100 + head[39])]
    size = 6 + 2 * bins
    g = raw[:, HEADER_BYTES : HEADER_BYTES + groups * size].reshape(-1, size)
    g = g[_bcd(g[:, 1]) * 100 + _bcd(g[:, 2]) > 0]
    db = 3.0 * (g[:, 6::2] >> 3)
    db[db < _bcd(g[:, 5])[:, None]] = 0
    usual = np.median(db, axis=1)[:, None]
    db[(usual > 0) & (db < usual + ABOVE_USUAL_DB)] = 0
    sent = g[:, 3] >> 4 != NOT_SENT
    db[~sent] = 0
    o = g[:, 0] >> 4 == 3
    km = head[35] * 100 + head[36] + RSF_HEIGHT_STEP_KM[int(head[37])] * np.arange(bins)
    time = _time_from_name(file) or dt.datetime(
        2000 + int(head[3]), 1, 1, int(head[8]), int(head[9]), int(head[10])
    ) + dt.timedelta(days=int(head[4] * 100 + head[5]) - 1)
    mhz = (_bcd(g[:, 1]) * 100 + _bcd(g[:, 2])) / 100
    return _merge(mhz[o], km, db[o], sent[o], time, str(file))


def read_mmm_grid(file: str | Path) -> EchoGrid:
    """Read the O-mode echoes of an MMM (ModMax) file.

    An MMM file holds, at every height, only the stronger of both modes in steps of
    6 dB. Heights where the X mode is stronger are left empty.

    Args:
        file: Path of the file; the time comes from its name or its header.

    Returns:
        The echoes. MMM files do not say whether a sounding is oblique.
    """
    raw = _blocks(file)
    step, start = int(raw[0, 56] & 15), int(raw[0, 57] & 15)
    groups, bins = (30, 128) if step < 8 else (15, 256)
    size = 6 + bins
    g = raw[:, HEADER_BYTES : HEADER_BYTES + groups * size].reshape(-1, size)
    mhz = _bcd(g[:, 1]) + _bcd(g[:, 2]) / 100
    g, mhz = g[mhz > 0], mhz[mhz > 0]
    data = g[:, 6 + MMM_TRIM[0] : size - MMM_TRIM[1]]
    db = 6.0 * (data >> 4)
    usual = np.median(db, axis=1)[:, None]
    db[(db < usual + ABOVE_USUAL_DB) | (data & 1 == 0)] = 0
    sent = g[:, 3] >> 4 != NOT_SENT
    db[~sent] = 0
    km = MMM_HEIGHT_START_KM[start] + MMM_HEIGHT_STEP_KM[step] * np.arange(bins)
    d = (raw[0, 3:14] & 15).astype(int)
    year = d[0] * 10 + d[1]
    time = _time_from_name(file) or dt.datetime(
        (1900 if year >= 90 else 2000) + int(year),
        1,
        1,
        int(d[5] * 10 + d[6]),
        int(d[7] * 10 + d[8]),
        int(d[9] * 10 + d[10]),
    ) + dt.timedelta(days=int(d[2] * 100 + d[3] * 10 + d[4]) - 1)
    return _merge(mhz, km[MMM_TRIM[0] : bins - MMM_TRIM[1]], db, sent, time, str(file))


def read_echo_grid(file: str | Path) -> EchoGrid | None:
    """Read a raw ionogram, RSF or MMM, chosen by the ending of its name.

    Args:
        file: Path of the file.

    Returns:
        The echoes, or None for an oblique sounding.

    Raises:
        ValueError: If the ending is neither ``.RSF`` nor ``.MMM``.
    """
    kind = Path(file).suffix.upper()
    if kind == ".RSF":
        return read_rsf_grid(file)
    if kind == ".MMM":
        return read_mmm_grid(file)
    raise ValueError(f"expected an .RSF or .MMM file, not {file}")


def echo_grid_from_dataframe(
    df: pd.DataFrame,
    *,
    source_format: str = "auto",
    mode: str | None = "O",
    time: dt.datetime | pd.Timestamp | None = None,
    above_usual_db: float | None = ABOVE_USUAL_DB,
) -> EchoGrid | None:
    """Build an :class:`EchoGrid` from the echo table of one ionogram.

    Echoes below the noise level of the table (``mpa_db``, if given) go. If a frequency
    has amplitudes at most heights, its echoes must also stand above the usual level.
    The MMM parser does not tell which frequencies were not sent, so read MMM files with
    :func:`read_echo_grid` instead where you can.

    Args:
        df: Output of the RSF, SBF or MMM parser, or a canonical table.
        source_format: Parser schema, see ``normalize_echo_dataframe``.
        mode: Mode to keep; None keeps all echoes.
        time: Time of the sounding; taken from the table if None.
        above_usual_db: Distance from the usual (median) level of a frequency. None
            keeps all echoes.

    Returns:
        The echoes, or None for an oblique sounding.
    """
    if source_format == "auto":
        source_format = detect_echo_schema(df)
    if {"stn_code_rx", "stn_code_tx"} <= set(df.columns):
        if (df["stn_code_rx"] != df["stn_code_tx"]).any():
            return None
    t = normalize_echo_dataframe(df, source_format=source_format)
    t = t[t["frequency_mhz"] > 0].reset_index(drop=True)  # unused groups of a block
    if t.empty:
        raise ValueError("the table holds no echoes")
    if time is None and t["time"].notna().any():
        time = t["time"].dropna().iloc[0]
    if time is not None:
        time = pd.Timestamp(time)
        time = (time.tz_convert("UTC").tz_localize(None) if time.tz else time).to_pydatetime()  # fmt: skip

    heights = np.unique(t["height_km"].to_numpy(float))
    step = np.diff(heights).min() if len(heights) > 1 else 5.0
    step = max(step, 1.0)
    at_height = np.round((t["height_km"].to_numpy(float) - heights[0]) / step)
    km = heights[0] + step * np.arange(int(at_height.max()) + 1)

    is_mmm = source_format == "mmm"  # both modes share the heights of one group there
    if mode is None or is_mmm:
        group = pd.Series("", index=t.index)
    else:
        group = t["mode"].astype(str)
    key = pd.MultiIndex.from_arrays([t["frequency_mhz"].round(4), group])
    code, groups = pd.factorize(key)
    db = np.zeros((len(groups), len(km)))
    amplitude = t["amplitude_db"].to_numpy(float).copy()
    if not is_mmm:
        amplitude[amplitude < t["mpa_db"].fillna(-np.inf).to_numpy(float)] = 0
    np.maximum.at(db, (code, at_height.astype(int)), amplitude)
    if above_usual_db is not None:
        usual = np.median(db, axis=1)[:, None]
        db[((usual > 0) | is_mmm) & (db < usual + above_usual_db)] = 0
    wanted = None if mode is None else normalize_mode_values(pd.Series([mode])).iloc[0]
    if is_mmm and wanted:
        other = (t["mode"] != wanted).to_numpy()
        db[code[other], at_height[other].astype(int)] = 0
    sent = np.ones(len(groups), bool)
    if "offset" in t.columns:
        silent = t["offset"].astype(str).isin(["15", "F", "No Tx"]).to_numpy()
        sent[code[silent]] = False
        db[~sent] = 0
    keep = np.array([is_mmm or not wanted or m == wanted for _, m in groups])
    mhz = np.array([f for f, _ in groups])
    if not keep.any():
        raise ValueError(f"the table holds no echoes of the {mode} mode")
    return _merge(mhz[keep], km, db[keep], sent[keep], time, source_format)
