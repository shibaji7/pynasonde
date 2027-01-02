"""foE, foF1, foF2, hmE, hmF1 and hmF2 through a day, from its raw ionograms."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from pynasonde.digisonde.scaler.vision import critical as C
from pynasonde.digisonde.scaler.vision.grid import EchoGrid, read_echo_grid
from pynasonde.digisonde.scaler.vision.heights import invert_trace, muf3000
from pynasonde.digisonde.scaler.vision.trace import strongest_echo, trace_ionogram

# Limits of a certain value, the same for every station
CERTAIN_MHZ = {"foE": 0.2, "foF1": 0.2, "foF2": 0.3}
LEAST_E_POINTS = 3
NIGHT_FOE_MHZ = 0.6
PEAK_RANGE_KM = (150.0, 600.0)  # a peak of F2 outside is an error of the trace


@dataclass
class _Sounding:
    """What one ionogram adds to the day."""

    hour: float
    echoes: EchoGrid
    f_trace: np.ndarray  # as in the file
    e_trace: np.ndarray
    fof1: np.ndarray
    fof2: np.ndarray | None = None

    def same_frequencies(self, mhz: np.ndarray) -> bool:
        own = self.echoes.frequency_mhz
        return len(own) == len(mhz) and np.allclose(own, mhz)


def _zenith(lat_deg, lon_deg, date: dt.date, hour: np.ndarray) -> np.ndarray:
    """Solar zenith angle with the equation of time, good to about half a degree."""
    g = 2 * np.pi * (date.timetuple().tm_yday - 1 + hour / 24) / 365.25
    dec = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
    dec += -0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    minutes = 0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
    minutes += -0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
    t = np.radians((hour * 60 + 229.18 * minutes + 4 * lon_deg) / 4 - 180)
    a = np.radians(lat_deg)
    cos = np.sin(a) * np.sin(dec) + np.cos(a) * np.cos(dec) * np.cos(t)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def gyro_and_dip(
    lat_deg: float, lon_deg: float, year: float, height_km: float = 250.0
) -> tuple[float, float]:
    """Gyrofrequency and dip from IGRF. Needs the optional package PyIRI.

    Args:
        lat_deg: Latitude.
        lon_deg: Longitude, east positive.
        year: Year, with its fraction.
        height_km: Height above the ground.

    Returns:
        Electron gyrofrequency (MHz) and dip (degrees, positive).

    Raises:
        ImportError: If PyIRI is not installed.
    """
    try:
        import PyIRI
        import PyIRI.igrf_library as igrf
    except ImportError as err:
        raise ImportError(
            "gyro_and_dip needs PyIRI (pip install PyIRI); or give both values yourself"
        ) from err
    folder = str(Path(PyIRI.__file__).parent / "coefficients")
    lon, lat = np.array([lon_deg]), np.array([lat_deg])
    out = igrf.inclination(folder, year, lon, lat, height_km, False)
    dip, x, y, z = (float(np.ravel(v)[0]) for v in out[:4])
    return float(np.sqrt(x * x + y * y + z * z) * 2.7992e-5), abs(dip)


def _load(soundings, date) -> tuple[list[EchoGrid], dt.date | None]:
    out, oblique, broken = [], 0, 0
    for s in soundings:
        if not isinstance(s, EchoGrid):
            try:
                echoes = read_echo_grid(s)
            except (OSError, ValueError, KeyError, IndexError) as err:
                logger.warning(f"{s} cannot be read: {err}")
                broken += 1
                continue
            if echoes is None:
                oblique += 1
                continue
            s = echoes
        if s.time is None:
            raise ValueError(f"the sounding {s.source!r} has no time")
        out.append(s)
    if out and date is None:
        date = Counter(s.time.date() for s in out).most_common(1)[0][0]
    use = [s for s in out if s.time.date() == date]
    enough = [s for s in use if (s.frequency_mhz < 5).sum() >= 8]
    logger.info(
        f"{date}: {len(enough)} soundings used; left out: {oblique} oblique, {broken} "
        f"unreadable, {len(out) - len(use)} of other days, "
        f"{len(use) - len(enough)} with too few frequencies"
    )
    return sorted(enough, key=lambda s: s.time), date


def _analyse(echoes: EchoGrid, gyro_mhz: float, offset_km: float) -> _Sounding:
    m, k, db = echoes.frequency_mhz, echoes.height_km, echoes.amplitude_db
    f_trace = trace_ionogram(
        echoes, gyro_mhz=gyro_mhz, height_offset_km=offset_km
    ).height_km
    e_trace = np.full(len(m), np.nan)
    low = m < 5
    e_trace[low] = C.simple_trace(db[low], k, C.E_RANGE_KM)
    low = m < 8
    bend = C.simple_trace(db[low], k, C.F_RANGE_FOF1_KM, reach_km=5.0, crowded=0.25)
    t = echoes.time
    return _Sounding(
        hour=t.hour + t.minute / 60 + t.second / 3600,
        echoes=echoes,
        f_trace=f_trace,
        e_trace=strongest_echo(echoes, e_trace),
        fof1=C.fof1_evidence(m[low], bend),
    )


def _mean_trace(near, foe, offset_km) -> tuple[np.ndarray, np.ndarray]:
    """One height for each 0.1 MHz: the median of all soundings near one time."""
    if not near:
        return np.empty(0), np.empty(0)
    x = np.concatenate([s.echoes.frequency_mhz for s in near])
    f = np.concatenate([s.f_trace for s in near]) - offset_km
    e = np.concatenate([s.e_trace for s in near]) - offset_km
    h = np.where(x < foe, e, f)
    ok = np.isfinite(h) & (h < 750)
    x, h = x[ok], h[ok]
    bins = np.round(x * 10) / 10
    steps = np.unique(bins)
    mhz = np.array([np.mean(x[bins == b]) for b in steps])
    return mhz, np.array([np.median(h[bins == b]) for b in steps])


def scale_day(
    soundings: Iterable[str | Path | EchoGrid],
    *,
    gyro_mhz: float,
    dip_deg: float,
    lat_deg: float,
    lon_deg: float,
    height_offset_km: float = 0.0,
    date: dt.date | str | None = None,
    step_h: float = 0.25,
    window_h: float = 0.2,
) -> pd.DataFrame:
    """Scale all ionograms of one day (UT).

    Args:
        soundings: RSF or MMM files, or :class:`EchoGrid` objects with a time. Oblique
            soundings, unreadable files and other days are left out.
        gyro_mhz: Electron gyrofrequency at 250 km, see :func:`gyro_and_dip`.
        dip_deg: Dip of the magnetic field at 250 km.
        lat_deg: Latitude of the sounder.
        lon_deg: Longitude of the sounder, east positive.
        height_offset_km: Height offset of the sounder, subtracted from all virtual
            heights.
        date: The day; the most frequent day of the soundings if None.
        step_h: Time between two values (hours).
        window_h: Soundings this close to a time (hours) count for it.

    Returns:
        One row for each time. Frequencies are in MHz, heights in km.

        ``time``, ``hour``, ``n`` (soundings), ``zenith`` (solar zenith angle);
        ``foE``, ``foF1``, ``foF2`` with standard deviations ``off_E``, ``off_F1``,
        ``off_F2``; ``top_E`` (highest frequency with an E echo), ``proof_F1`` (evidence
        for the F1 bend); ``hmE``, ``hmF1``, ``hmF2`` with ``misfit`` (km), ``trace`` and
        ``E_points`` (points of the F and E trace), ``reach`` (end of the trace over
        foF2); ``hmF1`` and ``hmF2`` are nan where hmF2 is not between 150 and 600 km;
        ``MUF3000`` (highest usable frequency over 3000 km) and ``M3000F2`` (its
        ratio to foF2), nan without a trace; ``good_E``, ``good_F1``, ``good_F2``, ``good_hmE``,
        ``good_MUF``: whether the value is certain. Every critical frequency has a value at every time, also where no echo
        supports it, so use the ``good_*`` columns. ``good_F2`` does not notice spread F.
    """
    if date is not None:
        date = pd.Timestamp(date).date()
    grids, date = _load(soundings, date)
    if not grids:
        return pd.DataFrame()
    day = [_analyse(g, gyro_mhz, height_offset_km) for g in grids]

    # the usual list of frequencies, and those that are blocked all day
    size = Counter(len(g.frequency_mhz) for g in grids).most_common(1)[0][0]
    mhz = next(g for g in grids if len(g.frequency_mhz) == size).frequency_mhz
    km = next(g for g in grids if len(g.frequency_mhz) == size).height_km
    alike = [s for s in day if s.same_frequencies(mhz)]
    shut = C.blocked_frequencies(mhz, np.isfinite([s.f_trace for s in alike]))
    for s in day:
        g, sent = s.echoes, s.echoes.sent
        if len(g.frequency_mhz) == size:
            sent = sent & ~shut
        s.fof2 = C.fof2_evidence(g.frequency_mhz, s.f_trace, sent, gyro_mhz, dip_deg)

    hours = np.array([s.hour for s in day])
    first = np.ceil(hours.min() / step_h) * step_h
    times = np.arange(first, hours.max() + 0.01, step_h)
    if not len(times):  # all soundings between two steps
        times = np.array([first])
    windows = [np.flatnonzero(abs(hours - t) <= window_h) for t in times]
    near = [[day[i] for i in w] for w in windows]

    low, low_km = mhz < 4.8, km < 335
    e_like, top = [], []
    for group in near:
        db = [
            s.echoes.amplitude_db[low][:, low_km]
            for s in group
            if s.same_frequencies(mhz) and len(s.echoes.height_km) == len(km)
        ]
        e, f = C.e_and_f_echoes(np.array(db), mhz[low], km[low_km])
        e_like.append(C.foe_evidence(e, f))
        top.append(e.max() if len(e) else np.nan)
    foe, off_e = C.path_through_time(np.array(e_like), C.FOE_MHZ, 0.10)

    f1_like = np.zeros((len(times), len(C.FOF1_MHZ)))
    f2_like = np.zeros((len(times), len(C.FOF2_MHZ)))
    for i, group in enumerate(near):
        if group:
            f1_like[i] = np.mean([s.fof1 for s in group], 0) * min(len(group), 3)
            f2_like[i] = np.clip([s.fof2 for s in group], -30, None).sum(0)
    fof1, off_f1 = C.path_through_time(f1_like, C.FOF1_MHZ, 0.10)
    fof2, off_f2 = C.path_through_time(f2_like, C.FOF2_MHZ, 0.30)
    at = abs(C.FOF1_MHZ - fof1[:, None]).argmin(1)
    proof = [f1_like[i, max(0, j - 3) : j + 4].max() for i, j in enumerate(at)]

    zenith = _zenith(lat_deg, lon_deg, date, times)
    rows = []
    for i, group in enumerate(near):
        night = bool(zenith[i] > 90)
        good_f1 = bool(
            off_f1[i] < CERTAIN_MHZ["foF1"]
            and proof[i] > 2
            and fof1[i] < 0.97 * fof2[i]
            and not night
        )
        row = {
            "time": pd.Timestamp(date) + pd.Timedelta(hours=times[i]),
            "hour": times[i],
            "n": len(group),
            "zenith": zenith[i],
            "foE": foe[i],
            "off_E": off_e[i],
            "top_E": top[i],
            "foF1": fof1[i],
            "off_F1": off_f1[i],
            "proof_F1": proof[i],
            "foF2": fof2[i],
            "off_F2": off_f2[i],
            **dict.fromkeys(("hmE", "hmF1", "hmF2", "misfit"), np.nan),
            **{"trace": 0, "E_points": 0, "reach": np.nan},
            **{"MUF3000": np.nan, "M3000F2": np.nan},
        }
        fe = NIGHT_FOE_MHZ if night else foe[i]
        f, h = _mean_trace(group, fe, height_offset_km)
        used = (f > fe) & (f < fof2[i])
        if used.sum() >= 8 and fof2[i] > 1.3 * fe:
            f1 = fof1[i] if good_f1 else None
            try:
                q = invert_trace(f, h, fe, fof2[i], gyro_mhz, dip_deg, f1, night)
            except (ValueError, np.linalg.LinAlgError) as err:
                logger.warning(f"no true heights at {row['time']}: {err}")
            else:
                real = PEAK_RANGE_KM[0] <= q.hmF2_km <= PEAK_RANGE_KM[1]
                row.update(
                    hmE=q.hmE_km,
                    hmF1=q.hmF1_km if real else np.nan,
                    hmF2=q.hmF2_km if real else np.nan,
                    misfit=q.misfit_km,
                    trace=q.n_trace,
                    E_points=int((f < 0.97 * fe).sum()),
                    reach=f[f < fof2[i]].max() / fof2[i],
                )
        f2 = (f > (fof1[i] if good_f1 else 1.03 * fe)) & (f < fof2[i])
        row["MUF3000"], beyond = muf3000(f[f2], h[f2])
        row["M3000F2"] = row["MUF3000"] / fof2[i]
        row["good_E"] = bool(off_e[i] <= CERTAIN_MHZ["foE"])
        row["good_F1"] = good_f1
        row["good_F2"] = bool(off_f2[i] <= CERTAIN_MHZ["foF2"])
        row["good_hmE"] = row["E_points"] >= LEAST_E_POINTS
        row["good_MUF"] = bool(row["good_F2"] and beyond)
        rows.append(row)
    return pd.DataFrame(rows)
