"""Made-up ionograms with known values, for tests, examples and documentation.

The echoes come from an electron density profile with a parabolic E layer, an optional
F1 layer and a Chapman F2 layer, by a fine integration of the group index that shares no
step with the inversion in :mod:`pynasonde.digisonde.scaler.vision.heights`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection

import numpy as np

from pynasonde.digisonde.scaler.vision.grid import EchoGrid
from pynasonde.digisonde.scaler.vision.heights import group_index

DISTURBANCES = ("x", "far", "spread", "block", "rfi", "noise")
_GROUND_KM = 60.0


def _chapman(h, peak, scale):
    z = (h - peak) / scale
    return np.exp(0.5 * (1 - z - np.exp(-z)))


def plasma_profile(
    height_km: np.ndarray,
    foE: float,
    foF2: float,
    hmE: float = 108.0,
    hmF2: float = 270.0,
    foF1: float | None = None,
    hmF1: float = 185.0,
    scale_km: float = 45.0,
) -> np.ndarray:
    """Plasma frequency (MHz) at each height.

    Args:
        height_km: Heights, ascending.
        foE: Critical frequency of the E layer (MHz).
        foF2: Critical frequency of the F2 layer (MHz).
        hmE: Height of the E peak (km).
        hmF2: Height of the F2 peak (km).
        foF1: Critical frequency of the F1 layer (MHz); None: no F1 layer.
        hmF1: Height of the F1 peak (km).
        scale_km: Scale height of the F2 layer.

    Returns:
        Plasma frequency; it never falls with height between the valley and hmF2.
    """
    h = height_km
    n = foF2**2 * _chapman(h, hmF2, scale_km)
    lower = foE**2 * np.clip(1 - ((h - hmE) / 18) ** 2, 0, 1)
    upper = foE**2 * np.maximum(0.9, 1 - ((h - hmE) / 25) ** 2 * 0.9)
    n = np.maximum(n, np.where(h <= hmE, lower, upper) * (h < hmE + 60))
    if foF1:
        n = np.maximum(n, foF1**2 * _chapman(h, hmF1, 28) * (h <= hmF1))
    i = h <= hmF2
    valley = h[i] > hmE + 25
    rising = np.maximum.accumulate(np.where(valley, n[i], 0))
    n[i] = np.where(valley, rising, n[i])
    return np.sqrt(n)


def virtual_heights(
    frequency_mhz: np.ndarray,
    height_km: np.ndarray,
    plasma_mhz: np.ndarray,
    gyro_mhz: float = 1.3,
    dip_deg: float = 65.0,
    steps: int = 6000,
) -> np.ndarray:
    """Virtual height (km) of the O mode at each frequency.

    Args:
        frequency_mhz: Frequencies below the peak plasma frequency.
        height_km: Heights of the profile up to the peak.
        plasma_mhz: Plasma frequency at these heights.
        gyro_mhz: Electron gyrofrequency.
        dip_deg: Dip of the magnetic field.
        steps: Number of steps along the way.

    Returns:
        Virtual heights.
    """
    h, fn = height_km, plasma_mhz
    r = (np.arange(steps) + 0.5) / steps
    out = []
    for x in frequency_mhz:
        k = np.argmax(fn >= x)
        part = (x**2 - fn[k - 1] ** 2) / (fn[k] ** 2 - fn[k - 1] ** 2)
        top = h[k - 1] + (h[k] - h[k - 1]) * part
        way = np.sqrt(top - _GROUND_KM)  # z = top - s^2: fine steps near the top
        n = np.sqrt(np.interp(top - (r * way) ** 2, h, fn**2))
        index = group_index(np.minimum((n / x) ** 2, 1 - 1e-9), gyro_mhz / x, dip_deg)
        out.append(_GROUND_KM + (index * 2 * r * way).sum() * way / steps)
    return np.array(out)


def make_ionogram(
    rng: np.random.Generator,
    foE: float = 3.0,
    foF2: float = 8.0,
    hmF2: float = 270.0,
    foF1: float | None = None,
    hmF1: float = 185.0,
    disturbances: Collection[str] = (),
    fine: bool = False,
    time: dt.datetime | None = None,
    gyro_mhz: float = 1.3,
    dip_deg: float = 65.0,
) -> tuple[EchoGrid, np.ndarray, np.ndarray]:
    """Make an ionogram with first and second echoes, missing echoes and weak noise.

    Args:
        rng: Random numbers.
        foE: Critical frequency of the E layer (MHz).
        foF2: Critical frequency of the F2 layer (MHz).
        hmF2: Height of the F2 peak (km).
        foF1: Critical frequency of the F1 layer (MHz); None: no F1 layer.
        hmF1: Height of the F1 peak (km).
        disturbances: Any of ``x`` (X mode marked as O), ``far`` (distant transmitter),
            ``spread`` (spread F), ``block`` (blocked band below foF2), ``rfi``
            (interference) and ``noise``.
        fine: Steps of 0.025 MHz and 2.5 km instead of 0.05 MHz and 5 km.
        time: Time of the sounding.
        gyro_mhz: Electron gyrofrequency.
        dip_deg: Dip of the magnetic field.

    Returns:
        The echoes, and the true trace as frequencies (MHz) and virtual heights (km).

    Raises:
        ValueError: If a disturbance is unknown.
    """
    if unknown := set(disturbances) - set(DISTURBANCES):
        raise ValueError(f"unknown disturbances: {sorted(unknown)}")
    step, bin_km = (0.025, 2.5) if fine else (0.05, 5.0)
    mhz = np.arange(1.5 if fine else 1.0, 16, step)
    km = np.arange(80, 800, bin_km)
    db = np.zeros((len(mhz), len(km)))
    z = np.arange(_GROUND_KM, 500, 0.1)
    fn = plasma_profile(z, foE, foF2, hmF2=hmF2, foF1=foF1, hmF1=hmF1)
    below = z <= hmF2
    f = mhz[(mhz < 0.995 * foF2) & (abs(mhz - foE) > 0.08)]
    h = virtual_heights(f, z[below], fn[below], gyro_mhz, dip_deg)

    def put(at_mhz, at_km, level, miss=0.12):
        for x, y in zip(at_mhz, at_km):
            if y < 795 and rng.random() > miss:
                n = int(np.argmin(abs(mhz - x)))
                q = abs(km - y - rng.normal(0, 1.5)) <= 6
                db[n, q] = np.maximum(db[n, q], level + rng.normal(0, 4))

    upper = f > foE
    put(f, h, 40)
    put(f[upper], 2 * h[upper], 28, miss=0.35)
    if "x" in disturbances:
        put(np.sqrt(f[upper] ** 2 + f[upper] * gyro_mhz), h[upper], 38)
    if "far" in disturbances:
        g = np.arange(5, foF2 + 4, step)
        put(g, 565 + 0.5 * (g - 5) + 60 * np.clip(g - foF2 - 3, 0, 1) ** 2, 40)
    if "spread" in disturbances:
        for s in rng.uniform(0, 1, 5):
            shifted = h + rng.uniform(0, 25)
            put(np.minimum(f * (1 + 0.10 * s), 16), shifted, 32, miss=0.5)
    if "block" in disturbances:
        db[(mhz > 0.84 * foF2) & (mhz < 0.92 * foF2)] = 0
    if "rfi" in disturbances:
        for c in rng.choice(len(mhz), 12, replace=False):
            q = rng.random(len(km)) < 0.4
            db[c, q] = rng.uniform(20, 45, q.sum())
    q = rng.random(db.shape) < (0.01 if "noise" in disturbances else 0.002)
    db[q] = np.maximum(db[q], rng.uniform(15, 40, q.sum()))
    sent = np.ones(len(mhz), bool)
    echoes = EchoGrid(mhz, km, np.maximum(db, 0), sent, time, "made up")
    return echoes, f, h
