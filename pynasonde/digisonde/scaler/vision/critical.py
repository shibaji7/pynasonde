"""Critical frequencies: evidence from each ionogram, then the best path in time.

No single ionogram decides. For every possible foE, foF1 and foF2 a function here says
how well the echoes fit it (log-likelihood), and :func:`path_through_time` joins the
evidence of all times into values with uncertainties.
"""

from __future__ import annotations

import functools

import numpy as np

from pynasonde.digisonde.scaler.vision.heights import group_index

FOE_MHZ = np.arange(1.8, 4.8, 0.02)
FOF1_MHZ = np.arange(3.2, 6.6, 0.03)
FOF2_MHZ = np.arange(2.0, 16.0, 0.05)
E_RANGE_KM = (90.0, 150.0)
F_RANGE_FOE_KM = (160.0, 330.0)
F_RANGE_FOF1_KM = (160.0, 395.0)
WRONG_SIDE = 1.5  # cost of an echo on the wrong side of a critical frequency


def path_through_time(
    evidence: np.ndarray, values: np.ndarray, change: float, most: float = 12.0
) -> tuple[np.ndarray, np.ndarray]:
    """Join the evidence of all times, from all paths forward and backward.

    Args:
        evidence: Log-likelihood, shape ``(time, value)``.
        values: The possible values.
        change: Usual change from one time to the next.
        most: Largest weight against a value, so that no single time decides alone.

    Returns:
        Value and standard deviation at each time.
    """
    step = -0.5 * ((values[:, None] - values) / change) ** 2
    like = np.maximum(evidence - evidence.max(1, keepdims=True), -most)
    go, back = np.zeros_like(like), np.zeros_like(like)
    go[0] = like[0]
    for i in range(1, len(like)):
        go[i] = like[i] + np.logaddexp.reduce(go[i - 1][:, None] + step, axis=0)
    for i in range(len(like) - 2, -1, -1):
        after = (back[i + 1] + like[i + 1])[:, None] + step
        back[i] = np.logaddexp.reduce(after, axis=0)
    p = go + back
    p = np.exp(p - p.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    mean = p @ values
    return mean, np.sqrt(np.maximum(p @ values**2 - mean**2, 0))


def simple_trace(
    amplitude_db: np.ndarray,
    height_km: np.ndarray,
    between_km: tuple[float, float],
    reach_km: float = 7.5,
    crowded: float = 0.2,
) -> np.ndarray:
    """Follow the smoothest path through the echoes as read, without the image.

    Args:
        amplitude_db: Amplitudes, shape ``(frequency, height)``; 0: no echo.
        height_km: Heights.
        between_km: Lowest and highest height of the trace.
        reach_km: Distance within which echoes belong together.
        crowded: A frequency with echoes at more than this share of its heights is
            interference.

    Returns:
        Virtual height at each frequency; nan where the path meets no echo.
    """
    use = (height_km >= between_km[0]) & (height_km <= between_km[1])
    k, on = height_km[use], amplitude_db[:, use] > 0
    out = np.full(len(on), np.nan)
    if len(k) < 2 or not len(on):
        return out
    on &= ~(on.mean(1) > crowded)[:, None]
    r = max(1, int(round(reach_km / (k[1] - k[0]))))
    c = np.cumsum(np.pad(on, ((0, 0), (r + 1, r))), axis=1)
    near = (c[:, 2 * r + 1 :] - c[:, : -2 * r - 1]) > 0
    support = np.zeros(on.shape, int)
    for s in (1, 2, 3):
        support[s:] += near[:-s]
        support[:-s] += near[s:]
    gain = np.where(on, np.minimum(support, 4) - 1.0, 0.0)
    jump = np.minimum(abs(k[:, None] - k) / 15.0, 6.0)
    best, come = gain[0].copy(), []
    for i in range(1, len(on)):
        t = best[:, None] - jump
        a = t.argmax(0)
        come.append(a)
        best = t[a, np.arange(len(k))] + gain[i]
    j = int(best.argmax())
    path = [j]
    for a in come[::-1]:
        j = int(a[j])
        path.append(j)
    for i, j in enumerate(path[::-1]):
        lo, hi = max(0, j - r), j + r + 1
        q = on[i, lo:hi] & (support[i, lo:hi] >= 2)
        if q.any():
            out[i] = k[lo:hi][q].mean()
    return out


# --- foE ---------------------------------------------------------------------


def _lasting(db, mhz, km, between_km) -> np.ndarray:
    """Frequencies with an echo that goes on, within 10 km, at its neighbors."""
    use = (km >= between_km[0]) & (km <= between_km[1])
    on = (db[:, :, use] > 0).any(0)
    d = int(round(10 / (km[1] - km[0])))
    wide = [on[:, max(0, i - d) : i + d + 1].any(1) for i in range(on.shape[1])]
    wide = np.array(wide).T
    coarse = np.median(np.diff(mhz)) > 0.05
    far, least = (0.21, 2) if coarse else (0.13, 3)
    near = np.zeros(on.shape, int)
    for k in (1, 2, 3, 4):
        close = (mhz[k:] - mhz[:-k] < far)[:, None]
        near[k:] += wide[:-k] & close
        near[:-k] += wide[k:] & close
    return mhz[(on & (near >= least)).any(1)]


def e_and_f_echoes(
    amplitude_db: np.ndarray, frequency_mhz: np.ndarray, height_km: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find the frequencies with E echoes and with F echoes in some soundings.

    An E echo that went up twice, at twice the height and at least 6 dB weaker in the
    same sounding, is no F echo.

    Args:
        amplitude_db: Amplitudes, shape ``(sounding, frequency, height)``.
        frequency_mhz: Frequencies.
        height_km: Heights.

    Returns:
        Frequencies with E echoes, and frequencies with F echoes.
    """
    db, mhz, km = amplitude_db, frequency_mhz, height_km
    if not len(db) or len(mhz) < 6:
        return np.empty(0), np.empty(0)
    low = (km >= E_RANGE_KM[0]) & (km <= E_RANGE_KM[1])
    high = (km >= F_RANGE_FOE_KM[0]) & (km <= F_RANGE_FOE_KM[1])
    first = np.where(low, db, 0)
    height, strong = km[first.argmax(2)][:, :, None], first.max(2)[:, :, None]
    twice = (strong > 0) & (abs(km - 2 * height) <= 12) & high & (db <= strong - 6)
    f_region = np.where(twice, 0, db)
    return (
        _lasting(db, mhz, km, E_RANGE_KM),
        _lasting(f_region, mhz, km, F_RANGE_FOE_KM),
    )


def foe_evidence(e_mhz: np.ndarray, f_mhz: np.ndarray) -> np.ndarray:
    """Evidence for every foE in ``FOE_MHZ``: E echoes lie below it, F echoes above.

    Args:
        e_mhz: Frequencies with E echoes.
        f_mhz: Frequencies with F echoes.

    Returns:
        Log-likelihood for each foE.
    """
    above = (e_mhz[:, None] > FOE_MHZ).sum(0)
    below = (f_mhz[:, None] < FOE_MHZ).sum(0)
    return -WRONG_SIDE * (above + below)


# --- foF1 --------------------------------------------------------------------


def fof1_evidence(
    frequency_mhz: np.ndarray,
    height_km: np.ndarray,
    side_mhz: float = 0.7,
    error_km: float = 5.0,
) -> np.ndarray:
    """Evidence for every foF1 in ``FOF1_MHZ``: the trace turns there from steep to flat.

    Args:
        frequency_mhz: Frequencies.
        height_km: Virtual height of the F trace; nan where it has none.
        side_mhz: Length of the trace on each side that counts.
        error_km: Usual error of a height.

    Returns:
        How much better two lines that meet at foF1 fit than a single one (log).
    """
    ok = np.isfinite(height_km)
    f, h = frequency_mhz[ok], height_km[ok]
    out = np.zeros(len(FOF1_MHZ))
    for i, x in enumerate(FOF1_MHZ):
        w = abs(f - x) <= side_mhz
        a, b = f[w] - x, h[w]
        if (a < -0.1).sum() < 4 or (a > 0.1).sum() < 4:
            continue
        m = np.c_[np.ones_like(a), a, np.maximum(a, 0)]
        two, _, rank, _ = np.linalg.lstsq(m, b, rcond=None)
        one = np.linalg.lstsq(m[:, :2], b, rcond=None)[0]
        if rank < 3 or two[2] >= 0:
            continue
        s1 = ((b - m[:, :2] @ one) ** 2).mean() + error_km**2
        s2 = ((b - m @ two) ** 2).mean() + error_km**2
        points = 2 * side_mhz / 0.1  # the same for every sounder
        out[i] = points / 2 * np.log(s1 / s2)
    return out


# --- foF2 --------------------------------------------------------------------

# frequency over critical frequency, dense near the peak
_RATIO = np.r_[np.linspace(0.70, 0.97, 28), 1 - np.geomspace(0.03, 0.0005, 24)[1:]]


@functools.lru_cache(4000)
def _layer_delay(fo_mhz: float, gyro_mhz: float, dip_deg: float) -> np.ndarray:
    """Group delay in a parabolic layer of half thickness 1, at ``_RATIO * fo``."""
    u, w = np.polynomial.legendre.leggauss(60)
    u, w = (u + 1) / 2, w / 2
    top = 1 - np.sqrt(1 - _RATIO**2)
    z = top[:, None] * (1 - u**2)  # more steps near the reflection
    x = (1 - (1 - z) ** 2) / _RATIO[:, None] ** 2
    y = (gyro_mhz / (_RATIO * fo_mhz))[:, None]
    index = group_index(np.minimum(x, 1 - 1e-9), y, dip_deg)
    return (index * 2 * u * w).sum(1) * top


def _f2_begin(height_km: np.ndarray) -> int:
    """Index of the last dip; the bump of the F1 layer lies before it."""
    v = height_km
    smooth = [np.median(v[max(0, i - 2) : i + 3]) for i in range(len(v))]
    begin = len(v) - 1
    for i in range(len(v) - 1, -1, -1):
        if smooth[i] < smooth[begin]:
            begin = i
        elif smooth[i] > smooth[begin] + 15:
            break
    return begin


def fof2_evidence(
    frequency_mhz: np.ndarray,
    height_km: np.ndarray,
    sent: np.ndarray,
    gyro_mhz: float = 1.3,
    dip_deg: float = 65.0,
    part: float = 0.25,
    sigma_km: float = 8.0,
    step_mhz: float = 0.02,
    missing: float = 0.3,
) -> np.ndarray:
    """Evidence for every foF2 in ``FOF2_MHZ``: a parabolic layer ends there.

    The layer is fitted to the last part of the trace, after its last dip, with the
    magnetic field. Near the end the trace is steep, so that a small error of the
    frequency is a large one of the height; the fit allows for that. Echoes above foF2
    and missing echoes below it count against it.

    Args:
        frequency_mhz: Frequencies.
        height_km: Virtual height of the trace; nan where it has none.
        sent: Frequencies where an echo can be expected.
        gyro_mhz: Electron gyrofrequency at about 250 km.
        dip_deg: Dip of the magnetic field.
        part: Part of the trace, below foF2, that is fitted.
        sigma_km: Usual error of a height.
        step_mhz: Usual error of a frequency.
        missing: Cost of a missing echo.

    Returns:
        Log-likelihood for each foF2; all 0 if the trace is too short.
    """
    mhz, ok = frequency_mhz, np.isfinite(height_km)
    f, v = mhz[ok], height_km[ok]
    if len(f) < 6:
        return np.zeros(len(FOF2_MHZ))
    out = np.full(len(FOF2_MHZ), -99.0)
    unit = max(np.median(np.diff(mhz)), 1e-3) / 0.1  # the same say for every sounder
    begin = f[_f2_begin(v)]
    for i, x in enumerate(FOF2_MHZ):
        w = (f >= max((1 - part) * x, begin)) & (f < x - 0.01)
        if w.sum() * unit < 3 or w.sum() < 4:
            continue
        q = f[w] / x
        y = _layer_delay(round(float(x), 3), round(gyro_mhz, 4), round(dip_deg, 2))
        rise = np.interp(q, _RATIO, np.gradient(y, _RATIO))
        a = np.c_[np.ones(w.sum()), np.interp(q, _RATIO, y)]
        s = np.full(w.sum(), sigma_km)
        for _ in range(3):
            fit = np.linalg.lstsq(a / s[:, None], v[w] / s, rcond=None)[0]
            s = np.hypot(sigma_km, max(fit[1], 5) * rise / x * step_mhz)
        if fit[1] <= 5:
            continue
        res = (v[w] - a @ fit) / s
        gap = ((mhz >= (1 - part) * x) & (mhz < x) & (mhz > begin) & sent & ~ok).sum()
        cost = np.minimum(res**2, 9).sum() / 2
        out[i] = -unit * (cost + WRONG_SIDE * (f >= x).sum() + missing * gap)
    return out


def blocked_frequencies(
    frequency_mhz: np.ndarray,
    has_echo: np.ndarray,
    less: float = 0.35,
    wide_mhz: float = 1.0,
) -> np.ndarray:
    """Find frequencies that hardly ever bring an echo although their neighbors do.

    Args:
        frequency_mhz: Frequencies.
        has_echo: Whether the trace has an echo, shape ``(sounding, frequency)``.
        less: Largest share of echoes, compared with the neighbors.
        wide_mhz: Distance of the neighbors.

    Returns:
        True for each blocked frequency.
    """
    share = has_echo.mean(0)
    near = np.array(
        [
            np.percentile(share[abs(frequency_mhz - f) <= wide_mhz], 75)
            for f in frequency_mhz
        ]
    )
    return (near > 0.1) & (share < less * near)
