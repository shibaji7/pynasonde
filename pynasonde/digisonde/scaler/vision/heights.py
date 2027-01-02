"""True heights from a virtual-height trace, and the MUF for a path of 3000 km.

The virtual height h'(f) is the sum over the profile of the group index of the O mode,
with the magnetic field, times the height step. This is linear in the heights. Unknown
are hmE and the half thickness of a parabolic E layer, the width of the valley, and the
slopes of the F profile against u = sqrt(1 - (fN / foF2)^2). In u the peak of a
parabolic layer is a straight line, so hmF2 follows from a smooth line. The slopes are
never negative: the profile never turns back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

_T, _W = np.polynomial.legendre.leggauss(12)
_T, _W = (_T + 1) / 2, _W / 2

# Highest frequency over 3000 km / vertical frequency, by virtual height: the standard
# curve of the URSI Handbook of Ionogram Interpretation and Reduction (1972)
_MUF_KM = np.array([200, 250, 300, 350, 400, 500, 600, 700, 800.0])
_MUF_FACTOR = np.array([4.55, 4.05, 3.65, 3.33, 3.08, 2.69, 2.40, 2.18, 2.00])


@dataclass
class TrueHeights:
    """Peak heights and profile of one trace.

    Attributes:
        hmE_km: Height of the E peak. Close to its prior value if the trace has few
            E echoes.
        hmF1_km: Height where the plasma frequency reaches foF1; nan without foF1.
        hmF2_km: Height of the F2 peak.
        misfit_km: Median difference between the trace and the model.
        n_trace: Number of F-region points used.
        plasma_mhz: Plasma frequency of the F profile.
        height_km: True height of the F profile.
    """

    hmE_km: float
    hmF1_km: float
    hmF2_km: float
    misfit_km: float
    n_trace: int
    plasma_mhz: np.ndarray
    height_km: np.ndarray


def group_index(x, y, dip_deg: float) -> np.ndarray:
    """Group refractive index of the O mode for a vertical wave (Appleton-Hartree).

    Args:
        x: (plasma frequency / wave frequency)^2.
        y: Gyrofrequency / wave frequency.
        dip_deg: Dip of the magnetic field.

    Returns:
        The group index, without collisions.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    s, c = np.sin(np.radians(dip_deg)), np.cos(np.radians(dip_deg))

    def index(k):  # at the frequency f * k
        xk, yk = x / k**2, y / k
        a, yt, yl = 1 - xk, (yk * c) ** 2, (yk * s) ** 2
        below = 2 * a - yt + np.sqrt(yt**2 + 4 * a**2 * yl)
        return np.sqrt(np.maximum(1 - 2 * xk * a / below, 1e-14))

    d = 1e-4 * np.maximum(1 - x, 1e-9)
    return index(1.0) + (index(1 + d) - index(1 - d)) / (2 * d)


def muf3000(
    frequency_mhz: np.ndarray, virtual_height_km: np.ndarray
) -> tuple[float, bool]:
    """Highest usable frequency over 3000 km, by the standard curve of URSI.

    Each point of the trace reflects a wave over 3000 km at a higher frequency. The
    largest of these is the MUF(3000).

    Args:
        frequency_mhz: Ascending frequencies of the O-mode trace of the F2 layer.
        virtual_height_km: Virtual heights, without the offset of the sounder. Points
            outside 200 to 800 km, the range of the curve, are left out.

    Returns:
        MUF(3000) in MHz (nan without a usable point), and whether the trace goes on
        beyond the point that gives it. If not, the real MUF may be higher.
    """
    f, h = np.asarray(frequency_mhz, float), np.asarray(virtual_height_km, float)
    use = (h >= _MUF_KM[0]) & (h <= _MUF_KM[-1]) & np.isfinite(f)
    if not use.any():
        return np.nan, False
    muf = f[use] * np.interp(h[use], _MUF_KM, _MUF_FACTOR)
    at = int(muf.argmax())
    return float(muf[at]), at < len(muf) - 1


def _layer_integral(f, top, lo, hi, gyro_mhz, dip_deg) -> np.ndarray:
    """Group index integrated over u from lo to hi, for a layer with peak ``top``."""
    f = np.asarray(f, float)[:, None]
    uf = np.sqrt(np.maximum(1 - (f / top) ** 2, 0))
    a, b = np.maximum(lo, uf), np.maximum(hi, uf)  # nothing above the reflection
    r0, r1 = np.sqrt(a - uf), np.sqrt(b - uf)  # u = uf + r^2 removes the singularity
    out = np.zeros(a.shape)
    for t, w in zip(_T, _W):
        r = r0 + (r1 - r0) * t
        x = (top / f) ** 2 * np.maximum(1 - (uf + r * r) ** 2, 0)
        index = group_index(np.minimum(x, 1 - 1e-10), gyro_mhz / f, dip_deg)
        out += w * (r1 - r0) * 2 * r * index
    return out


def invert_trace(
    frequency_mhz: np.ndarray,
    virtual_height_km: np.ndarray,
    foE: float,
    foF2: float,
    gyro_mhz: float,
    dip_deg: float,
    foF1: float | None = None,
    night: bool = False,
    sigma_km: float = 6.0,
    smooth: float = 1.0,
    nodes: int = 24,
) -> TrueHeights:
    """Find the true heights of an O-mode trace by bounded least squares.

    Args:
        frequency_mhz: Frequencies of the E and F trace.
        virtual_height_km: Virtual heights, without the offset of the sounder.
        foE: Critical frequency of the E layer (MHz).
        foF2: Critical frequency of the F2 layer (MHz).
        gyro_mhz: Electron gyrofrequency at about 250 km.
        dip_deg: Dip of the magnetic field.
        foF1: Critical frequency of the F1 layer (MHz), only if it is certain.
        night: Use the wider prior values of the valley.
        sigma_km: Usual error of a virtual height.
        smooth: Weight of a smooth profile.
        nodes: Number of steps of the F profile.

    Returns:
        Peak heights, misfit and profile.

    Raises:
        ValueError: If no point of the trace can be used.
    """
    f, h = np.asarray(frequency_mhz, float), np.asarray(virtual_height_km, float)
    use = (f < 0.995 * foF2) & ((f < 0.97 * foE) | (f > 1.03 * foE)) & np.isfinite(h)
    f, h = f[use], h[use]
    if not len(f):
        raise ValueError("the trace has no point below foF2")
    far = f > foE
    last = np.sqrt(1 - (foE / foF2) ** 2)
    edge, cut = np.linspace(0, last, nodes + 1), None
    if foF1 and 1.05 * foE < foF1 < 0.97 * foF2:  # the slope may change at once there
        knee = np.sqrt(1 - (foF1 / foF2) ** 2)
        cut = int(np.clip(round(nodes * knee / last), 3, nodes - 3))
        upper = np.linspace(0, knee, cut + 1)
        edge = np.r_[upper, np.linspace(knee, last, nodes - cut + 1)[1:]]
    field, one = (gyro_mhz, dip_deg), np.ones((1, 1))

    # hmE, half thickness of E, valley, slopes, half thickness of the F1 layer's end
    a = np.zeros((len(f), 4 + nodes))
    a[:, 0] = 1
    a[:, 1] = -1 + _layer_integral(f, foE, 0 * one, one, *field)[:, 0]
    if far.any():
        g = f[far]
        a[far, 2] = group_index((0.97 * foE / g) ** 2, gyro_mhz / g, dip_deg)
        a[far, 3:-1] = _layer_integral(g, foF2, edge[None, :-1], edge[None, 1:], *field)
        if cut:
            end = np.sqrt(1 - (foE / foF1) ** 2) * one
            a[far, -1] = _layer_integral(g, foF1, 0 * one, end, *field)[:, 0]

    valley, valley_sigma = (50.0, 50.0) if night else (20.0, 10.0)
    prior = np.zeros((3, a.shape[1]))
    prior[0, 0], prior[1, 1], prior[2, 2] = 1 / 8.0, 1 / 5.0, 1 / valley_sigma
    value = np.array([110 / 8.0, 20 / 5.0, valley / valley_sigma])
    bend = np.zeros((nodes - 2, a.shape[1]))
    for i in range(nodes - 2):
        if cut and i + 1 in (cut - 1, cut):
            continue
        bend[i, 3 + i : 6 + i] = np.array([1, -2, 1]) * smooth / 20.0
    peak_is_parabola = np.zeros((1, a.shape[1]))
    peak_is_parabola[0, 3:5] = np.array([1, -1]) * 2 * smooth / 20.0
    lower = np.r_[85, 5, 0, np.zeros(nodes + 1)]
    upper = np.r_[150, 40, 200, np.full(nodes, 3000.0), 80 if cut else 1e-6]
    target = np.r_[value, np.zeros(nodes - 1)]
    # a fine frequency step has no more say than one of 0.1 MHz
    share = min(10 * max(np.median(np.diff(f)), 1e-3), 1) if len(f) > 1 else 1.0
    weight = np.ones(len(f))
    for _ in range(4):
        w = np.sqrt(weight * share) / sigma_km
        m = np.vstack([a * w[:, None], prior, bend, peak_is_parabola])
        s = lsq_linear(m, np.r_[h * w, target], bounds=(lower, upper)).x
        res = h - a @ s
        weight = 1 / (1 + (res / (2 * sigma_km)) ** 2)

    step = s[3:-1] * np.diff(edge)
    if cut:
        v = np.sqrt(np.maximum(1 - (foF2 / foF1) ** 2 * (1 - edge**2), 0))
        step = step + s[-1] * np.diff(v)
    peak = s[0] + s[2] + step.sum()
    km = peak - np.r_[0, np.cumsum(step)]
    f1 = np.nan
    if foF1 and foE < foF1 < foF2:
        f1 = float(np.interp(np.sqrt(1 - (foF1 / foF2) ** 2), edge, km))
    return TrueHeights(
        hmE_km=float(s[0]),
        hmF1_km=f1,
        hmF2_km=float(peak),
        misfit_km=float(np.median(abs(res[far]))) if far.any() else np.nan,
        n_trace=int(far.sum()),
        plasma_mhz=foF2 * np.sqrt(1 - edge**2),
        height_km=km,
    )
