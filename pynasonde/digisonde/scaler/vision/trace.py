"""The trace of the first O-mode echo: a Viterbi search on the cleaned image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pynasonde.digisonde.scaler.vision.grid import EchoGrid
from pynasonde.digisonde.scaler.vision.image import (
    STEP_KM,
    STEP_MHZ,
    clean_image,
    ionogram_image,
    weaken_upper_lines,
    weaken_x_mode,
)

F_RANGE_KM = (160.0, 700.0)


@dataclass
class IonogramTrace:
    """The F-region trace of one ionogram and the image it was found in.

    Attributes:
        frequency_mhz: Frequencies of the sounder.
        height_km: Virtual height of the trace as in the file; nan where it has none.
        image: Strength of the lines after all rules, shape ``(frequency, height)``.
        image_mhz: Frequencies of the image.
        image_km: Heights of the image.
    """

    frequency_mhz: np.ndarray
    height_km: np.ndarray
    image: np.ndarray
    image_mhz: np.ndarray
    image_km: np.ndarray


def viterbi_path(
    line: np.ndarray,
    seen: np.ndarray,
    jump_km: float = 15.0,
    gap: float = 0.35,
    begin: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Find the best path through the lines; it may begin and end at any frequency.

    Args:
        line: Strength of the lines.
        seen: Whether each frequency was measured; a gap elsewhere costs little.
        jump_km: Change of height, for each 0.05 MHz, that costs 1.
        gap: Cost of a frequency without a line.
        begin: Cost of a new path.

    Returns:
        Index of the height for each frequency (-1: no path), and the score.
    """
    n, m = line.shape
    gain = np.where(line > 0, 2.0 * line, -gap)
    gain[~seen] = np.maximum(gain[~seen], -0.05)
    d = abs(np.arange(m)[:, None] - np.arange(m)) * STEP_KM
    cost = np.minimum(d / jump_km, 99.0).astype(np.float32)
    best, come = gain[0] - begin, np.full((n, m), -1, int)
    score = np.zeros((n, m), np.float32)
    score[0] = best
    for i in range(1, n):
        t = best[:, None] - cost
        a = t.argmax(0)
        v = t[a, np.arange(m)]
        new = v < -begin
        come[i] = np.where(new, -1, a)
        best = np.where(new, -begin, v) + gain[i]
        score[i] = best
    i, j = np.unravel_index(score.argmax(), score.shape)
    total, path = float(score[i, j]), np.full(n, -1)
    while j >= 0 and i >= 0:
        path[i] = j
        i, j = i - 1, come[i, j]
    return path, total


def find_traces(
    line: np.ndarray, seen: np.ndarray, most: int = 4, least: float = 4.0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Find several paths, one after the other, each without the lines before it.

    Args:
        line: Strength of the lines.
        seen: Whether each frequency was measured.
        most: Largest number of paths.
        least: Smallest score of a path.

    Returns:
        Pieces of traces as pairs (frequency indices, height indices), cut where the
        height jumps.
    """
    left, out = line.copy(), []
    for _ in range(most):
        p, total = viterbi_path(left, seen)
        i = np.flatnonzero(p >= 0)
        if total < least or not len(i):
            break
        hit = np.array([left[a, max(0, p[a] - 1) : p[a] + 2].max() > 0 for a in i])
        for a in i:
            left[a, max(0, p[a] - 2) : p[a] + 3] = 0
        i, j = i[hit], p[i[hit]]
        jump = abs(np.diff(j)) * STEP_KM > 45 + 10 * (np.diff(i) - 1)
        cut = np.flatnonzero(jump | (np.diff(i) * STEP_MHZ > 0.5)) + 1
        pieces = zip(np.split(i, cut), np.split(j, cut))
        out += [(a, b) for a, b in pieces if len(a) * STEP_MHZ >= 0.3]
    return out


def _slope(piece: dict, last: bool) -> float:
    """Slope (km/MHz) at the beginning or the end of a piece."""
    x = sorted(piece)
    x = x[-7:] if last else x[:7]
    if len(x) <= 3:
        return 0.0
    return np.polyfit(x, [piece[i] for i in x], 1)[0] / STEP_MHZ


def _without_second_echoes(pieces: list[dict], offset_km: float) -> list[dict]:
    """An echo that went up twice lies at twice the height of another one."""
    keep = []
    for a, t in enumerate(pieces):
        twice = False
        for b, s in enumerate(pieces):
            both = [i for i in t if i in s]
            if a != b and len(both) >= 6:
                if np.median([t[i] - s[i] for i in both]) > 60:
                    off = [abs(t[i] - 2 * s[i] + offset_km) for i in both]
                    twice |= bool(np.median(off) < 20)
        if not twice:
            keep.append(t)
    return keep


def _foot(piece: dict) -> float:
    """Lowest height in the first 1 MHz of a piece."""
    begin = min(piece)
    return min(h for i, h in piece.items() if (i - begin) * STEP_MHZ <= 1.0)


def _first_piece(pieces: list[dict]) -> dict:
    """The longest of the lowest pieces that begin at the lowest frequencies."""
    long = [t for t in pieces if len(t) * STEP_MHZ >= 0.8]
    begin = min(min(t) for t in long or pieces)
    near = [t for t in pieces if min(t) <= begin + 1.0 / STEP_MHZ]
    usual = [np.median(list(t.values())) for t in near]
    first = max((t for t, h in zip(near, usual) if h <= min(usual) + 40), key=len)
    # a long trace rises, so its median is above that of a stub beside it: also
    # compare where the pieces begin
    foot = [_foot(t) for t in near]
    lowest = max((t for t, h in zip(near, foot) if h <= min(foot) + 40), key=len)
    return lowest if len(lowest) >= 2.5 * len(first) else first


def _beyond_cusp(base: dict, piece: dict) -> dict | None:
    """The part of a piece that goes on above the E or F1 layer, where heights jump.

    Args:
        base: The trace so far.
        piece: The piece; it may overlap the trace.

    Returns:
        The part above the end of the trace; None if it is not the next layer.
    """
    end = max(base)
    part = {i: h for i, h in piece.items() if i > end}
    # the lower layer ends well below the top of the F2 trace, in height and frequency
    if len(part) * STEP_MHZ < 0.6 or base[end] >= 350 or end >= 0.8 * max(piece):
        return None
    begin, lowest = min(part), min(part.values())
    if (
        (begin - end) * STEP_MHZ > 0.8
        or not -80 <= part[begin] - base[end] <= 200
        or lowest > min(base.values()) + 180
    ):
        return None
    top = np.median([part[i] for i in sorted(part)[-3:]])
    goes_up = len(part) * STEP_MHZ >= 1.5 and top - lowest >= 50
    comes_down = _slope(part, False) < -30
    return part if goes_up or comes_down else None


def _fits(base: dict, piece: dict, join_mhz: float) -> bool:
    """Whether a piece goes on at the same height across a blocked band."""
    lo, hi, a, b = min(base), max(base), min(piece), max(piece)
    up = (
        a > hi
        and (a - hi) * STEP_MHZ <= join_mhz
        and -30 <= piece[a] - base[hi] <= 80
        # a trace that went up at its end is over
        and not (_slope(base, True) > 150 and _slope(piece, False) < 60)
    )
    down = b < lo and (lo - b) * STEP_MHZ <= join_mhz and abs(piece[b] - base[lo]) <= 80
    return up or down


def _join(base: dict, rest: list[dict], join_mhz: float) -> dict:
    """Add the pieces above a cusp, and those on the other side of a blocked band."""
    while True:
        for t in sorted(rest, key=len, reverse=True):
            new = _beyond_cusp(base, t)
            if new:
                break
        else:
            t = new = next((t for t in rest if _fits(base, t, join_mhz)), None)
        if new is None:
            return base
        base = {**base, **new}
        rest = [s for s in rest if s is not t]


def _cut_flat_end(out: np.ndarray) -> None:
    """At the critical frequency the trace goes up; what goes on flat is not ours."""
    at = np.flatnonzero(np.isfinite(out))
    usual = np.median(out[at])
    for c in at[3:-6]:
        b, a = at[(at > c - 5) & (at <= c)], at[(at > c) & (at <= c + 12)]
        if len(b) < 3 or len(a) < 6:
            continue
        # A long flat end lifts the median of the whole trace: also compare with the part
        # up to here. Not at an F1 cusp, which is lower, and the F2 trace after it goes
        # up. At night the whole trace is high, and a small step in it is not its end.
        end = at[at > c][-7:]
        over = len(end) < 7 or np.polyfit(end, out[end], 1)[0] / STEP_MHZ < 100
        high = out[c] >= max(400, np.median(out[at[at <= c]]) + 120)
        if out[c] < usual + 60 and not (high and over):
            continue
        rise = (out[c] - out[b[0]]) / ((c - b[0]) * STEP_MHZ)
        after = abs(np.median(out[a][-3:]) - np.median(out[a][:3]))
        after /= (a[-1] - a[0]) * STEP_MHZ
        if rise > 200 and np.median(out[a]) > out[c] - 20 and after < 120:
            out[c + 1 :] = np.nan
            return


def _cut_x_mode(out: np.ndarray, half_gyro_mhz: float) -> None:
    """The X mode shows the same trace again, half a gyrofrequency higher."""
    shift = int(round(half_gyro_mhz / STEP_MHZ))
    at = np.flatnonzero(np.isfinite(out))
    for c in at[at > at[0] + 2 * shift]:
        before = out[max(0, c - 6) : c]
        if np.isfinite(before).any() and np.nanmax(before) - out[c] >= 30:
            q = at[at >= c]
            same = abs(out[q] - out[q - shift])
            if (
                np.isfinite(same).sum() >= 4
                and np.nanmedian(same) < 12
                and (at[-1] - c) * STEP_MHZ < 1.5 * half_gyro_mhz
            ):
                out[c:] = np.nan
                return


def select_first_echo(
    pieces: list[tuple[np.ndarray, np.ndarray]],
    size: int,
    height_km: np.ndarray,
    gyro_mhz: float = 1.3,
    height_offset_km: float = 0.0,
    join_mhz: float = 1.5,
) -> np.ndarray:
    """Keep the trace that went up once, from the own transmitter, in the O mode.

    It begins at the lowest frequencies. Second echoes go, pieces on both sides of a
    blocked band or of the cusp of a lower layer are joined, and the trace stops where it
    turns from steep to flat.

    Args:
        pieces: Pieces from :func:`find_traces`.
        size: Number of frequencies of the image.
        height_km: Heights that the height indices point to.
        gyro_mhz: Electron gyrofrequency.
        height_offset_km: Height offset of the sounder.
        join_mhz: Widest gap to join across.

    Returns:
        Virtual height for each frequency of the image; nan elsewhere.
    """
    out = np.full(size, np.nan)
    if not pieces:
        return out
    every = [dict(zip(i.tolist(), height_km[j].tolist())) for i, j in pieces]
    keep = _without_second_echoes(every, height_offset_km)
    keep = [t for t in keep if len(t) * STEP_MHZ >= 0.5] or [max(every, key=len)]
    base = _first_piece(keep)
    base = _join(base, [t for t in keep if t is not base], join_mhz)
    for i, v in base.items():
        out[i] = v
    _cut_flat_end(out)
    _cut_x_mode(out, gyro_mhz / 2)
    return out


def strongest_echo(
    echoes: EchoGrid, height_km: np.ndarray, near_km: float = 10.0
) -> np.ndarray:
    """Move a trace to the strongest echo beside it.

    Args:
        echoes: The echoes.
        height_km: Height of the trace at each frequency of the sounder; nan: none.
        near_km: Largest distance from the trace.

    Returns:
        Height of the strongest echo at each frequency; nan where none is near.
    """
    out = np.full(len(height_km), np.nan)
    k, db = echoes.height_km, echoes.amplitude_db
    for i in np.flatnonzero(np.isfinite(height_km)):
        q = np.flatnonzero((abs(k - height_km[i]) <= near_km) & (db[i] > 0))
        if len(q):
            out[i] = k[q][db[i][q] == db[i][q].max()].mean()
    return out


def trace_ionogram(
    echoes: EchoGrid,
    *,
    gyro_mhz: float = 1.3,
    height_offset_km: float = 0.0,
    height_range_km: tuple[float, float] = F_RANGE_KM,
) -> IonogramTrace:
    """Follow the F-region trace of one ionogram: image, OpenCV, physics, Viterbi.

    Args:
        echoes: The echoes.
        gyro_mhz: Electron gyrofrequency at about 250 km.
        height_offset_km: Height offset of the sounder. It only helps to recognise
            second echoes; the heights of the trace stay as in the file.
        height_range_km: Lowest and highest virtual height of the trace.

    Returns:
        The trace and the cleaned image.
    """
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the images are small: more threads only cost time
    try:
        image, mhz, km, seen = ionogram_image(echoes)
        line = weaken_x_mode(clean_image(image), mhz, km, gyro_mhz)
        use = (km >= height_range_km[0]) & (km <= height_range_km[1])
        line[:, use] = weaken_upper_lines(line[:, use])
    finally:
        cv2.setNumThreads(threads)
    pieces = find_traces(line[:, use], seen)
    h = select_first_echo(pieces, len(mhz), km[use], gyro_mhz, height_offset_km)
    f = echoes.frequency_mhz
    i = np.round((f - mhz[0]) / STEP_MHZ).astype(int)
    h = h[np.clip(i, 0, len(mhz) - 1)]
    return IonogramTrace(f, strongest_echo(echoes, h), line, mhz, km)
