"""From the echoes to lines: the ionogram as an image, cleaned with OpenCV and physics.

The image has one physical grid, 0.05 MHz x 5 km, whatever the steps of the sounder
are. Its first axis is the frequency, its second the height.
"""

from __future__ import annotations

import cv2
import numpy as np

from pynasonde.digisonde.scaler.vision.grid import EchoGrid

STEP_MHZ, STEP_KM = 0.05, 5.0
FREQUENCIES_MHZ = np.arange(1.0, 20.0, STEP_MHZ)


def _ones(frequency: int, height: int) -> np.ndarray:
    return np.ones((frequency, height), np.uint8)


def ionogram_image(
    echoes: EchoGrid, height_range_km: tuple[float, float] = (80.0, 800.0)
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Put an ionogram on the physical grid.

    Args:
        echoes: The echoes.
        height_range_km: Lowest and highest virtual height of the image.

    Returns:
        Image (0 to 1), frequencies (MHz), heights (km), and whether each frequency was
        measured.
    """
    f, k, db = echoes.frequency_mhz, echoes.height_km, echoes.amplitude_db
    grid = FREQUENCIES_MHZ
    high = np.arange(*height_range_km, STEP_KM)
    strong = np.percentile(db[db > 0], 90) if (db > 0).any() else 1.0
    x = np.where(db > 0, 0.4 + 0.6 * np.clip(db / strong, 0, 1), 0).astype(np.float32)
    j = np.round((k - high[0]) / STEP_KM).astype(int)
    use = (j >= 0) & (j < len(high))
    y = np.zeros((len(f), len(high)), np.float32)
    np.maximum.at(y.T, j[use], x[:, use].T)
    if len(f) < 2 or np.median(np.diff(f)) <= 1.3 * STEP_MHZ:
        i = np.round((f - grid[0]) / STEP_MHZ).astype(int)
        use = (i >= 0) & (i < len(grid))
        out = np.zeros((len(grid), len(high)), np.float32)
        seen = np.zeros(len(grid), bool)
        np.maximum.at(out, i[use], y[use])
        seen[i[use]] = echoes.sent[use]
    else:  # a coarse sounder: in between, the line from one frequency to the next
        at = np.interp(grid, f, np.arange(len(f)), left=-1, right=-1)
        at = at.astype(np.float32)
        across = np.tile(np.arange(len(high), dtype=np.float32), (len(grid), 1))
        down = np.repeat(at[:, None], len(high), 1)
        out = cv2.remap(y, across, down, cv2.INTER_LINEAR, borderValue=0)
        sent = np.interp(grid, f, echoes.sent.astype(float), left=0, right=0)
        seen = (at >= 0) & (sent > 0.5)
    return out, grid, high, seen


def line_kernels(
    size: int = 15, width: float = 1.0, angles: int = 12
) -> list[np.ndarray]:
    """Filters for short bright lines with dark sides.

    Args:
        size: Length of each side in pixels.
        width: Width of the line in pixels.
        angles: Number of angles over half a turn.

    Returns:
        One kernel for each angle; each gives 1 on a full line of strength 1.
    """
    r = np.arange(size) - size // 2
    a, b = np.meshgrid(r, r, indexing="ij")
    out = []
    for t in np.arange(angles) * np.pi / angles:
        along = a * np.cos(t) + b * np.sin(t)
        across = -a * np.sin(t) + b * np.cos(t)
        bright = np.exp(-0.5 * (across / width) ** 2)
        dark = 0.5 * np.exp(-0.5 * (across / (2 * width)) ** 2)
        k = np.exp(-0.5 * (along / 3.0) ** 2) * (bright - dark)
        out.append((k / (k * (abs(across) <= 0.5)).sum()).astype(np.float32))
    return out


_LINES = line_kernels()


def clean_image(image: np.ndarray) -> np.ndarray:
    """Keep lines; remove interference and specks.

    Tall vertical lines (250 km at one frequency) are interference. Filters at twelve
    angles bring out thin lines, and connected parts that are small both ways go.

    Args:
        image: Image from :func:`ionogram_image`.

    Returns:
        Strength of the lines, 0 to about 1, and 0 where no line is.
    """
    on = (image > 0).astype(np.uint8)
    closed = cv2.morphologyEx(on, cv2.MORPH_CLOSE, _ones(1, 5))
    tall = cv2.morphologyEx(closed, cv2.MORPH_OPEN, _ones(1, 50))
    x = np.where(tall > 0, 0, image)
    x[(x > 0).mean(1) > 0.2] = 0
    every = np.array(
        [cv2.filter2D(x, -1, k, borderType=cv2.BORDER_CONSTANT) for k in _LINES]
    )
    line, angle = every.max(0), every.argmax(0) * 180 / len(_LINES)
    line = np.where(x > 0, line, np.minimum(line, 0.3))
    mask = (line > 0.22).astype(np.uint8)
    _, label, stat, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(mask, _ones(3, 3)), connectivity=8
    )
    small = (stat[:, cv2.CC_STAT_HEIGHT] * STEP_MHZ < 0.35) & (
        stat[:, cv2.CC_STAT_WIDTH] * STEP_KM < 50
    )
    small[0] = True
    line = np.where(small[label] | (mask == 0), 0, line).astype(np.float32)
    return keep_inner_edge(line, (line > 0) & (abs(angle - 90) <= 40))


def keep_inner_edge(
    line: np.ndarray, steep: np.ndarray, within_mhz: float = 1.0, less: float = 0.15
) -> np.ndarray:
    """Weaken steep lines that lie just above another one in frequency.

    Near a critical frequency the trace is steep and its true end is the inner edge;
    what follows at the same height is the X mode or spread F.

    Args:
        line: Strength of the lines.
        steep: Where the lines are steep.
        within_mhz: Distance over which the inner line counts.
        less: Factor for the weakened lines.

    Returns:
        Strength of the lines.
    """
    s = cv2.morphologyEx(steep.astype(np.uint8), cv2.MORPH_OPEN, _ones(1, 3))
    wide = int(round(within_mhz / STEP_MHZ))
    reach = cv2.dilate(s, _ones(1, 3)).astype(np.float32)
    count = np.cumsum(np.pad(reach, ((wide + 1, 0), (0, 0))), axis=0)
    i = np.arange(len(line))
    left = count[i + wide + 1 - 3] - count[i]  # up to three columns below
    return np.where((left > 0) & (s > 0), less * line, line)


def weaken_x_mode(
    line: np.ndarray,
    frequency_mhz: np.ndarray,
    height_km: np.ndarray,
    gyro_mhz: float,
    less: float = 0.1,
    lift_km: tuple[float, float] = (15.0, 180.0),
) -> np.ndarray:
    """Weaken lines that are the X mode of another one.

    The X mode shows the O trace again at a higher frequency, fo^2 = fx^2 - fx fH. A
    line is taken as X if a line has the same height at fo and the O trace has already
    gone higher between fo and fx.

    Args:
        line: Strength of the lines.
        frequency_mhz: Frequencies of the image.
        height_km: Heights of the image.
        gyro_mhz: Electron gyrofrequency.
        less: Factor for the weakened lines.
        lift_km: How much higher the O trace must be.

    Returns:
        Strength of the lines.
    """
    on = cv2.dilate((line > 0).astype(np.uint8), _ones(3, 3)) > 0
    fo = np.sqrt(np.maximum(frequency_mhz**2 - frequency_mhz * gyro_mhz, 0))
    i = np.round((fo - frequency_mhz[0]) / STEP_MHZ).astype(int)
    a, b = int(lift_km[0] / STEP_KM), int(lift_km[1] / STEP_KM)
    total = np.pad(line > 0, ((1, 0), (1, 0))).astype(np.int32).cumsum(0).cumsum(1)
    n, m = line.shape
    lo, hi = np.minimum(np.arange(m) + a, m), np.minimum(np.arange(m) + b, m)
    hi = np.minimum(hi, np.searchsorted(height_km, 1.7 * height_km))
    hi = np.maximum(hi, lo)
    x = np.zeros((n, m), bool)
    for c in np.flatnonzero(i >= 0):
        upper = total[c + 1, hi] - total[c + 1, lo]
        box = upper - total[i[c] + 1, hi] + total[i[c] + 1, lo]
        x[c] = on[i[c]] & (box >= 3) & (line[c] > 0)
    return np.where(x, less * line, line)


def weaken_upper_lines(
    line: np.ndarray, less: float = 0.25, apart_km: float = 70.0
) -> np.ndarray:
    """Weaken lines that have another one well below them at the same frequency.

    The first echo is the lowest; above it lie second echoes and distant transmitters.

    Args:
        line: Strength of the lines.
        less: Factor for the weakened lines.
        apart_km: Smallest distance between the two lines.

    Returns:
        Strength of the lines.
    """
    near = cv2.dilate((line > 0.1).astype(np.uint8), _ones(3, 1))
    under = np.cumsum(near, axis=1)
    s = int(round(apart_km / STEP_KM))
    below = np.zeros_like(under)
    below[:, s:] = under[:, :-s]
    return np.where(below > 0, less * line, line)
