"""Write made-up RSF, SKY, DFT and DVL files.

There are no open files of these formats for Boulder, so the examples and the tests
make their own. The layers, the drift and all echoes are invented; only the file formats
are real. The station code ``XX000`` does not exist.

    python examples/digisonde/made_up_files.py    # writes to tmp/made_up
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

STATION = "XX000"
DAY = dt.datetime(2030, 6, 1)
FOLDER = Path("tmp/made_up")
GYRO_MHZ = 1.3


def _bcd(value: int) -> int:
    return (int(value) // 10 << 4) + int(value) % 10


def _path(folder: Path | str, time: dt.datetime, kind: str) -> Path:
    Path(folder).mkdir(parents=True, exist_ok=True)
    return Path(folder) / f"{STATION}_{time:%Y%j%H%M%S}.{kind}"


def _sun(time: dt.datetime) -> float:
    """Zero at night, one at noon."""
    return max(0.0, np.sin(np.pi * (time.hour + time.minute / 60 - 5) / 14))


def _echo_heights(mhz: np.ndarray, sun: float) -> np.ndarray:
    """Virtual heights (km) of an E and an F layer with parabolic profiles."""
    foE, foF2 = 1.6 + 1.8 * sun, 5.5 + 3.0 * sun

    def layer(x: np.ndarray, bottom: float, half: float) -> np.ndarray:
        return bottom + half * x / 2 * np.log((1 + x) / (1 - x))

    km = np.full(len(mhz), np.nan)
    low, high = mhz < 0.99 * foE, (mhz > 1.02 * foE) & (mhz < 0.995 * foF2)
    km[low] = layer(mhz[low] / foE, 95, 15)
    late = 10 * np.log((mhz[high] + foE) / (mhz[high] - foE))  # way through the E layer
    km[high] = layer(mhz[high] / foF2, 210 - 20 * sun, 85) + late
    return km


def write_rsf(folder: Path | str = FOLDER, time: dt.datetime | None = None) -> Path:
    """Write an ionogram with O and X mode, and weak echoes from the side."""
    time = time or DAY + dt.timedelta(hours=12)
    rng = np.random.default_rng(int(time.timestamp()) % 2**32)
    sun = _sun(time)
    km = 80.0 + 5.0 * np.arange(128)
    mhz = np.arange(1.0, 12.0, 0.05)
    o_db = np.zeros((len(mhz), len(km)))
    for times, level in ((1, 48), (2, 33)):  # first and second echo
        away = km - times * _echo_heights(mhz, sun)[:, None]
        pulse = level + rng.normal(0, 3, (len(mhz), 1)) - (away / 2.5) ** 2
        pulse[rng.random(len(mhz)) < 0.07] = 0
        o_db = np.fmax(o_db, pulse)
    o_db[(o_db < 12) | np.isnan(o_db)] = 0
    dots = rng.random(o_db.shape) < 0.002
    o_db[dots] = rng.uniform(12, 24, dots.sum())
    wave = -GYRO_MHZ / 2 + np.sqrt(GYRO_MHZ**2 / 4 + mhz**2)  # O mode at that height
    x_db = o_db[np.abs(mhz[None, :] - wave[:, None]).argmin(1)] - 6
    x_db[wave < 1.9 + 1.8 * sun] = 0

    def packed(db: np.ndarray) -> np.ndarray:
        doppler = np.where(rng.random(db.shape) < 0.5 + 0.3 * np.sin(6 * sun), 5, 2)
        side = np.zeros(db.shape, int)
        for code in range(1, 6):  # NE, SE, S, SW, NW
            far = 90 + 50 * code * (0.4 + 0.6 * sun) + 12 * rng.normal()
            rise = np.sqrt(km**2 + far**2)
            at = np.abs(rise[:, None] - km[None, :]).argmin(1)
            weak = np.zeros_like(db)
            keep = (km > 190) & (rise < km[-1])
            weak[:, at[keep]] = db[:, keep] - 15
            weak[rng.random(db.shape) < 0.93] = 0
            side[weak > db] = code
            db = np.maximum(db, weak)
        out = np.zeros((len(db), 256), np.uint8)
        level = np.clip(np.round(db / 3), 0, 31).astype(int)
        out[:, 0::2] = (level << 3) + np.where(level > 0, doppler, 0)
        out[:, 1::2] = (rng.integers(0, 32, db.shape) << 3) + side
        return out

    groups = np.zeros((int(np.ceil(2 * len(mhz) / 15)) * 15, 262), np.uint8)
    for first, (mode, db) in enumerate(((3, o_db), (2, x_db))):
        part = groups[first : 2 * len(mhz) : 2]
        part[:, 0] = mode << 4
        part[:, 1] = [_bcd(f) for f in mhz]
        part[:, 2] = [_bcd(round(f * 100) % 100) for f in mhz]
        part[:, 3], part[:, 5] = 2 << 4, _bcd(9)
        part[:, 6:] = packed(db)

    head = np.zeros(60, np.uint8)
    doy = time.timetuple().tm_yday
    head[:3] = [7, 60, 1]
    day = (time.year % 100, doy // 100, doy % 100, time.month, time.day)
    head[3:11] = [_bcd(v) for v in (*day, time.hour, time.minute, time.second)]
    head[11:17] = list(b"000000")
    head[35:40] = [0x00, 0x80, 0x05, 0x01, 0x28]  # from 80 km, 5 km steps, 128 heights
    blocks = np.zeros((len(groups) // 15, 4096), np.uint8)
    blocks[:, :60] = head
    blocks[:, 60 : 60 + 15 * 262] = groups.reshape(-1, 15 * 262)
    path = _path(folder, time, "RSF")
    path.write_bytes(blocks.tobytes())
    return path


def write_sky(folder: Path | str = FOLDER, time: dt.datetime | None = None) -> Path:
    """Write echo directions of a layer that drifts to the north-east."""
    time = time or DAY + dt.timedelta(hours=16)
    rng = np.random.default_rng(int(time.timestamp()) % 2**32)
    lines = []
    for mhz in np.arange(4.0, 6.0, 0.1):
        lines.append(f"  1  5.1 {time:%y%j%H%M%S}FFFE  2 5   4 16350")
        for n in (1, 2):
            count = int(rng.integers(3, 9))
            x, y = rng.normal(0.4, 0.9, count), rng.normal(-0.3, 0.9, count)
            doppler = np.round(4 * (x + y) + rng.normal(0, 1.2, count)).astype(int)
            level = rng.integers(9, 25, count)
            km = 220 + 8 * (mhz - 4) + 2.5 * n
            lines.append(
                f"    {n}  40.0 {mhz:7.4f} {km:5.1f} 18  0 {level.max():2d} "
                f"{count:2d}  7  7  0"
            )
            lines.append("    " + "".join(f"{v:5.1f}" for v in y))
            lines.append("    " + "".join(f"{v:5.1f}" for v in x))
            for row in (level, doppler, rng.integers(0, 8, count)):
                lines.append("    " + "".join(f"{v:5d}" for v in row))
    path = _path(folder, time, "SKY")
    path.write_text("\n".join(lines) + "\n")
    return path


def write_dft(folder: Path | str = FOLDER, time: dt.datetime | None = None) -> Path:
    """Write Doppler spectra of a layer that moves up."""
    time = time or DAY + dt.timedelta(hours=16)
    rng = np.random.default_rng(int(time.timestamp()) % 2**32)
    bins = np.arange(128) - 64
    out = np.zeros((8, 16, 2, 128), np.uint8)
    bits = np.zeros(16 * 128, np.uint8)

    def put(start: int, *digits: int) -> None:
        for n, digit in enumerate(digits):
            for k in range(4):  # lowest bit first
                bits[start + 4 * n + k] = digit >> k & 1

    def digits(text: str) -> list[int]:
        return [int(c) for c in text]

    put(0, 10, *digits(f"{time:%y%j%H%M%S}"))
    put(72, 2, 1, *digits("500000"))  # 10 km steps
    put(152, 7)  # from 150 km
    for n, block in enumerate(out):
        for k, (amplitude, phase) in enumerate(block):
            strong = 95 * np.exp(-(((k - 6 - n / 4) / 3.0) ** 2))
            line = strong * np.exp(-(((bins - 9 - k / 2) / 3.5) ** 2))
            noise = np.abs(rng.normal(0, 9, 128))
            amplitude[:] = np.clip(line + noise, 0, 127).astype(np.uint8) << 1
            phase[:] = rng.integers(0, 256, 128)
        block[:, 0] |= bits.reshape(16, 128)
    path = _path(folder, time, "DFT")
    path.write_bytes(out.tobytes())
    return path


def write_dvl(folder: Path | str = FOLDER, time: dt.datetime | None = None) -> Path:
    """Write one drift velocity (m/s) of a day with a smooth drift."""
    time = time or DAY + dt.timedelta(hours=16)
    rng = np.random.default_rng(int(time.timestamp()) % 2**32)
    turn = 2 * np.pi * (time.hour + time.minute / 60) / 24
    vx = 35 * np.cos(turn) + rng.normal(0, 6)
    vy = 45 * np.sin(turn) + rng.normal(0, 6)
    vz = 7 * np.sin(2 * turn) + rng.normal(0, 2)
    az, vh = np.degrees(np.arctan2(vy, vx)) % 360, np.hypot(vx, vy)
    low = 300 - 45 * _sun(time) + rng.normal(0, 5)
    path = _path(folder, time, "DVL")
    path.write_text(
        f"DVL 1 0 {STATION} 40.0 0.0 {time:%Y-%m-%d} {time:%j} {time:%H:%M:%S} "
        f"{vx:.2f} 5.0 {vy:.2f} 5.0 {az:.1f} 8.0 {vh:.2f} 5.0 {vz:.2f} 1.5 "
        f"GEO {low:.1f} {low + 40:.1f} 4.0 6.0\n"
    )
    return path


def write_day(kind: str, folder: Path | str = FOLDER, minutes: int = 15) -> list[str]:
    """Write the files of a whole day and return their paths.

    Args:
        kind: ``RSF``, ``SKY``, ``DFT`` or ``DVL``.
        folder: Where the files go, in a folder of their kind.
        minutes: Time between two files.
    """
    write = dict(RSF=write_rsf, SKY=write_sky, DFT=write_dft, DVL=write_dvl)[kind]
    times = [DAY + dt.timedelta(minutes=m) for m in range(0, 24 * 60, minutes)]
    return [str(write(Path(folder) / kind, time)) for time in times]


if __name__ == "__main__":
    for kind in ("RSF", "SKY", "DFT", "DVL"):
        print(kind, len(write_day(kind, minutes=60)), "files")
