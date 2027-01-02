"""Write made-up RSF and MMM files for the tests (not collected by pytest)."""

import numpy as np


def _bcd(value: int) -> int:
    return (int(value) // 10 << 4) + int(value) % 10


def write_rsf(path, mhz, amplitude_db, *, tx="AAA", mode=3, code=None, noise=9):
    """Write echoes at 80 km + 5 km x 128 heights; amplitudes in steps of 3 dB."""
    head = np.zeros(60, np.uint8)
    head[:11] = [7, 60, 1, 0x30, 0x00, 0x32, 0x02, 0x01, 0x12, 0x34, 0x56]
    head[11:14], head[14:17] = list(b"AAA"), list(tx.encode())
    head[35], head[36], head[37] = 0x00, 0x80, 0x05
    head[38], head[39] = 0x01, 0x28
    code = np.full(len(mhz), 2) if code is None else code
    groups = np.zeros((int(np.ceil(len(mhz) / 15)) * 15, 6 + 256), np.uint8)
    for n, (f, row) in enumerate(zip(mhz, amplitude_db)):
        groups[n, 0] = mode << 4
        groups[n, 1], groups[n, 2] = _bcd(f), _bcd(round(f * 100) % 100)
        groups[n, 3], groups[n, 5] = int(code[n]) << 4, _bcd(noise)
        groups[n, 6::2] = (np.round(row / 3).astype(int) << 3).astype(np.uint8)
    _write(path, head, groups.reshape(-1, 15 * 262))


def write_mmm(path, mhz, amplitude_db, *, x_mode=None):
    """Write echoes at 60 km + 5 km x 128 heights; amplitudes in steps of 6 dB."""
    head = np.zeros(60, np.uint8)
    head[3:14] = [3, 0, 0, 3, 2, 1, 2, 3, 4, 5, 6]
    head[56], head[57] = 1, 2
    x_mode = np.zeros(amplitude_db.shape, bool) if x_mode is None else x_mode
    groups = np.zeros((int(np.ceil(len(mhz) / 30)) * 30, 6 + 128), np.uint8)
    for n, (f, row) in enumerate(zip(mhz, amplitude_db)):
        groups[n, 1], groups[n, 2] = _bcd(f), _bcd(round(f * 100) % 100)
        level = (np.round(row / 6).astype(int) << 4) + np.where(x_mode[n], 0, 1)
        groups[n, 6:] = level.astype(np.uint8)
    _write(path, head, groups.reshape(-1, 30 * 134))


def _write(path, head, blocks):
    out = np.zeros((len(blocks), 4096), np.uint8)
    out[:, :60] = head
    out[:, 60 : 60 + blocks.shape[1]] = blocks
    path.write_bytes(out.tobytes())
