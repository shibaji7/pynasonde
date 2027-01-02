"""Open Digisonde files of Boulder (BC840) on the day of the 8 April 2024 eclipse.

The files are in the public archive of NOAA's National Centers for Environmental
Information (NCEI). The other examples call :func:`download`; files that are already
there are not fetched again. To get the whole day (16 MB):

    python examples/digisonde/boulder.py

Set ``BOULDER_DIR`` to keep the files somewhere else than ``tmp/BC840_2024099``.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://www.ngdc.noaa.gov/ionosonde/data/BC840/2024/individual/099"
FOLDER = {"MMM": "ionogram", "SAO": "scaled"}
SOURCE = "NOAA/NCEI"
DAY = dt.datetime(2024, 4, 8)
LAT, LON = 40.0, -105.3
# the shadow at the ground (UT hours); 64 % of the Sun was covered at the maximum
ECLIPSE_START, ECLIPSE_MAX, ECLIPSE_END = 17.47, 18.67, 19.88
HEIGHT_OFFSET_KM = 11.1  # the heights in these raw ionograms are too high by this


def _read(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as answer:
        return answer.read()


def download(kind: str = "MMM", first: float = 0.0, last: float = 24.0) -> list[str]:
    """Download the files between two UT hours.

    Args:
        kind: ``MMM`` (raw ionograms) or ``SAO`` (values that ARTIST scaled).
        first: First hour.
        last: Last hour, not included.

    Returns:
        Sorted paths of the files.
    """
    folder = Path(os.environ.get("BOULDER_DIR", "tmp/BC840_2024099")) / kind
    folder.mkdir(parents=True, exist_ok=True)
    listing = folder / "files.txt"
    if not listing.exists():
        page = _read(f"{URL}/{FOLDER[kind]}/").decode("latin-1")
        names = sorted(set(re.findall(rf"BC840_2024099\d{{6}}\.{kind}", page)))
        listing.write_text("\n".join(names))
    names = [
        n
        for n in listing.read_text().split()
        if first <= int(n[13:15]) + int(n[15:17]) / 60 < last
    ]

    def fetch(name: str) -> str:
        path = folder / name
        if not path.exists():
            part = path.with_suffix(".part")
            part.write_bytes(_read(f"{URL}/{FOLDER[kind]}/{name}"))
            part.rename(path)
        return str(path)

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(fetch, names))


if __name__ == "__main__":
    for kind in FOLDER:
        print(kind, len(download(kind)), "files")
