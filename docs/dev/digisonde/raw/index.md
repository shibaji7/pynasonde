# Raw IQ Processing (pynasonde.digisonde.raw)

This section documents the raw IQ processing pipeline for DPS4D Digisonde recordings.

```{toctree}
:maxdepth: 1

raw_parse
iq_reader
raw_plots
```
## Quick start

```py
from pynasonde.digisonde.raw.raw_parse import process
import datetime as dt

program = {
    "Epoch": dt.datetime(2023, 10, 14, 16, 0, tzinfo=dt.timezone.utc),
    "ID": "DPS4D_Station0",
    "FFTMode": False,
    "rxTag": "ch0",
    "Save Phase": False,
    "Freq Stepping Law": "linear",
    "Lower Freq Limit": 2e6,
    "Upper Freq Limit": 15e6,
    "Coarse Freq Step": 30e3,
    "Number of Fine Steps": 1,
    "Fine Freq step": 5e3,
    "Fine Multiplexing": False,
    "Inter-Pulse Period": 10e-3,
    "Number of Integrated Repeats": 8,
    "Interpulse Phase Switching": False,
    "Wave Form": "16-chip complementary",
    "Polarization": "O and X",
}
process(program, dir_iq="path/to/iq/", out_dir="out/")
```
