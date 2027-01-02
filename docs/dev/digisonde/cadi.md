# CADI

`pynasonde.digisonde.cadi` — reads the MD2 and MD4 files of CADI sounders: the detections, the signal
of each receiver, and echoes with O and X mode, direction and Doppler velocity.

| Product | What is in a row | Needs |
|---------|------------------|-------|
| `"raw"` | one detection, with I and Q of each receiver | the file |
| `"products"` | the same, with power, phase and coherence | the file |
| `"interferometry"` | one pair of receivers of a detection | position, size and orientation of the array |
| `"echoes"` | one echo: mode, direction, position and Doppler velocity | position, size and orientation of the array |

```python
from pynasonde.digisonde.cadi import CadiExtractor

detections = CadiExtractor.load_CADI_files(folders=["path/to/CADI/"], product="products")

echoes = CadiExtractor.extract_CADI(
    "path/to/file.md4",
    product="echoes",
    lat=40.0,
    lon=0.0,
    diagonal_m=40.0,
    orientation_deg=0.0,
)
```

Give `fft_size` and `pulse_rate_hz` to get Doppler frequencies and velocities; without them they are
empty. [`CadiIonogram`](digi_plots.md) draws the ionograms.

## Extractor

```{eval-rst}
.. automodule:: pynasonde.digisonde.cadi.extractor
   :members:
```

## Echoes and interferometry

```{eval-rst}
.. automodule:: pynasonde.digisonde.cadi.echo
   :members:
```

## File reader

```{eval-rst}
.. automodule:: pynasonde.digisonde.cadi.reader
   :members:
```
