# Day Scaler for VIPIR (`pynasonde.vipir.analysis.echo_grid`)

The [OpenCV and Viterbi scaler](../../digisonde/scaler/vision.md) needs only the echoes of
an ionogram on even steps. These two functions make them from a VIPIR sounding, so that
foE, foF1, foF2, hmE, hmF1, hmF2 and MUF(3000) can be scaled as for a Digisonde.

Needs `pip install "pynasonde[vipir]"`.

## From RIQ files

```python
from pynasonde.digisonde.scaler.vision import scale_day
from pynasonde.vipir.analysis import echo_grid_from_riq
from pynasonde.vipir.riq.echo import EchoExtractor
from pynasonde.vipir.riq.parsers.read_riq import VIPIR_VERSION_MAP, RiqDataset

soundings = []
for file in files:
    riq = RiqDataset.create_from_file(
        file, unicode="latin-1", vipir_config=VIPIR_VERSION_MAP.configs[1]
    )
    echoes = EchoExtractor(
        riq.sct, riq.pulsets, snr_threshold_db=6, max_echoes_per_pulset=None
    ).extract()
    soundings.append(echo_grid_from_riq(echoes, height_offset_km=0))

day = scale_day(
    soundings, gyro_mhz=1.3, dip_deg=65, lat_deg=40, lon_deg=0, height_offset_km=0
)
```

`max_echoes_per_pulset=None` matters: by default the extractor keeps the five strongest
heights of a frequency, which often all belong to one pulse.

## From NGI files

```python
from pynasonde.vipir.analysis import echo_grid_from_ngi

soundings = [echo_grid_from_ngi(ds) for ds in source.datasets]
```

`source` is a `DataSource` after `load_data_sets()`.

## One ionogram

```python
from pynasonde.digisonde.digi_plots import plot_ionogram_steps
from pynasonde.digisonde.scaler.vision import trace_ionogram

trace = trace_ionogram(soundings[0], gyro_mhz=1.3)
fig = plot_ionogram_steps([soundings[0]], [trace], ["First sounding"])
fig.savefig("steps.png", dpi=170)
```

## What to know

- **Height offset.** A VIPIR often shows all heights too high by some kilometers. You can
  read the offset from the ionogram: if a layer is at height *a* and its second echo at
  *b*, the offset is 2*a* − *b*. Give it to both functions, since an error goes straight
  into hmF2.
- **Modes.** The sign of the polarization angle decides what the O mode is. Use
  `o_mode_sign=1` if the trace ends about half a gyrofrequency too high.
- **Strong sporadic E.** Its second echo looks like a flat F trace. It is taken away if it
  is at least 6 dB weaker than the first, but the trace of a single ionogram can still
  follow it. The values of `scale_day` rest on all soundings near a time.
- **Tested** on made-up soundings. NGI input has not been tried on real files yet.

## Functions

::: pynasonde.vipir.analysis.echo_grid
    options:
      members:
        - echo_grid_from_riq
        - echo_grid_from_ngi
      show_root_heading: true
      show_source: true
