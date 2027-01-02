# Scaler — vision

<span class="api-badge api-class">C</span> <span class="api-badge api-func">F</span>
`pynasonde.digisonde.scaler.vision`

Scales foE, foF1, foF2, hmE, hmF1, hmF2 and MUF(3000) through a day from raw ionograms,
with OpenCV, a Viterbi search and ionospheric physics. There is no training data and no
setting for a station.

!!! note "Install"
    `pip install "pynasonde[digisonde-scaler]"`

## Steps

| Step | What | Function |
|------|------|----------|
| Read | O-mode echoes above the usual level of each frequency; oblique soundings go | `read_echo_grid`, `echo_grid_from_dataframe` |
| Image | One grid, 0.05 MHz x 5 km, for every sounder | `ionogram_image` |
| OpenCV | Tall vertical lines and specks go, thin lines stand out | `clean_image` |
| Physics | X mode, outer edges of steep lines and upper lines count less | `weaken_x_mode`, `weaken_upper_lines` |
| Viterbi | Best paths, which may begin and end anywhere | `viterbi_path`, `find_traces` |
| First echo | Second echoes go, pieces across blocked bands are joined | `select_first_echo` |
| Critical frequencies | Evidence for every possible value | `foe_evidence`, `fof1_evidence`, `fof2_evidence` |
| Day | Best path of each value in time | `path_through_time` |
| True heights | Bounded least squares with the magnetic field | `invert_trace` |
| MUF(3000) | Standard curve of the URSI handbook, largest value along the trace | `muf3000` |

`trace_ionogram` does the steps from image to first echo, `scale_day` all of them.

## Use

```python
from pathlib import Path

from pynasonde.digisonde.scaler.vision import gyro_and_dip, scale_day

gyro, dip = gyro_and_dip(40.0, 0.0, 2024.5)  # needs PyIRI; or give your own values
day = scale_day(
    sorted(Path("2024-07-01").glob("*.RSF")),
    gyro_mhz=gyro,
    dip_deg=dip,
    lat_deg=40.0,
    lon_deg=0.0,
    height_offset_km=0.0,  # the height offset of your sounder
)
certain = day[day.good_F2]
```

## Know its limits

- On made-up ionograms with known values, foF2 is within 0.2 MHz in 98 % of the cases
  without spread F (600 cases), also with an X mode, a distant transmitter, a blocked
  band, interference or noise. **With spread F only about 20 % are**: foF2 is then often
  too high, and `good_F2` does not notice it.
- hmF2 comes out a few km too low (median 6 km on the same cases).
- Every critical frequency has a value at every time, also without echoes. Use the
  `good_*` columns.
- hmE is close to its prior value, 110 km, where the trace has few E echoes
  (`good_hmE`).
- MUF(3000) at Boulder on 8 April 2024 is within 3 % of ARTIST's value for 90 % of the
  quarter hours. Use `good_MUF`: without it the trace may end too early, and the real
  value may be higher.
- Measure the height offset of your sounder: for an echo that went up once and the same
  one that went up twice, it is 2 x first - second.

::: pynasonde.digisonde.scaler.vision.day
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - scale_day
            - gyro_and_dip

::: pynasonde.digisonde.scaler.vision.grid
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - EchoGrid
            - read_echo_grid
            - read_rsf_grid
            - read_mmm_grid
            - echo_grid_from_dataframe

::: pynasonde.digisonde.scaler.vision.image
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - ionogram_image
            - clean_image
            - keep_inner_edge
            - weaken_x_mode
            - weaken_upper_lines

::: pynasonde.digisonde.scaler.vision.trace
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - IonogramTrace
            - trace_ionogram
            - viterbi_path
            - find_traces
            - select_first_echo
            - strongest_echo

::: pynasonde.digisonde.scaler.vision.critical
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - foe_evidence
            - fof1_evidence
            - fof2_evidence
            - path_through_time
            - blocked_frequencies
            - simple_trace

::: pynasonde.digisonde.scaler.vision.heights
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - TrueHeights
            - invert_trace
            - muf3000
            - group_index

::: pynasonde.digisonde.scaler.vision.synthetic
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - make_ionogram
            - plasma_profile
            - virtual_heights
