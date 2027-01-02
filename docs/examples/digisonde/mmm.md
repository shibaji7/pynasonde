# MMM: ModMax Ionogram

<div class="hero">
  <h3>Read and Draw an MMM File</h3>
  <p>
    Read a <code>.MMM</code> (ModMax) file with its modes and Doppler channels, and draw
    the ionogram.
  </p>
</div>

This page explains `examples/digisonde/mmm.py`.

!!! note "Data"
    The files of Boulder (BC840) on 8 April 2024 come from the public archive of
    [NOAA/NCEI](https://www.ngdc.noaa.gov/ionosonde/data/BC840/2024/individual/099/).
    The script downloads them once into `tmp/BC840_2024099`; set `BOULDER_DIR` to use
    another folder. The eclipse lasted from 17:28 to 19:53 UT there, with 64 % of the
    Sun covered at 18:40 UT.

An MMM file holds only the strongest echo over all Doppler channels at each frequency and
height. Of each byte,

- the upper bits are the amplitude,
- bit 3 is the mode (`0` = O, `1` = X),
- bits 2 to 0 are the Doppler channel (0 to 7).

## Steps

1. `ModMaxExtractor` reads the file. `.to_pandas()` has the columns `frequency_mhz`,
   `range_km`, `amplitude_dB`, `polarization` and `doppler_channel`.
2. The noise differs from frequency to frequency. The script takes the usual amplitude of
   each frequency as its noise, and keeps echoes at least 12 dB above it.
3. It draws both modes together, and then side by side.

## Run

```bash
python examples/digisonde/mmm.py

# your own file
MMM_FILE=/path/to/file.MMM python examples/digisonde/mmm.py
```

## Output Figures

<figure markdown>
![Ionogram of Boulder near the maximum of the eclipse](../figures/mmm_ionogram.png)
<figcaption>Ionogram of Boulder near the maximum of the eclipse</figcaption>
</figure>

<figure markdown>
![The same sounding, O and X mode](../figures/mmm_ionogram_OX.png)
<figcaption>The same sounding, O and X mode</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/mmm.py"
```

## Related Files

- `examples/digisonde/mmm.py`
- `examples/digisonde/boulder.py`
- `pynasonde/digisonde/parsers/mmm.py`
- `pynasonde/digisonde/datatypes/mmmdatatypes.py`

## See Also

- [The Eclipse at Boulder](boulder_eclipse.md)
- [RSF Parse and Inspect](rsf.md)
- [MMM API Reference](../../dev/digisonde/parsers/mmm.md)
