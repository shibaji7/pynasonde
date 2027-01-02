# The 8 April 2024 Eclipse at Boulder

<div class="hero">
  <h3>From Raw Ionograms to Layer Values</h3>
  <p>
    Download the raw ionograms of a day, scale foE, foF1, foF2, hmE, hmF1 and hmF2 from
    them, and compare the values with those of ARTIST.
  </p>
</div>

This page explains `examples/digisonde/boulder_eclipse_2024.py`.

!!! note "Data"
    The files of Boulder (BC840) on 8 April 2024 come from the public archive of
    [NOAA/NCEI](https://www.ngdc.noaa.gov/ionosonde/data/BC840/2024/individual/099/).
    The script downloads them once into `tmp/BC840_2024099`; set `BOULDER_DIR` to use
    another folder. The eclipse lasted from 17:28 to 19:53 UT there, with 64 % of the
    Sun covered at 18:40 UT.

## Steps

1. `boulder.download("MMM")` fetches the raw ionograms, one every five minutes.
2. `read_echo_grid` reads each file, and `scale_day` scales the day with OpenCV, a Viterbi
   search and physics ([how it works](vision_scaler.md)). The settings are the standard
   ones; nothing is tuned to this station or to ARTIST.
3. `SaoExtractor` reads the values that ARTIST scaled at the station.
4. `plot_day_comparison` draws both, and `plot_ionogram_steps` shows how the trace is found
   near the maximum of the eclipse.

The heights in these raw ionograms are 11.1 km too high, so the script passes this offset.

## What the day shows

foE and foF1 follow the Sun and drop during the eclipse, lowest near 18:45 UT. hmF2 rises.
foF2 hardly changes, because the F2 layer reacts slowly. ARTIST has few foF1 values; the
new scaler fills most of the gap.

## Run

```bash
python examples/digisonde/boulder_eclipse_2024.py
```

## Output Figures

<figure markdown>
![Layer values at Boulder on 8 April 2024; the eclipse is shaded](../figures/boulder_eclipse_day.png)
<figcaption>Layer values at Boulder on 8 April 2024; the eclipse is shaded</figcaption>
</figure>

<figure markdown>
![From the raw ionogram to the layers, near the maximum of the eclipse](../figures/boulder_eclipse_steps.png)
<figcaption>From the raw ionogram to the layers, near the maximum of the eclipse</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/boulder_eclipse_2024.py"
```

## Related Files

- `examples/digisonde/boulder_eclipse_2024.py`
- `examples/digisonde/boulder.py`
- `pynasonde/digisonde/scaler/vision.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [Day Scaling](vision_scaler.md)
- [MMM Ionogram](mmm.md)
- [SAO Height Profiles and F2](sao.md)
