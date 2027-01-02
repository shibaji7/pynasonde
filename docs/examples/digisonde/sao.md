# SAO: Height Profiles and F2 Layer

<div class="hero">
  <h3>A Day of SAO Files</h3>
  <p>
    Load the <code>.SAO</code> files of a day, and draw the electron density over time and
    height and the F2 layer.
  </p>
</div>

This page explains `examples/digisonde/sao.py`.

!!! note "Data"
    The files of Boulder (BC840) on 8 April 2024 come from the public archive of
    [NOAA/NCEI](https://www.ngdc.noaa.gov/ionosonde/data/BC840/2024/individual/099/).
    The script downloads them once into `tmp/BC840_2024099`; set `BOULDER_DIR` to use
    another folder. The eclipse lasted from 17:28 to 19:53 UT there, with 64 % of the
    Sun covered at 18:40 UT.

## Steps

1. `SaoExtractor.load_SAO_files(..., func_name="height_profile")` reads all files of a
   folder in parallel. The table has the time, the height `th`, the plasma frequency `pf`
   and the electron density `ed`.
2. `func_name="scaled"` gives the scaled values instead, such as `foF2` and `hmF2`.
3. `SaoSummaryPlots.add_TS` draws the density, and `plot_TS` the values on two axes.

## Run

```bash
python examples/digisonde/sao.py
```

## Output Figures

<figure markdown>
![Electron density over Boulder on 8 April 2024](../figures/stack_sao_ne.png)
<figcaption>Electron density over Boulder on 8 April 2024</figcaption>
</figure>

<figure markdown>
![foF2 and hmF2 of the same day](../figures/stack_sao_F2.png)
<figcaption>foF2 and hmF2 of the same day</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/sao.py"
```

## Related Files

- `examples/digisonde/sao.py`
- `examples/digisonde/boulder.py`
- `pynasonde/digisonde/parsers/sao.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [SAO Isodensity and DFT Spectra](sao_dft.md)
- [The Eclipse at Boulder](boulder_eclipse.md)
- [DIGISONDE Format Guide: SAO](../../user/digisonde.md#standard-archiving-output-sao--saoxml-5)
- [SAO API Reference](../../dev/digisonde/parsers/sao.md)
