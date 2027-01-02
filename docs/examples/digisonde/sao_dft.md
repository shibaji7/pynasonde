# SAO Isodensity Contours and DFT Doppler Spectra

<div class="hero">
  <h3>Isodensity, Waterfall and Spectra</h3>
  <p>
    Draw lines of equal plasma frequency through a day from SAO files, and the Doppler
    spectra of a DFT file.
  </p>
</div>

This page explains `examples/digisonde/sao_iso_dft_plots.py`.

!!! note "Data"
    The SAO files of Boulder (BC840) on 8 April 2024 come from the public archive of
    [NOAA/NCEI](https://www.ngdc.noaa.gov/ionosonde/data/BC840/2024/individual/099/).
    The script downloads them once into `tmp/BC840_2024099`; set `BOULDER_DIR` to use
    another folder. The eclipse lasted from 17:28 to 19:53 UT there, with 64 % of the
    Sun covered at 18:40 UT.

    The DFT file is made up by `examples/digisonde/made_up_files.py`, because the archive
    has none of Boulder. Set `DFT_FILE` to use your own.

## Steps

1. `SaoExtractor.load_SAO_files` reads the height profiles of the day.
   `SaoSummaryPlots.add_isodensity_contours` puts each profile on steps of 5 km, and draws
   the plasma frequency with a line at each MHz (like
   [Digisonde-Isodensity.gif](https://digisonde.com/images/Digisonde-Isodensity.gif)).
2. `DftExtractor` reads the DFT file. `.to_pandas()` has one row for each block, height and
   Doppler bin.
3. `SkySummaryPlots.plot_doppler_waterfall` takes the block with the strongest echo and
   draws all heights; `plot_doppler_spectra` draws one line per height.

!!! note "subplot_kw"
    `SkySummaryPlots` makes round axes for sky maps. Pass `subplot_kw={}` for the waterfall
    and the spectra.

## Heights in a DFT file

```
height_km = 80 + subcase_idx × height_resolution × 5
```

`height_resolution` is the 4-bit value of the header. The usual value 2 gives steps of
10 km.

## Run

```bash
python examples/digisonde/sao_iso_dft_plots.py
```

## Output Figures

<figure markdown>
![Lines of equal plasma frequency over Boulder on 8 April 2024](../figures/sao_isodensity.png)
<figcaption>Lines of equal plasma frequency over Boulder on 8 April 2024</figcaption>
</figure>

<figure markdown>
![Doppler spectra at all heights (made up)](../figures/dft_doppler_waterfall.png)
<figcaption>Doppler spectra at all heights (made up)</figcaption>
</figure>

<figure markdown>
![Doppler spectra of some heights (made up)](../figures/dft_doppler_spectra.png)
<figcaption>Doppler spectra of some heights (made up)</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/sao_iso_dft_plots.py"
```

## Related Files

- `examples/digisonde/sao_iso_dft_plots.py`
- `examples/digisonde/boulder.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/parsers/sao.py`
- `pynasonde/digisonde/parsers/dft.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [SAO Height Profiles and F2](sao.md)
- [DIGISONDE DFT Format Guide](../../user/digisonde.md#dft----doppler-fourier-spectra)
- [DFT API Reference](../../dev/digisonde/parsers/dft.md)
