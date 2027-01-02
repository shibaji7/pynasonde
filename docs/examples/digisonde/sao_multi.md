# SAO: Day Files With Many Soundings

<div class="hero">
  <h3>One File, Many Soundings</h3>
  <p>
    Read an <code>.SAO</code> file that holds a whole day, all at once or one sounding of it.
  </p>
</div>

This page explains `examples/digisonde/sao_multi.py`.

!!! note "Data"
    The files of Boulder (BC840) on 8 April 2024 come from the public archive of
    [NOAA/NCEI](https://www.ngdc.noaa.gov/ionosonde/data/BC840/2024/individual/099/).
    The script downloads them once into `tmp/BC840_2024099`; set `BOULDER_DIR` to use
    another folder. The eclipse lasted from 17:28 to 19:53 UT there, with 64 % of the
    Sun covered at 18:40 UT.

The script puts the SAO files of the day one after the other into one file.

## Steps

1. `SaoExtractor.load_SAO_files(..., mode="auto")` reads all soundings of the file.
2. `mode="single"` with `record_index` reads one of them; negative numbers count from the
   end, so `-1` is the last.
3. `func_name` chooses the height profiles (`"height_profile"`) or the values (`"scaled"`).

## Run

```bash
python examples/digisonde/sao_multi.py
```

## Output Figures

<figure markdown>
![Electron density from the day file](../figures/stack_sao_multi_ne.png)
<figcaption>Electron density from the day file</figcaption>
</figure>

<figure markdown>
![foF2 and hmF2 from the day file](../figures/stack_sao_multi_F2.png)
<figcaption>foF2 and hmF2 from the day file</figcaption>
</figure>

<figure markdown>
![Two soundings picked by their number](../figures/stack_sao_multi_indexed.png)
<figcaption>Two soundings picked by their number</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/sao_multi.py"
```

## Related Files

- `examples/digisonde/sao_multi.py`
- `examples/digisonde/boulder.py`
- `pynasonde/digisonde/parsers/sao.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [SAO Height Profiles and F2](sao.md)
- [SAO Isodensity and DFT Spectra](sao_dft.md)
- [SAO API Reference](../../dev/digisonde/parsers/sao.md)
