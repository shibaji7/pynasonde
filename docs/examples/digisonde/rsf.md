# RSF: Parse and Inspect a Raw Sounding File

Load one `.RSF` file, and look at its headers and frequency groups.

This page explains `examples/digisonde/rsf.py`.

:::{admonition} Data
:class: note

The files are made up by `examples/digisonde/made_up_files.py`: simple layers and
noise, no measurement. The archive that the Boulder examples use has no RSF files
of that station. Set `RSF_FILE` to use your own.
:::

## Steps

1. `RsfExtractor(file, ...)` opens the file and, if asked, takes the time and the station
   from its name.
2. `.extract()` decodes the 4096-byte blocks into `rsf_data.rsf_data_units`. Each unit has
   a `header` and `frequency_groups` with amplitude, phase, Doppler number and direction
   at each height.
3. `.to_pandas()` gives one table of all echoes, for plots or further analysis.

```python
df = extractor.to_pandas()
print(df[["datetime", "frequency", "height_km", "amplitude", "azimuth"]].head(10))
```

## Run

```bash
python examples/digisonde/rsf.py
```

## The Script

```{literalinclude} ../../../examples/digisonde/rsf.py
:language: python
```

## Related Files

- `examples/digisonde/rsf.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/parsers/rsf.py`
- `pynasonde/digisonde/datatypes/rsfdatatypes.py`

## See Also

- [RSF Direction Ionogram and Directogram](rsf_direction_ionogram.md)
- [DIGISONDE Format Guide](../../user/digisonde.md#rsf--raw-sounding-file)
- [RSF API Reference](../../dev/digisonde/parsers/rsf.md)
