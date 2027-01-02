# SKY: Sky Maps

<div class="hero">
  <h3>Where the Sky Reflects</h3>
  <p>
    Draw the echoes of a <code>.SKY</code> file on a map of the sky, colored by their
    Doppler shift, and compare four soundings side by side.
  </p>
</div>

This page explains `examples/digisonde/sky.py`.

!!! note "Data"
    The files are made up by `examples/digisonde/made_up_files.py`: simple layers and
    noise, no measurement. The archive that the Boulder examples use has no SKY files
    of that station. Set `SKY_GLOB` to use your own.

## Steps

1. `SkyExtractor` reads a `.SKY` file, and `.to_pandas()` gives the table of its echoes.
2. `SkySummaryPlots.plot_skymap` draws them. `zparam` picks the value for the color, `clim`
   its range and `rlim` the radius of the map.
3. With `nrows` and `ncols` one figure shows several soundings; only the last panel gets
   the color bar.

## Run

```bash
python examples/digisonde/sky.py

# your own files (the first four)
SKY_GLOB="/path/to/day/*.SKY" python examples/digisonde/sky.py
```

## Output Figures

<figure markdown>
![Sky map of made-up echoes](../figures/single_skymap.png)
<figcaption>Sky map of made-up echoes</figcaption>
</figure>

<figure markdown>
![Four made-up soundings, 12 minutes apart](../figures/panel_skymaps.png)
<figcaption>Four made-up soundings, 12 minutes apart</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/sky.py"
```

## Related Files

- `examples/digisonde/sky.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/parsers/sky.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [Drift Velocities](dvl.md)
- [SKY API Reference](../../dev/digisonde/parsers/sky.md)
