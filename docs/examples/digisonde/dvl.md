# DVL: Drift Velocities

<div class="hero">
  <h3>A Day of Drift Velocities</h3>
  <p>
    Load the <code>.DVL</code> files of a day, and draw the three components of the drift
    with the height of the layer.
  </p>
</div>

This page explains `examples/digisonde/dvl.py`.

!!! note "Data"
    The files are made up by `examples/digisonde/made_up_files.py`: simple layers and
    noise, no measurement. The archive that the Boulder examples use has no DVL files
    of that station. Set `DVL_DIR` to use your own.

## Steps

1. `DvlExtractor.load_DVL_files` reads all `.DVL` files of one or more folders in parallel.
2. `SkySummaryPlots.plot_dvl_drift_velocities` draws Vx, Vy and Vz with their errors.
3. The script sets the time axis to one day and adds the height to the second panel.

## Run

```bash
python examples/digisonde/dvl.py

# your own day
DVL_DIR=/path/to/day python examples/digisonde/dvl.py
```

## Output Figures

<figure markdown>
![Drift velocities of a made-up day, with the height in the second panel](../figures/stackplots_dvl.png)
<figcaption>Drift velocities of a made-up day, with the height in the second panel</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/dvl.py"
```

## Related Files

- `examples/digisonde/dvl.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/parsers/dvl.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [Sky Maps](sky.md)
- [DVL API Reference](../../dev/digisonde/parsers/dvl.md)
