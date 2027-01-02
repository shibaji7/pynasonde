# DVL: Drift Velocities

Load the `.DVL` files of a day, and draw the three components of the drift with the height of the layer.

This page explains `examples/digisonde/dvl.py`.

:::{admonition} Data
:class: note

The files are made up by `examples/digisonde/made_up_files.py`: simple layers and
noise, no measurement. The archive that the Boulder examples use has no DVL files
of that station. Set `DVL_DIR` to use your own.
:::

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

:::{figure} ../figures/stackplots_dvl.png
:alt: Drift velocities of a made-up day, with the height in the second panel

Drift velocities of a made-up day, with the height in the second panel
:::

## The Script

```{literalinclude} ../../../examples/digisonde/dvl.py
:language: python
```

## Related Files

- `examples/digisonde/dvl.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/parsers/dvl.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [Sky Maps](sky.md)
- [DVL API Reference](../../dev/digisonde/parsers/dvl.md)
