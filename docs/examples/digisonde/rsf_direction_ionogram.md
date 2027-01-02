# RSF Direction Ionogram and Daily Directogram

<div class="hero">
  <h3>Where the Echoes Come From</h3>
  <p>
    Color the echoes of one RSF sounding by their direction (like Figure 3-8 of the
    Digisonde-4D Manual), and stack a whole day by time and ground distance
    (like Figures 3-11 and 3-12).
  </p>
</div>

This page explains `examples/digisonde/rsf_direction_ionogram.py`.

!!! note "Data"
    The files are made up by `examples/digisonde/made_up_files.py`: simple layers and
    noise, no measurement. The archive that the Boulder examples use has no RSF files
    of that station. Set `RSF_EXAMPLE_DIR` to use your own.

!!! note "Install"
    `pip install "pynasonde[digisonde]"` (includes `joblib` for parallel loading).

| Variable | Default | Meaning |
|----------|---------|---------|
| `RSF_EXAMPLE_DIR` | made-up files | Folder with the `.RSF` files |
| `RSF_EXAMPLE_MAX_FILES` | `0` | Files used for the directogram (`0` = all) |
| `RSF_EXAMPLE_N_PROCS` | `1` | Parallel workers |

## Steps

1. `RsfExtractor` reads a file; `.to_pandas()` gives the table of its echoes.
2. `RsfIonogram.add_direction_ionogram` sorts the echoes into ten groups by direction,
   mode and the sign of the Doppler shift, and draws them over frequency and height.
3. `joblib` reads all files of the day; files that fail are skipped with a warning.
4. `RsfIonogram.add_directogram` finds the height of the vertical echoes in each sounding
   and draws the ground distance of the others, west to the left and east to the right.

!!! note "Why joblib instead of multiprocessing.Pool?"
    `multiprocessing.Pool.map` sends results back through an OS pipe whose
    buffer is typically 64 KB.  Large DataFrames overflow the pipe, causing
    `BrokenPipeError: [Errno 32]`.  `joblib` with the `loky` backend uses
    memory-mapped temporary files for large objects, so arbitrarily large
    DataFrames are returned safely.  `joblib` is already a dependency of
    pynasonde — no extra install needed.

## Echo Direction Color Scheme

| Category | Color | Azimuth | Notes |
|----------|-------|---------|-------|
| NoVal | gray | — | Below amplitude threshold |
| NNE | royalblue | 0° | North / north-northeast |
| E | dodgerblue | 60° | East |
| W | gold | 120° | Southeast (maps west in D_i) |
| Vo− | darkred | vertical | Negative Doppler (downward layer) |
| Vo+ | lightcoral | vertical | Positive Doppler (upward layer) |
| SSW | orange | 180° | South / south-southwest |
| X− | darkgreen | — | X-mode, negative Doppler |
| X+ | lightgreen | — | X-mode, positive Doppler |
| NNW | midnightblue | 300° | North-northwest |

## Ground Distance Formula

For each echo at virtual height H_i, ground distance is:

```
D_i = sqrt(H_i² − H_v²)
```

where H_v is the ionogram's vertical reference height (median of vertical
echoes near the F-layer peak).  Sign: negative for westward arrivals
(SSW, NNW, W), positive for eastward (NNE, E).

## Run

```bash
python examples/digisonde/rsf_direction_ionogram.py

# your own day
RSF_EXAMPLE_DIR=/path/to/day RSF_EXAMPLE_N_PROCS=8 \
    python examples/digisonde/rsf_direction_ionogram.py
```

## Output Figures

<figure markdown>
![Direction-coded ionogram of made-up echoes](../figures/rsf_direction_ionogram.png)
<figcaption>Direction-coded ionogram of made-up echoes</figcaption>
</figure>

<figure markdown>
![Directogram of a made-up day](../figures/rsf_directogram_daily.png)
<figcaption>Directogram of a made-up day</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/rsf_direction_ionogram.py"
```

## Related Files

- `examples/digisonde/rsf_direction_ionogram.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/parsers/rsf.py`
- `pynasonde/digisonde/digi_plots.py`

## See Also

- [RSF Parse and Inspect](rsf.md)
- [DIGISONDE RSF Format Guide](../../user/digisonde.md#rsf----raw-sounding-file)
- [RSF API Reference](../../dev/digisonde/parsers/rsf.md)
