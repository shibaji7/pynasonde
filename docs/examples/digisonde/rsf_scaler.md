# RSF: Viterbi Autoscaling Example

<div class="hero">
  <h3>Scale RSF Files With Viterbi Traces</h3>
  <p>
    Read one or more <code>.RSF</code> files, scale them with
    <code>scale_dataframe_with_preset</code>, and draw the traces of one sounding.
  </p>
</div>

This page explains `examples/digisonde/rsf_scaler.py`.

!!! note "Data"
    The files are made up by `examples/digisonde/made_up_files.py`: simple layers and
    noise, no measurement. The archive that the Boulder examples use has no RSF files
    of that station. Set `RSF_SCALER_GLOB` to use your own.

To scale foE, foF1, foF2 and the true heights through a whole day, see
[Day Scaling](vision_scaler.md).

## Steps

1. `RsfExtractor` reads each file, and `.to_pandas()` gives the table of its echoes.
2. `scale_dataframe_with_preset` scales it with a preset of settings, and returns the
   traces too with `return_details=True`. It needs the position of the station for the
   height of the Sun: change `lat_deg` and `lon_deg` for your station.
3. The script writes one row of values per file to `tmp/rsf_scaled_example.csv`, and draws
   the first sounding.

## Run

```bash
python examples/digisonde/rsf_scaler.py

# your own day
RSF_SCALER_GLOB="/path/to/day/*.RSF" RSF_SCALER_N_JOBS=8 \
    python examples/digisonde/rsf_scaler.py
```

## Output Figures

<figure markdown>
![Left: echoes of a made-up sounding with the traces of the E and F2 layers. Right: all echoes](../figures/rsf_scaler_viterbi.png)
<figcaption>Left: echoes of a made-up sounding with the traces of the E and F2 layers. Right: all echoes</figcaption>
</figure>

## The Script

```python
--8<-- "examples/digisonde/rsf_scaler.py"
```

## Related Files

- `examples/digisonde/rsf_scaler.py`
- `examples/digisonde/made_up_files.py`
- `pynasonde/digisonde/scaler/core.py`
- `pynasonde/digisonde/scaler/viterbi.py`
- `pynasonde/digisonde/scaler/schema.py`

## See Also

- [Day Scaling](vision_scaler.md)
- [RSF Parse and Inspect](rsf.md)
