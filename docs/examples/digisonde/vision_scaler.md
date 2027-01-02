# Day Scaling — OpenCV, Viterbi and Physics

<div class="hero">
  <h3>From Raw Ionograms to foE, foF1, foF2, hmE, hmF1 and hmF2</h3>
  <p>
    Scale all ionograms of a day together, with uncertainties, and show how the trace of
    each ionogram is found. No training data, and the same settings for every sounder.
  </p>
</div>

This page explains `examples/digisonde/vision_scaler.py`. All ionograms here are made
up, so that the true values are known.

## Key Code

```python
from pynasonde.digisonde.scaler.vision import scale_day

day = scale_day(
    files,  # RSF or MMM files of one day
    gyro_mhz=1.3,
    dip_deg=65.0,
    lat_deg=40.0,
    lon_deg=0.0,
)
day[["time", "foF2", "off_F2", "hmF2", "good_F2", "MUF3000"]]
```

## Run

```bash
pip install "pynasonde[digisonde-scaler]"
python examples/digisonde/vision_scaler.py
```

On your own files of one day:

```bash
VISION_GLOB="/path/to/day/*.RSF" VISION_LAT=40 VISION_LON=0 \
VISION_GYRO=1.2 VISION_DIP=60 python examples/digisonde/vision_scaler.py
```

## Outputs

<figure markdown>
![Steps](../figures/vision_steps.png)
<figcaption>
Left: raw echoes. Middle: the image after OpenCV and the physical rules. Right: the
Viterbi trace with the critical frequencies.
</figcaption>
</figure>

<figure markdown>
![Day](../figures/vision_day.png)
<figcaption>
Scaled values (dots) and true values (crosses) of a made-up day. Uncertain values are
left out.
</figcaption>
</figure>

How each step works, and where the method is weak:
[API page](../../dev/digisonde/scaler/vision.md).
