# Examples

Scripts in the folder `examples/`. Each page shows what the script does, its figures and how to run it on your own files.

## Digisonde

They run as they are: with open files of Boulder from NOAA, or with made-up files.

```bash
pip install "pynasonde[digisonde-scaler]" PyIRI
python examples/digisonde/boulder_eclipse_2024.py
```

| Example | What it shows |
|---|---|
| [The 8 April 2024 Eclipse at Boulder](digisonde/boulder_eclipse.md) | Download the raw ionograms of the day from NOAA, scale foE, foF1, foF2 and the true heights, and compare them with ARTIST. |
| [Day Scaling — OpenCV, Viterbi and Physics](digisonde/vision_scaler.md) | Scale foE, foF1, foF2 and the true heights hmE, hmF1, hmF2 through a day, and show how the trace is found. Runs on made-up ionograms, or on your own RSF and MMM files. |
| [MMM: ModMax Ionogram](digisonde/mmm.md) | Read a raw `.MMM` file of Boulder during the eclipse, and draw the ionogram of both modes. |
| [SAO: Height Profiles and F2 Layer](digisonde/sao.md) | Extract electron-density height profiles and scaled F2-layer parameters from DPS4D `.SAO` files; produce time–height and dual-axis line plots. |
| [SAO Isodensity Contours and DFT Doppler Spectra](digisonde/sao_dft.md) | Build a daily isodensity contour from the `.SAO` files of a day, then visualize the Doppler waterfall and per-height spectra from a single `.DFT` file. |
| [SAO: Day Files With Many Soundings](digisonde/sao_multi.md) | Read an `.SAO` file that holds a whole day, all at once or one sounding of it. |
| [RSF: Parse and Inspect a Raw Sounding File](digisonde/rsf.md) | Low-level walkthrough: load a single `.RSF` file, parse all blocks and frequency groups into structured Python dataclasses, and inspect headers programmatically. |
| [RSF Direction Ionogram and Daily Directogram](digisonde/rsf_direction_ionogram.md) | Parse raw DPS4D `.RSF` sounding files, render a direction-coded ionogram for a single record, and stack a full day into a directogram (time vs. ground distance). |
| [SKY: Sky Maps](digisonde/sky.md) | Parse DIGISONDE `.SKY` files, build single-panel polar sky maps colored by Doppler frequency, and combine multiple soundings into a multi-panel comparison figure. |
| [DVL: Drift Velocities](digisonde/dvl.md) | Load a full day of DPS4D `.DVL` files in parallel and produce a three-panel stacked drift velocity figure with a virtual-height overlay. |

```{toctree}
:hidden:
:maxdepth: 1
:caption: Digisonde

digisonde/boulder_eclipse
digisonde/vision_scaler
digisonde/mmm
digisonde/sao
digisonde/sao_dft
digisonde/sao_multi
digisonde/rsf
digisonde/rsf_direction_ionogram
digisonde/sky
digisonde/dvl
```

## VIPIR

They need your own RIQ or NGI files, because these are too large for the repository.

| Example | What it shows |
|---|---|
| [VIPIR RIQ Ionogram Example](vipir/proc_riq.md) | Read a VIPIR `.RIQ` file, clean the ionogram with the adaptive gain filter, and plot O/X-mode power on a frequency–virtual-height canvas. |
| [Echo Extraction — Dynasonde-Style Seven-Parameter Analysis](vipir/echo_extraction.md) | Extract Dynasonde 7-parameter echoes (height, amplitude, V*, EP, PP, XL, YL) from a VIPIR PL407 `.RIQ` file and inspect the resulting echo cloud. |
| [Echo Extraction — WI937 (Wallops Island, older VIPIR format)](vipir/echo_extraction_wi937.md) | Full 8-receiver echo extraction from a WI937 `.RIQ` file, including direction cosines (XL, YL), EP wavefront residual, and polarization. Demonstrates SNR thresholding and height filtering. |
| [O/X Mode Separation — PolarizationClassifier](vipir/polarization.md) | Tell the O from the X mode of VIPIR echoes. |
| [Ionogram Filter — Coherent Echo Cleaning](vipir/ionogram_filter.md) | Apply the six-stage `IonogramFilter` (RFI blanking, EP, multi-hop, DBSCAN, RANSAC, temporal coherence) to reject noise from a VIPIR echo cloud. Covers WI937, PL407, and multi-sounding configurations. |
| [Full Parameter Analysis — WI937](vipir/ionogram_full_analysis_wi937.md) | End-to-end workflow: filter a WI937 sounding, then compare amplitude, EP, PP, V*, and 3-D drift velocity between raw and filtered echo clouds in a 3×3 diagnostic figure. |
| [Drift Velocity — WI937](vipir/drift_velocity_wi937.md) | Estimate the 3-D ionospheric drift vector [Vx, Vy, Vz] from line-of-sight velocities using height-binned weighted least-squares with iterative sigma-clipping. Includes whole-sounding and height-resolved fits. |
| [VIPIR FTI Interval Plot Example](vipir/fti.md) | Load a day of VIPIR NGI ionogram cubes in parallel, flatten per-band power grids into a long-form dataframe, and produce O-mode FTI stacked panels. |
| [NGI AutoScaler — Sanity-Check Figures](vipir/scale_module.md) | Stage a day of NGI files, run the full autoscaling pipeline (median filter → image segmentation → Otsu + DBSCAN binary traces), and emit a QA sanity-check figure. |
| [Es Layer Imaging — High-Resolution Capon Analysis](vipir/es_imaging.md) | Resolve thin sporadic E layers with the Capon method: a made-up test, one RIQ file, and eight files together. |

```{toctree}
:hidden:
:maxdepth: 1
:caption: VIPIR

vipir/proc_riq
vipir/echo_extraction
vipir/echo_extraction_wi937
vipir/polarization
vipir/ionogram_filter
vipir/ionogram_full_analysis_wi937
vipir/drift_velocity_wi937
vipir/fti
vipir/scale_module
vipir/es_imaging
```
