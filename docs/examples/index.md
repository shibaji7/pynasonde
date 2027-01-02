# Examples

<div class="hero">
  <h3>Executable Workflows</h3>
  <p>Hands-on examples for loading ionosonde data, processing soundings, and producing publication-ready figures.</p>
</div>

## DIGISONDE Examples

<div class="doc-card-grid">
  <div class="doc-card">
    <strong>The 8 April 2024 Eclipse at Boulder</strong>
    Download the raw ionograms of the day from NOAA, scale foE, foF1, foF2 and the true heights, and compare them with ARTIST.
    <br><a href="digisonde/boulder_eclipse/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>MMM — ModMax Ionogram</strong>
    Read a raw <code>.MMM</code> file of Boulder during the eclipse, and draw the ionogram of both modes.
    <br><a href="digisonde/mmm/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>DVL — Drift Velocity Stack Plot</strong>
    Load a full day of DPS4D <code>.DVL</code> files in parallel and produce a three-panel stacked drift velocity figure with a virtual-height overlay.
    <br><a href="digisonde/dvl/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>SKY — Sky Map Visualization</strong>
    Parse DIGISONDE <code>.SKY</code> files, build single-panel polar sky maps colored by Doppler frequency, and combine multiple soundings into a multi-panel comparison figure.
    <br><a href="digisonde/sky/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>SAO — Height Profiles and F2 Diagnostics</strong>
    Extract electron-density height profiles and scaled F2-layer parameters from DPS4D <code>.SAO</code> files; produce time–height and dual-axis line plots.
    <br><a href="digisonde/sao/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>SAO + DFT — Isodensity Contours, Doppler Waterfall, and Spectra</strong>
    Build a daily isodensity contour from the <code>.SAO</code> files of a day, then visualize the Doppler waterfall and per-height spectra from a single <code>.DFT</code> file.
    <br><a href="digisonde/sao_dft/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RSF — Direction-Coded Ionogram and Daily Directogram</strong>
    Parse raw DPS4D <code>.RSF</code> sounding files, render a direction-coded ionogram for a single record, and stack a full day into a directogram (time vs. ground distance).
    <br><a href="digisonde/rsf_direction_ionogram/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RSF — Parse and Inspect Raw Sounding File</strong>
    Low-level walkthrough: load a single <code>.RSF</code> file, parse all blocks and frequency groups into structured Python dataclasses, and inspect headers programmatically.
    <br><a href="digisonde/rsf/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>Day Scaling — OpenCV, Viterbi and Physics</strong>
    Scale foE, foF1, foF2 and the true heights hmE, hmF1, hmF2 through a day, and show how the trace is found. Runs on made-up ionograms, or on your own RSF and MMM files.
    <br><a href="digisonde/vision_scaler/">Open Example</a>
  </div>
</div>

## VIPIR Examples

<div class="doc-card-grid">
  <div class="doc-card">
    <strong>RIQ — Echo Extraction (PL407)</strong>
    Extract Dynasonde 7-parameter echoes (height, amplitude, V*, EP, PP, XL, YL) from a VIPIR PL407 <code>.RIQ</code> file and inspect the resulting echo cloud.
    <br><a href="vipir/echo_extraction/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RIQ — Echo Extraction (WI937)</strong>
    Full 8-receiver echo extraction from a WI937 <code>.RIQ</code> file, including direction cosines (XL, YL), EP wavefront residual, and polarization. Demonstrates SNR thresholding and height filtering.
    <br><a href="vipir/echo_extraction_wi937/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RIQ — Ionogram Filter (single &amp; multi-sounding)</strong>
    Apply the six-stage <code>IonogramFilter</code> (RFI blanking, EP, multi-hop, DBSCAN, RANSAC, temporal coherence) to reject noise from a VIPIR echo cloud. Covers WI937, PL407, and multi-sounding configurations.
    <br><a href="vipir/ionogram_filter/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RIQ — Drift Velocity (WI937)</strong>
    Estimate the 3-D ionospheric drift vector [Vx, Vy, Vz] from line-of-sight velocities using height-binned weighted least-squares with iterative sigma-clipping. Includes whole-sounding and height-resolved fits.
    <br><a href="vipir/drift_velocity_wi937/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RIQ — Full Parameter Analysis (WI937)</strong>
    End-to-end workflow: filter a WI937 sounding, then compare amplitude, EP, PP, V*, and 3-D drift velocity between raw and filtered echo clouds in a 3×3 diagnostic figure.
    <br><a href="vipir/ionogram_full_analysis_wi937/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>RIQ — Ionogram from Raw Capture</strong>
    Read a VIPIR <code>.RIQ</code> file, clean the ionogram with the adaptive gain filter, and plot O/X-mode power on a frequency–virtual-height canvas.
    <br><a href="vipir/proc_riq/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>NGI — Frequency–Time Interval (FTI) Plot</strong>
    Load a day of VIPIR NGI ionogram cubes in parallel, flatten per-band power grids into a long-form dataframe, and produce O-mode FTI stacked panels.
    <br><a href="vipir/fti/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>NGI — AutoScaler Sanity-Check Figures</strong>
    Stage a day of NGI files, run the full autoscaling pipeline (median filter → image segmentation → Otsu + DBSCAN binary traces), and emit a QA sanity-check figure.
    <br><a href="vipir/scale_module/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>Analysis — Es Layer Imaging (Sanity Check)</strong>
    Reproduce Liu et al. (2023) Fig. 1: synthetic two-layer benchmark with Z=50/100/150 subbands, confirming the Capon imager resolves a 2 km layer separation invisible to conventional ranging.
    <br><a href="vipir/es_imaging/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>Analysis — Es Layer Imaging (Single File)</strong>
    Load a VIPIR RIQ file and run <code>EsCaponImager</code> to produce a high-resolution pseudospectrum with 10× finer range bins (150 m from a 1.499 km gate).
    <br><a href="vipir/es_imaging/">Open Example</a>
  </div>
  <div class="doc-card">
    <strong>Analysis — Es Layer Imaging (Multi-File A+B+C)</strong>
    Combine 8 VIPIR files (4 pulses × 8 Rx each) via <code>RiqAggregator</code>: coherent Rx beamforming (+9 dB) then incoherent pulse and file averaging (÷32 variance) for ~24 dB total SNR improvement.
    <br><a href="vipir/es_imaging/">Open Example</a>
  </div>
</div>

## Figure Gallery

![Eclipse at Boulder](figures/boulder_eclipse_day.png)
![Scaling Steps](figures/boulder_eclipse_steps.png)
![MMM Ionogram](figures/mmm_ionogram_OX.png)
![Sky Maps](figures/panel_skymaps.png)
![DVL Stack Plot](figures/stackplots_dvl.png)
![SAO Height Profile](figures/stack_sao_ne.png)
![SAO F2 Diagnostics](figures/stack_sao_F2.png)
![RSF Direction Ionogram](figures/rsf_direction_ionogram.png)
![RSF Daily Directogram](figures/rsf_directogram_daily.png)
![SAO Isodensity Contours](figures/sao_isodensity.png)
![DFT Doppler Waterfall](figures/dft_doppler_waterfall.png)
![DFT Doppler Spectra](figures/dft_doppler_spectra.png)
![VIPIR FTI Interval Plot](figures/fti.WI937.2022j.png)
![NGI AutoScaler QA](figures/ngi.scaler.png)
![Ionogram Filter WI937](figures/ionogram_filter_wi937.png)
![Drift Velocity WI937](figures/drift_velocity_wi937.png)
![Full Parameter Analysis WI937](figures/ionogram_full_analysis_wi937.png)
![Es Imaging Sanity Check (Liu et al. Fig. 1)](figures/es_imaging_sanity_check.png)
![Es Imaging Single File](figures/analysis_es_imaging.png)
![Es Imaging Slow RTI (A+B+C Aggregation)](figures/analysis_es_imaging_rti.png)
