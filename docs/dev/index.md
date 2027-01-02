# Reference

One page for each module, made from its docstrings.

```{toctree}
:hidden:
:maxdepth: 3

digisonde/index
vipir/index
timeutils
webhook
matlab
```

```{rubric} Digisonde
```

| Module | Purpose |
|--------|---------|
| [Utils](digisonde/digi_utils.md) | Shared helpers: namespace conversion, station loading, grid utilities |
| [Plot Utils](digisonde/digi_plots.md) | Matplotlib wrappers for sky maps, drift velocity, EDP plots |
| [SAO Parser](digisonde/parsers/sao.md) | Read legacy fixed-width and XML SAO ionogram files |
| [SKY Parser](digisonde/parsers/sky.md) | Read SKY drift/direction files |
| [RSF Parser](digisonde/parsers/rsf.md) | Read raw RSF ionogram binary records |
| [DVL Parser](digisonde/parsers/dvl.md) | Read Digisonde Velocity/DVL files |
| [DFT Parser](digisonde/parsers/dft.md) | Read DFT spectral files |
| [EDP Parser](digisonde/parsers/edp.md) | Electron density profile extraction |
| [SBF Parser](digisonde/parsers/sbf.md) | Read binary SBF ionogram amplitude/phase blocks |
| [MMM Parser](digisonde/parsers/mmm.md) | Read binary ModMax MMM ionogram blocks |
| [GRM Parser](digisonde/parsers/grm.md) | Split GRM archives into RSF, SBF and MMM ionograms (`GrmSplitter`) |
| [CADI](digisonde/cadi.md) | Read CADI MD2 and MD4 files; echoes with mode, direction and velocity (`CadiExtractor`) |
| [DIDBase](digisonde/didbase.md) | Ionograms and scaled values from the GIRO database (`DidBaseConnector`) |
| [DriftBase](digisonde/driftbase.md) | Drift velocities, Doppler spectra and sky maps from the GIRO database (`DriftBaseConnector`) |
| [Image Parser](digisonde/parsers/image.md) | Extract ionogram images (`IonogramImageExtractor`) |
| [Day scaler](digisonde/scaler/vision.md) | `scale_day`, `trace_ionogram`, `invert_trace`, `muf3000` — foE, foF1, foF2, hmE, hmF1, hmF2, MUF(3000) |
| [Echo schema](digisonde/scaler/schema.md) | The same column names for RSF, SBF and MMM echo tables |
| [SAO XML Datatypes](digisonde/datatypes/saoxmldatatypes.md) | Dataclasses for SAO XML records |
| [SBF Datatypes](digisonde/datatypes/sbfdatatypes.md) | Dataclasses for SBF binary format |
| [MMM Datatypes](digisonde/datatypes/mmmdatatypes.md) | Dataclasses for MMM/ModMax binary format |
| [DFT Datatypes](digisonde/datatypes/dftdatatypes.md) | Dataclasses for DFT spectral format |
| [RSF Datatypes](digisonde/datatypes/rsfdatatypes.md) | Dataclasses for RSF binary records |
| [Raw IQ Parse](digisonde/raw/raw_parse.md) | DPS4D raw IQ → ionogram pipeline (`process`, `IonogramResult`) |
| [IQ Reader](digisonde/raw/iq_reader.md) | One-second `.bin` IQ file reader (`IQStream`) |
| [Raw Plots](digisonde/raw/raw_plots.md) | Plotting helpers for raw IQ ionograms (`RawPlots`, `AFRLPlots`) |

```{rubric} VIPIR
```

| Module | Purpose |
|--------|---------|
| [NGI Utils](vipir/ngi/utils.md) | Smoothing, grid and color helpers |
| [NGI Source](vipir/ngi/source.md) | `Dataset` / `DataSource` for loading NGI NetCDF files |
| [NGI Scale](vipir/ngi/scale.md) | Auto-scaling, noise profiling, trace extraction |
| [NGI Plot Utils](vipir/ngi/plotlib.md) | Ionogram and profile visualisation helpers |
| [RIQ Echo Extractor](vipir/riq/echo.md) | Dynasonde-style seven-parameter echo extraction (`Echo`, `EchoExtractor`) |
| [RIQ Ionogram Filter](vipir/riq/parsers/filter.md) | Five-stage post-extraction echo filter: RFI, EP, multi-hop, DBSCAN, temporal coherence (`IonogramFilter`) |
| [RIQ Read](vipir/riq/parsers/read_riq.md) | Low-level RIQ binary reader and threshold routines |
| [RIQ Utils](vipir/riq/utils.md) | RIQ format utility functions |
| [SCT Datatypes](vipir/riq/datatypes/sct.md) | System configuration table dataclass |
| [PCT Datatypes](vipir/riq/datatypes/pct.md) | Pulse configuration table dataclass |

```{rubric} VIPIR Analysis
```

| Module | Purpose |
|--------|---------|
| [Analysis Overview](vipir/analysis/index.md) | Physics analysis sub-package overview, pipeline diagram, all public imports |
| [Polarization](vipir/analysis/polarization.md) | `PolarizationClassifier` → `PolarizationResult` — O/X mode labelling from PP chirality |
| [Scaler](vipir/analysis/scaler.md) | `IonogramScaler` — retired, use the day scaler |
| [Day scaler](vipir/analysis/echo_grid.md) | `echo_grid_from_riq`, `echo_grid_from_ngi` — VIPIR soundings for the OpenCV and Viterbi scaler (`scale_day`) |

```{rubric} For both
```

| Module | Purpose |
|--------|---------|
| [Time zones](timeutils.md) | Local time of a station (`TimeZoneConversion`) |
| [Downloads](webhook.md) | NGI and RIQ files from a public archive (`Webhook`) |
| [MATLAB](matlab.md) | Time series drawn by MATLAB (`CreateFig`) |
