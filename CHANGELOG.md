# Changelog

All notable changes to pynasonde are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). Documentation for each release is
published on [Read the Docs](https://pynasonde.readthedocs.io/) (use the version
selector, or `/en/v1.3.0/`, `/en/stable/`, `/en/latest/`).

## [2.0.0] - unreleased

2.0 is a selective update: 1.x import paths keep working, except those under *Removed*.

### Added
- Per-module install extras: `digisonde`, `digisonde-scaler`, `digisonde-db`,
  `ocr`, `vipir`, `vipir-analysis`, `time`, `web`, `plots`, `matlab`, `all`,
  `docs`, `dev`. See [Installing Pynasonde](docs/user/install.md).
- `pynasonde.digisonde.scaler`: scales foE, foF1, foF2, hmE, hmF1, hmF2 and MUF(3000)
  through a day from raw RSF and MMM ionograms (`scale_day`) with OpenCV, a Viterbi
  search and physics, without training data. Includes a fast reader
  (`read_echo_grid`), true heights with the magnetic field (`invert_trace`), one set of
  column names for the echo tables of all parsers, and made-up ionograms with known values.
- `pynasonde.vipir.analysis.echo_grid_from_riq` and `echo_grid_from_ngi`: the same scaler for
  VIPIR soundings.
- `plot_ionogram_steps` and `plot_day_comparison` in `pynasonde.digisonde.digi_plots`;
  their style is in `pynasonde.plot_style`.
- Example of the 8 April 2024 eclipse at Boulder, from raw ionograms to layer values
  (`examples/digisonde/boulder_eclipse_2024.py`), with open files from NOAA.
- `DriftBaseConnector` (`pynasonde.digisonde.driftbase`): drift velocities, drift files and
  sky maps from GIRO DriftBase, beside `DidBaseConnector` for DIDBase.
- `GrmSplitter.load_dataframes(frame_slice=...)` to load a subset of ionograms.
- `pynasonde.timeutils.TimeZoneConversion` (shared by Digisonde and VIPIR).
- Docs: example for `PolarizationClassifier`; the VIPIR ionogram
  filter example also saves the decoded RIQ power figure, and its page now matches
  the current output.
- `make check-docs` (`tools/check_docs.py`, also run in CI): verifies the docs against the code.
- The reference in the docs shows every public class, function and method, now also of the
  DriftBase connector and CADI, and describes every argument. `tools/check_reference.py`
  (in `make docs` and CI) reports a public name that is missing.
- `CONTRIBUTING.md` and `ROADMAP.md`, linked from the README.
- Credentials via a git-ignored `.env` (template: `.env.example`) and an opt-in live
  DIDBase and DriftBase login tests (`make test-live`).
- Developer tooling: colourful `make` targets (`env`, `install-dev`, `test`,
  `format`, `docs`, ...) running in the `pynasonde` conda environment.

### Changed
- **Lean core install.** `pip install pynasonde` now installs only numpy, pandas,
  matplotlib, loguru, toml and tqdm. Use `pip install "pynasonde[all]"` for every module.
  Dependency pins are now lower bounds.
- Public names resolve lazily (PEP 562): `import pynasonde` no longer imports
  every subpackage or its optional dependencies. Existing imports such as
  `from pynasonde import SaoExtractor` are unchanged.
- **All plots have one style** (`pynasonde.plot_style`), for Digisonde, CADI, raw IQ and
  VIPIR: 8 pt type, open axes, units in brackets, `HH:MM` times, one color per layer
  (F2 blue, F1 green, E yellow), one light-to-dark blue color map, and red to blue for
  Doppler. Method names and arguments are the same; pass `cmap`, `color` or `font_size`
  for another look. The old color maps stay in `COLOR_MAPS`, and `plot_TS` picks random
  colors as before if it gets a `color_map`.
- The plot classes no longer change the settings of Matplotlib, so the font size of one
  figure does not reach the next. `setsize` gives your own figures the style; it no
  longer uses `scienceplots`.
- `plot_dvl_drift_velocities` draws a figure of 7.6 x 5.7 inches by default.
- Version is single-sourced from the git tag via setuptools-scm.
- `pyproject.toml` is the single metadata source (`setup.py` is a stub).
- The Digisonde examples use open files of Boulder on 8 April 2024 (MMM and SAO) or
  made-up files (RSF, SKY, DFT and DVL), and your own through environment variables. The
  measured files in `examples/data` and the figures made from them are gone.
- The `digisonde-scaler` extra now includes `opencv-python-headless`.
- The `digisonde` extra now includes `joblib` (used by the Digisonde examples).
- The docs are built with Sphinx and the Read the Docs theme (before: MkDocs). The pages are
  still Markdown and keep their addresses (only the reference overview moved, to `dev/`); `pip install .[docs]` installs what the build needs.
- One-time isort/black formatting of the code base.

### Deprecated
- `pynasonde.vipir.analysis.IonogramScaler` and the NGI `AutoScaler` still work, but warn:
  use `echo_grid_from_riq` or `echo_grid_from_ngi` with `scale_day`. The MUF(3000) of
  `IonogramScaler` is about 30 % too high, because its formula takes the Earth as flat.

### Removed
- The VIPIR analysis modules `absorption`, `inversion`, `spread_f`, `irregularities`, `nextyz`
  and `es_imaging` of `pynasonde.vipir.analysis`, with their classes (`AbsorptionAnalyzer`,
  `TrueHeightInversion`, `SpreadFAnalyzer`, `IrregularityAnalyzer`, `NeXtYZInverter`,
  `EsCaponImager`, `RiqAggregator` and their results), examples and pages. Scripts that need
  them can stay on 1.3: `pip install "pynasonde<2"`.

### Fixed
- Day scaler: the F trace no longer stops at the cusp of the E or F1 layer or at a short
  piece beside it, and no longer runs on into a distant transmitter. `scale_day` gives nan
  for hmF1 and hmF2 where hmF2 would be outside 150 to 600 km.
- SAO day files of sounders that write `FE` in place of `FF` were read as one sounding.
- `add_isodensity_contours` drew stripes if the heights had steps of more than 5 km.
- `DvlExtractor` failed for stations that are not in the station list.
- **Packaging:** the published 1.x packages declared no runtime dependencies (the
  `[project]` table in `pyproject.toml` hid `install_requires` from `setup.py`), so
  `pip install pynasonde` installed only pynasonde itself. 2.0 declares the core
  dependencies and the per-module extras.
- `EchoExtractor` gave wrong echo times: `pri_ut` counts from 0 UT, but was added to the
  start of the file. `time`, `time_start` and `time_end` were late by the time of day.
- `SaoSummaryPlots` isodensity plots failed to save with Matplotlib 3.11
  (out-of-range contour labels).
- `vipir.ngi.utils.setsize` required `scienceplots`.
- The isodensity plot did not show its contour lines and labels: they were drawn in 1970.
- `plot_TS` left out series of the right axis if the left axis had fewer.
- `vipir.ngi.plotlib.Ionogram.add_TS` was empty without `xlim`, and its time labels
  overlapped.
- A leftover local worktree pointer (`.claude/worktrees/...`, committed by mistake in the
  v1.3.0 release commit) is removed; `.claude/` is git-ignored, `make release` no longer
  runs `git add -A`, and CI fails if a submodule/worktree pointer is committed.
- Deprecated `importlib.resources.path` usage in `load_toml`.
- Importing a Digisonde parser no longer requires OpenCV (only the OCR image
  parser does).

## [1.3.0] - 2026-06-26
- CADI MD2/MD4 support (`pynasonde.digisonde.cadi`: `CadiReader`, `CadiExtractor`,
  `CadiIonogram`).
- New `GrmSplitter` parser; `DidBaseConnector`; shared `RsfSbfBinaryBlockExtractor`.
- `ModMaxExtractor` (MMM) rewritten; `load_EDP_files()` implemented.
- Google-style docstring coverage across the Digisonde modules; several bug fixes
  (SBF, MMM, EDP, DVL, `digi_utils`).
- Full notes: [`issue/release_notes_v1.3.0.md`](issue/release_notes_v1.3.0.md).

## [1.2.2] - 2026-05-29
## [1.2.1] - 2026-04-06
## [1.2.0] - 2026-03-21
## [1.1.0] - 2026-03-19
Release notes for these versions were not written at the time; see the
[commit history](https://github.com/shibaji7/pynasonde/compare/v1.0.0...v1.3.0).

## [1.0.0] - 2025-10-29
Initial release for the SoftwareX submission.

[2.0.0]: https://github.com/shibaji7/pynasonde/compare/v1.3.0...main
[1.3.0]: https://github.com/shibaji7/pynasonde/compare/v1.2.2...v1.3.0
[1.2.2]: https://github.com/shibaji7/pynasonde/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/shibaji7/pynasonde/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/shibaji7/pynasonde/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/shibaji7/pynasonde/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/shibaji7/pynasonde/releases/tag/v1.0.0
