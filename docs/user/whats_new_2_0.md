# What's New in 2.0

pynasonde 2.0 is a selective update. Install only the modules you need. Most existing scripts run unchanged; six VIPIR analyses [are gone](#removed-vipir-analyses).

:::{admonition} Looking for the 1.x docs?
:class: note

Use the version menu to switch, or open the
[1.3 documentation](https://pynasonde.readthedocs.io/en/v1.3.0/). The
[changelog](https://github.com/shibaji7/pynasonde/blob/main/CHANGELOG.md)
lists every release.
:::

## Upgrading from 1.x

**1.x did not declare its dependencies.** The published 1.x packages list no runtime
requirements (a packaging bug), so `pip install pynasonde` installed only pynasonde
itself and you had to install numpy, pandas, matplotlib and the rest yourself; a conda
environment that already had them hid the problem. 2.0 declares them.

`pip install pynasonde` now installs a **lean core** (numpy, pandas, matplotlib, loguru,
toml, tqdm). Add the extras for the modules you use, or install everything:

```bash
pip install --upgrade "pynasonde[all]"
```

For example `pip install "pynasonde[digisonde]"` or `pip install "pynasonde[vipir]"`.
See [Choose What to Install](install.md#choose-what-to-install) and
[Which extra do I need?](install.md#which-extra-do-i-need).

Your code does not need to change, unless it uses one of the
[removed VIPIR analyses](#removed-vipir-analyses):

- All other 1.x import paths still work, such as `from pynasonde import SaoExtractor`.
- `TimeZoneConversion` moved to `pynasonde.timeutils`; the old
  `pynasonde.vipir.ngi.utils.TimeZoneConversion` still works.
- If you see `ModuleNotFoundError: No module named 'sklearn'` (or `cv2`,
  `scipy`, …), install the extra for the module you are using.

## What changed

| Area | 2.0 |
|------|-----|
| Install | Dependencies are now declared (1.x declared none); lean core plus per-module extras; pins are now minimum versions |
| Imports | Lazy: `import pynasonde` no longer imports every subpackage |
| Versioning | Single-sourced from the git tag (`pynasonde.__version__`) |
| Digisonde | New scaler for a whole day of ionograms (`scale_day` in `pynasonde.digisonde.scaler`); `GrmSplitter.load_dataframes(frame_slice=...)` |
| VIPIR analysis | 2.0 documents `PolarizationClassifier` and the day scaler for VIPIR. `IonogramScaler` and the NGI `AutoScaler` are retired: they still work, with a warning. Six other analyses are removed |
| Docs | Versioned builds (1.0 to 2.0) on Read the Docs, with this page and a changelog |
| Tooling | `make env / install-dev / test / format / docs`, run in the `pynasonde` conda env |

## Removed VIPIR analyses

The modules `absorption`, `inversion`, `spread_f`, `irregularities`, `nextyz` and
`es_imaging` of `pynasonde.vipir.analysis` are gone. If you need one of them, stay on 1.3
with `pip install "pynasonde<2"`; its pages are in the
[1.3 documentation](https://pynasonde.readthedocs.io/en/v1.3.0/). For true heights from
VIPIR soundings use the [day scaler](../dev/vipir/analysis/echo_grid.md).

## New examples and API pages

- [The 2024 eclipse at Boulder](../examples/digisonde/boulder_eclipse.md), from raw
  ionograms to layer values, and the [scaler API](../dev/digisonde/scaler/index.md).
- [O/X mode separation](../examples/vipir/polarization.md) and the
  [day scaler](../dev/vipir/analysis/echo_grid.md) for VIPIR.
