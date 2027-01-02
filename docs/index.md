# pynasonde

Read, analyse and plot ionosonde data from Digisonde and VIPIR sounders, in Python. The raw files become tidy pandas tables, and the
ionograms of a whole day become critical frequencies and true heights.

:::{warning}
**Beta.** Version 2.0 is not out yet. Names may still change.
:::

![From a raw ionogram to the critical frequencies of the day](examples/figures/boulder_eclipse_overview.png)

*Boulder on the day of the 2024 eclipse. Left: one raw ionogram with the trace that pynasonde found. Right: the critical frequencies of the
E, F1 and F2 layers from the ionograms of the day. [See the example](examples/digisonde/boulder_eclipse.md).*

```bash
pip install "pynasonde[digisonde]"
```

```python
from pynasonde.digisonde.parsers.sao import SaoExtractor

df = SaoExtractor.load_SAO_files(folders=["path/to/SAO/"], func_name="height_profile", n_procs=4)
print(df.head())
```

| You want to | Go to |
|---|---|
| install it, with only the parts you need | [Install](user/install.md) |
| come from version 1 | [What is new in 2.0](user/whats_new_2_0.md) |
| read RSF, SBF, MMM, SAO, SKY, DVL or DFT files | [Digisonde](user/digisonde.md) |
| read RIQ or NGI files | [VIPIR](user/vipir.md) |
| scale foE, foF1, foF2, true heights and MUF from raw ionograms | [Day scaler](dev/digisonde/scaler/vision.md), [for VIPIR](dev/vipir/analysis/echo_grid.md) |
| see code with figures | [Examples](examples/index.md) |
| look up a function | [Reference](dev/index.md) |
| cite pynasonde | [Citing](user/citing.md) |

The source code is on [GitHub](https://github.com/shibaji7/pynasonde). Questions and bugs are welcome as an
[issue](https://github.com/shibaji7/pynasonde/issues).

```{toctree}
:hidden:
:maxdepth: 1
:caption: Start here

Install <user/install>
What is new in 2.0 <user/whats_new_2_0>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Guide

Digisonde files <user/digisonde>
VIPIR files <user/vipir>
AutoScale-ISCA <tools/isca>
Range-time plots <tools/fti>
Ray tracing <tools/raytrace>
Citing <user/citing>
Authors <user/authors>
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Examples

examples/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

dev/index
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Project

Roadmap <project/roadmap>
project/changelog
Contributing <project/contributing>
```
