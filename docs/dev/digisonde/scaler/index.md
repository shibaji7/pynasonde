# Digisonde Scaler (`pynasonde.digisonde.scaler`)

Scales foE, foF1, foF2, hmE, hmF1, hmF2 and MUF(3000) through a day, from raw RSF and MMM
files or from any echo table. All ionograms of a day are scaled together, so that one bad
sounding is outvoted by its neighbors.

:::{admonition} Install
:class: note

`pip install "pynasonde[digisonde-scaler]"`. `schema` needs only the core install.
:::

| Module | Summary |
|--------|---------|
| [vision](vision.md) | `scale_day`, `trace_ionogram` and their steps, with OpenCV, a Viterbi search and physics |
| [schema](schema.md) | The same column names for the echo tables of all parsers |

Examples: [a made-up day](../../../examples/digisonde/vision_scaler.md) and
[the 2024 eclipse at Boulder](../../../examples/digisonde/boulder_eclipse.md). The same
scaler works for [VIPIR soundings](../../vipir/analysis/echo_grid.md).

```{toctree}
:hidden:
:maxdepth: 1

vision
schema
```
