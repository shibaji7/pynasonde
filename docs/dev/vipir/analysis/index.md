# Analysis Sub-package (`pynasonde.vipir.analysis`)

Tells the O from the X mode, and prepares VIPIR soundings for the day scaler.

## Modules

| Module | Processor → Result | Summary |
|--------|--------------------|---------|
| [polarization](polarization.md) | `PolarizationClassifier` → `PolarizationResult` | O/X mode separation via PP chirality; configurable sign convention per hemisphere |
| [echo_grid](echo_grid.md) | `echo_grid_from_riq`, `echo_grid_from_ngi` | foE, foF1, foF2, hmE, hmF1, hmF2, MUF(3000) through a day with OpenCV, Viterbi and physics |

The first needs only the core install (`pip install pynasonde`); `echo_grid` needs
`pip install "pynasonde[vipir]"`. [`IonogramScaler`](scaler.md) is retired.

:::{admonition} Removed in 2.0
:class: note

The modules `absorption`, `inversion`, `spread_f`, `irregularities`, `nextyz` and
`es_imaging` are gone. A script that needs them can stay on 1.3:
`pip install "pynasonde<2"`, with the
[1.3 documentation](https://pynasonde.readthedocs.io/en/v1.3.0/).
:::

## Typical pipeline

```
EchoExtractor.extract()              (raw echoes)
        │
        ├──► PolarizationClassifier.fit()   → mode labels ("O" / "X" / …)
        │
        └──► echo_grid_from_riq()
                    │   all soundings of the day
                    └──► scale_day()        → foF2, hmF2, MUF, …
```

## Public imports

```python
from pynasonde.vipir.analysis import (
    PolarizationClassifier, PolarizationResult,
    echo_grid_from_riq, echo_grid_from_ngi,
)
```

## See Also

- [Polarization example](../../../examples/vipir/polarization.md)
- [Day scaler for VIPIR](echo_grid.md)
- [VIPIR Overview](../index.md)

```{toctree}
:hidden:
:maxdepth: 1

polarization
echo_grid
scaler
```
