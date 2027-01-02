# Analysis Sub-package (`pynasonde.vipir.analysis`)

<div class="hero">
  <h3>Physics Analysis Layer for Ionosonde Data</h3>
  <p>
    Instrument-agnostic algorithms that operate on filtered echo DataFrames,
    scaled O-mode traces, or raw IQ cubes — from HF absorption to 3-D electron
    density inversion and high-resolution sporadic-E layer imaging.
  </p>
</div>

## pynasonde 2.0 scope

Two modules are part of the stable 2.0 analysis API:

| Module | Processor → Result | Summary |
|--------|--------------------|---------|
| [polarization](polarization.md) | `PolarizationClassifier` → `PolarizationResult` | O/X mode separation via PP chirality; configurable sign convention per hemisphere |
| [echo_grid](echo_grid.md) | `echo_grid_from_riq`, `echo_grid_from_ngi` | foE, foF1, foF2, hmE, hmF1, hmF2, MUF(3000) through a day with OpenCV, Viterbi and physics |

The first needs only the core install (`pip install pynasonde`); `echo_grid` needs
`pip install "pynasonde[vipir]"`. [`IonogramScaler`](scaler.md) is retired.

!!! note "Other analysis modules"
    `absorption`, `inversion`, `spread_f`, `irregularities`, `nextyz` and
    `es_imaging` are unchanged and their 1.x imports still work, but they are
    not part of 2.0 yet and are not covered by 2.0 docs. See the
    [1.3 documentation](https://pynasonde.readthedocs.io/en/v1.3.0/) for them.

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
