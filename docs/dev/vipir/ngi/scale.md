# NGI Autoscaling

`pynasonde.vipir.ngi.scale` — `NoiseProfile` (background estimation) and `AutoScaler` (ionogram autoscaling).

:::{admonition} Retired in 2.0
:class: warning

`AutoScaler` still works, with a warning, and will be removed in a later release. Use
[`echo_grid_from_ngi`](../analysis/echo_grid.md) with `scale_day` instead: one scaler for all sounders, with true
heights and uncertainties.
:::

```{eval-rst}
.. automodule:: pynasonde.vipir.ngi.scale
   :members: NoiseProfile, AutoScaler
```
