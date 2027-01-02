# NGI Autoscaling

<span class="api-badge api-class">C</span>
`pynasonde.vipir.ngi.scale` — `NoiseProfile` (background estimation) and `AutoScaler` (ionogram autoscaling).

!!! warning "Retired in 2.0"
    `AutoScaler` still works, with a warning, and will be removed in a later release. Use
    [`echo_grid_from_ngi`](../analysis/echo_grid.md) with `scale_day` instead: one scaler for all sounders, with true
    heights and uncertainties.

::: pynasonde.vipir.ngi.scale
    handler: python
    options:
        show_root_heading: true
        show_source: true
        members:
            - NoiseProfile
            - AutoScaler
