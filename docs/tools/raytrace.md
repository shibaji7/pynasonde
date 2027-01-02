# HF Ray Tracing

Radio waves do not travel in straight lines through the ionosphere. The electron density bends
them and slows them down. An ionogram therefore shows *virtual* heights, and the true path of
a wave has to be calculated.

Pynasonde gives the ionosphere above the station: critical frequencies, true heights and density
profiles. To follow rays through it, use **skymamba**, our package for HF radio propagation:

**[skymamba.readthedocs.io](https://skymamba.readthedocs.io/en/latest/)** ·
[source code](https://github.com/shibaji7/skymamba)

:::{admonition} Separate package
:class: note

skymamba is in an early version (alpha) and is installed on its own, with Python 3.11 or newer:
`pip install skymamba`
:::

## From a SAO file to rays

This takes the density profile of one sounding and sends three rays at 14 MHz from the station to
the east.

```python
from skymamba.ionosphere.medium import ProfileMedium
from skymamba.raytrace.ray2d import trace_plane

from pynasonde.digisonde.parsers.sao import SaoExtractor

sao = SaoExtractor("path/to/file.SAO")
sao.extract()
profile = sao.get_height_profile().drop_duplicates("th").sort_values("th")

# heights in km; densities from cm^-3 to m^-3
layer = ProfileMedium(profile["th"].to_numpy(), profile["ed"].to_numpy() * 1e6)

rays = trace_plane(
    layer, 14e6, [10.0, 20.0, 60.0], azimuth_deg=90.0, tx_lat_deg=40.0, tx_lon_deg=-105.3
)
for ray in rays:
    print(ray.status, f"top {ray.meta['apex_km']:.0f} km")
```

The profile is the same everywhere around the station here. That is a good first picture for
short paths. Above the F2 peak the profile of a SAO file is a model, not a measurement.

## Which package for what

| You want to | Use |
|---|---|
| read `.SAO`, `.RSF`, `.MMM`, `.RIQ` or NGI files | Pynasonde |
| get critical frequencies, true heights and MUF(3000) at the station | Pynasonde, [day scaler](../dev/digisonde/scaler/vision.md) |
| follow rays through a density profile | [skymamba, quick start](https://skymamba.readthedocs.io/en/latest/user/quickstart/) |
| find the rays between two places, the skip distance or several hops | [skymamba, which solver](https://skymamba.readthedocs.io/en/latest/user/choosing/) |
| calculate an ionogram from a density, to compare it with a measured one | [skymamba, ionogram example](https://skymamba.readthedocs.io/en/latest/examples/vertical_ionogram/) |
