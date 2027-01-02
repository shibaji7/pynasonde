# Digisonde parsers

`pynasonde.digisonde.parsers` — SAO, SKY, DFT, RSF, DVL, EDP, SBF, MMM, and image parsers.

```{toctree}
:maxdepth: 1

sao
sky
image
dft
rsf
sbf
mmm
grm
edp
dvl
```

## Examples

```py
from pynasonde.digisonde.parsers.sky import SkyExtractor

ext = SkyExtractor('path/to/file.SKY', extract_time_from_name=True)
df = ext.extract().to_pandas()
```
