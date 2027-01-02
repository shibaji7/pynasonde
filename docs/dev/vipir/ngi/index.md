# VIPIR Ionogram (pynasonde.vipir.ngi)

This section documents the NGI ionogram sub-package.

```{toctree}
:maxdepth: 1

source
plotlib
utils
scale
```
## Quick start

```py
from pynasonde.vipir.ngi.source import DataSource, Dataset

src = DataSource(source_folder="data/", file_ext="*.ngi.bz2")
ds = Dataset()
# ds.__initialize__(xr.open_dataset(src.file_names[0]))
```
