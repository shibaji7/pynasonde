# DriftBase connector

`pynasonde.digisonde.driftbase` — `DriftBaseConnector` reads drift velocities, drift files and sky maps
from DriftBase, the drift database of GIRO. For ionograms and scaled values see [DIDBase](didbase.md).

:::{admonition} Install and access
:class: note

`pip install "pynasonde[digisonde-db]"` and the Firebird client library (on Ubuntu:
`sudo apt-get install libfbclient2`). You need your own user name and password from
[GIRO](https://giro.uml.edu/), and their rules for the use of the data apply.
:::

## Which method for what

| You want | Method | You get |
|----------|--------|---------|
| to know whether the access works | `DriftBaseConnector.ping` | nothing, or an error that names the problem |
| the stations | `stations` | a table; this call can be slow |
| drift velocities | `fetch_velocity` | a table with one row for each measurement |
| raw Doppler spectra | `fetch_drift_files` | `.DFT` files for [`DftExtractor`](parsers/dft.md) |
| sky maps | `fetch_sky_files` | `.SKY` files for [`SkyExtractor`](parsers/sky.md) |
| who scaled the drift data | `experts` | a table |

## Use

```python
import os

from pynasonde.digisonde.driftbase import DriftBaseConnector
from pynasonde.digisonde.parsers.sky import SkyExtractor

login = dict(
    url=os.environ["DRIFTBASE_URL"],  # jdbc:firebirdsql://host/drift
    user=os.environ["DRIFTBASE_USER"],
    password=os.environ["DRIFTBASE_PASSWORD"],
    role="COMMON",
)
with DriftBaseConnector(**login) as db:
    velocity = db.fetch_velocity("BC840", "2024-04-08", "2024-04-08")
    files = db.fetch_sky_files("BC840", "2024-04-08", "2024-04-08", out_dir="sky")

sky = SkyExtractor(str(files[0]), extract_time_from_name=True, extract_stn_from_name=True)
sky.extract()
points = sky.to_pandas()
```

A measurement can be scaled by several experts. By default you get the one that DriftBase names as
the best; `prefer_best=False` gives all of them.

## Reference

```{eval-rst}
.. automodule:: pynasonde.digisonde.driftbase
   :members:
```
