# DIDBase connector

`pynasonde.digisonde.didbase` — `DidBaseConnector` reads ionograms and scaled values from DIDBase, the
ionogram database of GIRO. For drift velocities and sky maps see [DriftBase](driftbase.md).

:::{admonition} Install and access
:class: note

`pip install "pynasonde[digisonde-db]"` and the Firebird client library (on Ubuntu:
`sudo apt-get install libfbclient2`). You need your own user name and password from
[GIRO](https://giro.uml.edu/), and their rules for the use of the data apply.
:::

## Which method for what

| You want | Method | You get |
|----------|--------|---------|
| to know whether the access works | `DidBaseConnector.ping` | nothing, or an error that names the problem |
| the stations | `stations` | a table |
| the ionogram files (MMM, RSF, SBF, SAO) | `fetch_files` | the files in a folder |
| the echoes of raw ionograms | `fetch_dataframe` | one table, as from the [parsers](parsers/index.md) |
| scaled values such as foF2 | `fetch_scaled_params` | a table with one row for each sounding |
| the names of the scaled values | `scaled_params_catalog` | a table |

## Use

Keep the password out of your code, for example in environment variables:

```python
import os

from pynasonde.digisonde.didbase import DidBaseConnector

login = dict(
    url="jdbc:firebirdsql://didbase.giro.uml.edu/didb",
    user=os.environ["DIDBASE_USER"],
    password=os.environ["DIDBASE_PASSWORD"],
    role="COMMON",
)
DidBaseConnector.ping(**login)  # once, to check the access

with DidBaseConnector(**login) as db:
    values = db.fetch_scaled_params("BC840", "2024-04-08", "2024-04-08", ["foF2", "hF"])
    files = db.fetch_files("BC840", "2024-04-08", "2024-04-08", fmt="MMM", out_dir="ionograms")
```

The dates include the whole last day. MMM and RSF files go straight into the
[day scaler](scaler/vision.md):

```python
from pynasonde.digisonde.scaler import scale_day

day = scale_day(files, gyro_mhz=1.4, dip_deg=66, lat_deg=40.0, lon_deg=-105.3)
```

## Reference

```{eval-rst}
.. automodule:: pynasonde.digisonde.didbase
   :members:
```
