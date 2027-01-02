# RIQ Datatypes (pynasonde.vipir.riq.datatypes)

This section documents the dataclasses that represent RIQ configuration tables.

```{toctree}
:maxdepth: 1

sct
pct
```
## Quick start

```py
from pynasonde.vipir.riq.datatypes.sct import SctType

sct = SctType()
print(sct.station.rx_count)
sct.dump_sct()
```
