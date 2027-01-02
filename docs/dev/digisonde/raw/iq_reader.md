# IQ File Reader — `iq_reader`

`pynasonde.digisonde.raw.iq_reader` — streaming reader for time-partitioned one-second IQ binary files.

---

## IQStream

Mirrors the Julia `IQStream` object.  Manages file handles across second boundaries and exposes a simple `read_samples()` interface.

```{eval-rst}
.. autoclass:: pynasonde.digisonde.raw.iq_reader.IQStream
   :members: read_samples, close
```

---

## Module-level helpers

`get_frequencies` — scan the directory tree and return center / sample frequencies from the first `.bin` filename found.

```{eval-rst}
.. autofunction:: pynasonde.digisonde.raw.iq_reader.get_frequencies
```

`get_channels` — list the unique channel tags (e.g. `ch0`, `ch1`) present in the current minute directory.

```{eval-rst}
.. autofunction:: pynasonde.digisonde.raw.iq_reader.get_channels
```

---

## File layout

IQ recordings follow the naming convention:

```
<root>/YYYY-mm-dd/HH/MM/<timestamp>_<channel>_fc<kHz>kHz_bw<kHz>kHz.bin
```

Each `.bin` file contains exactly one second of interleaved 16-bit little-endian I and Q samples (4 bytes per complex sample).

## Quick start

```python
import datetime as dt
from pynasonde.digisonde.raw.iq_reader import IQStream, get_channels

epoch = dt.datetime(2023, 10, 14, 16, 0, 0, tzinfo=dt.timezone.utc)
dir_iq = "/media/chakras4/69F9D939661D263B"

# Discover available channels
channels = get_channels(dir_iq, epoch)
print(channels)  # e.g. ['ch0', 'ch1']

# Open a stream and read one second of samples
stream = IQStream(dir_iq, epoch, rx_tag="ch0")
samples = stream.read_samples(epoch)   # np.ndarray of np.complex64
stream.close()
```
