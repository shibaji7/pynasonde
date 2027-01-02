"""Load an RSF file with `pynasonde` and look at its parts.

1. Point `RsfExtractor` at a `.RSF` file.
2. Call `extract()` to parse the file into `rsf_data_units`.
3. Look at headers or frequency groups, or get a table with `to_pandas()`.

The file is made up by `made_up_files.py`. Set `RSF_FILE` to read your own.
"""

import os

from pynasonde.digisonde.parsers.rsf import RsfExtractor

file = os.environ.get("RSF_FILE")
if not file:
    from made_up_files import write_rsf

    file = str(write_rsf())

extractor = RsfExtractor(file, extract_time_from_name=True, extract_stn_from_name=True)
extractor.extract()

# Print the first header and frequency group.
print(extractor.rsf_data.rsf_data_units[0].header)
print(extractor.rsf_data.rsf_data_units[0].frequency_groups[0])
