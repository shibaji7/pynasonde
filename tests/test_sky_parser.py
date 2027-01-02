"""Focused tests for the SKY parser helper methods."""

import numpy as np
from made_up_files import write_sky

from pynasonde.digisonde.parsers.sky import SkyExtractor, get_indent


def test_get_indent_counts_spaces():
    assert get_indent("    line") == 4
    assert get_indent("line") == 0


def test_parse_header_helpers(tmp_path):
    sky_file = write_sky(tmp_path)

    extractor = SkyExtractor(
        str(sky_file), extract_time_from_name=True, extract_stn_from_name=True
    )
    extractor.extract()

    dataset = extractor.sky_struct["dataset"][0]
    assert dataset not in (None, {})
    assert extractor.stn_code == "XX000"

    df = extractor.to_pandas()
    assert not df.empty
    assert np.allclose(
        df["spect_dop_freq"].values,
        df["spect_dop"].values * extractor.delta_freq / extractor.n_fft,
    )
