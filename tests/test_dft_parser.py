"""Tests for the DFT parser with made-up data."""

from made_up_files import write_dft

from pynasonde.digisonde.parsers.dft import DftExtractor


def test_dft_header_and_spectra(tmp_path):
    extractor = DftExtractor(str(write_dft(tmp_path)), True, True)
    extractor.extract()
    header = extractor.blocks[0].header
    assert (header.year, header.doy, header.hour) == (30, 152, 16)
    assert header.height_resolution == 2

    table = extractor.to_pandas()
    assert len(extractor.blocks) == 8 and len(table) == 8 * 16 * 128
    # the made-up layer moves up and lies above 200 km
    top = table.loc[table.amplitude.idxmax()]
    assert top.doppler_bin > 5
    assert 190 <= top.height_km <= 260
