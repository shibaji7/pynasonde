"""Regression tests for multi-record SAO parsing modes."""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from pynasonde.digisonde.parsers.sao import SaoExtractor


def _fake_multi_lines():
    ff_lines = [
        "FF202429910250003040120126101600007520000000001107301000080202560000820040000",
        "FF202429910250008040120126101600007520000000001107301000080202560000820040000",
        "FF202429910250013040120126101600007520000000001107301000080202560000820040000",
    ]
    lines = []
    for ff in ff_lines:
        lines.extend(
            [
                "HDR1",
                "HDR2",
                ff,
                "DATA1",
                "DATA2",
                "DATA3",
                "DATA4",
                "DATA5",
                "DATA6",
                "DATA7",
            ]
        )
    return lines


def _fake_structs():
    return [
        {
            "Scaled": {"foF2": 5.1, "hmF2": 250.0},
            "TH": [100.0, 120.0],
            "PF": [3.0, 3.5],
            "ED": [1.0e10, 1.1e10],
        },
        {
            "Scaled": {"foF2": 5.2, "hmF2": 260.0},
            "TH": [110.0, 130.0],
            "PF": [3.2, 3.7],
            "ED": [1.2e10, 1.3e10],
        },
        {
            "Scaled": {"foF2": 5.3, "hmF2": 270.0},
            "TH": [115.0, 140.0],
            "PF": [3.4, 3.9],
            "ED": [1.4e10, 1.5e10],
        },
    ]


def test_extract_auto_multi_scaled_and_height(monkeypatch):
    ex = SaoExtractor("BC840_20241025(299).SAO", extract_time_from_name=True)
    lines = _fake_multi_lines()
    structs = iter(_fake_structs())

    monkeypatch.setattr(ex, "read_file", lambda: lines)
    monkeypatch.setattr(ex, "_find_record_starts", lambda _lines: [0, 10, 20])
    monkeypatch.setattr(ex, "_extract_record_struct", lambda _section: next(structs))

    ex.extract(mode="auto")
    assert len(ex.sao_records) == 3
    assert ex.sao_records[0]["record_datetime"] == dt.datetime(2024, 10, 25, 0, 3, 0)
    assert ex.sao_records[-1]["record_datetime"] == dt.datetime(2024, 10, 25, 0, 13, 0)

    scaled = ex.get_scaled_datasets()
    assert isinstance(scaled, pd.DataFrame)
    assert len(scaled) == 3
    assert scaled["record_index"].tolist() == [0, 1, 2]
    assert "source_file" in scaled.columns

    hp = ex.get_height_profile()
    assert isinstance(hp, pd.DataFrame)
    assert hp["record_index"].nunique() == 3
    assert "source_file" in hp.columns


def test_extract_single_record_index_on_multi(monkeypatch):
    ex = SaoExtractor("BC840_20241025(299).SAO", extract_time_from_name=True)
    lines = _fake_multi_lines()
    structs = iter(_fake_structs())

    monkeypatch.setattr(ex, "read_file", lambda: lines)
    monkeypatch.setattr(ex, "_find_record_starts", lambda _lines: [0, 10, 20])
    monkeypatch.setattr(ex, "_extract_record_struct", lambda _section: next(structs))

    ex.extract(mode="single", record_index=1)
    assert len(ex.sao_records) == 1
    assert ex.sao_records[0]["record_datetime"] == dt.datetime(2024, 10, 25, 0, 8, 0)

    scaled = ex.get_scaled_datasets()
    assert len(scaled) == 1
    assert scaled["datetime"].iloc[0] == dt.datetime(2024, 10, 25, 0, 8, 0)


def test_extract_single_negative_index_on_multi(monkeypatch):
    ex = SaoExtractor("BC840_20241025(299).SAO", extract_time_from_name=True)
    lines = _fake_multi_lines()
    structs = iter(_fake_structs())

    monkeypatch.setattr(ex, "read_file", lambda: lines)
    monkeypatch.setattr(ex, "_find_record_starts", lambda _lines: [0, 10, 20])
    monkeypatch.setattr(ex, "_extract_record_struct", lambda _section: next(structs))

    ex.extract(mode="single", record_index=-1)
    assert len(ex.sao_records) == 1
    assert ex.sao_records[0]["record_datetime"] == dt.datetime(2024, 10, 25, 0, 13, 0)


def test_load_sao_files_propagates_mode_and_record_index(tmp_path, monkeypatch):
    calls = []
    for name in ["a.SAO", "b.SAO"]:
        (tmp_path / name).write_text("")

    def fake_extract(file, **kwargs):
        calls.append((file, kwargs))
        return pd.DataFrame(
            {
                "source_file": [file],
                "record_index": [kwargs.get("record_index", -1)],
                "mode": [kwargs.get("mode", "")],
            }
        )

    monkeypatch.setattr(SaoExtractor, "extract_SAO", staticmethod(fake_extract))

    out = SaoExtractor.load_SAO_files(
        folders=[str(tmp_path)],
        ext="*.SAO",
        n_procs=1,
        extract_time_from_name=False,
        extract_stn_from_name=False,
        func_name="scaled",
        mode="single",
        record_index=5,
    )

    assert isinstance(out, pd.DataFrame)
    assert len(out) == 2
    assert out["record_index"].tolist() == [5, 5]
    assert out["mode"].tolist() == ["single", "single"]
    assert [Path(c[0]).name for c in calls] == ["a.SAO", "b.SAO"]


@pytest.mark.parametrize("preface", ["FF", "FE"])
def test_day_file_of_either_preface_is_split(tmp_path, preface):
    """Older sounders write FE in place of FF, and another second index line."""
    first = "".join(f"{n:3d}" for n in [5, 1, 77] + 37 * [0])
    second = "".join(f"{n:3d}" for n in [120, 2] + 38 * [0])
    lines = []
    for minute in (0, 5, 10):
        lines += [first, second, "  1.300 70.000", "made-up sounder"]
        lines += [f"{preface}2030152060112{minute:02d}05240", "  7.000  3.000"]
    assert SaoExtractor._find_record_starts(lines) == [0, 6, 12]
    assert SaoExtractor._detect_sao_layout(lines) == "multi"
    assert SaoExtractor._parse_ff_datetime(lines[10]) == dt.datetime(2030, 6, 1, 12, 5)
