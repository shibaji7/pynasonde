"""Plots of the vision scaler, and its table input against the parsers."""

from __future__ import annotations

import datetime as dt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

pytest.importorskip("cv2", reason="needs pynasonde[digisonde-scaler]")
pytest.importorskip("scipy", reason="needs pynasonde[digisonde-scaler]")
pytest.importorskip("lxml", reason="needs pynasonde[digisonde]")

from fake_ionogram_files import write_mmm, write_rsf

from pynasonde import plot_style as ps
from pynasonde.digisonde.digi_plots import plot_day_comparison, plot_ionogram_steps
from pynasonde.digisonde.scaler import vision
from pynasonde.digisonde.scaler.vision.synthetic import make_ionogram


@pytest.fixture(autouse=True)
def _close():
    before = dict(plt.rcParams)
    yield
    plt.close("all")
    assert dict(plt.rcParams) == before  # the plots change no global setting


def _table():
    return pd.DataFrame(
        {
            "hour": [12.0, 13.0, 14.0],
            "foE": [3.0, 3.1, 3.2],
            "off_E": [0.1, 0.3, 0.1],
            "foF1": [4.5, 4.6, 4.7],
            "foF2": [8.0, 8.1, 8.2],
            "off_F2": [0.1, 0.1, 0.5],
            "hmE": [110, 111, 112],
            "E_points": [5, 2, 3],
            "hmF1": [180, 181, 182],
            "hmF2": [270, 280, 290],
            "good_F1": [True, False, True],
        }
    )


def _own(ax, layer):
    color = ps.LAYER_COLORS[layer]
    line = next(x for x in ax.lines if to_hex(x.get_color()) == color)
    return np.isfinite(np.asarray(line.get_ydata(), float)).tolist()


def test_day_comparison_leaves_out_uncertain_values(tmp_path):
    other = _table()[["hour", "foF2", "hmF2"]]
    fig = plot_day_comparison(
        {"Station A": _table(), "Station B": _table()},
        {"Station A": other},
        other_label="Other",
        hour_lim=(12, 14),
    )
    axes = np.array(fig.axes).reshape(2, 2)
    assert axes[0, 0].get_title(loc="left") == "Station A"
    assert _own(axes[0, 0], "F2") == [True, True, False]
    assert _own(axes[0, 0], "E") == [True, False, True]
    assert _own(axes[0, 0], "F1") == _own(axes[0, 1], "F1") == [True, False, True]
    assert _own(axes[0, 1], "E") == [True, False, True]
    assert [x.get_marker() for x in axes[0, 0].lines].count("x") == 1
    assert [x.get_marker() for x in axes[1, 0].lines].count("x") == 0
    assert axes[0, 0].get_ylim() == axes[1, 0].get_ylim() == (1.5, 13.0)
    assert [t.get_text() for t in fig.legends[0].get_texts()][-1] == "Other"
    assert fig.get_figwidth() == ps.WIDTH_IN
    fig.savefig(tmp_path / "day.png", dpi=60)
    assert (tmp_path / "day.png").stat().st_size > 0


def test_day_comparison_without_other_source():
    fig = plot_day_comparison({"A": _table()[["hour", "foF2"]]})
    assert len(fig.legends[0].get_texts()) == 3
    with pytest.raises(ValueError, match="at least one"):
        plot_day_comparison({})


def test_ionogram_steps(tmp_path):
    rng = np.random.default_rng(3)
    echoes = [make_ionogram(rng, 3.0, fo)[0] for fo in (7.0, 9.0)]
    traces = [vision.trace_ionogram(e) for e in echoes]
    fig = plot_ionogram_steps(
        echoes,
        traces,
        ["first", "second"],
        [{"foE": 3.0, "foF2": 7.0}, {"foF1": np.nan, "foF2": 9.0}],
        [{"foF2": 7.1}, {}],
        other_label="Other",
    )
    axes = np.array(fig.axes).reshape(2, 3)
    assert axes[1, 0].get_title(loc="left") == "second"
    assert len(axes[0, 2].lines) == 4 and len(axes[1, 2].lines) == 2
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert texts == ["Trace", "foE", "foF2", "Other"]
    fig.savefig(tmp_path / "steps.png", dpi=60)
    assert (tmp_path / "steps.png").stat().st_size > 0


def test_ionogram_steps_checks_its_input():
    e = make_ionogram(np.random.default_rng(0))[0]
    with pytest.raises(ValueError):
        plot_ionogram_steps([e], [], ["a"])
    with pytest.raises(ValueError):
        plot_ionogram_steps([], [], [])


@pytest.mark.parametrize("kind", ["rsf", "mmm"])
def test_parser_table_gives_the_same_echoes_as_the_reader(tmp_path, kind):
    from pynasonde.digisonde.parsers.mmm import ModMaxExtractor
    from pynasonde.digisonde.parsers.rsf import RsfExtractor

    rng = np.random.default_rng(0)
    mhz = np.arange(2.0, 5.1, 0.1).round(2)
    db = np.zeros((len(mhz), 128))
    db[:, 40:42] = 48
    db[rng.random(db.shape) < 0.05] = 30
    path = tmp_path / f"XX000_2030032123456.{kind.upper()}"
    (write_rsf if kind == "rsf" else write_mmm)(path, mhz, db)
    parser = (RsfExtractor if kind == "rsf" else ModMaxExtractor)(str(path))
    parser.extract()
    a = vision.read_echo_grid(path)
    b = vision.echo_grid_from_dataframe(parser.to_pandas(), source_format=kind)
    assert a.time == b.time == dt.datetime(2030, 2, 1, 12, 34, 56)
    np.testing.assert_allclose(a.frequency_mhz, b.frequency_mhz)
    np.testing.assert_allclose(a.height_km, b.height_km)
    np.testing.assert_allclose(a.amplitude_db, b.amplitude_db)
