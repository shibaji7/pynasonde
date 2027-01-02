"""Scaling with OpenCV, Viterbi and physics, tested on made-up ionograms only."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2", reason="needs pynasonde[digisonde-scaler]")
pytest.importorskip("scipy", reason="needs pynasonde[digisonde-scaler]")

from fake_ionogram_files import write_mmm, write_rsf

from pynasonde.digisonde.scaler import vision
from pynasonde.digisonde.scaler.vision import critical, day, grid, image, synthetic

MHZ = np.arange(2.0, 5.0, 0.1).round(2)


# --- reading -----------------------------------------------------------------


def _amplitudes(heights=128, at=40):
    db = np.zeros((len(MHZ), heights))
    db[:, at : at + 2] = 48
    return db


def test_rsf_reader(tmp_path):
    db = _amplitudes()
    db[:, 60] = 6  # below the noise level
    code = np.full(len(MHZ), 2)
    code[3] = 15
    write_rsf(tmp_path / "a.RSF", MHZ, db, code=code)
    e = vision.read_echo_grid(tmp_path / "a.RSF")

    np.testing.assert_allclose(e.frequency_mhz, MHZ)
    np.testing.assert_allclose(e.height_km, 80 + 5 * np.arange(128))
    assert e.time == dt.datetime(2030, 2, 1, 12, 34, 56)
    assert not e.sent[3] and e.sent.sum() == len(MHZ) - 1
    assert (e.amplitude_db[3] == 0).all() and (e.amplitude_db[:, 60] == 0).all()
    assert (np.delete(e.amplitude_db, 3, 0)[:, 40:42] == 48).all()
    table = e.to_dataframe()
    assert len(table) == 2 * (len(MHZ) - 1) and set(table["mode"]) == {"O"}


def test_rsf_noise_floor_goes(tmp_path):
    db = np.full((len(MHZ), 128), 21.0)
    db[:, 40] = 48
    write_rsf(tmp_path / "a.RSF", MHZ, db)
    e = vision.read_echo_grid(tmp_path / "a.RSF")
    assert set(np.nonzero(e.amplitude_db)[1]) == {40}


def test_time_comes_from_the_name_first(tmp_path):
    path = tmp_path / "XX000_2031002030405.RSF"
    write_rsf(path, MHZ, _amplitudes())
    assert vision.read_echo_grid(path).time == dt.datetime(2031, 1, 2, 3, 4, 5)


def test_oblique_and_unknown_files(tmp_path):
    write_rsf(tmp_path / "a.RSF", MHZ, _amplitudes(), tx="BBB")
    assert vision.read_echo_grid(tmp_path / "a.RSF") is None
    with pytest.raises(ValueError, match="RSF or .MMM"):
        vision.read_echo_grid(tmp_path / "a.SAO")
    (tmp_path / "short.RSF").write_bytes(b"123")
    with pytest.raises(ValueError, match="no complete block"):
        vision.read_echo_grid(tmp_path / "short.RSF")


def test_mmm_reader_keeps_only_the_o_mode(tmp_path):
    db = _amplitudes()
    x_mode = np.zeros(db.shape, bool)
    db[:, 70], x_mode[:, 70] = 48, True
    write_mmm(tmp_path / "a.MMM", MHZ, db, x_mode=x_mode)
    e = vision.read_echo_grid(tmp_path / "a.MMM")
    assert e.time == dt.datetime(2030, 2, 1, 12, 34, 56)
    np.testing.assert_allclose(e.frequency_mhz, MHZ)
    _, j = np.nonzero(e.amplitude_db)
    np.testing.assert_allclose(np.unique(e.height_km[j]), [260, 265])


def test_grid_from_canonical_table_goes_both_ways():
    e, _, _ = synthetic.make_ionogram(
        np.random.default_rng(1), time=dt.datetime(2030, 1, 1, 12)
    )
    table = e.to_dataframe()
    back = vision.echo_grid_from_dataframe(table)
    assert back.time == e.time
    pd.testing.assert_frame_equal(
        back.to_dataframe().drop(columns="time"),
        table.drop(columns="time"),
        check_exact=False,
    )


def test_grid_from_table_rejects_empty_input():
    empty = pd.DataFrame(
        columns=["frequency_mhz", "height_km", "amplitude_db", "mode"], dtype=float
    )
    with pytest.raises(ValueError, match="no echoes"):
        vision.echo_grid_from_dataframe(empty)
    with pytest.raises(ValueError, match="X mode"):
        row = {"frequency_mhz": 3.0, "height_km": 200.0, "amplitude_db": 40.0}
        vision.echo_grid_from_dataframe(pd.DataFrame([{**row, "mode": "O"}]), mode="X")


# --- image -------------------------------------------------------------------


def _empty_image():
    km = np.arange(80.0, 800.0, image.STEP_KM)
    return np.zeros((len(image.FREQUENCIES_MHZ), len(km)), np.float32), km


def test_clean_image_keeps_lines_and_drops_interference_and_specks():
    x, _ = _empty_image()
    x[20:120, 40] = 1  # a flat trace
    x[200, 20:90] = 1  # 350 km at one frequency
    x[300:302, 100] = 1  # a speck
    line = vision.clean_image(x)
    assert (line[25:115, 40] > 0.5).all()
    assert (line[195:206] == 0).all()
    assert (line[295:308] == 0).all()


def test_inner_edge_of_steep_lines_counts():
    line = np.zeros((60, 50), np.float32)
    line[20, 5:40] = line[35, 5:40] = 1
    out = image.keep_inner_edge(line, line > 0)
    assert (out[20, 8:37] == 1).all() and (out[35, 8:37] < 0.2).all()


def test_upper_lines_count_less():
    line = np.zeros((60, 100), np.float32)
    line[10:50, 30] = line[10:50, 60] = 1
    out = vision.weaken_upper_lines(line)
    assert (out[10:50, 30] == 1).all() and (out[12:48, 60] == 0.25).all()


@pytest.mark.parametrize("step", [0.025, 0.05, 0.1])
def test_image_does_not_depend_on_the_steps_of_the_sounder(step):
    f = np.arange(2.0, 9.0, step)
    km = np.arange(80.0, 800.0, 5.0)
    db = np.zeros((len(f), len(km)))
    db[:, 40] = 40
    e = vision.EchoGrid(f, km, db, np.ones(len(f), bool))
    x, mhz, high, seen = vision.ionogram_image(e)
    inside = (mhz > 2.05) & (mhz < 8.85)
    assert high[40] == km[40]
    assert seen[inside].all() and (x[inside, 40] > 0.9).all()
    assert x[:, 41:].max() == 0


# --- trace and foF2 ----------------------------------------------------------


def _scale_one(kind: str, seed: int):
    """foF2 and hmF2 minus their true values for one made-up ionogram."""
    rng = np.random.default_rng(seed)
    foe, fo2, hm2 = rng.uniform(2.3, 3.6), rng.uniform(6, 12), rng.uniform(230, 320)
    e, f, h = synthetic.make_ionogram(
        rng, foe, fo2, hm2, disturbances=kind.split(), fine=bool(seed % 2)
    )
    t = vision.trace_ionogram(e)
    like = vision.fof2_evidence(t.frequency_mhz, t.height_km, e.sent)
    best = critical.FOF2_MHZ[like.argmax()]
    truth = np.interp(t.frequency_mhz, f, h, left=np.nan, right=np.nan)
    use = np.isfinite(t.height_km) & (t.frequency_mhz > foe + 0.2)
    near = abs(t.height_km[use] - truth[use]) <= 15
    below = use & (t.frequency_mhz < best)
    q = vision.invert_trace(
        t.frequency_mhz[below], t.height_km[below], foe, best, 1.3, 65
    )
    return best - fo2, q.hmF2_km - hm2, near.mean()


def test_made_up_ionograms():
    """98.5 % of 600 such cases have foF2 within 0.2 MHz; here are 120 of them."""
    kinds = ["", "x", "far", "block", "rfi", "noise"]
    off = np.array([[_scale_one(k, 1000 + s) for s in range(20)] for k in kinds])
    good = abs(off[:, :, 0]) < 0.2
    assert good.mean() > 0.95
    assert (good.mean(1) >= 0.9).all(), dict(zip(kinds, good.mean(1)))
    assert (np.median(abs(off[:, :, 1]), axis=1) < 15).all()
    assert (off[:, :, 2].mean(1) > 0.95).all()  # share of the trace in place


def test_trace_of_an_empty_ionogram():
    f, km = np.arange(1.0, 10.0, 0.05), np.arange(80.0, 800.0, 5.0)
    e = vision.EchoGrid(f, km, np.zeros((len(f), len(km))), np.ones(len(f), bool))
    t = vision.trace_ionogram(e)
    assert np.isnan(t.height_km).all()
    assert (vision.fof2_evidence(f, t.height_km, e.sent) == 0).all()


def test_second_echo_is_not_the_trace():
    i = np.arange(40, 120)
    low, high = np.full(80, 20), np.full(80, 60)
    km = np.arange(160.0, 700.0, 5.0)  # index 20 is 260 km, index 60 is 460 km
    high[:] = np.argmin(abs(km - 520))
    h = vision.select_first_echo([(i, high), (i, low)], 380, km)
    assert np.nanmax(h) == 260


def test_made_up_ionograms_with_an_f1_layer():
    """The trace goes on over the F1 cusp and stops at foF2."""
    kinds = ["", "x", "far", "block"]
    reach, off = np.full((2, len(kinds), 30), np.nan)
    for k, kind in enumerate(kinds):
        for s in range(30):
            rng = np.random.default_rng(5000 + s)
            foe, fo2 = rng.uniform(2.3, 3.6), rng.uniform(6, 12)
            hm2, fo1 = max(rng.uniform(230, 320), 250), rng.uniform(1.35, 1.6) * foe
            fo2 = max(fo2, 1.35 * fo1)
            e, _, _ = synthetic.make_ionogram(
                rng, foe, fo2, hm2, fo1, disturbances=kind.split(), fine=bool(s % 2)
            )
            t = vision.trace_ionogram(e)
            like = vision.fof2_evidence(t.frequency_mhz, t.height_km, e.sent)
            off[k, s] = critical.FOF2_MHZ[like.argmax()] - fo2
            reach[k, s] = t.frequency_mhz[np.isfinite(t.height_km)].max() / fo2
    # 2 of 120 end in the wrong place, and 89 % have foF2 within 0.2 MHz
    assert ((reach < 0.75) | (reach > 1.1)).sum() <= 5, reach.round(2)
    assert (abs(off) < 0.2).mean() > 0.85


# Hand-made pieces of traces: frequencies (MHz) and heights (km) of their corners.
PIECE_KM = np.arange(160.0, 700.0, 5.0)


def _piece(mhz, km):
    i = np.arange(round(mhz[0] / 0.05), round(mhz[-1] / 0.05) + 1)
    h = np.interp(i * 0.05, mhz, km)
    return i, abs(PIECE_KM[:, None] - h).argmin(0)


def _first_echo(*pieces):
    """First, last frequency (MHz) and heights of the trace from these pieces."""
    h = vision.select_first_echo([_piece(*p) for p in pieces], 320, PIECE_KM)
    at = np.flatnonzero(np.isfinite(h))
    return at[0] * 0.05, at[-1] * 0.05, h


F2_TRACE = ([5.0, 6.0, 7.5, 8.5, 9.0], [330, 330, 380, 450, 520])
F1_TRACE = ([3.0, 3.6, 4.0], [200, 210, 250])
F2_AFTER_CUSP = ([4.0, 4.1, 5.0, 7.0, 8.0, 8.5], [400, 400, 320, 330, 390, 500])


def test_a_short_stub_is_not_the_trace():
    """A long trace rises, so its median height is above that of a stub beside it."""
    begin, end, _ = _first_echo(([5.0, 5.6], [315, 315]), F2_TRACE)
    assert (begin, end) == pytest.approx((5.0, 9.0))


def test_a_long_trace_high_above_is_not_the_first_echo():
    far = ([3.2, 9.0], [565, 570])
    begin, end, h = _first_echo(([3.0, 4.2], [230, 260]), far)
    assert (begin, end) == pytest.approx((3.0, 4.2)) and np.nanmax(h) == 260


@pytest.mark.parametrize("first", [4.2, 4.0, 3.95])
def test_trace_goes_on_over_the_cusp(first):
    """The height jumps at the F1 cusp; the pieces may overlap by a step or two."""
    mhz, km = F2_AFTER_CUSP
    begin, end, h = _first_echo(F1_TRACE, ([first, *mhz[2:]], [400, *km[2:]]))
    assert (begin, end) == pytest.approx((3.0, 8.5))
    assert h[round(4.0 / 0.05)] == 250  # the lower piece stays as it is


def test_a_distant_transmitter_is_not_joined_at_a_cusp():
    _, end, _ = _first_echo(F1_TRACE, ([4.1, 9.0], [440, 445]))
    assert end == pytest.approx(4.0)


def test_long_flat_end_is_cut():
    """It is longer than the trace, and lifts the median height of both."""
    mhz, km = [3.0, 5.0, 6.0, 6.5, 6.7, 14.0], [240, 260, 320, 420, 560, 565]
    begin, end, _ = _first_echo((mhz, km))
    assert begin == pytest.approx(3.0) and end == pytest.approx(6.7, abs=0.2)


@pytest.mark.parametrize("cusp_km", [320, 380, 440])
def test_the_f1_cusp_is_not_cut(cusp_km):
    """It also turns from steep to flat, but the F2 trace goes up again."""
    mhz = [2.5, 3.4, 3.6, 3.7, 7.0, 7.8, 8.2]
    km = [200, 220, cusp_km, cusp_km, cusp_km, cusp_km + 60, cusp_km + 180]
    begin, end, _ = _first_echo((mhz, km))
    assert (begin, end) == pytest.approx((2.5, 8.2))


def test_a_step_in_a_high_trace_is_not_its_end():
    """At night the whole trace is high, and goes on behind a step of 100 km."""
    _, end, _ = _first_echo(([1.9, 2.6, 2.8, 4.4], [330, 350, 440, 485]))
    assert end == pytest.approx(4.4)


def test_opencv_threads_are_restored():
    import cv2

    before = cv2.getNumThreads()
    e, _, _ = synthetic.make_ionogram(np.random.default_rng(0))
    vision.trace_ionogram(e)
    assert cv2.getNumThreads() == before


# --- evidence and paths ------------------------------------------------------


def test_path_through_time_bridges_a_time_without_evidence():
    values = np.arange(2.0, 8.0, 0.05)
    truth = np.array([4.0, 4.2, 4.4, 4.6, 4.8])
    like = -0.5 * ((values - truth[:, None]) / 0.1) ** 2
    like[2] = 0
    mean, off = vision.path_through_time(like, values, 0.3)
    np.testing.assert_allclose(mean, truth, atol=0.05)
    assert off.argmax() == 2


def test_foe_separates_e_from_f_echoes():
    e, f = np.arange(2.0, 3.01, 0.1), np.arange(3.4, 5.0, 0.1)
    like = vision.foe_evidence(e, f)
    best = critical.FOE_MHZ[like == like.max()]
    assert best.min() > 2.95 and best.max() < 3.45


def test_fof1_is_the_bend_from_steep_to_flat():
    f = np.arange(3.0, 7.0, 0.05)
    h = np.where(f < 4.5, 200 + 80 * (f - 3), 320 + 5 * (f - 4.5))
    like = vision.fof1_evidence(f, h)
    assert critical.FOF1_MHZ[like.argmax()] == pytest.approx(4.5, abs=0.05)
    assert vision.fof1_evidence(f, 200 + 30 * (f - 3)).max() < 0.1


def test_blocked_frequencies():
    f = np.arange(2.0, 10.0, 0.1)
    hit = np.ones((20, len(f)), bool)
    band = (f > 5) & (f < 5.5)
    hit[1:, band] = False
    np.testing.assert_array_equal(critical.blocked_frequencies(f, hit), band)


# --- true heights ------------------------------------------------------------


def test_group_index_without_field():
    assert vision.group_index(0.5, 1e-9, 60) == pytest.approx(2**0.5, abs=1e-3)


@pytest.mark.parametrize(
    "foe, f1, h1, f2, h2, scale",
    [
        (3.3, None, 185, 8, 250, 40),
        (3.3, None, 185, 11, 290, 50),
        (3.0, 4.6, 185, 7, 260, 45),
        (3.5, 5.0, 190, 9.5, 280, 55),
        (2.5, None, 185, 6, 230, 35),
        (3.3, 4.8, 180, 8, 320, 60),
    ],
)
@pytest.mark.parametrize("field, step", [((1.25, 60), 0.05), ((1.3, 68), 0.1)])
def test_true_heights_of_known_profiles(foe, f1, h1, f2, h2, scale, field, step):
    z = np.arange(60, 500, 0.05)
    fn = synthetic.plasma_profile(z, foe, f2, 110, h2, f1, h1, scale)
    f = np.arange(2, f2 * 0.985, step)
    f = f[abs(f - foe) > 0.15]
    below = z <= h2
    h = synthetic.virtual_heights(f, z[below], fn[below], *field)
    h += np.random.default_rng(0).normal(0, 3, len(f))
    ok = h < 750
    q = vision.invert_trace(f[ok], h[ok], foe, f2, *field, foF1=f1)
    assert q.hmE_km == pytest.approx(110, abs=4)
    assert -15 < q.hmF2_km - h2 < 8
    assert (np.diff(q.height_km) <= 1e-6).all()  # from the peak down, never back
    if f1:
        assert q.hmF1_km == pytest.approx(z[below][fn[below] >= f1 * 0.9999][0], abs=12)
    else:
        assert np.isnan(q.hmF1_km)


def test_true_heights_need_a_trace():
    with pytest.raises(ValueError, match="no point"):
        vision.invert_trace([9.0], [300.0], 3.0, 8.0, 1.3, 65)


# --- a whole day -------------------------------------------------------------

FIELD = dict(gyro_mhz=1.3, dip_deg=65.0, lat_deg=40.0, lon_deg=0.0)
DATE = dt.datetime(2030, 6, 1)


def _made_up_day(hours, shift_km=0.0):
    rng = np.random.default_rng(5)
    out, truth = [], []
    for t in hours:
        fo2 = 8 + 1.5 * np.sin((t - 9) / 2)
        e, _, _ = synthetic.make_ionogram(
            rng, 3.2, fo2, 270, foF1=4.6, time=DATE + dt.timedelta(hours=float(t))
        )
        e.height_km = e.height_km + shift_km
        out.append(e)
        truth.append(fo2)
    return out, np.array(truth)


@pytest.fixture(scope="module")
def whole_day():
    hours = np.arange(9.0, 13.01, 0.25)
    soundings, truth = _made_up_day(hours)
    return soundings, truth, vision.scale_day(soundings, **FIELD)


def test_scale_day_finds_the_known_values(whole_day):
    _, truth, d = whole_day
    assert len(d) == len(truth) and (d.n == 1).all()
    assert d.time.iloc[0] == pd.Timestamp("2030-06-01 09:00")
    assert (d.zenith < 50).all()
    assert abs(d.foF2 - truth).max() < 0.2
    assert abs(d.foE - 3.2).max() < 0.2
    assert abs(d.hmF2 - 270).median() < 15
    assert d.good_F2.all() and d.good_E.all() and d.good_hmE.mean() > 0.9
    assert (d.hmE < d.hmF2).all()
    assert d.hmF1.notna().equals(d.good_F1)


def test_muf_follows_the_standard_curve():
    """Factors of the URSI handbook, and not those of a flat Earth."""
    mhz = np.array([5.0, 6.0, 7.0, 8.0])
    muf, beyond = vision.muf3000(mhz, np.array([250.0, 260, 300, 800]))
    assert muf == pytest.approx(7 * 3.65) and beyond
    muf, beyond = vision.muf3000(mhz[:3], np.array([250.0, 260, 300]))
    assert muf == pytest.approx(7 * 3.65) and not beyond  # it may go on
    nothing, beyond = vision.muf3000(mhz, np.array([110.0, np.nan, 900, 120]))
    assert np.isnan(nothing) and not beyond


def test_scale_day_finds_the_muf(whole_day):
    soundings, truth, d = whole_day
    assert d.good_MUF.mean() > 0.8
    assert np.allclose(d.M3000F2, d.MUF3000 / d.foF2)
    for i in (0, len(truth) // 2):
        rng = np.random.default_rng(1)
        _, f, h = synthetic.make_ionogram(rng, 3.2, truth[i], 270, foF1=4.6)
        known, _ = vision.muf3000(f[f > 4.6], h[f > 4.6])
        assert d.MUF3000[i] == pytest.approx(known, rel=0.05)


def test_scale_day_takes_off_the_height_offset(whole_day):
    _, _, plain = whole_day
    hours = np.arange(9.0, 13.01, 0.25)
    shifted, _ = _made_up_day(hours, shift_km=10.0)
    d = vision.scale_day(shifted, height_offset_km=10.0, **FIELD)
    assert abs(d.foF2 - plain.foF2).max() < 0.1
    assert abs(d.hmF2 - plain.hmF2).median() < 3


def test_scale_day_leaves_out_what_it_cannot_use(tmp_path, whole_day):
    soundings, _, plain = whole_day
    write_rsf(tmp_path / "oblique.RSF", MHZ, _amplitudes(), tx="BBB")
    (tmp_path / "broken.RSF").write_bytes(b"123")
    other_day, _ = _made_up_day([9.0])
    other_day[0].time += dt.timedelta(days=1)
    more = [*soundings, tmp_path / "oblique.RSF", tmp_path / "broken.RSF", *other_day]
    pd.testing.assert_frame_equal(vision.scale_day(more, **FIELD), plain)


def test_scale_day_with_gaps_and_nothing(whole_day):
    soundings, _, _ = whole_day
    d = vision.scale_day([*soundings[:5], *soundings[-5:]], **FIELD)
    assert d.hmF2[d.n == 0].isna().all() and (d.n == 0).any()
    assert vision.scale_day([], **FIELD).empty
    assert vision.scale_day(soundings, date="2031-01-01", **FIELD).empty


@pytest.mark.parametrize("peak_km, kept", [(140, False), (270, True), (1209, False)])
def test_scale_day_drops_impossible_heights(monkeypatch, whole_day, peak_km, kept):
    """A trace that ends too early can give a peak far above the ionosphere."""
    real = day.invert_trace

    def moved(*args, **kwargs):
        q = real(*args, **kwargs)
        return dataclasses.replace(q, hmF2_km=float(peak_km), hmF1_km=200.0)

    monkeypatch.setattr(day, "invert_trace", moved)
    soundings, _, plain = whole_day
    d = vision.scale_day(soundings[:3], **FIELD)
    assert (d.hmF2.notna() == kept).all() and (d.hmF1.notna() == kept).all()
    same = ["foE", "foF1", "foF2", "hmE"]
    assert d[same].notna().all().all() and plain[same].notna().all().all()


def test_scale_day_needs_a_time():
    e, _, _ = synthetic.make_ionogram(np.random.default_rng(0))
    with pytest.raises(ValueError, match="no time"):
        vision.scale_day([e], **FIELD)


def test_one_sounding_between_two_steps(whole_day):
    soundings, _, _ = whole_day
    e = vision.EchoGrid(
        **{**vars(soundings[0]), "time": DATE.replace(hour=9, minute=7)}
    )
    d = vision.scale_day([e], **FIELD)
    assert list(d.hour) == [9.25] and d.n.iloc[0] == 1


def test_zenith_angle_knows_the_equation_of_time():
    noon = day._zenith(0.0, 0.0, dt.date(2030, 11, 3), np.array([11.727, 12.0]))
    assert noon[0] == pytest.approx(15.1, abs=0.3)
    assert noon[1] > noon[0]


def test_field_helper():
    pytest.importorskip("PyIRI")
    gyro, dip = vision.gyro_and_dip(40.0, 0.0, 2024.0)
    assert 1.0 < gyro < 1.3 and 50 < dip < 60


def test_synthetic_rejects_unknown_disturbances():
    with pytest.raises(ValueError, match="aurora"):
        synthetic.make_ionogram(np.random.default_rng(0), disturbances=["aurora"])


def test_lazy_names():
    from pynasonde.digisonde import scaler

    assert scaler.scale_day is vision.scale_day
    assert "trace_ionogram" in dir(vision)
    with pytest.raises(AttributeError):
        vision.nothing
    assert grid.EchoGrid is vision.EchoGrid
