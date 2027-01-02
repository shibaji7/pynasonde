"""The OpenCV and Viterbi scaler on made-up VIPIR soundings with known values."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from pynasonde.digisonde.scaler.vision import scale_day, trace_ionogram
from pynasonde.digisonde.scaler.vision.synthetic import plasma_profile, virtual_heights
from pynasonde.vipir.analysis import (
    IonogramScaler,
    echo_grid_from_ngi,
    echo_grid_from_riq,
)

GYRO, DIP = 1.25, 63.0
KHZ = 1000 * 1.0045 ** np.arange(0, 640)  # 1 to 17.6 MHz, steps grow with frequency
KM = 60 + 1.5 * np.arange(600)
TIME = dt.datetime(2024, 6, 1, 16)


def sounding(seed=0, foF2=7.0, foE=2.8, hmF2=270.0, es=False, rfi=False):
    """Level above the noise (dB) and polarization angle at each frequency and height."""
    rng = np.random.default_rng(seed)
    mhz = KHZ / 1e3
    db = np.abs(rng.normal(0, 2.5, (len(KHZ), len(KM))))
    angle = rng.uniform(-180, 180, db.shape)
    z = np.arange(60.0, 500.0, 0.1)
    fn = plasma_profile(z, foE, foF2, hmF2=hmF2)
    f = mhz[(mhz > 1.6) & (mhz < 0.997 * foF2) & (abs(mhz - foE) > 0.06)]
    h = virtual_heights(f, z[z <= hmF2], fn[z <= hmF2], GYRO, DIP)

    def put(at_mhz, at_km, level, sign):
        for x, y in zip(at_mhz, at_km):
            if KM[0] < y < KM[-1] and rng.random() > 0.08:
                i = int(abs(mhz - x).argmin())
                pulse = level + rng.normal(0, 3) - ((KM - y) / 4.0) ** 2
                on = pulse > db[i]
                db[i, on] = pulse[on]
                angle[i, on] = sign * 90 + rng.normal(0, 12, on.sum())

    up = f > foE
    x_mode = np.sqrt(f[up] ** 2 + f[up] * GYRO)
    put(f, h, 32, -1)
    put(f[up], 2 * h[up], 20, -1)
    put(x_mode, h[up], 30, 1)
    if es:  # sporadic E and its second echo, as strong as the F trace
        flat = mhz[(mhz > 1.6) & (mhz < 4.0)]
        put(flat, np.full(len(flat), 112.0), 42, -1)
        put(flat, np.full(len(flat), 224.0), 32, -1)
    if rfi:
        for i in rng.integers(450, 640, 12):
            on = rng.random(len(KM)) < 0.3
            db[i, on] = rng.uniform(15, 35, on.sum())
            angle[i, on] = rng.uniform(-180, 180, on.sum())
    return db, angle


def echo_table(db, angle, least=6.0, time=TIME):
    i, j = np.nonzero(db >= least)
    return pd.DataFrame(
        dict(
            frequency_khz=KHZ[i],
            height_km=KM[j],
            amplitude_db=db[i, j] + 20,
            snr_db=db[i, j],
            polarization_deg=angle[i, j],
            time=pd.Timestamp(time, tz="UTC"),
        )
    )


def ngi_dataset(db, angle):
    is_o = angle < 0
    return SimpleNamespace(
        Frequency=KHZ,
        Range=KM,
        O_mode_power=np.where(is_o, db, np.minimum(db, db / 2)) + 30,
        X_mode_power=np.where(is_o, np.minimum(db, db / 2), db) + 30,
        time=TIME,
        URSI="XX000",
    )


def end_of_trace(grid, **kwargs):
    trace = trace_ionogram(grid, gyro_mhz=GYRO, **kwargs)
    return trace.frequency_mhz[np.isfinite(trace.height_km)].max()


def test_grid_has_even_steps_and_one_pulse_per_echo():
    grid = echo_grid_from_riq(echo_table(*sounding()), frequencies_khz=KHZ)
    assert np.allclose(np.diff(grid.frequency_mhz), 0.05, atol=1e-3)
    assert np.allclose(np.diff(grid.height_km), 2.5)
    assert grid.amplitude_db.shape == (len(grid.frequency_mhz), len(grid.height_km))
    assert grid.time == TIME
    # at 5 MHz there is the F trace and its second echo, each about 20 km thick
    at = int(abs(grid.frequency_mhz - 5).argmin())
    assert 2 <= (grid.amplitude_db[at] > 0).sum() <= 20


def test_grid_is_closed_where_the_sounder_takes_large_steps():
    grid = echo_grid_from_riq(echo_table(*sounding()), frequencies_khz=KHZ)
    assert np.diff(KHZ).max() > 50  # larger than a step of the grid
    assert grid.sent.all()
    half = KHZ[(KHZ < 4000) | (KHZ > 5000)]  # a band that was not sent
    table = echo_table(*sounding())
    table = table[~table.frequency_khz.between(4000, 5000)]
    grid = echo_grid_from_riq(table, frequencies_khz=half)
    gap = (grid.frequency_mhz > 4.1) & (grid.frequency_mhz < 4.9)
    assert not grid.sent[gap].any()


def test_only_the_ordinary_mode_is_kept():
    db, angle = sounding(foF2=6.0)
    north = echo_grid_from_riq(echo_table(db, angle), frequencies_khz=KHZ)
    south = echo_grid_from_riq(
        echo_table(db, -angle), frequencies_khz=KHZ, o_mode_sign=1
    )
    assert np.array_equal(north.amplitude_db, south.amplitude_db)
    assert end_of_trace(north) == pytest.approx(6.0, abs=0.15)
    # the X trace, half a gyrofrequency higher, is what the other sign would give
    other = echo_grid_from_riq(echo_table(db, -angle), frequencies_khz=KHZ)
    assert end_of_trace(other) >= 6.3


def test_trace_ends_at_fof2_also_with_interference():
    ends, old = [], []
    for seed in range(12):
        foF2 = 5.0 + 0.5 * seed
        table = echo_table(*sounding(seed, foF2=foF2, rfi=True))
        grid = echo_grid_from_riq(table, frequencies_khz=KHZ)
        ends.append(end_of_trace(grid) - foF2)
        labelled = table.assign(mode=np.where(table.polarization_deg < 0, "O", "X"))
        old.append(IonogramScaler(n_bootstrap=2).fit(labelled).foF2_mhz - foF2)
    assert np.median(np.abs(ends)) < 0.18  # the sounder steps by 0.05 MHz
    assert np.max(np.abs(ends)) < 0.4
    assert np.median(np.abs(old)) > 1  # the highest frequency with any echo


def test_second_echo_of_sporadic_e_is_no_f_trace():
    table = echo_table(*sounding(seed=3, es=True))

    def share_left(offset_km):
        grid = echo_grid_from_riq(
            table, frequencies_khz=KHZ, height_offset_km=offset_km
        )
        low = (grid.frequency_mhz > 1.7) & (grid.frequency_mhz < 2.6)
        twice = abs(grid.height_km - 224) < 6
        return (grid.amplitude_db[low][:, twice] > 0).any(axis=1).mean()

    assert share_left(0) < 0.3
    assert share_left(40) > 0.9  # with a wrong offset the rule looks elsewhere


def test_ngi_power_gives_the_same_trace_as_the_echoes():
    db, angle = sounding(seed=5)
    ngi = echo_grid_from_ngi(ngi_dataset(db, angle))
    riq = echo_grid_from_riq(echo_table(db, angle), frequencies_khz=KHZ)
    assert ngi.source == "XX000" and ngi.time == TIME
    assert end_of_trace(ngi) == pytest.approx(end_of_trace(riq), abs=0.06)
    assert end_of_trace(ngi) == pytest.approx(7.0, abs=0.15)


def test_ngi_without_x_mode_and_with_missing_power():
    data = ngi_dataset(*sounding(seed=6))
    data.X_mode_power = None
    data.O_mode_power[:, -5:] = np.nan
    grid = echo_grid_from_ngi(data)
    assert np.isfinite(grid.amplitude_db).all() and (grid.amplitude_db > 0).any()


def test_extractor_tells_which_frequencies_were_sent():
    table = echo_table(*sounding())
    pulsets = [SimpleNamespace(pcts=[SimpleNamespace(frequency=f)]) for f in KHZ]
    pulsets.append(SimpleNamespace(pcts=[]))
    extractor = SimpleNamespace(to_dataframe=lambda: table, pulsets=pulsets)
    grid = echo_grid_from_riq(extractor)
    wanted = echo_grid_from_riq(table, frequencies_khz=KHZ)
    assert np.array_equal(grid.amplitude_db, wanted.amplitude_db)


def test_soundings_without_echoes_are_refused():
    table = echo_table(*sounding())
    with pytest.raises(ValueError, match="no echoes"):
        echo_grid_from_riq(table.iloc[:0])
    with pytest.raises(ValueError, match="one height"):
        echo_grid_from_riq(table[table.height_km == table.height_km.iloc[0]])


def test_a_few_hours_are_scaled_like_those_of_a_digisonde():
    grids, truth = [], {}
    for n in range(13):
        time = TIME + dt.timedelta(minutes=10 * n)
        truth[time] = 7.0 + 0.05 * n
        table = echo_table(*sounding(n, foF2=truth[time], foE=3.2), time=time)
        grids.append(echo_grid_from_riq(table, frequencies_khz=KHZ))
    out = scale_day(grids, gyro_mhz=GYRO, dip_deg=DIP, lat_deg=40, lon_deg=-75)
    hours = np.array([t.hour + t.minute / 60 for t in truth])
    wanted = np.interp(out["hour"], hours, list(truth.values()))
    assert np.abs(out["foF2"] - wanted).max() <= 0.15
    assert np.abs(out["foE"] - 3.2).median() <= 0.2
    assert np.abs(out["hmF2"] - 270).median() <= 15
    assert out["good_F2"].all()
