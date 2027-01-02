"""Unit tests for pynasonde.vipir.analysis.

All tests use synthetic DataFrames — no RIQ file required.

Coverage
--------
PolarizationClassifier / PolarizationResult
    __init__          — parameter storage and defaults
    fit()             — returns PolarizationResult with annotated_df
    mode labels       — O / X / ambiguous / unknown assigned correctly
    to_dataframe()    — returns correct columns
    summary()         — string format
    infer_o_mode_sign — hemisphere helper

IonogramScaler / ScaledParameters
    fit()             — returns ScaledParameters
    foE detection     — E-layer echoes → foE, h'E
    foF2 detection    — F-layer echoes → foF2, h'F2
    MUF calculation   — MUF(3000) and M(3000)F2
    bootstrap         — foF2_sigma_mhz finite when sufficient echoes
    to_dataframe()    — correct columns
    quality_flags     — boolean dict
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pynasonde.vipir.analysis import IonogramScaler, PolarizationClassifier

# ===========================================================================
# Synthetic data helpers
# ===========================================================================


def _make_echo_df(
    n_e: int = 40,
    n_f: int = 80,
    seed: int = 0,
    add_x_mode: bool = True,
    add_nan_pp: int = 0,
) -> pd.DataFrame:
    """Synthetic ionogram echo DataFrame.

    E layer: 2–4 MHz, 90–150 km, O-mode (negative PP).
    F layer: 4–8 MHz, 200–500 km, O/X mix.
    """
    rng = np.random.default_rng(seed)
    rows = []

    # E layer
    e_freqs = np.linspace(2_000, 4_000, max(n_e // 4, 4))
    for i, f in enumerate(e_freqs):
        for _ in range(max(n_e // len(e_freqs), 2)):
            rows.append(
                {
                    "frequency_khz": f + rng.normal(0, 5),
                    "height_km": 95.0 + i * 3 + rng.normal(0, 3),
                    "polarization_deg": rng.uniform(-160, -45),
                    "residual_deg": abs(rng.normal(12, 3)),
                    "amplitude_db": rng.normal(35, 2),
                    "xl_km": rng.normal(0, 8),
                    "yl_km": rng.normal(0, 8),
                    "velocity_mps": rng.normal(0, 20),
                }
            )

    # F layer
    f_freqs = np.linspace(4_200, 7_800, max(n_f // 6, 4))
    for i, f in enumerate(f_freqs):
        for _ in range(max(n_f // len(f_freqs), 2)):
            is_x = add_x_mode and rng.random() < 0.3
            pp = rng.uniform(60, 160) if is_x else rng.uniform(-160, -45)
            rows.append(
                {
                    "frequency_khz": f + rng.normal(0, 8),
                    "height_km": 210.0 + i * 18 + rng.normal(0, 8),
                    "polarization_deg": pp,
                    "residual_deg": abs(rng.normal(18, 6)),
                    "amplitude_db": rng.normal(30, 3),
                    "xl_km": rng.normal(0, 15),
                    "yl_km": rng.normal(0, 15),
                    "velocity_mps": rng.normal(-10, 40),
                }
            )

    df = pd.DataFrame(rows).reset_index(drop=True)

    if add_nan_pp > 0:
        idx = rng.choice(len(df), size=min(add_nan_pp, len(df)), replace=False)
        df.loc[idx, "polarization_deg"] = np.nan

    return df


def _o_mode_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only O-mode echoes (PP < 0 in NH convention)."""
    return df[df["polarization_deg"] < 0].copy()


# ===========================================================================
# PolarizationClassifier
# ===========================================================================


class TestPolarizationClassifier:
    def test_defaults(self):
        clf = PolarizationClassifier()
        assert clf.o_mode_sign == -1
        assert clf.pp_ambiguous_threshold_deg > 0

    def test_custom_params(self):
        clf = PolarizationClassifier(o_mode_sign=1, pp_ambiguous_threshold_deg=20.0)
        assert clf.o_mode_sign == 1
        assert clf.pp_ambiguous_threshold_deg == pytest.approx(20.0)

    def test_fit_returns_result(self):
        df = _make_echo_df(seed=0)
        result = PolarizationClassifier().fit(df)
        from pynasonde.vipir.analysis.polarization import PolarizationResult

        assert isinstance(result, PolarizationResult)

    def test_annotated_df_has_mode_column(self):
        result = PolarizationClassifier().fit(_make_echo_df(seed=1))
        assert "mode" in result.annotated_df.columns

    def test_mode_values_valid(self):
        result = PolarizationClassifier().fit(_make_echo_df(seed=2))
        valid_modes = {"O", "X", "ambiguous", "unknown"}
        assert set(result.annotated_df["mode"].unique()).issubset(valid_modes)

    def test_negative_pp_labelled_O(self):
        """Pure O-mode data (all PP < 0) should all be classified as O or ambiguous."""
        df = _make_echo_df(seed=3, add_x_mode=False)
        result = PolarizationClassifier(o_mode_sign=-1).fit(df)
        bad = result.annotated_df[result.annotated_df["mode"] == "X"]
        assert len(bad) == 0, "No X-mode echoes expected when PP is all negative"

    def test_positive_pp_labelled_X(self):
        """Pure X-mode data (all PP > 45°) should be classified as X."""
        rng = np.random.default_rng(4)
        df = pd.DataFrame(
            {
                "frequency_khz": np.full(30, 5_000.0),
                "height_km": rng.normal(300, 10, 30),
                "polarization_deg": rng.uniform(80, 160, 30),
            }
        )
        result = PolarizationClassifier(
            o_mode_sign=-1, pp_ambiguous_threshold_deg=30.0
        ).fit(df)
        assert (result.annotated_df["mode"] == "X").all()

    def test_nan_pp_labelled_unknown(self):
        df = _make_echo_df(seed=5, add_nan_pp=10)
        result = PolarizationClassifier().fit(df)
        assert (result.annotated_df["mode"] == "unknown").sum() == 10

    def test_o_mode_count_positive(self):
        df = _make_echo_df(seed=6, add_x_mode=False)
        result = PolarizationClassifier().fit(df)
        assert result.o_mode_count > 0

    def test_x_mode_count_positive_when_mixed(self):
        df = _make_echo_df(seed=7, add_x_mode=True)
        result = PolarizationClassifier().fit(df)
        assert result.x_mode_count > 0

    def test_to_dataframe_returns_df(self):
        result = PolarizationClassifier().fit(_make_echo_df(seed=8))
        out = result.to_dataframe()
        assert isinstance(out, pd.DataFrame)
        assert "mode" in out.columns

    def test_summary_string(self):
        result = PolarizationClassifier().fit(_make_echo_df(seed=9))
        s = result.summary()
        assert isinstance(s, str)
        assert "O" in s

    def test_infer_o_mode_sign_nh(self):
        sign = PolarizationClassifier.infer_o_mode_sign(station_lat=50.0)
        assert sign == -1

    def test_infer_o_mode_sign_sh(self):
        sign = PolarizationClassifier.infer_o_mode_sign(station_lat=-30.0)
        assert sign == 1


# ===========================================================================
# SpreadFAnalyzer
# ===========================================================================


# ===========================================================================
# TrueHeightInversion
# ===========================================================================


# ===========================================================================
# IonogramScaler
# ===========================================================================


class TestIonogramScaler:
    def _full_df(self, seed: int = 40) -> pd.DataFrame:
        """Labelled echo DataFrame with both E and F layer."""
        df = _make_echo_df(n_e=50, n_f=100, seed=seed, add_x_mode=False)
        df["mode"] = "O"
        return df

    def test_fit_returns_result(self):
        from pynasonde.vipir.analysis.scaler import ScaledParameters

        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        assert isinstance(result, ScaledParameters)

    def test_foE_detected(self):
        with pytest.warns(DeprecationWarning, match="scale_day"):
            IonogramScaler()
        result = IonogramScaler(
            e_layer_height_range_km=(85, 165),
            min_echoes_for_layer=3,
        ).fit(self._full_df())
        assert result.quality_flags.get("E_detected", False)
        assert not np.isnan(result.foE_mhz)

    def test_foF2_detected(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        assert result.quality_flags.get("F2_detected", False)
        assert not np.isnan(result.foF2_mhz)

    def test_foF2_greater_than_foE(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        if not (np.isnan(result.foE_mhz) or np.isnan(result.foF2_mhz)):
            assert result.foF2_mhz > result.foE_mhz

    def test_MUF_greater_than_foF2(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        if not np.isnan(result.MUF3000_mhz):
            assert result.MUF3000_mhz > result.foF2_mhz

    def test_M3000F2_reasonable(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        if not np.isnan(result.M3000F2):
            assert 1.0 < result.M3000F2 < 10.0

    def test_bootstrap_sigma_finite(self):
        result = IonogramScaler(min_echoes_for_layer=3, n_bootstrap=50).fit(
            self._full_df()
        )
        if result.quality_flags.get("foF2_reliable"):
            assert not np.isnan(result.foF2_sigma_mhz)

    def test_to_dataframe_single_row(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        out = result.to_dataframe()
        assert isinstance(out, pd.DataFrame)
        assert len(out) == 1

    def test_quality_flags_are_bool(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        for v in result.quality_flags.values():
            assert isinstance(v, bool)

    def test_summary_string(self):
        result = IonogramScaler(min_echoes_for_layer=3).fit(self._full_df())
        s = result.summary()
        assert isinstance(s, str)
        assert "foF2" in s

    def test_missing_columns_raise(self):
        with pytest.raises(KeyError):
            IonogramScaler().fit(pd.DataFrame({"height_km": [300]}))

    def test_no_mode_col_uses_all_echoes(self):
        """When mode column is absent, all echoes are treated as O-mode."""
        df = _make_echo_df(seed=41)
        df = df.drop(columns=["polarization_deg"], errors="ignore")
        result = IonogramScaler(min_echoes_for_layer=3).fit(df)
        assert isinstance(result.foF2_mhz, float)


# ===========================================================================
# IrregularityAnalyzer
# ===========================================================================


# ===========================================================================
# NeXtYZ physics helpers
# ===========================================================================


# ===========================================================================
# NeXtYZInverter — constructor and fit
# ===========================================================================


# ===========================================================================
# AbsorptionAnalyzer
# ===========================================================================


# ===========================================================================
# EsCaponImager
# ===========================================================================


# ===========================================================================
# RiqAggregator
# ===========================================================================


# ===========================================================================
# Import sanity
# ===========================================================================
