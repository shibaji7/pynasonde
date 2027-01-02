"""Run example scripts without network, writing outputs to a temporary folder."""

import runpy
from pathlib import Path

import boulder
import numpy as np
import pytest
from fake_ionogram_files import write_mmm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "examples" / "data"


SETTINGS = (
    "RSF_FILE RSF_SCALER_GLOB RSF_EXAMPLE_DIR SKY_GLOB DFT_FILE DVL_DIR MMM_FILE"
).split()


@pytest.mark.parametrize(
    "name, needs, outputs",
    [
        ("rsf", (), ()),
        (
            "rsf_direction_ionogram",
            ("joblib",),
            ("rsf_direction_ionogram.png", "rsf_directogram_daily.png"),
        ),
        ("rsf_scaler", ("sklearn", "joblib"), ("rsf_scaler_viterbi.png",)),
        ("sky", (), ("single_skymap.png", "panel_skymaps.png")),
        ("dvl", (), ("stackplots_dvl.png",)),
    ],
)
def test_examples_on_made_up_files_run(monkeypatch, tmp_path, name, needs, outputs):
    """Run the examples in a temporary folder, so that no tracked figure changes."""
    for package in needs:
        pytest.importorskip(package)
    for setting in SETTINGS:
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(
        str(PROJECT_ROOT / f"examples/digisonde/{name}.py"), run_name="__main__"
    )
    for output in outputs:
        figure = tmp_path / "docs" / "examples" / "figures" / output
        assert figure.stat().st_size > 0


def test_mmm_example_runs_on_a_made_up_file(monkeypatch, tmp_path):
    """Run examples/digisonde/mmm.py without a download."""
    mhz = np.arange(2.0, 12.0, 0.05)
    level = np.full((len(mhz), 128), 30.0)
    level[:, 50:53] = 72  # a flat trace
    file = tmp_path / "XX000_2030152120000.MMM"
    write_mmm(file, mhz, level, x_mode=np.indices(level.shape)[1] == 52)
    monkeypatch.setenv("MMM_FILE", str(file))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(PROJECT_ROOT / "examples/digisonde/mmm.py"), run_name="__main__")
    for name in ("mmm_ionogram.png", "mmm_ionogram_OX.png"):
        assert (tmp_path / "docs/examples/figures" / name).stat().st_size > 0


def test_boulder_downloads_each_file_once(monkeypatch, tmp_path):
    """Files between two hours are fetched, and not again when they are there."""
    asked = []

    def answer(url):
        asked.append(url.rsplit("/", 1)[-1])
        names = [
            f"BC840_2024099{h:02d}{m:02d}05.MMM" for h in (17, 18) for m in (0, 30)
        ]
        return " ".join(f'<a href="{n}">{n}</a>' for n in names).encode()

    monkeypatch.setattr(boulder, "_read", answer)
    monkeypatch.setenv("BOULDER_DIR", str(tmp_path))
    files = boulder.download("MMM", 17.5, 18.5)
    assert [Path(f).name[13:17] for f in files] == ["1730", "1800"]
    assert len(asked) == 3  # the list and two files
    assert boulder.download("MMM", 17.5, 18.5) == files
    assert len(asked) == 3


@pytest.mark.skipif(
    not (DATA_DIR / "WI937_2022233235902.RIQ").exists(),
    reason="Sample WI937 RIQ file not available",
)
def test_ionogram_filter_wi937_example_runs(monkeypatch, tmp_path):
    """Run examples/vipir/ionogram_filter_wi937.py when the local WI937 RIQ file is present.

    The file is 161 MB and git-ignored, so this test is skipped on CI and on clean clones.
    """
    pytest.importorskip("lxml", reason="example also imports the Digisonde helpers")
    pytest.importorskip("sklearn", reason="needs pynasonde[vipir]")
    pytest.importorskip("matplotlib")

    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "data").symlink_to(DATA_DIR, target_is_directory=True)
    (tmp_path / "docs" / "examples" / "figures").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    runpy.run_path(
        str(PROJECT_ROOT / "examples/vipir/ionogram_filter_wi937.py"),
        run_name="__main__",
    )

    figs = tmp_path / "docs" / "examples" / "figures"
    for name in ("ionogram_filter_wi937.png", "ionogram_filter_wi937_riq_power.png"):
        assert (figs / name).stat().st_size > 0


def test_vision_scaler_example_runs(monkeypatch, tmp_path):
    """Run examples/digisonde/vision_scaler.py on its made-up ionograms."""
    pytest.importorskip("cv2", reason="needs pynasonde[digisonde-scaler]")
    pytest.importorskip("scipy", reason="needs pynasonde[digisonde-scaler]")
    for name in ("VISION_GLOB", "VISION_GYRO", "VISION_DIP", "VISION_OFFSET_KM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(
        str(PROJECT_ROOT / "examples/digisonde/vision_scaler.py"), run_name="__main__"
    )
    assert (tmp_path / "tmp" / "vision_scaled_example.csv").stat().st_size > 0
    figs = tmp_path / "docs" / "examples" / "figures"
    assert (figs / "vision_steps.png").stat().st_size > 0
    assert (figs / "vision_day.png").stat().st_size > 0
