"""Scaling of raw ionograms with OpenCV, a Viterbi search and ionospheric physics.

No training data and nothing about a station: the same settings for every sounder. The
steps are separate functions; :func:`scale_day` puts them together.

Needs ``pip install "pynasonde[digisonde-scaler]"`` (OpenCV and SciPy).
"""

_MODULE = "pynasonde.digisonde.scaler.vision"
_LAZY = {
    "EchoGrid": f"{_MODULE}.grid",
    "read_echo_grid": f"{_MODULE}.grid",
    "read_rsf_grid": f"{_MODULE}.grid",
    "read_mmm_grid": f"{_MODULE}.grid",
    "echo_grid_from_dataframe": f"{_MODULE}.grid",
    "ionogram_image": f"{_MODULE}.image",
    "clean_image": f"{_MODULE}.image",
    "weaken_x_mode": f"{_MODULE}.image",
    "weaken_upper_lines": f"{_MODULE}.image",
    "IonogramTrace": f"{_MODULE}.trace",
    "viterbi_path": f"{_MODULE}.trace",
    "find_traces": f"{_MODULE}.trace",
    "select_first_echo": f"{_MODULE}.trace",
    "trace_ionogram": f"{_MODULE}.trace",
    "foe_evidence": f"{_MODULE}.critical",
    "fof1_evidence": f"{_MODULE}.critical",
    "fof2_evidence": f"{_MODULE}.critical",
    "path_through_time": f"{_MODULE}.critical",
    "TrueHeights": f"{_MODULE}.heights",
    "group_index": f"{_MODULE}.heights",
    "invert_trace": f"{_MODULE}.heights",
    "muf3000": f"{_MODULE}.heights",
    "gyro_and_dip": f"{_MODULE}.day",
    "scale_day": f"{_MODULE}.day",
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
