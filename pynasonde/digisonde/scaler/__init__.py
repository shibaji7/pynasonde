"""Scaling of Digisonde ionograms.

:func:`scale_day` scales foE, foF1, foF2, hmE, hmF1, hmF2 and MUF(3000) through a day from
raw RSF and MMM files or from any echo table; see :mod:`pynasonde.digisonde.scaler.vision`.
:mod:`~pynasonde.digisonde.scaler.schema` gives the echo tables of all parsers the same
column names.
"""

# Names resolve lazily (PEP 562): ``vision`` needs OpenCV and SciPy
# (``pip install "pynasonde[digisonde-scaler]"``), ``schema`` only the core install.
_SCHEMA = "pynasonde.digisonde.scaler.schema"
_VISION = "pynasonde.digisonde.scaler.vision"
_LAZY = {
    "CANONICAL_COLUMNS": _SCHEMA,
    "REQUIRED_CANONICAL_COLUMNS": _SCHEMA,
    "EchoSchema": _SCHEMA,
    "detect_echo_schema": _SCHEMA,
    "normalize_echo_dataframe": _SCHEMA,
    "normalize_mode_values": _SCHEMA,
    "EchoGrid": _VISION,
    "read_echo_grid": _VISION,
    "echo_grid_from_dataframe": _VISION,
    "trace_ionogram": _VISION,
    "scale_day": _VISION,
    "gyro_and_dip": _VISION,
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
