"""pynasonde.vipir.analysis — Physics analysis layer for ionosonde data.

This sub-package contains instrument-agnostic analysis tools that operate on
a filtered echo DataFrame (from :class:`~pynasonde.vipir.riq.parsers.filter.IonogramFilter`)
or on a scaled O-mode trace (from :class:`~pynasonde.vipir.ngi.source.Trace`).

Modules
-------
polarization
    O/X wave-mode separation via the PP (polarization chirality) parameter.
    :class:`PolarizationClassifier` → :class:`PolarizationResult`

scaler
    Automatic ionogram parameter scaling (foF2, foE, h'F, MUF, …).
    :class:`IonogramScaler` → :class:`ScaledParameters`

echo_grid
    Bridge to the OpenCV and Viterbi scaler in
    :mod:`pynasonde.digisonde.scaler.vision`: :func:`echo_grid_from_riq` and
    :func:`echo_grid_from_ngi`.  Needs ``pynasonde[vipir]``.

Retired: :mod:`scaler` still works, but warns. The modules for absorption, true height
inversion, spread F, irregularities, NeXtYZ and sporadic E imaging were removed in 2.0.
"""

_LAZY = {
    "PolarizationClassifier": "pynasonde.vipir.analysis.polarization",
    "PolarizationResult": "pynasonde.vipir.analysis.polarization",
    "IonogramScaler": "pynasonde.vipir.analysis.scaler",
    "ScaledParameters": "pynasonde.vipir.analysis.scaler",
    "echo_grid_from_riq": "pynasonde.vipir.analysis.echo_grid",
    "echo_grid_from_ngi": "pynasonde.vipir.analysis.echo_grid",
}

__all__ = [
    "PolarizationClassifier",
    "PolarizationResult",
    "IonogramScaler",
    "ScaledParameters",
    "echo_grid_from_riq",
    "echo_grid_from_ngi",
]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
