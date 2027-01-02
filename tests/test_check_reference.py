"""The check that the reference shows every public name (tools/check_reference.py)."""

import importlib.util
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "check_reference", ROOT / "tools" / "check_reference.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def package(tmp_path):
    """A small package with a private module, a private base and hidden names."""
    top = tmp_path / "pack"
    (top / "sub").mkdir(parents=True)
    (top / "__init__.py").write_text("")
    (top / "_base.py").write_text("class Base:\n    def shared(self): ...\n")
    (top / "sub" / "__init__.py").write_text("")
    (top / "sub" / "mod.py").write_text(
        "from pack._base import Base\n"
        "def run(): ...\n"
        "def _hidden(): ...\n"
        "class Reader(Base):\n"
        "    def read(self): ...\n"
        "    def _step(self): ...\n"
    )
    return top


def test_expected_names(tmp_path):
    assert check.expected_names(package(tmp_path)) == [
        "pack.sub.mod.run",
        "pack.sub.mod.Reader",
        "pack.sub.mod.Reader.read",
        "pack.sub.mod.Reader.shared",
    ]


def test_missing_name_is_reported(tmp_path, monkeypatch, capsys):
    site = tmp_path / "site"
    site.mkdir()
    names = ["pynasonde.sub.Reader py:class 1 a b", "index std:doc -1 a b"]
    (site / "objects.inv").write_bytes(
        b"# 1\n# 2\n# 3\n# 4\n" + zlib.compress("\n".join(names).encode())
    )
    assert check.documented_names(site) == {"pynasonde.sub.Reader"}
    wanted = ["pynasonde.sub.Reader"]
    monkeypatch.setattr(check, "expected_names", lambda package: wanted)
    assert check.main(site) == 0
    wanted.append("pynasonde.sub.run")
    assert check.main(site) == 1
    assert "MISSING  pynasonde.sub.run" in capsys.readouterr().out
