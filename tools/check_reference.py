"""Check that the built reference shows every public name of pynasonde.

Usage: python tools/check_reference.py [SITE_DIR]      (default: site)

Run it after the Sphinx build. It reads the code without importing it, and compares it with
the list of names that Sphinx wrote (``objects.inv``): every public class and function, every
public method and property, and the methods that a class has from a private base class.
Exits non-zero if one is missing.
"""

import ast
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A demonstration that runs on fixed local files, not a part of the interface
NOT_SHOWN = {"pynasonde.digisonde.raw.raw_parse.main"}


def documented_names(site: Path) -> set:
    """Names of all Python objects in the built documentation."""
    packed = (site / "objects.inv").read_bytes().split(b"\n", 4)[4]
    lines = zlib.decompress(packed).decode("utf-8").splitlines()
    return {line.split(" ", 1)[0] for line in lines if " py:" in line}


def public_methods(cls: ast.ClassDef) -> list:
    """Names of the public methods and properties that a class defines."""
    return [
        n.name
        for n in cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not n.name.startswith("_")
    ]


def expected_names(package: Path) -> list:
    """Every public name that the reference has to show."""
    modules, private = {}, {}
    for path in sorted(package.rglob("*.py")):
        parts = path.relative_to(package.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        hidden = any(p.startswith("_") for p in parts)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and (hidden or node.name[0] == "_"):
                private[node.name] = node
        if not hidden:
            modules[".".join(parts)] = tree

    names = []
    for module, tree in modules.items():
        for node in tree.body:
            if not isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if node.name.startswith("_"):
                continue
            full = f"{module}.{node.name}"
            names.append(full)
            if isinstance(node, ast.ClassDef):
                methods = public_methods(node)
                todo = list(node.bases)
                while todo:
                    base = private.get(getattr(todo.pop(), "id", None))
                    if base is not None:
                        methods += public_methods(base)
                        todo += base.bases
                names += [f"{full}.{m}" for m in dict.fromkeys(methods)]
    return [n for n in names if n not in NOT_SHOWN]


def main(site: Path) -> int:
    """Compare the code with the built reference."""
    shown, wanted = documented_names(site), expected_names(ROOT / "pynasonde")
    missing = [n for n in wanted if n not in shown]
    for name in missing:
        print(f"  MISSING  {name}")
    print(
        f"reference check: {len(wanted) - len(missing)} of {len(wanted)} public names"
    )
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "site")))
