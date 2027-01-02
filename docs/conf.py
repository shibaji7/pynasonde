"""Sphinx settings of the documentation. Build with ``make docs``."""

import os
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("LOGURU_LEVEL", "ERROR")

project = "pynasonde"
author = "Shibaji Chakraborty"
copyright = f"2025, {author}"
try:
    release = version("pynasonde")
except PackageNotFoundError:
    release = ""
version = release.split("+")[0]

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
exclude_patterns = ["_build"]

# Markdown
myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 4

# Reference pages from the docstrings
autoclass_content = "both"  # the class and the parameters of its constructor
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # they are in the signatures
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
autodoc_mock_imports = ["matlab"]  # comes with MATLAB, not from PyPI
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True  # no second entry for the attributes of a class

html_theme = "sphinx_rtd_theme"
html_logo = "assets/Colab-pynasonde-logo2.jpg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {"navigation_depth": 4, "collapse_navigation": True}

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PAGES = ("CHANGELOG", "ROADMAP", "CONTRIBUTING")
GITHUB = "https://github.com/shibaji7/pynasonde/blob/main/"


def show_file_of_the_repository(app, docname, source):
    """Fill the project pages from the files at the top of the repository."""
    name = docname.removeprefix("project/").upper()
    if docname.startswith("project/") and name in PROJECT_PAGES:

        def link(match):
            to = match.group(1)
            if to.startswith(("http", "#", "mailto:")):
                return match.group(0)
            if to.removesuffix(".md") in PROJECT_PAGES:
                return f"]({to.lower()})"
            if to.startswith("docs/"):
                return f"](../{to.removeprefix('docs/')})"
            return f"]({GITHUB}{to})"

        text = (ROOT / f"{name}.md").read_text(encoding="utf-8")
        source[0] = re.sub(r"\]\(([^)\s]+)\)", link, text)


def module_headings_as_text(app, what, name, obj, options, lines):
    """Keep headings in the docstring of a module out of the menu of its page."""
    if what == "module":
        for i in range(len(lines) - 1):
            if lines[i].strip() and re.fullmatch(r"([-=~])\1{2,}", lines[i + 1]):
                lines[i], lines[i + 1] = f".. rubric:: {lines[i].strip()}", ""


def setup(app):
    """Connect the two functions above."""
    app.connect("source-read", show_file_of_the_repository)
    # before napoleon, which reads such headings as sections
    app.connect("autodoc-process-docstring", module_headings_as_text, priority=400)
