import os
import sys
from datetime import datetime

# -- Path setup --------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# -- Project information -----------------------------------------------------

project = "Cytophenograph7"
copyright = f"{datetime.now():%Y}, Cytophenograph7"

try:
    from version import __version__ as release
except Exception:
    release = "0"

version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
]

autosummary_generate = True

autodoc_mock_imports = [
    "anndata",
    "scanpy",
    "phenograph",
    "fcsy",
    "flowsom",
    "scprep",
    "umap",
    "umap_learn",
    "pacmap",
    "fasttreeshap",
    "igraph",
    "hnswlib",
    "datashader",
    "holoviews",
    "bokeh",
    "numba",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
