"""Sphinx/Read the Docs configuration; builds without the SPINE GPU stack."""

import os

from spine_prod.version import __version__

project = "spine-prod"
author = "DeepLearnPhysics Collaboration"
release = __version__
version = __version__
extensions = ["myst_parser", "sphinx_copybutton"]
source_suffix = {".md": "markdown"}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 6
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "collapse_navigation": False,
    "sticky_navigation": True,
    "navigation_depth": 4,
    "includehidden": True,
    "titles_only": False,
    "logo_only": True,
    "version_selector": True,
}
html_logo = "_static/img/spine-logo-dark.png"
html_favicon = "_static/img/favicon.ico"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
templates_path = ["_templates"]
html_title = f"spine-prod {release}"
html_context = {
    "display_github": True,
    "github_user": "DeepLearnPhysics",
    "github_repo": "spine-prod",
    "github_version": os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "main"),
    "conf_py_path": "/docs/",
}


def setup(app):
    """Refresh inventory before Sphinx discovers source pages."""
    import runpy
    from pathlib import Path

    docs = Path(__file__).resolve().parent
    generate = runpy.run_path(str(docs / "catalog.py"))["generate"]
    app.connect(
        "builder-inited",
        lambda app: generate(
            docs.parent,
            docs / "_generated/catalog.md",
            os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", "main"),
        ),
    )
