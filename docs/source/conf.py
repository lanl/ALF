# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))


# -- Project information -----------------------------------------------------

project = 'ALF'
copyright = '2023, ALF Team'
author = 'ALF Team'

# The full version, including alpha/beta/rc tags
release = '0.1.0'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx_rtd_theme", "sphinx.ext.viewcode"]
add_module_names = False
# ALF imports PyTorch and HIPPYNN inside functions, except ml_interfaces.hippynn.final_evaluation, which builds on HIPPYNN's graph classes
# when imported; the docs build doesn't install either.
autodoc_mock_imports = ["anitraintools", "ase_interface", "tqdm", "rdkit", "torch", "hippynn"]

# @python_app replaces each ALF task with a Parsl app object, which autodoc skips.
# Keep the plain function during the docs build, so that tasks appear on API pages
# with their real signatures and docstrings.
import parsl


def _keep_plain_function(function=None, **_):
    return function if function is not None else lambda func: func


# Without this, autodoc lists the shim on every page that imports it.
_keep_plain_function.__module__ = "parsl"
parsl.python_app = _keep_plain_function

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#

#html_theme = 'alabaster'
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "navigation_depth": -1,
    "prev_next_buttons_location": "both",
    "navigation_with_keys": True,
}


# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = ['custom.css']

# The Pages deploy sets ALF_DOCS_DEVELOPMENT when it builds development's docs, which
# are served under dev/. _templates/layout.html then shows a banner pointing to main's.
import os

html_context = {
    "alf_stable_docs_url": "https://lanl.github.io/ALF/" if os.environ.get("ALF_DOCS_DEVELOPMENT") else None,
}


def _inference_mode_signature(_app, obj, _bound_method):
    """Recover the wrapped signature when autodoc mocks torch.inference_mode."""
    from inspect import isclass, isfunction, signature

    is_class = isclass(obj)
    constructor = obj.__init__ if is_class else obj
    if getattr(type(constructor), "__display_name__", None) != "torch.inference_mode":
        return
    args = constructor.__sphinx_decorator_args__
    if len(args) != 1 or not isfunction(args[0]):
        return
    original = signature(args[0])
    if is_class:
        original = original.replace(parameters=tuple(original.parameters.values())[1:])
    obj.__signature__ = original


def setup(app):
    app.connect("autodoc-before-process-signature", _inference_mode_signature)
