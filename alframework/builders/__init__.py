"""Structure builders. A module that provides a builder task ends in ``_builder``.

Modules that used to sit here under other names still import, from the table below, with a ``FutureWarning``
naming their new location, so existing configurations and scripts keep working.
"""
from alframework._moved_modules import redirect_moved_modules

MOVED_MODULES = {
    'external_geometry': 'alframework.builders.external_geometry_builder',
    'rdkit_condensed_phase': 'alframework.builders.rdkit_condensed_phase_builder',
}

redirect_moved_modules(__name__, MOVED_MODULES)
