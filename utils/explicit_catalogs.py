from collections.abc import Mapping
from functools import lru_cache
import importlib
from types import ModuleType
from typing import Any, Dict, Iterable

import backends


def _validate_export_names(package_key: str,
                           export_names: Iterable[Any]) -> Dict[str, None]:
    validated: Dict[str, None] = {}
    duplicates = []

    for symbol_name in export_names:
        if not isinstance(symbol_name, str) or not symbol_name:
            raise TypeError(
                f'Package "{package_key}" must define __all__ as a sequence '
                'of non-empty strings.')
        if symbol_name in validated:
            duplicates.append(symbol_name)
        else:
            validated[symbol_name] = None

    if duplicates:
        raise ValueError(
            f'Package "{package_key}" defines duplicate exports in __all__: '
            f'{duplicates}')

    return validated


class _LazyExports(Mapping):
    def __init__(self, module, names):
        self.module = module
        self.names = names

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        return name in self.names

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return getattr(self.module, name)


def build_catalog(package_key: str, module: ModuleType) -> Mapping[str, Any]:
    """Build a strict symbol catalog from explicit package exports.

    The catalog only accepts names declared in ``module.__all__`` on the package. Eager exports are checked immediately. Packages with
    module-level __getattr__ resolve each declared symbol on first use.
    """
    export_names = getattr(module, '__all__', None)
    if export_names is None:
        raise KeyError(
            f'Package "{package_key}" does not define __all__. '
            'Please make its explicit exports visible before using it in the '
            'build path.')
    if not isinstance(export_names, (list, tuple)):
        raise TypeError(
            f'Package "{package_key}" must define __all__ as a list or tuple, '
            f'but got {type(export_names)}')

    validated = _validate_export_names(package_key, export_names)
    if "__getattr__" in vars(module):
        return _LazyExports(module, validated)
    module_exports = vars(module)
    missing = [name for name in validated if name not in module_exports]
    if missing:
        raise AttributeError(
            f'Catalog for "{package_key}" is incomplete. Missing explicit '
            f'exports from module namespace: {missing}')

    return {name: module_exports[name] for name in validated}


@lru_cache(maxsize=None)
def get_explicit_catalog(package_key: str) -> Mapping[str, Any]:
    """Return a static symbol catalog for a whitelisted package key.

    Only the requested package is imported on demand from the active backend's
    static whitelist table, and its explicit ``__all__`` exports are validated
    strictly.
    """
    supported_modules = backends.get_catalog_modules()
    if package_key not in supported_modules:
        raise KeyError(
            f'Unsupported explicit catalog package "{package_key}" for '
            f'backend "{backends.NAME}". '
            'Please register it in backends/catalog_tables.py before using it '
            'in the build path.')

    module = importlib.import_module(supported_modules[package_key])
    return build_catalog(package_key, module)
