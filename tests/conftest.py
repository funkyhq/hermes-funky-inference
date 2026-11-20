"""Loads the plugin the way Hermes does: as a package, from the repository root.

Hermes supplies the `providers` module the plugin registers with. Here a small stand-in takes its
place, so the tests run without Hermes installed.
"""

import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


REGISTERED: list = []


@dataclass
class ProviderProfile:
    """The few parts of Hermes's `providers.base.ProviderProfile` the plugin uses."""

    name: str
    api_mode: str = "chat_completions"
    display_name: str = ""
    description: str = ""
    auth_type: str = "api_key"
    env_vars: tuple = ()
    base_url: str = ""
    fallback_models: tuple = ()
    default_aux_model: str = ""
    extra: dict = field(default_factory=dict)

    def create_client(self, **client_kwargs):
        return None


# Installed when this file is imported, before anything imports the plugin: pytest itself imports
# the repository root as a package, because of the `__init__.py` there.
_providers = types.ModuleType("providers")
_providers.register_provider = REGISTERED.append
_base = types.ModuleType("providers.base")
_base.ProviderProfile = ProviderProfile
sys.modules["providers"], sys.modules["providers.base"] = _providers, _base


@pytest.fixture(scope="session")
def plugin():
    """The plugin package, with `registered` holding what it registered on import."""
    REGISTERED.clear()
    spec = importlib.util.spec_from_file_location("funky_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["funky_plugin"] = module
    spec.loader.exec_module(module)
    module.registered = list(REGISTERED)
    return module


@pytest.fixture(scope="session")
def client_module(plugin):
    return importlib.import_module("funky_plugin.client")
