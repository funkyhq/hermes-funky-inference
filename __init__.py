"""Registers funky as a model provider in Hermes Agent.

Funky Inference serves work that can wait, at the cheaper "flex" prices of the upstream model
providers. It suits scheduled (cron) tasks, not chat.
"""

from __future__ import annotations

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

# The hosted funky server. FUNKY_BASE_URL overrides it, for development against another server.
DEFAULT_BASE_URL = "https://api.funky.dev/v1"


class FunkyProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        # Loaded on first use, so that discovering the provider stays cheap and has no relative
        # import at the top of this file (the tests import it without a parent package).
        from .client import FunkyClient

        return FunkyClient(**client_kwargs)

    def get_max_tokens(self, model: str | None) -> int | None:
        return None  # the output limit is the model's; a Hermes default would cut answers short


register_provider(FunkyProfile(
    name="funky",
    display_name="Funky Inference",
    description="Funky Inference (cheaper inference for work that can wait)",
    api_mode="codex_responses",
    auth_type="api_key",
    env_vars=("FUNKY_API_KEY", "FUNKY_BASE_URL"),
    base_url=DEFAULT_BASE_URL,
    fallback_models=("gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna"),
    default_aux_model="gpt-6-luna",
))
