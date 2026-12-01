"""What the plugin registers with Hermes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_it_registers_one_provider_named_funky(plugin, client_module):
    [profile] = plugin.registered
    assert profile.name == "funky"
    # The Responses dialect: funky's request and response shapes are the Responses API's.
    assert profile.api_mode == "codex_responses"
    assert profile.env_vars == ("FUNKY_API_KEY", "FUNKY_BASE_URL")
    assert profile.base_url == plugin.DEFAULT_BASE_URL == "https://api.funky.dev/v1"
    assert "gpt-6-luna" in profile.fallback_models


def test_it_supplies_its_own_client(plugin, client_module):
    [profile] = plugin.registered
    client = profile.create_client(api_key="k", base_url="https://funky.example/v1", timeout=600, something_new=True)
    assert isinstance(client, client_module.FunkyClient)
    assert client.base_url == "https://funky.example/v1"


def test_the_manifest_marks_it_as_a_model_provider():
    manifest = (ROOT / "plugin.yaml").read_text()
    assert "kind: model-provider" in manifest
    assert "name: funky" in manifest
