"""deapi-provider: the model-provider plugin in deapi-provider/ (registration, picker, reasoning, cost)."""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from conftest import ROOT

PROVIDER_DIR = ROOT / "deapi-provider"
PACKAGE = "deapi_provider_under_test"


def _load():
    if PACKAGE in sys.modules:
        return sys.modules[PACKAGE]
    spec = importlib.util.spec_from_file_location(
        PACKAGE, PROVIDER_DIR / "__init__.py", submodule_search_locations=[str(PROVIDER_DIR)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)
    return module


mp = _load()


def manifest(path: Path) -> dict:
    """Top-level ``key: value`` pairs plus the ``requires_env`` names (no YAML parser in Hermes's venv)."""
    text = path.read_text(encoding="utf-8")
    fields = {m[1]: m[2].strip().strip('"') for m in re.finditer(r"^([a-z_]+): *(.*)$", text, re.M)}
    fields["requires_env"] = [{"name": n} for n in re.findall(r"^  - name: *(\S+)", text, re.M)]
    return fields


def test_registers_the_deapi_profile():
    from providers import get_provider_profile

    profile = get_provider_profile("deapi")
    assert profile is mp.deapi
    assert get_provider_profile("deapi-ai") is mp.deapi
    assert profile.base_url == "https://oai.deapi.ai/v1"
    assert profile.env_vars == ("DEAPI_API_KEY", "DEAPI_OPENAI_BASE_URL")
    assert profile.auth_type == "api_key"
    assert profile.api_mode == "chat_completions"
    assert profile.display_name == "deAPI"
    assert profile.default_aux_model == "deepseek-v4.1-flash"
    assert profile.fallback_models == tuple(mp.MODELS)
    assert profile.supports_vision_tool_messages is False


def test_manifest_is_a_model_provider_with_the_same_key_and_floor_as_the_media_plugin():
    provider = manifest(PROVIDER_DIR / "plugin.yaml")
    media = manifest(ROOT / "plugin.yaml")
    assert provider["kind"] == "model-provider"
    assert provider["name"] == "deapi-provider"
    assert provider["requires_hermes"] == media["requires_hermes"]
    assert [e["name"] for e in provider["requires_env"]] == ["DEAPI_API_KEY"]
    assert (PROVIDER_DIR / "LICENSE").is_file() and (PROVIDER_DIR / "README.md").is_file()


def test_capabilities_are_declared_for_every_listed_model():
    caps = mp.deapi.model_capabilities
    assert set(caps) == set(mp.MODELS)
    for model_id, (context, vision, levels) in mp.MODELS.items():
        assert caps[model_id] == {
            "context_window": context, "supports_tools": True, "supports_reasoning": True,
            "supports_vision": vision,
        }
        assert context >= 64_000
        assert mp.deapi.get_model_context_length(model_id) == context
        assert mp.deapi.supported_reasoning_efforts(model_id) == levels
    assert caps["glm-5.3"]["supports_vision"] is False and caps["glm-5.4"]["supports_vision"] is False
    assert mp.deapi.get_model_context_length("Flux1schnell") is None
    assert mp.deapi.supported_reasoning_efforts("unknown") is None


def test_picker_keeps_the_listed_chat_models_the_key_can_call(monkeypatch):
    from providers.base import ProviderProfile

    live = ["Kokoro", "seed-2.0-mini", "WhisperLargeV3Ct2", "deepseek-v4.1-flash", "Flux_2_Klein_4B_BF16",
            "some-new-chat-model", "seed-2.0-mini", "Bge_M3_FP16", "glm-5.3"]
    seen = {}

    def fake_fetch(self, *, api_key=None, base_url=None, timeout=8.0):
        seen.update(api_key=api_key, base_url=base_url, timeout=timeout)
        return live

    monkeypatch.setattr(ProviderProfile, "fetch_models", fake_fetch)
    assert mp.deapi.fetch_models(api_key="k", base_url="https://oai.deapi.ai/v1", timeout=3.0) == [
        "deepseek-v4.1-flash", "glm-5.3", "seed-2.0-mini"]
    assert seen == {"api_key": "k", "base_url": "https://oai.deapi.ai/v1", "timeout": 3.0}


def test_picker_falls_back_when_the_live_list_fails(monkeypatch):
    from providers.base import ProviderProfile

    monkeypatch.setattr(ProviderProfile, "fetch_models", lambda self, **kw: None)
    assert mp.deapi.fetch_models(api_key="k") is None


@pytest.mark.parametrize(
    ("model", "config", "expected"),
    [
        ("deepseek-v4.1-flash", None, None),
        ("deepseek-v4.1-flash", {}, None),
        ("deepseek-v4.1-flash", {"enabled": True, "effort": "high"}, "high"),
        ("deepseek-v4.1-flash", {"enabled": False}, "none"),
        ("deepseek-v4.1-flash", {"effort": "NONE"}, "none"),
        ("deepseek-v4.1-flash", {"effort": "ultra"}, "max"),
        ("deepseek-v4.1-flash", {"effort": "turbo"}, None),
        ("gpt-6-luna", {"effort": "minimal"}, "low"),
        ("gpt-6-luna", {"enabled": False}, "none"),
        ("gpt-6-luna", {"effort": "medium"}, "medium"),
        ("glm-5.3", {"enabled": False}, "low"),
        ("glm-5.3", {"effort": "minimal"}, "low"),
        ("glm-5.3", {"enabled": True, "effort": "none"}, "low"),
        ("glm-5.3", {"effort": "medium"}, "low"),
        ("glm-5.3", {"effort": "xhigh"}, "high"),
        ("glm-5.3", {"effort": "ultra"}, "max"),
        ("a-model-not-listed", {"effort": "minimal"}, "minimal"),
    ],
)
def test_reasoning_effort_is_clamped_to_the_model(model, config, expected):
    assert mp.reasoning_effort_for(model, config) == expected
    extra_body, top_level = mp.deapi.build_api_kwargs_extras(reasoning_config=config, model=model)
    assert extra_body == {}
    assert top_level == ({"reasoning_effort": expected} if expected else {})


def usage(raw):
    from agent.usage_pricing import CanonicalUsage

    return CanonicalUsage(input_tokens=7, output_tokens=11, raw_usage=raw)


def test_cost_is_what_deapi_charged():
    result = mp.deapi.get_usage_cost("deepseek-v4.1-flash", usage({"prompt_tokens": 7, "cost": 8.03e-06}))
    assert result.amount_usd == Decimal("0.00000803")
    assert result.status == "actual"
    assert result.source == "provider_cost_api"
    assert result.label == "$<0.0001"


def test_cost_labels():
    assert mp.cost_label(Decimal(0)) == "$0.00"
    assert mp.cost_label(Decimal("0.00000803")) == "$<0.0001"
    assert mp.cost_label(Decimal("0.0024")) == "$0.0024"
    assert mp.cost_label(Decimal("1.234")) == "$1.23"


@pytest.mark.parametrize("raw", [None, {}, {"cost": None}, {"cost": True}, {"cost": "abc"}, {"cost": -1},
                                 {"cost": float("nan")}])
def test_no_cost_without_a_valid_charge(raw):
    assert mp.deapi.get_usage_cost("deepseek-v4.1-flash", usage(raw)) is None


def test_zero_cost_is_reported_as_zero():
    result = mp.deapi.get_usage_cost("deepseek-v4.1-flash", usage({"cost": 0}))
    assert result.amount_usd == Decimal(0) and result.label == "$0.00"


def test_hermes_cost_pipeline_uses_the_charged_amount():
    from agent.usage_pricing import estimate_usage_cost

    result = estimate_usage_cost("deepseek-v4.1-flash", usage({"cost": "0.0012"}), provider="deapi")
    assert result.amount_usd == Decimal("0.0012")
    assert result.status == "actual"


@pytest.mark.parametrize(
    ("model", "config", "expected"),
    [("glm-5.3", {"enabled": False}, "low"), ("qwen3.8-flash", {"enabled": True, "effort": "high"}, "high"),
     ("deepseek-v4.1-flash", None, None)],
)
def test_hermes_transport_sends_the_clamped_effort_at_the_top_level(model, config, expected):
    from agent.transports.chat_completions import ChatCompletionsTransport

    kwargs = ChatCompletionsTransport().build_kwargs(
        model, [{"role": "user", "content": "hi"}], provider_profile=mp.deapi, reasoning_config=config,
        base_url=mp.BASE_URL, supports_reasoning=True)
    assert kwargs["model"] == model
    assert kwargs.get("reasoning_effort") == expected
    assert "reasoning" not in (kwargs.get("extra_body") or {})


def test_picker_rows_are_the_twenty_one_models_merged_with_the_live_list():
    from hermes_cli.models import merge_profile_catalog

    # Hermes merges the curated fallback list with the live one, so the picker always offers all 21.
    assert merge_profile_catalog("deapi", mp.deapi, ["glm-5.3", "deepseek-v4.1-flash"]) == list(mp.MODELS)
    assert list(merge_profile_catalog("deapi", mp.deapi, None)) == list(mp.MODELS)


def test_hermes_model_effort_step_offers_the_model_levels_where_hermes_has_the_seam():
    from providers.base import ProviderProfile

    if "setup_reasoning_efforts" not in {f.name for f in dataclasses.fields(ProviderProfile)}:
        assert getattr(mp.deapi, "setup_reasoning_efforts", None) is None  # Hermes 0.22.x
        return
    assert mp.deapi.setup_reasoning_efforts("glm-5.3") == ("low", "high", "max")
    assert mp.deapi.setup_reasoning_efforts("gpt-6-luna") == mp.NO_MINIMAL
    assert mp.deapi.setup_reasoning_efforts("not-listed") is None
    from hermes_cli.main_provider_setup import _main_model_reasoning_efforts

    assert _main_model_reasoning_efforts("glm-5.3", "deapi") == ["low", "high", "max"]
