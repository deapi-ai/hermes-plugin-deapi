"""deAPI as a Hermes model provider: pick deAPI in ``hermes model`` or pass ``--provider deapi``.

deAPI serves open-source chat models through an OpenAI-compatible API at https://oai.deapi.ai/v1.
What this plugin adds over pointing a custom endpoint there:

* The picker offers the 21 chat models below. deAPI's model list also carries its image, speech
  and transcription models; they stay out. A new chat model is added here after it passes a chat
  check through Hermes, not because it appears in the list.
* Context window, tool support, reasoning and image input are declared for each model, so Hermes
  does not have to guess them.
* Reasoning effort goes out as the top-level ``reasoning_effort`` field, clamped to the levels each
  model accepts (deAPI answers 400 to a level a model does not have), and ``hermes model`` offers
  only those levels. With no effort configured nothing is sent and the model's own default applies.
* The cost of each answer is the amount deAPI charged for it (``usage.cost`` in the response), so
  Hermes shows the real charge instead of an estimate from list prices.
* Images inside tool results (screenshots, ``vision_analyze``) reach the model as Hermes' text
  summary. Images you attach to a message still go to the models that accept them.
"""

from __future__ import annotations

import dataclasses
from decimal import Decimal, InvalidOperation
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

API_KEY_ENV = "DEAPI_API_KEY"
BASE_URL_ENV = "DEAPI_OPENAI_BASE_URL"
BASE_URL = "https://oai.deapi.ai/v1"

# Hermes' reasoning-effort levels, weakest first.
EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

ALL_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
NO_MINIMAL = ("none", "low", "medium", "high", "xhigh", "max")
# glm-5.3 always thinks; it takes only these three levels.
THINKING_ONLY = ("low", "high", "max")
# glm-5.4, minimax-m3.1-flash, mimo-v2.6-flash and minimax-m4 take every level except none.
NO_NONE = ("minimal", "low", "medium", "high", "xhigh", "max")
# kimi-k3.1-pro takes none, minimal, low, high and max (no medium, no xhigh).
KIMI_EFFORTS = ("none", "minimal", "low", "high", "max")

# Models offered in the picker: id -> (context window in tokens, accepts image input, effort levels).
# From deAPI's authenticated /v1/models and its OpenAI-compatibility docs on 2026-11-20; the nine models
# added in December 2026 from /v1/models on 2026-12-16. Order sets the picker order and the fallback
# default.
MODELS: dict[str, tuple[int, bool, tuple[str, ...]]] = {
    "deepseek-v4.1-flash": (1_000_000, True, ALL_EFFORTS),
    "qwen3.8-flash": (1_000_000, True, ALL_EFFORTS),
    "kimi-k3": (1_000_000, True, ALL_EFFORTS),
    "qwen3.8-max": (1_000_000, True, ALL_EFFORTS),
    "hy4-flash": (1_000_000, True, ALL_EFFORTS),
    "hy4": (1_000_000, True, ALL_EFFORTS),
    "deepseek-v4.1-flash-1017": (1_000_000, True, ALL_EFFORTS),
    "qwen4-max": (1_000_000, True, ALL_EFFORTS),
    "kimi-k3.1-pro": (1_048_576, True, KIMI_EFFORTS),
    "minimax-m4": (1_048_576, True, NO_NONE),
    "minimax-m3.1-flash": (1_048_576, True, NO_NONE),
    "mimo-v2.6-flash": (1_050_000, True, NO_NONE),
    "glm-5.3": (1_000_000, False, THINKING_ONLY),
    "glm-5.3-flash": (1_048_576, True, ALL_EFFORTS),
    "glm-5.4": (1_048_576, False, NO_NONE),
    "gpt-6-luna": (1_050_000, True, NO_MINIMAL),
    "seed-2.1-turbo": (262_144, True, ALL_EFFORTS),
    "seed-2.0-pro": (262_144, True, ALL_EFFORTS),
    "seed-2.0-lite": (262_144, True, ALL_EFFORTS),
    "seed-2.0-mini": (262_144, True, ALL_EFFORTS),
    "deepseek-v4.1-flash:economy": (1_048_576, True, ALL_EFFORTS),
}


def is_chat_model(model_id: Any) -> bool:
    """Whether *model_id* is one of the listed chat models (exact, case-sensitive)."""
    return isinstance(model_id, str) and model_id in MODELS


def reasoning_effort_for(model: Any, reasoning_config: Any) -> str | None:
    """The ``reasoning_effort`` to send for *model*, or None to leave the field out.

    Unset sends nothing. Turning reasoning off sends ``none``, or the weakest level of a model that
    cannot turn thinking off. With reasoning on, a level the model does not take becomes the nearest
    weaker one it does (the weakest when none is weaker), and never ``none``: the same rule as
    Hermes's own clamp. A name that is not a Hermes level is never sent.
    """
    if not isinstance(reasoning_config, dict):
        return None
    requested = str(reasoning_config.get("effort") or "").strip().lower()
    if reasoning_config.get("enabled") is False:
        requested = "none"
    if requested not in EFFORT_LADDER:
        return None
    levels = MODELS[model][2] if is_chat_model(model) else ALL_EFFORTS
    if requested == "none":
        return "none" if "none" in levels else levels[0]
    enabled = [level for level in levels if level != "none"]
    rank = EFFORT_LADDER.index(requested)
    weaker = [level for level in enabled if EFFORT_LADDER.index(level) <= rank]
    return weaker[-1] if weaker else enabled[0]


def reasoning_levels(model: Any) -> tuple[str, ...] | None:
    """Levels *model* accepts (shown by ``hermes model``), or None for a model not listed here."""
    return MODELS[model][2] if is_chat_model(model) else None


def charged_cost(usage: Any) -> Decimal | None:
    """deAPI's own charge for the answer (``usage.cost``, USD), or None when the response has none."""
    raw = getattr(usage, "raw_usage", None)
    if not isinstance(raw, dict):
        return None
    value = raw.get("cost")
    if value is None or isinstance(value, bool):
        return None
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def cost_label(amount: Decimal) -> str:
    if amount == 0:
        return "$0.00"
    if amount < Decimal("0.01"):
        text = f"${amount:.4f}"
        return text if text != "$0.0000" else "$<0.0001"
    return f"${amount:.2f}"


class DeapiProfile(ProviderProfile):
    """deAPI's OpenAI-compatible endpoint: listed chat models, per-model reasoning levels, charged cost."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effort = reasoning_effort_for(context.get("model"), reasoning_config)
        return {}, ({"reasoning_effort": effort} if effort else {})

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return reasoning_levels(model)

    def get_model_context_length(self, model: str) -> int | None:
        return MODELS[model][0] if is_chat_model(model) else None

    def get_usage_cost(self, model: str, usage: Any) -> Any | None:
        amount = charged_cost(usage)
        if amount is None:
            return None
        from agent.usage_pricing import CostResult

        return CostResult(
            amount_usd=amount, status="actual", source="provider_cost_api", label=cost_label(amount),
            notes=("Amount deAPI charged for this response (usage.cost).",),
        )

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        models = super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        if models is None:
            return None
        # deAPI's list also holds image, speech and transcription models: keep only the chat
        # models listed here, in picker order, each once. Hermes merges the result with
        # fallback_models, so the picker always offers all of them.
        available = {model for model in models if is_chat_model(model)}
        return [model for model in MODELS if model in available]


deapi = DeapiProfile(
    name="deapi",
    aliases=("deapi-ai",),
    display_name="deAPI",
    description="deAPI - OpenAI-compatible API for open-source chat models",
    signup_url="https://app.deapi.ai/settings/api-keys",
    env_vars=(API_KEY_ENV, BASE_URL_ENV),
    base_url=BASE_URL,
    auth_type="api_key",
    default_aux_model="deepseek-v4.1-flash",
    fallback_models=tuple(MODELS),
    supports_vision_tool_messages=False,
    model_capabilities={
        model_id: {
            "context_window": context_window,
            "supports_tools": True,
            "supports_reasoning": True,
            "supports_vision": vision,
        }
        for model_id, (context_window, vision, _levels) in MODELS.items()
    },
)

# The per-model effort step of `hermes model` (newer Hermes; the field is absent from 0.22.x).
if "setup_reasoning_efforts" in {f.name for f in dataclasses.fields(ProviderProfile)}:
    deapi.setup_reasoning_efforts = reasoning_levels

register_provider(deapi)
