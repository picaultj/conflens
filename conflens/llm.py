"""Provider-agnostic LLM layer, built on `PydanticAI <https://ai.pydantic.dev>`_.

Every LLM task in ConfLens is a **dedicated PydanticAI agent** with its own system
prompt and a typed Pydantic output model (see :mod:`conflens.agents`). This module
only builds the *model* those agents run on, from the provider chosen in the UI:

* **anthropic** — Claude models (``AnthropicModel``);
* **openai** — OpenAI or any OpenAI-compatible endpoint via ``base_url``
  (``OpenAIChatModel``); and
* **litellm** — a LiteLLM endpoint / proxy via ``base_url`` (``LiteLLMProvider``),
  accepting LiteLLM-style model names such as ``openai/gpt-4o``.

Structured output, validation (with automatic re-prompting when the model returns
something that doesn't fit the schema) and transient-error retries are handled by
PydanticAI and the provider SDKs.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Optional, TypeVar

# Silence PydanticAI's one-off startup banner in the CLI / GUI output.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

if TYPE_CHECKING:  # pragma: no cover
    from pydantic_ai import Agent
    from pydantic_ai.models import Model

# ---------------------------------------------------------------------------
# Provider / model catalogue (suggestions shown in the UI; any string works)
# ---------------------------------------------------------------------------
PROVIDERS = ["anthropic", "openai", "litellm"]

DEFAULT_MODELS = {
    "anthropic": "claude-opus-4-8",
    "openai": "gpt-6-luna",
    "litellm": "gpt-6-luna",  # user supplies, e.g. "openai/gpt-4o" or a proxy model name
}

MODEL_SUGGESTIONS = {
    "anthropic": ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"],
    "openai": ["gpt-6-luna", "gpt-5.4", "gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "o4-mini"],
    "litellm": ["gpt-6-luna", "gpt-5.4", "gpt-5.5", "gpt-5.1"],
}

# Output-validation retries per agent run (the model is re-prompted with the
# validation error when its answer doesn't match the output schema).
AGENT_RETRIES = 2


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Model factory + key detection
# ---------------------------------------------------------------------------
def make_model(
    provider: str,
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> "Model":
    """Build the PydanticAI model the dedicated agents run on."""
    api_key = (api_key or "").strip() or None
    base_url = (base_url or "").strip() or None
    model = (model or "").strip()
    if not model:
        raise LLMError(f"A model name is required for the {provider!r} provider.")
    try:
        if provider == "anthropic":
            from pydantic_ai.models.anthropic import AnthropicModel
            from pydantic_ai.providers.anthropic import AnthropicProvider

            return AnthropicModel(
                model,
                provider=AnthropicProvider(
                    api_key=api_key or env_key_for("anthropic"), base_url=base_url
                ),
            )
        if provider == "openai":
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.openai import OpenAIProvider

            return OpenAIChatModel(
                model,
                provider=OpenAIProvider(
                    base_url=base_url, api_key=api_key or env_key_for("openai") or "missing"
                ),
            )
        if provider == "litellm":
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.litellm import LiteLLMProvider

            return OpenAIChatModel(
                model,
                provider=LiteLLMProvider(
                    api_key=api_key or env_key_for("litellm"), api_base=base_url
                ),
            )
    except ImportError as e:  # pragma: no cover - dependency is declared
        raise LLMError(f"Missing LLM dependency for provider {provider!r}: {e}") from e
    except Exception as e:  # noqa: BLE001 - SDK client construction errors vary
        raise LLMError(f"Could not initialise the {provider} model: {e}") from e
    raise LLMError(f"Unknown provider: {provider}")


OutputT = TypeVar("OutputT")


def run_agent(
    agent: "Agent[Any, OutputT]",
    prompt: str,
    model: "Model",
    *,
    max_tokens: int = 8000,
) -> OutputT:
    """Run a dedicated agent synchronously on ``model`` and return its typed output.

    Provider / validation failures are surfaced as :class:`LLMError` so the UI
    can show a readable message.
    """
    try:
        result = agent.run_sync(
            prompt,
            model=model,
            model_settings={"max_tokens": max_tokens, "temperature": 0},
        )
    except LLMError:
        raise
    except Exception as e:  # noqa: BLE001 - provider exceptions vary widely
        label = agent.name or "LLM"
        raise LLMError(f"{label} agent failed: {type(e).__name__}: {e}") from e
    return result.output


def env_key_for(provider: str) -> Optional[str]:
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if provider == "openai":
        return os.environ.get("OPENAI_API_KEY")
    if provider == "litellm":
        return os.environ.get("LITELLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return None
