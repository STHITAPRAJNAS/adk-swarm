"""Model-agnostic LLM resolver bridging Google ADK native Gemini and LiteLLM."""

from __future__ import annotations

import os

from google.adk.models.base_llm import BaseLlm

LITELLM_PROVIDER_PREFIXES = (
    "openai/",
    "anthropic/",
    "ollama/",
    "ollama_chat/",
    "deepseek/",
    "groq/",
    "mistral/",
    "xai/",
    "openrouter/",
    "together_ai/",
    "fireworks_ai/",
    "bedrock/",
    "azure/",
    "vertex_ai/",
    "cohere/",
)


def describe_model(model: str | BaseLlm) -> str:
    """Return a readable identifier for a model string or ADK BaseLlm instance."""
    if isinstance(model, str):
        return model
    return getattr(model, "model", model.__class__.__name__)


def resolve_model(model: str | BaseLlm | None = "auto") -> str | BaseLlm:
    """Resolve a model specifier into a native ADK Gemini string or ADK `LiteLlm` wrapper.

    Examples:
      - `'gemini-2.5-flash'` / `'gemini-2.5-pro'` -> Native Google ADK Gemini backend
      - `'openai/gpt-4.1'` / `'openai/o4-mini'` -> `LiteLlm(model='openai/...')`
      - `'anthropic/claude-sonnet-4-20250514'` -> `LiteLlm(model='anthropic/...')`
      - `'ollama/qwen2.5-coder'` -> `LiteLlm(model='ollama/...')`
      - `'litellm/<provider>/<model>'` -> Explicit `LiteLlm(model='<provider>/<model>')`
      - `'auto'` -> Picks the first configured provider from environment variables
      - Any custom `BaseLlm` instance -> Passed straight through to ADK
    """
    if isinstance(model, BaseLlm):
        return model

    if model in (None, "auto"):
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini-2.5-flash"
        if os.environ.get("OPENAI_API_KEY"):
            from google.adk.models.lite_llm import LiteLlm

            return LiteLlm(model="openai/gpt-4.1")
        if os.environ.get("ANTHROPIC_API_KEY"):
            from google.adk.models.lite_llm import LiteLlm

            return LiteLlm(model="anthropic/claude-sonnet-4-20250514")
        if os.environ.get("GROQ_API_KEY"):
            from google.adk.models.lite_llm import LiteLlm

            return LiteLlm(model="groq/llama-3.3-70b-versatile")
        if os.environ.get("OLLAMA_API_BASE"):
            from google.adk.models.lite_llm import LiteLlm

            return LiteLlm(model="ollama_chat/qwen2.5-coder")
        raise RuntimeError(
            "No LLM API credentials detected for model='auto'. Set one of "
            "GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY, or OLLAMA_API_BASE, "
            "or pass an explicit `model=` (e.g. 'gemini-2.5-flash', 'openai/gpt-4.1', "
            "'anthropic/claude-sonnet-4-20250514', or a custom ADK BaseLlm)."
        )

    assert isinstance(model, str)
    if model.startswith("litellm/"):
        from google.adk.models.lite_llm import LiteLlm

        return LiteLlm(model=model.removeprefix("litellm/"))

    if model.startswith(LITELLM_PROVIDER_PREFIXES):
        from google.adk.models.lite_llm import LiteLlm

        return LiteLlm(model=model)

    # Native Gemini model names (e.g. "gemini-2.5-flash", "gemini-2.5-pro") run natively in ADK
    return model
