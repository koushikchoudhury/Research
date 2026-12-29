"""Provider switch for LLM calls: none / ollama / gemini / groq / openai / anthropic.

Configured with environment variables (or Streamlit secrets copied into env):

    LLM_PROVIDER = none | ollama | gemini | groq | openai | anthropic
    LLM_MODEL    = model name (optional; sensible default per provider)
    GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
    OLLAMA_HOST  = http://localhost:11434 (default)

``none`` never calls a network service; callers fall back to templates.
Only plain ``requests`` is used, so no vendor SDK is required.
"""
from __future__ import annotations

import os

import requests

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "gemini": "gemini-3.8-flash",  # free tier in Google AI Studio; override with LLM_MODEL
    "groq": "llama-3.1-8b-instant",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-5-5",
}
KEY_ENV = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def available_providers() -> list[str]:
    """Providers that can actually be used right now (key present / server up)."""
    out = ["none"]
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    try:
        if requests.get(f"{host}/api/tags", timeout=0.5).ok:
            out.append("ollama")
    except requests.RequestException:
        pass
    out += [p for p, k in KEY_ENV.items() if os.getenv(k)]
    return out


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None, timeout: int = 60):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "none")).lower()
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(self.provider, "")
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return self.provider != "none"

    def chat(self, messages: list[dict], system: str = "", temperature: float = 0.3, max_tokens: int = 600) -> str:
        if not self.enabled:
            raise RuntimeError("LLM provider is 'none'")
        if self.provider == "anthropic":
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": self.model, "system": system, "messages": messages,
                      "max_tokens": max_tokens, "temperature": temperature},
                timeout=self.timeout)
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        # OpenAI-compatible chat completions: openai, gemini, groq, ollama
        base = {
            "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
            "openai": "https://api.openai.com/v1",
            "groq": "https://api.groq.com/openai/v1",
            "ollama": os.getenv("OLLAMA_HOST", "http://localhost:11434") + "/v1",
        }[self.provider]
        headers = {"content-type": "application/json"}
        if self.provider in KEY_ENV:
            headers["authorization"] = f"Bearer {os.environ[KEY_ENV[self.provider]]}"
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        r = requests.post(f"{base}/chat/completions", headers=headers, timeout=self.timeout,
                          json={"model": self.model, "messages": msgs, "temperature": temperature,
                                "max_tokens": max_tokens})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
