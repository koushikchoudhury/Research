"""Provider switch for LLM calls: none / ollama / openrouter / gemini / groq / openai / anthropic.

Configured with environment variables (or Streamlit secrets copied into env):

    LLM_PROVIDER = none | ollama | openrouter | gemini | groq | openai | anthropic
    LLM_MODEL    = model name (optional; sensible default per provider)
    OPENROUTER_API_KEY / GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
    LLM_DAILY_LIMIT = max LLM calls per UTC day for the whole app (default 40), then templates
    OLLAMA_HOST  = http://localhost:11434 (default)

``none`` never calls a network service; callers fall back to templates.
Only plain ``requests`` is used, so no vendor SDK is required.
"""
from __future__ import annotations

import datetime as dt
import os
import threading

import requests


class LLMHTTPError(RuntimeError):
    """Non-2xx answer from a provider, with its status code and message."""


def _check(r: requests.Response) -> None:
    if not r.ok:
        raise LLMHTTPError(f"HTTP {r.status_code} from {r.url.split('?')[0]}: {r.text[:300]}")


def _ran_out(data: dict) -> bool:
    """True when the reply is empty because the token budget ran out (typically spent on reasoning)."""
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    return choice.get("finish_reason") == "length" and not (content or "").strip() if not isinstance(content, list) else False


def _content(data: dict, model: str) -> str:
    """Text of the first choice; providers may return None or a list of parts."""
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if not content or not content.strip():
        raise LLMHTTPError(f"empty reply from {data.get('model', model)} "
                           f"(finish_reason={choice.get('finish_reason')})")
    return content


class DailyLimitReached(RuntimeError):
    """Raised when the app-wide daily LLM budget is used up."""


_usage = {"day": None, "count": 0}
_lock = threading.Lock()


def _take_quota() -> None:
    """Count one call against LLM_DAILY_LIMIT (shared by every visitor of the app process)."""
    limit = int(os.getenv("LLM_DAILY_LIMIT", "40"))
    today = dt.datetime.now(dt.timezone.utc).date()
    with _lock:
        if _usage["day"] != today:
            _usage.update(day=today, count=0)
        if _usage["count"] >= limit:
            raise DailyLimitReached(f"daily LLM limit of {limit} calls reached")
        _usage["count"] += 1


def calls_left_today() -> int:
    limit = int(os.getenv("LLM_DAILY_LIMIT", "40"))
    today = dt.datetime.now(dt.timezone.utc).date()
    return limit if _usage["day"] != today else max(0, limit - _usage["count"])

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "openrouter": "openrouter/free",  # OpenRouter's router over its free models; no card needed
    "gemini": "gemini-3.8-flash",  # free tier in Google AI Studio; override with LLM_MODEL
    "groq": "llama-3.1-8b-instant",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-5-5",
}
KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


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
    def __init__(self, provider: str | None = None, model: str | None = None, timeout: int = 30):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "none")).lower()
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(self.provider, "")
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return self.provider != "none"

    def chat(self, messages: list[dict], system: str = "", temperature: float = 0.3, max_tokens: int = 1200) -> str:
        if not self.enabled:
            raise RuntimeError("LLM provider is 'none'")
        if self.provider != "ollama":  # local models cost nothing; cap hosted ones
            _take_quota()
        if self.provider == "anthropic":
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": self.model, "system": system, "messages": messages,
                      "max_tokens": max_tokens, "temperature": temperature},
                timeout=self.timeout)
            _check(r)
            return "".join(b.get("text", "") for b in r.json()["content"])
        # OpenAI-compatible chat completions: openai, openrouter, gemini, groq, ollama
        base = {
            "openrouter": "https://openrouter.ai/api/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
            "openai": "https://api.openai.com/v1",
            "groq": "https://api.groq.com/openai/v1",
            "ollama": os.getenv("OLLAMA_HOST", "http://localhost:11434") + "/v1",
        }[self.provider]
        headers = {"content-type": "application/json"}
        if self.provider in KEY_ENV:
            headers["authorization"] = f"Bearer {os.environ[KEY_ENV[self.provider]]}"
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        body = {"model": self.model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens}
        if self.provider == "openrouter":
            # free "thinking" models can spend the whole budget reasoning (slow, empty reply):
            # keep reasoning short and out of the response
            body["reasoning"] = {"effort": "low", "exclude": True}
        r = requests.post(f"{base}/chat/completions", headers=headers, timeout=self.timeout, json=body)
        _check(r)
        data = r.json()
        if self.provider == "openrouter" and _ran_out(data):
            # the model still thought until the limit: ask once more with reasoning switched off
            # (models that cannot switch it off answer HTTP 400, which is reported as usual)
            body["reasoning"] = {"enabled": False}
            body["max_tokens"] = max(max_tokens, 1500)
            r = requests.post(f"{base}/chat/completions", headers=headers, timeout=self.timeout, json=body)
            _check(r)
            data = r.json()
        return _content(data, self.model)
