"""A small, provider-agnostic LLM client.

Why write our own instead of using LangChain?
  * We only need one thing: "send a prompt, get JSON text back".
  * Owning this layer makes it easy to swap providers (Groq today, local Ollama later)
    and to record tokens and latency for every call (monitoring, Weekend 10).

Every client returns an LLMResponse with the text plus usage numbers.
"""
import os
import time
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> LLMResponse: ...


class GroqClient:
    """Groq's API follows the OpenAI chat-completions format."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 60):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Put it in the .env file.")
        # Model names change over time: check Groq's model list and set GROQ_MODEL in .env.
        self.model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self.timeout = timeout

    def complete_json(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        for attempt in range(4):  # retry when Groq says "too many requests" or has a hiccup
            resp = self._post(system, user)
            if resp.status_code not in (429, 500, 502, 503) or attempt == 3:
                break
            wait = float(resp.headers.get("retry-after", 2 ** (attempt + 1)))
            time.sleep(min(wait, 60))
        if resp.status_code != 200:
            # Show Groq's own error message (e.g. "model not found") instead of a bare status code
            raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        usage = data.get("usage", {})
        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            model=self.model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def _post(self, system: str, user: str) -> httpx.Response:
        return httpx.post(
            self.URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,  # same input -> (nearly) same output; important for evaluation
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
            },
            timeout=self.timeout,
        )


class OllamaClient:
    """Runs a model on your own machine (used in Weekend 11 for the local vs hosted comparison)."""

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 300):
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.timeout = timeout

    def complete_json(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        resp = httpx.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "stream": False, "format": "json",
                  "options": {"temperature": 0},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return LLMResponse(
            text=data["message"]["content"],
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


def get_client(provider: str) -> LLMClient:
    if provider == "groq":
        return GroqClient()
    if provider == "ollama":
        return OllamaClient()
    raise ValueError(f"Unknown provider '{provider}' (use 'groq' or 'ollama')")
