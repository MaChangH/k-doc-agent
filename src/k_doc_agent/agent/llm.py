"""Unified LLM client supporting local Ollama (qwen3:4b-instruct) and commercial APIs (DeepSeek / OpenRouter)."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import httpx

from k_doc_agent.config import settings

# Approximate public pricing per 1M tokens (USD) for cost benchmarking
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "ollama": (0.0, 0.0),
    "deepseek-flash": (0.14, 0.28),
    "deepseek-chat": (0.27, 1.10),
    "google/gemini-2.5-flash": (0.15, 0.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    est_cost_usd: float


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def estimate_cost(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if provider == "ollama":
        return 0.0
    in_p, out_p = MODEL_PRICING_PER_1M.get(model, (0.20, 0.80))
    return round((prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0, 6)


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or settings.llm_provider).lower()
        if model:
            self.model = model
        elif self.provider == "ollama":
            self.model = settings.local_llm_model
        elif self.provider == "deepseek":
            self.model = settings.deepseek_model
        elif self.provider == "openrouter":
            self.model = settings.openrouter_model
        else:
            self.model = settings.local_llm_model

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 700) -> LLMResponse:
        t0 = time.perf_counter()
        if self.provider == "ollama":
            payload = {
                "model": self.model,
                "stream": False,
                "think": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            with httpx.Client(timeout=settings.request_timeout_s) as client:
                res = client.post(f"{settings.ollama_base_url.rstrip('/')}/api/chat", json=payload)
                res.raise_for_status()
                body = res.json()
            text = _strip_think((body.get("message") or {}).get("content") or "")
            p_tok = int(body.get("prompt_eval_count") or 0)
            c_tok = int(body.get("eval_count") or 0)
        else:
            if self.provider == "deepseek":
                base = settings.deepseek_base_url.rstrip("/")
                key = os.environ.get("DEEPSEEK_API_KEY", "")
                extra_headers = {}
            elif self.provider == "openrouter":
                base = settings.openrouter_base_url.rstrip("/")
                key = os.environ.get("OPENROUTER_API_KEY", "")
                extra_headers = {"HTTP-Referer": "https://github.com/MaChangH/k-doc-agent", "X-Title": "k-doc-agent"}
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")
            if not key:
                raise RuntimeError(f"Missing API key for provider '{self.provider}'")
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **extra_headers}
            payload = {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            with httpx.Client(timeout=settings.request_timeout_s) as client:
                res = client.post(f"{base}/chat/completions", headers=headers, json=payload)
                res.raise_for_status()
                body = res.json()
            text = _strip_think((((body.get("choices") or [{}])[0].get("message") or {}).get("content")) or "")
            usage = body.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency_ms, 1),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            est_cost_usd=estimate_cost(self.provider, self.model, p_tok, c_tok),
        )
