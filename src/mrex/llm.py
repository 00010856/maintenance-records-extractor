"""LLM clients behind a single `chat()` interface.

Plain HTTP via httpx instead of vendor SDKs keeps dependencies small and
makes every provider look the same to the pipeline:

- `OpenAICompatibleClient`: OpenAI, Azure OpenAI, Mistral, Groq, or a local
  Ollama / vLLM / LM Studio server (they all speak /v1/chat/completions).
- `AnthropicClient`: Claude via the Messages API.
- `RuleBasedClient`: regex baseline, no network. Used for offline runs, CI,
  and as the comparison point that shows what the LLM actually adds.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str


class LLMClient(Protocol):
    name: str

    def chat(self, system: str, messages: list[Message]) -> str: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ):
        self.model = model or os.getenv("MREX_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("MREX_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.name = f"openai-compatible:{self.model}"
        self._http = httpx.Client(timeout=timeout)

    def chat(self, system: str, messages: list[Message]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
        }
        r = self._http.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class AnthropicClient:
    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 60.0):
        self.model = model or os.getenv("MREX_MODEL", "claude-haiku-4-5")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.name = f"anthropic:{self.model}"
        self._http = httpx.Client(timeout=timeout)

    def chat(self, system: str, messages: list[Message]) -> str:
        r = self._http.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 1024,
                "temperature": 0,
                "system": system,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
            },
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])


# --------------------------------------------------------------------------- baseline

_DATE = r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{2,4})"


def _find(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None


def _iso(d: str | None) -> str | None:
    if not d:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
        return d
    parts = re.split(r"[/.]", d)
    if len(parts) != 3:
        return None
    day, month, year = parts
    if len(year) == 2:
        year = "20" + year
    try:
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    except ValueError:
        return None


def _num(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return float(s.replace(",", ".").replace(" ", ""))
    except ValueError:
        return None


class RuleBasedClient:
    """Deterministic regex extractor that returns the same JSON shape as an LLM.

    It only understands the labelled layout of our sample forms, which is the
    point: it is the "before" in the before/after comparison in the README.
    """

    name = "rule-based"

    def chat(self, system: str, messages: list[Message]) -> str:
        # The document is always in the first user turn; repair turns cannot be
        # acted on by regexes, so the baseline simply re-extracts.
        user = next(m.content for m in messages if m.role == "user")
        m = re.search(r"<<<\n(.*)\n>>>", user, flags=re.DOTALL)
        text = m.group(1) if m else user

        mtype = (_find(r"^\s*Type\s*[:;]\s*(\w+)", text) or "unknown").lower()
        status = (_find(r"^\s*Status\s*[:;]\s*([\w ]+)", text) or "unknown").lower().replace(" ", "_")
        parts = [
            {"part_number": pn, "description": desc.strip() or None, "quantity": int(qty)}
            for pn, desc, qty in re.findall(
                r"P/?N[:\s]*([A-Z0-9-]+)\s+(.*?)\s+(?:x|qty[:\s]*)(\d+)", text, flags=re.IGNORECASE
            )
        ]
        record = {
            "work_order_number": _find(r"^\s*Work\s*Order\s*(?:No\.?|#|Number)?\s*[:;]\s*([A-Z0-9-]+)", text),
            "asset_id": _find(r"Asset\s*(?:ID|No\.?)\s*[:;]\s*([A-Z0-9-]+)", text),
            "asset_description": _find(r"Equipment\s*[:;]\s*(.+)", text),
            "maintenance_type": mtype if mtype in {"preventive", "corrective", "inspection"} else "unknown",
            "service_date": _iso(_find(r"(?:Service\s*)?Date\s*[:;]\s*" + _DATE, text)),
            "technician": _find(r"Technician\s*[:;]\s*([A-Za-z .'-]+?)\s*$", text),
            "task_description": _find(r"Work\s*Performed\s*[:;]\s*(.+)", text),
            "parts_replaced": parts,
            "labor_hours": _num(_find(r"Labou?r\s*(?:Hours|h)\s*[:;]\s*([\d.,]+)", text)),
            "meter_reading": _num(_find(r"Meter\s*(?:Reading)?\s*[:;]\s*([\d ,.]+)", text)),
            "next_due_date": _iso(_find(r"Next\s*(?:Service\s*)?Due\s*[:;]\s*" + _DATE, text)),
            "status": status if status in {"completed", "in_progress", "deferred"} else "unknown",
        }
        return json.dumps(record)


def make_client(provider: str | None = None, model: str | None = None) -> LLMClient:
    provider = (provider or os.getenv("MREX_PROVIDER", "rule-based")).lower()
    if provider in {"openai", "openai-compatible", "ollama", "mistral", "groq"}:
        base = None
        if provider == "ollama":
            base = os.getenv("MREX_BASE_URL", "http://localhost:11434/v1")
        return OpenAICompatibleClient(model=model, base_url=base)
    if provider in {"anthropic", "claude"}:
        return AnthropicClient(model=model)
    if provider in {"rule-based", "rules", "baseline", "offline"}:
        return RuleBasedClient()
    raise ValueError(f"Unknown provider '{provider}'")
