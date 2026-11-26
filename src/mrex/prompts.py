"""Prompt templates. Kept in one place so they can be versioned and diffed."""

from __future__ import annotations

import json

from mrex.models import MaintenanceRecord

PROMPT_VERSION = "2026-11-v1"

SYSTEM_PROMPT = """You extract structured data from OCR text of equipment maintenance work orders.

Rules:
- Answer with ONE JSON object that matches the JSON Schema below. No prose, no markdown fences.
- Only use information present in the text. If a field is missing or unreadable, use null
  (or "unknown" for enum fields). Never guess IDs, part numbers or dates.
- Dates must be ISO 8601 (YYYY-MM-DD). Convert formats like 03/11/2026 using day-first order
  unless the document clearly uses month-first.
- OCR noise is expected: fix obvious character confusions (O/0, l/1, S/5) only inside IDs
  and numbers when the surrounding pattern makes the correction unambiguous.
- task_description: one concise sentence in English summarising the work performed.

JSON Schema:
{schema}
"""

USER_PROMPT = """OCR text of the work order (mean OCR confidence: {confidence}%):
<<<
{text}
>>>"""

REPAIR_PROMPT = """Your previous answer failed validation:
{errors}

Return a corrected JSON object only."""


def system_prompt() -> str:
    schema = MaintenanceRecord.model_json_schema()
    return SYSTEM_PROMPT.format(schema=json.dumps(schema, indent=None))


def user_prompt(text: str, confidence: float | None) -> str:
    conf = "n/a" if confidence is None else f"{confidence:.0f}"
    return USER_PROMPT.format(text=text.strip(), confidence=conf)
