"""Orchestration: ingest -> OCR -> LLM extraction -> validation (-> repair) -> result."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mrex import ingest, prompts
from mrex.llm import LLMClient, Message, RuleBasedClient
from mrex.models import MaintenanceRecord
from mrex.ocr import OcrEngine, TesseractEngine
from mrex.validate import check

log = logging.getLogger("mrex")
LOW_OCR_CONFIDENCE = 60.0


@dataclass
class ExtractionResult:
    source: str
    sha256: str
    record: MaintenanceRecord | None
    ocr_text: str
    ocr_confidence: float | None
    model: str
    prompt_version: str
    attempts: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def needs_review(self) -> bool:
        low_ocr = self.ocr_confidence is not None and self.ocr_confidence < LOW_OCR_CONFIDENCE
        return self.record is None or bool(self.errors) or bool(self.warnings) or low_ocr

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["record"] = self.record.model_dump(mode="json") if self.record else None
        d["needs_review"] = self.needs_review
        return d


def _parse_json(raw: str) -> dict[str, Any]:
    """Accept bare JSON, or JSON wrapped in ``` fences / short prose."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL)
    if fence:
        raw = fence.group(1)
    elif not raw.startswith("{"):
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    return json.loads(raw)


class Pipeline:
    def __init__(
        self,
        llm: LLMClient | None = None,
        ocr: OcrEngine | None = None,
        max_repairs: int = 1,
        cache_dir: str | Path | None = None,
    ):
        self.llm = llm or RuleBasedClient()
        self.ocr = ocr or TesseractEngine()
        self.max_repairs = max_repairs
        self.cache_dir = Path(cache_dir) if cache_dir else None

    # ------------------------------------------------------------------ stages
    def read_text(self, doc: ingest.Document) -> tuple[str, float | None]:
        chunks, confs = [], []
        for page in doc.pages:
            if page.native_text:
                chunks.append(page.native_text)
            elif page.image is not None:
                res = self.ocr.recognise(page.image)
                chunks.append(res.text)
                confs.append(res.mean_confidence)
        conf = round(sum(confs) / len(confs), 1) if confs else None
        return "\n\n".join(chunks), conf

    def extract(
        self, text: str, confidence: float | None
    ) -> tuple[MaintenanceRecord | None, int, list[str], list[str]]:
        system = prompts.system_prompt()
        messages = [Message("user", prompts.user_prompt(text, confidence))]
        errors: list[str] = []
        for attempt in range(1, self.max_repairs + 2):
            raw = self.llm.chat(system, messages)
            try:
                record = MaintenanceRecord.model_validate(_parse_json(raw))
            except (json.JSONDecodeError, ValidationError) as exc:
                errors = [str(exc)]
            else:
                report = check(record)
                if report.ok:
                    return record, attempt, [], report.warnings
                errors = report.errors
                if attempt > self.max_repairs:
                    return record, attempt, errors, report.warnings
            log.info("attempt %d failed validation: %s", attempt, errors)
            messages += [
                Message("assistant", raw),
                Message("user", prompts.REPAIR_PROMPT.format(errors="\n".join(f"- {e}" for e in errors))),
            ]
        return None, self.max_repairs + 1, errors, []

    # ------------------------------------------------------------------ public
    def run(self, path: str | Path) -> ExtractionResult:
        t0 = time.perf_counter()
        doc = ingest.load(path)
        cached = self._cache_get(doc.sha256)
        if cached:
            return cached

        text, conf = self.read_text(doc)
        record, attempts, errors, warnings = self.extract(text, conf)
        if conf is not None and conf < LOW_OCR_CONFIDENCE:
            warnings = [*warnings, f"Low OCR confidence ({conf}%)."]

        result = ExtractionResult(
            source=str(doc.path),
            sha256=doc.sha256,
            record=record,
            ocr_text=text,
            ocr_confidence=conf,
            model=self.llm.name,
            prompt_version=prompts.PROMPT_VERSION,
            attempts=attempts,
            errors=errors,
            warnings=warnings,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
        self._cache_put(result)
        return result

    def run_many(self, paths: list[str | Path]) -> list[ExtractionResult]:
        return [self.run(p) for p in paths]

    # ------------------------------------------------------------------ cache
    def _cache_key(self, sha: str) -> Path | None:
        if not self.cache_dir:
            return None
        safe_model = re.sub(r"[^A-Za-z0-9_.-]", "_", self.llm.name)
        return self.cache_dir / f"{sha[:16]}_{safe_model}_{prompts.PROMPT_VERSION}.json"

    def _cache_get(self, sha: str) -> ExtractionResult | None:
        key = self._cache_key(sha)
        if not key or not key.exists():
            return None
        d = json.loads(key.read_text())
        d.pop("needs_review", None)
        d["record"] = MaintenanceRecord.model_validate(d["record"]) if d["record"] else None
        return ExtractionResult(**d)

    def _cache_put(self, result: ExtractionResult) -> None:
        key = self._cache_key(result.sha256)
        if key:
            key.parent.mkdir(parents=True, exist_ok=True)
            key.write_text(json.dumps(result.to_dict(), indent=2))
