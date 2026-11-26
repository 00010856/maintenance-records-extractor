from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from mrex import export
from mrex.evaluate import Score
from mrex.llm import Message, RuleBasedClient
from mrex.models import MaintenanceRecord, PartReplaced
from mrex.ocr import OcrResult
from mrex.pipeline import Pipeline, _parse_json
from mrex.validate import check

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

GOOD = {
    "work_order_number": "wo-24040",
    "asset_id": "HVAC-221",
    "maintenance_type": "preventive",
    "service_date": "2026-01-29",
    "technician": "Sophie Durand",
    "task_description": "Lubricated bearings and replaced drive belt.",
    "parts_replaced": [{"part_number": "P/N B-1180", "description": "V-belt", "quantity": 2}],
    "labor_hours": 2.5,
    "meter_reading": 2700,
    "next_due_date": "2026-04-29",
    "status": "completed",
}


class ScriptedLLM:
    """Returns pre-written answers in order and records what it was sent."""

    name = "scripted"

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.calls: list[list[Message]] = []

    def chat(self, system: str, messages: list[Message]) -> str:
        self.calls.append(list(messages))
        return self.answers.pop(0)


class FakeOCR:
    def __init__(self, text: str, conf: float = 92.0):
        self.text, self.conf = text, conf

    def recognise(self, image):
        return OcrResult(self.text, self.conf)


@pytest.fixture
def png(tmp_path: Path) -> Path:
    p = tmp_path / "scan.png"
    Image.new("RGB", (40, 40), "white").save(p)
    return p


# ----------------------------------------------------------------- models / parsing
def test_part_number_and_ids_are_normalised():
    rec = MaintenanceRecord.model_validate(GOOD)
    assert rec.work_order_number == "WO-24040"
    assert rec.parts_replaced[0].part_number == "B-1180"
    assert PartReplaced(part_number="pn: 4471-22b").part_number == "4471-22B"


@pytest.mark.parametrize(
    "raw",
    [
        json.dumps(GOOD),
        f"```json\n{json.dumps(GOOD)}\n```",
        f"Here you go:\n{json.dumps(GOOD)}\nDone.",
    ],
)
def test_parse_json_tolerates_fences_and_prose(raw):
    assert _parse_json(raw)["asset_id"] == "HVAC-221"


# ----------------------------------------------------------------- validation
def test_business_rules():
    rec = MaintenanceRecord.model_validate({**GOOD, "next_due_date": "2026-01-01"})
    assert "next_due_date must be after service_date." in check(rec).errors

    future = MaintenanceRecord.model_validate({**GOOD, "service_date": "2030-01-01", "next_due_date": None})
    assert any("future" in e for e in check(future, today=date(2026, 11, 26)).errors)

    empty = MaintenanceRecord()
    assert not check(empty).ok


# ----------------------------------------------------------------- pipeline
def test_repair_loop_sends_errors_back(png):
    bad = json.dumps({**GOOD, "next_due_date": "2025-01-01"})
    llm = ScriptedLLM(bad, json.dumps(GOOD))
    res = Pipeline(llm=llm, ocr=FakeOCR("anything")).run(png)

    assert res.attempts == 2
    assert res.errors == []
    assert res.record.next_due_date == date(2026, 4, 29)
    repair_turn = llm.calls[1][-1].content
    assert "next_due_date must be after service_date" in repair_turn


def test_invalid_json_twice_gives_no_record(png):
    res = Pipeline(llm=ScriptedLLM("not json", "still not json"), ocr=FakeOCR("x")).run(png)
    assert res.record is None and res.needs_review


def test_low_ocr_confidence_flags_review(png):
    res = Pipeline(llm=ScriptedLLM(json.dumps(GOOD)), ocr=FakeOCR("x", conf=41.0)).run(png)
    assert res.needs_review
    assert any("Low OCR confidence" in w for w in res.warnings)


def test_cache_skips_second_llm_call(png, tmp_path):
    llm = ScriptedLLM(json.dumps(GOOD))  # only one answer available
    pipe = Pipeline(llm=llm, ocr=FakeOCR("x"), cache_dir=tmp_path / "cache")
    first, second = pipe.run(png), pipe.run(png)
    assert first.record == second.record
    assert len(llm.calls) == 1


def test_txt_input_bypasses_ocr(tmp_path):
    doc = tmp_path / "wo.txt"
    doc.write_text("Work Order No: WO-1234\nAsset ID: PMP-0760\nService Date: 03/11/2026\n")
    res = Pipeline(llm=RuleBasedClient(), ocr=FakeOCR("should not be used")).run(doc)
    assert res.ocr_confidence is None
    assert res.record.asset_id == "PMP-0760"
    assert res.record.service_date == date(2026, 11, 3)


# ----------------------------------------------------------------- export / eval
def test_exports(png, tmp_path):
    res = Pipeline(llm=ScriptedLLM(json.dumps(GOOD)), ocr=FakeOCR("x")).run(png)
    export.export([res], tmp_path / "out.csv")
    assert "B-1180 x2" in (tmp_path / "out.csv").read_text()

    export.export([res], tmp_path / "out.db")
    con = sqlite3.connect(tmp_path / "out.db")
    assert con.execute("SELECT asset_id FROM records").fetchone() == ("HVAC-221",)
    assert con.execute("SELECT quantity FROM parts").fetchone() == (2,)

    export.export([res], tmp_path / "out.jsonl")
    assert json.loads((tmp_path / "out.jsonl").read_text())["record"]["status"] == "completed"


def test_score():
    gold = MaintenanceRecord.model_validate(GOOD)
    pred = MaintenanceRecord.model_validate({**GOOD, "technician": "S. Durand", "parts_replaced": []})
    s = Score()
    s.add(pred, gold)
    assert s.field_accuracy["technician"] == 0.0
    assert s.field_accuracy["asset_id"] == 1.0
    assert s.parts_f1 == 0.0


# ----------------------------------------------------------------- end-to-end (real OCR)
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_end_to_end_on_form_sample():
    sample = SAMPLES / "wo_01_form.png"
    res = Pipeline(llm=RuleBasedClient()).run(sample)
    gold = json.loads(sample.with_suffix(".json").read_text())
    assert res.ocr_confidence > 80
    assert res.record.asset_id == gold["asset_id"]
    assert res.record.service_date.isoformat() == gold["service_date"]
