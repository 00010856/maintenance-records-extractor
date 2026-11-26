"""Write results to JSON Lines, CSV (one row per record) or SQLite (records + parts)."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from mrex.pipeline import ExtractionResult

CSV_COLUMNS = [
    "source",
    "work_order_number",
    "asset_id",
    "asset_description",
    "maintenance_type",
    "service_date",
    "technician",
    "task_description",
    "parts",
    "labor_hours",
    "meter_reading",
    "next_due_date",
    "status",
    "ocr_confidence",
    "needs_review",
    "warnings",
]


def _flat(r: ExtractionResult) -> dict:
    rec = r.record.model_dump(mode="json") if r.record else {}
    parts = "; ".join(f"{p['part_number']} x{p['quantity']}" for p in rec.get("parts_replaced", []))
    row = {k: rec.get(k) for k in CSV_COLUMNS}
    row.update(
        source=r.source,
        parts=parts,
        ocr_confidence=r.ocr_confidence,
        needs_review=r.needs_review,
        warnings=" | ".join(r.errors + r.warnings),
    )
    return row


def to_jsonl(results: list[ExtractionResult], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def to_csv(results: list[ExtractionResult], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in results:
            w.writerow(_flat(r))


SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY,
    sha256 TEXT UNIQUE,
    source TEXT, work_order_number TEXT, asset_id TEXT, asset_description TEXT,
    maintenance_type TEXT, service_date TEXT, technician TEXT, task_description TEXT,
    labor_hours REAL, meter_reading REAL, next_due_date TEXT, status TEXT,
    ocr_confidence REAL, model TEXT, needs_review INTEGER
);
CREATE TABLE IF NOT EXISTS parts (
    record_id INTEGER REFERENCES records(id) ON DELETE CASCADE,
    part_number TEXT, description TEXT, quantity INTEGER
);
CREATE INDEX IF NOT EXISTS idx_records_asset ON records(asset_id, service_date);
"""


def to_sqlite(results: list[ExtractionResult], path: str | Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    with con:
        for r in results:
            rec = r.record.model_dump(mode="json") if r.record else {}
            con.execute("DELETE FROM records WHERE sha256 = ?", (r.sha256,))
            cur = con.execute(
                """INSERT INTO records (sha256, source, work_order_number, asset_id,
                   asset_description, maintenance_type, service_date, technician,
                   task_description, labor_hours, meter_reading, next_due_date, status,
                   ocr_confidence, model, needs_review)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    r.sha256,
                    r.source,
                    rec.get("work_order_number"),
                    rec.get("asset_id"),
                    rec.get("asset_description"),
                    rec.get("maintenance_type"),
                    rec.get("service_date"),
                    rec.get("technician"),
                    rec.get("task_description"),
                    rec.get("labor_hours"),
                    rec.get("meter_reading"),
                    rec.get("next_due_date"),
                    rec.get("status"),
                    r.ocr_confidence,
                    r.model,
                    int(r.needs_review),
                ),
            )
            con.executemany(
                "INSERT INTO parts VALUES (?,?,?,?)",
                [
                    (cur.lastrowid, p["part_number"], p.get("description"), p["quantity"])
                    for p in rec.get("parts_replaced", [])
                ],
            )
    con.close()


def export(results: list[ExtractionResult], path: str | Path) -> None:
    suffix = Path(path).suffix.lower()
    {
        ".jsonl": to_jsonl,
        ".json": to_jsonl,
        ".csv": to_csv,
        ".db": to_sqlite,
        ".sqlite": to_sqlite,
    }.get(suffix, to_jsonl)(results, path)
