"""Field-level accuracy against hand-labelled ground truth.

Ground truth lives next to each sample as `<name>.json`. A field counts as
correct when the normalised values match exactly; parts are scored as a set
of part numbers (precision / recall / F1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from mrex.models import SCALAR_FIELDS, MaintenanceRecord
from mrex.pipeline import ExtractionResult


def _norm(v):
    if v is None:
        return None
    if isinstance(v, float):
        return round(v, 1)
    return str(v).strip().lower()


@dataclass
class Score:
    per_field: dict[str, list[bool]] = field(default_factory=dict)
    part_tp: int = 0
    part_fp: int = 0
    part_fn: int = 0

    def add(self, pred: MaintenanceRecord | None, gold: MaintenanceRecord) -> None:
        p = pred.model_dump(mode="json") if pred else {}
        g = gold.model_dump(mode="json")
        for f in SCALAR_FIELDS:
            self.per_field.setdefault(f, []).append(_norm(p.get(f)) == _norm(g.get(f)))
        pp = {x["part_number"] for x in p.get("parts_replaced", [])}
        gp = {x["part_number"] for x in g["parts_replaced"]}
        self.part_tp += len(pp & gp)
        self.part_fp += len(pp - gp)
        self.part_fn += len(gp - pp)

    @property
    def field_accuracy(self) -> dict[str, float]:
        return {k: sum(v) / len(v) for k, v in self.per_field.items() if v}

    @property
    def overall(self) -> float:
        allv = [b for v in self.per_field.values() for b in v]
        return sum(allv) / len(allv) if allv else 0.0

    @property
    def parts_f1(self) -> float:
        prec = self.part_tp / (self.part_tp + self.part_fp) if self.part_tp + self.part_fp else 0.0
        rec = self.part_tp / (self.part_tp + self.part_fn) if self.part_tp + self.part_fn else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def load_gold(sample: Path) -> MaintenanceRecord | None:
    gold = sample.with_suffix(".json")
    if not gold.exists():
        return None
    return MaintenanceRecord.model_validate(json.loads(gold.read_text()))


def score(results: list[ExtractionResult]) -> Score:
    s = Score()
    for r in results:
        gold = load_gold(Path(r.source))
        if gold is not None:
            s.add(r.record, gold)
    return s
