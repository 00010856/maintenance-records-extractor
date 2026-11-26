"""Business-rule checks that a JSON Schema alone cannot express.

Errors are fed back to the LLM for one repair attempt; warnings are kept on
the result so a human reviewer knows which records to double-check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from mrex.models import MaintenanceRecord, RecordStatus

WO_PATTERN = re.compile(r"^[A-Z]{1,4}-?\d{3,8}$")


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check(record: MaintenanceRecord, today: date | None = None) -> ValidationReport:
    today = today or date.today()
    rep = ValidationReport()

    if record.work_order_number is None and record.asset_id is None:
        rep.errors.append("Neither work_order_number nor asset_id was found; one is required.")
    if record.work_order_number and not WO_PATTERN.match(record.work_order_number):
        rep.warnings.append(f"work_order_number '{record.work_order_number}' has an unusual format.")

    if record.service_date and record.service_date > today:
        rep.errors.append(f"service_date {record.service_date} is in the future.")
    if record.service_date and record.next_due_date and record.next_due_date <= record.service_date:
        rep.errors.append("next_due_date must be after service_date.")

    if record.status == RecordStatus.COMPLETED and not record.technician:
        rep.warnings.append("Record is completed but no technician signature was extracted.")
    if record.labor_hours is not None and record.labor_hours > 24:
        rep.warnings.append(f"labor_hours={record.labor_hours} is high for a single work order.")

    seen = set()
    for p in record.parts_replaced:
        if p.part_number in seen:
            rep.warnings.append(f"Part {p.part_number} listed twice.")
        seen.add(p.part_number)
    return rep
