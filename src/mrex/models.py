"""Target schema for an extracted maintenance record.

The schema is the contract between the LLM and the rest of the pipeline:
it is sent to the model as a JSON Schema and every answer is parsed back
through it, so a malformed answer fails loudly instead of leaking downstream.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class RecordStatus(str, Enum):
    COMPLETED = "completed"
    IN_PROGRESS = "in_progress"
    DEFERRED = "deferred"
    UNKNOWN = "unknown"


class MaintenanceType(str, Enum):
    PREVENTIVE = "preventive"
    CORRECTIVE = "corrective"
    INSPECTION = "inspection"
    UNKNOWN = "unknown"


class PartReplaced(BaseModel):
    part_number: str = Field(description="Manufacturer part number, e.g. 'P/N 4471-22B'.")
    description: str | None = Field(default=None, description="Human-readable part name.")
    quantity: int = Field(default=1, ge=1)

    @field_validator("part_number")
    @classmethod
    def normalise_part_number(cls, v: str) -> str:
        v = v.strip().upper()
        for prefix in ("P/N", "PN:", "PN", "PART NO.", "PART NO"):
            if v.startswith(prefix):
                v = v[len(prefix) :]
        return v.strip(" :#-")


class MaintenanceRecord(BaseModel):
    work_order_number: str | None = Field(default=None, description="Work order / job card ID.")
    asset_id: str | None = Field(default=None, description="Equipment, vehicle or aircraft identifier.")
    asset_description: str | None = Field(default=None, description="What the asset is.")
    maintenance_type: MaintenanceType = MaintenanceType.UNKNOWN
    service_date: date | None = Field(default=None, description="Date the work was performed.")
    technician: str | None = Field(default=None, description="Name of the technician who signed.")
    task_description: str | None = Field(default=None, description="Work performed, one sentence.")
    parts_replaced: list[PartReplaced] = Field(default_factory=list)
    labor_hours: float | None = Field(default=None, ge=0, le=500)
    meter_reading: float | None = Field(default=None, ge=0, description="Hours / km / cycles.")
    next_due_date: date | None = Field(default=None)
    status: RecordStatus = RecordStatus.UNKNOWN

    @field_validator("work_order_number", "asset_id")
    @classmethod
    def strip_ids(cls, v: str | None) -> str | None:
        return v.strip().upper() if isinstance(v, str) and v.strip() else None


#: Fields used for accuracy scoring in `mrex.evaluate`.
SCALAR_FIELDS: tuple[str, ...] = (
    "work_order_number",
    "asset_id",
    "maintenance_type",
    "service_date",
    "technician",
    "labor_hours",
    "meter_reading",
    "next_due_date",
    "status",
)
