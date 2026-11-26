"""Maintenance Records Extractor: OCR + LLM pipeline for maintenance work orders."""

from mrex.models import MaintenanceRecord, PartReplaced
from mrex.pipeline import ExtractionResult, Pipeline

__all__ = ["ExtractionResult", "MaintenanceRecord", "PartReplaced", "Pipeline"]
__version__ = "0.1.0"
