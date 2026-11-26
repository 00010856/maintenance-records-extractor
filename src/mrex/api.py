"""Minimal REST API: `uvicorn mrex.api:app --reload` then POST a file to /extract."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from mrex.ingest import IMAGE_SUFFIXES
from mrex.llm import make_client
from mrex.pipeline import Pipeline

app = FastAPI(title="Maintenance Records Extractor", version="0.1.0")
pipeline = Pipeline(llm=make_client())


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": pipeline.llm.name}


@app.post("/extract")
async def extract(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_SUFFIXES | {".pdf", ".txt"}:
        raise HTTPException(415, f"Unsupported file type '{suffix}'")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        result = pipeline.run(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    data = result.to_dict()
    data["source"] = file.filename
    return data
