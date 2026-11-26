# Maintenance Records Extractor: OCR + LLM Pipeline

[![CI](https://github.com/00010856/maintenance-records-extractor/actions/workflows/ci.yml/badge.svg)](https://github.com/00010856/maintenance-records-extractor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Maintenance teams still run on paper: scanned job cards, faxed work orders, phone photos of a
technician's notes. This project turns those documents into **validated, structured records**
(work order, asset, date, parts, labour hours, next due date...) that you can query in SQL or
load into a CMMS.

```
scan / photo / PDF  ──►  OCR (Tesseract)  ──►  LLM extraction  ──►  validation  ──►  CSV · JSONL · SQLite
                          + preprocessing       (JSON Schema)        + 1 repair         + "needs review" flag
```

## Why OCR **and** an LLM?

OCR alone gives you text, not data. Regex on OCR text works only for one fixed form layout and
breaks on the first typo (`Asset IO:` instead of `Asset ID:`, `2626` instead of `2026`). An LLM
reads the text the way a person would, so the same pipeline handles labelled forms *and*
free-text technician notes. The LLM is never trusted blindly:

- its answer must parse against a **Pydantic schema** (sent to the model as JSON Schema);
- **business rules** run on top (service date not in the future, next due date after service
  date, at least one identifier...);
- validation errors are **sent back to the model once** to repair its answer;
- anything with errors, warnings or OCR confidence below 60% is flagged `needs_review`.

## Features

| Stage | What it does |
|---|---|
| Ingest | PNG/JPG/TIFF, PDF and TXT. Digital PDFs use their text layer; scanned pages are rasterised (`pdftoppm`) and OCR'd. Files are hashed (SHA-256) for caching and de-duplication. |
| OCR | Grayscale, upscaling, median denoise, autocontrast and binarisation, then Tesseract LSTM. Returns line-ordered text and mean word confidence. |
| Extraction | Provider-agnostic: OpenAI-compatible (OpenAI, Mistral, Groq, **local Ollama**), Anthropic, or an offline **regex baseline**. Temperature 0, JSON mode, versioned prompts. |
| Validation | Schema + business rules, one self-repair round, review flag. |
| Export | CSV (one row per record), JSONL (full audit trail incl. OCR text, model, prompt version), SQLite (`records` + `parts` tables). |
| Evaluation | Field-level accuracy and parts F1 against hand-labelled ground truth. |
| Interfaces | `mrex` CLI and a FastAPI `/extract` endpoint. |

## Quick start

```bash
# system dependency
sudo apt-get install tesseract-ocr poppler-utils     # macOS: brew install tesseract poppler

git clone https://github.com/00010856/maintenance-records-extractor.git
cd maintenance-records-extractor
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,dev]"

# offline, no API key needed
mrex extract samples/ -o records.csv
mrex eval samples/

# with an LLM
export MREX_PROVIDER=openai OPENAI_API_KEY=sk-...        # or:
export MREX_PROVIDER=ollama MREX_MODEL=qwen2.5:7b        # fully local, nothing leaves the machine
export MREX_PROVIDER=anthropic ANTHROPIC_API_KEY=...
mrex extract samples/ -o records.db
mrex eval samples/
```

REST API:

```bash
uvicorn mrex.api:app --reload
curl -F "file=@samples/wo_03_narrative.png" localhost:8000/extract
```

Docker:

```bash
docker build -t mrex .
docker run --rm -v "$PWD/samples:/data" mrex extract /data -o /data/records.csv
```

## Example

Input: `samples/wo_03_narrative.png`, a free-text job card after a noisy scan.

OCR output (93% mean confidence):

```
Job card WO-24112 - 17 January 2026
Called out to unit PMP-0760 (Grundfos CR 32 booster pump).
Inspection visit. Visual and vibration inspection, bearing noise noted for follow-up.
Used no parts used.
Hour meter showed 1126. Spent 2.5 h on site.
Job closed. Book next visit around 17 January 2027.
-- Thomas Leroy
```

Target record (`samples/wo_03_narrative.json`):

```json
{
  "work_order_number": "WO-24112",
  "asset_id": "PMP-0760",
  "asset_description": "Grundfos CR 32 booster pump",
  "maintenance_type": "inspection",
  "service_date": "2026-01-17",
  "technician": "Thomas Leroy",
  "parts_replaced": [],
  "labor_hours": 2.5,
  "meter_reading": 1126.0,
  "next_due_date": "2027-01-17",
  "status": "completed"
}
```

The regex baseline extracts nothing from this document. An LLM gets the whole record.

## Evaluation

`samples/` holds 12 synthetic work orders (8 labelled forms, 4 free-text notes) rendered with
scan artefacts: rotation, blur and speckle noise. Regenerate or enlarge the set with
`python scripts/make_samples.py --n 50`.

Measured with `mrex eval samples/` on an Apple M4 Pro (Tesseract 5.5.4). The LLM runs fully
locally through Ollama; nothing leaves the machine.

| Field | Rule-based baseline | Qwen2.5-7B (local, Ollama) |
|---|---|---|
| work_order_number | 58.3% | 91.7% |
| asset_id | 58.3% | 91.7% |
| maintenance_type | 66.7% | **100%** |
| service_date | 58.3% | **100%** |
| technician | 66.7% | **100%** |
| labor_hours | 58.3% | 91.7% |
| meter_reading | 66.7% | **100%** |
| next_due_date | 75.0% | **100%** |
| status | 66.7% | **100%** |
| parts (F1) | 60.0% | 76.9% |
| **overall fields** | **63.9%** | **97.2%** |

- The baseline fails on every free-text note and on OCR typos in field labels (`Asset IO:`).
  The LLM handles both layouts with the same prompt.
- Results were identical across two runs (temperature 0), at about 10 s per document on a
  laptop GPU.
- Parts are the weakest field: OCR misreads part numbers (`B-1188` for `B-1180`), and the model
  correctly refuses to guess them. That is the next target (see roadmap).

Reproduce:

```bash
mrex eval samples                                   # baseline
export MREX_PROVIDER=ollama MREX_MODEL=qwen2.5:7b
mrex eval samples                                   # local LLM
```

## Project layout

```
src/mrex/
  ingest.py     file loading, PDF text layer vs scan detection, hashing
  ocr.py        image preprocessing + Tesseract engine (OcrEngine protocol)
  prompts.py    versioned system / user / repair prompts
  llm.py        OpenAI-compatible, Anthropic and rule-based clients
  models.py     Pydantic schema of a maintenance record
  validate.py   business rules -> errors (repair) and warnings (review)
  pipeline.py   orchestration, repair loop, cache
  export.py     CSV / JSONL / SQLite writers
  evaluate.py   field accuracy + parts F1
  cli.py        `mrex extract | eval | ocr`
  api.py        FastAPI service
scripts/make_samples.py   synthetic dataset generator
tests/                    pytest suite (scripted LLM + fake OCR, plus one real-OCR test)
```

## Design choices

- **OCR and LLM behind small protocols** (`OcrEngine`, `LLMClient`): tests inject fakes, and
  swapping Tesseract for Azure Document Intelligence or Textract is a single class.
- **Plain HTTP instead of vendor SDKs**: one dependency (`httpx`) covers every provider.
- **Schema first**: the Pydantic model is the single source of truth for the prompt, the
  parser, the CSV columns and the SQL table.
- **Auditability**: each JSONL line keeps the OCR text, model name, prompt version, number of
  attempts and every warning, so any extracted value can be traced back.
- **Privacy**: with `MREX_PROVIDER=ollama` the whole pipeline runs on-premise.

## Roadmap

- [ ] Layout-aware OCR (bounding boxes) and part-number checks against a catalogue to lift parts F1
- [ ] Vision-LLM mode that sends the page image directly, compared with OCR + text LLM
- [ ] Per-field confidence scores and a small review UI
- [ ] Batch concurrency and cost/latency tracking per provider

## License

MIT © Jeeyun (MJ) Song
