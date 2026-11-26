"""Command line interface: `mrex extract`, `mrex eval`, `mrex ocr`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from mrex import evaluate, export
from mrex.ingest import IMAGE_SUFFIXES
from mrex.llm import make_client
from mrex.pipeline import Pipeline

app = typer.Typer(add_completion=False, help="OCR + LLM extraction of maintenance work orders.")
SUPPORTED = IMAGE_SUFFIXES | {".pdf", ".txt"}


def _collect(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in inputs:
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED)
        else:
            files.append(p)
    return files


def _pipeline(provider: str | None, model: str | None, cache: Path | None) -> Pipeline:
    return Pipeline(llm=make_client(provider, model), cache_dir=cache)


@app.command()
def extract(
    inputs: list[Path] = typer.Argument(..., help="Files or folders (PDF, PNG, JPG, TIFF, TXT)."),
    out: Path = typer.Option(Path("records.csv"), "--out", "-o", help=".csv, .jsonl or .db"),
    provider: str = typer.Option(None, help="rule-based | openai | ollama | anthropic"),
    model: str = typer.Option(None, help="Model name for the provider."),
    cache: Path = typer.Option(Path(".mrex_cache"), help="Cache dir (keyed by file hash)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Extract structured records from scanned work orders."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    files = _collect(inputs)
    if not files:
        raise typer.BadParameter("No supported files found.")
    pipe = _pipeline(provider, model, cache)
    results = []
    with typer.progressbar(files, label=f"Extracting with {pipe.llm.name}") as bar:
        for f in bar:
            results.append(pipe.run(f))
    export.export(results, out)
    review = sum(r.needs_review for r in results)
    typer.echo(f"{len(results)} documents -> {out}  ({review} flagged for review)")


@app.command("eval")
def eval_cmd(
    folder: Path = typer.Argument(Path("samples"), help="Folder with samples + ground-truth JSON."),
    provider: str = typer.Option(None),
    model: str = typer.Option(None),
):
    """Score extraction accuracy against ground-truth JSON files."""
    files = [f for f in _collect([folder]) if f.with_suffix(".json").exists()]
    pipe = _pipeline(provider, model, None)
    s = evaluate.score(pipe.run_many(files))
    typer.echo(f"Model: {pipe.llm.name}   documents: {len(files)}")
    for k, v in s.field_accuracy.items():
        typer.echo(f"  {k:<20} {v:6.1%}")
    typer.echo(f"  {'parts (F1)':<20} {s.parts_f1:6.1%}")
    typer.echo(f"  {'OVERALL fields':<20} {s.overall:6.1%}")


@app.command()
def ocr(path: Path):
    """Print the raw OCR text of one document (debugging)."""
    pipe = Pipeline()
    from mrex.ingest import load

    text, conf = pipe.read_text(load(path))
    typer.echo(text)
    typer.echo(json.dumps({"mean_confidence": conf}), err=True)


if __name__ == "__main__":
    app()
