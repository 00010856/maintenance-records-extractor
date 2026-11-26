"""Generate synthetic scanned work orders + ground-truth JSON in samples/.

Two layouts on purpose:
- "form": labelled fields (Asset ID: ..., Date: ...) - easy for regex.
- "narrative": a technician's free-text note - hard for regex, easy for an LLM.
Each image gets scan artefacts (rotation, blur, noise) so OCR is realistic.

    python scripts/make_samples.py --n 12 --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ASSETS = [
    ("CMP-1042", "Atlas Copco GA30 air compressor"),
    ("FLT-0317", "Toyota 8FBE18 electric forklift"),
    ("HVAC-221", "Daikin rooftop HVAC unit, building B"),
    ("GEN-0088", "Caterpillar C9 standby generator"),
    ("CNV-5530", "Line 3 belt conveyor"),
    ("PMP-0760", "Grundfos CR 32 booster pump"),
]
TECHS = ["Lucie Martin", "Karim Benali", "Sophie Durand", "Thomas Leroy", "Ana Costa"]
TASKS = {
    "preventive": [
        (
            "Replaced oil filter and air filter, checked belt tension.",
            [("4471-22B", "Oil filter", 1), ("2914-930", "Air filter element", 1)],
        ),
        ("Lubricated bearings and replaced drive belt.", [("B-1180", "V-belt SPA 1180", 2)]),
        ("Changed hydraulic fluid and replaced return filter.", [("HF-6021", "Return filter", 1)]),
    ],
    "corrective": [
        (
            "Replaced faulty contactor causing intermittent shutdown.",
            [("LC1D32", "Contactor 32A", 1)],
        ),
        (
            "Repaired coolant leak, replaced hose and clamps.",
            [("HS-2207", "Coolant hose", 1), ("CL-0050", "Hose clamp", 2)],
        ),
        ("Replaced worn mechanical seal on pump shaft.", [("MS-3210", "Mechanical seal", 1)]),
    ],
    "inspection": [
        ("Annual safety inspection, no defects found.", []),
        ("Visual and vibration inspection, bearing noise noted for follow-up.", []),
    ],
}


def _font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    for name in (
        ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"]
        if mono
        else ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_record(rng: random.Random, i: int) -> dict:
    asset_id, asset_desc = rng.choice(ASSETS)
    mtype = rng.choice(list(TASKS))
    task, parts = rng.choice(TASKS[mtype])
    svc = date(2026, 1, 5) + timedelta(days=rng.randint(0, 300))
    nxt = svc + timedelta(days=rng.choice([90, 180, 365])) if mtype != "corrective" else None
    status = rng.choices(["completed", "in_progress", "deferred"], [0.75, 0.15, 0.10])[0]
    return {
        "work_order_number": f"WO-{24000 + i * 37 + rng.randint(0, 30)}",
        "asset_id": asset_id,
        "asset_description": asset_desc,
        "maintenance_type": mtype,
        "service_date": svc.isoformat(),
        "technician": rng.choice(TECHS),
        "task_description": task,
        "parts_replaced": [{"part_number": p, "description": d, "quantity": q} for p, d, q in parts],
        "labor_hours": rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.5]),
        "meter_reading": float(rng.randint(800, 24000)),
        "next_due_date": nxt.isoformat() if nxt else None,
        "status": status,
    }


def render_form(rec: dict) -> list[str]:
    d = date.fromisoformat(rec["service_date"]).strftime("%d/%m/%Y")
    lines = [
        "ACME INDUSTRIAL SERVICES - MAINTENANCE WORK ORDER",
        "",
        f"Work Order No: {rec['work_order_number']}",
        f"Asset ID: {rec['asset_id']}",
        f"Equipment: {rec['asset_description']}",
        f"Type: {rec['maintenance_type'].capitalize()}",
        f"Service Date: {d}",
        f"Meter Reading: {int(rec['meter_reading'])} h",
        "",
        f"Work Performed: {rec['task_description']}",
        "",
        "Parts Replaced:",
    ]
    lines += [f"  P/N {p['part_number']}  {p['description']}  x{p['quantity']}" for p in rec["parts_replaced"]]
    if not rec["parts_replaced"]:
        lines.append("  none")
    lines += [
        "",
        f"Labour Hours: {rec['labor_hours']}",
        f"Status: {rec['status'].replace('_', ' ').title()}",
    ]
    if rec["next_due_date"]:
        nd = date.fromisoformat(rec["next_due_date"]).strftime("%d/%m/%Y")
        lines.append(f"Next Service Due: {nd}")
    lines += ["", f"Technician: {rec['technician']}", "Signature: ____________________"]
    return lines


def render_narrative(rec: dict) -> list[str]:
    svc = date.fromisoformat(rec["service_date"]).strftime("%d %B %Y")
    parts = (
        ", ".join(
            f"{p['quantity']} x {p['description'].lower()} (ref {p['part_number']})" for p in rec["parts_replaced"]
        )
        or "no parts used"
    )
    status = {
        "completed": "Job closed.",
        "in_progress": "Job still open, waiting for parts.",
        "deferred": "Work deferred to next planned stop.",
    }[rec["status"]]
    nxt = ""
    if rec["next_due_date"]:
        nxt = f"Book next visit around {date.fromisoformat(rec['next_due_date']).strftime('%d %B %Y')}."
    return [
        f"Job card {rec['work_order_number']}   -   {svc}",
        "",
        f"Called out to unit {rec['asset_id']} ({rec['asset_description']}).",
        f"{rec['maintenance_type'].capitalize()} visit. {rec['task_description']}",
        f"Used {parts}.",
        f"Hour meter showed {int(rec['meter_reading'])}. Spent {rec['labor_hours']} h on site.",
        f"{status} {nxt}",
        "",
        f"-- {rec['technician']}",
    ]


def to_image(lines: list[str], rng: random.Random, mono: bool) -> Image.Image:
    font = _font(30, mono=mono)
    W, H = 1700, 120 + 48 * len(lines) + 120
    img = Image.new("L", (W, H), 248)
    draw = ImageDraw.Draw(img)
    y = 100
    for line in lines:
        draw.text((110 + rng.randint(-3, 3), y), line, fill=rng.randint(10, 60), font=font)
        y += 48
    # scan artefacts
    img = img.rotate(rng.uniform(-1.6, 1.6), expand=True, fillcolor=248)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    px = img.load()
    for _ in range(int(W * H * 0.002)):
        x, yy = rng.randrange(img.width), rng.randrange(img.height)
        px[x, yy] = rng.randint(0, 120)
    return img.convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("samples"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in range(1, a.n + 1):
        rec = make_record(rng, i)
        layout = "form" if i % 3 else "narrative"
        lines = render_form(rec) if layout == "form" else render_narrative(rec)
        stem = a.out / f"wo_{i:02d}_{layout}"
        to_image(lines, rng, mono=layout == "form").save(stem.with_suffix(".png"))
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"wrote {a.n} samples to {a.out}/")


if __name__ == "__main__":
    main()
