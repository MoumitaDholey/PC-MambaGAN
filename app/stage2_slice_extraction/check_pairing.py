"""Per-subject pairing report for an exported slice root.

Reads <SLICE_ROOT>/slice_index_map.json (written by the extraction step),
prints one row per subject and writes pairing_report.csv next to it.
Edit the CONFIG block below, then run:  python check_pairing.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

# ============================== CONFIG ==============================
# Slice output root from the extraction step (the folder holding CT/, PET/
# and slice_index_map.json). The app auto-sets it to <input_root's parent>/out_slice.
SLICE_ROOT = "/path/to/out_slice"
MODALITY_A = "CT"
MODALITY_B = "PET"
# ====================================================================


def natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def safe_id(subject_id: str) -> str:
    # Same sanitisation as core.export_axial_slices (subject_prefix naming)
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in subject_id)


def main() -> None:
    root = Path(SLICE_ROOT).expanduser().resolve()
    mod_a, mod_b = MODALITY_A.upper(), MODALITY_B.upper()
    map_path = root / "slice_index_map.json"
    if not map_path.is_file():
        raise FileNotFoundError(f"slice_index_map.json not found in SLICE_ROOT: {root}")

    data = json.loads(map_path.read_text(encoding="utf-8"))
    series = data["summary"]["series"]

    # (modality, subject) -> list of series entries (more than one = duplicate series)
    table: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in series:
        table[(s["modality"].upper(), safe_id(s["subject_id"]))].append(s)

    subjects = sorted({sid for (_m, sid) in table}, key=natural_key)
    rows = []
    for sid in subjects:
        a, b = table.get((mod_a, sid), []), table.get((mod_b, sid), [])
        row = {"subject": sid, f"{mod_a}_series": len(a), f"{mod_b}_series": len(b)}
        for tag, entries in ((mod_a, a), (mod_b, b)):
            e = entries[0] if entries else None
            row[f"{tag}_slices"] = e["slices_exported"] if e else ""
            row[f"{tag}_size_xyz"] = "x".join(map(str, e["size_xyz"])) if e else ""
            row[f"{tag}_z_spacing"] = round(e["spacing_xyz"][2], 4) if e else ""
            row[f"{tag}_z_origin"] = round(e["origin_xyz"][2], 3) if e else ""
            row[f"{tag}_source"] = e["source_path"] if e else ""

        problems = []
        if not a:
            problems.append(f"missing {mod_a}")
        if not b:
            problems.append(f"missing {mod_b}")
        if len(a) > 1 or len(b) > 1:
            problems.append("multiple series")
        if a and b:
            ea, eb = a[0], b[0]
            if ea["slices_exported"] != eb["slices_exported"]:
                problems.append(f"slice count {ea['slices_exported']} vs {eb['slices_exported']}")
            if tuple(ea["size_xyz"][:2]) != tuple(eb["size_xyz"][:2]):
                problems.append("in-plane size differs")
            if abs(ea["spacing_xyz"][2] - eb["spacing_xyz"][2]) > 1e-3:
                problems.append("z spacing differs")
            if abs(ea["origin_xyz"][2] - eb["origin_xyz"][2]) > 1e-2:
                problems.append(f"z origin differs by {eb['origin_xyz'][2] - ea['origin_xyz'][2]:+.2f} mm")
        row["status"] = "OK" if not problems else "; ".join(problems)
        rows.append(row)

    bad = [r for r in rows if r["status"] != "OK"]
    print(f"{len(subjects)} subjects | {len(rows) - len(bad)} OK | {len(bad)} with problems\n")
    w = max([len(r["subject"]) for r in rows] + [7])
    print(f"{'subject':<{w}}  {mod_a:>6} {mod_b:>6}  status")
    for r in rows:
        print(f"{r['subject']:<{w}}  {str(r[f'{mod_a}_slices']):>6} {str(r[f'{mod_b}_slices']):>6}  {r['status']}")

    out_csv = root / "pairing_report.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nFull report (sizes, spacing, origins, source paths): {out_csv}")


if __name__ == "__main__":
    main()