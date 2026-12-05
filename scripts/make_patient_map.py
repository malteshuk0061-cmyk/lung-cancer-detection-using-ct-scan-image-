"""Generate a patient_map.csv template for patient-grouped splits.

The IQ-OTH/NCCD dataset has 110 patients (~10 slices each on average) but the
image filenames do NOT encode patient IDs (e.g. "Normal case (1).jpg"). So this
script cannot auto-derive the true patient->image mapping.

What it does:
  1. Scans all images under DATA_DIR.
  2. Writes data/patient_map.csv with columns: filename, patient_id
  3. Assigns a *placeholder* patient_id sequentially within each class
     (P_normal_001, P_normal_002, ...). You must REPLACE these with the real
     patient IDs from your data source before training.

Usage (from the project folder):
    python scripts/make_patient_map.py
    # then edit data/patient_map.csv to insert real patient_id values
    python -m src.train --backbone resnet50 --seed 42
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config

IMAGES_PER_PATIENT = 10  # rough average; override if you know the true count


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    out_path = config.ROOT / "data" / "patient_map.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, folder_name in config.CLASS_FOLDERS.items():
        folder = config.DATA_DIR / folder_name
        if not folder.is_dir():
            print(f"WARNING: missing class folder {folder}")
            continue
        images = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for i, p in enumerate(images):
            patient_idx = i // IMAGES_PER_PATIENT + 1
            rows.append({
                "filename": p.name,
                "patient_id": f"P_{label}_{patient_idx:03d}",  # <-- REPLACE with real ID
            })

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "patient_id"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {out_path}")
    print("NOTE: patient_id values are placeholders. Replace them with real IDs,")
    print("      then re-run training: python -m src.train --backbone resnet50 --seed 42")


if __name__ == "__main__":
    main()
