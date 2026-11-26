"""Step 1: find the images, attach labels and patient IDs, and make honest splits.

Pure Python (pandas + scikit-learn). No TensorFlow needed here.
"""
from pathlib import Path
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def build_manifest(data_dir, class_folders, class_names, patient_map=None):
    """Return one row per image: path, filename, label, patient_id.

    patient_map: optional CSV path with columns filename,patient_id.
    Raises if a class folder is missing or the patient map misses a file.
    """
    rows = []
    data_dir = Path(data_dir)
    for label in class_names:
        folder = data_dir / class_folders[label]
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"path": str(p), "filename": p.name, "label": label})
    if not rows:
        raise ValueError(f"No images found under {data_dir}")
    df = pd.DataFrame(rows)

    if patient_map and Path(patient_map).exists():
        pm = pd.read_csv(patient_map, dtype=str)
        df = df.merge(pm[["filename", "patient_id"]], on="filename", how="left")
        missing = df["patient_id"].isna().sum()
        if missing:
            raise ValueError(f"{missing} images have no patient_id in {patient_map}")
    else:
        df["patient_id"] = None
    return df.reset_index(drop=True)


def split_manifest(df, seed, val_fraction=0.15, test_fraction=0.15):
    """Add a 'split' column (train / val / test) and a 'split_mode' attribute.

    Grouped by patient when every row has a patient_id; otherwise stratified
    per slice and a warning is raised, because slices of one patient may then
    fall in different splits.
    """
    df = df.copy()
    labels = df["label"].values
    grouped = df["patient_id"].notna().all()

    if grouped:
        groups = df["patient_id"].values
        test_idx, rest_idx = _group_split(df.index.values, labels, groups, test_fraction, seed)
        rest = df.loc[rest_idx]
        val_rel, train_rel = _group_split(
            rest.index.values, rest["label"].values, rest["patient_id"].values,
            val_fraction / (1 - test_fraction), seed,
        )
        df["split"] = "train"
        df.loc[test_idx, "split"] = "test"
        df.loc[val_rel, "split"] = "val"
        mode = "patient_grouped"
    else:
        warnings.warn(
            "No patient IDs: split is per slice. Patients may appear in both train and test. "
            "Report results as slice-level.",
            stacklevel=2,
        )
        train_val, test = train_test_split(
            df.index.values, test_size=test_fraction, stratify=labels, random_state=seed)
        sub = df.loc[train_val]
        train, val = train_test_split(
            sub.index.values, test_size=val_fraction / (1 - test_fraction),
            stratify=sub["label"].values, random_state=seed)
        df["split"] = "train"
        df.loc[test, "split"] = "test"
        df.loc[val, "split"] = "val"
        mode = "slice_level"

    df.attrs["split_mode"] = mode
    return df


def _group_split(indices, labels, groups, fraction, seed):
    """Return (held_out_indices, remaining_indices) with no group in both."""
    n_splits = max(2, round(1 / fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    held_pos, rest_pos = next(sgkf.split(indices, labels, groups))
    return indices[held_pos], indices[rest_pos]


def class_weights(df_train, class_names):
    """Inverse-frequency weights so the small benign class counts more in the loss."""
    counts = df_train["label"].value_counts()
    total = len(df_train)
    k = len(class_names)
    return {i: total / (k * counts[name]) for i, name in enumerate(class_names)}
