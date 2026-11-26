"""Tests for the data and split code. They use small generated images, so they run
without the real dataset and without TensorFlow.

Run from the project folder:  pytest -q
"""
import warnings
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.data import build_manifest, split_manifest, class_weights

CLASS_FOLDERS = {"normal": "Normal cases", "benign": "Bengin cases", "malignant": "Malignant cases"}
CLASS_NAMES = ["normal", "benign", "malignant"]


@pytest.fixture
def fake_dataset(tmp_path):
    """3 classes, 3 slices per patient (10 normal, 5 benign, 8 malignant patients)."""
    counts = {"normal": 30, "benign": 15, "malignant": 24}
    patient_rows = []
    for label in CLASS_NAMES:
        folder = tmp_path / CLASS_FOLDERS[label]
        folder.mkdir()
        n_patients = counts[label] // 3
        for i in range(counts[label]):
            name = f"{label.capitalize()} case ({i + 1}).jpg"
            Image.new("RGB", (32, 32), (i * 10 % 255, 0, 0)).save(folder / name)
            patient_rows.append({"filename": name, "patient_id": f"{label}_P{i // 3 % n_patients}"})
    return tmp_path, pd.DataFrame(patient_rows)


def test_manifest_finds_all_images_and_labels(fake_dataset):
    root, _ = fake_dataset
    df = build_manifest(root, CLASS_FOLDERS, CLASS_NAMES)
    assert len(df) == 69
    assert df.label.value_counts().to_dict() == {"normal": 30, "benign": 15, "malignant": 24}


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path, CLASS_FOLDERS, CLASS_NAMES)


def test_patient_map_attaches_ids(fake_dataset, tmp_path):
    root, pm = fake_dataset
    pm_path = tmp_path / "patient_map.csv"
    pm.to_csv(pm_path, index=False)
    df = build_manifest(root, CLASS_FOLDERS, CLASS_NAMES, pm_path)
    assert df.patient_id.notna().all()


def test_patient_map_missing_file_raises(fake_dataset, tmp_path):
    root, pm = fake_dataset
    pm.iloc[1:].to_csv(tmp_path / "pm.csv", index=False)
    with pytest.raises(ValueError):
        build_manifest(root, CLASS_FOLDERS, CLASS_NAMES, tmp_path / "pm.csv")


def test_grouped_split_has_no_patient_overlap(fake_dataset, tmp_path):
    root, pm = fake_dataset
    pm.to_csv(tmp_path / "pm.csv", index=False)
    df = build_manifest(root, CLASS_FOLDERS, CLASS_NAMES, tmp_path / "pm.csv")
    out = split_manifest(df, seed=42, val_fraction=0.15, test_fraction=0.2)
    assert out.attrs["split_mode"] == "patient_grouped"
    sets = {s: set(out[out.split == s].patient_id) for s in ["train", "val", "test"]}
    assert not (sets["train"] & sets["test"])
    assert not (sets["train"] & sets["val"])
    assert not (sets["val"] & sets["test"])


def test_every_split_is_non_empty_and_covers_all_images(fake_dataset):
    root, _ = fake_dataset
    df = build_manifest(root, CLASS_FOLDERS, CLASS_NAMES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = split_manifest(df, seed=7, val_fraction=0.15, test_fraction=0.2)
    assert set(out.split.unique()) == {"train", "val", "test"}
    assert len(out) == len(df)


def test_slice_split_warns_without_patient_ids(fake_dataset):
    root, _ = fake_dataset
    df = build_manifest(root, CLASS_FOLDERS, CLASS_NAMES)
    with pytest.warns(UserWarning, match="No patient IDs"):
        out = split_manifest(df, seed=1, val_fraction=0.15, test_fraction=0.2)
    assert out.attrs["split_mode"] == "slice_level"


def test_class_weights_favour_small_class(fake_dataset):
    root, _ = fake_dataset
    df = build_manifest(root, CLASS_FOLDERS, CLASS_NAMES)
    w = class_weights(df, CLASS_NAMES)
    assert w[1] > w[0]  # benign (15) is smaller than normal (30), so it gets a bigger weight
