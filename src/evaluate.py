"""Step 4: honest metrics on the held-out test split.

Reports per-class precision, recall and F1, the confusion matrix, and macro ROC-AUC.
Accuracy is reported only alongside these, never on its own.
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
import tensorflow as tf

import config
from src.model import make_dataset


def evaluate_model(model, test_df, preprocess_fn, tag, split_mode):
    names = config.CLASS_NAMES
    ds = make_dataset(test_df, preprocess_fn, config.IMG_SIZE, config.BATCH_SIZE, training=False)
    probs = model.predict(ds, verbose=0)
    y_true = test_df["label"].map({n: i for i, n in enumerate(names)}).values
    y_pred = probs.argmax(axis=1)

    report = classification_report(y_true, y_pred, target_names=names, output_dict=True,
                                   zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    y_bin = label_binarize(y_true, classes=range(len(names)))
    auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))

    # per-slice predictions for error analysis
    out = test_df[["filename", "label", "patient_id"]].copy()
    out["pred"] = [names[i] for i in y_pred]
    out["confidence"] = probs.max(axis=1)
    for i, n in enumerate(names):
        out[f"p_{n}"] = probs[:, i]
    out.to_csv(config.RESULTS_DIR / f"predictions_{tag}.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=30)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / f"confusion_{tag}.png", dpi=150)
    plt.close(fig)

    metrics = {
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "macro_roc_auc": round(auc, 4),
        "per_class": {n: {k: round(float(report[n][k]), 4) for k in ("precision", "recall", "f1-score")}
                      for n in names},
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(test_df)),
        "split_mode": split_mode,
    }
    (config.RESULTS_DIR / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def summarise(results_dir=config.RESULTS_DIR):
    """Average the metric files across seeds. Writes results/summary.csv."""
    rows = []
    for f in sorted(results_dir.glob("metrics_*.json")):
        m = json.loads(f.read_text())
        tag = f.stem.replace("metrics_", "")
        rows.append({
            "run": tag,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_roc_auc": m["macro_roc_auc"],
            "malignant_recall": m["per_class"]["malignant"]["recall"],
            "benign_recall": m["per_class"]["benign"]["recall"],
            "split_mode": m["split_mode"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(results_dir / "summary.csv", index=False)
    print(df.to_string(index=False))
    print("\nmean (sd):")
    for col in ["accuracy", "macro_f1", "macro_roc_auc", "malignant_recall", "benign_recall"]:
        print(f"  {col}: {df[col].mean():.3f} ({df[col].std(ddof=1) if len(df) > 1 else 0:.3f})")
    return df


if __name__ == "__main__":
    summarise()
