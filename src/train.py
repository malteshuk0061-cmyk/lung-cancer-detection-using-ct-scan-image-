"""Step 3: train one model with one seed, then evaluate it on the test split.

Usage (from the project folder):
    python -m src.train --backbone resnet50 --seed 42
    python -m src.train --backbone resnet50 --seed 42 --no-finetune   # head only, faster
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

import config
from src.data import build_manifest, split_manifest, class_weights
from src.model import build_model, unfreeze_top, make_dataset
from src.evaluate import evaluate_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def run(backbone, seed, finetune=True):
    set_seed(seed)
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"{backbone}_seed{seed}"

    manifest = build_manifest(config.DATA_DIR, config.CLASS_FOLDERS, config.CLASS_NAMES,
                              config.PATIENT_MAP)
    df = split_manifest(manifest, seed, config.VAL_FRACTION, config.TEST_FRACTION)
    split_mode = df.attrs["split_mode"]
    df.to_csv(config.RESULTS_DIR / f"splits_{tag}.csv", index=False)

    model, preprocess = build_model(backbone, len(config.CLASS_NAMES), config.IMG_SIZE, config.WEIGHTS)
    train_ds = make_dataset(df[df.split == "train"], preprocess, config.IMG_SIZE,
                            config.BATCH_SIZE, training=True)
    val_ds = make_dataset(df[df.split == "val"], preprocess, config.IMG_SIZE,
                          config.BATCH_SIZE, training=False)
    weights = class_weights(df[df.split == "train"], config.CLASS_NAMES)
    ckpt = config.MODELS_DIR / f"{tag}.keras"
    stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    save = ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True)

    model.compile(optimizer=tf.keras.optimizers.Adam(config.LR_HEAD),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    hist_head = model.fit(train_ds, validation_data=val_ds, epochs=config.EPOCHS_HEAD,
                          class_weight=weights, callbacks=[stop, save], verbose=2)
    history = {k: [float(x) for x in v] for k, v in hist_head.history.items()}

    if finetune:
        unfreeze_top(model, config.UNFREEZE_LAST_N)
        model.compile(optimizer=tf.keras.optimizers.Adam(config.LR_FINE),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        hist_fine = model.fit(train_ds, validation_data=val_ds, epochs=config.EPOCHS_FINE,
                              class_weight=weights, callbacks=[stop, save], verbose=2)
        for k, v in hist_fine.history.items():
            history.setdefault(k, []).extend(float(x) for x in v)

    # restore the best checkpoint before testing
    model = tf.keras.models.load_model(ckpt)
    (config.RESULTS_DIR / f"history_{tag}.json").write_text(json.dumps(history, indent=2))

    metrics = evaluate_model(model, df[df.split == "test"], preprocess, tag, split_mode)
    print(json.dumps({"tag": tag, "split_mode": split_mode, **metrics}, indent=2))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default=config.BACKBONE,
                   choices=["resnet50", "efficientnetb0", "densenet121"])
    p.add_argument("--seed", type=int, default=config.SEEDS[0])
    p.add_argument("--no-finetune", action="store_true")
    a = p.parse_args()
    run(a.backbone, a.seed, finetune=not a.no_finetune)
