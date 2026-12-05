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
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

import config
from src.data import build_manifest, split_manifest, class_weights
from src.model import build_model, unfreeze_top, make_dataset
from src.evaluate import evaluate_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@tf.keras.utils.register_keras_serializable()
class FocalLossFn(tf.keras.losses.Loss):
    """Focal loss for imbalanced classification — focuses on hard examples."""
    def __init__(self, gamma=2.0, alpha=0.25, reduction="sum_over_batch_size", name="focal_loss"):
        super().__init__(reduction=reduction, name=name)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
        pt = tf.exp(-ce)
        return tf.reduce_mean(self.alpha * tf.pow(1 - pt, self.gamma) * ce)

    def get_config(self):
        config = super().get_config()
        config.update({"gamma": self.gamma, "alpha": self.alpha})
        return config


def focal_loss(gamma=2.0, alpha=0.25):
    return FocalLossFn(gamma=gamma, alpha=alpha)


def balance_classes(train_df, seed):
    """Oversample minority classes so each class has equal representation in training."""
    class_counts = train_df["label"].value_counts()
    max_count = int(class_counts.max())
    balanced_dfs = []
    for label in config.CLASS_NAMES:
        label_df = train_df[train_df["label"] == label]
        balanced_dfs.append(label_df.sample(n=max_count, replace=True, random_state=seed))
    balanced = pd.concat(balanced_dfs).sample(frac=1, random_state=seed).reset_index(drop=True)
    return balanced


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

    # Balance training classes by oversampling minority classes (critical for benign)
    train_df = balance_classes(df[df.split == "train"], seed)
    val_df = df[df.split == "val"]

    model, preprocess = build_model(backbone, len(config.CLASS_NAMES), config.IMG_SIZE, config.WEIGHTS)
    train_ds = make_dataset(train_df, preprocess, config.IMG_SIZE,
                            config.BATCH_SIZE, training=True)
    val_ds = make_dataset(val_df, preprocess, config.IMG_SIZE,
                          config.BATCH_SIZE, training=False)
    weights = class_weights(train_df, config.CLASS_NAMES)
    ckpt = config.MODELS_DIR / f"{tag}.keras"
    stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    save = ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True)
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
    )
    callbacks = [stop, save, reduce_lr]

    model.compile(optimizer=tf.keras.optimizers.Adam(config.LR_HEAD),
                  loss=focal_loss(), metrics=["accuracy"])
    hist_head = model.fit(train_ds, validation_data=val_ds, epochs=config.EPOCHS_HEAD,
                          class_weight=weights, callbacks=callbacks, verbose=2)
    history = {k: [float(x) for x in v] for k, v in hist_head.history.items()}

    if finetune:
        unfreeze_top(model, config.UNFREEZE_LAST_N)
        model.compile(optimizer=tf.keras.optimizers.Adam(config.LR_FINE),
                      loss=focal_loss(), metrics=["accuracy"])
        hist_fine = model.fit(train_ds, validation_data=val_ds, epochs=config.EPOCHS_FINE,
                              class_weight=weights, callbacks=callbacks, verbose=2)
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
