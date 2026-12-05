"""Step 6: predict one CT slice. Used by the app and by scripts.

Usage:
    python -m src.predict path/to/slice.jpg --model models/resnet50_seed42.keras
"""
import argparse

import numpy as np
import tensorflow as tf

import config
from src.gradcam import grad_cam
from src.train import FocalLossFn  # custom loss, needed to load trained models


def load_image(path_or_bytes, img_size=config.IMG_SIZE):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = tf.io.decode_image(path_or_bytes, channels=3, expand_animations=False)
    else:
        img = tf.io.decode_image(tf.io.read_file(str(path_or_bytes)), channels=3,
                                 expand_animations=False)
    img = tf.image.resize(img, (img_size, img_size))
    return tf.cast(img, tf.float32).numpy()


def predict(model, preprocess_fn, path_or_bytes, with_heatmap=True):
    raw = load_image(path_or_bytes)
    batch = preprocess_fn(raw[None, ...].copy())
    probs = model.predict(batch, verbose=0)[0]
    top = int(np.argmax(probs))
    result = {
        "label": config.CLASS_NAMES[top],
        "confidence": float(probs[top]),
        "probabilities": {n: float(p) for n, p in zip(config.CLASS_NAMES, probs)},
        "low_confidence": bool(probs[top] < config.LOW_CONFIDENCE),
    }
    if with_heatmap:
        result["heatmap"] = grad_cam(model, batch, top)
        result["image"] = raw.astype(np.uint8)
    return result


if __name__ == "__main__":
    from src.model import BACKBONES
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--model", required=True)
    a = p.parse_args()
    model = tf.keras.models.load_model(a.model, custom_objects={"FocalLossFn": FocalLossFn})
    # the preprocess function depends on the backbone name in the model name
    backbone = next(k for k in BACKBONES if k in a.model)
    _, pre = BACKBONES[backbone]
    out = predict(model, pre, a.image, with_heatmap=False)
    print(out["label"], f"{out['confidence']:.3f}", "LOW CONFIDENCE" if out["low_confidence"] else "")
    print(out["probabilities"])
