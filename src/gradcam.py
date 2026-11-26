"""Step 5: Grad-CAM heatmaps, to check what the model looks at."""
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import models


def grad_cam(model, image_batch, class_index):
    """image_batch: preprocessed array (1, H, W, 3). Returns a heatmap in [0, 1], shape (H, W)."""
    backbone = model.get_layer("backbone")
    head_layers = model.layers[model.layers.index(backbone) + 1:]  # pooling, dropout, dense
    with tf.GradientTape() as tape:
        conv_out = backbone(image_batch, training=False)
        tape.watch(conv_out)
        x = conv_out
        for layer in head_layers:
            x = layer(x)
        score = x[:, class_index]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.nn.relu(cam).numpy()
    cam = tf.image.resize(cam[..., None], image_batch.shape[1:3]).numpy()[..., 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def overlay(image_uint8, heatmap, alpha=0.4):
    """Blend a heatmap onto the original image. image_uint8: (H, W, 3) array."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(image_uint8)
    ax.imshow(heatmap, cmap="jet", alpha=alpha)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgba
