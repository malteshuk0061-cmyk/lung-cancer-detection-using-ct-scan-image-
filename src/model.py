"""Step 2: transfer-learning model and tf.data input pipeline."""
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import DenseNet121, EfficientNetB0, ResNet50
from tensorflow.keras.applications import densenet, efficientnet, resnet

BACKBONES = {
    "resnet50": (ResNet50, resnet.preprocess_input),
    "efficientnetb0": (EfficientNetB0, efficientnet.preprocess_input),
    "densenet121": (DenseNet121, densenet.preprocess_input),
}


def build_model(name, num_classes=3, img_size=224, weights="imagenet"):
    """Return (model, preprocess_fn). The backbone is a nested model named 'backbone'
    so Grad-CAM can read its last feature map."""
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone {name}. Choose from {list(BACKBONES)}")
    base_cls, preprocess = BACKBONES[name]
    backbone = base_cls(include_top=False, weights=None if weights == "none" else weights,
                        input_shape=(img_size, img_size, 3), pooling=None, name="backbone")
    backbone.trainable = False

    inputs = layers.Input((img_size, img_size, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    model = models.Model(inputs, outputs, name=f"{name}_ct")
    return model, preprocess


def unfreeze_top(model, n_layers):
    """Make the last n backbone layers trainable for fine-tuning.
    BatchNorm layers stay frozen so small batches don't corrupt their statistics."""
    backbone = model.get_layer("backbone")
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return model


def make_dataset(df, preprocess_fn, img_size, batch_size, training):
    """Turn a manifest (path, label) into batches of (image, one-hot label)."""
    class_index = {"normal": 0, "benign": 1, "malignant": 2}
    paths = df["path"].values
    labels = df["label"].map(class_index).values

    def load(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        img = tf.cast(img, tf.float32)
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.rot90(img, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
            img = tf.image.random_brightness(img, max_delta=30.0)
            img = tf.image.random_contrast(img, 0.8, 1.2)
            # Random zoom/crop then resize back for scale invariance
            img = tf.image.random_crop(img, size=[int(img_size * 0.9), int(img_size * 0.9), 3])
            img = tf.image.resize(img, (img_size, img_size))
            img = tf.clip_by_value(img, 0.0, 255.0)
        img = preprocess_fn(img)
        return img, tf.one_hot(label, 3)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
