"""
Shared tf.data input pipeline.

Images are decoded and resized once, cached in RAM as uint8, then shuffled,
augmented and batched from memory each epoch. Images are returned as
float32 in [0, 1]; any model-specific scaling (e.g. MobileNetV2's [-1, 1])
is done inside the model with a Rescaling layer so saved models stay
self-contained.
"""

import pandas as pd
import tensorflow as tf

import config


def _make_decoder(img_size: int):
    """Returns a function that maps (filepath, label) -> (uint8 image, label).

    Kept as uint8 single-channel so the cached dataset stays small
    (~0.5 GB for the train split at 96px vs ~6.4 GB as float32 RGB).
    """

    def load(path, label):
        raw = tf.io.read_file(path)
        # MRL images are grayscale infrared; decode directly to 1 channel
        img = tf.io.decode_image(raw, channels=1, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        img = tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)
        return img, tf.cast(label, tf.float32)

    return load


def _to_float(img, label):
    """Applied AFTER the cache: uint8 -> float32 [0,1]."""
    return tf.cast(img, tf.float32) / 255.0, label


def _to_rgb(img, label):
    # Pretrained ImageNet weights expect 3 channels: replicate the
    # gray channel. No information is added, but shapes now match.
    return tf.image.grayscale_to_rgb(img), label


def _make_augmenter(img_size: int):
    """Train-time augmentation: horizontal flip, ~10% zoom with small
    translations (upscale + random crop) and 10% contrast jitter.

    Implemented as tf.image ops in the pipeline rather than Keras
    augmentation layers in the model: in TF 2.10 those layers fall back to
    a per-image while_loop on GPU and dominate step time.
    """
    big = int(round(img_size * 1.1))

    def augment(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.resize(img, (big, big))
        img = tf.image.random_crop(img, (img_size, img_size, 1))
        img = tf.image.random_contrast(img, 0.9, 1.1)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    return augment


def make_dataset(
    csv_path: str,
    img_size: int,
    channels: int = 1,
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool = False,
    augment: bool = False,
):
    """Build a batched tf.data.Dataset from one of the split CSVs."""
    df = pd.read_csv(csv_path)
    ds = tf.data.Dataset.from_tensor_slices(
        (df["filepath"].values, df["label"].values)
    )
    # Decode once, cache in RAM as compact uint8, THEN shuffle/augment/convert
    # each epoch. Epoch 1 pays the disk cost; later epochs read from memory.
    ds = ds.map(_make_decoder(img_size), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=config.SEED)
    ds = ds.map(_to_float, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_make_augmenter(img_size), num_parallel_calls=tf.data.AUTOTUNE)
    if channels == 3:
        ds = ds.map(_to_rgb, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, df


def class_weights(train_csv: str):
    """
    Weight each class inversely to its frequency so the loss doesn't favour
    the majority class. The MRL classes are roughly balanced, so this is a
    small correction.
    """
    df = pd.read_csv(train_csv)
    n = len(df)
    n_open = int(df["label"].sum())
    n_closed = n - n_open
    # weight = total / (2 * class_count)
    return {0: n / (2.0 * n_closed), 1: n / (2.0 * n_open)}
