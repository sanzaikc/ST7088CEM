"""
Shared data-loading utilities built on tf.data (TensorFlow's input pipeline).

Concept in one line: tf.data streams images from disk in parallel, decodes
and resizes them once, caches the compact uint8 result in RAM, then shuffles
and batches from memory every epoch so the GPU is never left waiting on disk.

All images are returned as float32 in [0, 1]. Any further scaling a model
needs (e.g. MobileNetV2 wants [-1, 1]) is done INSIDE the model with a
Rescaling layer, so a saved model is self-contained.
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
    """Train-time augmentation as plain tf.image ops.

    Deliberately NOT Keras augmentation layers inside the model: in TF 2.10
    those fall back to a per-image while_loop on GPU (no vectorized kernel)
    and dominate step time (~6 s/batch measured). These tf.image ops run in
    parallel on CPU cores inside the tf.data pipeline instead.

    Mirrors the original recipe: horizontal flip, ~10% zoom with small
    translations (upscale + random crop), 10% contrast jitter. Rotation was
    dropped -- it required the non-vectorizable projective transform, and
    random cropping already provides similar geometric variation.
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
    the majority class. With MRL the classes are roughly balanced, so this is
    a small correction -- but it is cheap insurance and easy to justify in
    the report as a deliberate design decision.
    """
    df = pd.read_csv(train_csv)
    n = len(df)
    n_open = int(df["label"].sum())
    n_closed = n - n_open
    # weight = total / (2 * class_count)
    return {0: n / (2.0 * n_closed), 1: n / (2.0 * n_open)}
