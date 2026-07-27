"""
Step 2: Train a baseline CNN from scratch (64x64 grayscale input).

CNN in one paragraph: a convolutional layer slides small learnable filters
over the image; early filters learn edges/curves, deeper ones combine them
into shapes like "eyelid closed". Pooling shrinks the image so deeper layers
see a wider context. At the end we squash everything to a single sigmoid
output: the probability the eye is OPEN (label 1).

Design choices you can defend in the report:
- BatchNormalization after each conv: normalises activations, which
  stabilises and speeds up training.
- GlobalAveragePooling instead of Flatten: averages each feature map to one
  number -> far fewer parameters than Flatten+Dense, so less overfitting.
- Dropout: randomly disables neurons during training so the network cannot
  rely on any single feature (regularisation).
- Data augmentation (flip/zoom-crop/contrast) is applied in the tf.data
  input pipeline, training split only. It simulates camera variation and
  reduces overfitting. (Implemented as tf.image ops rather than Keras
  augmentation layers, which serialise per-image on GPU in TF 2.10.)

Usage:
    python train_baseline_cnn.py
Outputs:
    models/baseline_cnn.h5
    results/baseline_history.csv, results/baseline_curves.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models

import config
import utils_data

tf.keras.utils.set_random_seed(config.SEED)

IMG = config.BASELINE_IMG_SIZE


def build_model():
    inputs = layers.Input(shape=(IMG, IMG, 1))

    # NOTE: augmentation lives in the tf.data pipeline (utils_data), not in
    # the model -- Keras augmentation layers hit a per-image while_loop
    # fallback on GPU in TF 2.10 and were the training bottleneck.

    # Block 1: 32 filters
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Block 2: 64 filters
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Block 3: 128 filters
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Head: GAP -> dropout -> single sigmoid unit = P(open)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="baseline_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def plot_history(csv_path: str, out_png: str, title: str):
    h = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["epoch"], h["loss"], label="train")
    axes[0].plot(h["epoch"], h["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].plot(h["epoch"], h["accuracy"], label="train")
    axes[1].plot(h["epoch"], h["val_accuracy"], label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)


def main():
    train_ds, _ = utils_data.make_dataset(
        os.path.join(config.SPLIT_DIR, "train.csv"),
        IMG,
        channels=1,
        shuffle=True,
        augment=True,
    )
    val_ds, _ = utils_data.make_dataset(
        os.path.join(config.SPLIT_DIR, "val.csv"), IMG, channels=1
    )
    weights = utils_data.class_weights(os.path.join(config.SPLIT_DIR, "train.csv"))
    print("Class weights:", weights)

    model = build_model()
    model.summary()

    model_path = os.path.join(config.MODEL_DIR, "baseline_cnn.h5")
    hist_csv = os.path.join(config.RESULTS_DIR, "baseline_history.csv")

    callbacks = [
        # Stop when val loss hasn't improved for 5 epochs; keep best weights
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, monitor="val_loss"
        ),
        # Halve the learning rate when val loss plateaus
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=2, factor=0.5, monitor="val_loss", verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, save_best_only=True, monitor="val_loss"
        ),
        tf.keras.callbacks.CSVLogger(hist_csv),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        class_weight=weights,
        callbacks=callbacks,
    )

    plot_history(
        hist_csv,
        os.path.join(config.RESULTS_DIR, "baseline_curves.png"),
        "Baseline CNN training",
    )
    print("Saved model ->", model_path)


if __name__ == "__main__":
    main()
