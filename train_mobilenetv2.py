"""
Step 3: Transfer learning with MobileNetV2 (96x96 RGB input).

Transfer learning in one paragraph: MobileNetV2 was pre-trained on ImageNet
(1.3M photos), so its convolutional layers already detect generic visual
features (edges, textures, shapes). We reuse those layers as a fixed feature
extractor and train only a small new classification "head" for eye state
(phase 1). Then we unfreeze the top of the backbone and continue with a tiny
learning rate so the pretrained features adapt slightly to infrared eye
images without being destroyed (phase 2, "fine-tuning").

Modifications to the stock architecture (report these under the
"algorithm modifications" marking criterion):
1. Custom head: GlobalAveragePooling -> Dropout(0.3) -> Dense(1, sigmoid),
   replacing the 1000-class ImageNet head.
2. Input adapted to grayscale infrared images replicated to 3 channels, and
   a Rescaling layer mapping [0,1] -> [-1,1] as MobileNetV2 expects.
3. Two-phase training schedule with partial unfreezing (FINE_TUNE_AT) --
   try 100 vs 130 as a small ablation to show the impact of unfreezing depth.
4. Class weighting in the loss.

Usage:
    python train_mobilenetv2.py
Outputs:
    models/mobilenetv2.h5
    results/mobilenet_history.csv, results/mobilenet_curves.png
"""

import os

import tensorflow as tf
from tensorflow.keras import layers, models

import config
import utils_data
from train_baseline_cnn import plot_history  # reuse the plotting helper

tf.keras.utils.set_random_seed(config.SEED)

IMG = config.MOBILENET_IMG_SIZE
FINE_TUNE_AT = 100        # unfreeze backbone layers from this index onward
PHASE1_EPOCHS = 8
PHASE2_EPOCHS = 15


def build_model():
    inputs = layers.Input(shape=(IMG, IMG, 3))

    # Augmentation happens in the tf.data pipeline (see utils_data) -- Keras
    # augmentation layers serialise per-image on GPU in TF 2.10.

    # Our pipeline delivers [0,1]; MobileNetV2 was trained on [-1,1]
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False  # phase 1: frozen feature extractor
    x = base(x, training=False)  # keep BatchNorm in inference mode

    # Custom classification head (modification #1)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="mobilenetv2_eye")
    return model, base


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )


def main():
    train_ds, _ = utils_data.make_dataset(
        os.path.join(config.SPLIT_DIR, "train.csv"),
        IMG,
        channels=3,
        shuffle=True,
        augment=True,
    )
    val_ds, _ = utils_data.make_dataset(
        os.path.join(config.SPLIT_DIR, "val.csv"), IMG, channels=3
    )
    weights = utils_data.class_weights(os.path.join(config.SPLIT_DIR, "train.csv"))

    model, base = build_model()
    model_path = os.path.join(config.MODEL_DIR, "mobilenetv2.h5")
    hist_csv = os.path.join(config.RESULTS_DIR, "mobilenet_history.csv")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=4, restore_best_weights=True, monitor="val_loss"
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, save_best_only=True, monitor="val_loss"
        ),
        tf.keras.callbacks.CSVLogger(hist_csv, append=True),
    ]

    # ---------------- Phase 1: train the new head only ----------------
    print("\n=== Phase 1: frozen backbone, training head ===")
    compile_model(model, lr=1e-3)
    model.summary()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        class_weight=weights,
        callbacks=callbacks,
    )

    # ---------------- Phase 2: fine-tune top of the backbone ----------------
    print(f"\n=== Phase 2: fine-tuning from layer {FINE_TUNE_AT}/{len(base.layers)} ===")
    base.trainable = True
    for layer in base.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    # MUCH smaller learning rate: big steps would wreck pretrained weights
    compile_model(model, lr=1e-5)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS + PHASE2_EPOCHS,
        initial_epoch=PHASE1_EPOCHS,
        class_weight=weights,
        callbacks=callbacks,
    )

    plot_history(
        hist_csv,
        os.path.join(config.RESULTS_DIR, "mobilenet_curves.png"),
        f"MobileNetV2 transfer learning (fine-tune at layer {FINE_TUNE_AT})",
    )
    print("Saved model ->", model_path)


if __name__ == "__main__":
    main()
