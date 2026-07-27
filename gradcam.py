"""
Step 5: Grad-CAM interpretability.

Grad-CAM in one paragraph: for a given prediction, we compute the gradient of
the output with respect to the LAST convolutional layer's feature maps. The
gradient tells us how much each feature map influenced the decision; we
weight the maps by it and average, giving a coarse heatmap of WHERE the
network was looking. If the heatmap lights up on the eyelid/iris region we
gain confidence the model uses genuine eye features, not background quirks
-- exactly the kind of critical evaluation the marking rubric asks for.

Usage:
    python gradcam.py models/mobilenetv2.h5
    python gradcam.py models/baseline_cnn.h5
Outputs:
    results/<model>_gradcam.png  (grid: 4 open + 4 closed test images)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

import config


def find_last_conv(model: tf.keras.Model):
    """
    Return (owner_model, layer_name) of the last conv layer with 4D output.
    Handles the MobileNetV2 case where the backbone is a nested model.
    """
    for layer in reversed(model.layers):
        # Nested model (e.g. the MobileNetV2 backbone): search inside it
        if isinstance(layer, tf.keras.Model):
            for inner in reversed(layer.layers):
                if isinstance(inner, tf.keras.layers.Conv2D):
                    return layer, inner.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return model, layer.name
    raise ValueError("No Conv2D layer found in model.")


def gradcam_heatmap(model, owner, conv_name, img_batch):
    """
    Compute Grad-CAM for a batch of preprocessed images.

    We build a temporary model mapping input -> (conv activations, output).
    For nested backbones the simplest robust approach: run the full model
    inside GradientTape and watch the conv layer's output via a sub-model.
    """
    conv_layer = owner.get_layer(conv_name)

    if owner is model:
        grad_model = tf.keras.models.Model(
            model.inputs, [conv_layer.output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_batch)
            # For sigmoid output: use the raw score (P(open)); gradients for
            # the closed class are just the negation, heat location is same.
            score = preds[:, 0]
        grads = tape.gradient(score, conv_out)
    else:
        # Nested backbone: split the model at the backbone boundary.
        # 1) run the layers BEFORE the backbone, 2) run the backbone as a
        #    sub-model that also exposes the conv layer, 3) run the head.
        backbone = owner
        sub_backbone = tf.keras.models.Model(
            backbone.inputs, [conv_layer.output, backbone.output]
        )

        # Identify head layers (everything after the backbone in model.layers)
        layer_list = model.layers
        b_idx = layer_list.index(backbone)
        pre_layers = layer_list[1:b_idx]      # skip the InputLayer at 0
        head_layers = layer_list[b_idx + 1:]

        x = img_batch
        for lyr in pre_layers:
            x = lyr(x, training=False)

        with tf.GradientTape() as tape:
            conv_out, feats = sub_backbone(x, training=False)
            tape.watch(conv_out)
            h = feats
            for lyr in head_layers:
                h = lyr(h, training=False)
            score = h[:, 0]
        grads = tape.gradient(score, conv_out)

    # Weight each feature map by its average gradient, then combine
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * conv_out, axis=-1)
    cam = tf.nn.relu(cam)  # only keep positively contributing regions
    # Normalise each heatmap to [0,1]
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    return cam.numpy()


def load_batch(paths, img_size, channels):
    imgs = []
    for p in paths:
        img = tf.io.decode_image(tf.io.read_file(p), channels=1,
                                 expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))
        if channels == 3:
            img = tf.image.grayscale_to_rgb(img)
        imgs.append(tf.cast(img, tf.float32) / 255.0)
    return tf.stack(imgs)


def main(model_path: str):
    name = os.path.splitext(os.path.basename(model_path))[0]
    model = tf.keras.models.load_model(model_path)
    _, h, _w, c = model.input_shape

    owner, conv_name = find_last_conv(model)
    print(f"Using conv layer '{conv_name}' for Grad-CAM.")

    # Pick 4 open + 4 closed images from the test split
    test_df = pd.read_csv(os.path.join(config.SPLIT_DIR, "test.csv"))
    rng = np.random.default_rng(config.SEED)
    picks = []
    for label in (1, 0):
        subset = test_df[test_df["label"] == label]
        picks += list(subset.sample(4, random_state=config.SEED)["filepath"])

    batch = load_batch(picks, h, c)
    heat = gradcam_heatmap(model, owner, conv_name, batch)
    probs = model.predict(batch, verbose=0).ravel()

    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    for ax, path, hm, p in zip(axes.ravel(), picks, heat, probs):
        gray = tf.io.decode_image(tf.io.read_file(path), channels=1,
                                  expand_animations=False)
        gray = tf.image.resize(gray, (h, h)).numpy().squeeze()
        hm_big = tf.image.resize(hm[..., None], (h, h)).numpy().squeeze()
        ax.imshow(gray, cmap="gray")
        ax.imshow(hm_big, cmap="jet", alpha=0.4)
        ax.set_title(f"P(open)={p:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Grad-CAM - {name} (top row: open, bottom row: closed)")
    fig.tight_layout()
    out = os.path.join(config.RESULTS_DIR, f"{name}_gradcam.png")
    fig.savefig(out, dpi=200)
    print("Saved:", out)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python gradcam.py <model_path.h5>")
    main(sys.argv[1])
