"""
Step 4: Evaluate a trained model on the held-out TEST split.

Produces everything the report's experimental section needs:
- accuracy, precision, recall, F1 (per class + macro)
- confusion matrix figure
- ROC curve + AUC
- a grid of misclassified images (gold for the discussion section: WHY does
  the model fail? glasses? reflections? half-open eyes?)

For drowsiness detection the metric that matters most is RECALL on the
CLOSED class: a missed closed eye (false "open") means a sleeping driver
gets no alarm. Say this explicitly in the report -- interpreting metrics in
the context of the application is what the discussion marks reward.

Usage:
    python evaluate.py models/baseline_cnn.h5
    python evaluate.py models/mobilenetv2.h5
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

import config
import utils_data


def main(model_path: str):
    name = os.path.splitext(os.path.basename(model_path))[0]
    model = tf.keras.models.load_model(model_path)

    # Infer input size/channels from the model itself -> no mismatch possible
    _, h, _w, c = model.input_shape
    print(f"Model {name}: input {h}x{h}x{c}")

    test_ds, test_df = utils_data.make_dataset(
        os.path.join(config.SPLIT_DIR, "test.csv"), img_size=h, channels=c
    )

    # Predicted probability of "open" for every test image
    probs = model.predict(test_ds, verbose=1).ravel()
    preds = (probs >= 0.5).astype(int)
    y = test_df["label"].values

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    report = classification_report(
        y, preds, target_names=config.CLASS_NAMES, digits=4, output_dict=True
    )
    print(classification_report(y, preds, target_names=config.CLASS_NAMES, digits=4))
    auc = roc_auc_score(y, probs)
    print(f"ROC AUC: {auc:.4f}")

    with open(os.path.join(config.RESULTS_DIR, f"{name}_metrics.json"), "w") as f:
        json.dump({"auc": auc, **report}, f, indent=2)

    # ------------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------------
    cm = confusion_matrix(y, preds)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(config.CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(config.CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix - {name}")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, f"{name}_confusion.png"), dpi=200)

    # ------------------------------------------------------------------
    # ROC curve
    # ------------------------------------------------------------------
    fpr, tpr, _ = roc_curve(y, probs)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC - {name}"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, f"{name}_roc.png"), dpi=200)

    # ------------------------------------------------------------------
    # Misclassified examples (error analysis)
    # ------------------------------------------------------------------
    wrong = np.where(preds != y)[0]
    print(f"Misclassified: {len(wrong)} / {len(y)} ({len(wrong)/len(y):.2%})")
    show = wrong[:16]
    if len(show):
        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        for ax_, idx in zip(axes.ravel(), show):
            img = tf.io.decode_image(
                tf.io.read_file(test_df.iloc[idx]["filepath"]), channels=1
            ).numpy().squeeze()
            ax_.imshow(img, cmap="gray")
            ax_.set_title(
                f"true {config.CLASS_NAMES[y[idx]]} / "
                f"pred {config.CLASS_NAMES[preds[idx]]}\np={probs[idx]:.2f}",
                fontsize=7,
            )
            ax_.axis("off")
        for ax_ in axes.ravel()[len(show):]:
            ax_.axis("off")
        fig.suptitle(f"Misclassified test images - {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(config.RESULTS_DIR, f"{name}_errors.png"), dpi=200)

    print("All figures saved to", config.RESULTS_DIR)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python evaluate.py <model_path.h5>")
    main(sys.argv[1])
