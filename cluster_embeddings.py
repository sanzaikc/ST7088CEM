"""
Step 6 (TASK 2): Unsupervised clustering of learned CNN embeddings.

Why this exists: the assignment brief requires MORE THAN ONE task type. Task
1 is supervised classification; this script is an UNSUPERVISED task. We take
the trained network, chop off the final classification layer, and use the
penultimate-layer activations as an "embedding" (a compact numeric summary
of each image). Then:

- K-Means (k=2) clusters the embeddings WITHOUT using labels.
- Adjusted Rand Index (ARI) measures agreement between the discovered
  clusters and the true open/closed labels (1.0 = identical grouping,
  0.0 = random). Silhouette score measures cluster compactness.
- t-SNE projects the high-dimensional embeddings to 2D for a figure.

If clusters align with labels, the network has learned a genuinely
class-separating representation -- a nice deep result for the report.

Usage:
    python cluster_embeddings.py models/mobilenetv2.h5
Outputs:
    results/<model>_tsne.png, printed ARI + silhouette scores
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score

import config
import utils_data

N_SAMPLES = 3000  # t-SNE is O(n^2)-ish; 3000 points is plenty for a figure


def main(model_path: str):
    name = os.path.splitext(os.path.basename(model_path))[0]
    model = tf.keras.models.load_model(model_path)
    _, h, _w, c = model.input_shape

    # Embedding model: everything up to (and including) the GAP layer,
    # i.e. the penultimate representation before the sigmoid unit.
    gap = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            gap = layer
    if gap is None:
        raise SystemExit("No GlobalAveragePooling2D layer found.")
    embed_model = tf.keras.models.Model(model.inputs, gap.output)
    print(f"Embedding dim: {embed_model.output_shape[-1]}")

    # ------------------------------------------------------------------
    # Compute embeddings for a subsample of the test split
    # ------------------------------------------------------------------
    test_ds, test_df = utils_data.make_dataset(
        os.path.join(config.SPLIT_DIR, "test.csv"), img_size=h, channels=c
    )
    emb = embed_model.predict(test_ds, verbose=1)
    y = test_df["label"].values

    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(emb), size=min(N_SAMPLES, len(emb)), replace=False)
    emb_s, y_s = emb[idx], y[idx]

    # ------------------------------------------------------------------
    # K-Means clustering (unsupervised: labels NOT used)
    # ------------------------------------------------------------------
    km = KMeans(n_clusters=2, random_state=config.SEED, n_init=10)
    clusters = km.fit_predict(emb_s)

    ari = adjusted_rand_score(y_s, clusters)
    sil = silhouette_score(emb_s, clusters)
    print(f"Adjusted Rand Index (vs true labels): {ari:.4f}")
    print(f"Silhouette score                    : {sil:.4f}")

    # ------------------------------------------------------------------
    # t-SNE 2D projection, coloured two ways
    # ------------------------------------------------------------------
    print("Running t-SNE (may take a minute)...")
    emb_2d = TSNE(
        n_components=2, random_state=config.SEED, init="pca", perplexity=30
    ).fit_transform(emb_s)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, colour, title in (
        (axes[0], y_s, "coloured by TRUE label (0 closed, 1 open)"),
        (axes[1], clusters, f"coloured by K-MEANS cluster (ARI={ari:.3f})"),
    ):
        sc = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=colour, cmap="coolwarm",
                        s=4, alpha=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"t-SNE of {name} embeddings ({len(idx)} test images)")
    fig.tight_layout()
    out = os.path.join(config.RESULTS_DIR, f"{name}_tsne.png")
    fig.savefig(out, dpi=200)
    print("Saved:", out)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python cluster_embeddings.py <model_path.h5>")
    main(sys.argv[1])
