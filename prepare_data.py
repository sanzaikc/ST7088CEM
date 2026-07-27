"""
Step 1: Prepare the MRL Eye Dataset with a SUBJECT-WISE 70/15/15 split.

Why subject-wise? The dataset contains ~84k images from 37 people. If we
split randomly by image, photos of the SAME person land in both train and
test, so the model can partly "recognise the person" instead of learning
eye state -- inflating test accuracy. Assigning whole subjects to one split
each is the methodologically correct choice, and a strong talking point for
the report's data-preparation and discussion sections.

MRL filename format (official): sNNNN_imageID_gender_glasses_eyestate_
reflections_lighting_sensor.png, where field 5 (index 4) is the eye state:
0 = closed, 1 = open. The Kaggle re-upload sometimes uses open/close folder
names instead, so we fall back to the parent folder name for the label.

Usage:
    python prepare_data.py
Outputs:
    splits/train.csv, splits/val.csv, splits/test.csv
    results/class_balance.png
"""

import os
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config


def parse_image(path: str):
    """Return (subject_id, label) for one image, or None if undeterminable."""
    fname = os.path.splitext(os.path.basename(path))[0]
    parts = fname.split("_")

    subject, label = None, None

    # Preferred: parse the official MRL filename fields
    if len(parts) >= 8 and parts[0].startswith("s"):
        subject = parts[0]
        if parts[4] in ("0", "1"):
            label = int(parts[4])  # 0 = closed, 1 = open

    # Fallback label: parent folder name (Kaggle version uses open/close dirs)
    if label is None:
        folder = os.path.basename(os.path.dirname(path)).lower()
        if "open" in folder:
            label = 1
        elif "clos" in folder:  # matches "close", "closed"
            label = 0

    # Fallback subject: if we can't identify the person, group such files
    # under a pseudo-subject so the split logic still works.
    if subject is None:
        subject = "unknown"

    if label is None:
        return None
    return subject, label


def main():
    rng = random.Random(config.SEED)

    # ------------------------------------------------------------------
    # 1. Walk the dataset directory and collect (path, subject, label)
    # ------------------------------------------------------------------
    rows = []
    skipped = 0
    for root, _dirs, files in os.walk(config.DATA_DIR):
        for f in files:
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            path = os.path.join(root, f)
            parsed = parse_image(path)
            if parsed is None:
                skipped += 1
                continue
            subject, label = parsed
            rows.append({"filepath": path, "subject": subject, "label": label})

    if not rows:
        raise SystemExit(
            f"No labelled images found under {config.DATA_DIR}. "
            "Check DATA_DIR in config.py."
        )

    df = pd.DataFrame(rows)
    print(f"Found {len(df)} labelled images ({skipped} skipped).")
    print(df["label"].value_counts().rename({0: "closed", 1: "open"}))
    print(f"Subjects: {df['subject'].nunique()}")

    # ------------------------------------------------------------------
    # 2. Subject-wise split: greedily assign whole subjects to splits so
    #    image counts approximate 70/15/15.
    # ------------------------------------------------------------------
    counts = df.groupby("subject").size().to_dict()
    subjects = list(counts)
    rng.shuffle(subjects)

    total = len(df)
    targets = {
        "train": config.TRAIN_FRAC * total,
        "val": config.VAL_FRAC * total,
        "test": config.TEST_FRAC * total,
    }
    assigned = defaultdict(int)
    subj_split = {}

    # Assign largest subjects first: greedy bin-packing gives ratios closest
    # to the targets when a few subjects contribute many images.
    for s in sorted(subjects, key=lambda s: -counts[s]):
        # Pick the split with the largest remaining deficit
        split = max(targets, key=lambda k: targets[k] - assigned[k])
        subj_split[s] = split
        assigned[split] += counts[s]

    df["split"] = df["subject"].map(subj_split)

    # Sanity check: no subject may appear in two splits
    leak = df.groupby("subject")["split"].nunique()
    assert (leak == 1).all(), "Subject leakage across splits detected!"

    print("\nSplit sizes:")
    for k in ("train", "val", "test"):
        part = df[df["split"] == k]
        print(
            f"  {k:5s}: {len(part):6d} images "
            f"({len(part)/total:.1%}), {part['subject'].nunique()} subjects"
        )

    # ------------------------------------------------------------------
    # 3. Write one CSV per split
    # ------------------------------------------------------------------
    for k in ("train", "val", "test"):
        out = os.path.join(config.SPLIT_DIR, f"{k}.csv")
        df[df["split"] == k][["filepath", "subject", "label"]].to_csv(
            out, index=False
        )
        print("Wrote", out)

    # ------------------------------------------------------------------
    # 4. Class-balance figure for the report
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    table = (
        df.groupby(["split", "label"]).size().unstack(fill_value=0)
        .rename(columns={0: "closed", 1: "open"})
        .loc[["train", "val", "test"]]
    )
    table.plot(kind="bar", ax=ax, color=["#d62728", "#2ca02c"])
    ax.set_title("Class balance per split (subject-wise)")
    ax.set_ylabel("images")
    fig.tight_layout()
    out_fig = os.path.join(config.RESULTS_DIR, "class_balance.png")
    fig.savefig(out_fig, dpi=200)
    print("Saved figure:", out_fig)


if __name__ == "__main__":
    main()
