# Driver Drowsiness Detection

CNN-based eye-state classification, embedding clustering, and real-time
temporal drowsiness detection on the MRL Eye Dataset.

Two models are compared on a subject-wise split (no person appears in more
than one of train/val/test): a compact CNN trained from scratch and a
fine-tuned MobileNetV2. A webcam demo combines per-frame classification
with PERCLOS and sustained-closure rules to raise a drowsiness alert.

## Environment setup (Windows, NVIDIA GPU)

TensorFlow dropped native Windows GPU support after version 2.10, so this
project pins TF 2.10 with matching CUDA libraries:

```
conda create -n ann python=3.9 -y
conda activate ann
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 -y
pip install -r requirements.txt
```

Alternatives: WSL2 with a recent TensorFlow, or Google Colab (upload the
scripts and point DATA_DIR at your Drive path).

## Dataset

Download the MRL Eye Dataset from Kaggle:
https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset

Extract it anywhere and set `DATA_DIR` in `config.py` to that folder.

## Run order

```
python check_gpu.py                          # verify GPU is visible to TF
python prepare_data.py                       # subject-wise 70/15/15 split
python train_baseline_cnn.py                 # baseline CNN (64x64 gray)
python train_mobilenetv2.py                  # transfer learning, 2 phases
python evaluate.py models/baseline_cnn.h5    # test metrics + figures
python evaluate.py models/mobilenetv2.h5
python gradcam.py models/mobilenetv2.h5      # interpretability
python gradcam.py models/baseline_cnn.h5
python cluster_embeddings.py models/mobilenetv2.h5   # unsupervised task
python webcam_demo.py models/mobilenetv2.h5  # real-time demo (q to quit)
```

Figures and metrics land in `results/`, trained models in `models/`.
Both folders are created automatically. All scripts use a fixed seed (42).

## Results (test set, 11 unseen subjects, 12,927 images)

| Metric        | Baseline CNN | MobileNetV2 |
|---------------|--------------|-------------|
| Accuracy      | 95.85%       | 95.21%      |
| Macro F1      | 0.957        | 0.950       |
| ROC-AUC       | 0.9921       | 0.9903      |
| Parameters    | 93,697       | 2,259,265   |

## Troubleshooting

- GPU not found: re-run the conda cudatoolkit/cudnn install inside the
  env, then `python check_gpu.py` again.
- Out of memory during training: set BATCH_SIZE = 64 in config.py.
- "No labelled images found": DATA_DIR in config.py doesn't point at the
  extracted dataset folder.
