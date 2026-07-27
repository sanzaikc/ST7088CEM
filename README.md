# Driver Drowsiness Detection — Project Code

CNN-based eye-state classification (task 1) + embedding clustering (task 2)
+ temporal drowsiness detection over video (task 3), on the MRL Eye Dataset.

## 1. Environment setup (Windows, NVIDIA GPU)

Important: TensorFlow dropped native Windows GPU support after version 2.10,
so we pin TF 2.10 and matching CUDA libraries. Easiest path is conda:

```
conda create -n ann python=3.9 -y
conda activate ann
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 -y
pip install -r requirements.txt
```

Alternatives if this fights you: (a) WSL2 + recent TensorFlow, or
(b) Google Colab (upload the scripts, set DATA_DIR to your Drive path).
Whichever you use, screenshot it — the brief requires evidence of the device.

## 2. Dataset

Download the MRL Eye Dataset from Kaggle:
https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset
Extract it anywhere and set `DATA_DIR` in `config.py` to that folder
(default: C:\datasets\mrl_eye_dataset).

## 3. Run order

```
python check_gpu.py                          # 1. environment evidence
python prepare_data.py                       # 2. subject-wise 70/15/15 split
python train_baseline_cnn.py                 # 3. baseline CNN (~64x64 gray)
python train_mobilenetv2.py                  # 4. transfer learning, 2 phases
python evaluate.py models/baseline_cnn.h5    # 5. test metrics + figures
python evaluate.py models/mobilenetv2.h5
python gradcam.py models/mobilenetv2.h5      # 6. interpretability
python gradcam.py models/baseline_cnn.h5
python cluster_embeddings.py models/mobilenetv2.h5   # 7. task 2: clustering
python webcam_demo.py models/mobilenetv2.h5  # 8. real-time temporal demo
```

All figures/CSVs land in `results/`, models in `models/`. Those folders are
created automatically when any script imports config.py.

## 4. Screenshot checklist (Reproducibility = 10 marks)

Take screenshots at each step, full window including your Windows taskbar /
terminal prompt so the device is visible:

1. `nvidia-smi` output + `check_gpu.py` output in one terminal
2. `prepare_data.py` output (split sizes, subject counts) + class_balance.png
3. Baseline training in progress (epoch logs showing GPU) and final epochs
4. MobileNetV2 phase 1 and phase 2 training logs
5. `evaluate.py` classification report printout for BOTH models
6. Each generated figure open on screen (confusion, ROC, errors, Grad-CAM,
   t-SNE)
7. Webcam demo running: one frame eyes open (green), one eyes closed (red),
   one with the DROWSINESS ALERT text visible
8. Folder view of `models/` and `results/` with timestamps

## 5. Which results feed which report section

- Data prep: class_balance.png, split table, subject-wise rationale
- Experiments: training curves, metrics JSON, confusion matrices, ROC
- Comparison: baseline vs MobileNetV2 table (accuracy/precision/recall/F1/AUC,
  parameter counts, epoch time)
- Interpretability: Grad-CAM grids
- Task 2: t-SNE figure, ARI + silhouette scores
- Task 3 / application: webcam screenshots, PERCLOS + sustained-closure rules
- Discussion: errors grid (why misclassifications happen), subject-wise vs
  random split, limitations (Haar cascade fails when eyes closed, RGB webcam
  vs infrared training data, single-camera angle)

## 6. Troubleshooting

- GPU not found: re-run the conda cudatoolkit/cudnn install inside the env,
  then `python check_gpu.py` again.
- Out of memory during training: set BATCH_SIZE = 64 in config.py.
- "No labelled images found": DATA_DIR in config.py doesn't point at the
  extracted dataset folder.
