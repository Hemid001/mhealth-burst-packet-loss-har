# Robust Human Activity Recognition under Burst Packet Loss with 1D CNNs

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25541639.svg)](https://doi.org/10.5281/zenodo.25541639)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)

**Pattern Recognition course project, Phase II (Proposal & Code Implementation)**
Authors: Hamid Ismayilov, Taylan Kara

Colab Notebook: [Open in Colab](https://colab.research.google.com/github/Hemid001/mhealth-burst-packet-loss-har/blob/main/notebooks/MHEALTH_Burst_Packet_Loss_Project.ipynb)   ·  Zenodo DOI: [10.5281/zenodo.25541639]

---

## 1. Overview
Wearable body-sensor networks send their measurements over wireless links, where packets are often lost **in bursts**. This project studies how burst packet loss affects a **CNN-based Human Activity Recognition (HAR)** system on the **MHEALTH** dataset and compares:

| Model | Idea |
|---|---|
| **Interpolation + CNN** (baseline) | Lost samples are filled by linear interpolation, then a 1D CNN classifies the window |
| **Loss-aware CNN** (proposed) | Lost samples are zero-filled and a binary *packet-availability mask* is added as an extra input channel |
| **Loss-aware CNN + Augmentation** | Same, trained with scaling + jitter augmentation |
| **ResNet18 (Transfer Learning)** | Windows are resized to 112×112 images and fed to an ImageNet-pretrained ResNet18 (fine-tuned) |

The models are evaluated on a held-out subject and with **Leave-One-Subject-Out (LOSO)** cross-validation for burst lengths of 1, 5, 10 and 20 samples at a 10% loss rate.

## 2. Dataset
**MHEALTH**, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/319/mhealth+dataset
10 subjects · 23 sensor channels · 50 Hz · 12 activities. The notebook downloads the dataset automatically. Details are in [`data/README.md`](data/README.md).

## 3. Repository structure
```
mhealth-burst-packet-loss-har/
├── notebooks/
│   └── MHEALTH_Burst_Packet_Loss_Project.ipynb   # full pipeline (all stages)
├── data/
│   └── README.md                                  # dataset description and link
├── outputs/
│   ├── figures/                                   # all generated figures (.png)
│   └── results/                                   # tables, classification reports, LOSO results (.csv/.txt)
├── docs/
│   └── Proposal.pdf                               # project proposal
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## 4. Method (pipeline)
1. **Loading**: read the 10 subject logs and merge them (1,215,745 samples × 23 channels).
2. **Preprocessing**: remove label 0; cut continuous activity segments into **100-sample windows (2 s) with 50% overlap** (6,684 windows of 100 × 23).
3. **Split (subject-wise, no leakage)**: train S1–S8, validation S9, test S10.
4. **Normalization**: per-channel z-score using training statistics only.
5. **Burst packet loss simulation**: 10% of time steps removed in bursts (all channels of a packet lost).
6. **Missing-data handling**: linear interpolation (baseline) or zero-fill + mask channel (loss-aware).
7. **Data augmentation**: random per-channel scaling (σ = 0.1) and Gaussian jitter (σ = 0.05), training batches only.
8. **Models**: 1D CNN (3 conv blocks, BN, global average pooling, dropout 0.3) and ResNet18 transfer learning.
9. **Training**: Adam, cross-entropy, batch 64, 20 epochs (CNN) / 15 epochs (ResNet18), best epoch chosen by validation macro F1.
10. **Evaluation**: accuracy, macro F1, balanced accuracy, macro ROC-AUC, classification reports, confusion matrices, ROC curves, Grad-CAM, error analysis, LOSO mean ± std.

| Setting | Interpolation + CNN | Loss-aware CNN |
|---|---|---|
| 0% loss (clean) | 0.888 ± 0.081 | **0.908 ± 0.068** |
| 10% loss, burst 1 | 0.884 ± 0.082 | **0.895 ± 0.074** |
| 10% loss, burst 5 | 0.863 ± 0.121 | **0.885 ± 0.072** |
| 10% loss, burst 10 | 0.879 ± 0.082 | 0.879 ± 0.056 |
| 10% loss, burst 20 | 0.888 ± 0.083 | **0.897 ± 0.089** |

**Test subject S10 (10% loss, burst 5):** Loss-aware CNN + Aug 0.950 macro F1 (best) · ResNet18 transfer learning 0.935 (11.18 M parameters vs 0.10 M) · Interpolation + CNN 0.925.

**Key findings**
* CNNs stay robust at 10% burst loss (LOSO macro F1 0.86–0.91).
* The loss-aware CNN is equal to or better than interpolation in every setting and more stable across subjects.
* Data augmentation gave the best model (0.950 macro F1); ResNet18 did not beat the compact 1D CNN.
* Differences are smaller than the between-subject variability.

## 6. How to run

### Option A: Kaggle (recommended)
1. Open the Kaggle notebook link above (or upload `notebooks/MHEALTH_Burst_Packet_Loss_Project.ipynb` to Kaggle).
2. **Settings → Accelerator: GPU T4 x1**, **Internet: On** (to download the dataset and pretrained ResNet18 weights).
3. Click **Run All**. Total runtime is about 30–45 min (the LOSO experiment trains 100 models).
4. Download `outputs_all.zip` from the **Output** tab.

### Option B: Local
```bash
git clone https://github.com/[username]/mhealth-burst-packet-loss-har.git
cd mhealth-burst-packet-loss-har
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/MHEALTH_Burst_Packet_Loss_Project.ipynb
```
Run all cells. A CUDA GPU is strongly recommended. To skip the long LOSO experiment, set `RUN_LOSO = False` in the configuration cell (this needs an existing `loso_results.csv`).

### Reproducibility
Fixed random seeds (`SEED = 42`) for NumPy, PyTorch and the packet-loss simulation. Small differences between runs can still come from non-deterministic CUDA kernels.

## 7. Generated figures
| File | Description |
|---|---|
| `activity_distribution_named.png` | Class distribution |
| `burst_packet_loss_visualization.png` | Original vs lost vs interpolated signal |
| `data_augmentation_example.png` | Scaling + jitter augmentation |
| `sensor_window_as_image.png` | Sensor window resized to an image for ResNet18 |
| `accuracy_loss_curves.png` | Train/validation loss and accuracy curves |
| `confusion_matrices.png` | Normalized confusion matrices of all models |
| `roc_curves.png` | Macro one-vs-rest ROC curves |
| `model_comparison_all_models.png` | CNNs vs transfer learning |
| `per_class_f1.png` | Per-class F1 (error analysis) |
| `grad_cam_1d.png` | 1D Grad-CAM explanations |
| `burst_length_vs_macro_f1.png` | Main result: effect of burst length (LOSO) |

## 8. Citation
If you use this code, please cite it via the Zenodo DOI above (see `CITATION.cff`).
Dataset: Banos, O. et al. (2014). *mHealthDroid: a novel framework for agile development of mobile health applications.* IWAAL 2014. MHEALTH dataset, UCI ML Repository, https://doi.org/10.24432/C5TW22

## 9. License
This project is released under the [MIT License](LICENSE).
