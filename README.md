# U-Net Semantic Segmentation: Architecture, Loss & Regularization Ablation

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-blue?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-Oxford--IIIT%20Pet-green?style=flat-square)
![Mixed Precision](https://img.shields.io/badge/Training-CUDA%20AMP-76B900?style=flat-square&logo=nvidia&logoColor=white)

A from-scratch PyTorch implementation of **U-Net** for 3-class pixel-level trimap segmentation (**Pet**, **Background**, **Border**) on the **Oxford-IIIT Pet** dataset (`7,390` images), accompanied by a controlled **4-experiment ablation study** evaluating the impact of skip connections, hybrid loss (`Cross-Entropy + Dice`), Batch Normalization, and bottleneck Dropout.

---

## Key Highlights

- **From-Scratch U-Net (`~31M` params):** Modular `DoubleConv` encoder–decoder implementation with configurable skip connections, `BatchNorm2d`, and bottleneck `Dropout`.
- **Controlled Ablation Study:** Isolated architectural, loss, and regularization choices across 4 experiments under identical splits (`SEED=42`), optimizer (`Adam`, `lr=1e-3`), and schedule (`30` epochs).
- **Strong Generalization Gains:** Combining `CE + Dice` loss with `BatchNorm2d` and bottleneck `Dropout(p=0.3)` improved test **mIoU from `0.7118` to `0.7604` (+4.86 pts)** and **Dice Coefficient from `0.8200` to `0.8551` (+3.51 pts)** over the baseline U-Net.
- **Mixed-Precision Pipeline:** Custom `PetSegmentationDataset`, multi-class `DiceLoss`, and GPU-accelerated training via `torch.amp.autocast('cuda')` and `GradScaler`.

---

## Ablation Study Results

All models were trained for **30 epochs** (`batch_size=16`, `Adam`, `lr=1e-3`, `256×256` RGB inputs) and evaluated on the held-out test set (`1,109` images) using macro-averaged **mIoU** and **Dice Coefficient** across all 3 classes.

| Exp | Configuration | Skip Connections | Loss Function | BatchNorm | Bottleneck Dropout | Trainable Params | Test mIoU | Test Dice |
|:---:|---|:---:|---|:---:|:---:|---:|---:|---:|
| **1** | Baseline U-Net | Yes | Cross-Entropy | No | `0.00` | 31,031,875 | 0.7118 | 0.8200 |
| **2** | No Skip Connections | No | Cross-Entropy | No | `0.00` | 27,898,435 | 0.6732 | 0.7897 |
| **3** | Hybrid Loss | Yes | CE + Dice | No | `0.00` | 31,031,875 | 0.7200 | 0.8257 |
| **4** | **Regularized U-Net (Best)** | **Yes** | **CE + Dice** | **Yes** | **`0.30`** | **31,043,651** | **0.7604** | **0.8551** |

<p align="center">
  <img src="assets/ablation_metrics_comparison.png" alt="mIoU and Dice Coefficient comparison across all 4 experiments" width="82%"/>
</p>

<p align="center">
  <img src="assets/val_loss_comparison.png" alt="Validation loss curves across all 4 experiments" width="82%"/>
</p>

### Key Takeaways

1. **Skip Connections Preserve Spatial Detail (Exp 1 vs. Exp 2):** Removing skip connections drops test mIoU by **3.86 points** (`0.7118 → 0.6732`) and Dice by **3.03 points** (`0.8200 → 0.7897`). Without direct shallow-to-deep feature concatenation, the decoder struggles to reconstruct fine object boundaries from the compressed bottleneck alone.
2. **Hybrid `CE + Dice` Loss Mitigates Class Imbalance (Exp 1 vs. Exp 3):** In Oxford-IIIT Pet trimaps, the `Border` class occupies only a thin outline around each animal. Adding a custom differentiable multi-class `DiceLoss` (`smooth=1e-6`) directly optimizes spatial overlap and lifts mIoU (`0.7118 → 0.7200`) and Dice (`0.8200 → 0.8257`).
3. **BatchNorm + Bottleneck Dropout Curbs Overfitting (Exp 3 vs. Exp 4):** Adding `BatchNorm2d` in every `DoubleConv` block and `Dropout(p=0.3)` strictly at the `1024`-channel bottleneck stabilizes optimization, reduces overfitting (validation loss drops from `0.5801` to `0.5118` at epoch 30, reaching `0.4609` at epoch 20), and achieves the best performance (**`0.7604` mIoU**, **`0.8551` Dice**).

---

## Qualitative Predictions (Best Model — Exp 4)

Sample predictions from **Experiment 4 (`UNet + Skip + CE+Dice + BatchNorm + Dropout`)** on unseen test images:

<p align="center">
  <img src="assets/exp4_predictions.png" alt="Qualitative segmentation predictions from Experiment 4" width="75%"/>
</p>

---

## Model Architecture & Training Setup

- **Architecture (`UNet`):**
  - **Encoder:** 4 `DoubleConv` blocks (`3 → 64 → 128 → 256 → 512`) with `3×3` convolutions (`padding=1`), optional `BatchNorm2d`, `ReLU`, and `2×2` `MaxPool2d` downsampling.
  - **Bottleneck:** `DoubleConv(512 → 1024)` with optional `Dropout(p=0.3)`.
  - **Decoder:** 4 `ConvTranspose2d(kernel_size=2, stride=2)` upsampling stages (`1024 → 512 → 256 → 128 → 64`), optional channel-wise skip concatenation, and `DoubleConv` refinement.
  - **Segmentation Head:** `1×1` `Conv2d(64 → 3)` outputting pixel-wise class logits.
- **Dataset (`Oxford-IIIT Pet`):**
  - `7,390` valid image–trimap pairs split randomly (`SEED=42`) into **Train (`5,173` / 70%)**, **Validation (`1,108` / 15%)**, and **Test (`1,109` / 15%)**.
  - Images resized to `256×256` and normalized with mean `(0.5, 0.5, 0.5)` and std `(0.5, 0.5, 0.5)`; trimap masks resized with nearest-neighbor interpolation and mapped to `{0: Pet, 1: Background, 2: Border}`.

<p align="center">
  <img src="assets/dataset_samples.png" alt="Oxford-IIIT Pet dataset samples with trimaps and overlays" width="80%"/>
</p>

---

## Repository Structure

```text
.
├── assets/                                  # Extracted visualizations for README
│   ├── ablation_metrics_comparison.png
│   ├── dataset_samples.png
│   ├── exp4_predictions.png
│   └── val_loss_comparison.png
├── unet_segmentation_ablation.ipynb           # Complete PyTorch implementation & 4-experiment ablation notebook
├── UNet-Semantic-Segmentation-Ablation.pdf  # Full technical report with methodology, curves & analysis
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Prerequisites
- Python 3.9+
- PyTorch with CUDA support (`torch`, `torchvision`) — note that the notebook uses `torch.amp.autocast('cuda')` and `GradScaler('cuda')`, so a CUDA GPU (e.g., Google Colab T4 or local NVIDIA GPU) is recommended.
- `numpy`, `pillow`, `matplotlib`

```bash
pip install torch torchvision numpy pillow matplotlib
```

### 2. Run the Notebook
Open `unet_segmentation_ablation.ipynb` in Jupyter or Google Colab and run cells sequentially:
1. Downloads and extracts the Oxford-IIIT Pet `images.tar.gz` and `annotations.tar.gz` archives.
2. Builds `PetSegmentationDataset` and `DataLoader` splits (`70% / 15% / 15%`).
3. Trains and evaluates **Experiments 1–4** on the test set and generates comparison plots.

---

## Full Technical Report

For detailed loss curves, per-experiment qualitative comparisons, and architectural discussion, see [UNet-Semantic-Segmentation-Ablation.pdf](UNet-Semantic-Segmentation-Ablation.pdf).
