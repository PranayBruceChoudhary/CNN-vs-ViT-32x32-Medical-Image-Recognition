# How CNNs and Vision Transformers (ViTs) Solve Image Recognition on 32×32 Medical Cell Images

> **An end-to-end visual explanation, mathematical proof, and empirical benchmark comparing Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) on 32×32 biomedical cell & tissue microscopy images (`BloodMNIST` & `PathMNIST`).**

---

## Project Overview

How do deep learning architectures actually "see" a tiny `32×32` medical microscopy image and identify what kind of cell or tissue it contains?

This repository answers that question in **two complementary parts**:

1. **Part I — Step-by-Step Visual & Mathematical Proofs (`BloodMNIST`, 8 Blood Cell Classes):**
   - Breaks down **how CNNs and Vision Transformers work in general**, and then traces **how each architecture solves image recognition on a single `32×32` medical cell image** — from raw pixel grids all the way to calibrated class probabilities.
   - Every intermediate tensor, dot product, feature map, attention head, and attention rollout is computed explicitly, verified against PyTorch, and visualized in dedicated panels.

<p align="center">
  <img src="images/cnn_end_to_end_journey.png" alt="CNN End-to-End Journey and 91.20% Test Verification" width="90%" />
</p>
<p align="center">
  <em><strong>End-to-End CNN Proof (BloodMNIST):</strong> Traces a <code>32×32</code> eosinophil from raw pixels through 4 convolutional kernels, deeper feature hierarchies, and Grad-CAM to a 78.4% confident prediction, achieving <strong>91.20% test accuracy</strong> across 3,421 held-out blood cells. <a href="#1-inside-a-convolutional-neural-network-cnn">More details below.</a></em>
</p>

<p align="center">
  <img src="images/vit_end_to_end_journey.png" alt="ViT End-to-End Journey and 95.03% Test Verification" width="90%" />
</p>
<p align="center">
  <em><strong>End-to-End Vision Transformer Proof (BloodMNIST):</strong> Traces a <code>32×32</code> neutrophil through <code>4×4</code> patchification (64 patches), learned positional embeddings, Multi-Head Self-Attention, and 4-block Attention Rollout to a 96.6% confident prediction, achieving <strong>95.03% test accuracy</strong> across 3,421 held-out blood cells. <a href="#2-inside-a-vision-transformer-vit">More details below.</a></em>
</p>

2. **Part II — CS184A (AI in Medicine & Biology) Custom CNN vs. ViT Benchmark (`PathMNIST`, 9 Colorectal Tissue Classes):**
   - Includes our Google Colab research notebook (`CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb`) where we **custom-designed both a CNN (`CustomCNN`) and a Vision Transformer (`LightweightViT`)** for `32×32` medical histology images from **PathMNIST** (MedMNIST).
   - Systematically evaluates how both architectures perform under different **activation functions (`ReLU` vs. `Sigmoid`)**, **optimizers (`Adam` vs. `SGD with Momentum`)**, and **training data fractions (`10%`, `50%`, `100%`)**, measuring accuracy, Macro-F1, convergence speed, and **first-layer / last-layer gradient norm ratios** to expose vanishing gradients directly.

<p align="center">
  <img src="images/cs184a_val_acc_and_gradients.png" alt="CS184A Validation Accuracy and First/Last Layer Gradient Ratio Curves" width="95%" />
</p>
<p align="center">
  <em><strong>CS184A PathMNIST Benchmark (ReLU vs. Sigmoid &amp; Adam vs. SGDM):</strong> Compares validation accuracy and log-scale first/last layer gradient ratios across 20 epochs, visually proving how Sigmoid triggers severe vanishing gradients in plain CNNs (collapsing SGDM to 14.3%) while ViT's residual connections and Pre-LayerNorm preserve gradient flow (83.0%–84.7%). <a href="#part-ii--cs184a-ai-in-medicine--biology-custom-cnn-vs-vit-benchmark-on-pathmnist">More details below.</a></em>
</p>

---

## Repository Contents

| File | Description |
|---|---|
| [`cnn_four_kernels_step_by_step.ipynb`](cnn_four_kernels_step_by_step.ipynb) | Step-by-step CNN proof on a `32×32` `BloodMNIST` eosinophil (`test[4]`): zero-padding, 4 explicit `3×3` kernels (Sobel-X, Sobel-Y, Laplacian, Gaussian), manual `conv2d` vs. PyTorch verification, ReLU, MaxPool, deeper layers, and held-out test verification (**91.20%** test accuracy). |
| [`medmnist_32x32_cnn_walkthrough.ipynb`](medmnist_32x32_cnn_walkthrough.ipynb) | Complete 32×32 residual CNN architecture walkthrough on `BloodMNIST`: stem layer, residual blocks (`32×32 → 16×16 → 8×8 → 4×4`), Grad-CAM evidence maps, and Global Average Pooling. |
| [`vit_32x32_step_by_step.ipynb`](vit_32x32_step_by_step.ipynb) | Step-by-step Vision Transformer proof on a `32×32` `BloodMNIST` neutrophil (`test[11]`): `4×4` patchification (`64` patches), linear embedding, `[CLS]` + learnable positional embeddings, Pre-LayerNorm, `Q/K/V`, 4-head Self-Attention, GELU MLP, Attention Rollout, and held-out test verification (**95.03%** test accuracy). |
| [`vit_pipeline_diagram.png`](vit_pipeline_diagram.png) | Visual architecture diagram of the complete `32×32` Vision Transformer pipeline. |
| [`CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb`](CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb) | **AI in Medicine & Biology (CS184A)** Google Colab notebook: custom `CustomCNN` and `LightweightViT` trained on `32×32` `PathMNIST` under `ReLU` vs. `Sigmoid` and `Adam` vs. `SGDM`, with EDA, gradient norm tracking, and evaluation scripts. |
| [`images/`](images/) | Exported visual proof panels from the step-by-step notebooks and experimental result charts from the CS184A benchmark. |

---

## Part I — How CNNs and ViTs Work & Solve 32×32 Cell Recognition

### 1. Inside a Convolutional Neural Network (CNN)

A CNN exploits **spatial locality** and **weight sharing** by sliding small `3×3` filters across the `32×32` pixel grid, progressively building a hierarchy from low-level edges to whole-cell morphology:

$$\text{Input } (32{\times}32) \xrightarrow{\text{Zero-Pad } (P=1)} 34{\times}34 \xrightarrow{\text{4 Kernels (Multiply \& Sum)}} 4{\times}32{\times}32 \xrightarrow{\text{ReLU}} 4{\times}32{\times}32 \xrightarrow{2{\times}2\text{ MaxPool}} 4{\times}16{\times}16 \xrightarrow{\text{Layers 2–4 + GAP}} 8\text{ Cell Classes}$$

In [`cnn_four_kernels_step_by_step.ipynb`](cnn_four_kernels_step_by_step.ipynb), we trace `BloodMNIST` `test[4]` (**eosinophil**) through every exact calculation:

1. **Exact `3×3` Patch Dot Product:** Manual `conv2d` matches `torch.nn.functional.conv2d` to within `1.2e-07`–`8.3e-07`.
2. **4 Distinct Feature Maps Stacked into `[4 × 32 × 32] → [4 × 16 × 16]`:**

| Kernel | Feature Extracted | Raw Range | ReLU % Active | Max Diff vs. PyTorch |
|---|---|---:|---:|---:|
| **K1: Sobel-X** | Vertical cell edges | `[-3.311, +3.297]` | `57.1%` | `2.38e-07` |
| **K2: Sobel-Y** | Horizontal cell edges | `[-3.292, +3.309]` | `51.9%` | `2.38e-07` |
| **K3: Laplacian** | Blobs & sharp granules | `[-1.246, +4.141]` | `56.6%` | `8.34e-07` |
| **K4: Gaussian Smooth** | Low-pass coarse structure | `[+0.172, +0.829]` | `100.0%` | `1.19e-07` |

3. **Deeper Layers & Held-Out Verification (`3,421` Cells):** Stacking Layers 2–5 (`72,976` trainable parameters) on top of the frozen 4-kernel Layer 1 achieves **91.20% held-out test accuracy** on `BloodMNIST` and correctly classifies `test[4]` as **`eosinophil` (78.44% confidence)**.

<p align="center">
  <img src="images/cnn_patch_dot_product.png" alt="CNN 3x3 Patch Dot Product Step by Step" width="90%" />
</p>
<p align="center">
  <img src="images/cnn_four_kernels_stacked.png" alt="CNN Four Kernels Stacked Feature Tensor" width="90%" />
</p>

---

### 2. Inside a Vision Transformer (ViT)

Instead of sliding local filters, a Vision Transformer treats an image as a **sequence of patch tokens** and lets every patch communicate globally with every other patch from Layer 1 via **Multi-Head Self-Attention**:

$$\text{Image } (32{\times}32{\times}3) \xrightarrow{\text{Patchify } 4{\times}4} [64, 48] \xrightarrow{\text{Linear Embed}} [64, 64] \xrightarrow{+\text{[CLS]} + \text{PosEmbed}} [65, 64] \xrightarrow{4\times\text{ Transformer Blocks}} [65, 64] \xrightarrow{\text{LN + [CLS] + Linear}} 8\text{ Cell Classes}$$

In [`vit_32x32_step_by_step.ipynb`](vit_32x32_step_by_step.ipynb), we trace `BloodMNIST` `test[11]` (**neutrophil**) through every stage of our `MiniViT` (`141,896` trainable parameters):

1. **Patchification (`[3, 32, 32] → [64, 48]`):** Slicing into `8×8 = 64` non-overlapping `4×4×3` patches reduces pairwise attention from $1024^2 = 1{,}048{,}576$ pixel pairs to $64^2 = 4{,}096$ patch pairs (**256× computational savings**).
2. **Linear Patch Embedding (`[64, 48] → [64, 64]`):** Verified `Conv2d(kernel=4, stride=4)` equals manual `Flatten @ W^T + b` with **`0.00e+00`** max difference.
3. **`[CLS]` Token, Learnable 2D Positional Embeddings, Pre-LayerNorm, `Q/K/V`, 4-Head Self-Attention & Attention Rollout:** Each head specializes in different visual cues (nuclear lobes, cell boundaries, background contrast), and Attention Rollout across all 4 blocks focuses sharply on the multi-lobed neutrophil nucleus.
4. **Held-Out Verification (`3,421` Cells):** Achieves **95.03% held-out test accuracy** on `BloodMNIST` and correctly classifies `test[11]` as **`neutrophil` (96.58% confidence)**.

<p align="center">
  <img src="vit_pipeline_diagram.png" alt="Vision Transformer 32x32 Pipeline Diagram" width="90%" />
</p>
<p align="center">
  <img src="images/vit_patchify_64_patches.png" alt="ViT 4x4 Patchification into 64 Patches" width="90%" />
</p>
<p align="center">
  <img src="images/vit_multihead_attention.png" alt="ViT 4-Head Multi-Head Self-Attention" width="90%" />
</p>
<p align="center">
  <img src="images/vit_attention_rollout.png" alt="ViT 4-Block Attention Rollout" width="90%" />
</p>

---

### 3. Side-by-Side Comparison: CNN vs. ViT on 32×32 `BloodMNIST`

| Design Dimension | Custom CNN (`cnn_four_kernels_step_by_step.ipynb`) | Vision Transformer (`vit_32x32_step_by_step.ipynb`) |
|---|---|---|
| **How it reads `32×32`** | Slides `3×3` local filters across all `1,024` pixels | Slices image into `64` non-overlapping `4×4` patches |
| **Built-in spatial bias** | Strong: **locality + weight sharing** built in | Minimal: **2D geometry must be learned** via `pos_embed` |
| **Receptive field** | Grows gradually (`3×3 → 16×16 → 8×8 → 4×4`) | **Global from Block 1** (every patch attends to all 64) |
| **Information mixing** | Local spatial convolution + `2×2` Max Pooling | Scaled Dot-Product Multi-Head Self-Attention + GELU MLP |
| **Spatial-to-Label Summary** | **Global Average Pooling** (`4×4×64 → 64`) | **`[CLS]` Summary Token** (`65×64 → 64`) |
| **Explainability Map** | **Grad-CAM** / per-layer feature maps | **Multi-Head Attention & Attention Rollout** |
| **Trainable Parameters** | `72,976` (Layers 2–5 on frozen 4-kernel L1) | `141,896` (4-block MiniViT) |
| **Held-Out Test Accuracy (`3,421` cells)** | **91.20%** (`eosinophil`: 78.44% conf.) | **95.03%** (`neutrophil`: 96.58% conf.) |

---

## Part II — CS184A (AI in Medicine & Biology): Custom CNN vs. ViT Benchmark on `PathMNIST`

In [`CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb`](CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb), our team (**Celine** — Sections 1–4, 7–9: data, evaluation, plots; **Inha** — Section 5: CNN + activations & gradient norms; **Pranay** — Section 6: ViT + optimizers) investigated:

> *On 32×32 medical histology images (`PathMNIST`), how do a custom CNN and a custom Vision Transformer compare across dataset scales (`10%`, `50%`, `100%`), and how strongly do activation functions (`ReLU` vs. `Sigmoid`) and optimizers (`SGD + Momentum` vs. `Adam`) affect vanishing gradients and convergence?*

### Dataset & Experimental Setup
- **Dataset:** `PathMNIST` (9 colorectal pathology tissue classes: *adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated stroma, colorectal adenocarcinoma epithelium*).
  - **Splits:** `89,996` train / `10,004` validation / `7,180` test images (class imbalance ratio: `1.63`).
  - **Preprocessing:** Resized from `28×28×3` → **`32×32×3`** (divides cleanly into `4×4` ViT patches), normalized using training-set channel statistics (`mean=[0.741, 0.533, 0.706]`, `std=[0.124, 0.177, 0.124]`) with nested stratified subsampling (`10%`, `50%`, `100%`).
- **Custom Models:**
  - **`CustomCNN`:** 4 convolutional stages (`3 → 32 → 64 → 128 → 256`, `3×3` conv + configurable `ReLU`/`Sigmoid` + `2×2` MaxPool) + MLP classifier (`1024 → 128 → 9`), Xavier-uniform initialized.
  - **`LightweightViT`:** `4×4` patch embedding (`64` patches, `embed_dim=128`), `[CLS]` token + learnable positional embeddings, 4 Pre-Norm Transformer encoder blocks (`4` heads, `mlp_ratio=2.0`, configurable `ReLU`/`Sigmoid` MLP activation), **`546,057` parameters**.
- **Training Configuration:** `20` epochs, batch size `128`, convergence target `90%` validation accuracy, **SGDM** (`lr=0.01, momentum=0.9`) vs. **Adam** (`lr=1e-3, betas=(0.9, 0.999)`).

<p align="center">
  <img src="images/pathmnist_eda_examples.png" alt="PathMNIST 9 Tissue Classes EDA Samples" width="75%" />
</p>

---

### Quantitative Results (Recorded Experiment Runs, Seed 0)

#### 1. Full 8-Configuration Sweep on 10% `PathMNIST` (`8,999` Train Images, 20 Epochs)

| Architecture | Activation | Optimizer | Best Val Acc | Best Val Macro-F1 | Best Epoch | Mean First/Last Grad Ratio | Behavior Summary |
|---|---|---|---:|---:|---:|---:|---|
| **CustomCNN** | `ReLU` | `SGDM` | **83.2%** | `0.830` | 18 | `1.77` | Steady convergence, healthy gradients |
| **CustomCNN** | `ReLU` | `Adam` | **85.2%** | `0.851` | 19 | `3.55` | Strongest CNN configuration at 10% data |
| **CustomCNN** | `Sigmoid` | `SGDM` | **14.3%** | `0.028` | 1 | **`3.16e-03`** | **Severe vanishing gradients — complete training collapse** |
| **CustomCNN** | `Sigmoid` | `Adam` | **64.6%** | `0.634` | 19 | `5.37e-01` | Adaptive step sizes partially rescue Sigmoid |
| **LightweightViT** | `ReLU` | `SGDM` | **86.5%** | `0.862` | 15 | `2.29` | **Best overall at 10% data** |
| **LightweightViT** | `ReLU` | `Adam` | **86.0%** | `0.859` | 17 | `3.93` | Fast, stable convergence |
| **LightweightViT** | `Sigmoid` | `SGDM` | **83.0%** | `0.829` | 17 | `1.76` | Residual paths + Pre-LayerNorm prevent collapse |
| **LightweightViT** | `Sigmoid` | `Adam` | **84.7%** | `0.845` | 19 | `3.25` | Within 1.3% of ReLU despite Sigmoid activation |

#### 2. Scaling `CustomCNN` to 50% `PathMNIST` (`44,998` Train Images)

| Architecture | Activation | Optimizer | Best Val Acc | Best Val Macro-F1 | Best Epoch | Reached ≥90% Val Acc | Mean First/Last Grad Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| **CustomCNN** | `ReLU` | `SGDM` | **92.7%** | `0.926` | 20 | **Epoch 7** | `2.09` |
| **CustomCNN** | `ReLU` | `Adam` | **92.6%** | `0.926` | 16 | **Epoch 6** | `6.14` |
| **CustomCNN** | `Sigmoid` | `SGDM` | **61.5%** | `0.596` | 20 | Never | `4.21e-01` |
| **CustomCNN** | `Sigmoid` | `Adam` | **73.8%*** | `0.732`* | 8* | Never* | `8.02e-01`* |

*\*Logged through Epoch 8 in the saved notebook output.*

---

### Visual Results: Validation Accuracy Summary Chart

<p align="center">
  <img src="images/cs184a_summary_comparison.png" alt="CS184A Best Validation Accuracy Summary Comparison" width="95%" />
</p>

### Key Scientific Takeaways
1. **Sigmoid Causes Severe Vanishing Gradients in Plain CNNs:** Because $\sigma'(z) \le 0.25$, backpropagating through 4 stacked convolutional layers + MLP shrinks early-layer gradients exponentially. Under `SGDM`, `CustomCNN + Sigmoid` suffers a first/last gradient ratio of **`3.16e-03`** (nearly **1,000× smaller** than ReLU) and collapses to chance-level **14.3%** accuracy.
2. **Adam Partially Rescues Sigmoid via Per-Parameter Adaptive Scaling:** Dividing updates by running gradient variance allows `CustomCNN + Sigmoid + Adam` to climb from **14.3% → 64.6%** (10% data) and **73.8%** by epoch 8 (50% data), though it still trails ReLU by ~20 percentage points.
3. **ViT's Residual Shortcuts & Pre-LayerNorm Shield Against Vanishing Gradients:** Even when the ViT MLP uses `Sigmoid`, skip connections provide a direct gradient highway (`first/last` ratio stays at **`1.76–3.25`**), enabling `LightweightViT + Sigmoid` to reach **83.0%–84.7%** — almost matching `ReLU` (**86.0%–86.5%**).
4. **More Data Dramatically Accelerates ReLU Convergence:** Scaling `CustomCNN + ReLU` from 10% to 50% of `PathMNIST` boosts validation accuracy from **83.2%–85.2%** to **92.6%–92.7%**, crossing the `90%` convergence threshold by **Epoch 6 (Adam)** and **Epoch 7 (SGDM)**.

---

## Running the Notebooks

### Local Environment (Step-by-Step CNN & ViT Notebooks)
```bash
pip install torch torchvision medmnist numpy pandas matplotlib scikit-learn jupyter
jupyter notebook
```
- Datasets (`BloodMNIST`, `PathMNIST`) are downloaded automatically by `medmnist` into `./data/` (excluded from Git via `.gitignore`).

### Google Colab (CS184A Benchmark Notebook)
- Open [`CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb`](CS184A_Final_Project_CNN_vs_ViT_PathMNIST.ipynb) in Google Colab with a GPU runtime (`T4` or better).
- Set `USE_DRIVE = True` to persist results/checkpoints to Google Drive, or `USE_DRIVE = False` to run locally.
