# PhysioFM: Optimization Diagnostics and Failure Analysis of Hierarchical Foundation Models in rPPG

[![PhysioFM CI](https://github.com/Shashwatology/PhysioFM/actions/workflows/ci.yml/badge.svg)](https://github.com/Shashwatology/PhysioFM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

| Project Overview | Details |
| :--- | :--- |
| **Author** | Shashwat Anil Kumar Upadhyay |
| **Domain** | Remote Photoplethysmography (rPPG) / Computer Vision |
| **Objective** | Non-contact heart rate, respiration rate, and physiological waveform estimation from RGB video. |
| **Architecture** | Spatial-Temporal Deep Learning (Swin-V2 + STDS + Pre-Fusion LayerNorm + Temporal Transformer). |
| **Key Focus** | Isolating optimization bottlenecks (Gradient Starvation, Variance Collapse, Objective Mismatch). |

---

## 📖 Overview

**PhysioFM** is a PyTorch-based research framework investigating the integration of large-scale Spatial Foundation Models (**Swin-V2**) with a **Spatio-Temporal Difference Stem (STDS)** for remote Photoplethysmography (rPPG).

Unlike standard rPPG pipelines that only report final benchmarks, this repository systematically **diagnoses optimization failures**—tracing how **gradient starvation** and **objective mismatch** cause variance collapse in dual-branch hierarchical transformers predicting continuous physiological signals.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["RGB Video Input (B, T, 3, H, W)"] --> B["Swin-V2 Spatial Backbone"]
    A --> C["Spatio-Temporal Difference Stem (STDS)"]
    B --> D["Pre-Fusion LayerNorm"]
    C --> E["Pre-Fusion LayerNorm"]
    D --> F["Concat & Projection Fusion"]
    E --> F
    F --> G["Temporal Transformer Encoder"]
    G --> H["Heart Rate Head (BPM)"]
    G --> I["Respiration Rate Head"]
    G --> J["BVP Waveform Head"]
```

<p align="center">
  <img src="paper/figures/architecture.svg" alt="PhysioFM Architecture" width="90%"/>
</p>

---

## 🔬 Research Dossier & Visual Diagnostics

The complete scientific findings, failure analyses, and optimization diagnostics are compiled in **[`PhysioFM_Research_Dossier.md`](PhysioFM_Research_Dossier.md)** (also available in [`paper/`](paper/)).

| Dataset & Preprocessing Pipeline | Optimization Variance Collapse & Ablations |
| :---: | :---: |
| <img src="paper/figures/dataset_visualization.png" alt="Dataset Preprocessing" width="100%"/> | <img src="paper/figures/variance_collapse.png" alt="Variance Collapse Diagnostic" width="100%"/> |

### Experimental Diagnostic Summary (`paper/tables/master_metrics.md`)

| Experiment | MAE | RMSE | Pearson $r$ | Pred Std | Target Std | Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EXP02** (Baseline) | 8.5436 | 8.5826 | +0.1125 | 5.71e-5 | 8.5792 | +0.2412 |
| **EXP03** | 8.5436 | 8.5934 | -0.4170 | 6.96e-6 | 8.5792 | -0.4930 |
| **EXP04** | 8.5436 | 8.7166 | 0.0000 | 0.0000 | 8.5792 | -1.5415 |
| **EXP05** | 8.5437 | 8.6310 | -0.4101 | 4.32e-5 | 8.5792 | -0.9441 |
| **EXP06A** (Waveform) | 8.5437 | 8.6509 | -0.4646 | 4.05e-5 | 8.5792 | -1.1114 |
| **EXP06C** (FeatureNorm) | 8.5437 | 8.5831 | -0.1695 | 1.14e-4 | 8.5792 | +0.2597 |

---

## 🗂️ Repository Structure

```text
PhysioFM/
├── configs/             # YAML experiment configs (exp01–exp08b, baseline, physiofm_best)
├── paper/               # Publication figures (SVG/PNG), tables (CSV/MD), and manuscript drafts
├── src/
│   └── research/
│       ├── baselines/   # POS classical rPPG baseline
│       ├── evaluation/  # Validation metrics (MAE, RMSE, Pearson, Bland-Altman)
│       ├── models/      # Swin-V2, STDS, Temporal Transformer, Fusion, Task Heads
│       ├── preprocessing/ # UBFC dataset loader, ROI extraction, signal synchronization
│       ├── tests/       # Preprocessing & CPU smoke tests
│       └── training/    # Training loops, losses, and gradient diagnostic monitors
├── PhysioFM_Research_Dossier.md
└── README.md
```

---

## 🛠️ Installation & Verification

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/Shashwatology/PhysioFM.git
cd PhysioFM
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
# Option A: CUDA 11.8 environment (for GPU training)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Option B: Lightweight CPU environment (for testing and verification)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas PyYAML opencv-python-headless scipy tqdm pytest
```

### 3. Run Reproducible Verification Tests (No Dataset Download Required)

Verify dataset abstractions, ROI fallback, signal synchronization, and end-to-end forward/backward gradient flow on synthetic video tensors:

```bash
PYTHONPATH=. python -m pytest src/research/tests/test_preprocessing.py src/research/tests/test_smoke_cpu.py -v
```

---

## 💾 Dataset Preparation & Training

This project benchmarks on the **UBFC-rPPG Dataset**. Download UBFC-rPPG independently and organize it as:

```text
<UBFC_ROOT>/
├── subject1/
│   ├── vid.avi
│   └── ground_truth.txt
├── subject2/
...
```

Update `dataset_path` in the relevant YAML config under `configs/` (e.g. `configs/exp02.yaml` or `configs/exp06c_featurenorm.yaml`), then run:

```bash
# Run the baseline Swin-V2 experiment
python -m src.research.training.train --config configs/exp02.yaml

# Run the STDS architecture with Pre-Fusion LayerNorm
python -m src.research.training.train --config configs/exp06c_featurenorm.yaml
```

All metrics, checkpoints, and diagnostic artifacts are written to `experiments/`.

---

## 📊 Reproducibility

- **Random Seed:** Locked to `42` across PyTorch, NumPy, and Python `random`.
- **Hardware Profile:** NVIDIA GeForce RTX 3060 (12GB VRAM), 32GB System RAM.
- **Average Training Time:** ~22 minutes per 100 epochs (Batch Size = 2).

## 📄 License

This codebase is released under the **MIT License** — see [`LICENSE`](LICENSE) for full details.
