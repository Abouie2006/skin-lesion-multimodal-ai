# Multimodal Skin Lesion Triage & Explainable AI (Grad-CAM)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/Backbone-EfficientNet--B0-2a9d8f.svg)](https://huggingface.co/docs/timm)
[![Streamlit App](https://img.shields.io/badge/Demo-Streamlit-ff4b4b.svg)](https://streamlit.io/)
[![XAI](https://img.shields.io/badge/Explainability-Grad--CAM-264653.svg)](https://github.com/jacobgil/pytorch-grad-cam)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-8b0000.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-%40Abouie2006-181717.svg?logo=github)](https://github.com/Abouie2006)

An end-to-end, leakage-free **multimodal medical computer vision** pipeline that fuses dermatoscopic imagery (**EfficientNet-B0**) with patient clinical metadata (*age, sex, anatomical site*) to triage **7 pigmented skin lesion categories** on the **HAM10000** benchmark — paired with **Grad-CAM** visual explanations and an interactive **Streamlit** clinical demo.

> **Medical & Research Disclaimer:** This software is an educational and research portfolio project trained on the public HAM10000 dataset. It is **not** a certified medical device and must **not** be used for real-world clinical diagnosis or treatment decisions.

---

## Why This Project Stands Out

Most public skin-cancer notebooks accidentally inflate scores through **patient-level data leakage** and rely on raw **accuracy** over a heavily imbalanced dataset. This repository addresses four real-world medical AI challenges:

1. **Zero Lesion-Level Data Leakage (`StratifiedGroupKFold`):** HAM10000 contains **10,015** images from only **7,470** unique lesions (`lesion_id`). Grouping splits strictly by `lesion_id` ensures zero overlap between Train (`6,008`), Validation (`2,003`), and Test (`2,004`) sets — enforced automatically by `tests/test_data_integrity.py`.
2. **Elimination of Post-Diagnostic Target Leakage:** The `dx_type` confirmation column (e.g., `follow_up` vs. `histo`) is explicitly excluded because it encodes post-examination workflow rather than pre-triage input.
3. **Clinical Imbalance Handling:** Melanocytic nevi (`nv`) alone account for **66.9%** of samples, so a trivial majority classifier achieves ~67% accuracy while missing **100%** of melanomas. Models are trained with **class-weighted Cross-Entropy loss** and evaluated using **Balanced Accuracy**, **Macro F1-Score**, **Macro ROC-AUC (OvR)**, and **Melanoma Recall (Sensitivity)**.
4. **Multimodal Fusion + Explainable AI:** Visual embeddings from `EfficientNet-B0` are fused with clinical patient context via a dedicated MLP, and decisions are visually audited using **Grad-CAM** attention overlays inside an interactive web app.

---

## Architecture

```mermaid
flowchart LR
    A["Dermoscopy Image\n(224x224 RGB)"] --> B["EfficientNet-B0 Encoder\n(timm, pretrained)"]
    B --> C["Visual Embedding\n(1280-D)"]
    D["Clinical Metadata\n(age, sex, site)"] --> E["Fit-on-Train Preprocessor\n(Scaler + OneHotEncoder, 19-D)"]
    E --> F["Clinical MLP\n(Linear -> BN -> SiLU x2, 64-D)"]
    C --> G["Concatenation\n(1344-D)"]
    F --> G
    G --> H["Fusion Classifier Head\n(Dropout -> Linear 256 -> 7)"]
    H --> I["7-Class Probabilities &\nMelanoma Triage Alert"]
    B -. "Target Layer (bn2)" .-> J["Grad-CAM\nVisual Heatmap Overlay"]
```

---

## Held-Out Test Set Benchmark (`n = 2,004`, Zero Lesion Overlap)

| Modality | Model | Balanced Accuracy | Macro F1 | Macro ROC-AUC | Melanoma Recall | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Metadata Only | Logistic Regression | 0.3371 | 0.1805 | 0.7501 | 0.0766 | 0.2390 |
| Metadata Only | Random Forest | 0.2669 | 0.1938 | 0.6863 | 0.0586 | 0.3867 |
| Image Features Only (21 handcrafted) | Logistic Regression | 0.5286 | 0.3965 | 0.8732 | **0.5991** | 0.5758 |
| Image Features Only (21 handcrafted) | Random Forest | 0.2938 | 0.3368 | 0.8601 | 0.1532 | 0.7201 |
| Classical Multimodal Fusion | Logistic Regression | 0.5791 | 0.4442 | 0.9053 | 0.5811 | 0.6492 |
| Classical Multimodal Fusion | Random Forest | 0.2826 | 0.3151 | 0.8944 | 0.1982 | 0.7295 |
| **Multimodal Deep Learning** | **EfficientNet-B0 + Clinical MLP (Epoch 9)** | **0.7110** | **0.6615** | **0.9513** | 0.5676 | **0.8064** |

### Key Takeaways
- **+13.2 percentage points** gain in **Balanced Accuracy** (`0.5791 -> 0.7110`) over the best classical multimodal baseline.
- **+21.7 percentage points** gain in **Macro F1-Score** (`0.4442 -> 0.6615`) across all 7 imbalanced diagnostic classes.
- **0.9513 Macro ROC-AUC (OvR)** on completely unseen lesions.

---

## Visual Results

### 1. Model Progression (Phase 1 Baselines → Phase 2 Multimodal Deep Learning)
![Model Progression](outputs/figures/final_model_progression.png)

### 2. Grad-CAM Clinical Explainability (Held-Out Test Set)
![Grad-CAM Clinical Examples](outputs/figures/gradcam_clinical_examples.png)

### 3. Training Dynamics & Confusion Matrix
| Training & Validation Curves | Normalized Confusion Matrix (Test Set) |
| :---: | :---: |
| ![Training Curves](outputs/figures/dl_training_curves.png) | ![Confusion Matrix](outputs/figures/dl_confusion_matrix.png) |

---

## Repository Structure

```text
Skin_Cancer_ai/
├── app.py                          # Interactive Streamlit clinical triage & Grad-CAM app
├── requirements.txt                # Reproducible Python dependencies
├── README.md
├── src/
│   ├── config.py                   # Paths, class mappings, leakage-free feature config
│   ├── download_dataset.py         # Official HAM10000 metadata + resumable image downloader
│   ├── dataset_split.py            # StratifiedGroupKFold split grouped by lesion_id
│   ├── image_features.py           # 21 OpenCV dermoscopic color/texture/border features
│   ├── baseline_ml.py              # Classical ML 3-way ablation study & diagnostic plots
│   ├── multimodal_dataset.py       # PyTorch multimodal Dataset, augmentations & weights
│   ├── multimodal_model.py         # EfficientNet-B0 + Clinical Metadata MLP fusion net
│   ├── train_dl.py                 # Mixed-precision (AMP) training loop & evaluation
│   └── explainability.py           # Multimodal Grad-CAM wrapper & final figure generator
├── outputs/
│   ├── baseline_results.csv        # Classical baseline metrics on held-out test split
│   ├── dl_results.csv              # Deep learning metrics on held-out test split
│   ├── figures/                    # Publication-ready benchmark & Grad-CAM figures
│   └── models/                     # Trained checkpoint & fitted tabular preprocessor
└── tests/
    ├── test_data_integrity.py      # Asserts zero lesion_id and dx_type leakage
    └── test_explainability_and_app.py # Verifies Grad-CAM output, probabilities & app syntax
```

---

## Quick Start

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Optional (NVIDIA GPU on Windows): install CUDA 12.8 PyTorch wheels first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

### 2. Download Dataset & Create Leakage-Free Splits
```bash
python -m src.download_dataset
python -m src.dataset_split
python tests/test_data_integrity.py
```

### 3. Train Baselines, Deep Multimodal Model & Generate Grad-CAM Figures
```bash
python -m src.baseline_ml
python -m src.train_dl --epochs 12 --batch-size 32
python -m src.explainability
python tests/test_explainability_and_app.py
```

### 4. Launch the Interactive Bilingual Web App (EN / FA)
```bash
streamlit run app.py
```
The app features a **1-click English / Persian (`فارسی`) language switcher** (with RTL layout support in Persian), **Apache ECharts** interactive probability breakdown, **one-click exploration of unseen held-out test lesions** (automatically falling back to 7 bundled cloud demo samples when `data/` is absent), **custom dermoscopy uploads**, counterfactual **Grad-CAM** class selection, and a melanoma triage alert banner.

### 5. Cloud Deployment (Streamlit Community Cloud & Hugging Face Spaces)

- **Streamlit Community Cloud (`share.streamlit.io`):** Push this repository to GitHub (the `17.7 MB` trained checkpoint, preprocessor, `.streamlit/config.toml`, and 7 lightweight demo samples are already included via `.gitignore`!), choose `app.py`, and click **Deploy**.
- **Hugging Face Spaces (Docker SDK on port `7860`):**
  ```bash
  python scripts/deploy_huggingface.py --repo-id <HF_USERNAME>/skin-cancer-multimodal-xai --token <HF_WRITE_TOKEN>
  ```
  The included `Dockerfile` installs compact CPU-only PyTorch wheels so the Space builds quickly on free hardware tiers.

---

## Dataset Citation

Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* **Scientific Data**, 5, 180161. [DOI: 10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

---

## Copyright & Intellectual Property (`All Rights Reserved`)

Copyright © 2026 **Abouie** ([@Abouie2006](https://github.com/Abouie2006)). **All Rights Reserved.**

This repository is made publicly visible **solely for read-only academic review, technical verification, and recruitment evaluation**. Copying, redistributing, modifying, or repurposing any source code, trained weights, documentation, or visual artifacts without prior written permission from the author is strictly prohibited. See [`LICENSE`](LICENSE), [`CITATION.cff`](CITATION.cff), and [`SECURITY.md`](SECURITY.md) for full terms.
