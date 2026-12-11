<p align="center">
  <img src="assets/banner.svg" alt="SST Fake News Detection banner" width="100%">
</p>

<h1 align="center">SST — Gated Socio-Semantic Transformer for Fake News Detection</h1>

<p align="center">
  <b>RoBERTa reads <i>what</i> a claim says. Ten linguistic features capture <i>how</i> it is written.<br>A learned gate decides, dimension by dimension, how much to trust each one.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/🤗%20Transformers-RoBERTa--base-FFD21E" alt="Transformers">
  <img src="https://img.shields.io/badge/XAI-SHAP%20%2B%20LIME-8A2BE2" alt="XAI">
  <img src="https://img.shields.io/badge/WELFake%20Accuracy-99.90%25-success" alt="WELFake accuracy">
  <img src="https://img.shields.io/badge/LIAR%206--class%20Macro--F1-27.44%25-blue" alt="LIAR macro F1">
</p>

---

## 📖 Overview

Fake news is not only about *what* is said — it is also about *how* it is said. Fake articles often use more exclamation marks, more capital letters, more personal pronouns and a different sentence style.

**SST** combines two views of the same text:

1. **Semantic view** — a fine-tuned **RoBERTa-base** encoder (the `<s>` token representation).
2. **Socio-linguistic view** — 10 hand-crafted, dataset-independent style features, projected into the same space.

Instead of simply joining the two, a **learned gate** produces one weight (0–1) for every semantic dimension, so the model can learn when style matters and when meaning matters.

## 🧠 Architecture

```mermaid
flowchart LR
    T["📰 News text"] --> R["RoBERTa-base<br/>encoder"]
    T --> L["10 linguistic<br/>features"]
    R --> H["Text vector h_t<br/>(768-d)"]
    L --> P["Projection MLP<br/>10 → 256 → 768"]
    P --> HL["Linguistic vector h_l<br/>(768-d)"]
    H --> G{{"Learned gate<br/>g = σ(MLP[h_t ; h_l])"}}
    HL --> G
    G --> F["Fused = g ⊙ h_t + (1 − g) ⊙ h_l"]
    H --> F
    HL --> F
    F --> C["Classifier<br/>768 → 256 → classes"]
    C --> O["Prediction"]
```

- The gate is initialised with a **mild preference toward RoBERTa** (every gate starts at σ(1) ≈ 0.73), and the model is free to learn otherwise during training.
- LayerNorm + GELU + dropout are used in the projection, gate and classifier.

### The 10 linguistic features

| # | Feature | # | Feature |
|---|---|---|---|
| 1 | log word count | 6 | question-mark count |
| 2 | log character count | 7 | comma count |
| 3 | sentence count | 8 | uppercase ratio |
| 4 | average word length | 9 | digit ratio |
| 5 | exclamation count | 10 | pronoun ratio (1st / 2nd / 3rd person) |

They work for any dataset: LIAR uses the `statement`, WELFake uses `title + text`.

## 📊 Results

Trained on an **NVIDIA RTX 2070** (CUDA 12.6).

| Dataset | Task | Train / Val / Test | Test Accuracy | Test Macro-F1 |
|---|---|---|---|---|
| **WELFake** | Binary (fake / real) | 51,936 / 5,771 / 14,427 | **99.90 %** | **99.90 %** |
| **LIAR** | 6-class (pants-fire → true) | 10,240 / 1,284 / 1,267 | **29.36 %** | **27.44 %** |

On WELFake, only **14 out of 14,427** test articles were misclassified:

|  | Pred. Fake | Pred. Real |
|---|---|---|
| **Fake** | 7,000 | 6 |
| **Real** | 8 | 7,413 |

> **Note on LIAR:** LIAR is a famously hard benchmark — short political claims, six fine-grained truth levels and no article body. Random guessing gives about 16.7 %, and most published models score in the 25–30 % range.

### 🔬 Ablation study (LIAR)

<p align="center"><img src="ablation_study_comparison.png" alt="Ablation study" width="80%"></p>

| Variant | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| **Proposed SST (gated fusion)** | 29.36 | 27.44 | 27.84 |
| RoBERTa text-only | 28.26 | 26.28 | 26.11 |
| Linguistic-only (10-D) | 20.13 | 16.59 | 16.66 |
| Static concatenation (no gate) | 29.44 | 27.52 | 28.03 |

**What this shows:** adding linguistic features on top of RoBERTa improves Macro-F1 by about **+1.2 points**, and the linguistic features alone are well above chance. On LIAR, the learned gate and plain concatenation perform almost the same, so the main gain comes from the fusion itself.

## 🔍 Explainability (XAI)

| SHAP — which style features matter | LIME — which words drove one prediction |
|---|---|
| <img src="shap_linguistic_summary.png" alt="SHAP summary" width="100%"> | <img src="lime_instance_explanation.png" alt="LIME explanation" width="100%"> |

An interactive LIME explanation is also included: [`lime_explanation.html`](lime_explanation.html) (download and open it in a browser).

## 🗂️ Repository Contents

| File | What it is |
|---|---|
| `final_model_R_L_LG.ipynb` | Full pipeline: features → model → training → evaluation → ablation → SHAP / LIME |
| `train.tsv` · `valid.tsv` · `test.tsv` | LIAR dataset splits |
| `ablation_study_comparison.png` | Ablation chart |
| `shap_linguistic_summary.png` | SHAP feature-importance plot |
| `lime_instance_explanation.png` · `lime_explanation.html` | LIME word-level explanation |

## 🚀 How to Run

```bash
git clone https://github.com/shawriz/SST_FakeNewsDetection.git
cd SST_FakeNewsDetection

pip install torch transformers scikit-learn pandas numpy matplotlib tqdm shap lime
jupyter notebook final_model_R_L_LG.ipynb
```

- The LIAR files are already in this repo.
- For WELFake, download `WELFake_Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) and put it in the same folder, then switch the dataset setting at the top of the notebook.
- A CUDA GPU is strongly recommended (one WELFake epoch takes about 28 minutes on an RTX 2070).

| Setting | LIAR | WELFake |
|---|---|---|
| Max length | 128 | 256 |
| Batch size | 16 | 8 |
| Learning rate | 2e-5 | 1e-5 |
| Epochs | 5 (best: 2) | 3 (best: 3) |

## 📚 Datasets

- **LIAR** — Wang, W. Y. (2017). *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection.* ACL.
- **WELFake** — Verma, P. K. et al. (2021). *WELFake: Word Embedding over Linguistic Features for Fake News Detection.* IEEE Transactions on Computational Social Systems.

---

<p align="center">Made by <a href="https://github.com/shawriz">Shawan Ahmed Rizve</a> · East West University, Bangladesh</p>
