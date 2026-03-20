# 🛡️ Fintech Risk Intelligence System
### AI-Powered Fraud Detection — Hybrid DNN + Autoencoder

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.x-D00000?style=flat-square&logo=keras&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> A production-ready fraud detection pipeline combining a deep neural network trained on real credit card transaction data with a synthetic scenario simulation layer for the Indonesian fintech context (GoPay, OVO, DANA, ShopeePay, LinkAja).

---

## 📊 Results at a Glance

| Metric | DNN | Autoencoder | LR Baseline |
|---|---|---|---|
| ROC-AUC | 0.9584 | 0.9264 | 0.9702 |
| PR-AUC | **0.8347** | 0.0441 | 0.7589 |
| MCC | **0.8105** | — | — |
| Fraud Recall | 0.8108 | — | — |
| Fraud Precision | 0.8108 | — | — |
| AE Separation Ratio | — | **8.7×** | — |

> **Dataset**: 284,807 real ULB credit card transactions · 0.1727% fraud rate · 40 engineered features · Optimal threshold t = 0.5714 (F2-score)

### 🔍 Result Analysis

The DNN's **PR-AUC of 0.8347** is the headline metric — roughly a 490× improvement over random baseline (0.0017) and a +10% lift over Logistic Regression (0.7589). Although LR slightly edges ROC-AUC (0.9702 vs 0.9584), PR-AUC is what matters in production for highly imbalanced data. **MCC of 0.8105** (>0.8 = excellent) confirms genuine discrimination, not class-imbalance exploitation. The autoencoder's **8.7× error separation** validates its unsupervised anomaly signal, justifying its 15% ensemble contribution as an independent second opinion.

---

## 🗂️ Overview

This notebook implements a complete, end-to-end fraud detection pipeline across 14 sections:

1. **Real Dataset** — 284,807 European credit card transactions (ULB, Kaggle) with 0.172% fraud rate. A statistically faithful proxy is auto-generated if the real CSV is unavailable.
2. **Feature Engineering** — 10 derived features (amount transforms, cyclical time encoding, V-feature interactions) added to the original 30 raw features.
3. **Preprocessing** — RobustScaler + stratified 70/15/15 split + SMOTETomek resampling (fraud: 344 → ~30k at 15% target ratio).
4. **Baseline Models** — Logistic Regression and Isolation Forest for performance benchmarking.
5. **DNN Classifier** — 4-block architecture (256→128→64→32→1) with BatchNorm, Dropout, and BinaryFocalCrossentropy loss.
6. **Autoencoder** — Unsupervised anomaly detection trained on normal transactions only; serves as a second-opinion fraud signal.
7. **Threshold Tuning** — Optimal classification threshold via F2-score maximization (prioritises recall over precision for fraud).
8. **Explainability** — Permutation feature importance + autoencoder per-feature reconstruction error.
9. **Hybrid Demo Engine** — Maps Indonesia-context behavioral signals to the DNN feature space and runs 8 realistic fraud scenarios.

---

## 🖼️ Visualizations & Analysis

### 01 · Exploratory Data Analysis

<img src="reports/01_eda_overview.png"/>

> 578:1 class imbalance dominates the dataset. Fraud shows a bimodal amount distribution (micro-probe spike near $0 + medium spike ~$90), confirming two distinct fraud strategies. V14, V12, and V11 show the strongest correlations with fraud class — directly guiding which V-features to amplify in feature engineering.

---

### 02 · Engineered Features — Discriminative Power

<img src="reports/02_engineered_features.png"/>

> All 6 engineered features show clear separation between fraud and normal distributions. The `v12_v14_ratio` (bottom-left) produces the sharpest split — fraud concentrates in a narrow spike while normal spreads broadly near zero — validating it as the most powerful derived feature.

---

### 03 · SMOTETomek Resampling

<img src="reports/03_smote_tomek.png"/>

> Fraud count grew from 344 to 29,853 (87× increase) while normal remained at 199,020, achieving ~13% fraud ratio. Stopping at 15% (not 50/50) deliberately preserves the real-world prior, preventing the model from becoming overly aggressive in production.

---

### 04 · Baseline Model Comparison

<img src="reports/04_baseline_comparison.png"/>

> ROC curves look similar (LR 0.97 vs IF 0.95), but the Precision-Recall curves expose the real gap: LR AP=0.7589 vs Isolation Forest AP=0.1361. This confirms unsupervised anomaly detection cannot substitute supervised learning when labels are available — and why PR-AUC is the correct evaluation metric here.

---

### 05 · Training History

<img src="reports/05_training_history.png"/>

> Train and val loss converge cleanly with no signs of overfitting. Train PR-AUC reaches ~1.0 by epoch 5 (SMOTE memorisation), val stabilises ~0.80. The flat Fraud F1 train line (~0.135) is a threshold artifact (computed at t=0.5); the true performance at optimal threshold t=0.5714 is significantly higher.

---

### 06 · Autoencoder Anomaly Detection

<img src="reports/06_autoencoder_analysis.png"/>

> Normal transactions cluster tightly near MSE=0; fraud spreads to MSE~125 with the threshold at 122.8. The 8.7× separation ratio confirms the 16-unit bottleneck effectively encodes only normal patterns. On ROC, the DNN (0.9584) leads, with the autoencoder (0.9264) competitive despite having zero label supervision.

---

### 07 · DNN Model Evaluation Dashboard

<img src="reports/07_evaluation_dashboard.png"/>

> At optimal t=0.5714: 60 TP, 14 FN, 14 FP — eliminating 6 false alarms vs default t=0.5 with no loss in fraud detection. Score distribution shows clean separation between classes. The F2 curve peaks at t≈0.57, confirming the threshold sweep found the correct operating point that maximises recall-weighted performance.

---

### 08 · Feature Importance & Explainability

<img src="reports/08_feature_importance.png"/>

> V14 dominates permutation importance (~0.33 F1 drop when shuffled) — consistent with published ULB research. `log_amount` is the top-ranked engineered feature (rank 7). In the autoencoder analysis, `v12_v14_ratio` has anomaly MSE ~500, an order of magnitude above all others — confirming interaction features carry the strongest anomaly signal.

---

### 09 · Fraud Scenarios — Indonesia Fintech Context

<img src="reports/09_fraud_scenarios.png"/>

> All 6 fraud patterns are visually distinct and immediately interpretable: the 323× amount spike, the 2-minute Jakarta→Singapore impossibility, the 15-transaction bot burst, the 3AM crypto pattern, the ATO multi-signal convergence, and the micro-probe card testing — each scenario maps directly to a real e-wallet fraud vector.

---

### 10 · Hybrid Demo Results

<img src="reports/10_demo_results.png"/>

> All 8 scenarios classified correctly. ML scores are uniformly low (≤0.150) because behavioral signals from Indonesia fintech context cannot perfectly map to European PCA feature space — BLOCK/HIGH decisions are driven by the Rule Engine. This highlights the intended design: ML handles learned patterns, rules catch deterministic violations.

---

## 🏗️ Architecture

### 🧠 DNN Classifier

```
Input (40 features)
  └─ BatchNorm (input normalization)
       └─ Dense(256) → BN → ReLU → Dropout(0.35)   # Block 1
            └─ Dense(128) → BN → ReLU → Dropout(0.30)  # Block 2
                 └─ Dense(64) → BN → ReLU → Dropout(0.175) # Block 3
                      └─ Dense(32) → ReLU               # Block 4
                           └─ Dense(1) → Sigmoid         # Output
```

| Component | Choice | Rationale |
|---|---|---|
| Loss | `BinaryFocalCrossentropy(γ=2, α=0.25)` | Hard example mining |
| LR Schedule | `CosineDecay(1e-3 → 1e-5)` | Smooth convergence |
| Dropout | 0.35 / 0.30 / 0.175 | Tapering prevents SMOTE overfitting |
| Regularisation | L2(1e-4) on all Dense layers | Generalisation |
| Resampling | SMOTETomek @ 15% ratio | Clean balanced training set |
| Scaler | RobustScaler (IQR) | Immune to extreme transaction amounts |

### 🔁 Autoencoder (Anomaly Detection)

```
Input (40) → Dense(64) → BN → Dense(32) → BN → Dense(16) [bottleneck]
           → Dense(32) → BN → Dense(64) → Dense(40) [reconstruction]
```

Trained exclusively on **normal** transactions. Fraud produces 8.7× higher reconstruction error, serving as an independent second-opinion signal.

### 🔀 Hybrid Fraud Engine (3 Layers)

```
Scenario Data (amount, location, merchant, device, time)
        │
   ScenarioTransformer   ← maps behavioral signals to V1-V28 space
        │
   RobustScaler transform
        │
        ├─── DNN predict   → score × 0.85  ─┐
        │                                    ├─ Ensemble Score
        └─── AE reconstruct → score × 0.15  ─┘
                                    │
                             Rule Engine (escalate only)
                                    │
                    SAFE / LOW / HIGH / BLOCK
```

**Risk tiers:**

| Tier | Score | Action |
|---|---|---|
| 🟢 SAFE | < 0.20 | Approve |
| 🟡 LOW | < 0.40 | Monitor & log |
| 🟠 HIGH | < 0.70 | Require 2FA / OTP |
| 🔴 BLOCK | ≥ 0.70 | Reject transaction |

---

## ⚙️ Feature Engineering

10 features are derived from the original 30 to improve discriminative power:

| Category | Feature | Description |
|---|---|---|
| Amount | `log_amount` | Normalises heavy-tailed distribution |
| Amount | `amount_zscore` | Z-score using training distribution stats |
| Amount | `amount_log2` | Squared log — captures non-linear signal |
| Time | `hour_sin`, `hour_cos` | Cyclical encoding (preserves hour-0 ≈ hour-23) |
| Time | `is_night` | Binary flag for 22:00–06:00 transactions |
| Interaction | `v12_v14_ratio` | V12 / \|V14\| — amplifies top fraud predictors |
| Interaction | `v1_v3_interact` | V1 × V3 product |
| Interaction | `amt_x_v14` | log(Amount) × \|V14\| |
| Interaction | `amt_x_v12` | log(Amount) × \|V12\| |

---

## 🇮🇩 Fraud Scenarios (Indonesia Fintech Context)

8 scenarios validated against GoPay, OVO, DANA, ShopeePay, and LinkAja patterns:

| ID | Scenario | Expected | Result |
|---|---|---|---|
| SC-001 | Sudden Amount Spike (Rp 48.5M from avg Rp 150k) | FRAUD | ✅ BLOCK |
| SC-002 | Geo-Impossible (Jakarta → Singapore in 2 min) | FRAUD | ✅ HIGH |
| SC-003 | Rapid Fire — 15 txn in 60 sec (bot pattern) | FRAUD | ✅ BLOCK |
| SC-004 | Midnight Crypto Transfer (03:17, Rp 22M) | FRAUD | ✅ BLOCK |
| SC-005 | Account Takeover — new device + location + merchant | FRAUD | ✅ BLOCK |
| SC-006 | Micro Transaction Probing — 28× Rp 1,000 in 1 min | SUSPICIOUS | ✅ BLOCK |
| SC-007 | GoFood order, Jakarta, 12:30 (control) | NORMAL | ✅ SAFE |
| SC-008 | Fashion app, Bandung, Saturday 15:45 (control) | NORMAL | ✅ SAFE |

---

## 📁 Project Structure

```
├── Fraud_Detection_System.ipynb   # Main notebook (14 sections)
├── data/
│   ├── creditcard.csv             # Real ULB dataset (place here or configure KaggleHub)
│   ├── creditcard_proxy.csv       # Auto-generated proxy (if real CSV unavailable)
│   ├── X_train.npy / y_train.npy  # Preprocessed training arrays
│   ├── X_val.npy   / y_val.npy
│   └── X_test.npy  / y_test.npy
├── artifacts/
│   ├── best_dnn.keras             # Best DNN checkpoint (714 KB)
│   ├── autoencoder.keras          # Trained autoencoder (187 KB)
│   ├── scaler.pkl                 # Fitted RobustScaler
│   ├── feature_names.pkl          # Ordered feature list (40 features)
│   ├── training_stats.pkl         # Amount mean/std for inference zscore
│   └── optimal_threshold.txt      # Best F2 threshold (0.5714)
├── reports/
│   ├── 01_eda_overview.png
│   ├── 02_engineered_features.png
│   ├── 03_smote_tomek.png
│   ├── 04_baseline_comparison.png
│   ├── 05_training_history.png
│   ├── 06_autoencoder_analysis.png
│   ├── 07_evaluation_dashboard.png
│   ├── 08_feature_importance.png
│   ├── 09_fraud_scenarios.png
│   ├── 10_demo_results.png
│   └── demo_results.json
└── logs/
    ├── training_history.csv
    └── tensorboard/
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/fintech-risk-intelligence.git
cd fintech-risk-intelligence
```

### 2. Install dependencies

```bash
pip install tensorflow>=2.15 scikit-learn>=1.4 imbalanced-learn>=0.12 \
            numpy>=1.26 pandas>=2.1 matplotlib>=3.8 seaborn>=0.13 \
            joblib>=1.3 kagglehub tensorboard
```

Or run the first cell of the notebook — it installs everything automatically.

### 3. Dataset

**Option A — Real dataset (recommended):**
Place `creditcard.csv` from [Kaggle ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into the `data/` directory.

**Option B — Kaggle API:**
Configure `~/.kaggle/kaggle.json` with your API credentials. The notebook will download automatically via `kagglehub`.

**Option C — Proxy dataset:**
No configuration needed — the notebook auto-generates a statistically faithful proxy matching published ULB statistics.

### 4. Run the notebook

```bash
jupyter notebook Fraud_Detection_System.ipynb
```

Run cells sequentially. Full pipeline completes in ~15–30 min on GPU or ~60–90 min on CPU.

---

## 💡 Key Design Decisions

**Why RobustScaler?** Transaction amounts have extreme outliers (Rp 48M vs Rp 150k avg). RobustScaler uses median + IQR, making it immune to these spikes unlike StandardScaler.

**Why Focal Loss?** With 0.172% fraud, standard BCE ignores hard cases. Focal Loss (`γ=2`) down-weights easy examples, forcing the model to focus on difficult fraud patterns.

**Why F2-score for threshold tuning?** A missed fraud costs far more than a false alarm. F2 weights recall 2× over precision, shifting the operating point toward higher detection rate.

**Why SMOTETomek and not class_weight?** SMOTE synthesises new fraud samples; Tomek link removal cleans ambiguous boundary samples. Adding `class_weight` on top would over-compensate — deliberately disabled.

**Why "escalate only" Rule Engine?** Deterministic rule signals (e.g. geo-impossible) must always override probabilistic ML scores. Rules can escalate a tier, never de-escalate.

---

## 🛠️ Tech Stack

`TensorFlow 2.x` · `Keras` · `scikit-learn` · `imbalanced-learn` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `joblib`

---

## 📚 Dataset

**Source:** [ULB Machine Learning Group — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions over 2 days in September 2013
- 492 fraud cases (0.172%)
- Features V1–V28 are PCA-transformed (anonymised for privacy)
- `Time`, `Amount`, and `Class` are the only non-PCA features

---

## 📄 License

MIT License. See `LICENSE` for details.

The ULB Credit Card Fraud dataset is subject to its own license — see the Kaggle dataset page for terms.