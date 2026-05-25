# Federated Learning + XGBoost/LightGBM for Intrusion Detection

**Network Intrusion Detection on CICIoT2023 using Federated Learning with Tree-Based Models**

---

## Hardware

- **CPU**: Ryzen 7 5700X (8 cores / 16 threads)
- **RAM**: 16 GB
- **GPU**: NVIDIA RTX 3060 Ti 8 GB (CNN baselines only)

---

## Dataset: CICIoT2023

[![Kaggle](https://img.shields.io/badge/Kaggle-Dataset-blue)](https://www.kaggle.com/datasets/himadri07/ciciot2023)

The **CICIoT2023** dataset is a comprehensive and modern dataset designed for research in Internet of Things (IoT) security, particularly for intrusion detection and anomaly detection systems. Released by the **Canadian Institute for Cybersecurity (CIC)**, this dataset reflects real-world IoT network traffic and attack scenarios, providing a valuable resource for machine learning and cybersecurity research.

**Key Features:**
- Contains a mix of normal and malicious IoT network traffic
- Includes **34 distinct attack types**, covering modern and advanced cyber threat scenarios
- Provides labeled data suitable for supervised machine learning models
- Offers extracted network flow features (e.g., packet size, duration, flags, statistical summaries) for traffic classification and anomaly detection

**Data splits** (pre-partitioned by source):

| Split | Rows | Features | Description |
|-------|------|----------|-------------|
| `train.csv` | 5,491,972 | 46 | Training data |
| `validation.csv` | 1,176,852 | 46 | Validation data |
| `test.csv` | 1,176,852 | 46 | Test data (held-out) |

**Label distribution**: 34 classes (33 attack types + Benign), heavily imbalanced.

---

## Project Structure

```
fl-xxz/
├── src/                    # Configuration only
│   ├── __init__.py
│   └── config.py           # XGB_PARAMS, LGB_PARAMS, paths, hardware settings
├── flwr_app/               # Flower Application (Round-Robin FL)
│   ├── pyproject.toml      # Flower chart / FAB build config
│   ├── config.py           # n_jobs=1, TREES_PER_ROUND=20, FL_ROUNDS=10
│   ├── client_app.py       # ClientApp: incremental XGBoost/LightGBM
│   └── server_app.py       # ServerApp: Round-Robin strategy, metric logging
├── notebooks/              # Main pipeline (run in order)
│   ├── 01_eda.ipynb                    # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb          # Cleaning, scaling, encode labels
│   ├── 03_data_analysis.ipynb          # Deeper data exploration (optional)
│   ├── 04_hyperparameter_tuning.ipynb  # RandomizedSearchCV (BEFORE baseline!)
│   ├── 05_fl_setup.ipynb               # Client partitioning (Dirichlet non-IID)
│   ├── 06_baseline_comparison.ipynb    # Centralized baselines (XGB, LGB)
│   ├── 07_fl_training.ipynb            # FL training: flwr run (Round-Robin)
│   ├── 08_evaluation.ipynb            # Full test-set evaluation + FL vs centralized
│   ├── 09_statistical_analysis.ipynb   # Significance tests (RQ3)
│   ├── 10_sota_comparison.ipynb        # Compare with FedAvg, FedProx, SCAFFOLD
│   └── 10b_ablation_study.ipynb        # Parameter sensitivity analysis
├── results/                # Output: figures, logs
│   ├── figures/            # Plots
│   ├── logs/              # FL history JSONs, evaluation results
│   ├── preprocessed/       # Parquet files
│   ├── clients/            # Client partitions
│   └── models/            # Saved models
├── README.md
└── requirements.txt
```

---

## Pipeline (Run Order)

### Phase 1: Data Preparation

```
01_eda.ipynb → 02_preprocessing.ipynb → 03_data_analysis.ipynb
```

Creates `train.parquet`, `val.parquet`, `test.parquet`, scaler, label encoder.

### Phase 2: Hyperparameter Tuning (BEFORE Training)

```
04_hyperparameter_tuning.ipynb
```

Tuning hyperparameters using RandomizedSearchCV with 3-fold CV on 15% sample.
**Must run BEFORE baseline comparison** to determine optimal parameters.

### Phase 3: FL Setup

```
05_fl_setup.ipynb
```

Partitions training data into 5 non-IID client splits via Dirichlet(α=1.0).
Saves client partitions to `results/clients/`.

### Phase 4: Baseline Comparison

```
06_baseline_comparison.ipynb
```

Trains centralized XGBoost & LightGBM using tuned hyperparameters.
Evaluates on test set - serves as baseline for FL comparison.

### Phase 5: Federated Learning Training

```
07_fl_training.ipynb
```

**Round-Robin Incremental FL** — 1 client per round adds 20 trees to the global model.
- Via `flwr run` command in subprocess
- Model parameters (bytes) exchanged between server and clients
- Evaluation metrics saved to `results/logs/fl_history_{xgb,lgb}.json`

Alternative terminal command:
```bash
flwr run /home/willtanoe/Documents/fl-xxz/flwr_app --stream \
  --federation-config "client-resources-num-cpus=1 num-supernodes=5"
```

### Phase 6: Evaluation

```
08_evaluation.ipynb
```

Full metrics on test set: F1 Macro, F1 Weighted, Accuracy, per-class F1, confusion matrix.
Loads FL training history for FL-vs-centralized comparison plots.

### Phase 7: Statistical Analysis

```
09_statistical_analysis.ipynb
```

Significance tests (paired t-test, Wilcoxon, McNemar, Bonferroni) for RQ3.
Uses bootstrap resampling for robust comparison.

### Phase 8: SOTA Comparison

```
10_sota_comparison.ipynb
```

Compare with published methods: FedAvg, FedProx, SCAFFOLD, Centralized (upper bound), Local-only (lower bound).
Evaluates FL performance gap from centralized baseline.

### Phase 9: Ablation Study

```
10b_ablation_study.ipynb
```

Systematic parameter sensitivity analysis:
- Dirichlet Alpha: [0.1, 0.5, 1.0, 5.0, 10.0]
- Number of Clients: [3, 5, 10]
- Number of Rounds: [5, 10, 20, 50]

Validates H2: Lower alpha → Lower accuracy.

---

## Research Questions

| RQ | Question | Hypothesis | Test |
|----|----------|-----------|------|
| RQ1 | FL vs Centralized performance | H1ₐ: FL achieves within 5% of centralized F1 | Bootstrap CI |
| RQ2 | Non-IID impact on FL | H2: Lower alpha → Lower accuracy | Sensitivity analysis |
| RQ3 | XGBoost vs LightGBM | H3₀: No significant difference | t-test, Wilcoxon, McNemar |

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **FL Framework** | Flower 1.15+ | Production-grade Simulation Runtime |
| **FL Strategy** | Round-Robin (custom) | 1 client per round, incremental tree addition; avoids parameter averaging on tree bytes |
| **Incremental Training** | `xgb.train(xgb_model=prev)` | Each round adds `TREES_PER_ROUND=20` trees to the global model |
| **XGBoost** | `tree_method="hist"`, `device="cpu"` | CPU-only to keep GPU free for display |
| **LightGBM** | `device="cpu"`, `force_col_wise=True` | CPU-only with efficient column histograms |
| **Non-IID** | Dirichlet(α=1.0) | Realistic IoT data heterogeneity |
| **Class Imbalance** | No weighting (F1 macro reports honestly) | 34 classes, heavy imbalance |
| **Primary Metric** | F1 Macro | Honest for imbalanced multi-class |
| **Data Subsample** | `TRAIN_SUBSAMPLE_RATIO=0.25` | 25% of train rows for faster iteration |
| **Memory Safety** | `n_jobs=CPU_THREADS=4`, `val_sample.parquet` (10k rows) | Prevents OOM on 16 GB system |

---

## Configuration

Key settings in `src/config.py`:

```python
CPU_THREADS = 4                # 4 cores reserved for training (Ryzen 7 5700X)
TRAIN_SUBSAMPLE_RATIO = 0.25   # 25% of data for faster iteration (set 1.0 for final)
FL_ROUNDS = 10                 # Total FL rounds (10 × 20 trees = 200 total)
NUM_CLIENTS = 5                # Number of FL clients
DIRICHLET_ALPHA = 1.0          # Non-IID partitioning (lower = more skewed)
```

Key settings in `flwr_app/config.py`:

```python
CPU_THREADS = 1                # n_jobs for XGBoost & LightGBM (per client)
FL_ROUNDS = 10                 # Must match src/config.py
TREES_PER_ROUND = 20           # Trees added per client per round (total: 10×20=200)
```

---

## Quick Start

```bash
# Open notebooks in order:
jupyter notebook notebooks/01_eda.ipynb
# Then: 02, 03, 04, 05, 06, 07, 08, 09

# Or train FL from terminal:
cd /home/willtanoe/Documents/fl-xxz/flwr_app
flwr run . --stream \
  --federation-config "client-resources-num-cpus=1 num-supernodes=5"

# For LightGBM:
flwr run /home/willtanoe/Documents/fl-xxz/flwr_app --stream \
  --federation-config "client-resources-num-cpus=1 num-supernodes=5" \
  --run-config 'model_type="lgb"'
```

---

## Requirements

```
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
scikit-learn>=1.3.0
xgboost>=2.1.0
lightgbm>=4.3.0
flwr[simulation]>=1.14.0
torch>=2.5.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
tqdm>=4.65.0
pyarrow>=14.0
```

---

## Training Notes

- **Resource Safety**: `CPU_THREADS=4` + `n_jobs=CPU_THREADS` ensures the PC stays responsive.
- **FL Efficiency**: Round-Robin runs 1 client per round, eliminating OOM risk from 5 concurrent clients.
- **Full data**: Set `TRAIN_SUBSAMPLE_RATIO=1.0` in `src/config.py`, then re-run notebooks 02, 04, 05, and 06.

---

## Expected Results

| Model | Expected F1 Macro | Notes |
|-------|------------------|-------|
| Centralized XGBoost | ~0.85-0.95 | Baseline |
| Centralized LightGBM | ~0.85-0.95 | Baseline |
| FL XGBoost | ~0.80-0.90 | Depends on non-IID level |
| FL LightGBM | ~0.80-0.90 | Depends on non-IID level |

---

## References

1. **CICIoT2023**: Sharafaldin et al. "CICIoT2023: A Real-Time Dataset for IoT Intrusion Detection." IEEE ICASSP 2023.
2. **XGBoost**: Chen & Guestrin (2016). "XGBoost: A Scalable Tree Boosting System." KDD.
3. **LightGBM**: Ke et al. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." NeurIPS.
4. **FedAvg**: McMahan et al. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data." AISTATS.
5. **Flower**: Beutel et al. (2020). "Flower: A Friendly Federated Learning Framework."