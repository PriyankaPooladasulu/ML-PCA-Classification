# When Does PCA Help or Hurt Classification? (DS 8002 Course Project)

Leakage-free nested cross-validation benchmark evaluating unsupervised and supervised dimensionality reduction (`none`, `pca_95`, `pca_cv`, `lda_proj`) across five classifiers (`lda`, `qda_reg`, `qda_unreg`, `knn`, `mlp`) plus a `majority` baseline on 12 controlled synthetic Gaussian regimes and two real high-dimensional datasets (`madelon`, `uci_har`; 26,250 total outer-fold evaluations).

## Repository Structure

| Path | Purpose |
| --- | --- |
| `run_all.py` | Main CLI entry point for running full, subset, single-dataset, or smoke-test benchmarks and saving per-dataset checkpoints plus `all_results.csv`. |
| `src/config.py` | Central configuration: paths, the 12 synthetic regimes, preprocessing methods, classifier hyperparameter grids, MLP settings, and QDA singularity threshold (`cond(Sigma_c) > 1e10`). |
| `src/synthetic_data.py` | Deterministic Gaussian synthetic data generator sweeping sample size (`n`), feature dimension (`d`), irrelevant noise share, and high- vs. low-variance signal alignment. |
| `src/data_loaders.py` | Automated downloaders and `.npz` cache loaders for `uci_har` and `madelon`. |
| `src/models.py` | Leakage-free scikit-learn pipeline builders pairing `StandardScaler`, dimensionality reduction, and classifiers. |
| `src/nested_cv.py` | Nested cross-validation engine (5 outer × 3 inner folds; `StratifiedGroupKFold` by subject on `uci_har`, `StratifiedKFold` elsewhere), runtime logging, and QDA covariance conditioning/rank diagnostics. |
| `src/analysis.py` | Computes summary tables (`summary_metrics.csv`), QDA singularity rates (`qda_diagnostics.csv`), and paired Wilcoxon signed-rank tests with Holm–Bonferroni correction and rank-biserial effect sizes (`wilcoxon_holm_macro_f1.csv`). |
| `src/plot_results.py` | Generates benchmark PNG figures (`synthetic_macro_f1_heatmap.png`, `real_datasets_macro_f1.png`, `runtime_and_dim_ratio.png`). |
| `requirements.txt` | Exact pinned Python package versions. |

## Environment Requirements

- **Python:** 3.11+ required (developed and verified on **Python 3.13.1**).
- **Core libraries:** `scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.1`, `scipy==1.18.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `joblib==1.6.0`, `threadpoolctl==3.8.0`, `ucimlrepo==0.0.7` (full pinned environment in `requirements.txt`).

Setup (Windows PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Setup (macOS / Linux):
```python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
