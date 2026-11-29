# PCA vs. No-PCA Classification Benchmark

Leakage-free nested cross-validation benchmark comparing `none`, `pca_95`, `pca_cv`, and `lda_proj` across `lda`, `qda_reg`, `qda_unreg`, `knn`, `mlp`, and `majority` on 12 synthetic regimes plus `madelon` and `uci_har` (26,250 total evaluation rows).

## Methodology
- **Nested CV:** `StratifiedGroupKFold` grouped by subject on `uci_har` (30 subjects); `StratifiedKFold` on other datasets.
- **Seeds:** 20 repeated 5-fold outer splits on synthetic datasets; 5 repeated 5-fold outer splits on `madelon` and `uci_har`.
- **Statistics:** Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and rank-biserial effect sizes (`src/analysis.py`).

## Key Findings
- **CV-tuned PCA (`pca_cv`) beats fixed threshold (`pca_95`)** on high-dimensional and noisy regimes (such as `madelon` with `knn`/`mlp` and `qda_unreg` rescue).
- **Low-variance signal regimes (`synth_low_var_noise00`, `synth_low_var_noise70`)** favor unprojected `lda` over variance-based or projected subspaces.
- **Extreme noise (`synth_noise_95`)** favors supervised `lda_proj` over unsupervised PCA.
- **Covariance regularization** prevents rank-deficient QDA failures on raw high-dimensional features.

## Reproduce
- `python run_all.py --subset synthetic`
- `python run_all.py --datasets madelon --n-seeds 5`
- `python run_all.py --datasets uci_har --n-seeds 5`
- `python run_all.py`
- `python src/analysis.py`
- `python src/plot_results.py`
