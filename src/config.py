"""Central configuration for DS 8002 PCA-before-Classification experiments."""

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (cross-platform via pathlib)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_RAW_DIR = ROOT_DIR / "results" / "raw"
RESULTS_TABLES_DIR = ROOT_DIR / "results" / "tables"
FIGURES_DIR = ROOT_DIR / "figures"

# ---------------------------------------------------------------------------
# Reproducibility & Cross-Validation Protocol
# ---------------------------------------------------------------------------
# 20 independent seeds for synthetic datasets; 4 repeats x 5 outer folds = 20
# paired outer evaluations for UCI HAR (subject-grouped) and Madelon.
SEEDS: list[int] = list(range(42, 62))          # 20 seeds: 42..61
SMOKE_SEEDS: list[int] = [42, 43]               # Fast 2-seed verification

REAL_OUTER_SPLITS: int = 5
REAL_OUTER_REPEATS: int = 4                     # 4 x 5 = 20 outer evaluations
REAL_REPEAT_SEEDS: list[int] = [42, 142, 242, 342]
INNER_CV_SPLITS: int = 3
SYNTHETIC_TEST_SIZE: float = 0.25

# ---------------------------------------------------------------------------
# QDA Singularity Diagnostics (Instructor Feedback)
# ---------------------------------------------------------------------------
# Flag near-singular per-class covariance matrices when cond(Sigma_c) > 1e10
# or when rank(Sigma_c) < d (e.g., per-class n_c <= d).
QDA_COND_THRESHOLD: float = 1e10

# ---------------------------------------------------------------------------
# Synthetic Gaussian Benchmark Grid (12 Focused Regimes)
# ---------------------------------------------------------------------------
# One-factor-at-a-time sweeps around a core baseline (n=300, d=100,
# noise_share=0.70, high-variance signal, 3 balanced classes) so all 12
# regimes x 20 seeds finish comfortably on CPU.
@dataclass(frozen=True)
class SyntheticRegime:
    name: str
    sweep: str
    n_samples: int
    n_features: int
    noise_share: float
    signal_alignment: str  # "high_var" or "low_var"
    n_classes: int = 3


SYNTHETIC_REGIMES: list[SyntheticRegime] = [
    # Core baseline (shared reference across sweeps)
    SyntheticRegime("baseline", "baseline", 300, 100, 0.70, "high_var"),
    # Sweep 1: Sample size n (learning curve & QDA n_c <= d regime)
    SyntheticRegime("n_60", "sample_size", 60, 100, 0.70, "high_var"),
    SyntheticRegime("n_150", "sample_size", 150, 100, 0.70, "high_var"),
    SyntheticRegime("n_800", "sample_size", 800, 100, 0.70, "high_var"),
    # Sweep 2: Feature dimension d
    SyntheticRegime("d_20", "dimension", 300, 20, 0.70, "high_var"),
    SyntheticRegime("d_300", "dimension", 300, 300, 0.70, "high_var"),
    # Sweep 3: Share of irrelevant noise features
    SyntheticRegime("noise_00", "noise_share", 300, 100, 0.00, "high_var"),
    SyntheticRegime("noise_50", "noise_share", 300, 100, 0.50, "high_var"),
    SyntheticRegime("noise_80", "noise_share", 300, 100, 0.80, "high_var"),
    SyntheticRegime("noise_95", "noise_share", 300, 100, 0.95, "high_var"),
    # Sweep 4: Signal alignment (high-variance vs. low-variance directions)
    SyntheticRegime("low_var_noise70", "signal_alignment", 300, 100, 0.70, "low_var"),
    SyntheticRegime("low_var_noise00", "signal_alignment", 300, 100, 0.00, "low_var"),
]

# ---------------------------------------------------------------------------
# Preprocessing Variants & Classifier Hyperparameter Grids
# ---------------------------------------------------------------------------
PREPROCESSORS: list[str] = [
    "none",       # No-PCA baseline (StandardScaler only)
    "pca_95",     # PCA retaining 95% explained variance
    "pca_cv",     # PCA with n_components tuned in inner CV
    "lda_proj",   # Supervised LDA projection reference (up to C-1 dims)
]

# Candidate PCA component fractions relative to min(n_train_inner, d)
# Resolved dynamically per fold so n_components never exceeds matrix rank.
PCA_CV_FRACTIONS: list[float] = [0.05, 0.15, 0.30, 0.50, 0.75]
PCA_VARIANCE_RULE: float = 0.95

# Classifier hyperparameter search spaces (matched compact budgets for fairness)
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "majority": {},
    "lda": {
        "clf__shrinkage": ["auto", 0.0, 0.1, 0.5],
    },
    "qda_unreg": {
        # Explicit unregularized baseline to record singular/ill-conditioned cases
        "clf__reg_param": [0.0],
    },
    "qda_reg": {
        "clf__reg_param": [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
    },
    "knn": {
        "clf__n_neighbors": [3, 7, 15, 25],
        "clf__metric": ["euclidean", "manhattan"],
    },
    "mlp": {
        "clf__hidden_layer_sizes": [(32,), (64,)],
        "clf__alpha": [1e-4, 1e-2, 1e-1],
    },
}

MLP_FIXED_KWARGS: dict = {
    "activation": "relu",
    "solver": "adam",
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 10,
    "max_iter": 250,
}