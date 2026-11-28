"""Leakage-free scikit-learn pipelines and QDA singularity diagnostics."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    INNER_CV_SPLITS,
    MLP_FIXED_KWARGS,
    PARAM_GRIDS,
    PCA_CV_FRACTIONS,
    PCA_VARIANCE_RULE,
    QDA_COND_THRESHOLD,
)


class SafeLDAProjection(BaseEstimator, TransformerMixin):
    """Supervised LDA projection (up to C-1 dims) with shrinkage & SVD fallback."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SafeLDAProjection":
        try:
            lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
            lda.fit(X, y)
        except (np.linalg.LinAlgError, ValueError):
            lda = LinearDiscriminantAnalysis(solver="svd")
            lda.fit(X, y)
        self.lda_ = lda
        self.n_components_ = int(self.lda_.transform(X[:1]).shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.lda_.transform(X)


def get_pca_k_candidates(
    n_train_samples: int,
    n_features: int,
    inner_splits: int = INNER_CV_SPLITS,
) -> list[int]:
    """Build valid integer PCA component counts safe for every inner CV fold."""
    min_inner_n = int(np.floor(n_train_samples * (inner_splits - 1) / inner_splits))
    max_k = max(1, min(min_inner_n, n_features) - 1)

    candidates = set()
    for frac in PCA_CV_FRACTIONS:
        k = int(round(frac * max_k))
        k = max(2 if max_k >= 2 else 1, min(k, max_k))
        candidates.add(k)

    if max_k >= 2:
        candidates.add(min(5, max_k))
    return sorted(candidates)


def build_pipeline(preprocessor: str, clf_name: str, seed: int) -> Pipeline:
    """Create a strictly leakage-free preprocessing + classifier Pipeline."""
    if preprocessor == "none":
        prep_step: Any = "passthrough"
    elif preprocessor == "pca_95":
        prep_step = PCA(
            n_components=PCA_VARIANCE_RULE,
            svd_solver="full",
            random_state=seed,
        )
    elif preprocessor == "pca_cv":
        prep_step = PCA(svd_solver="full", random_state=seed)
    elif preprocessor == "lda_proj":
        prep_step = SafeLDAProjection()
    else:
        raise ValueError(f"Unknown preprocessor: {preprocessor}")

    if clf_name == "majority":
        clf: Any = DummyClassifier(strategy="most_frequent")
    elif clf_name == "lda":
        clf = LinearDiscriminantAnalysis(solver="lsqr")
    elif clf_name == "qda_unreg":
        clf = QuadraticDiscriminantAnalysis(solver="svd", reg_param=0.0)
    elif clf_name == "qda_reg":
        clf = QuadraticDiscriminantAnalysis(solver="eigen")
    elif clf_name == "knn":
        clf = KNeighborsClassifier()
    elif clf_name == "mlp":
        clf = MLPClassifier(random_state=seed, **MLP_FIXED_KWARGS)
    else:
        raise ValueError(f"Unknown classifier: {clf_name}")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("prep", prep_step),
            ("clf", clf),
        ]
    )


def build_param_grid(
    preprocessor: str,
    clf_name: str,
    n_train_samples: int,
    n_features: int,
    inner_splits: int = INNER_CV_SPLITS,
) -> dict[str, list[Any]]:
    """Return the inner-CV hyperparameter grid adapted to fold dimensions."""
    grid: dict[str, list[Any]] = {
        k: list(v) for k, v in PARAM_GRIDS[clf_name].items()
    }

    min_inner_n = int(np.floor(n_train_samples * (inner_splits - 1) / inner_splits))
    if "clf__n_neighbors" in grid:
        valid_k = [k for k in grid["clf__n_neighbors"] if k <= max(1, min_inner_n - 1)]
        grid["clf__n_neighbors"] = valid_k or [1]

    if preprocessor == "pca_cv":
        grid["prep__n_components"] = get_pca_k_candidates(
            n_train_samples=n_train_samples,
            n_features=n_features,
            inner_splits=inner_splits,
        )

    return grid


def get_retained_components(fitted_pipeline: Pipeline, n_features_in: int) -> int:
    """Return the dimensionality entering the final classifier step."""
    prep = fitted_pipeline.named_steps["prep"]
    if prep == "passthrough":
        return int(n_features_in)
    if hasattr(prep, "n_components_"):
        return int(prep.n_components_)
    return int(n_features_in)


def inspect_qda_covariances(
    pipeline_or_prep: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    fitted: bool = True,
    cond_threshold: float = QDA_COND_THRESHOLD,
) -> dict[str, Any]:
    """Compute per-class covariance conditioning right before the QDA classifier.

    Works both when QDA succeeded (fitted=True) and when unregularized QDA
    failed due to singular class covariances (fitted=False, fits scaler+prep only).
    """
    prep_only = (
        pipeline_or_prep[:-1]
        if "clf" in pipeline_or_prep.named_steps
        else pipeline_or_prep
    )
    if fitted:
        Z_train = prep_only.transform(X_train)
    else:
        prep_clone = clone(prep_only)
        Z_train = prep_clone.fit_transform(X_train, y_train)

    p = int(Z_train.shape[1])
    classes = np.unique(y_train)
    min_nc = int(min(np.sum(y_train == cls) for cls in classes))
    n_c_le_p = bool(min_nc <= p)

    rank_deficient = False
    min_eig_global = np.inf
    max_cond_global = 1.0

    for cls in classes:
        Z_c = Z_train[y_train == cls]
        n_c = Z_c.shape[0]
        if n_c <= 1:
            rank_deficient = True
            min_eig_global = 0.0
            max_cond_global = np.inf
            continue

        cov = np.atleast_2d(np.cov(Z_c, rowvar=False, ddof=1))
        eigs = np.linalg.eigvalsh(cov)
        eigs = np.maximum(eigs, 0.0)

        tol = max(cov.shape) * np.finfo(np.float64).eps * max(float(eigs[-1]), 1.0)
        rank = int(np.sum(eigs > tol))

        min_eig_global = min(min_eig_global, float(eigs[0]))
        if rank < p or eigs[0] <= tol:
            rank_deficient = True
            max_cond_global = np.inf
        else:
            cond = float(eigs[-1] / eigs[0])
            max_cond_global = max(max_cond_global, cond)

    is_singular = bool(
        n_c_le_p or rank_deficient or (max_cond_global > cond_threshold)
    )

    return {
        "p_entering_qda": p,
        "min_class_n": min_nc,
        "qda_nc_le_p": n_c_le_p,
        "qda_rank_deficient": rank_deficient,
        "qda_min_eig": float(min_eig_global),
        "qda_max_cond": float(max_cond_global),
        "qda_is_singular": is_singular,
    }


if __name__ == "__main__":
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from src.config import PREPROCESSORS, SYNTHETIC_REGIMES
    from src.synthetic_data import generate_synthetic_dataset

    # Stress-test every preprocessor x classifier on the hardest small-n regime (n=60, d=100)
    hard_regime = next(r for r in SYNTHETIC_REGIMES if r.name == "n_60")
    ds = generate_synthetic_dataset(hard_regime, seed=42)
    X_tr, X_te, y_tr, y_te = train_test_split(
        ds.X, ds.y, test_size=0.25, stratify=ds.y, random_state=42
    )

    print(f"Stress-testing on {ds.name} | X_tr={X_tr.shape}, X_te={X_te.shape}\n")
    classifiers = ["majority", "lda", "qda_unreg", "qda_reg", "knn", "mlp"]

    for prep in PREPROCESSORS:
        for clf_name in classifiers:
            if clf_name == "majority" and prep != "none":
                continue
            pipe = build_pipeline(prep, clf_name, seed=42)
            grid = build_param_grid(prep, clf_name, X_tr.shape[0], X_tr.shape[1])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if grid:
                        cv = StratifiedKFold(
                            n_splits=INNER_CV_SPLITS, shuffle=True, random_state=42
                        )
                        search = GridSearchCV(
                            pipe,
                            param_grid=grid,
                            scoring="f1_macro",
                            cv=cv,
                            n_jobs=1,
                            error_score=np.nan,
                        )
                        search.fit(X_tr, y_tr)
                        if not np.isfinite(search.best_score_):
                            raise np.linalg.LinAlgError("All inner CV candidates failed")
                        best_pipe = search.best_estimator_
                    else:
                        pipe.fit(X_tr, y_tr)
                        best_pipe = pipe

                    y_pred = best_pipe.predict(X_te)
                    f1 = f1_score(y_te, y_pred, average="macro")
                    k_ret = get_retained_components(best_pipe, X_tr.shape[1])

                    extra = ""
                    if clf_name.startswith("qda"):
                        diag = inspect_qda_covariances(best_pipe, X_tr, y_tr, fitted=True)
                        shrink = getattr(best_pipe.named_steps["clf"], "shrinkage", None)
                        extra = (
                            f" | singular={diag['qda_is_singular']}"
                            f" | nc<=p={diag['qda_nc_le_p']}"
                            f" | shrink={shrink}"
                        )
                    print(f"{prep:8s} + {clf_name:9s} | k={k_ret:3d} | F1={f1:.3f}{extra}")

                except (np.linalg.LinAlgError, ValueError):
                    diag = inspect_qda_covariances(pipe, X_tr, y_tr, fitted=False)
                    print(
                        f"{prep:8s} + {clf_name:9s} | k={diag['p_entering_qda']:3d} "
                        f"| F1= FAIL | singular={diag['qda_is_singular']} "
                        f"| nc<=p={diag['qda_nc_le_p']} (LinAlgError)"
                    )