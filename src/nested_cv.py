"""Leakage-free nested cross-validation engine with QDA & timing diagnostics."""
from __future__ import annotations
import tempfile
from threadpoolctl import threadpool_limits

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
)

import src.config as cfg
from src.data_loaders import DatasetBundle, load_har, load_madelon
from src.models import (
    build_param_grid,
    build_pipeline,
    get_retained_components,
    inspect_qda_covariances,
)
from src.synthetic_data import generate_synthetic_dataset

OUTER_CV_SPLITS: int = int(getattr(cfg, "OUTER_CV_SPLITS", 5))
INNER_CV_SPLITS: int = int(getattr(cfg, "INNER_CV_SPLITS", 3))
DEFAULT_SEEDS: list[int] = list(
    getattr(cfg, "SEEDS", getattr(cfg, "RANDOM_SEEDS", [42, 43, 44, 45, 46]))
)
CLASSIFIERS: list[str] = list(
    getattr(
        cfg,
        "CLASSIFIERS",
        ["majority", "lda", "qda_unreg", "qda_reg", "knn", "mlp"],
    )
)
PREPROCESSORS: list[str] = list(cfg.PREPROCESSORS)


def _make_splitter(
    has_groups: bool, n_splits: int, seed: int
) -> StratifiedGroupKFold | StratifiedKFold:
    """Use group-aware splits for subject-grouped data (UCI HAR) to prevent leakage."""
    if has_groups:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _safe_prob_metrics(
    fitted_pipe: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    all_classes: np.ndarray,
) -> tuple[float, float]:
    """Compute ROC-AUC (binary or macro OvR) and log-loss when probabilities exist."""
    if not hasattr(fitted_pipe, "predict_proba"):
        return np.nan, np.nan

    try:
        proba = fitted_pipe.predict_proba(X_test)
        if not np.all(np.isfinite(proba)):
            return np.nan, np.nan

        # Align probability columns if an inner fold missed a rare class
        clf_classes = getattr(fitted_pipe, "classes_", all_classes)
        if len(clf_classes) != len(all_classes):
            aligned = np.zeros((proba.shape[0], len(all_classes)), dtype=np.float64)
            for idx, cls in enumerate(clf_classes):
                col = int(np.where(all_classes == cls)[0][0])
                aligned[:, col] = proba[:, idx]
            proba = aligned

        ll = float(log_loss(y_test, proba, labels=all_classes))
        if len(all_classes) == 2:
            auc = float(roc_auc_score(y_test, proba[:, 1]))
        else:
            auc = float(
                roc_auc_score(
                    y_test,
                    proba,
                    multi_class="ovr",
                    average="macro",
                    labels=all_classes,
                )
            )
        return auc, ll
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


def _empty_qda_diag() -> dict[str, Any]:
    return {
        "p_entering_qda": np.nan,
        "min_class_n": np.nan,
        "qda_nc_le_p": False,
        "qda_rank_deficient": False,
        "qda_min_eig": np.nan,
        "qda_max_cond": np.nan,
        "qda_is_singular": False,
    }


def _evaluate_single_fold(
    dataset_name: str,
    dataset_type: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    all_classes: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    outer_fold: int,
    prep: str,
    clf_name: str,
    inner_splits: int,
) -> dict[str, Any]:
    """Fit inner-CV tuned pipeline on one outer fold and score on held-out test fold."""
    # Prevent BLAS oversubscription inside parallel workers
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    g_tr = groups[train_idx] if groups is not None else None
    has_groups = groups is not None

    pipe = build_pipeline(prep, clf_name, seed=seed)
    grid = build_param_grid(
        prep, clf_name, X_tr.shape[0], X_tr.shape[1], inner_splits=inner_splits
    )

    row: dict[str, Any] = {
        "dataset": dataset_name,
        "dataset_type": dataset_type,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(all_classes)),
        "seed": int(seed),
        "outer_fold": int(outer_fold),
        "preprocessor": prep,
        "classifier": clf_name,
        "fit_failed": False,
        "error_msg": "",
        "macro_f1": np.nan,
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "roc_auc_ovr": np.nan,
        "log_loss": np.nan,
        "k_retained": np.nan,
        "dim_ratio": np.nan,
        "inner_cv_f1": np.nan,
        "best_params": "{}",
        "fit_time_sec": np.nan,
        "pred_time_sec": np.nan,
    }
    row.update(_empty_qda_diag())

    t0 = time.perf_counter()
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir,
        threadpool_limits(limits=1),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        try:
            if grid:
                # Cache scaler + PCA/LDA outputs across classifier hyperparameters
                pipe.set_params(memory=tmpdir)
                inner_cv = _make_splitter(
                    has_groups=has_groups, n_splits=inner_splits, seed=seed + outer_fold
                )
                search = GridSearchCV(
                    estimator=pipe,
                    param_grid=grid,
                    scoring="f1_macro",
                    cv=inner_cv,
                    n_jobs=1,
                    refit=True,
                    error_score=np.nan,
                )
                if has_groups:
                    search.fit(X_tr, y_tr, groups=g_tr)
                else:
                    search.fit(X_tr, y_tr)

                if not np.isfinite(search.best_score_):
                    raise np.linalg.LinAlgError("All inner-CV candidates failed")

                best_pipe = search.best_estimator_
                row["inner_cv_f1"] = float(search.best_score_)
                row["best_params"] = json.dumps(search.best_params_, sort_keys=True)
            else:
                pipe.fit(X_tr, y_tr)
                best_pipe = pipe

            row["fit_time_sec"] = float(time.perf_counter() - t0)

            t_pred = time.perf_counter()
            y_pred = best_pipe.predict(X_te)
            row["pred_time_sec"] = float(time.perf_counter() - t_pred)

            row["macro_f1"] = float(
                f1_score(y_te, y_pred, average="macro", zero_division=0)
            )
            row["accuracy"] = float(accuracy_score(y_te, y_pred))
            row["balanced_accuracy"] = float(balanced_accuracy_score(y_te, y_pred))

            auc, ll = _safe_prob_metrics(best_pipe, X_te, y_te, all_classes)
            row["roc_auc_ovr"] = auc
            row["log_loss"] = ll

            k_ret = get_retained_components(best_pipe, X_tr.shape[1])
            row["k_retained"] = int(k_ret)
            row["dim_ratio"] = float(k_ret / X_tr.shape[1])

            if clf_name.startswith("qda"):
                row.update(inspect_qda_covariances(best_pipe, X_tr, y_tr, fitted=True))

        except (np.linalg.LinAlgError, ValueError) as exc:
            row["fit_failed"] = True
            row["error_msg"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            row["fit_time_sec"] = float(time.perf_counter() - t0)

            if clf_name.startswith("qda"):
                try:
                    diag = inspect_qda_covariances(pipe, X_tr, y_tr, fitted=False)
                    row.update(diag)
                    row["k_retained"] = int(diag["p_entering_qda"])
                    row["dim_ratio"] = float(diag["p_entering_qda"] / X_tr.shape[1])
                except Exception:  # noqa: BLE001
                    pass

    return row


def run_dataset_experiment(
    dataset_name: str,
    dataset_type: str,
    seeds: list[int] = DEFAULT_SEEDS,
    outer_splits: int = OUTER_CV_SPLITS,
    inner_splits: int = INNER_CV_SPLITS,
    n_jobs: int = -1,
    bundle_fixed: DatasetBundle | None = None,
    regime: Any | None = None,
) -> pd.DataFrame:
    """Run repeated nested CV for one real dataset or one synthetic regime."""
    if bundle_fixed is None and regime is None:
        raise ValueError("Provide either bundle_fixed (real) or regime (synthetic).")

    pairs: list[tuple[str, str]] = []
    for prep in PREPROCESSORS:
        for clf_name in CLASSIFIERS:
            if clf_name == "majority" and prep != "none":
                continue
            pairs.append((prep, clf_name))

    tasks = []
    for seed in seeds:
        ds = (
            bundle_fixed
            if bundle_fixed is not None
            else generate_synthetic_dataset(regime, seed=seed)
        )
        all_classes = np.unique(ds.y)
        outer_cv = _make_splitter(
            has_groups=ds.groups is not None, n_splits=outer_splits, seed=seed
        )
        splits = list(outer_cv.split(ds.X, ds.y, ds.groups))

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            for prep, clf_name in pairs:
                tasks.append(
                    delayed(_evaluate_single_fold)(
                        dataset_name=dataset_name,
                        dataset_type=dataset_type,
                        X=ds.X,
                        y=ds.y,
                        groups=ds.groups,
                        all_classes=all_classes,
                        train_idx=tr_idx,
                        test_idx=te_idx,
                        seed=seed,
                        outer_fold=fold_idx,
                        prep=prep,
                        clf_name=clf_name,
                        inner_splits=inner_splits,
                    )
                )

    rows = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(tasks)
    return pd.DataFrame(rows)


def get_experiment_catalog() -> list[tuple[str, str, Any]]:
    """Return ordered list of (dataset_name, dataset_type, payload) to run."""
    catalog: list[tuple[str, str, Any]] = []
    for regime in cfg.SYNTHETIC_REGIMES:
        catalog.append((f"synth_{regime.name}", "synthetic", regime))
    catalog.append(("madelon", "real", load_madelon))
    catalog.append(("uci_har", "real", load_har))
    return catalog