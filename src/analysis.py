from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PAIRWISE_COMPARISONS: list[tuple[str, str]] = [
    ("pca_cv", "none"),
    ("pca_95", "none"),
    ("lda_proj", "none"),
    ("pca_cv", "pca_95"),
]


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (np.nan_to_num(x[1], nan=1.0), x[0]))
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if np.isnan(p):
            adjusted[orig_idx] = np.nan
            continue
        raw_adj = (m - rank) * p
        running_max = max(running_max, raw_adj)
        adjusted[orig_idx] = min(running_max, 1.0)
    return adjusted


def paired_wilcoxon_stats(a: np.ndarray, b: np.ndarray) -> tuple[int, float, float, float, float]:
    """Compute n_pairs, median_diff (a - b), W statistic, raw p-value, and rank-biserial r."""
    mask = np.isfinite(a) & np.isfinite(b)
    a_c = a[mask]
    b_c = b[mask]
    n_pairs = int(len(a_c))
    if n_pairs == 0:
        return 0, np.nan, np.nan, np.nan, np.nan

    diffs = a_c - b_c
    med_diff = float(np.median(diffs))
    non_zero = diffs[diffs != 0]
    if len(non_zero) == 0:
        return n_pairs, 0.0, 0.0, 1.0, 0.0

    stat, p_val = wilcoxon(a_c, b_c, alternative="two-sided", zero_method="wilcox")
    ranks = pd.Series(np.abs(non_zero)).rank().to_numpy()
    w_plus = float(np.sum(ranks[non_zero > 0]))
    w_minus = float(np.sum(ranks[non_zero < 0]))
    denom = w_plus + w_minus
    r_rb = float((w_plus - w_minus) / denom) if denom > 0 else np.nan
    return n_pairs, med_diff, float(stat), float(p_val), r_rb


def run_pairwise_tests(df: pd.DataFrame, metric: str = "macro_f1") -> pd.DataFrame:
    key_cols = ["seed", "outer_fold"]
    records: list[dict] = []

    for (dataset, dataset_type, classifier), grp in df.groupby(
        ["dataset", "dataset_type", "classifier"], dropna=False
    ):
        piv = grp.pivot(index=key_cols, columns="preprocessor", values=metric)
        for prep_a, prep_b in PAIRWISE_COMPARISONS:
            if prep_a not in piv.columns or prep_b not in piv.columns:
                continue
            n_pairs, med_diff, stat, p_raw, r_rb = paired_wilcoxon_stats(
                piv[prep_a].to_numpy(dtype=float),
                piv[prep_b].to_numpy(dtype=float),
            )
            records.append(
                {
                    "dataset": dataset,
                    "dataset_type": dataset_type,
                    "classifier": classifier,
                    "comparison": f"{prep_a}_vs_{prep_b}",
                    "prep_a": prep_a,
                    "prep_b": prep_b,
                    "metric": metric,
                    "n_pairs": n_pairs,
                    "median_diff": med_diff,
                    "wilcoxon_stat": stat,
                    "p_raw": p_raw,
                    "rank_biserial_r": r_rb,
                }
            )

    res = pd.DataFrame(records)
    if res.empty:
        return res

    res["p_holm"] = np.nan
    for _, idx in res.groupby("comparison").groups.items():
        p_slice = res.loc[idx, "p_raw"].tolist()
        res.loc[idx, "p_holm"] = holm_bonferroni(p_slice)

    res["sig_05"] = res["p_holm"] < 0.05
    res["sig_01"] = res["p_holm"] < 0.01
    return res


def run_summary_tables(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    agg_spec: dict[str, tuple[str, str]] = {
        "n_folds": ("macro_f1", "count"),
        "f1_mean": ("macro_f1", "mean"),
        "f1_std": ("macro_f1", "std"),
        "f1_median": ("macro_f1", "median"),
        "acc_mean": ("accuracy", "mean"),
        "bal_acc_mean": ("balanced_accuracy", "mean"),
        "fit_time_mean_s": ("fit_time_sec", "mean"),
        "pred_time_mean_s": ("pred_time_sec", "mean"),
        "fit_fails": ("fit_failed", "sum"),
        "k_ret_mean": ("k_retained", "mean"),
        "dim_ratio_mean": ("dim_ratio", "mean"),
    }
    valid_spec = {k: v for k, v in agg_spec.items() if v[0] in df.columns}
    summary = (
        df.groupby(["dataset", "dataset_type", "n_samples", "n_features", "classifier", "preprocessor"], dropna=False)
        .agg(**valid_spec)
        .reset_index()
    )
    summary.to_csv(out_dir / "summary_metrics.csv", index=False)

    wilcox_df = run_pairwise_tests(df, metric="macro_f1")
    wilcox_df.to_csv(out_dir / "wilcoxon_holm_macro_f1.csv", index=False)

    qda_cols = [
        c
        for c in [
            "fit_failed",
            "p_entering_qda",
            "min_class_n",
            "qda_nc_le_p",
            "qda_rank_deficient",
            "qda_min_eig",
            "qda_max_cond",
            "qda_is_singular",
            "macro_f1",
        ]
        if c in df.columns
    ]
    qda_sub = df[df["classifier"].astype(str).str.startswith("qda") | df["fit_failed"].fillna(False)]
    if not qda_sub.empty and qda_cols:
        qda_diag = (
            qda_sub.groupby(["dataset", "dataset_type", "classifier", "preprocessor"], dropna=False)[qda_cols]
            .agg(["count", "mean", "max"])
        )
        qda_diag.columns = [f"{col}_{stat}" for col, stat in qda_diag.columns]
        qda_diag.reset_index().to_csv(out_dir / "qda_diagnostics.csv", index=False)

    print(f"Saved Stage 5 tables to {out_dir}")
    if not wilcox_df.empty:
        sig_count = int(wilcox_df["sig_05"].fillna(False).sum())
        print(
            f"Pairwise Wilcoxon tests: {len(wilcox_df)} total | "
            f"{sig_count} significant at Holm-Bonferroni p < 0.05"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical analysis for PCA benchmark results.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/full/all_results.csv"),
        help="Path to combined benchmark CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/full/analysis"),
        help="Output directory for statistical tables.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    run_summary_tables(df, args.out_dir)


if __name__ == "__main__":
    main()