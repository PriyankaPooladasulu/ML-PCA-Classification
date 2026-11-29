"""Master experiment runner with checkpointing and smoke-test support."""

from __future__ import annotations
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import time
from pathlib import Path

import pandas as pd

from src.nested_cv import (
    DEFAULT_SEEDS,
    INNER_CV_SPLITS,
    OUTER_CV_SPLITS,
    get_experiment_catalog,
    run_dataset_experiment,
)

SMOKE_DATASETS = {"synth_n_60", "synth_low_var_noise70", "madelon"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run nested-CV PCA vs. No-PCA classification benchmarks."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick end-to-end test: 2 seeds, 3 outer folds, 3 datasets.",
    )
    parser.add_argument(
        "--subset",
        choices=["all", "synthetic", "real"],
        default="all",
        help="Run all datasets, synthetic regimes only, or real benchmarks only.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional explicit list of dataset names (e.g. synth_n_60 madelon).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel worker processes (-1 uses all CPU cores).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run datasets even if checkpoint CSV already exists.",
    )
    parser.add_argument(
            "--n-seeds",
            type=int,
            default=None,
            help="Cap the number of outer CV seeds (e.g., 5 for large real datasets).",
        )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_root = Path("results") / ("smoke" if args.smoke else "full")
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    seeds = DEFAULT_SEEDS[:2] if args.smoke else DEFAULT_SEEDS
    outer_splits = 3 if args.smoke else OUTER_CV_SPLITS
    inner_splits = INNER_CV_SPLITS

    catalog = get_experiment_catalog()
    if args.smoke and args.datasets is None:
        catalog = [item for item in catalog if item[0] in SMOKE_DATASETS]
    else:
        if args.subset != "all":
            catalog = [item for item in catalog if item[1] == args.subset]
        if args.datasets is not None:
            requested = set(args.datasets)
            catalog = [item for item in catalog if item[0] in requested]
    if args.n_seeds is not None:
        seeds = seeds[: args.n_seeds]
    if not catalog:
        raise ValueError("No datasets matched the selected filters.")

    print(
        f"Running {len(catalog)} dataset(s) | seeds={seeds} | "
        f"CV={outer_splits}x{inner_splits} | n_jobs={args.n_jobs} | out={out_root}"
    )

    all_frames: list[pd.DataFrame] = []
    t_global = time.perf_counter()

    for idx, (name, dtype, payload) in enumerate(catalog, start=1):
        ckpt_path = raw_dir / f"{name}.csv"
        if ckpt_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(catalog)}] {name:26s} -> loaded cached {ckpt_path}")
            all_frames.append(pd.read_csv(ckpt_path))
            continue
        print(f"[{idx}/{len(catalog)}] Starting {name}...", flush=True)
        t0 = time.perf_counter()
        if dtype == "real":
            bundle = payload()
            df = run_dataset_experiment(
                dataset_name=name,
                dataset_type=dtype,
                seeds=seeds,
                outer_splits=outer_splits,
                inner_splits=inner_splits,
                n_jobs=args.n_jobs,
                bundle_fixed=bundle,
            )
        else:
            df = run_dataset_experiment(
                dataset_name=name,
                dataset_type=dtype,
                seeds=seeds,
                outer_splits=outer_splits,
                inner_splits=inner_splits,
                n_jobs=args.n_jobs,
                regime=payload,
            )

        df.to_csv(ckpt_path, index=False)
        all_frames.append(df)

        elapsed = time.perf_counter() - t0
        n_fail = int(df["fit_failed"].sum())
        mean_f1 = df.loc[~df["fit_failed"], "macro_f1"].mean()
        print(
            f"[{idx}/{len(catalog)}] {name:26s} -> {len(df):4d} rows | "
            f"mean F1={mean_f1:.3f} | QDA/fit fails={n_fail:3d} | {elapsed:.1f}s"
        )

    master = pd.concat(all_frames, ignore_index=True)
    master_path = out_root / "all_results.csv"
    master.to_csv(master_path, index=False)

    total_min = (time.perf_counter() - t_global) / 60.0
    print(f"\nSaved combined results ({len(master)} rows) -> {master_path} ({total_min:.2f} min)")

    # Compact sanity table
    summary = (
        master.groupby(["dataset", "classifier", "preprocessor"], as_index=False)
        .agg(
            mean_f1=("macro_f1", "mean"),
            fail_rate=("fit_failed", "mean"),
            mean_k=("k_retained", "mean"),
        )
        .pivot_table(
            index=["dataset", "classifier"],
            columns="preprocessor",
            values="mean_f1",
        )
        .round(3)
    )
    print("\nMean Macro-F1 Snapshot:")
    print(summary.to_string())


if __name__ == "__main__":
    main()