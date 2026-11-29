from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PREP_ORDER = ["none", "pca_95", "pca_cv", "lda_proj"]
CLF_ORDER = ["lda", "qda_reg", "qda_unreg", "knn", "mlp"]


def plot_synthetic_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    synth = df[(df["dataset_type"] == "synthetic") & (df["classifier"] != "majority")].copy()
    if synth.empty:
        return

    piv = synth.groupby(["dataset", "classifier", "preprocessor"], dropna=False)["macro_f1"].mean().unstack("preprocessor")
    cols = [c for c in PREP_ORDER if c in piv.columns]
    piv = piv[cols]

    # Order rows cleanly by dataset then classifier
    datasets = sorted(synth["dataset"].unique())
    clfs = [c for c in CLF_ORDER if c in synth["classifier"].unique()]
    row_index = [(d, c) for d in datasets for c in clfs if (d, c) in piv.index]
    piv = piv.loc[row_index]

    fig, ax = plt.subplots(figsize=(8.5, max(8.0, 0.24 * len(piv))))
    data = piv.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap="viridis", vmin=0.15, vmax=1.0)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(piv)))
    ax.set_yticklabels([f"{d} | {c}" for d, c in piv.index], fontsize=7.5)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt = "NaN" if np.isnan(val) else f"{val:.2f}"
            color = "white" if (np.isnan(val) or val < 0.62) else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean Macro-F1")
    ax.set_title("Synthetic Regimes: Mean Macro-F1 Across Preprocessors & Classifiers", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "synthetic_macro_f1_heatmap.png", dpi=300)
    plt.close(fig)


def plot_real_datasets(df: pd.DataFrame, out_dir: Path) -> None:
    real = df[(df["dataset_type"] == "real") & (df["classifier"] != "majority")].copy()
    if real.empty:
        return

    datasets = sorted(real["dataset"].unique())
    clfs = [c for c in CLF_ORDER if c in real["classifier"].unique()]
    preps = [p for p in PREP_ORDER if p in real["preprocessor"].unique()]

    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.8), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    x = np.arange(len(clfs))
    width = 0.8 / max(len(preps), 1)

    for ax, ds in zip(axes, datasets):
        sub = real[real["dataset"] == ds]
        for idx, p in enumerate(preps):
            means = []
            ci95 = []
            for c in clfs:
                vals = sub[(sub["classifier"] == c) & (sub["preprocessor"] == p)]["macro_f1"].dropna().to_numpy()
                if len(vals) == 0:
                    means.append(np.nan)
                    ci95.append(0.0)
                else:
                    means.append(float(np.mean(vals)))
                    ci95.append(float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            offset = (idx - (len(preps) - 1) / 2.0) * width
            ax.bar(x + offset, means, width=width * 0.92, yerr=ci95, capsize=2.5, label=p)

        ax.set_title(f"{ds} (Mean Macro-F1 ± 95% CI)")
        ax.set_xticks(x)
        ax.set_xticklabels(clfs)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Macro-F1")
    axes[-1].legend(title="Preprocessor", loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "real_datasets_macro_f1.png", dpi=300)
    plt.close(fig)


def plot_runtime_vs_dim(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[df["classifier"] != "majority"].copy()
    if sub.empty:
        return

    agg = (
        sub.groupby(["dataset_type", "preprocessor"], dropna=False)[["fit_time_sec", "dim_ratio"]]
        .mean()
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    piv_t = agg.pivot(index="preprocessor", columns="dataset_type", values="fit_time_sec")
    piv_t.loc[[p for p in PREP_ORDER if p in piv_t.index]].plot(kind="bar", ax=axes[0])
    axes[0].set_title("Mean Fit Time per Outer Fold (s)")
    axes[0].set_ylabel("Seconds")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    piv_d = agg.pivot(index="preprocessor", columns="dataset_type", values="dim_ratio")
    piv_d.loc[[p for p in PREP_ORDER if p in piv_d.index]].plot(kind="bar", ax=axes[1])
    axes[1].set_title("Mean Retained Dimension Ratio (k / p)")
    axes[1].set_ylabel("Retained / Original Features")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_dir / "runtime_and_dim_ratio.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark figures.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/full/all_results.csv"),
        help="Path to combined benchmark CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/full/figures"),
        help="Output directory for PNG figures.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    plot_synthetic_heatmap(df, args.out_dir)
    plot_real_datasets(df, args.out_dir)
    plot_runtime_vs_dim(df, args.out_dir)
    print(f"Saved Stage 5 figures to {args.out_dir}")


if __name__ == "__main__":
    main()