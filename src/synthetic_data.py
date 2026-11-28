"""Parametric Gaussian synthetic benchmark generator for DS 8002."""

import numpy as np

from src.config import SYNTHETIC_REGIMES, SyntheticRegime
from src.data_loaders import DatasetBundle


def _random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a Haar-distributed random orthogonal matrix Q of shape (dim, dim)."""
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs


def _class_centers_2d(n_classes: int, radius: float) -> np.ndarray:
    """Place class means evenly on a 2D circle of given radius."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_classes, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def generate_synthetic_dataset(regime: SyntheticRegime, seed: int) -> DatasetBundle:
    """Generate a controlled multi-class Gaussian dataset for a given regime.

    Signal structure is rotated within the structured block via a random
    orthogonal matrix so every feature has comparable marginal variance.
    Consequently, StandardScaler preserves the relative eigenspectrum:
      - high_var: class-discriminative axes dominate the top PCs (with mild
        class-specific covariance scaling so QDA has genuine quadratic signal).
      - low_var: high-variance class-independent nuisance factors dominate the
        top PCs while high-SNR class-discriminative axes sit in the bottom PCs.
    """
    rng = np.random.default_rng(seed)
    n = regime.n_samples
    d = regime.n_features
    c = regime.n_classes

    # Balanced class labels shuffled deterministically
    base_counts = [n // c + (1 if i < (n % c) else 0) for i in range(c)]
    y = np.concatenate([np.full(cnt, cls, dtype=np.int64) for cls, cnt in enumerate(base_counts)])
    rng.shuffle(y)

    # Number of structured vs. pure i.i.d. noise features
    d_sig = max(5, int(round((1.0 - regime.noise_share) * d)))
    d_sig = min(d_sig, d)
    d_noise = d - d_sig

    Z_sig = np.zeros((n, d_sig), dtype=np.float64)

    if regime.signal_alignment == "high_var":
        # 2 discriminative axes carry large total variance + mild heteroscedasticity
        centers = _class_centers_2d(c, radius=2.6)
        class_scales = np.linspace(0.75, 1.35, c)
        for cls in range(c):
            mask = y == cls
            Z_sig[mask, :2] = (
                centers[cls]
                + rng.normal(0.0, 1.05 * class_scales[cls], size=(mask.sum(), 2))
            )
        if d_sig > 2:
            # Low-variance correlated background inside the signal block
            Z_sig[:, 2:] = rng.normal(0.0, 0.35, size=(n, d_sig - 2))

    elif regime.signal_alignment == "low_var":
        # High-variance class-independent nuisance factors dominate top PCs
        n_nuis = max(2, min(10, d_sig // 4))
        Z_sig[:, :n_nuis] = rng.normal(0.0, 3.5, size=(n, n_nuis))

        # Middle isotropic background directions
        n_mid = d_sig - n_nuis - 2
        if n_mid > 0:
            Z_sig[:, n_nuis : n_nuis + n_mid] = rng.normal(0.0, 1.0, size=(n, n_mid))

        # Bottom 2 directions: small total variance, but high SNR separation
        centers = _class_centers_2d(c, radius=0.45)
        class_scales = np.linspace(0.8, 1.25, c)
        for cls in range(c):
            mask = y == cls
            Z_sig[mask, -2:] = (
                centers[cls]
                + rng.normal(0.0, 0.20 * class_scales[cls], size=(mask.sum(), 2))
            )
    else:
        raise ValueError(f"Unknown signal_alignment: {regime.signal_alignment}")

    # Orthogonal rotation mixes eigen-directions uniformly across the signal block
    Q = _random_orthogonal(d_sig, rng)
    X_sig = Z_sig @ Q.T

    if d_noise > 0:
        X_noise = rng.standard_normal((n, d_noise))
        X = np.hstack([X_sig, X_noise])
    else:
        X = X_sig

    # Randomly permute columns so feature index carries no positional cue
    col_perm = rng.permutation(d)
    X = X[:, col_perm]

    return DatasetBundle(
        name=f"synth_{regime.name}",
        X=X,
        y=y,
        groups=None,
        class_names=[f"class_{i}" for i in range(c)],
    )


if __name__ == "__main__":
    from sklearn.decomposition import PCA
    from sklearn.feature_selection import f_classif
    from sklearn.preprocessing import StandardScaler

    print(
        f"{'Regime':18s} | {'Shape':10s} | {'Top5 PC F-stat':14s} | {'Bot5 PC F-stat':14s}"
    )
    print("-" * 66)
    for reg in SYNTHETIC_REGIMES:
        ds = generate_synthetic_dataset(reg, seed=42)
        X_std = StandardScaler().fit_transform(ds.X)
        Z = PCA().fit_transform(X_std)
        f_vals, _ = f_classif(Z, ds.y)
        top5 = float(np.mean(f_vals[:5]))
        bot5 = float(np.mean(f_vals[-5:]))
        print(
            f"{reg.name:18s} | {str(ds.X.shape):10s} | {top5:14.2f} | {bot5:14.2f}"
        )