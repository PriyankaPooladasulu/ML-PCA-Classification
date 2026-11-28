"""Automated dataset loaders for UCI HAR (subject-grouped) and Madelon."""

from dataclasses import dataclass
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder

from src.config import DATA_DIR

HAR_URLS = [
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
]

HAR_CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


@dataclass
class DatasetBundle:
    """Unified container for real and synthetic classification datasets."""

    name: str
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None = None
    class_names: list[str] | None = None


def _find_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not locate {filename} inside {root}")
    return matches[0]


def load_har(data_dir: Path = DATA_DIR) -> DatasetBundle:
    """Load full UCI HAR dataset (10,299 x 561, 6 classes, 30 subjects).

    Merges the original train and test files while preserving subject IDs so
    outer cross-validation can perform repeated subject-grouped splits without
    window-level leakage across folds.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "har_cache.npz"

    if cache_path.exists():
        cached = np.load(cache_path)
        return DatasetBundle(
            name="uci_har",
            X=cached["X"],
            y=cached["y"],
            groups=cached["groups"],
            class_names=HAR_CLASS_NAMES,
        )

    har_dir = data_dir / "uci_har_raw"
    har_dir.mkdir(parents=True, exist_ok=True)
    outer_zip = har_dir / "har_download.zip"

    if not any(har_dir.rglob("X_train.txt")):
        last_err: Exception | None = None
        for url in HAR_URLS:
            try:
                print(f"[HAR] Downloading from {url} ...")
                urllib.request.urlretrieve(url, outer_zip)
                with zipfile.ZipFile(outer_zip, "r") as zf:
                    zf.extractall(har_dir)
                # UCI static archive wraps the dataset in a nested zip file
                for nested_zip in har_dir.rglob("*.zip"):
                    if nested_zip != outer_zip:
                        with zipfile.ZipFile(nested_zip, "r") as nzf:
                            nzf.extractall(har_dir)
                if any(har_dir.rglob("X_train.txt")):
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        else:
            raise RuntimeError(f"Failed to download UCI HAR: {last_err}")

    X_train = np.loadtxt(_find_file(har_dir, "X_train.txt"), dtype=np.float64)
    y_train = np.loadtxt(_find_file(har_dir, "y_train.txt"), dtype=np.int64)
    s_train = np.loadtxt(_find_file(har_dir, "subject_train.txt"), dtype=np.int64)

    X_test = np.loadtxt(_find_file(har_dir, "X_test.txt"), dtype=np.float64)
    y_test = np.loadtxt(_find_file(har_dir, "y_test.txt"), dtype=np.int64)
    s_test = np.loadtxt(_find_file(har_dir, "subject_test.txt"), dtype=np.int64)

    X = np.vstack([X_train, X_test])
    # Map original labels 1..6 -> 0..5
    y = np.concatenate([y_train, y_test]) - 1
    groups = np.concatenate([s_train, s_test])

    np.savez_compressed(cache_path, X=X, y=y, groups=groups)
    return DatasetBundle(
        name="uci_har",
        X=X,
        y=y,
        groups=groups,
        class_names=HAR_CLASS_NAMES,
    )

MADELON_UCI_ZIP = "https://archive.ics.uci.edu/static/public/171/madelon.zip"


def load_madelon(data_dir: Path = DATA_DIR) -> DatasetBundle:
    """Load labeled UCI Madelon benchmark (2,600 x 500, 2 balanced classes)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "madelon_cache.npz"

    if cache_path.exists():
        cached = np.load(cache_path)
        return DatasetBundle(
            name="madelon",
            X=cached["X"],
            y=cached["y"],
            groups=None,
            class_names=["class_0", "class_1"],
        )

    try:
        print("[Madelon] Fetching from OpenML (data_id=1485, liac-arff) ...")
        raw = fetch_openml(data_id=1485, as_frame=False, parser="liac-arff")
        X = np.asarray(raw.data, dtype=np.float64)
        y_raw = np.asarray(raw.target)
    except Exception as openml_err:  # noqa: BLE001
        print(f"[Madelon] OpenML failed ({openml_err}); downloading UCI archive ...")
        mad_dir = data_dir / "madelon_raw"
        mad_dir.mkdir(parents=True, exist_ok=True)
        zip_path = mad_dir / "madelon.zip"
        urllib.request.urlretrieve(MADELON_UCI_ZIP, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(mad_dir)
        X_tr = np.loadtxt(_find_file(mad_dir, "madelon_train.data"), dtype=np.float64)
        y_tr = np.loadtxt(_find_file(mad_dir, "madelon_train.labels"), dtype=np.int64)
        X_va = np.loadtxt(_find_file(mad_dir, "madelon_valid.data"), dtype=np.float64)
        y_va = np.loadtxt(_find_file(mad_dir, "madelon_valid.labels"), dtype=np.int64)
        X = np.vstack([X_tr, X_va])
        y_raw = np.concatenate([y_tr, y_va])

    le = LabelEncoder()
    y = le.fit_transform(y_raw).astype(np.int64)

    np.savez_compressed(cache_path, X=X, y=y)
    return DatasetBundle(
        name="madelon",
        X=X,
        y=y,
        groups=None,
        class_names=["class_0", "class_1"],
    )
if __name__ == "__main__":
    for loader in (load_har, load_madelon):
        ds = loader()
        counts = np.bincount(ds.y).tolist()
        n_nans = int(np.isnan(ds.X).sum())
        group_info = (
            f" | subjects={len(np.unique(ds.groups))}" if ds.groups is not None else ""
        )
        print(
            f"{ds.name:8s} | X={ds.X.shape} | classes={counts} | NaNs={n_nans}{group_info}"
        )