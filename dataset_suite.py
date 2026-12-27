"""Load the three DV3 dataset modalities and build fixed logistic games.

OpenML tabular data and the Stanford IMDb review archive are cached under
``data/``. IMDb is represented with a CPU-built TF-IDF plus truncated-SVD
embedding, fitted on its official training split only.
"""
from __future__ import annotations

import tarfile
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


DATA_ROOT = Path(os.environ.get("DV3_DATA_ROOT", "data"))
OPENML_IDS = {"2dplanes": 727, "electricity": 44080}
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
IMDB_ARCHIVE = DATA_ROOT / "imdb" / "aclImdb_v1.tar.gz"
IMDB_EXTRACTED = DATA_ROOT / "imdb" / "aclImdb"
IMDB_CACHE = DATA_ROOT / "processed" / "imdb_tfidf_svd128_seed0_balanced.npz"


@dataclass
class DatasetData:
    name: str
    x_train_pool: object
    y_train_pool: np.ndarray
    x_validation: object
    y_validation: np.ndarray
    x_test: object
    y_test: np.ndarray
    metadata: dict


def _encode_labels(labels):
    _, encoded = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    return encoded.astype(np.int64)


def _openml_data(name: str, cache_dir: Path) -> DatasetData:
    data_id = OPENML_IDS[name]
    bunch = fetch_openml(data_id=data_id, as_frame=False, data_home=str(cache_dir))
    raw_x = np.asarray(bunch.data)
    feature_names = list(bunch.feature_names)
    categorical = set(getattr(bunch, "categories", {}).keys())
    numeric_columns = [i for i, feature in enumerate(feature_names) if feature not in categorical]
    x = np.asarray(raw_x[:, numeric_columns], dtype=np.float32)
    y = _encode_labels(bunch.target)
    valid = np.isfinite(x).all(axis=1)
    x, y = x[valid], y[valid]

    pool, held_x, pool_y, held_y = train_test_split(
        x, y, test_size=0.4, random_state=0, stratify=y
    )
    validation, test, y_validation, y_test = train_test_split(
        held_x, held_y, test_size=0.5, random_state=0, stratify=held_y
    )
    return DatasetData(
        name=name,
        x_train_pool=pool,
        y_train_pool=pool_y,
        x_validation=validation,
        y_validation=y_validation,
        x_test=test,
        y_test=y_test,
        metadata={"source": "OpenML", "openml_data_id": data_id,
                  "features": int(x.shape[1]), "classes": int(len(np.unique(y)))},
    )


def _read_imdb_split(split_dir: Path):
    texts, labels = [], []
    for label, folder in enumerate(("neg", "pos")):
        files = sorted((split_dir / folder).glob("*.txt"))
        texts.extend(path.read_text(encoding="utf-8", errors="replace") for path in files)
        labels.extend([label] * len(files))
    return texts, np.asarray(labels, dtype=np.int64)


def _prepare_imdb():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    IMDB_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not IMDB_ARCHIVE.exists():
        urllib.request.urlretrieve(IMDB_URL, IMDB_ARCHIVE)
    verified = IMDB_EXTRACTED / ".verified"
    if not verified.exists():
        with tempfile.TemporaryDirectory(prefix="imdb-extract-",
                                         dir=IMDB_EXTRACTED.parent) as temp_dir:
            with tarfile.open(IMDB_ARCHIVE, "r:gz") as archive:
                archive.extractall(temp_dir, filter="data")
            extracted = Path(temp_dir) / "aclImdb"
            expected_counts = {
                "train/neg": 12500,
                "train/pos": 12500,
                "test/neg": 12500,
                "test/pos": 12500,
            }
            actual_counts = {
                split: sum(1 for _ in (extracted / split).glob("*.txt"))
                for split in expected_counts
            }
            if actual_counts != expected_counts:
                raise RuntimeError(f"Incomplete IMDb archive extraction: {actual_counts}")
            if IMDB_EXTRACTED.exists():
                shutil.rmtree(IMDB_EXTRACTED)
            extracted.rename(IMDB_EXTRACTED)
            verified.write_text("verified 50,000 labeled reviews\n", encoding="utf-8")

    train_text, train_y = _read_imdb_split(IMDB_EXTRACTED / "train")
    held_text, held_y = _read_imdb_split(IMDB_EXTRACTED / "test")
    validation_text, test_text, validation_y, test_y = train_test_split(
        held_text, held_y, test_size=0.5, random_state=0, stratify=held_y
    )

    vectorizer = TfidfVectorizer(max_features=8000, min_df=3, max_df=0.95,
                                 stop_words="english", sublinear_tf=True,
                                 dtype=np.float32)
    train_sparse = vectorizer.fit_transform(train_text)
    validation_sparse = vectorizer.transform(validation_text)
    test_sparse = vectorizer.transform(test_text)
    svd = TruncatedSVD(n_components=128, n_iter=5, random_state=0)
    x_train = svd.fit_transform(train_sparse).astype(np.float32)
    x_validation = svd.transform(validation_sparse).astype(np.float32)
    x_test = svd.transform(test_sparse).astype(np.float32)

    IMDB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(IMDB_CACHE, x_train=x_train, y_train=train_y,
                        x_validation=x_validation, y_validation=validation_y,
                        x_test=x_test, y_test=test_y)


def load_dataset(name: str) -> DatasetData:
    """Return a fixed 60/20/20 data split with clean labels."""
    if name in OPENML_IDS:
        return _openml_data(name, DATA_ROOT / "openml")
    if name != "imdb-embeddings":
        raise ValueError(f"Unknown dataset {name!r}")
    if not IMDB_CACHE.exists():
        _prepare_imdb()
    with np.load(IMDB_CACHE) as cached:
        return DatasetData(
            name=name,
            x_train_pool=cached["x_train"],
            y_train_pool=cached["y_train"],
            x_validation=cached["x_validation"],
            y_validation=cached["y_validation"],
            x_test=cached["x_test"],
            y_test=cached["y_test"],
            metadata={"source": "Stanford Large Movie Review Dataset",
                      "representation": "TF-IDF followed by 128-D TruncatedSVD",
                      "features": 128, "classes": 2, "embedding_seed": 0},
        )


def select_train_indices(labels, n: int, seed: int):
    """Select a reproducible approximately stratified subset of the pool."""
    ids = np.arange(len(labels))
    if n > len(ids):
        raise ValueError(f"Requested {n} training points from a pool of {len(ids)}")
    chosen, _ = train_test_split(ids, train_size=n, random_state=seed,
                                 stratify=labels)
    return np.asarray(chosen, dtype=np.int64)


def inject_symmetric_label_noise(labels, rate: float, seed: int):
    """Flip exactly round(rate*n) labels and return noisy labels and indices."""
    if not 0 <= rate <= 1:
        raise ValueError("Noise rate must be between zero and one")
    clean = np.asarray(labels, dtype=np.int64)
    noisy = clean.copy()
    count = int(np.floor(rate * len(clean) + 0.5))
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(clean), size=count, replace=False)) if count else np.array([], dtype=int)
    classes = np.unique(clean)
    for index in indices:
        alternatives = classes[classes != clean[index]]
        noisy[index] = rng.choice(alternatives)
    return noisy, indices.astype(np.int64)


def build_game_data(name: str, n: int, noise_rate: float = 0.0,
                    split_seed: int = 0, noise_seed: int = 0):
    """Select training points, inject known label noise, and return game inputs."""
    from valuation_game import ArrayLogisticGame

    data = load_dataset(name)
    ids = select_train_indices(data.y_train_pool, n, split_seed)
    x_train = data.x_train_pool[ids]
    y_clean = data.y_train_pool[ids]
    y_noisy, noisy_indices = inject_symmetric_label_noise(y_clean, noise_rate, noise_seed)
    game = ArrayLogisticGame(x_train, y_noisy, data.x_validation,
                             data.y_validation, data.x_test, data.y_test,
                             seed=split_seed)
    metadata = {
        **data.metadata,
        "dataset": name,
        "n_train": n,
        "split_seed": split_seed,
        "noise_seed": noise_seed,
        "target_noise_rate": noise_rate,
        "noise_count": int(len(noisy_indices)),
        "realized_noise_rate": float(len(noisy_indices) / n),
        "noisy_indices": noisy_indices.tolist(),
        "dataset_indices": ids.tolist(),
    }
    return game, y_clean, metadata


if __name__ == "__main__":
    import json

    for dataset_name in ("2dplanes", "electricity", "imdb-embeddings"):
        dataset = load_dataset(dataset_name)
        print(json.dumps({
            "dataset": dataset_name,
            "train_pool": len(dataset.y_train_pool),
            "validation": len(dataset.y_validation),
            "test": len(dataset.y_test),
            "metadata": dataset.metadata,
        }))
