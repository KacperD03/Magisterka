"""Ładowanie zbiorów danych: syntetyczne, LIBSVM (Zhang & Li 5.1), regresja, MNIST, Fashion-MNIST, CIFAR-10."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sklearn.datasets import (
    fetch_california_housing,
    load_svmlight_file,
    make_classification,
    make_regression,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, TensorDataset

TaskKind = Literal["binary_pm1", "multiclass", "regression"]


def load_synthetic_binary(
    n_samples: int = 2000,
    n_features: int = 30,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset, int]:
    """Syntetyczny zbiór klasyfikacji binarnej z etykietami {-1, +1} (do szybkich testów i ablacji)."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=max(0, n_features // 5),
        random_state=seed,
    )
    y_pm1 = np.where(y > 0, 1.0, -1.0).astype(np.float32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_pm1, test_size=test_size, random_state=seed)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)
    return (
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
        n_features,
    )


def load_libsvm_dataset(
    name: Literal["w8a", "ijcnn1", "rcv1.binary"],
    data_dir: str | Path = "data/libsvm",
    n_features: int | None = None,
) -> tuple[TensorDataset, TensorDataset, int]:
    """Ładuje zbiór LIBSVM (w8a, ijcnn1, rcv1.binary) z lokalnego katalogu `data/libsvm`.

    Pliki LIBSVM można pobrać ze strony cytowanej w Zhang & Li (2025, sekcja 5.1):
    https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html
    """
    defaults = {
        "w8a": ("w8a", "w8a.t", 300),
        "ijcnn1": ("ijcnn1.bz2", "ijcnn1.t.bz2", 22),
        "rcv1.binary": ("rcv1_train.binary.bz2", "rcv1_test.binary.bz2", 47236),
    }
    if name not in defaults:
        raise ValueError(f"Nieznany zbiór LIBSVM: {name}")

    tr_file, te_file, default_dim = defaults[name]
    root = Path(data_dir)
    tr_path = root / tr_file
    te_path = root / te_file
    if not tr_path.exists():
        # Spróbuj wersji bez .bz2
        alt_tr = root / tr_file.replace(".bz2", "")
        alt_te = root / te_file.replace(".bz2", "")
        if alt_tr.exists() and alt_te.exists():
            tr_path, te_path = alt_tr, alt_te
        else:
            raise FileNotFoundError(
                f"Nie znaleziono plików LIBSVM w {root}. Pobierz '{tr_file}' i '{te_file}' z "
                "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html"
            )

    dim = default_dim if n_features is None else n_features
    X_tr, y_tr = load_svmlight_file(str(tr_path), n_features=dim)
    X_te, y_te = load_svmlight_file(str(te_path), n_features=dim)

    y_tr_pm1 = np.where(y_tr > 0, 1.0, -1.0).astype(np.float32)
    y_te_pm1 = np.where(y_te > 0, 1.0, -1.0).astype(np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(X_tr.toarray().astype(np.float32)), torch.from_numpy(y_tr_pm1)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_te.toarray().astype(np.float32)), torch.from_numpy(y_te_pm1)
    )
    return train_ds, test_ds, dim


def load_regression_dataset(
    name: Literal["california_housing", "synthetic_regression"] = "synthetic_regression",
    n_samples: int = 4000,
    n_features: int = 16,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset, int]:
    """Ładuje zbiór do regresji tabelarycznej (California Housing lub syntetyczny)."""
    if name == "california_housing":
        data = fetch_california_housing()
        X, y = data.data, data.target
    elif name == "synthetic_regression":
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(2, n_features // 2),
            noise=5.0,
            random_state=seed,
        )
    else:
        raise ValueError(f"Nieznany zbiór regresji: {name}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(X_tr).astype(np.float32)
    X_te = x_scaler.transform(X_te).astype(np.float32)
    y_tr = y_scaler.fit_transform(y_tr.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_te = y_scaler.transform(y_te.reshape(-1, 1)).reshape(-1).astype(np.float32)
    return (
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
        X_tr.shape[1],
    )


def load_vision_dataset(
    name: Literal["mnist", "fashion_mnist", "cifar10"],
    data_dir: str | Path = "data",
    download: bool = True,
) -> tuple[Dataset, Dataset, int, int]:
    """Ładuje zbiór obrazów torchvision: zwraca `(train_ds, test_ds, in_channels, num_classes)`."""
    from torchvision import datasets, transforms

    root = str(data_dir)
    key = name.lower()
    if key == "mnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        tr = datasets.MNIST(root, train=True, download=download, transform=tf)
        te = datasets.MNIST(root, train=False, download=download, transform=tf)
        return tr, te, 1, 10
    if key == "fashion_mnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
        tr = datasets.FashionMNIST(root, train=True, download=download, transform=tf)
        te = datasets.FashionMNIST(root, train=False, download=download, transform=tf)
        return tr, te, 1, 10
    if key == "cifar10":
        tf_tr = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        tf_te = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        tr = datasets.CIFAR10(root, train=True, download=download, transform=tf_tr)
        te = datasets.CIFAR10(root, train=False, download=download, transform=tf_te)
        return tr, te, 3, 10
    raise ValueError(f"Nieznany zbiór wizyjny: {name}")
