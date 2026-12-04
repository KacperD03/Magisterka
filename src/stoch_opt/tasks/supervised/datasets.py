"""Ładowanie zbiorów danych: syntetyczne, LIBSVM (Zhang & Li 5.1), regresja, MNIST, Fashion-MNIST, CIFAR-10.

Obsługuje automatyczne pobieranie zbiorów LIBSVM (`w8a`, `ijcnn1`, `rcv1.binary`) oraz
pamięciowo wydajny `SparseTensorDataset` dla wysokowymiarowych macierzy rzadkich (jak `rcv1.binary`).
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp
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

LIBSVM_BASE_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"
LIBSVM_SPECS: dict[str, tuple[str, str, int]] = {
    "w8a": ("w8a", "w8a.t", 300),
    "ijcnn1": ("ijcnn1.bz2", "ijcnn1.t.bz2", 22),
    "rcv1.binary": ("rcv1_train.binary.bz2", "rcv1_test.binary.bz2", 47236),
}


class SparseTensorDataset(Dataset):
    """Lekki Dataset przechowujący macierz rzadką CSR i konwertujący wiersze dopiero per mini-batch.

    Zapobiega przepełnieniu pamięci RAM na wysokowymiarowych zbiorach takich jak `rcv1.binary`
    (677 tys. próbek x 47 236 cech jako gęsty float32 zajęłoby >120 GB RAM).
    """

    def __init__(self, x_csr: sp.csr_matrix, y: np.ndarray) -> None:
        self.x_csr = x_csr.tocsr()
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x_csr.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.x_csr[idx].toarray().ravel().astype(np.float32)
        return torch.from_numpy(row), self.y[idx]

    def get_batch(self, indices: list[int] | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Zwektoryzowane wycinanie całego mini-batcha bez pętli w Pythonie."""
        sub = self.x_csr[indices].toarray().astype(np.float32)
        return torch.from_numpy(sub), self.y[indices]


def load_synthetic_binary(
    n_samples: int = 2000,
    n_features: int = 30,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset, int]:
    """Syntetyczny zbiór klasyfikacji binarnej z etykietami {-1, +1} (do szybkich testów i ablacji)."""
    x_raw, y_raw = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=max(0, n_features // 5),
        random_state=seed,
    )
    y_pm1 = np.where(y_raw > 0, 1.0, -1.0).astype(np.float32)
    x_tr, x_te, y_tr, y_te = train_test_split(x_raw, y_pm1, test_size=test_size, random_state=seed)
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr).astype(np.float32)
    x_te = scaler.transform(x_te).astype(np.float32)
    return (
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)),
        n_features,
    )


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def load_libsvm_dataset(
    name: Literal["w8a", "ijcnn1", "rcv1.binary"],
    data_dir: str | Path = "data/libsvm",
    n_features: int | None = None,
    download: bool = True,
    max_test_samples: int | None = None,
) -> tuple[Dataset, Dataset, int]:
    """Ładuje (i opcjonalnie automatycznie pobiera) zbiór LIBSVM z sekcji 5.1 Zhang & Li (2025).

    Dla `w8a` i `ijcnn1` zwraca szybki `TensorDataset`, a dla wysokowymiarowego `rcv1.binary`
    zwraca pamięciowo oszczędny `SparseTensorDataset`.
    """
    if name not in LIBSVM_SPECS:
        raise ValueError(f"Nieznany zbiór LIBSVM: {name}")

    tr_file, te_file, default_dim = LIBSVM_SPECS[name]
    root = Path(data_dir)
    tr_path = root / tr_file
    te_path = root / te_file

    if not tr_path.exists():
        alt_tr = root / tr_file.replace(".bz2", "")
        if alt_tr.exists():
            tr_path = alt_tr
        elif download:
            _download_file(LIBSVM_BASE_URL + tr_file, tr_path)
    if not te_path.exists():
        alt_te = root / te_file.replace(".bz2", "")
        if alt_te.exists():
            te_path = alt_te
        elif download:
            _download_file(LIBSVM_BASE_URL + te_file, te_path)

    if not (tr_path.exists() and te_path.exists()):
        raise FileNotFoundError(
            f"Nie znaleziono plików LIBSVM w {root}. Pobierz '{tr_file}' i '{te_file}' z {LIBSVM_BASE_URL}"
        )

    dim = default_dim if n_features is None else n_features
    x_tr, y_tr = load_svmlight_file(str(tr_path), n_features=dim)
    x_te, y_te = load_svmlight_file(str(te_path), n_features=dim)

    y_tr_pm1 = np.where(y_tr > 0, 1.0, -1.0).astype(np.float32)
    y_te_pm1 = np.where(y_te > 0, 1.0, -1.0).astype(np.float32)

    if max_test_samples is not None and x_te.shape[0] > max_test_samples:
        x_te = x_te[:max_test_samples]
        y_te_pm1 = y_te_pm1[:max_test_samples]

    # Jeśli gęsta reprezentacja zajmowałaby > 200 MB, używamy SparseTensorDataset
    est_bytes = (x_tr.shape[0] + x_te.shape[0]) * dim * 4
    if est_bytes > 200_000_000:
        return SparseTensorDataset(x_tr, y_tr_pm1), SparseTensorDataset(x_te, y_te_pm1), dim

    train_ds = TensorDataset(
        torch.from_numpy(x_tr.toarray().astype(np.float32)), torch.from_numpy(y_tr_pm1)
    )
    test_ds = TensorDataset(
        torch.from_numpy(x_te.toarray().astype(np.float32)), torch.from_numpy(y_te_pm1)
    )
    return train_ds, test_ds, dim


def load_regression_dataset(
    name: Literal["california_housing", "synthetic_regression"] = "synthetic_regression",
    n_samples: int = 4000,
    n_features: int = 16,
    test_size: float = 0.2,
    seed: int = 42,
    data_dir: str | Path = "data/libsvm",
) -> tuple[TensorDataset, TensorDataset, int]:
    """Ładuje zbiór do regresji tabelarycznej (California Housing lub syntetyczny).

    Dla `california_housing` próbuje najpierw `fetch_california_housing()`, a w razie
    błędu HTTP 403 (częsty problem serwera Figshare) pobiera identyczny zbiór `cadata`
    (20 640 próbek, 8 cech) bezpośrednio z repozytorium LIBSVM.
    """
    if name == "california_housing":
        cadata_path = Path(data_dir) / "cadata"
        if cadata_path.exists():
            x_sp, y_raw = load_svmlight_file(str(cadata_path), n_features=8)
            x_raw = x_sp.toarray()
        else:
            try:
                _download_file(
                    "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression/cadata",
                    cadata_path,
                )
                x_sp, y_raw = load_svmlight_file(str(cadata_path), n_features=8)
                x_raw = x_sp.toarray()
            except (OSError, urllib.error.URLError, ValueError):
                data = fetch_california_housing()
                x_raw, y_raw = data.data, data.target
    elif name == "synthetic_regression":
        x_raw, y_raw = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(2, n_features // 2),
            noise=5.0,
            random_state=seed,
        )
    else:
        raise ValueError(f"Nieznany zbiór regresji: {name}")

    x_tr, x_te, y_tr, y_te = train_test_split(x_raw, y_raw, test_size=test_size, random_state=seed)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_tr = x_scaler.fit_transform(x_tr).astype(np.float32)
    x_te = x_scaler.transform(x_te).astype(np.float32)
    y_tr = y_scaler.fit_transform(y_tr.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_te = y_scaler.transform(y_te.reshape(-1, 1)).reshape(-1).astype(np.float32)
    return (
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)),
        x_tr.shape[1],
    )


def load_vision_dataset(
    name: Literal["mnist", "fashion_mnist", "cifar10"],
    data_dir: str | Path = "data",
    download: bool = True,
    as_tensor: bool = True,
    device: str | torch.device | None = None,
) -> tuple[Dataset, Dataset, int, int]:
    """Ładuje zbiór obrazów torchvision: zwraca `(train_ds, test_ds, in_channels, num_classes)`.

    Domyślnie (`as_tensor=True`) konwertuje cały zbiór raz do znormalizowanego `TensorDataset`
    w pamięci RAM (lub bezpośrednio na `device`, np. GPU CUDA), eliminując wielokrotne
    konwersje PIL w `DataLoader` (przyspieszenie rzędu 30-60x na GPU).
    """
    from torchvision import datasets, transforms

    root = str(data_dir)
    key = name.lower()
    if key == "mnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        tr = datasets.MNIST(root, train=True, download=download, transform=tf)
        te = datasets.MNIST(root, train=False, download=download, transform=tf)
        if not as_tensor:
            return tr, te, 1, 10
        x_tr = ((tr.data.float().unsqueeze(1) / 255.0) - 0.1307) / 0.3081
        y_tr = tr.targets.long()
        x_te = ((te.data.float().unsqueeze(1) / 255.0) - 0.1307) / 0.3081
        y_te = te.targets.long()
        if device is not None:
            x_tr, y_tr = x_tr.to(device), y_tr.to(device)
            x_te, y_te = x_te.to(device), y_te.to(device)
        return TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te), 1, 10

    if key == "fashion_mnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
        tr = datasets.FashionMNIST(root, train=True, download=download, transform=tf)
        te = datasets.FashionMNIST(root, train=False, download=download, transform=tf)
        if not as_tensor:
            return tr, te, 1, 10
        x_tr = ((tr.data.float().unsqueeze(1) / 255.0) - 0.2860) / 0.3530
        y_tr = tr.targets.long()
        x_te = ((te.data.float().unsqueeze(1) / 255.0) - 0.2860) / 0.3530
        y_te = te.targets.long()
        if device is not None:
            x_tr, y_tr = x_tr.to(device), y_tr.to(device)
            x_te, y_te = x_te.to(device), y_te.to(device)
        return TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te), 1, 10

    if key == "cifar10":
        mean_c = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
        std_c = torch.tensor([0.2470, 0.2435, 0.2616], dtype=torch.float32).view(1, 3, 1, 1)
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
        tr = datasets.CIFAR10(root, train=True, download=download, transform=tf)
        te = datasets.CIFAR10(root, train=False, download=download, transform=tf)
        if not as_tensor:
            return tr, te, 3, 10
        x_tr = (torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0 - mean_c) / std_c
        y_tr = torch.tensor(tr.targets, dtype=torch.long)
        x_te = (torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0 - mean_c) / std_c
        y_te = torch.tensor(te.targets, dtype=torch.long)
        if device is not None:
            x_tr, y_tr = x_tr.to(device), y_tr.to(device)
            x_te, y_te = x_te.to(device), y_te.to(device)
        return TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te), 3, 10

    raise ValueError(f"Nieznany zbiór wizyjny: {name}")
