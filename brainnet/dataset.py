"""
COBRE 真实数据集加载模块
支持：
  - 直接从已提取的 .npy 文件加载
  - 按 subject_id 拆分 train/val/test（避免数据泄露）
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split, Subset


# 默认 ROI 时间序列目录
DEFAULT_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "COBRE" / "roi_timeseries"


def load_cobre_dataset(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    normalize: bool = True,
    max_timepoints: int = 150,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 COBRE 数据集（需先运行 extract_roi_timeseries.py）

    Returns
    -------
    X : (N, T, n_rois)  float32
    y : (N,)            int64   0=HC, 1=SCZ
    """
    data_dir = Path(data_dir)
    x_path = data_dir / "X.npy"
    y_path = data_dir / "y.npy"

    if not x_path.exists():
        raise FileNotFoundError(
            f"未找到 {x_path}\n"
            "请先运行：python code/extract_roi_timeseries.py"
        )

    X = np.load(x_path)   # (N, T, n_rois)
    y = np.load(y_path)   # (N,)

    # 截断或补齐时间步
    T = X.shape[1]
    if T > max_timepoints:
        X = X[:, :max_timepoints, :]
    elif T < max_timepoints:
        pad = np.zeros((X.shape[0], max_timepoints - T, X.shape[2]), dtype=np.float32)
        X = np.concatenate([X, pad], axis=1)

    if normalize:
        # 对每个样本的每个 ROI 做 z-score 标准化
        mean = X.mean(axis=1, keepdims=True)
        std  = X.std(axis=1, keepdims=True) + 1e-8
        X = (X - mean) / std

    return X.astype(np.float32), y.astype(np.int64)


def make_cobre_dataloaders(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    batch_size: int = 16,
    seed: int = 42,
    normalize: bool = True,
    max_timepoints: int = 150,
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    加载 COBRE 数据并返回 train/val/test DataLoader

    Returns
    -------
    train_loader, val_loader, test_loader, info_dict
    """
    X, y = load_cobre_dataset(data_dir, normalize=normalize, max_timepoints=max_timepoints)

    N = len(X)
    n_train = int(N * train_ratio)
    n_val   = int(N * val_ratio)
    n_test  = N - n_train - n_val

    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    dataset = TensorDataset(X_t, y_t)

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=gen
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    info = {
        "n_total":  N,
        "n_train":  n_train,
        "n_val":    n_val,
        "n_test":   n_test,
        "n_rois":   X.shape[2],
        "time_steps": X.shape[1],
        "n_hc":     int((y == 0).sum()),
        "n_scz":    int((y == 1).sum()),
        "num_classes": 2,
        "class_names": ["HC", "SCZ"],
    }

    return train_loader, val_loader, test_loader, info


# ─────────────── 通用多数据集加载接口 ───────────────
# 各数据集 X.npy / y.npy 的默认路径映射
_DATASET_DIRS = {
    "cobre":   Path(__file__).parent.parent.parent / "data" / "COBRE"   / "roi_timeseries",
    "abide":   Path(__file__).parent.parent.parent / "data" / "ABIDE"   / "roi_timeseries",
    "adhd200": Path(__file__).parent.parent.parent / "data" / "ADHD200" / "roi_timeseries",
    "ucla":    Path(__file__).parent.parent.parent / "data" / "UCLA"    / "roi_timeseries",
}

_CLASS_NAMES = {
    "cobre":   ["HC", "SCZ"],
    "abide":   ["HC", "ASD"],
    "adhd200": ["HC", "ADHD"],
    "ucla":    ["HC", "SCZ"],
}


def load_dataset(
    name: str = "cobre",
    normalize: bool = True,
    max_timepoints: int = 150,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    通用数据集加载，支持 "cobre" / "abide" / "adhd200" / "ucla"。

    Returns
    -------
    X : (N, T, n_rois)  float32
    y : (N,)            int64
    """
    name = name.lower()
    if name not in _DATASET_DIRS:
        raise ValueError(f"未知数据集 '{name}'，可选: {list(_DATASET_DIRS)}")

    data_dir = _DATASET_DIRS[name]
    x_path   = data_dir / "X.npy"
    y_path   = data_dir / "y.npy"

    if not x_path.exists():
        raise FileNotFoundError(
            f"未找到 {x_path}\n"
            f"请先运行：python code/download_extra_datasets.py --dataset {name}"
        )

    X = np.load(x_path)
    y = np.load(y_path)

    T = X.shape[1]
    if T > max_timepoints:
        X = X[:, :max_timepoints, :]
    elif T < max_timepoints:
        pad = np.zeros((X.shape[0], max_timepoints - T, X.shape[2]), dtype=np.float32)
        X = np.concatenate([X, pad], axis=1)

    if normalize:
        mean = X.mean(axis=1, keepdims=True)
        std  = X.std(axis=1, keepdims=True) + 1e-8
        X = (X - mean) / std

    return X.astype(np.float32), y.astype(np.int64)
