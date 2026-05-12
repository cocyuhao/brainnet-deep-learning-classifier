"""
工具函数集合
"""

import os
import random
import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False


# ─────────────────────────── 随机种子 ───────────────────────────

def set_seed(seed: int = 42):
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────── 设备选择 ───────────────────────────

def get_device(device_str: str = "auto") -> torch.device:
    """根据配置自动选择运算设备。"""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


# ─────────────────────────── 日志配置 ───────────────────────────

def setup_logger(name: str, log_dir: str = "logs", level=logging.INFO) -> logging.Logger:
    """创建带文件与控制台输出的 Logger。"""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        # 文件 handler
        fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"),
                                  encoding="utf-8")
        fh.setFormatter(fmt)
        # 控制台 handler
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


# ─────────────────────────── 检查点管理 ───────────────────────────

def save_checkpoint(state: dict, filepath: str):
    """保存模型检查点。"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, filepath)


def load_checkpoint(filepath: str, model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None):
    """加载模型检查点。"""
    checkpoint = torch.load(filepath, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optim_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optim_state"])
    epoch = checkpoint.get("epoch", 0)
    best_val = checkpoint.get("best_val", 0.0)
    return epoch, best_val


# ─────────────────────────── 绘图工具 ───────────────────────────

def plot_training_curve(train_losses: list, val_losses: list,
                        train_accs: list, val_accs: list,
                        save_path: str = "results/training_curve.png"):
    """绘制训练/验证损失与准确率曲线。"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    axes[0].plot(epochs, train_losses, label="训练损失")
    axes[0].plot(epochs, val_losses, label="验证损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("损失曲线")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_accs, label="训练准确率")
    axes[1].plot(epochs, val_accs, label="验证准确率")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("准确率曲线")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"训练曲线已保存至 {save_path}")


def plot_confusion_matrix(cm: np.ndarray, class_names: list,
                          save_path: str = "results/confusion_matrix.png"):
    """绘制混淆矩阵热图。"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("真实标签")
    ax.set_xlabel("预测标签")
    ax.set_title("混淆矩阵")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存至 {save_path}")


def plot_roi_importance(importance: np.ndarray, top_k: int = 20,
                        method: str = "留一特征法",
                        save_path: str = "results/roi_importance.png"):
    """绘制脑区重要性条形图（Top-K ROI）。"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    top_idx = np.argsort(importance)[::-1][:top_k]
    top_vals = importance[top_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_k))[::-1]
    bars = ax.barh(range(top_k), top_vals, color=colors)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([f"ROI-{i+1}" for i in top_idx])
    ax.invert_yaxis()
    ax.set_xlabel("重要性得分")
    ax.set_title(f"Top-{top_k} 脑区贡献度（{method}）")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"脑区重要性图已保存至 {save_path}")


# ─────────────────────────── 数据增强 ───────────────────────────

def augment_timeseries(x: torch.Tensor, noise_std: float = 0.01) -> torch.Tensor:
    """对时间序列添加高斯噪声做数据增强。
    x: (B, T, n_rois)
    """
    if noise_std > 0:
        noise = torch.randn_like(x) * noise_std
        return x + noise
    return x


def interpolate_sample(x1: torch.Tensor, x2: torch.Tensor,
                       alpha: float = 0.5) -> torch.Tensor:
    """Mixup 样本插值增强。"""
    return alpha * x1 + (1 - alpha) * x2
