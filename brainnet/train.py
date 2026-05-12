"""
模型训练脚本
支持：
  - MsRNN 单模态训练（fMRI 时间序列）
  - 早停 + 学习率调度
  - 检查点保存与恢复
  - 数据增强（噪声注入、Mixup）
"""

from __future__ import annotations
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from pathlib import Path

# 将 brainnet 包目录加入路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from brainnet.config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG
from brainnet.models import MsRNNModel
from brainnet.features import generate_synthetic_dataset
from brainnet.utils import (set_seed, get_device, setup_logger,
                              save_checkpoint, load_checkpoint,
                              plot_training_curve, augment_timeseries)


# ─────────────────────────── 数据集准备 ──────────────────────

def prepare_dataloaders(X: np.ndarray, y: np.ndarray,
                        train_ratio: float = 0.7,
                        val_ratio: float = 0.15,
                        batch_size: int = 32,
                        seed: int = 42):
    """将 numpy 数组转换为 DataLoader。"""
    N = len(X)
    n_train = int(N * train_ratio)
    n_val = int(N * val_ratio)
    n_test = N - n_train - n_val

    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    dataset = TensorDataset(X_t, y_t)

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                               shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                             shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size,
                              shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


# ─────────────────────────── 单 Epoch 训练 ───────────────────

def train_epoch(model, loader, criterion, optimizer, device,
                use_aug: bool = True, noise_std: float = 0.01):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        if use_aug:
            X_batch = augment_timeseries(X_batch, noise_std)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（防止梯度爆炸）
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(1) == y_batch).sum().item()
        total += len(y_batch)
    return total_loss / total, correct / total


# ─────────────────────────── 验证/测试 ───────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(1) == y_batch).sum().item()
        total += len(y_batch)
    return total_loss / total, correct / total


# ─────────────────────────── 训练主循环 ──────────────────────

def train(args):
    set_seed(args.seed)
    device = get_device(TRAIN_CONFIG["device"])
    logger = setup_logger("train", log_dir=TRAIN_CONFIG["log_dir"])
    logger.info(f"使用设备：{device}")

    # ── 数据 ──
    logger.info("生成/加载数据集…")
    X, y = generate_synthetic_dataset(
        n_samples_per_class=args.n_samples,
        n_rois=DATA_CONFIG["n_rois"],
        time_steps=DATA_CONFIG["time_steps"],
        num_classes=DATA_CONFIG["num_classes"],
        seed=args.seed,
    )
    logger.info(f"数据集形状：X={X.shape}, y={y.shape}")

    train_loader, val_loader, test_loader = prepare_dataloaders(
        X, y,
        train_ratio=DATA_CONFIG["train_ratio"],
        val_ratio=DATA_CONFIG["val_ratio"],
        batch_size=TRAIN_CONFIG["batch_size"],
        seed=args.seed,
    )

    # ── 模型 ──
    model = MsRNNModel(
        input_dim=MODEL_CONFIG["input_dim"],
        time_steps=MODEL_CONFIG["time_steps"],
        conv_kernels=MODEL_CONFIG["conv_kernels"],
        conv_channels=MODEL_CONFIG["conv_channels"],
        gru_hidden=MODEL_CONFIG["gru_hidden"],
        gru_layers=MODEL_CONFIG["gru_layers"],
        n_heads=MODEL_CONFIG["n_heads"],
        num_classes=MODEL_CONFIG["num_classes"],
        dropout=MODEL_CONFIG["dropout"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数量：{n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["lr"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAIN_CONFIG["epochs"])

    # ── 早停 ──
    best_val_acc, patience_cnt = 0.0, 0
    ckpt_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], "best_model.pth")

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, TRAIN_CONFIG["epochs"] + 1):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_aug=TRAIN_CONFIG["use_augmentation"],
            noise_std=TRAIN_CONFIG["noise_std"],
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        train_accs.append(tr_acc)
        val_accs.append(val_acc)

        logger.info(
            f"Epoch {epoch:03d}/{TRAIN_CONFIG['epochs']} | "
            f"Train Loss={tr_loss:.4f} Acc={tr_acc:.4f} | "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}"
        )

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_cnt = 0
            save_checkpoint({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "best_val": best_val_acc,
            }, ckpt_path)
            logger.info(f"  ✓ 保存最佳模型（val_acc={best_val_acc:.4f}）")
        else:
            patience_cnt += 1
            if patience_cnt >= TRAIN_CONFIG["patience"]:
                logger.info(f"早停触发（patience={TRAIN_CONFIG['patience']}）")
                break

    # 绘制训练曲线
    plot_training_curve(train_losses, val_losses, train_accs, val_accs,
                        save_path="results/training_curve.png")

    # ── 测试集评估 ──
    load_checkpoint(ckpt_path, model)
    _, test_acc = evaluate(model, test_loader, criterion, device)
    logger.info(f"\n最终测试集准确率：{test_acc:.4f}")
    return model, test_loader


# ─────────────────────────── 命令行入口 ──────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="脑功能网络 MsRNN 训练")
    parser.add_argument("--n_samples", type=int, default=50,
                        help="每类样本数（合成数据模式）")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
