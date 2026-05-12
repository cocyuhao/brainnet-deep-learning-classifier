"""
COBRE 5 折交叉验证训练脚本
- 数据量小（146人），5折 CV 比单次划分更可靠
- 自动保存每折最优模型与结果
- 输出均值 ± 标准差形式的最终评估指标
"""
import sys, os, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix

from brainnet.dataset import load_cobre_dataset
from brainnet.models import MsRNNModel
from brainnet.config import MODEL_CONFIG, TRAIN_CONFIG
from brainnet.utils import set_seed, get_device, setup_logger, augment_timeseries


# ─────────────── 超参 ───────────────
N_FOLDS    = 5
EPOCHS     = 300
BATCH_SIZE = 16
LR         = 1e-3
PATIENCE   = 30          # 早停
WEIGHT_DECAY = 1e-4
SEED       = 42

CKPT_DIR = Path("checkpoints")
LOG_DIR  = Path("logs")
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

set_seed(SEED)
device = get_device()
logger = setup_logger("train_cv", LOG_DIR / "train_cv.log")
logger.info(f"设备: {device}  折数: {N_FOLDS}  epoch: {EPOCHS}")


# ─────────────── 加载数据 ───────────────
logger.info("加载 COBRE 数据集...")
X, y = load_cobre_dataset()
logger.info(f"  X={X.shape}  HC={int((y==0).sum())}  SCZ={int((y==1).sum())}")

X_t = torch.from_numpy(X).float()
y_t = torch.from_numpy(y).long()


# ─────────────── 创建模型函数 ───────────────
def build_model():
    return MsRNNModel(
        input_dim    = X.shape[2],        # 200
        conv_kernels = MODEL_CONFIG["conv_kernels"],
        conv_channels= MODEL_CONFIG["conv_channels"],
        gru_hidden   = MODEL_CONFIG["gru_hidden"],
        gru_layers   = MODEL_CONFIG["gru_layers"],
        n_heads      = MODEL_CONFIG["n_heads"],
        num_classes  = 2,
        dropout      = MODEL_CONFIG["dropout"],
    ).to(device)


# ─────────────── 训练单折 ───────────────
def train_fold(fold, train_idx, val_idx):
    logger.info(f"\n{'='*50}")
    logger.info(f"Fold {fold+1}/{N_FOLDS}  train={len(train_idx)}  val={len(val_idx)}")

    # DataLoader
    train_loader = DataLoader(
        TensorDataset(X_t[train_idx], y_t[train_idx]),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        TensorDataset(X_t[val_idx], y_t[val_idx]),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model     = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 类别权重（处理轻微不均衡）
    n_hc  = int((y_t[train_idx] == 0).sum())
    n_scz = int((y_t[train_idx] == 1).sum())
    w = torch.tensor([1.0/n_hc, 1.0/n_scz], dtype=torch.float).to(device)
    w = w / w.sum()
    criterion = nn.CrossEntropyLoss(weight=w)

    best_val_acc = 0.0
    best_ckpt    = CKPT_DIR / f"fold{fold+1}_best.pth"
    patience_cnt = 0

    epoch_bar = tqdm(
        range(1, EPOCHS + 1),
        desc=f"Fold {fold+1}/{N_FOLDS}",
        unit="ep",
        ncols=90,
        leave=True,
    )
    for epoch in epoch_bar:
        # 训练
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            Xb = augment_timeseries(Xb, noise_std=0.01)
            loss = criterion(model(Xb), yb)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        # 验证
        model.eval()
        preds, trues, probs = [], [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb = Xb.to(device)
                out = model(Xb)
                prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                pred = out.argmax(1).cpu().numpy()
                preds.extend(pred)
                trues.extend(yb.numpy())
                probs.extend(prob)

        val_acc = accuracy_score(trues, preds)
        epoch_bar.set_postfix(val_acc=f"{val_acc:.4f}", best=f"{best_val_acc:.4f}", patience=patience_cnt)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt)
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 50 == 0 or epoch == 1:
            logger.info(f"  Epoch {epoch:3d}  val_acc={val_acc:.4f}  best={best_val_acc:.4f}")

        if patience_cnt >= PATIENCE:
            logger.info(f"  早停于 epoch {epoch}")
            epoch_bar.set_description(f"Fold {fold+1}/{N_FOLDS} [早停 ep{epoch}]")
            break

    # 最优模型评估
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()
    preds, trues, probs = [], [], []
    with torch.no_grad():
        for Xb, yb in val_loader:
            out = model(Xb.to(device))
            prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            pred = out.argmax(1).cpu().numpy()
            preds.extend(pred); trues.extend(yb.numpy()); probs.extend(prob)

    acc = accuracy_score(trues, preds)
    f1  = f1_score(trues, preds, average='binary')
    try:
        auc = roc_auc_score(trues, probs)
    except Exception:
        auc = float('nan')
    cm  = confusion_matrix(trues, preds)

    logger.info(f"  Fold {fold+1} 结果: ACC={acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}")
    logger.info(f"  混淆矩阵:\n{cm}")

    return {"acc": acc, "f1": f1, "auc": auc}


# ─────────────── 5 折交叉验证主循环 ───────────────
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
results = []
total_start = time.time()

fold_splits = list(skf.split(X, y))
fold_bar = tqdm(enumerate(fold_splits), total=N_FOLDS, desc="总进度", unit="fold", ncols=90, position=0)
for fold, (train_idx, val_idx) in fold_bar:
    fold_bar.set_description(f"总进度 [Fold {fold+1}/{N_FOLDS}]")
    res = train_fold(fold,
                     torch.tensor(train_idx),
                     torch.tensor(val_idx))
    results.append(res)
    fold_bar.set_postfix(ACC=f"{res['acc']:.4f}", F1=f"{res['f1']:.4f}", AUC=f"{res['auc']:.4f}")

# ─────────────── 汇总输出 ───────────────
elapsed = (time.time() - total_start) / 60
logger.info(f"\n{'='*50}")
logger.info(f"5折交叉验证完成  耗时 {elapsed:.1f} 分钟")
logger.info(f"{'Fold':>6}  {'ACC':>8}  {'F1':>8}  {'AUC':>8}")
for i, r in enumerate(results):
    logger.info(f"  {i+1:>4}   {r['acc']:.4f}    {r['f1']:.4f}   {r['auc']:.4f}")

accs = [r['acc'] for r in results]
f1s  = [r['f1']  for r in results]
aucs = [r['auc'] for r in results]

logger.info(f"\n最终结果（均值 ± 标准差）：")
logger.info(f"  ACC: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
logger.info(f"  F1:  {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
logger.info(f"  AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

print(f"\n✅ 训练完成！耗时 {elapsed:.1f} 分钟")
print(f"ACC: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
print(f"F1:  {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
print(f"AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

# 保存结果
out = {"results": results, "mean_acc": np.mean(accs), "mean_f1": np.mean(f1s), "mean_auc": np.mean(aucs)}
Path("results/cv_results.json").parent.mkdir(exist_ok=True)
with open("results/cv_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("结果已保存：results/cv_results.json")
