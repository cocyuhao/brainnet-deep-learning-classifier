"""
跨数据集泛化评估脚本
===================
实验设计：
  - 训练集: COBRE（5折交叉验证，已保存5个折模型）
  - 测试集: ABIDE / ADHD200 / UCLA（完全独立的外部数据集）

评估指标: ACC, F1, AUC（宏平均）
结果保存: results/generalization_results.json
可视图表: results/figures/generalization_chart.png
"""
import sys, os, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, f1_score,
                             roc_auc_score, confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from brainnet.models import MsRNNModel
from brainnet.config import MODEL_CONFIG

# ─────────────── 路径 ───────────────
ROOT       = Path(__file__).parent.parent
CKPT_DIR   = ROOT / "checkpoints"
RES_DIR    = ROOT / "results"
FIG_DIR    = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "COBRE (in-dist)": ROOT / "data" / "COBRE"  / "roi_timeseries",
    "ABIDE":           ROOT / "data" / "ABIDE"   / "roi_timeseries",
    "ADHD200":         ROOT / "data" / "ADHD200" / "roi_timeseries",
    "UCLA":            ROOT / "data" / "UCLA"    / "roi_timeseries",
}

FOLD_FILES = sorted(CKPT_DIR.glob("fold*_best.pth"))
print(f"发现 {len(FOLD_FILES)} 个折模型：{[f.name for f in FOLD_FILES]}")

# ─────────────── 工具函数 ───────────────
def normalize(X: np.ndarray) -> np.ndarray:
    """对每个样本的每个 ROI 做 z-score 标准化"""
    mean = X.mean(axis=1, keepdims=True)
    std  = X.std(axis=1, keepdims=True) + 1e-8
    return (X - mean) / std


def load_dataset(data_dir: Path):
    """加载 X.npy / y.npy，返回 (X_norm, y)"""
    X = np.load(data_dir / "X.npy").astype(np.float32)
    y = np.load(data_dir / "y.npy").astype(np.int64)
    X = normalize(X)
    return X, y


def build_model() -> MsRNNModel:
    """按 config 构建模型"""
    return MsRNNModel(
        input_dim   = MODEL_CONFIG["input_dim"],
        conv_kernels= MODEL_CONFIG["conv_kernels"],
        conv_channels=MODEL_CONFIG["conv_channels"],
        gru_hidden  = MODEL_CONFIG["gru_hidden"],
        gru_layers  = MODEL_CONFIG["gru_layers"],
        n_heads     = MODEL_CONFIG["n_heads"],
        dropout     = 0.0,           # 评估时关闭 dropout
        num_classes = MODEL_CONFIG["num_classes"],
    )


def load_fold_model(ckpt_path: Path) -> nn.Module:
    """加载单个折模型权重"""
    model = build_model()
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    # fold*.pth 直接是 state_dict；best_model.pth 包装在 'model_state' 中
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray,
             batch_size: int = 32) -> dict:
    """返回 {acc, f1, auc, y_true, y_pred, y_prob}"""
    dataset    = TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
    loader     = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_prob, all_pred, all_true = [], [], []

    for xb, yb in loader:
        logits = model(xb)                          # (B, 2)
        probs  = torch.softmax(logits, dim=-1)[:, 1]
        preds  = logits.argmax(dim=-1)
        all_prob.extend(probs.numpy().tolist())
        all_pred.extend(preds.numpy().tolist())
        all_true.extend(yb.numpy().tolist())

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    y_prob = np.array(all_prob)

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    return {"acc": acc, "f1": f1, "auc": auc,
            "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}


# ─────────────── 加载所有折模型 ───────────────
models = [load_fold_model(f) for f in FOLD_FILES]
print(f"加载完毕，共 {len(models)} 个模型")

# ─────────────── 逐数据集评估 ───────────────
results = {}

for ds_name, ds_dir in DATASETS.items():
    if not (ds_dir / "X.npy").exists():
        print(f"[SKIP] {ds_name}: 数据不存在 {ds_dir}")
        continue

    X, y = load_dataset(ds_dir)
    n_samples = X.shape[0]
    n_pos = int(y.sum())
    print(f"\n{'='*55}")
    print(f"[{ds_name}]  N={n_samples}  (class0={n_samples-n_pos}, class1={n_pos})")

    fold_acc, fold_f1, fold_auc = [], [], []
    for i, m in enumerate(models, 1):
        r = evaluate(m, X, y)
        fold_acc.append(r["acc"])
        fold_f1.append(r["f1"])
        fold_auc.append(r["auc"])
        print(f"  Fold{i}: ACC={r['acc']:.4f}  F1={r['f1']:.4f}  AUC={r['auc']:.4f}")

    # 集成所有折的概率（softmax）再计算
    all_probs = []
    for m in models:
        dataset = TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
        loader  = DataLoader(dataset, batch_size=32, shuffle=False)
        probs = []
        with torch.no_grad():
            for xb, _ in loader:
                p = torch.softmax(m(xb), dim=-1)[:, 1].numpy()
                probs.extend(p)
        all_probs.append(np.array(probs))

    ens_prob = np.mean(all_probs, axis=0)
    ens_pred = (ens_prob >= 0.5).astype(int)
    ens_acc  = accuracy_score(y, ens_pred)
    ens_f1   = f1_score(y, ens_pred, average="macro", zero_division=0)
    try:
        ens_auc = roc_auc_score(y, ens_prob)
    except Exception:
        ens_auc = float("nan")

    print(f"  ── Ensemble: ACC={ens_acc:.4f}  F1={ens_f1:.4f}  AUC={ens_auc:.4f}")

    results[ds_name] = {
        "n_samples": n_samples,
        "n_positive": n_pos,
        "mean_acc": float(np.mean(fold_acc)),
        "std_acc":  float(np.std(fold_acc)),
        "mean_f1":  float(np.mean(fold_f1)),
        "std_f1":   float(np.std(fold_f1)),
        "mean_auc": float(np.mean(fold_auc)),
        "std_auc":  float(np.std(fold_auc)),
        "ensemble_acc": float(ens_acc),
        "ensemble_f1":  float(ens_f1),
        "ensemble_auc": float(ens_auc),
    }

# ─────────────── 保存 JSON ───────────────
out_json = RES_DIR / "generalization_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n[OK] 结果已保存: {out_json}")

# ─────────────── 汇总表打印 ───────────────
print(f"\n{'='*72}")
print(f"{'Dataset':<22} {'N':>5}  {'ACC(mean±std)':>16}  {'F1(mean±std)':>16}  {'AUC(mean±std)':>16}")
print(f"{'-'*72}")
for k, v in results.items():
    print(f"{k:<22} {v['n_samples']:>5}  "
          f"{v['mean_acc']:.4f}±{v['std_acc']:.4f}  "
          f"{v['mean_f1']:.4f}±{v['std_f1']:.4f}  "
          f"{v['mean_auc']:.4f}±{v['std_auc']:.4f}")
print(f"{'='*72}")

# ─────────────── 绘图 ───────────────
metrics  = ["ACC", "F1", "AUC"]
keys_map = [("mean_acc","std_acc"), ("mean_f1","std_f1"), ("mean_auc","std_auc")]
ds_names = list(results.keys())
colors   = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Cross-Dataset Generalization (COBRE-trained model)", fontsize=13, fontweight="bold")

for ax, metric, (mk, sk) in zip(axes, metrics, keys_map):
    means = [results[d][mk] for d in ds_names]
    stds  = [results[d][sk] for d in ds_names]
    x_pos = np.arange(len(ds_names))
    bars  = ax.bar(x_pos, means, width=0.55, color=colors[:len(ds_names)],
                   alpha=0.85, edgecolor="black", linewidth=0.7)
    ax.errorbar(x_pos, means, yerr=stds, fmt="none",
                ecolor="black", capsize=5, linewidth=1.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ds_names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f"{metric} Comparison", fontsize=11)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.grid(axis="y", alpha=0.3)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                f"{m:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

plt.tight_layout()
out_fig = FIG_DIR / "generalization_chart.png"
plt.savefig(str(out_fig), dpi=200, bbox_inches="tight")
plt.close()
print(f"[OK] 图表已保存: {out_fig}")
print("\n[DONE] 跨数据集泛化评估完成！")
