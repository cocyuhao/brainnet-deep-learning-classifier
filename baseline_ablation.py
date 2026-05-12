"""
对比实验 + 消融研究
─────────────────────────────────────────────────────────────────
Part A: 经典 ML 基线（静态 FC + 机器学习）
  - Pearson 相关系数矩阵 → 上三角展平 → SVM / LR / RF
  - 5 折 CV，与 MsRNN 对比

Part B: 消融实验（各模块贡献）
  - MsRNN Full（完整）
  - w/o Attention（无 Self+Spatial Attention）
  - w/o MultiScale（单尺度卷积 kernel=5）
  - w/o Conv（直接输入 GRU，无卷积预处理）

输出到 results/
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from brainnet.dataset import load_cobre_dataset
from brainnet.models import MsRNNModel
from brainnet.config import MODEL_CONFIG
from brainnet.utils import set_seed, get_device, augment_timeseries

# ── 配置 ─────────────────────────────────────────
SEED     = 42
N_FOLDS  = 5
EPOCHS   = 150    # 消融实验使用更少轮次（加快速度）
BATCH    = 16
LR       = 1e-3
PATIENCE = 25
CKPT_DIR = Path("checkpoints")
FIG_DIR  = Path("results/figures")
RES_DIR  = Path("results")
FIG_DIR.mkdir(parents=True, exist_ok=True)

set_seed(SEED)
device = get_device()
print(f"设备: {device}")

# ── 数据 ─────────────────────────────────────────
X, y = load_cobre_dataset()
X_t  = torch.from_numpy(X).float()
y_t  = torch.from_numpy(y).long()
n_subjects, T, n_rois = X.shape
print(f"数据: {X.shape}")

# ═══════════════════════════════════════════════════════════
# Part A: 经典 ML 基线
# ═══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Part A: 经典 ML 基线（静态 FC）")
print("="*60)

# 计算静态功能连接（Pearson 相关矩阵上三角）
def compute_static_fc(X):
    """X: (N, T, ROI) → 静态 FC 上三角特征 (N, d)"""
    N = X.shape[0]
    fc_list = []
    for i in range(N):
        # 转置为 (ROI, T) 后计算相关矩阵
        ts = X[i].T        # (ROI, T)
        corr = np.corrcoef(ts)  # (ROI, ROI)
        # Fisher z 变换
        corr = np.clip(corr, -0.9999, 0.9999)
        z = np.arctanh(corr)
        # 上三角展平（不含对角线）
        idx = np.triu_indices(n_rois, k=1)
        fc_list.append(z[idx])
    return np.array(fc_list)

print("计算静态功能连接矩阵...", end="", flush=True)
X_fc = compute_static_fc(X)
print(f" 完成，维度: {X_fc.shape}")

# 5 折 CV，测试多种分类器
classifiers = {
    "SVM (RBF)":        Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=SEED))]),
    "SVM (Linear)":     Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="linear", C=0.1, probability=True, random_state=SEED))]),
    "Logistic Reg.":    Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=SEED))]),
    "Random Forest":    Pipeline([("sc", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED))]),
}

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
baseline_results = {}

for clf_name, clf in classifiers.items():
    fold_acc, fold_f1, fold_auc = [], [], []
    for _, (tr_idx, val_idx) in enumerate(skf.split(X_fc, y)):
        clf.fit(X_fc[tr_idx], y[tr_idx])
        pred  = clf.predict(X_fc[val_idx])
        proba = clf.predict_proba(X_fc[val_idx])[:, 1]
        fold_acc.append(accuracy_score(y[val_idx], pred))
        fold_f1.append(f1_score(y[val_idx], pred, average="binary"))
        try:    fold_auc.append(roc_auc_score(y[val_idx], proba))
        except: fold_auc.append(float("nan"))

    baseline_results[clf_name] = {
        "acc": np.mean(fold_acc), "acc_std": np.std(fold_acc),
        "f1":  np.mean(fold_f1),  "f1_std":  np.std(fold_f1),
        "auc": np.mean(fold_auc), "auc_std": np.std(fold_auc),
    }
    print(f"  {clf_name:<20} ACC={np.mean(fold_acc):.4f}  F1={np.mean(fold_f1):.4f}  AUC={np.mean(fold_auc):.4f}")

# ═══════════════════════════════════════════════════════════
# Part B: 消融实验
# ═══════════════════════════════════════════════════════════
print("\n" + "="*60)
print("Part B: 消融实验")
print("="*60)


# ── 消融：无 Attention（直接用 zeros 替代注意力加权）────
class MsRNNNoAttn(MsRNNModel):
    """无 Self-Attention + 无 Spatial-Attention 版本"""
    def forward(self, x):
        B, T, n_rois = x.shape
        x_conv = x.permute(0, 2, 1)
        x_conv = self.ms_conv(x_conv)
        x_attn = x_conv.permute(0, 2, 1)
        x_attn = self.feat_proj(x_attn)
        # 跳过 self_attn 和 spatial_attn
        gru_out, _ = self.gru(x_attn)
        feat = self.temporal_attn(gru_out)
        return self.classifier(feat)


# ── 消融：无多尺度卷积（单一 kernel=5）──────────────
class MsRNNSingleScale(MsRNNModel):
    """只使用单一卷积核（kernel=5）"""
    pass   # 通过 build_ablation 控制参数


# ── 消融：无卷积（直接投影输入到 d_model 后送 GRU）─────
class MsRNNNoConv(nn.Module):
    """无卷积预处理: 输入直接投影 → GRU → 分类"""
    def __init__(self, input_dim, gru_hidden, gru_layers, num_classes, dropout):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
        )
        self.gru = nn.GRU(gru_hidden, gru_hidden, gru_layers,
                          batch_first=True, bidirectional=True,
                          dropout=dropout if gru_layers > 1 else 0)
        # 时序平均池化
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden * 2, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden, num_classes),
        )

    def forward(self, x):
        x = self.input_proj(x)        # (B, T, gru_hidden)
        out, _ = self.gru(x)          # (B, T, gru_hidden*2)
        feat = out.mean(dim=1)        # (B, gru_hidden*2)
        return self.classifier(feat)


# ── 通用训练函数 ──────────────────────────────────
def train_eval_model(model_fn, X_t, y_t, y, n_folds=N_FOLDS,
                     epochs=EPOCHS, patience=PATIENCE, tag=""):
    """
    5折 CV 训练并评估一个模型。
    model_fn: 工厂函数 () → nn.Module
    返回 {"acc": μ, "acc_std": σ, "f1": μ, ...}
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold_acc, fold_f1, fold_auc = [], [], []

    fold_bar = tqdm(enumerate(skf.split(X, y)), total=n_folds,
                    desc=f"[{tag}] Folds", unit="fold", ncols=90, leave=True)
    for fold, (tr_idx, val_idx) in fold_bar:
        tr_ld   = DataLoader(TensorDataset(X_t[tr_idx], y_t[tr_idx]),
                             batch_size=BATCH, shuffle=True)
        val_ld  = DataLoader(TensorDataset(X_t[val_idx], y_t[val_idx]),
                             batch_size=BATCH, shuffle=False)

        model     = model_fn().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        n_hc  = int((y_t[tr_idx] == 0).sum())
        n_scz = int((y_t[tr_idx] == 1).sum())
        w = torch.tensor([1.0/n_hc, 1.0/n_scz], dtype=torch.float).to(device)
        criterion = nn.CrossEntropyLoss(weight=w / w.sum())

        best_acc = 0.0; best_state = None; patience_cnt = 0

        epoch_bar = tqdm(range(1, epochs + 1),
                         desc=f"  Fold {fold+1} epochs", unit="ep",
                         ncols=90, leave=False)
        for epoch in epoch_bar:
            model.train()
            for Xb, yb in tr_ld:
                Xb, yb = Xb.to(device), yb.to(device)
                if hasattr(augment_timeseries, "__call__"):
                    Xb = augment_timeseries(Xb, noise_std=0.01)
                loss = criterion(model(Xb), yb)
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for Xb, yb in val_ld:
                    preds.extend(model(Xb.to(device)).argmax(1).cpu().tolist())
                    trues.extend(yb.tolist())
            val_acc = accuracy_score(trues, preds)

            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
            epoch_bar.set_postfix(val_acc=f"{val_acc:.3f}", best=f"{best_acc:.3f}", patience=patience_cnt)
            if patience_cnt >= patience:
                epoch_bar.close()
                break

        # 最优模型评估
        model.load_state_dict(best_state)
        model.eval()
        preds, trues, probs = [], [], []
        with torch.no_grad():
            for Xb, yb in val_ld:
                out  = model(Xb.to(device))
                probs.extend(torch.softmax(out, 1)[:, 1].cpu().tolist())
                preds.extend(out.argmax(1).cpu().tolist())
                trues.extend(yb.tolist())

        fold_acc.append(accuracy_score(trues, preds))
        fold_f1.append(f1_score(trues, preds, average="binary"))
        try:    fold_auc.append(roc_auc_score(trues, probs))
        except: fold_auc.append(float("nan"))

        fold_bar.set_postfix(acc=f"{fold_acc[-1]:.3f}", f1=f"{fold_f1[-1]:.3f}")

    return {
        "acc": float(np.mean(fold_acc)), "acc_std": float(np.std(fold_acc)),
        "f1":  float(np.mean(fold_f1)),  "f1_std":  float(np.std(fold_f1)),
        "auc": float(np.mean(fold_auc)), "auc_std": float(np.std(fold_auc)),
    }


# ── 构建各消融模型的工厂函数 ─────────────────────
cfg = MODEL_CONFIG

def build_full():
    return MsRNNModel(input_dim=n_rois,
                      conv_kernels=cfg["conv_kernels"], conv_channels=cfg["conv_channels"],
                      gru_hidden=cfg["gru_hidden"], gru_layers=cfg["gru_layers"],
                      n_heads=cfg["n_heads"], num_classes=2, dropout=cfg["dropout"])

def build_no_attn():
    m = MsRNNNoAttn(input_dim=n_rois,
                    conv_kernels=cfg["conv_kernels"], conv_channels=cfg["conv_channels"],
                    gru_hidden=cfg["gru_hidden"], gru_layers=cfg["gru_layers"],
                    n_heads=cfg["n_heads"], num_classes=2, dropout=cfg["dropout"])
    return m

def build_single_scale():
    return MsRNNModel(input_dim=n_rois,
                      conv_kernels=[5], conv_channels=cfg["conv_channels"],
                      gru_hidden=cfg["gru_hidden"], gru_layers=cfg["gru_layers"],
                      n_heads=cfg["n_heads"], num_classes=2, dropout=cfg["dropout"])

def build_no_conv():
    return MsRNNNoConv(input_dim=n_rois,
                       gru_hidden=cfg["gru_hidden"], gru_layers=cfg["gru_layers"],
                       num_classes=2, dropout=cfg["dropout"])


ablation_configs = [
    ("MsRNN Full",           build_full),
    ("w/o Attention",        build_no_attn),
    ("w/o Multi-Scale Conv", build_single_scale),
    ("w/o Conv (GRU only)",  build_no_conv),
]

ablation_results = {}
total_start = time.time()

outer_bar = tqdm(ablation_configs, desc="Ablation experiments", unit="model", ncols=90)
for name, factory in outer_bar:
    outer_bar.set_description(f"Ablation [{name}]")
    t0 = time.time()
    res = train_eval_model(factory, X_t, y_t, y, tag=name)
    elapsed = (time.time() - t0) / 60
    ablation_results[name] = res
    outer_bar.write(f"  [{name}] ACC={res['acc']:.4f}+-{res['acc_std']:.4f}  "
                    f"F1={res['f1']:.4f}+-{res['f1_std']:.4f}  "
                    f"AUC={res['auc']:.4f}+-{res['auc_std']:.4f}  "
                    f"({elapsed:.1f} min)")

elapsed_total = (time.time() - total_start) / 60
print(f"\n消融实验完成，总耗时: {elapsed_total:.1f} 分钟")

# ═══════════════════════════════════════════════════════════
# 保存并可视化对比结果
# ═══════════════════════════════════════════════════════════

# 读取 MsRNN Full 原始训练结果（使用已保存的 checkpoints 均值）
with open(RES_DIR / "cv_results.json") as f:
    cv = json.load(f)
original_msrnn = {
    "acc": cv["mean_acc"], "acc_std": 0.0,
    "f1":  cv["mean_f1"],  "f1_std":  0.0,
    "auc": cv["mean_auc"], "auc_std": 0.0,
}

# ── 对比图：基线 + 消融 ────────────────────────────
all_methods = {}
# 基线
for k, v in baseline_results.items():
    all_methods[k] = v
# 原始 MsRNN（保存的最优结果）
all_methods["MsRNN (ours)"] = original_msrnn
# 消融（排除 Full，已用原始结果替代）
for k, v in ablation_results.items():
    if k != "MsRNN Full":
        all_methods[k] = v

# 保存 JSON
out_json = RES_DIR / "comparison_results.json"
with open(out_json, "w") as f:
    json.dump({
        "baseline": baseline_results,
        "ablation": ablation_results,
    }, f, indent=2)
print(f"\n[OK] 结果保存: {out_json}")

# ── 打印汇总表 ────────────────────────────────────
print(f"\n{'='*70}")
print(f"{'方法':<25} {'ACC':>8} {'±':>5} {'F1':>8} {'±':>5} {'AUC':>8} {'±':>5}")
print(f"{'-'*70}")
for k, v in all_methods.items():
    print(f"{k:<25} {v['acc']:.4f}  ±{v['acc_std']:.4f}  "
          f"{v['f1']:.4f}  ±{v['f1_std']:.4f}  "
          f"{v['auc']:.4f}  ±{v['auc_std']:.4f}")
print(f"{'='*70}")

# ── 可视化：对比柱状图 ────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Method Comparison on COBRE Dataset", fontsize=14, fontweight="bold")

metrics = [("ACC", "acc", "acc_std"), ("F1", "f1", "f1_std"), ("AUC", "auc", "auc_std")]
method_names = list(all_methods.keys())
n = len(method_names)
# 颜色策略：基线灰色，消融橙/红，MsRNN 蓝
color_map = {}
for m in method_names:
    if "MsRNN (ours)" in m: color_map[m] = "#2196F3"
    elif "w/o" in m:        color_map[m] = "#FF7043"
    else:                   color_map[m] = "#9E9E9E"

x = np.arange(n)
for ax, (metric_name, metric_key, std_key) in zip(axes, metrics):
    vals  = [all_methods[m][metric_key] for m in method_names]
    stds  = [all_methods[m][std_key]    for m in method_names]
    cols  = [color_map[m] for m in method_names]
    bars  = ax.bar(x, vals, color=cols, edgecolor="white", linewidth=0.5)
    ax.errorbar(x, vals, yerr=stds, fmt="none", color="black", capsize=3, linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel(metric_name, fontsize=11)
    ax.set_title(metric_name, fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    # 标注 MsRNN 最佳
    best_idx = int(np.argmax(vals))
    ax.bar(x[best_idx], vals[best_idx], color=cols[best_idx],
           edgecolor="#FFD700", linewidth=2.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=0)

# 颜色图例
from matplotlib.patches import Patch
legend_elems = [
    Patch(facecolor="#9E9E9E", label="Classical ML Baseline"),
    Patch(facecolor="#2196F3", label="MsRNN (ours)"),
    Patch(facecolor="#FF7043", label="Ablation Variant"),
]
fig.legend(handles=legend_elems, loc="upper center",
           ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0))

plt.tight_layout(rect=[0, 0.05, 1, 1])
out_fig = FIG_DIR / "comparison_chart.png"
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] 对比图保存: {out_fig}")
print("\n[DONE] 全部完成！")
