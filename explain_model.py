"""
可解释性分析脚本：
  1. 梯度显著性（Saliency Map）→ 每个 ROI 对分类的重要性
  2. 时序注意力权重可视化（哪些时间步最重要）
  3. Top-20 重要脑区柱状图
  4. HC vs SCZ 脑区重要性差异图

需要：已训练的 fold checkpoints
输出到：results/figures/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brainnet.dataset import load_cobre_dataset
from brainnet.models import MsRNNModel
from brainnet.config import MODEL_CONFIG
from brainnet.utils import set_seed, get_device
from tqdm import tqdm

# ── 配置 ────────────────────────────────────────
SEED     = 42
N_FOLDS  = 5
CKPT_DIR = Path("checkpoints")
FIG_DIR  = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

set_seed(SEED)
device = get_device()
print(f"设备: {device}")

# ── 数据 ─────────────────────────────────────────
X, y = load_cobre_dataset()
X_t  = torch.from_numpy(X).float()
y_t  = torch.from_numpy(y).long()
n_rois = X.shape[2]
print(f"数据: {X.shape}  n_rois={n_rois}")

def build_model():
    return MsRNNModel(
        input_dim    = n_rois,
        conv_kernels = MODEL_CONFIG["conv_kernels"],
        conv_channels= MODEL_CONFIG["conv_channels"],
        gru_hidden   = MODEL_CONFIG["gru_hidden"],
        gru_layers   = MODEL_CONFIG["gru_layers"],
        n_heads      = MODEL_CONFIG["n_heads"],
        num_classes  = 2,
        dropout      = MODEL_CONFIG["dropout"],
    ).to(device)


# ── Hook: 提取 TemporalAttention 权重 ─────────────
def get_temporal_attn_weights(model, x_tensor):
    """提取时序注意力 softmax 权重 (B, T)"""
    weights_store = {}

    def hook_fn(module, inp, out):
        # inp[0] 是 h: (B, T, hidden_dim)
        h = inp[0]
        e = module.score(h).squeeze(-1)         # (B, T)
        alpha = torch.softmax(e, dim=1)         # (B, T)
        weights_store["alpha"] = alpha.detach().cpu().numpy()

    # 挂钩到 temporal_attn 整个模块
    handle = model.temporal_attn.register_forward_hook(hook_fn)

    model.eval()
    with torch.no_grad():
        _ = model(x_tensor.to(device))

    handle.remove()
    return weights_store.get("alpha")  # (B, T)


# ── 梯度显著性（Integrated Gradients 近似）────────
def compute_saliency(model, X_t, y_t, target_class=1):
    """
    计算输入梯度：对 target_class（SCZ=1）的 logit 求对输入的梯度。
    返回 (N, T, n_rois) 绝对梯度均值
    """
    model.eval()
    all_grads = []
    # 分批处理防止内存溢出
    bs = 16
    for i in range(0, len(X_t), bs):
        xb = X_t[i:i+bs].to(device).requires_grad_(True)
        out = model(xb)
        score = out[:, target_class].sum()
        score.backward()
        grad = xb.grad.abs().detach().cpu().numpy()  # (B, T, n_rois)
        all_grads.append(grad)
    return np.concatenate(all_grads, axis=0)


# ── 主循环：逐折提取 ─────────────────────────────
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

all_roi_importance_hc  = []   # 每折 HC 样本的 ROI 重要性
all_roi_importance_scz = []   # 每折 SCZ 样本的 ROI 重要性
all_temporal_weights   = []   # spatial_attn 时步权重

for fold, (_, val_idx) in enumerate(tqdm(skf.split(X, y), total=N_FOLDS,
                                          desc="Extracting saliency", unit="fold", ncols=90)):
    ckpt = CKPT_DIR / f"fold{fold+1}_best.pth"
    if not ckpt.exists():
        print(f"  [!] checkpoint not found: {ckpt}, skip"); continue
    print(f"  Processing Fold {fold+1}...")

    model = build_model()
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    val_x = X_t[val_idx]
    val_y = y_t[val_idx].numpy()

    # 梯度显著性
    grads = compute_saliency(model, val_x, val_y, target_class=1)
    # grads: (N_val, T, n_rois) → 对时间维度求均值 → (N_val, n_rois)
    roi_importance = grads.mean(axis=1)  # (N_val, n_rois)

    hc_mask  = val_y == 0
    scz_mask = val_y == 1

    if hc_mask.sum() > 0:
        all_roi_importance_hc.append(roi_importance[hc_mask].mean(axis=0))
    if scz_mask.sum() > 0:
        all_roi_importance_scz.append(roi_importance[scz_mask].mean(axis=0))

    # 时序注意力权重（从 spatial_attn 获取）
    model.eval()
    with torch.no_grad():
        _ = model(val_x.to(device))
    w = model.spatial_attn.attn_weights  # (N_val, T, 1) or None
    if w is not None:
        all_temporal_weights.append(w.squeeze(-1).cpu().numpy().mean(axis=0))  # (T,)

print("特征提取完成")

# 均值汇总
mean_roi_hc  = np.mean(all_roi_importance_hc,  axis=0)  # (n_rois,)
mean_roi_scz = np.mean(all_roi_importance_scz, axis=0)  # (n_rois,)
mean_temporal = np.mean(all_temporal_weights, axis=0) if all_temporal_weights else None

roi_diff = mean_roi_scz - mean_roi_hc   # 差值越大 = SCZ特异性越高

# ── Schaefer ROI 标注（网络前缀）─────────────────
# 如果 atlas 数据里有标签文件，尝试读取
roi_labels = [f"ROI-{i+1}" for i in range(n_rois)]  # 默认数字编号
label_file = Path("data/atlas/schaefer_2018") / "Schaefer2018_200Parcels_7Networks_order.txt"
if label_file.exists():
    try:
        import pandas as pd
        df = pd.read_csv(label_file, sep="\t", header=None)
        roi_labels = df.iloc[:n_rois, 1].tolist()
        # 只保留网络名称后缀
        roi_labels = [str(l).split("_", 2)[-1] if "_" in str(l) else str(l) for l in roi_labels]
        print(f"  [OK] Read {len(roi_labels)} ROI labels")
    except Exception as e:
        print(f"  [!] Failed to read labels: {e}")
else:
    print(f"  [i] ROI label file not found, using numeric index")

# ── 图3：Top-20 ROI 重要性（SCZ 视角）───────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("ROI Importance Analysis (MsRNN, Gradient Saliency)", fontsize=14, fontweight="bold")

# 左：SCZ 组 Top-20
top_n = 20
top_idx = np.argsort(mean_roi_scz)[::-1][:top_n]
ax = axes[0]
colors = plt.cm.Reds(np.linspace(0.35, 0.85, top_n))[::-1]
ax.barh(range(top_n), mean_roi_scz[top_idx], color=colors)
ax.set_yticks(range(top_n))
ax.set_yticklabels([roi_labels[i] for i in top_idx], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("Mean Gradient Saliency")
ax.set_title("Top-20 ROIs (SCZ group)", fontsize=12)
ax.grid(axis="x", alpha=0.3)

# 右：SCZ - HC 差值 Top-20（SCZ 特异性脑区）
top_diff_idx = np.argsort(roi_diff)[::-1][:top_n]
ax2 = axes[1]
vals = roi_diff[top_diff_idx]
bar_colors = ["#E63946" if v > 0 else "#457B9D" for v in vals]
ax2.barh(range(top_n), vals, color=bar_colors)
ax2.set_yticks(range(top_n))
ax2.set_yticklabels([roi_labels[i] for i in top_diff_idx], fontsize=7)
ax2.invert_yaxis()
ax2.axvline(0, color="black", linewidth=0.8)
ax2.set_xlabel("SCZ − HC Saliency Difference")
ax2.set_title("SCZ-specific ROIs (SCZ > HC)", fontsize=12)
ax2.grid(axis="x", alpha=0.3)

plt.tight_layout()
out3 = FIG_DIR / "roi_importance.png"
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Saved: {out3}")

# ── 图4：时序注意力热图 ───────────────────────────
if mean_temporal is not None:
    T = len(mean_temporal)
    fig, ax = plt.subplots(figsize=(12, 3))
    x_axis = np.arange(T) * 2.0  # TR=2s → 秒
    ax.plot(x_axis, mean_temporal, color="#4C72B0", lw=1.5)
    ax.fill_between(x_axis, mean_temporal.min(), mean_temporal,
                    alpha=0.25, color="#4C72B0")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Attention Weight", fontsize=12)
    ax.set_title("Temporal Attention Weights (mean over all subjects & folds)", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out4 = FIG_DIR / "temporal_attention.png"
    plt.savefig(out4, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved: {out4}")

# ── 图5：全 ROI 重要性热图（网络分组）────────────
fig, ax = plt.subplots(figsize=(14, 4))
x = np.arange(n_rois)
ax.plot(x, mean_roi_hc,  label="HC",  color="#457B9D", lw=1.2, alpha=0.8)
ax.plot(x, mean_roi_scz, label="SCZ", color="#E63946", lw=1.2, alpha=0.8)
ax.fill_between(x, mean_roi_hc, mean_roi_scz,
                where=mean_roi_scz > mean_roi_hc,
                alpha=0.15, color="#E63946", label="SCZ > HC")
ax.fill_between(x, mean_roi_hc, mean_roi_scz,
                where=mean_roi_hc > mean_roi_scz,
                alpha=0.15, color="#457B9D", label="HC > SCZ")
ax.set_xlabel("ROI Index (Schaefer 2018, 200 parcels)", fontsize=12)
ax.set_ylabel("Mean Gradient Saliency", fontsize=12)
ax.set_title("ROI Importance Profile — HC vs SCZ", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
out5 = FIG_DIR / "roi_hc_vs_scz.png"
plt.savefig(out5, dpi=150, bbox_inches="tight")
plt.close()
print(f"[OK] Saved: {out5}")

print(f"\n所有可解释性图表保存至: {FIG_DIR.resolve()}")
