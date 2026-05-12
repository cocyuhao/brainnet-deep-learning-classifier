"""
快速演示脚本
一键运行完整流程：数据生成 → 特征提取 → 模型训练 → 评估 → 可解释性分析
"""

import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("  脑功能网络深度学习分类系统")
print("  完整流程演示")
print("=" * 60)

# ── Step 1: 数据预处理与特征提取演示 ──
print("\n[Step 1] 数据预处理与特征提取")
import numpy as np
from brainnet.features import (
    BrainDataPreprocessor, generate_synthetic_dataset,
    StaticFCBuilder, DynamicFCBuilder, TopologyFeatureExtractor
)

preprocessor = BrainDataPreprocessor(tr=2.0)
X, y = generate_synthetic_dataset(n_samples_per_class=30, n_rois=268,
                                    time_steps=200, num_classes=3)
print(f"  合成数据集：X={X.shape}  y={y.shape}  类别分布={np.bincount(y)}")

# 静态 FC
static_builder = StaticFCBuilder(method="pearson")
fc_static = static_builder.build(X[:5])         # 前5个样本
print(f"  静态功能连接矩阵（Pearson）：{fc_static.shape}")

static_snbg = StaticFCBuilder(method="snbg", sparsity=0.1)
fc_snbg = static_snbg.build(X[:5])
print(f"  静态功能连接矩阵（SNBG）  ：{fc_snbg.shape}  "
      f"非零率={np.count_nonzero(fc_snbg[0])/(268*268):.3f}")

# 动态 FC
dyn_builder = DynamicFCBuilder(window_size=50, stride=10)
fc_dynamic = dyn_builder.build(X[0])             # 单样本
print(f"  动态功能连接序列（滑窗）  ：{fc_dynamic.shape}")

# 拓扑特征
try:
    topo = TopologyFeatureExtractor(threshold=0.2,
                                     features=["node_degree", "clustering_coefficient"])
    topo_vec = topo.extract_vector(fc_static[0])
    print(f"  网络拓扑特征向量维度      ：{topo_vec.shape}")
except ImportError:
    print("  [跳过] 拓扑特征需要 networkx，请运行 pip install networkx")

# ── Step 2: 模型构建与参数统计 ──
print("\n[Step 2] 模型构建")
import torch
from brainnet.models import MsRNNModel, LightMsRNNModel, MultiModalFusionModel
from brainnet.config import MODEL_CONFIG

model = MsRNNModel(**{k: MODEL_CONFIG[k] for k in
                       ["input_dim","conv_kernels","conv_channels",
                        "gru_hidden","gru_layers","n_heads",
                        "num_classes","dropout"]})
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  MsRNN（主模型）参数量    ：{n_params:,}")

light = LightMsRNNModel(input_dim=200, num_classes=3)
n_light = sum(p.numel() for p in light.parameters() if p.requires_grad)
print(f"  LightMsRNN（轻量版）参数 ：{n_light:,}  "
      f"（压缩比 {n_params/n_light:.1f}x）")

# 前向传播测试（与 COBRE 数据维度一致：batch=4, T=150, ROI=200）
x_demo = torch.randn(4, 150, 200)
with torch.no_grad():
    logits = model(x_demo)
print(f"  前向传播测试：输入{tuple(x_demo.shape)} → 输出{tuple(logits.shape)}")

# ── Step 3: 快速训练（少量 epoch 演示）──
print("\n[Step 3] 快速训练演示（20 epoch）")
from brainnet.train import train
import argparse

args = argparse.Namespace(n_samples=40, seed=42)

# 临时覆盖 epoch 数为 20 以加速演示
import brainnet.config as cfg
_orig = cfg.TRAIN_CONFIG["epochs"]
cfg.TRAIN_CONFIG["epochs"] = 20
cfg.TRAIN_CONFIG["patience"] = 10

trained_model, test_loader = train(args)
cfg.TRAIN_CONFIG["epochs"] = _orig

# ── Step 4: 可解释性分析 ──
print("\n[Step 4] 可解释性分析（Grad-CAM）")
from brainnet.explainability import GradCAM
from brainnet.utils import plot_roi_importance

device = torch.device("cpu")
trained_model = trained_model.to(device)

gradcam = GradCAM(trained_model, target_layer_name="gru")

# 从 test_loader 取数据，与 trained_model 输入维度一致
X_batch, y_batch = next(iter(test_loader))
X_sample = X_batch[:10].float()
y_sample  = y_batch[:10].long()

x_one = X_sample[:1]
cam = gradcam.compute(x_one, target_class=int(y_sample[0]))
print(f"  Grad-CAM 热力图形状：{cam.shape}  "
      f"最大激活时步：{int(cam.argmax())}")

roi_sens = gradcam.roi_sensitivity(X_sample, y_sample)
top5 = np.argsort(roi_sens)[::-1][:5]
print(f"  Top-5 敏感脑区（ROI 索引）：{top5}")

gradcam.visualize(cam, x=X_sample[0].numpy(),
                  save_path="results/demo_gradcam.png",
                  title="Grad-CAM 演示")
plot_roi_importance(roi_sens, top_k=20,
                    save_path="results/demo_roi_importance.png")

print("\n" + "=" * 60)
print("  演示完成！结果保存在 results/ 目录")
print("  完整评估请运行：python brainnet/evaluate.py")
print("=" * 60)
