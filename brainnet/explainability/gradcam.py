"""
Grad-CAM 可视化模块
梯度加权类激活映射（Gradient-weighted Class Activation Mapping）
用于可视化模型在时间序列上关注的核心区域，定位疾病相关脑区与时段。
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False
from pathlib import Path
from typing import Optional


class GradCAM:
    """
    针对 GRU 时序模型的 Grad-CAM 实现。

    工作原理：
      1. 对目标类别的 logit 求梯度
      2. 对 GRU 各时刻输出的梯度作全局均值池化（作为通道权重）
      3. 梯度权重 × 激活图 → 加权求和 → ReLU → 时序热力图
    """

    def __init__(self, model: nn.Module,
                 target_layer_name: str = "gru"):
        """
        model            : 已训练的 MsRNNModel
        target_layer_name: 目标层属性名（如 'gru'）
        """
        self.model = model
        self.target_layer_name = target_layer_name
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._hooks = []
        self._register_hooks()

    # ─────────────── Hook 注册 ─────────────────────────────────

    def _register_hooks(self):
        """注册前向与反向 Hook，捕获激活与梯度。"""
        target = self._get_layer()

        def forward_hook(module, inp, out):
            # GRU 输出为 (output, h_n)，取 output
            if isinstance(out, tuple):
                self._activations = out[0].detach()
            else:
                self._activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            if isinstance(grad_out, tuple):
                self._gradients = grad_out[0].detach()
            else:
                self._gradients = grad_out.detach()

        h1 = target.register_forward_hook(forward_hook)
        h2 = target.register_full_backward_hook(backward_hook)
        self._hooks.extend([h1, h2])

    def _get_layer(self) -> nn.Module:
        """按名称获取目标层（支持嵌套，如 'encoder.gru'）。"""
        module = self.model
        for part in self.target_layer_name.split("."):
            module = getattr(module, part)
        return module

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ─────────────── Grad-CAM 计算 ─────────────────────────────

    def compute(self, x: torch.Tensor,
                target_class: Optional[int] = None) -> np.ndarray:
        """
        计算 Grad-CAM 热力图。

        Parameters
        ----------
        x            : (1, T, n_rois) 单样本张量（需要梯度）
        target_class : 目标类别索引；若为 None 则使用预测类别

        Returns
        -------
        cam : (T,) 归一化热力图（时序维度）
        """
        self.model.eval()
        x = x.clone().requires_grad_(True)

        # 前向传播
        logits = self.model(x)               # (1, num_classes)

        if target_class is None:
            target_class = logits.argmax(dim=-1).item()

        # 反向传播
        self.model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        # 激活：(1, T, hidden_dim)
        acts = self._activations            # (1, T, D)
        grads = self._gradients             # (1, T, D)

        if acts is None or grads is None:
            raise RuntimeError("未能捕获激活/梯度，请确认 target_layer_name 正确")

        # 全局均值池化梯度 → 权重 (D,)
        weights = grads.mean(dim=(0, 1))    # (D,)

        # 加权激活（逐时刻）
        cam = (acts[0] * weights.unsqueeze(0)).sum(dim=-1)  # (T,)
        cam = torch.relu(cam).cpu().numpy()

        # 归一化
        cam_max = cam.max()
        if cam_max > 0:
            cam /= cam_max
        return cam

    # ─────────────── 可视化 ─────────────────────────────────────

    def visualize(self, cam: np.ndarray,
                  x: Optional[np.ndarray] = None,
                  roi_names: Optional[list] = None,
                  save_path: str = "results/gradcam.png",
                  title: str = "Grad-CAM 时序热力图"):
        """
        绘制 Grad-CAM 热力图。

        Parameters
        ----------
        cam       : (T,) 热力图
        x         : (T, n_rois) 原始时间序列（可选，叠加显示）
        roi_names : ROI 标签列表
        save_path : 输出文件路径
        """
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        T = len(cam)
        t_axis = np.arange(T)

        fig, axes = plt.subplots(2, 1, figsize=(14, 6),
                                  gridspec_kw={"height_ratios": [1, 3]})

        # 上图：时序热力图
        ax0 = axes[0]
        extent = [0, T, 0, 1]
        ax0.imshow(cam.reshape(1, -1), aspect="auto",
                   extent=extent, cmap="hot", vmin=0, vmax=1)
        ax0.set_xlabel("时间步")
        ax0.set_yticks([])
        ax0.set_title(title)

        # 下图：叠加信号（若提供原始时间序列）
        ax1 = axes[1]
        if x is not None:
            # 取前 5 个 ROI 显示
            n_show = min(5, x.shape[1])
            for i in range(n_show):
                label = roi_names[i] if roi_names else f"ROI-{i+1}"
                ax1.plot(t_axis, x[:, i], alpha=0.6, linewidth=0.8,
                         label=label)
            ax1.legend(fontsize=8, loc="upper right")

        # 在信号图上叠加热力图透明色条
        ax1.imshow(cam.reshape(1, -1), aspect="auto",
                   extent=[0, T, ax1.get_ylim()[0], ax1.get_ylim()[1]]
                   if x is not None else [0, T, 0, 1],
                   cmap="hot", alpha=0.3, vmin=0, vmax=1)
        ax1.set_xlabel("时间步")
        ax1.set_ylabel("信号幅值")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Grad-CAM 图已保存至 {save_path}")

    def roi_sensitivity(self, x_batch: torch.Tensor,
                         labels: torch.Tensor) -> np.ndarray:
        """
        批量计算各 ROI 在时间维度上的 Grad-CAM 平均激活值，
        并映射回 ROI 维度，得到 ROI 级别的敏感性分数。

        x_batch : (N, T, n_rois)
        返回    : (n_rois,) ROI 敏感性得分
        """
        n_rois = x_batch.shape[-1]
        roi_scores = np.zeros(n_rois)

        for i in range(len(x_batch)):
            xi = x_batch[i:i+1].clone()
            label = int(labels[i].item())
            cam = self.compute(xi, target_class=label)     # (T,)

            # 将时序热力图与 ROI 信号的方差结合：
            # 方差大的 ROI 在热力图高激活时段的信号变化贡献更大
            xi_np = x_batch[i].cpu().numpy()               # (T, n_rois)
            weighted_var = (xi_np ** 2 * cam[:, None]).mean(axis=0)  # (n_rois,)
            roi_scores += weighted_var

        roi_scores /= len(x_batch)
        # 归一化
        if roi_scores.max() > 0:
            roi_scores /= roi_scores.max()
        return roi_scores
