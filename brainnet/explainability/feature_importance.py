"""
留一特征法（Leave-One-ROI-Out）脑区重要性分析
通过依次屏蔽单个 ROI 的信号，测量分类性能下降量，
量化每个脑区对模型决策的贡献度。
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from typing import Callable, Optional
from pathlib import Path


class LeaveOneROIOut:
    """
    留一 ROI 特征重要性分析器。

    评估策略：
      对每个 ROI_i，将该 ROI 的时间序列置零（或替换为均值），
      前向传播并记录预测置信度下降量作为该 ROI 的重要性得分。

    Parameters
    ----------
    model      : 已训练的分类模型（输入 (B, T, n_rois)）
    device     : 运算设备
    mask_mode  : 'zero'（置零）| 'mean'（替换为全局均值）
    """

    def __init__(self, model: nn.Module,
                 device: torch.device,
                 mask_mode: str = "zero"):
        self.model = model.eval()
        self.device = device
        self.mask_mode = mask_mode

    def _baseline_score(self, x: torch.Tensor,
                         label: int) -> float:
        """计算基线（不屏蔽任何 ROI）时目标类别的预测概率。"""
        with torch.no_grad():
            logits = self.model(x.to(self.device))
            prob = torch.softmax(logits, dim=-1)
            return prob[0, label].item()

    def _masked_score(self, x: torch.Tensor, roi_idx: int,
                       label: int) -> float:
        """屏蔽第 roi_idx 个 ROI 后的目标类别预测概率。"""
        x_masked = x.clone()
        if self.mask_mode == "zero":
            x_masked[:, :, roi_idx] = 0.0
        elif self.mask_mode == "mean":
            x_masked[:, :, roi_idx] = x[:, :, roi_idx].mean()
        with torch.no_grad():
            logits = self.model(x_masked.to(self.device))
            prob = torch.softmax(logits, dim=-1)
            return prob[0, label].item()

    def compute_importance(self,
                            X: np.ndarray,
                            y: np.ndarray,
                            n_rois: Optional[int] = None) -> np.ndarray:
        """
        在整个数据集上计算每个 ROI 的平均重要性得分。

        Parameters
        ----------
        X       : (N, T, n_rois) numpy 数组
        y       : (N,) 标签数组
        n_rois  : 若为 None 则从 X.shape[-1] 推断

        Returns
        -------
        importance : (n_rois,) 每个 ROI 的重要性得分（越大越重要）
        """
        if n_rois is None:
            n_rois = X.shape[-1]
        importance = np.zeros(n_rois, dtype=np.float32)
        N = len(X)

        print(f"留一特征法：共 {n_rois} 个 ROI，{N} 个样本")
        for roi_idx in range(n_rois):
            drop_sum = 0.0
            for i in range(N):
                x = torch.from_numpy(X[i:i+1]).float()
                label = int(y[i])
                base = self._baseline_score(x, label)
                masked = self._masked_score(x, roi_idx, label)
                drop_sum += (base - masked)
            importance[roi_idx] = drop_sum / N

            if (roi_idx + 1) % 20 == 0:
                print(f"  进度：{roi_idx + 1}/{n_rois}")

        # 归一化到 [0, 1]
        imp_min = importance.min()
        imp_max = importance.max()
        if imp_max > imp_min:
            importance = (importance - imp_min) / (imp_max - imp_min)
        return importance

    def top_k_rois(self, importance: np.ndarray, k: int = 20) -> np.ndarray:
        """返回 Top-k 重要 ROI 的索引（降序排列）。"""
        return np.argsort(importance)[::-1][:k]

    def save_importance(self, importance: np.ndarray,
                         save_path: str = "results/roi_importance.npy"):
        """保存重要性数组。"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, importance)
        print(f"ROI 重要性数组已保存至 {save_path}")
