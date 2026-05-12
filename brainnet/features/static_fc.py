"""
静态功能连接矩阵构建模块
支持：
  1. 皮尔逊相关系数 (Pearson Correlation)
  2. SNBG（Sparse Non-negative Brain Graph）稀疏化方法
"""

from __future__ import annotations
import numpy as np
from typing import Literal
from sklearn.covariance import LedoitWolf


class StaticFCBuilder:
    """
    基于 ROI 时间序列构建静态功能连接矩阵。

    Parameters
    ----------
    method   : 'pearson' | 'snbg'
    threshold: 构建稀疏矩阵的相关系数阈值（仅 snbg 有效）
    sparsity : 保留的边比例（0~1，仅 snbg 有效）
    """

    def __init__(self,
                 method: Literal["pearson", "snbg"] = "pearson",
                 threshold: float = 0.2,
                 sparsity: float = 0.1):
        self.method = method
        self.threshold = threshold
        self.sparsity = sparsity

    # ───── 皮尔逊相关 ─────
    def _pearson(self, ts: np.ndarray) -> np.ndarray:
        """
        ts : (T, n_rois)
        返回 : (n_rois, n_rois) 相关矩阵，对角线置 0
        """
        fc = np.corrcoef(ts.T)          # (n_rois, n_rois)
        np.fill_diagonal(fc, 0.0)
        return fc.astype(np.float32)

    # ───── SNBG（稀疏非负脑图）─────
    def _snbg(self, ts: np.ndarray) -> np.ndarray:
        """
        SNBG 流程：
          1. Ledoit-Wolf 收缩估计相关矩阵（提升小样本稳定性）
          2. Fisher-z 变换
          3. 按稀疏度阈值化，保留最强连接
          4. 非负化（取绝对值后仅保留正值）

        ts : (T, n_rois)
        返回 : (n_rois, n_rois)
        """
        # 1. 收缩估计协方差
        lw = LedoitWolf().fit(ts)
        cov = lw.covariance_
        # 协方差 -> 相关
        std = np.sqrt(np.diag(cov))
        std[std == 0] = 1e-8
        fc = cov / np.outer(std, std)
        np.fill_diagonal(fc, 0.0)

        # 2. Fisher-z 变换（压缩极端值）
        fc = np.clip(fc, -0.999, 0.999)
        fc = np.arctanh(fc)

        # 3. 按稀疏度保留 Top-k% 绝对值连接
        n = fc.shape[0]
        triu_idx = np.triu_indices(n, k=1)
        vals = np.abs(fc[triu_idx])
        k = max(1, int(self.sparsity * len(vals)))
        cutoff = np.sort(vals)[::-1][k - 1]

        mask = np.abs(fc) >= cutoff
        fc_sparse = fc * mask

        # 4. 也可叠加绝对阈值
        fc_sparse = fc_sparse * (np.abs(fc_sparse) >= self.threshold)

        # 非负化
        fc_sparse = np.maximum(fc_sparse, 0.0)

        # 对称化
        fc_sparse = (fc_sparse + fc_sparse.T) / 2
        np.fill_diagonal(fc_sparse, 0.0)
        return fc_sparse.astype(np.float32)

    def build(self, ts: np.ndarray) -> np.ndarray:
        """
        ts : (T, n_rois) 或 (N, T, n_rois)
        返回 : (n_rois, n_rois) 或 (N, n_rois, n_rois)
        """
        if ts.ndim == 2:
            return self._dispatch(ts)
        elif ts.ndim == 3:
            return np.stack([self._dispatch(s) for s in ts], axis=0)
        else:
            raise ValueError(f"期望 2D 或 3D 输入，得到 {ts.ndim}D")

    def _dispatch(self, ts: np.ndarray) -> np.ndarray:
        if self.method == "pearson":
            return self._pearson(ts)
        elif self.method == "snbg":
            return self._snbg(ts)
        else:
            raise ValueError(f"未知方法: {self.method}")

    def upper_triangle_vector(self, fc: np.ndarray) -> np.ndarray:
        """
        将对称 FC 矩阵上三角展开为一维向量（去除重复与对角线）。
        fc : (n_rois, n_rois) 或 (N, n_rois, n_rois)
        """
        if fc.ndim == 2:
            idx = np.triu_indices(fc.shape[0], k=1)
            return fc[idx]
        elif fc.ndim == 3:
            n = fc.shape[1]
            idx = np.triu_indices(n, k=1)
            return fc[:, idx[0], idx[1]]
        else:
            raise ValueError("期望 2D 或 3D 输入")
