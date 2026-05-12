"""
动态功能连接构建模块
基于滑动窗口法（Sliding Window）计算 fMRI 时间序列的动态功能连接序列
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, List


class DynamicFCBuilder:
    """
    滑动窗口动态功能连接矩阵序列生成器。

    工作流程：
      1. 在时间序列上以固定步长滑动窗口
      2. 对每段窗口内的 ROI 信号计算皮尔逊相关矩阵
      3. 返回 FC 矩阵序列（形状：n_windows × n_rois × n_rois）

    Parameters
    ----------
    window_size : 每个窗口的时间步数
    stride      : 滑动步长（时间步）
    vectorize   : 是否将每个窗口 FC 矩阵展开为上三角向量
    """

    def __init__(self,
                 window_size: int = 50,
                 stride: int = 10,
                 vectorize: bool = False):
        self.window_size = window_size
        self.stride = stride
        self.vectorize = vectorize

    def build(self, ts: np.ndarray) -> np.ndarray:
        """
        ts : (T, n_rois) — 单样本时间序列
        返回 : (n_windows, n_rois, n_rois) 或 (n_windows, n_pairs) [若 vectorize=True]
        """
        T, n_rois = ts.shape
        windows = self._slice_windows(ts)   # List of (window_size, n_rois)
        fc_seq = np.stack([self._window_fc(w) for w in windows], axis=0)
        # fc_seq : (n_windows, n_rois, n_rois)
        if self.vectorize:
            idx = np.triu_indices(n_rois, k=1)
            fc_seq = fc_seq[:, idx[0], idx[1]]  # (n_windows, n_pairs)
        return fc_seq.astype(np.float32)

    def build_batch(self, ts_batch: np.ndarray) -> np.ndarray:
        """
        ts_batch : (N, T, n_rois)
        返回 : (N, n_windows, n_rois, n_rois)
        """
        return np.stack([self.build(ts) for ts in ts_batch], axis=0)

    def _slice_windows(self, ts: np.ndarray) -> List[np.ndarray]:
        """将时间序列切分为滑动窗口列表。"""
        T = ts.shape[0]
        windows = []
        start = 0
        while start + self.window_size <= T:
            windows.append(ts[start: start + self.window_size])
            start += self.stride
        if not windows:
            # 时间序列短于窗口：整段作为一个窗口
            windows.append(ts)
        return windows

    @staticmethod
    def _window_fc(window: np.ndarray) -> np.ndarray:
        """
        window : (window_size, n_rois)
        返回 : (n_rois, n_rois) 皮尔逊相关矩阵
        """
        fc = np.corrcoef(window.T)
        # 处理 NaN（方差为 0 的 ROI）
        fc = np.nan_to_num(fc, nan=0.0)
        np.fill_diagonal(fc, 0.0)
        return fc

    def n_windows(self, time_steps: int) -> int:
        """计算给定时间序列长度将产生多少个窗口。"""
        count = 0
        start = 0
        while start + self.window_size <= time_steps:
            count += 1
            start += self.stride
        return max(count, 1)

    def state_sequence(self, fc_seq: np.ndarray,
                       n_states: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于 k-means 聚类将 FC 序列离散化为脑网络状态序列。

        Parameters
        ----------
        fc_seq   : (n_windows, n_rois, n_rois) 或 (n_windows, n_pairs)
        n_states : 状态数量

        Returns
        -------
        labels   : (n_windows,) 每个窗口对应的状态标签
        centers  : (n_states, n_pairs) 状态中心
        """
        from sklearn.cluster import KMeans

        if fc_seq.ndim == 3:
            n_rois = fc_seq.shape[1]
            idx = np.triu_indices(n_rois, k=1)
            X = fc_seq[:, idx[0], idx[1]]
        else:
            X = fc_seq

        km = KMeans(n_clusters=n_states, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        return labels, km.cluster_centers_

    def temporal_statistics(self, fc_seq: np.ndarray) -> np.ndarray:
        """
        提取动态 FC 序列的时序统计特征：
          均值、标准差、最大值、最小值（在窗口维度上统计）

        fc_seq : (n_windows, n_rois, n_rois)
        返回   : (4, n_rois, n_rois) — 4种统计量
        """
        stats = np.stack([
            fc_seq.mean(axis=0),
            fc_seq.std(axis=0),
            fc_seq.max(axis=0),
            fc_seq.min(axis=0),
        ], axis=0)
        return stats.astype(np.float32)
