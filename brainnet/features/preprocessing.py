"""
数据预处理模块
- 模拟 DPABI 输出的标准化 fMRI/EEG 时间序列
- 提供合成数据集生成（用于无真实数据时的调试与演示）
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from scipy import signal
from sklearn.preprocessing import StandardScaler


class BrainDataPreprocessor:
    """
    对 fMRI ROI 时间序列执行标准预处理流程：
      1. 带通滤波（0.01–0.1 Hz）
      2. 去线性漂移
      3. 全局信号回归（可选）
      4. z-score 标准化
    """

    def __init__(self, tr: float = 2.0,
                 low_freq: float = 0.01,
                 high_freq: float = 0.1,
                 global_signal_regression: bool = False):
        """
        Parameters
        ----------
        tr : TR（重复时间），单位秒
        low_freq / high_freq : 带通滤波截止频率（Hz）
        global_signal_regression : 是否进行全局信号回归
        """
        self.tr = tr
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.gsr = global_signal_regression
        self.fs = 1.0 / tr  # 采样率

    def bandpass_filter(self, ts: np.ndarray) -> np.ndarray:
        """
        对时间序列做带通滤波。
        ts : (T, n_rois) — T 为时间步，n_rois 为 ROI 数量
        """
        nyq = 0.5 * self.fs
        low = self.low_freq / nyq
        high = self.high_freq / nyq
        # 限制在有效范围
        low = np.clip(low, 1e-4, 0.999)
        high = np.clip(high, low + 1e-4, 0.999)
        b, a = signal.butter(4, [low, high], btype="band")
        return signal.filtfilt(b, a, ts, axis=0)

    def detrend(self, ts: np.ndarray) -> np.ndarray:
        """移除线性漂移。"""
        return signal.detrend(ts, axis=0)

    def global_signal_regression(self, ts: np.ndarray) -> np.ndarray:
        """全局信号回归：从每个 ROI 信号中移除全脑均值信号。"""
        gs = ts.mean(axis=1, keepdims=True)  # (T, 1)
        # 最小二乘回归并减去贡献
        beta = np.linalg.lstsq(gs, ts, rcond=None)[0]  # (1, n_rois)
        return ts - gs @ beta

    def normalize(self, ts: np.ndarray) -> np.ndarray:
        """对每个 ROI 时间序列做 z-score 标准化。"""
        scaler = StandardScaler()
        return scaler.fit_transform(ts)  # (T, n_rois)

    def process(self, ts: np.ndarray) -> np.ndarray:
        """
        完整预处理流程。
        ts : (T, n_rois)
        返回 : (T, n_rois)
        """
        ts = self.detrend(ts)
        ts = self.bandpass_filter(ts)
        if self.gsr:
            ts = self.global_signal_regression(ts)
        ts = self.normalize(ts)
        return ts


# ─────────────────────────── 合成数据集生成 ───────────────────────────

def generate_synthetic_dataset(
    n_samples_per_class: int = 50,
    n_rois: int = 268,
    time_steps: int = 200,
    num_classes: int = 3,
    tr: float = 2.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成合成脑功能时间序列数据集，用于调试与演示。

    不同类别在特定 ROI 子集的相关性上存在显著差异，
    模拟真实脑疾病的功能连接异常模式。

    Returns
    -------
    X : (N, T, n_rois)  — 时间序列样本
    y : (N,)            — 类别标签 {0, 1, ..., num_classes-1}
    """
    rng = np.random.RandomState(seed)
    all_X, all_y = [], []

    # 每类对应"异常"ROI组（模拟疾病特异性脑区）
    abnormal_rois = {
        0: slice(0, 0),          # 正常人：无异常
        1: slice(0, 40),         # 精神分裂症：默认模式网络
        2: slice(80, 120),       # 阿尔茨海默病：海马-内嗅皮层
    }

    preprocessor = BrainDataPreprocessor(tr=tr)

    for cls in range(num_classes):
        for _ in range(n_samples_per_class):
            # 基础独立噪声信号
            ts = rng.randn(time_steps, n_rois).astype(np.float32)

            # 向异常 ROI 注入共同成分（增强相关性）
            ab = abnormal_rois.get(cls, slice(0, 0))
            if ab.start != ab.stop:
                common = rng.randn(time_steps, 1) * 1.5
                ts[:, ab] += common

            # 标准预处理（简化版：仅去漂移与标准化，避免合成信号滤波失真）
            ts = preprocessor.detrend(ts)
            ts = preprocessor.normalize(ts)

            all_X.append(ts)
            all_y.append(cls)

    X = np.stack(all_X, axis=0)   # (N, T, n_rois)
    y = np.array(all_y, dtype=np.int64)

    # 随机打乱
    idx = rng.permutation(len(y))
    return X[idx], y[idx]
