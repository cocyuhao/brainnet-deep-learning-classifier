"""
多尺度卷积-注意力-GRU 混合模型（MsRNN）
架构：
  输入时间序列 (B, T, n_rois)
       ↓
  多尺度 1D-Conv（并行，不同卷积核大小）
       ↓
  特征拼接 → SelfAttention（时间位置关系）→ SpatialAttention（逐时间步门控）
       ↓
  双向 GRU（时序建模）
       ↓
  TemporalAttention（时序聚合）
       ↓
  全连接分类头
"""

from __future__ import annotations
import torch
import torch.nn as nn
from .attention import SelfAttention, SpatialAttention, TemporalAttention


class MultiScaleConvBlock(nn.Module):
    """
    多尺度 1D 卷积特征提取块。

    对输入 (B, n_rois, T) 使用多个不同核大小的卷积，
    并将结果在通道维拼接。
    """

    def __init__(self, in_channels: int,
                 out_channels: int,
                 kernel_sizes: list = None,
                 dropout: float = 0.2):
        super().__init__()
        kernel_sizes = kernel_sizes or [3, 5, 9]
        self.branches = nn.ModuleList()
        for k in kernel_sizes:
            branch = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=k,
                          padding=k // 2, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.branches.append(branch)
        self.n_scales = len(kernel_sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, in_channels, T)
        返回 : (B, out_channels * n_scales, T)
        """
        outs = [branch(x) for branch in self.branches]
        return torch.cat(outs, dim=1)


class MsRNNModel(nn.Module):
    """
    多尺度卷积循环神经网络（主分类模型）。

    Parameters
    ----------
    input_dim   : ROI 数量（默认 268）
    time_steps  : 时间序列长度
    conv_kernels: 多尺度卷积核大小列表
    conv_channels: 每个尺度的卷积输出通道数
    gru_hidden  : GRU 隐藏层维度
    gru_layers  : GRU 层数
    n_heads     : 自注意力头数
    num_classes : 分类数
    dropout     : Dropout 比率
    """

    def __init__(self,
                 input_dim: int = 268,
                 time_steps: int = 200,
                 conv_kernels: list = None,
                 conv_channels: int = 64,
                 gru_hidden: int = 128,
                 gru_layers: int = 2,
                 n_heads: int = 4,
                 num_classes: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        conv_kernels = conv_kernels or [3, 5, 9]

        # ── 多尺度 1D-Conv（输入通道 = n_rois，时间维做卷积）──
        self.ms_conv = MultiScaleConvBlock(
            in_channels=input_dim,
            out_channels=conv_channels,
            kernel_sizes=conv_kernels,
            dropout=dropout,
        )
        # 卷积后的维度
        conv_out_dim = conv_channels * len(conv_kernels)  # 拼接

        # ── 自注意力（在时间位置维度上）──
        # 先对特征维投影到 d_model（需整除 n_heads）
        d_model = conv_out_dim
        # 若 d_model 不整除 n_heads，向上取整
        if d_model % n_heads != 0:
            d_model = (d_model // n_heads + 1) * n_heads
        self.feat_proj = nn.Linear(conv_out_dim, d_model) if d_model != conv_out_dim else nn.Identity()

        self.self_attn = SelfAttention(d_model=d_model,
                                       n_heads=n_heads,
                                       dropout=dropout)
        # 历史类名沿用 SpatialAttention，但当前实现实际执行逐时间步门控。
        self.spatial_attn = SpatialAttention(d_feat=d_model)

        # ── 双向 GRU ──
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        # 双向 GRU 输出维度 = gru_hidden * 2
        self.temporal_attn = TemporalAttention(gru_hidden * 2)

        # ── 分类头 ──
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden * 2, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, n_rois)
        返回 : (B, num_classes) logits
        """
        B, T, n_rois = x.shape

        # Conv1d 需要 (B, C, L)，这里 C=n_rois，L=T
        x_conv = x.permute(0, 2, 1)                    # (B, n_rois, T)
        x_conv = self.ms_conv(x_conv)                  # (B, conv_out, T)

        # 转回 (B, T, conv_out) 送入注意力
        x_attn = x_conv.permute(0, 2, 1)              # (B, T, conv_out)
        x_attn = self.feat_proj(x_attn)               # (B, T, d_model)
        x_attn = self.self_attn(x_attn)               # (B, T, d_model)
        x_attn = self.spatial_attn(x_attn)            # (B, T, d_model)

        # GRU
        gru_out, _ = self.gru(x_attn)                 # (B, T, gru_hidden*2)

        # 时序注意力聚合
        feat = self.temporal_attn(gru_out)             # (B, gru_hidden*2)

        return self.classifier(feat)                   # (B, num_classes)

    def get_feature(self, x: torch.Tensor) -> torch.Tensor:
        """提取 GRU 最终特征向量（用于可解释性分析）。"""
        B, T, n_rois = x.shape
        x_conv = x.permute(0, 2, 1)
        x_conv = self.ms_conv(x_conv)
        x_attn = x_conv.permute(0, 2, 1)
        x_attn = self.feat_proj(x_attn)
        x_attn = self.self_attn(x_attn)
        x_attn = self.spatial_attn(x_attn)
        gru_out, _ = self.gru(x_attn)
        return self.temporal_attn(gru_out)


# ─────────────────────── 轻量化版本（剪枝/量化前的基础版）──────

class LightMsRNNModel(MsRNNModel):
    """
    轻量化 MsRNN，用于临床实时诊断场景的计算优化版本。
    主要调整：减少卷积通道数、GRU 层数、使用 GRU 代替双向 GRU。
    """

    def __init__(self,
                 input_dim: int = 268,
                 num_classes: int = 3,
                 **kwargs):
        super().__init__(
            input_dim=input_dim,
            conv_kernels=[3, 5],       # 仅两个尺度
            conv_channels=32,          # 减半通道数
            gru_hidden=64,
            gru_layers=1,
            n_heads=2,
            num_classes=num_classes,
            dropout=0.2,
            **kwargs,
        )
