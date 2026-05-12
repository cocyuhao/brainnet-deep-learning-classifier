"""
注意力机制模块
包含：
    1. SelfAttention      — 多头自注意力（时间位置关系建模）
    2. SpatialAttention   — 逐时间步门控（历史命名保留）
    3. TemporalAttention  — 时序注意力（GRU 输出聚合）
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────── 多头自注意力 ───────────────────────

class SelfAttention(nn.Module):
    """
    多头自注意力层（用于时间位置之间的关系建模）。

    输入  : (B, L, d_model)  — B=batch, L=序列长度（在 MsRNN 中为时间步）, d_model=特征维
    输出  : (B, L, d_model)
    """

    def __init__(self, d_model: int, n_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须整除 n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, _ = x.shape

        # 线性投影并分拆多头
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            # (B, L, d_model) -> (B, n_heads, L, d_k)
            return t.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        Q = split_heads(self.q_proj(x))
        K = split_heads(self.k_proj(x))
        V = split_heads(self.v_proj(x))

        # 缩放点积注意力
        scale = math.sqrt(self.d_k)
        attn = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, h, L, L)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)                         # (B, h, L, d_k)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.out_proj(out)

        # 残差 + LayerNorm
        return self.norm(x + self.dropout(out))


# ─────────────────────── 逐时间步门控（历史命名保留） ───────────────────────

class SpatialAttention(nn.Module):
    """
    逐位置门控模块：对序列中的每个位置生成一个标量 sigmoid 门控值。

    当前 MsRNN 实现里，该模块接收 (B, T, d_feat) 的时间特征序列，
    因此 attn_weights 对应的是逐时间步门控，而不是 200 个 ROI 的显式权重。

    输入  : (B, L, d_feat)
    输出  : (B, L, d_feat)  — 加权后的序列特征
    权重  : (B, L, 1)       — 可通过 attn_weights 属性获取
    """

    def __init__(self, d_feat: int, reduction: int = 4):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_feat, d_feat // reduction),
            nn.ReLU(),
            nn.Linear(d_feat // reduction, 1),
            nn.Sigmoid(),
        )
        self.attn_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, L, d_feat)
        w = self.attn(x)              # (B, L, 1)
        self.attn_weights = w.detach()
        return x * w


# ─────────────────────────── 时序注意力 ─────────────────────────

class TemporalAttention(nn.Module):
    """
    时序注意力池化：将 GRU 所有时刻的隐藏状态加权聚合。

    输入  : (B, T, hidden_dim)
    输出  : (B, hidden_dim)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h : (B, T, hidden_dim)
        e = self.score(h).squeeze(-1)     # (B, T)
        alpha = F.softmax(e, dim=1)       # (B, T)
        # 加权求和
        out = (h * alpha.unsqueeze(-1)).sum(dim=1)  # (B, hidden_dim)
        return out
