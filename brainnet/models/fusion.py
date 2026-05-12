"""
多模态特征融合模型
融合 fMRI 衍生的时间序列特征与 EEG 衍生的频域特征，
通过自适应加权全连接层实现特征级融合。
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .msrnn import MsRNNModel


class EEGEncoder(nn.Module):
    """
    EEG 特征编码器。
    将 EEG 频带功率/功能连接向量编码为固定维度嵌入。

    输入  : (B, eeg_feat_dim)
    输出  : (B, embed_dim)
    """

    def __init__(self, eeg_feat_dim: int, embed_dim: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(eeg_feat_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class AdaptiveFusion(nn.Module):
    """
    自适应加权多模态融合层。
    学习每个模态特征的贡献度权重。

    输入  : List[(B, modal_dim)] — 每个模态的特征向量列表
    输出  : (B, fusion_dim)
    """

    def __init__(self, modal_dims: list, fusion_dim: int = 256,
                 dropout: float = 0.3):
        super().__init__()
        n_modals = len(modal_dims)
        # 门控网络：输出各模态权重
        total_dim = sum(modal_dims)
        self.gate = nn.Sequential(
            nn.Linear(total_dim, n_modals * 2),
            nn.ReLU(),
            nn.Linear(n_modals * 2, n_modals),
            nn.Softmax(dim=-1),          # 权重归一化
        )
        # 各模态特征映射到同一维度
        self.projections = nn.ModuleList([
            nn.Linear(d, fusion_dim) for d in modal_dims
        ])
        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: list) -> torch.Tensor:
        """
        features : List of (B, modal_dim)
        """
        # 门控权重
        concat = torch.cat(features, dim=-1)   # (B, total_dim)
        weights = self.gate(concat)             # (B, n_modals)

        # 加权融合
        fused = torch.zeros_like(self.projections[0](features[0]))
        for i, (feat, proj) in enumerate(zip(features, self.projections)):
            w = weights[:, i:i+1]              # (B, 1)
            fused = fused + w * proj(feat)

        return self.norm(self.dropout(fused))


class MultiModalFusionModel(nn.Module):
    """
    多模态脑功能网络分类模型。
    融合 fMRI 时间序列（通过 MsRNN 提取特征）与 EEG 频带特征。

    Parameters
    ----------
    fmri_input_dim : fMRI ROI 数量
    eeg_feat_dim   : EEG 输入特征维度
    gru_hidden     : MsRNN 内部 GRU 隐藏维度
    fusion_dim     : 融合后的嵌入维度
    num_classes    : 分类数
    """

    def __init__(self,
                 fmri_input_dim: int = 268,
                 eeg_feat_dim: int = 512,
                 gru_hidden: int = 128,
                 fusion_dim: int = 256,
                 num_classes: int = 3,
                 dropout: float = 0.3):
        super().__init__()

        # fMRI 编码器（MsRNN 去掉最后分类头）
        self.fmri_encoder = MsRNNModel(
            input_dim=fmri_input_dim,
            gru_hidden=gru_hidden,
            num_classes=num_classes,   # 先建完整模型，下面替换分类头
            dropout=dropout,
        )
        fmri_embed_dim = gru_hidden * 2    # 双向 GRU

        # EEG 编码器
        self.eeg_encoder = EEGEncoder(
            eeg_feat_dim=eeg_feat_dim,
            embed_dim=fusion_dim // 2,
            dropout=dropout,
        )

        # 自适应融合模块
        self.fusion = AdaptiveFusion(
            modal_dims=[fmri_embed_dim, fusion_dim // 2],
            fusion_dim=fusion_dim,
            dropout=dropout,
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, num_classes),
        )

    def forward(self, fmri: torch.Tensor,
                eeg: torch.Tensor) -> torch.Tensor:
        """
        fmri : (B, T, n_rois)
        eeg  : (B, eeg_feat_dim)
        返回 : (B, num_classes) logits
        """
        fmri_feat = self.fmri_encoder.get_feature(fmri)  # (B, gru_hidden*2)
        eeg_feat = self.eeg_encoder(eeg)                  # (B, fusion_dim//2)

        fused = self.fusion([fmri_feat, eeg_feat])        # (B, fusion_dim)
        return self.classifier(fused)
