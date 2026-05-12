"""
全局配置文件
脑功能网络深度学习分类项目
"""

# ─────────────────────────── 数据配置 ───────────────────────────
DATA_CONFIG = {
    # Schaefer 2018 图谱 ROI 数量（200 个区域）
    "n_rois": 200,
    # fMRI TR（重复时间，秒）—— COBRE: TR=2s
    "tr": 2.0,
    # COBRE 每被试时间步数（150帧）
    "time_steps": 150,
    # 滑动窗口法参数
    "window_size": 50,        # 窗口长度（时间步）
    "window_stride": 10,      # 滑动步长
    # 数据集划分比例
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    # 随机种子
    "seed": 42,
    # 疾病类别标签 —— COBRE: 健康对照 vs 精神分裂症
    "class_names": ["HC", "SCZ"],
    "num_classes": 2,
}

# ─────────────────────────── 特征配置 ───────────────────────────
FEATURE_CONFIG = {
    # 静态功能连接
    "static_method": "pearson",   # 'pearson' | 'snbg'
    # SNBG 参数
    "snbg_threshold": 0.2,
    "snbg_sparsity": 0.1,
    # 拓扑特征列表
    "topology_features": ["node_degree", "clustering_coefficient",
                          "global_efficiency", "local_efficiency",
                          "betweenness_centrality"],
    # 连接矩阵构建的相关系数阈值（用于图论特征）
    "fc_threshold": 0.2,
}

# ─────────────────────────── 模型配置 ───────────────────────────
MODEL_CONFIG = {
    "input_dim": 200,            # 输入特征维度（Schaefer 200 ROI）
    "time_steps": 150,
    # 多尺度卷积核尺寸
    "conv_kernels": [3, 5, 9],
    # 每个尺度的卷积通道数
    "conv_channels": 64,
    # GRU 隐藏层维度
    "gru_hidden": 128,
    # GRU 层数
    "gru_layers": 2,
    # 注意力头数（Self-Attention）
    "n_heads": 4,
    # Dropout
    "dropout": 0.3,
    # 分类数 —— COBRE: 2（HC / SCZ）
    "num_classes": 2,
    # 多模态融合维度
    "fusion_dim": 256,
}

# ─────────────────────────── 训练配置 ───────────────────────────
TRAIN_CONFIG = {
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "lr_scheduler": "cosine",    # 'cosine' | 'step'
    "patience": 20,              # 早停耐心值
    "device": "auto",            # 'auto' | 'cpu' | 'cuda'
    # 数据增强
    "noise_std": 0.01,
    "use_augmentation": True,
    # 模型保存路径
    "checkpoint_dir": "checkpoints",
    "log_dir": "logs",
}

# ─────────────────────────── 可解释性配置 ───────────────────────
EXPLAIN_CONFIG = {
    # Grad-CAM 目标层名称（在 MsRNNModel 内）
    "gradcam_target_layer": "gru",
    # 留一特征法：重复次数（用于稳定性）
    "loo_repeats": 5,
    # 输出路径
    "output_dir": "results/explainability",
}
