# BrainNet Deep Learning Classifier

Deep learning brain functional network classifier covering preprocessing, feature engineering, training, evaluation, and explainability.

## Interview Highlights

- Python deep learning research codebase
- Static/dynamic functional connectivity, topology features, MsRNN, and multimodal fusion
- Includes demo, training, evaluation, figure generation, and thesis material scripts

## Local Run

```powershell
pip install -r requirements.txt
python demo.py
```

## Verification

```powershell
python demo.py
```

---

## Original Project Notes

# 基于深度学习的脑功能网络分类系统

> 毕业设计代码 | 脑功能网络分析 × 深度学习

## 项目结构

```
code/
├── demo.py                        # ← 快速演示入口（推荐首先运行）
├── requirements.txt               # 依赖列表
├── results/                       # 自动生成：图表/评估报告
├── checkpoints/                   # 自动生成：模型检查点
└── brainnet/                      # 核心包
    ├── config.py                  # 全局配置（数据/模型/训练参数）
    ├── utils.py                   # 工具函数（日志/绘图/数据增强）
    ├── train.py                   # 训练脚本
    ├── evaluate.py                # 完整评估与对比实验脚本
    │
    ├── features/                  # 特征工程模块
    │   ├── preprocessing.py       # 数据预处理（带通滤波/去漂移/标准化）
    │   ├── static_fc.py           # 静态功能连接（Pearson / SNBG）
    │   ├── dynamic_fc.py          # 动态功能连接（滑动窗口法）
    │   └── topology.py            # 网络拓扑特征（节点度/聚类系数等）
    │
    ├── models/                    # 深度学习模型模块
    │   ├── attention.py           # 注意力机制（自注意力/空间/时序）
    │   ├── msrnn.py               # MsRNN 主模型 + 轻量化版本
    │   └── fusion.py              # 多模态融合模型（fMRI+EEG）
    │
    └── explainability/            # 可解释性分析模块
        ├── feature_importance.py  # 留一特征法（ROI 重要性）
        └── gradcam.py             # Grad-CAM 可视化
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行演示

```bash
cd code
python demo.py
```

### 3. 完整训练

```bash
python brainnet/train.py --n_samples 80
```

### 4. 完整评估（含对比实验 + 可解释性）

```bash
python brainnet/evaluate.py
```

---

## 研究方案对应关系

| 论文章节 | 对应代码 |
|---------|---------|
| （一）数据预处理 | `features/preprocessing.py` |
| （一）静态功能连接 | `features/static_fc.py` |
| （一）动态功能连接 | `features/dynamic_fc.py` |
| （一）拓扑特征 | `features/topology.py` |
| （二）MsRNN 模型 | `models/msrnn.py` + `models/attention.py` |
| （二）多模态融合 | `models/fusion.py` |
| （三）对比实验 | `evaluate.py` |
| （三）留一特征法 | `explainability/feature_importance.py` |
| （三）Grad-CAM | `explainability/gradcam.py` |
| （四）轻量化 | `models/msrnn.py → LightMsRNNModel` |

---

## 模型架构（MsRNN）

```
输入时间序列 (B, T=200, n_rois=268)
         ↓
多尺度 1D-Conv（核大小 3/5/9，各 64 通道 → 拼接 192 通道）
         ↓
多头自注意力（4 头，关注 ROI 空间关系）
         ↓
空间注意力门控（强化关键脑区特征）
         ↓
双向 GRU（2 层，隐藏维 128 × 2 = 256）
         ↓
时序注意力聚合（所有时刻加权求和）
         ↓
全连接分类头 → 3 类（HC / SCZ / AD）
```

---

## 输出结果说明

运行后 `results/` 目录包含：

| 文件 | 内容 |
|------|------|
| `training_curve.png` | 训练/验证损失与准确率曲线 |
| `confusion_matrix.png` | 测试集混淆矩阵 |
| `gradcam_sample.png` | Grad-CAM 时序热力图 |
| `gradcam_roi_importance.png` | Grad-CAM 脑区重要性排名 |
| `loo_roi_importance.png` | 留一特征法脑区重要性排名 |
| `loo_importance.npy` | ROI 重要性数值数组 |
| `demo_gradcam.png` | 演示用 Grad-CAM 图 |

---

## 注意事项

- **合成数据模式**：本代码默认使用程序生成的合成数据，用于功能验证与演示。  
  接入真实 DPABI 预处理后的 fMRI `.mat` / `.nii` 文件时，替换 `generate_synthetic_dataset` 调用即可。
- **多中心验证**：在 `evaluate.py` 中预留了跨站点划分接口，按中心编号分别作为测试集即可复现跨站点实验。
- **EEG 多模态**：`models/fusion.py` 中的 `MultiModalFusionModel` 支持 fMRI+EEG 联合输入，接入 EEG 特征向量（建议：频带功率 + Alpha/Beta/Gamma 功能连接展平向量）。

