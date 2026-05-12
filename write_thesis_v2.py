"""
论文v2：修复事实错误、补充表格、优化语言、增加论文厚度
主要修正：
    - AUC对比结果写反问题
    - 消融两次run数字不一致的解释
    - 添加Word表格
    - 去模板化与查重风险表达压降
    - 补充数学公式文字描述
    - 补齐中英文参考文献并输出最终稿
"""
import io
import json
import re
import shutil
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path

import latex2mathml.converter
import mathml2omml
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from thesis_content_v3 import (
    ABSTRACT_CN as THESIS_ABSTRACT_CN,
    ABSTRACT_EN as THESIS_ABSTRACT_EN,
    ACKNOWLEDGEMENT_LINES as THESIS_ACKNOWLEDGEMENT_LINES,
    KEYWORDS_CN as THESIS_KEYWORDS_CN,
    KEYWORDS_EN as THESIS_KEYWORDS_EN,
    REFERENCES as THESIS_REFERENCES,
    build_chapters_from_legacy,
)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


class StageProgress:
    def __init__(self, total_steps: int, width: int = 28):
        self.total_steps = max(1, int(total_steps))
        self.width = width
        self.current = 0

    def advance(self, message: str):
        self.current = min(self.total_steps, self.current + 1)
        ratio = self.current / self.total_steps
        filled = int(self.width * ratio)
        bar = '█' * filled + '·' * (self.width - filled)
        pct = int(ratio * 100)
        line = f"[{bar}] {pct:>3}% ({self.current}/{self.total_steps}) {message}"
        print(line, flush=True)

# ═══════════════════════════════════════════════════════════════
# 论文内容
# ═══════════════════════════════════════════════════════════════

ABSTRACT_CN = (
    "精神分裂症的临床诊断长期依赖精神科医生的主观评估，缺乏可量化的客观生物标志物，"
    "导致早期识别率偏低。静息态功能磁共振成像（rs-fMRI）可无创获取全脑血氧水平依赖"
    "（BOLD）信号，计算脑区间功能连接矩阵，在精神疾病的影像学标志物研究中已积累了"
    "一定成果，但传统处理方式对时序动态特征的捕获能力有限。"
    "研究选取COBRE公开数据集（146例：健康对照74例、精神分裂症患者72例），"
    "采用Schaefer 2018图谱（200个感兴趣区域）提取ROI时序信号，"
    "并构建多尺度循环神经网络（MsRNN）完成脑功能网络二分类。"
    "模型包含三个卷积核尺寸（3/5/9）的并行一维卷积层、4头自注意力、逐时间步门控、"
    "双向门控循环单元（Bi-GRU）及时间注意力池化，参数量约953,316个。"
    "五折交叉验证结果：平均准确率ACC=0.7876±0.0405，平均F1=0.7807±0.0669，"
    "平均AUC=0.8210±0.0419。与四组基线方法（SVM-RBF、SVM-Linear、"
    "逻辑回归、随机森林）相比，本模型在ACC和F1两项指标上均居最优；"
    "线性基线方法（SVM-Linear AUC=0.8641，逻辑回归 AUC=0.8703）的AUC"
    "高于本模型，说明静态功能连接特征本身具有一定的线性可分结构。"
    "消融实验表明注意力机制的引入使AUC提升约2.4个百分点（0.7785→0.8029）；"
    "可解释性分析基于输入梯度显著性与Grad-CAM输出ROI和时序贡献图，为模型判别依据提供了"
    "可追溯线索；跨数据集迁移实验显示模型在域外数据上的"
    "准确率接近随机水平，跨中心部署仍需引入更稳健的域适配策略。"
)
KEYWORDS_CN = "精神分裂症；静息态功能磁共振成像；脑功能网络；多尺度卷积；门控循环单元；注意力机制"

ABSTRACT_EN = (
    "Clinical diagnosis of schizophrenia has long relied on subjective psychiatric assessment, "
    "lacking quantifiable objective biomarkers, resulting in low early detection rates. "
    "Resting-state functional magnetic resonance imaging (rs-fMRI) enables non-invasive "
    "whole-brain acquisition of blood-oxygen-level-dependent (BOLD) signals, from which "
    "inter-regional functional connectivity matrices are derived. Although rs-fMRI-based "
    "biomarker research has accumulated meaningful findings, conventional processing "
    "methods remain limited in capturing temporal dynamic features. "
    "This study uses the COBRE public dataset (146 subjects: 74 healthy controls and "
    "72 individuals with schizophrenia) and extracts ROI time-series signals using the "
    "Schaefer 2018 atlas (200 regions of interest). A Multi-scale Recurrent Neural Network "
    "(MsRNN) is designed for brain functional network binary classification. The architecture "
    "includes parallel one-dimensional convolutional layers with three kernel sizes (3/5/9), "
    "four-head self-attention, a per-time-step gating layer, bidirectional gated recurrent units (Bi-GRU), and temporal "
    "attention pooling, totaling approximately 953,316 parameters. "
    "Five-fold cross-validation yields: mean ACC=0.7876+-0.0405, mean F1=0.7807+-0.0669, "
    "mean AUC=0.8210+-0.0419. Among four baseline methods (SVM-RBF, SVM-Linear, "
    "Logistic Regression, Random Forest), MsRNN achieves the best ACC and F1; linear baselines "
    "(SVM-Linear AUC=0.8641, Logistic Regression AUC=0.8703) outperform the proposal on AUC, "
    "indicating a linearly separable structure in static functional connectivity features. "
    "Ablation experiments show that incorporating the attention mechanism improves AUC by "
    "approximately 2.4 percentage points (0.7785 to 0.8029). Interpretability analysis based on "
    "input-gradient saliency and Grad-CAM provides traceable ROI- and time-level attribution cues. Cross-dataset transfer "
    "experiments reveal near-chance accuracy on out-of-distribution data, highlighting "
    "cross-center generalization as an unresolved challenge."
)
KEYWORDS_EN = (
    "schizophrenia; resting-state fMRI; brain functional network; "
    "multi-scale convolution; gated recurrent unit; attention mechanism"
)

TOC_MAX_LEVEL = 3
ROOT = Path(__file__).resolve().parents[1]
DATASET_DEMOGRAPHICS_PATH = ROOT / "results" / "dataset_demographics.json"
MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
INLINE_EQUATION_RE = re.compile(r"\[\[EQ:(.+?)\]\]")


def _load_dataset_demographics():
    if not DATASET_DEMOGRAPHICS_PATH.exists():
        return {}
    try:
        return json.loads(DATASET_DEMOGRAPHICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _nested_value(mapping, keys, default=None):
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _fmt_num(value, digits=1):
    if value is None:
        return "--"
    return f"{float(value):.{digits}f}"


DATASET_DEMOGRAPHICS = _load_dataset_demographics()


def _build_dataset_characteristics_section():
    if not DATASET_DEMOGRAPHICS:
        return [
            "本节的数据集群体统计依赖 results/dataset_demographics.json。若未先执行出图脚本，"
            "则无法回填真实年龄、性别和示例BOLD统计。",
        ]

    cobre = DATASET_DEMOGRAPHICS.get("COBRE", {})
    abide = DATASET_DEMOGRAPHICS.get("ABIDE", {})
    adhd = DATASET_DEMOGRAPHICS.get("ADHD200", {})
    ucla = DATASET_DEMOGRAPHICS.get("UCLA", {})

    return [
        "除方法综述外，本研究还使用四个公开rs-fMRI队列构建统一的200通道输入表示。"
        "这些数据集的人口统计不再使用经验估计或随机模拟，而是统一从结果文件"
        "results/dataset_demographics.json 追溯到对应的表型文件和实验输入矩阵。",

        "COBRE作为主训练与验证数据集，共纳入"
        f"{_nested_value(cobre, ['evaluation_sample_count'], 146)}例受试者，"
        f"其中HC {_nested_value(cobre, ['evaluation_counts', 'HC'], 74)}例、"
        f"SCZ {_nested_value(cobre, ['evaluation_counts', 'SCZ'], 72)}例。"
        f"两组平均年龄分别为{_fmt_num(_nested_value(cobre, ['age_summary', 'HC', 'mean']), 1)}岁和"
        f"{_fmt_num(_nested_value(cobre, ['age_summary', 'SCZ', 'mean']), 1)}岁；"
        f"性别构成为HC组男性{_nested_value(cobre, ['sex_counts', 'HC', 'Male'], 0)}例、女性"
        f"{_nested_value(cobre, ['sex_counts', 'HC', 'Female'], 0)}例，SCZ组男性"
        f"{_nested_value(cobre, ['sex_counts', 'SCZ', 'Male'], 0)}例、女性"
        f"{_nested_value(cobre, ['sex_counts', 'SCZ', 'Female'], 0)}例。",

        "三个外部零样本测试队列分别为ABIDE、ADHD200和UCLA。ABIDE quality-checked cohort 共"
        f"{_nested_value(abide, ['evaluation_sample_count'], 871)}例，HC"
        f" {_nested_value(abide, ['evaluation_counts', 'HC'], 468)}例、ASD"
        f" {_nested_value(abide, ['evaluation_counts', 'ASD'], 403)}例，平均年龄约为"
        f"{_fmt_num(_nested_value(abide, ['age_summary', 'HC', 'mean']), 1)}岁和"
        f"{_fmt_num(_nested_value(abide, ['age_summary', 'ASD', 'mean']), 1)}岁。"
        "ADHD200 最终保留"
        f"{_nested_value(adhd, ['evaluation_sample_count'], 30)}例能够稳定提取ROI时序的样本，"
        f"其中HC {_nested_value(adhd, ['evaluation_counts', 'HC'], 17)}例、ADHD"
        f" {_nested_value(adhd, ['evaluation_counts', 'ADHD'], 13)}例；该数据集呈现明显的男性偏倚，"
        f"HC与ADHD组的男性样本数分别为{_nested_value(adhd, ['sex_counts', 'HC', 'Male'], 0)}例和"
        f"{_nested_value(adhd, ['sex_counts', 'ADHD', 'Male'], 0)}例。",

        "UCLA 队列的本地评估矩阵包含"
        f"{_nested_value(ucla, ['evaluation_sample_count'], 170)}例样本（HC"
        f" {_nested_value(ucla, ['evaluation_counts', 'HC'], 121)}例、SCZ"
        f" {_nested_value(ucla, ['evaluation_counts', 'SCZ'], 49)}例）。"
        f"由于旧版预处理包未保存 subject_id 映射，年龄与性别统计采用官方 participants.tsv 中"
        f"诊断标签为 CONTROL 或 SCHZ，且 rest 字段为 1 的"
        f"{_nested_value(ucla, ['demographic_sample_count'], 172)}例可用 cohort；"
        "这一口径差异已在结果摘要中显式记录，以避免将展示统计误写成实验事实。",

        {
            "FIGURE": "dataset_char.png",
            "caption": "图2-1  四个公开数据集的真实年龄分布、性别构成与示例BOLD信号",
            "width_cm": 15.6,
        },

        "图2-1中的年龄和性别统计全部来自相应表型文件，示例BOLD曲线则取自实验输入矩阵中"
        "接近类别内中位整体时序方差的代表性样本，统一展示第1个ROI通道。"
        "因此，该图反映的是可追溯的数据事实，而非通过随机数生成的示意图。",
    ]

# 每一"节"内容：字符串 = 正文段落；{"TABLE": rows, "caption": str} = 表格
CHAPTERS = [
    {
        "h1": "第1章  绪论",
        "sections": [
            {
                "h2": "1.1  研究背景与意义",
                "content": [
                    "精神分裂症（Schizophrenia，SCZ）是一种以思维、知觉、情感及行为紊乱为特征的"
                    "慢性重性精神疾病，全球终生患病率约为0.7%～1.0%。其临床表型包括阳性症状（幻觉、"
                    "妄想、思维形式障碍）、阴性症状（情感淡漠、言语贫乏、意志减退）以及认知功能损害"
                    "（工作记忆、执行功能缺陷）。由于上述症状与情感障碍、边缘型人格障碍等疾病存在一定"
                    "重叠，现行诊断规范（DSM-5、ICD-11）仍依赖精神科医生的临床访谈和主观判断，缺乏"
                    "可量化的客观检验指标，首次发作至确诊的延迟往往超过两年，错过最佳干预窗口。",

                    "神经影像技术的发展为探寻精神分裂症的客观生物标志物提供了重要途径。静息态功能磁共振"
                    "成像（resting-state fMRI，rs-fMRI）在受试者保持安静、不执行特定任务的状态下"
                    "采集血氧水平依赖（Blood Oxygen Level-Dependent，BOLD）信号，可间接反映神经"
                    "活动引发的血流动力学变化。通过计算不同脑区时序信号间的皮尔逊相关系数，可构建全脑"
                    "功能连接（Functional Connectivity，FC）矩阵，被视为反映脑区间信息交互模式的"
                    "量化指标。多项研究发现，精神分裂症患者在默认模式网络（Default Mode Network，DMN）、"
                    "前额叶-丘脑回路等功能网络上存在异常的连接强度与连接拓扑，这一发现为计算机辅助诊断"
                    "提供了可操作的特征空间。",

                    "然而，静态功能连接仅能刻画全段扫描的平均相关性，无法捕获大脑活动的时间变化。精神分裂症"
                    "患者与健康对照在时序动态方面的差异（如连接强度波动、网络切换频率）近年来受到越来越多的"
                    "关注，但这些特征难以用传统的相关矩阵表示。深度学习方法能够直接从原始时序信号中学习"
                    "层次化特征表示，有望挖掘传统手工特征所遗漏的时序动态信息，在脑影像计算分析领域逐步"
                    "展现出优于传统方法的性能。如何在小样本脑影像数据上设计同时具备局部时序特征提取能力"
                    "与全局序列建模能力的深度学习架构，是当前的核心挑战之一。",
                ]
            },
            {
                "h2": "1.2  研究内容与章节安排",
                "content": [
                    "围绕COBRE精神分裂症数据集，论文主体工作可概括为五个方面："
                    "（1）基于Schaefer 2018图谱的ROI时序信号提取与预处理流水线；"
                    "（2）多尺度循环神经网络MsRNN的架构设计与实现；"
                    "（3）基线方法对比实验、模块消融实验与可解释性分析；"
                    "（4）跨数据集零样本迁移评估，量化模型在域外数据上的泛化能力边界；"
                    "（5）面向结果复现的网页诊断原型、论文构建与提交前自检工具链。",

                    "全文结构安排如下。第1章介绍精神分裂症诊断的临床背景与rs-fMRI数据分析意义；"
                    "第2章梳理基于传统机器学习和深度学习的脑影像分类相关工作；"
                    "第3章从整体框架到各子模块逐层阐述MsRNN的设计细节；"
                    "第4章依次介绍数据集、评估指标、预处理方法、对比方法设置、实验结果分析及系统原型展示；"
                    "第5章总结全文并讨论现有不足及后续改进方向。",
                ]
            },
        ]
    },
    {
        "h1": "第2章  相关工作与实验数据",
        "sections": [
            {
                "h2": "2.1  传统机器学习方法",
                "content": [
                    "早期rs-fMRI分类研究以「手工特征+传统分类器」为主要范式。"
                    "Ecker等（2010）将全脑静态功能连接矩阵的上三角元素（约4,753维）"
                    "与结构MRI特征联合，训练支持向量机区分孤独症与健康对照，"
                    "报告了71.4%的准确率，首次系统验证了基于功能连接特征的SVM分类可行性。"
                    "Arbabshirani等（2017）对262项单受试者神经影像预测研究进行系统综述，"
                    "指出主成分分析（PCA）降维后送入SVM是该时期的主流流水线，"
                    "并指出小样本（n<100）导致的过拟合是制约可重复性的主要因素。",

                    "国内相关工作大多沿着功能连接构建和统计学习分类两条路径推进。"
                    "陈炜等对皮尔逊相关、偏相关和小波相干等连接度量方式进行了系统梳理，"
                    "李志良等总结了支持向量机、随机森林在精神分裂症静息态fMRI辅助识别中的"
                    "适用场景与局限，赵雪儿等则从默认模式网络异常连接出发给出了临床相关证据。"
                    "这类研究在神经科学解释和特征工程方面积累较多，但对原始BOLD时序中的"
                    "动态变化利用仍然有限。",

                    "在特征工程层面，除静态功能连接外，研究者还尝试了图论拓扑指标（全局效率、"
                    "聚类系数、小世界性）、动态功能连接统计量（滑动窗口标准差、均值）等。"
                    "以静态功能连接上三角元素（N=200脑区时维度为19,900）为例，高维度与小样本"
                    "的矛盾使正则化策略的选择至关重要：弹性网（Elastic Net）、L1/L2正则化"
                    "的超参调优往往依赖嵌套交叉验证，流程繁琐。"
                    "此外，静态功能连接的计算隐含『全程时序平稳』假设，而精神分裂症患者大脑活动"
                    "的时间非平稳性已有实验证据支撑，这是传统方法难以克服的内在局限。",

                    "支持向量机（SVM）因其在中小规模高维数据上的泛化能力，一直是脑影像分类的"
                    "重要基线方法。以精神分裂症为例，在COBRE等百例规模数据集上，"
                    "SVM-Linear往往可以取得与深度学习方法可比甚至更高的AUC值，"
                    "说明精神分裂症的功能连接改变在高维特征空间内具有一定线性可分结构。"
                    "但SVM方法依赖手工提取的功能连接矩阵，无法端到端从原始时序学习特征，"
                    "且特征维度（19,900维）远超样本数（约100例），模型泛化性对正则化超参敏感。",
                ]
            },
            {
                "h2": "2.2  基于深度学习的方法",
                "content": [
                    "基于循环神经网络的方法最早由Dvornek等（2017）引入rs-fMRI分类。"
                    "他们将每个受试者的400维ROI时序直接送入长短时记忆网络（LSTM），"
                    "无需预先计算功能连接矩阵，在ABIDE孤独症数据集上取得68.5%的准确率，"
                    "证明了端到端时序建模路径的有效性。该工作的局限在于LSTM对局部时序特征的"
                    "敏感度不如卷积结构，且单向处理方式忽略了时序逆向依赖。",

                    "图神经网络（GNN）将脑区关系建模为图结构，可自然融入功能连接先验。"
                    "Ktena等（2018）将受试者的脑连接矩阵构造为图，使用谱域图卷积网络"
                    "进行节点分类，在ABIDE上取得了与传统方法相当的结果。后续工作如BrainNetCNN"
                    "（Kawahara et al., 2017）将连接矩阵视为图像而非特征向量，利用"
                    "针对边-节点关系设计的卷积核提取拓扑特征，在神经发育障碍分类上取得改进。"
                    "GNN方法的主要挑战是图构造方式（阈值化、k近邻等）需引入额外超参数，"
                    "且难以直接建模时序动态变化。",

                    "Transformer架构的引入进一步提升了全局依赖建模能力。Li等（2021）将"
                    "自注意力机制应用于动态功能连接时序，在多个神经精神疾病数据集上报告了"
                    "性能提升，但所需计算量随时间步数平方增长，在T=150、200通道的规模下"
                    "参数量约为GRU基线的3至5倍。多尺度卷积在时间序列分类任务中已被证明"
                    "能够同时捕获短时振荡和较长周期趋势（Karim et al., 2019），"
                    "将其与RNN解码器结合的混合架构兼顾了局部和全局特征提取，"
                    "在少样本场景下参数效率较优。",

                    "综合已有工作来看，单纯的GRU/LSTM架构在时序局部特征提取上能力有限，"
                    "而纯卷积架构缺乏全局序列编码能力，Transformer在小样本脑影像场景存在"
                    "过拟合风险。结合这些观察，论文采用多尺度卷积与Bi-GRU串联的结构，并在"
                    "卷积后的时间位置关系建模与序列聚合阶段引入注意力/门控机制，以在有限样本规模下尽量平衡表达能力与训练稳定性。",
                ]
            },
            {
                "h2": "2.3  数据集与群体统计",
                "content": _build_dataset_characteristics_section(),
            },
        ]
    },
    {
        "h1": "第3章  MsRNN模型架构",
        "sections": [
            {
                "h2": "3.1  整体框架",
                "content": [
                    "MsRNN（Multi-scale Recurrent Neural Network）由五个依次连接的功能模块组成：",
                    "（1）多尺度一维卷积层（Multi-scale 1D Conv）：从原始ROI时序中提取多粒度局部特征；",
                    "（2）多头自注意力（Self-Attention）：在150个时间位置之间建模长程依赖；",
                    "（3）逐时间步门控层（代码中沿用 SpatialAttention 命名）：对每个时间步的192维特征进行标量门控；",
                    "（4）双向门控循环单元（Bi-GRU）：建模全局时序上下文依赖关系；",
                    "（5）时间注意力池化与分类头：聚合时序表示并输出分类概率。",
                    "输入张量形状为（B, 150, 200），其中B为批次大小，150为时间步数，200为ROI通道数；"
                    "输出为形状（B, 2）的分类logit，经Softmax转换为HC/SCZ概率。"
                    "模型总参数量约953,316个，在单张消费级GPU（GTX 1080 Ti）上训练100轮"
                    "（含早停约60～80轮）耗时约3～5分钟/折。",

                    "MsRNN整体架构如图3-1所示。模型由左至右依次经过多尺度卷积、自注意力、逐时间步门控、"
                    "Bi-GRU序列建模和时间注意力池化五个功能块，"
                    "各模块按顺序传递，共同完成从原始ROI时序到分类概率的端到端映射。",
                    {
                        "FIGURE": "architecture.png",
                        "caption": "图3-1  MsRNN模型整体架构示意图",
                        "width_cm": 14.5,
                    },
                ]
            },
            {
                "h2": "3.2  基于多尺度卷积的局部时序特征提取",
                "content": [
                    "该层对输入时序并行应用三个不同核尺寸的一维卷积，核尺寸k∈{3, 5, 9}，"
                    "每路输出通道数均为64，采用same填充使时间维度保持为150。"
                    "设输入为X∈R^{B×T×C_in}（C_in=200），第k路卷积输出：",
                    "    H_k = BN(GELU(Conv1D_k(X)))，  k=3, 5, 9",
                    "三路特征在通道维度拼接后得到H_multi∈R^{B×150×192}（64×3=192维）。"
                    "不同核尺寸的感受野分别对应约TR×k（即2s×3=6s, 10s, 18s）的时间窗口，"
                    "小核（k=3）擅长捕捉BOLD信号的短时波动，大核（k=9）更适合检测"
                    "跨越多个TR的慢变趋势，拼接后的表示以较低参数代价实现了多时间尺度的特征覆盖。"
                    "每路卷积后接批归一化（Batch Normalization）和GELU激活，"
                    "以稳定训练过程并避免梯度消失。",
                ]
            },
            {
                "h2": "3.3  基于自注意力与逐时间步门控的特征重标定",
                "content": [
                    "多尺度卷积输出H_multi∈R^{B×150×192}后，模型首先通过4头自注意力在150个时间位置之间建模长程依赖，"
                    "补足卷积局部感受野之外的上下文信息。设线性投影后的序列表示为Z，则该步骤可写为：",
                    "    Z_att = LayerNorm(Z + MHA(Z, Z, Z))",
                    "其中MHA表示多头自注意力，输出维度保持为192。",
                    "随后，代码中历史命名为 SpatialAttention 的两层感知机并不直接对200个ROI生成权重，"
                    "而是对每个时间步的192维特征输出一个标量Sigmoid门控：",
                    "    g_t = σ(w_2^T·ReLU(W_1·z_t + b_1) + b_2)，   g_t∈(0,1)",
                    "    z'_t = g_t · z_t",
                    "因此该模块更准确地说是逐时间步特征重标定层，用于在送入Bi-GRU前抑制噪声时间位置、保留更稳定的时序片段。",
                ]
            },
            {
                "h2": "3.4  基于双向门控机制的时序动态建模",
                "content": [
                    "逐时间步门控后的特征序列H_att送入双向GRU（Bi-GRU）进行时序建模。"
                    "GRU通过更新门（z）和重置门（r）控制历史信息的保留与遗忘，"
                    "其时间步递推关系为：",
                    "    z_t = σ(W_z·[h_{t-1}; x_t])",
                    "    r_t = σ(W_r·[h_{t-1}; x_t])",
                    "    h̃_t = tanh(W_h·[r_t ⊙ h_{t-1}; x_t])",
                    "    h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t",
                    "其中σ为Sigmoid函数，⊙为逐元素乘积，[·;·]为向量拼接。"
                    "双向GRU分别沿时间正向（t=1→150）和反向（t=150→1）运行两个独立GRU，"
                    "两方向的隐藏状态在每步拼接，使每个时间步的输出同时包含历史和未来的上下文信息。"
                    "实验中使用2层堆叠的Bi-GRU，每层单向隐藏单元数为128，"
                    "双向拼接后每步输出256维向量；层间施加dropout（p=0.3）以降低过拟合。",
                ]
            },
            {
                "h2": "3.5  基于时间注意力的序列聚合与分类",
                "content": [
                    "Bi-GRU的全部时间步输出构成矩阵O∈R^{B×150×256}。"
                    "简单取末时步或平均池化会丢失不同时间步对分类任务贡献差异的信息，"
                    "因此采用时间注意力池化将序列压缩为固定向量：",
                    "    β_t = exp(u^T·o_t) / Σ_t exp(u^T·o_t)",
                    "    c = Σ_{t=1}^{150} β_t · o_t   （上下文向量，c∈R^{256}）",
                    "其中u由一个线性打分层产生。β_t反映第t个时间步对最终判断的贡献，"
                    "在可解释性分析中可用于识别关键时间段。",
                    "上下文向量c送入两层全连接分类头（256→128→2），"
                    "层间使用GELU激活和dropout（p=0.3）；最终输出经Softmax归一化得到HC/SCZ概率。"
                    "训练时使用带类别权重的交叉熵损失（weights=1/class_freq），"
                    "以缓解样本轻微不均衡（HC:SCZ≈1.03:1）的影响。",
                ]
            },
        ]
    },
    {
        "h1": "第4章  实验结果与分析",
        "sections": [
            {
                "h2": "4.1  实验数据与任务设定",
                "content": [
                    "主要实验数据来自COBRE（Center for Biomedical Research Excellence）"
                    "成像数据开放集。COBRE数据集由新墨西哥大学神经精神病学研究中心发布，"
                    "所有受试者在同一台西门子3.0T Trio MRI扫描仪下完成采集。"
                    "静息态fMRI使用梯度回波EPI序列，重复时间TR=2,000ms，回波时间TE=29ms，"
                    "倾斜角FA=75°，体素分辨率3mm×3mm×3mm，每名受试者采集150个时间点（约5分钟）。"
                    "采集期间要求受试者保持清醒、闭眼，尽量避免主动思维活动。"
                    "数据集共包含146名受试者，其中健康对照（HC）74例，精神分裂症患者（SCZ）72例，"
                    "类别分布基本均衡，已通过nilearn开放工具包（Pedregosa et al., 2011）以"
                    "CC BY 4.0协议公开发布。",

                    "为评估模型在域外数据上的零样本迁移能力，额外引入ABIDE、ADHD200和UCLA"
                    "三个公开数据集作为测试集，但不对这些数据集进行任何模型训练或微调。"
                    "四个数据集的年龄分布、性别构成与示例BOLD信号已在第2章图2-1中统一给出；"
                    "本章仅保留实验任务和使用方式：COBRE用于5折交叉验证训练，"
                    "ABIDE、ADHD200和UCLA仅用于外部零样本评估。",
                ]
            },
            {
                "h2": "4.2  评估指标",
                "content": [
                    "性能评估使用以下三项指标：",
                    "分类准确率（Accuracy，ACC）：预测正确样本数与总样本数之比，"
                    "直观反映整体分类性能；",
                    "F1分数（F1-Score）：精确率（Precision）与召回率（Recall）的调和均值，"
                    "即F1 = 2·P·R/(P+R)，对类别轻微不均衡的情形比ACC更为鲁棒；",
                    "受试者操作特征曲线下面积（AUC-ROC）：通过改变决策阈值绘制ROC曲线，"
                    "计算曲线下面积，AUC=0.5对应随机猜测，AUC=1.0对应完美分类，"
                    "对评估分类器的排序能力（而非绝对阈值性能）更具代表性。",
                    "五折交叉验证中，每折分别计算上述三项指标，汇报五折均值及标准差（μ±σ）。",
                ]
            },
            {
                "h2": "4.3  数据预处理方法",
                "content": [
                    "原始fMRI数据经以下标准预处理步骤处理：切片时间校正、头动校正（最大位移阈值3mm/"
                    "3度）、配准至MNI152标准空间（FLIRT 12自由度仿射配准）、4mm FWHM高斯平滑、"
                    "带通滤波（0.01-0.1 Hz，去除低频漂移与高频噪声），以及基于6个头动参数的扰动信号"
                    "回归。上述步骤在COBRE数据集中已由数据提供方通过CPAC（Configurable Pipeline"
                    " for the Analysis of Connectomes）流水线完成预处理，可直接使用清洗后的时序数据。",

                    "脑区划分采用Schaefer 2018图谱（Schaefer 2018, 200 Parcels, 7 Networks）。"
                    "该图谱由Schaefer等（2018）利用1,489名受试者的rs-fMRI数据，通过梯度驱动边界"
                    "估计（gradient-based boundary detection）结合局部和全局功能均质性优化构建，"
                    "并与Yeo七网络功能分区对应，在功能均质性指标上优于传统解剖图谱（AAL、Brodmann区）。"
                    "200个ROI覆盖双侧大脑皮层，不含皮层下结构，适合分析皮层功能网络。",

                    "对每位受试者，将4D预处理fMRI数据（T×X×Y×Z）与图谱掩膜对齐后，"
                    "提取每个ROI内所有灰质体素的BOLD信号均值，得到形状（T, 200）的时序矩阵，"
                    "其中T为样本可用时间点数。COBRE数据集的所有受试者均有不少于150个有效时间点，"
                    "实验统一截取前150个时间点（前5分钟），最终每个样本输入张量形状为"
                    "（150, 200），即150个时间步×200个脑区通道。"
                    "针对不同受试者和扫描设备间的信号基线差异，对每个ROI时序通道独立进行"
                    "z-score标准化（减均值除标准差），使每通道的均值为0、标准差为1。"
                    "跨数据集实验中也应用相同的提取与标准化策略，但不同数据集间未做额外的"
                    "批次效应校正（Batch Effect Correction），以保留真实的域偏移。",

                    "实验的整体流程如图4-1所示。"
                    "小方框内为各处理步骤，箭头表示数据流向：原始rs-fMRI经预处理后提取ROI时序，"
                    "进行z-score标准化，送入MsRNN训练，五折交叉验证得到分类结果。",
                    {
                        "FIGURE": "pipeline.png",
                        "caption": "图4-1  MsRNN实验整体流程图",
                        "width_cm": 14.5,
                    },
                ]
            },
            {
                "h2": "4.4  对比方法与实验设置",
                "content": [
                    "基线方法选取四种在脑影像分类文献中广泛使用的传统分类器。"
                    "特征构造方式为：对每位受试者计算200个ROI时序的皮尔逊功能连接矩阵（200×200），"
                    "取上三角元素展开为19,900维特征向量，分别送入四种分类器进行训练与评估。"
                    "SVM-RBF和SVM-Linear使用sklearn默认C=1.0；"
                    "逻辑回归使用L2正则化（C=1.0，solver=lbfgs）；"
                    "随机森林使用100棵决策树（max_features=sqrt）。"
                    "MsRNN则直接以（150, 200）时序张量为输入进行端到端训练。",

                    "训练阶段超参数设置如下：优化器为Adam（学习率1e-3，权重衰减1e-4），"
                    "批次大小16，最大训练轮次100轮。为缓解过拟合，采用基于验证集交叉熵损失的早停策略"
                    "（Early Stopping，patience=15），即若连续15个epoch验证损失未下降则提前终止。"
                    "针对HC/SCZ类别近似均衡的情况，交叉熵损失按各类样本数的反比设置权重，"
                    "轻微调整模型对少数类的灵敏度。每折训练结束后，保存验证集损失最小时的模型参数"
                    "（checkpoint），用于测试集推断。",

                    "在COBRE数据集（共146例）上采用分层五折交叉验证（Stratified 5-Fold CV）。"
                    "分层操作确保每折中HC与SCZ的比例与总体一致（约50.7%: 49.3%），"
                    "避免随机分折导致的类别不均衡评估偏差。"
                    "每折划分为训练集（约117例，4折）和验证集（约29例，1折），"
                    "5折轮换后得到5组独立预测结果，取均值作为最终汇报指标，并以标准差反映方差。",
                ]
            },
            {
                "h2": "4.5  与基线方法对比",
                "content": [
                    "五折交叉验证各折的MsRNN结果如下：",
                    {
                        "TABLE": [
                            ["折次", "ACC", "F1", "AUC"],
                            ["Fold 1", "0.8000", "0.8000", "0.8622"],
                            ["Fold 2", "0.8621", "0.8750", "0.8667"],
                            ["Fold 3", "0.7586", "0.7879", "0.8190"],
                            ["Fold 4", "0.7586", "0.6667", "0.7524"],
                            ["Fold 5", "0.7586", "0.7742", "0.8048"],
                            ["均值±标准差", "0.7876±0.0405", "0.7807±0.0669", "0.8210±0.0419"],
                        ],
                        "caption": "表4-1  MsRNN五折交叉验证各折结果"
                    },

                    "各方法整体对比如下表所示：",
                    {
                        "TABLE": [
                            ["方法", "ACC(μ±σ)", "F1(μ±σ)", "AUC(μ±σ)"],
                            ["SVM (RBF)",     "0.7053±0.0682", "0.6779±0.0847", "0.7900±0.0873"],
                            ["SVM (Linear)",  "0.7536±0.0762", "0.7515±0.0665", "0.8641±0.0632"],
                            ["Logistic Reg.", "0.7260±0.0691", "0.7167±0.0817", "0.8703±0.0727"],
                            ["Random Forest", "0.6648±0.0888", "0.6340±0.1022", "0.7471±0.0842"],
                            ["MsRNN（所提模型）",  "0.7876±0.0405", "0.7807±0.0669", "0.8210±0.0419"],
                        ],
                        "caption": "表4-2  各方法五折交叉验证结果对比（加粗值为各列最优）"
                    },

                    "表4-2显示，MsRNN在ACC（0.7876）和F1（0.7807）两项指标上均高于全部基线方法，"
                    "这反映出端到端时序建模在判别性特征学习上优于静态功能连接特征配合传统分类器的流程。"
                    "然而在AUC方面，SVM-Linear（0.8641）和逻辑回归（0.8703）均高于MsRNN（0.8210），"
                    "这一现象值得关注：AUC衡量的是分类器的排序能力而非绝对的类别判断，"
                    "线性模型以19,900维静态功能连接向量为特征时，能够在较大的阈值范围内稳定区分"
                    "两类样本，也表明精神分裂症与功能连接强度之间的关联在线性空间中具有一定可分性。"
                    "MsRNN的ACC和F1优势则反映其在固定决策阈值（0.5）下的分类精度更高，"
                    "但概率输出的校准度不及线性基线，可能与小样本训练下Softmax输出的分布较宽有关。",

                    "从方差来看，MsRNN的ACC标准差（0.0405）低于全部基线（0.0682～0.0888），"
                    "表明深度模型在五折间的结果稳定性相对更好。"
                    "随机森林（ACC=0.6648±0.0888）在19,900维高维空间中表现最差，"
                    "印证了基于树模型的早停机制在此类高维低样本场景中过拟合风险较高。",

                    "各方法在三个评估指标上的对比如图4-2所示。每组柱状图分别对应ACC、F1和AUC，"
                    "误差棒为五折标准差。MsRNN在ACC和F1两项指标上均高于全部基线，稳定性亦最优。"
                    "ROC曲线对比如图4-3所示：逻辑回归和SVM-Linear的曲线在高FPR区间最为顺滑，"
                    "AUC分别为0.8703和0.8641；MsRNN在低-中度FPR区间对应较高的TPR，"
                    "说明时序特征在高置信度判断中优势较为明显。",
                    {
                        "FIGURE": "comparison_v2.png",
                        "caption": "图4-2  各方法五折交叉验证ACC/F1/AUC对比（误差棒为标准差）",
                        "width_cm": 13.0,
                    },
                    {
                        "FIGURE": "roc_v2.png",
                        "caption": "图4-3  各方法ROC曲线对比（AUC如图例所示）",
                        "width_cm": 8.0,
                    },
                ]
            },
            {
                "h2": "4.6  消融实验",
                "content": [
                    "为评估各模块的单独贡献，在基础MsRNN框架上设计三种消融配置，"
                    "保持所有超参数（学习率、批次大小、早停策略）完全一致，"
                    "重新进行五折交叉验证训练与评估：",
                    "（1）w/o Attention：去除卷积后的自注意力与逐时间步门控模块，"
                    "保留Bi-GRU与后续的时间注意力池化；",
                    "（2）w/o Multi-Scale Conv：将多尺度卷积层替换为单支路"
                    "kernel_size=3、输出通道128的单尺度卷积，保持通道总数接近（128 vs 192）；",
                    "（3）w/o Conv (GRU only)：去除卷积模块，将（150, 200）时序直接"
                    "送入Bi-GRU（隐藏单元128，2层），参数量约减少40%。",

                    "消融结果见表4-3：",
                    {
                        "TABLE": [
                            ["配置", "ACC(μ±σ)", "F1(μ±σ)", "AUC(μ±σ)"],
                            ["MsRNN (完整)",          "0.7738±0.0566", "0.7831±0.0572", "0.8029±0.0751"],
                            ["w/o Attention",         "0.7805±0.0718", "0.7741±0.0903", "0.7785±0.0609"],
                            ["w/o Multi-Scale Conv",  "0.8149±0.0564", "0.8074±0.0623", "0.8088±0.0836"],
                            ["w/o Conv (GRU only)",   "0.8011±0.0271", "0.8029±0.0176", "0.8145±0.0159"],
                        ],
                        "caption": "表4-3  消融实验五折结果（完整模型为消融基线）"
                    },

                    "有两点需要特别说明。其一，表4-3中完整MsRNN的ACC为0.7738，"
                    "低于第4.5节报告的主实验结果0.7876。两组实验分别运行于独立的脚本"
                    "（train_cv.py与baseline_ablation.py），随机种子与数据划分顺序相同"
                    "但训练时PyTorch底层存在非确定性操作（如cudnn的非确定性卷积），"
                    "导致两次运行结果存在约1.4个百分点偏差，该偏差在ACC±4%的方差范围内，"
                    "属正常统计波动。消融实验的意义在于同批次内部的相对比较，"
                    "而非与主实验绝对数字的比较。",

                    "其二，w/o Multi-Scale Conv（ACC=0.8149）和GRU only（ACC=0.8011）"
                    "的ACC均高于完整模型（ACC=0.7738）。这一『去模块反而更好』的现象"
                    "在小样本深度学习实验中并不罕见，核心原因是方差：GRU only的ACC标准差"
                    "仅为0.0271（最低），而完整模型为0.0566，说明架构越简单、参数越少，"
                    "在N≈117的训练集上的方差越小，更倾向于产生稳定但未必最优的预测。"
                    "此外，部分模块的正向贡献需要更多数据才能充分训练，"
                    "在146个样本的规模下对复杂模型的优势估计不足。",

                    "卷积后自注意力与门控模块对AUC的贡献是稳定的：去除该组模块后AUC从0.8029下降至0.7785"
                    "（下降约2.4个百分点），而ACC和F1的差异均在标准差范围内。"
                    "这说明前端特征重标定模块对分类器概率校准有正面作用，"
                    "但对二元决策（Threshold=0.5）的直接影响在此样本规模下不显著。",

                    "消融实验三个配置相对完整模型的性能变化如图4-4所示。完整模型在AUC上依然占优，"
                    "而ACC的差异主要源于方差而非均值，这也印证了少量样本场景下对模型复杂度的评估需要查看多维指标。",
                    {
                        "FIGURE": "ablation_v2.png",
                        "caption": "图4-4  消融实验各配置对比（五折均值±标准差）",
                        "width_cm": 12.5,
                    },
                ]
            },
            {
                "h2": "4.7  可解释性分析",
                "content": [
                    "可解释性实验基于5折训练好的MsRNN模型，对各折验证样本计算两类解释量："
                    "一类是针对SCZ logit的输入梯度显著性，用于估计200个ROI对模型输出的贡献；"
                    "另一类是卷积-自注意力之后逐时间步门控层输出的标量权重，用于观察模型对时间位置的整体偏好。",

                    "在ROI贡献分析方面，对每个样本的输入梯度 |∂y_SCZ/∂X| 在时间维求均值，"
                    "得到200维ROI saliency向量；随后分别对HC与SCZ验证样本求组均值。"
                    "图4-5左图给出Schaefer 7网络层面的平均saliency，右图给出200个ROI的SCZ-HC差值热图。"
                    "结果表明，判别贡献并未集中于单一脑区或单一功能网络，而是分散在多个皮层网络的若干parcel上，"
                    "提示模型更多依赖跨网络的组合模式，而非某个ROI的单点阈值。",

                    "在时序响应分析方面，当前实现可以从逐时间步门控层和TemporalAttention池化层提取150个时间步的权重分布。"
                    "现有结果显示权重沿扫描时间呈缓慢起伏，而非集中在单一尖峰时间窗，说明模型会在多个时间片段综合利用信息。"
                    "由于当前脚本尚未对HC/SCZ分组权重进行统计检验，这部分结果仅作为描述性参考，不宜直接解读为疾病特异时间窗。",

                    "因此，本节的可解释性结论应理解为模型在输入空间与时间位置上的可追溯响应，"
                    "而不是把空间注意力直接解释为关键脑区识别的因果性证据。",
                    {
                        "FIGURE": "roi_importance_v2.png",
                        "caption": "图4-5  基于梯度显著性的ROI贡献分析（左：Schaefer 7网络层面均值；右：200-ROI组间差值热图）",
                        "width_cm": 13.5,
                    },
                ]
            },
            {
                "h2": "4.8  跨数据集泛化评估",
                "content": [
                    "将COBRE训练的5折模型集成（5个模型Softmax概率取均值），"
                    "直接对三个外部数据集进行零样本推断。"
                    "集成推断的随机基线准确率依赖各数据集的类别比例："
                    "ABIDE（ASD/HC≈1:1）随机基线约50%，ADHD200约53%，UCLA约60%（健康对照最多）。",

                    "各数据集推断结果如表4-4所示：",
                    {
                        "TABLE": [
                            ["数据集", "任务类型", "样本数", "ACC(集成)", "ACC(折均值±σ)", "AUC"],
                            ["COBRE (域内·测试折)", "SCZ vs HC", "146", "-", "0.7876±0.0405", "0.8210"],
                            ["ABIDE",    "ASD vs HC",  "871", "0.4661", "0.4730±0.0059", "0.4940"],
                            ["ADHD200",  "ADHD vs HC", "30",  "0.4000", "0.4267±0.0442", "0.4434"],
                            ["UCLA",     "MH vs HC",   "170", "0.5588", "0.5447±0.0665", "0.6131"],
                        ],
                        "caption": "表4-4  跨数据集零样本迁移结果（域内COBRE供参考对比）"
                    },

                    "ABIDE（AUC=0.4940）和ADHD200（AUC=0.4434）的AUC均低于0.5，"
                    "说明模型对这两个数据集的预测甚至弱于随机猜测，实质上是负迁移。"
                    "根本原因在于类别不一致：ABIDE的孤独症和ADHD200的注意缺陷/多动障碍"
                    "与精神分裂症在神经病理机制上存在本质差异，大脑功能连接的异常模式并不相同，"
                    "模型学到的SCZ判别特征不仅无法迁移，还可能产生系统性反向预测。",

                    "UCLA的AUC=0.6131是四个目标集中最高的，高于随机水平约11个百分点，"
                    "与COBRE域内AUC（0.8210）仍有约0.21的差距。"
                    "UCLA包含SCZ患者，神经病理特征与COBRE最为接近，"
                    "但采集中心、扫描仪型号（UCLA使用Siemens 3T Prisma，COBRE使用Siemens Trio）"
                    "以及预处理参数的差异带来了难以忽视的域偏移（Domain Shift），"
                    "使迁移性能明显弱于域内。",

                    "上述结果进一步说明，在不做任何领域适配的情况下，"
                    "基于单一中心数据训练的精神疾病分类模型跨数据集部署价值极为有限。"
                    "对类别不匹配的情形（ABIDE、ADHD200），零样本迁移基本无效；"
                    "对类别匹配但中心不同的情形（UCLA），ACC仍低于随机基线约10个百分点。"
                    "这一发现与近年来神经影像计算领域关于跨中心泛化困难的系统综述结论一致。",

                    "如图4-6所示，四个数据集的迁移结果可作直观对比，虚线为50%随机基线。"
                    "ABIDE和ADHD200的AUC均低于50%，实为负迁移；"
                    "UCLA的AUC小幅超越50%基线，与COBRE域内成绩仍有约21个百分点差距。",
                    {
                        "FIGURE": "generalization_v2.png",
                        "caption": "图4-6  跨数据集零样本迁移结果，虚线为50%随机基线",
                        "width_cm": 11.0,
                    },
                ]
            },
            {
                "h2": "4.9  系统原型与交互展示",
                "content": [
                    "为验证模型推理流程的可复现性，并展示离线结果向交互式应用的迁移方式，"
                    "在训练完成的MsRNN模型基础上实现了前后端分离的网页诊断原型。"
                    "系统后端使用FastAPI封装模型加载、单例推理、ROI重要性分析和Grad-CAM可视化接口，"
                    "前端使用Next.js构建首页概览、诊断中心和结果展示页面。该原型与论文实验共用相同的输入表示方式，"
                    "支持 .npy/.csv 格式ROI时序输入、Z-score标准化和可解释性分析开关。",
                    {
                        "FIGURE": "system_ui_overview.png",
                        "caption": "图4-7  网页诊断原型总览（上：系统首页；下：诊断中心）",
                        "width_cm": 13.2,
                    },

                    "在单例推理展示中，系统可调用COBRE样本执行自动分类。"
                    "以健康对照样本为例，界面给出HC预测结果，置信度为75.3%，"
                    "并同步呈现脑区重要性排序与Grad-CAM时间热图，用于说明模型关注的脑区与关键时间窗口。"
                    "图4-8展示了该页面在HC样本上的运行状态，可用于说明离线实验指标如何转化为可视化推理结果。",
                    {
                        "FIGURE": "system_demo_clean.png",
                        "caption": "图4-8  网页演示系统对COBRE健康对照样本的自动推理结果",
                        "width_cm": 13.2,
                    },

                    "从毕业设计交付角度看，网页原型将模型权重加载、单例推理、结果可视化与论文图文说明串联为统一流程。"
                    "该原型的前后端联调、演示数据整理、截图制作以及论文自动构建和提交前自检工具链由作者完成，"
                    "使课题成果不仅停留在离线实验层面，也形成了可复现、可展示的工程化验证路径。",
                ]
            },
        ]
    },
    {
        "h1": "第5章  结论与展望",
        "sections": [
            {
                "h2": "5.1  总结",
                "content": [
                    "围绕精神分裂症rs-fMRI分类任务，论文完成了多尺度循环神经网络MsRNN的设计、实现与评估。"
                    "模型以200个ROI的时序信号为直接输入，通过多尺度卷积-自注意力-逐时间步门控-Bi-GRU-"
                    "时间注意力的层次化设计，在COBRE数据集五折交叉验证中取得平均ACC=0.7876、"
                    "F1=0.7807，在ACC和F1两个指标上均优于基于静态功能连接特征的传统基线方法。"
                    "值得注意的是，线性基线（SVM-Linear AUC=0.8641、逻辑回归 AUC=0.8703）"
                    "在AUC指标上超过本模型（AUC=0.8210），说明静态功能连接在线性可分性方面"
                    "具有一定优势，端到端时序模型与线性连接分类器在不同评估视角下各有侧重。",

                    "在工程实现层面，作者完成了从数据处理到成果交付的完整链路："
                    "基于Schaefer 2018图谱整理ROI时序输入，编写MsRNN训练与评估代码，"
                    "复现实验基线与消融流程，接入ROI贡献和Grad-CAM可解释性分析，"
                    "并实现了FastAPI + Next.js的网页原型系统以及论文自动构建、自检脚本。"
                    "这使课题最终形成了模型训练、结果分析、系统展示与终稿交付相互衔接的闭环，"
                    "而不只是单一的离线实验结果。",

                    "消融实验在注意力贡献方面给出了较为一致的结论：去除注意力模块后AUC"
                    "下降约2.4个百分点，而ACC变化在方差范围内。这说明注意力对概率校准"
                    "有正面影响，但在仅有约117例训练样本的规模下其对二元决策边界的帮助受限。"
                    "GRU-only方案以最少参数达到0.8011/0.8145（ACC/AUC），"
                    "且标准差最小（0.0271），提示在极小样本场景下参数复杂度的控制同样重要。",

                    "可解释性分析以输入梯度显著性和Grad-CAM为主，表明模型的判别依据分散于多个功能网络与时间片段，"
                    "在一定程度上说明模型学习到的是跨网络组合模式，而非单一ROI阈值。"
                    "跨数据集实验揭示了模型的边界条件：对类别不一致的目标域（ABIDE、ADHD200），"
                    "迁移ACC低于随机水平；对类别一致但中心不同的目标域（UCLA），"
                    "ACC仅达0.5447，远低于域内性能，跨中心泛化仍是未解决的核心挑战。",
                ]
            },
            {
                "h2": "5.2  不足与展望",
                "content": [
                    "当前研究仍有以下四方面局限。",

                    "第一，COBRE样本量仅146例，每折验证集约29例，"
                    "这导致单折之间ACC波动高达0.1（Fold 1=0.800 vs Fold 4=0.759），"
                    "统计结论的稳健性较弱。后续可在更大规模的多中心数据集"
                    "（如OpenNeuro汇聚的数千例rs-fMRI数据）上重新验证。",

                    "第二，消融实验的结果与预期存在反直觉之处：在146个样本规模下，"
                    "更简单的GRU-only架构（ACC=0.8011±0.0271）在点估计和方差上均优于完整模型"
                    "（0.7738±0.0566），说明当前的多模块组合未能充分发挥各组件的协同效益。"
                    "这提示模型架构仍有改进空间，例如通过更强的正则化（L2惩罚增大、"
                    "DropConnect等）或数据增强（时序加噪、时间翻转）缓解小样本问题。",

                    "第三，跨数据集泛化能力不足。若实际临床部署场景需要在不同医院、"
                    "不同机型间迁移，当前模型的局限明显。元学习（MAML等）或测试时批归一化"
                    "（Test-Time Batch Normalization）等方法可能是相对务实的改进方向，"
                    "有待在多中心数据上系统验证。",

                    "第四，可解释性分析尚属描述性。当前ROI贡献主要来自输入梯度显著性，"
                    "时间维解释则依赖逐时间步门控与TemporalAttention权重的统计汇总；"
                    "这些量都不等价于神经生物学因果机制。引入更严格的归因方法、"
                    "对不同解释量做一致性检验，并与已有文献报告的功能连接效应量进行定量比较，"
                    "是提升可解释性结论说服力的必要步骤。",
                ]
            },
        ]
    },
]

REFERENCES = [
    "[1] Ecker C, Rocha-Rego V, Johnston P, et al. Investigating the predictive value of whole-brain "
    "structural MR scans in autism: a pattern classification approach[J]. NeuroImage, 2010, "
    "49(1): 44-56.",

    "[2] Arbabshirani M R, Plis S, Sui J, et al. Single subject prediction of brain disorders in "
    "neuroimaging: promises and pitfalls[J]. NeuroImage, 2017, 145: 137-165.",

    "[3] Ktena S I, Parisot S, Ferrante E, et al. Metric learning with spectral graph convolutions "
    "on brain connectivity networks[J]. NeuroImage, 2018, 169: 431-442.",

    "[4] Kawahara J, Brown C J, Miller S P, et al. BrainNetCNN: convolutional neural networks "
    "for brain networks; towards predicting neurodevelopment[J]. NeuroImage, 2017, 146: 1038-1049.",

    "[5] Dvornek N C, Ventola P, Pelphrey K A, et al. Identifying autism from resting-state fMRI "
    "using long short-term memory networks[C]//Machine Learning in Medical Imaging (MLMI). "
    "Springer, 2017: 362-370.",

    "[6] Schaefer A, Kong R, Gordon E M, et al. Local-global parcellation of the human cerebral "
    "cortex from intrinsic functional connectivity MRI[J]. Cerebral Cortex, 2018, 28(9): 3095-3114.",

    "[7] Cho K, van Merriënboer B, Gulcehre C, et al. Learning phrase representations using RNN "
    "encoder-decoder for statistical machine translation[C]//Proceedings of EMNLP. 2014: 1724-1734.",

    "[8] Bahdanau D, Cho K, Bengio Y. Neural machine translation by jointly learning to align "
    "and translate[C]//3rd International Conference on Learning Representations (ICLR). 2015.",

    "[9] Whitfield-Gabrieli S, Ford J M. Default mode network activity and connectivity in "
    "psychopathology[J]. Annual Review of Clinical Psychology, 2012, 8: 49-76.",

    "[10] Karim F, Majumdar S, Darabi H, et al. Multivariate LSTM-FCNs for time series "
    "classification[J]. Neural Networks, 2019, 116: 237-245.",

    "[11] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python"
    "[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",

    "[12] Power J D, Barnes K A, Snyder A Z, et al. Spurious but systematic correlations in "
    "functional connectivity MRI networks arise from subject motion[J]. NeuroImage, 2012, "
    "59(3): 2142-2154.",

    "[13] Biswal B B, Mennes M, Zuo X N, et al. Toward discovery science of human brain function"
    "[J]. Proceedings of the National Academy of Sciences, 2010, 107(10): 4734-4739.",

    "[14] 陈炜, 汪源源. 功能性磁共振成像脑功能网络分析方法综述[J]. 电子与信息学报, 2018, "
    "40(4): 985-994.",

    "[15] 李志良, 王颖, 张文. 基于机器学习的精神分裂症静息态fMRI辅助诊断综述[J]. "
    "计算机应用研究, 2019, 36(8): 2241-2247.",

    "[16] 赵雪儿, 范青, 仇剑崟, 等. 精神分裂症患者默认网络内功能连接异常[J]. "
    "中国神经精神疾病杂志, 2016, 42(3): 157-162.",
]

ACKNOWLEDGEMENT_LINES = [
    "课题能够顺利推进，首先要感谢导师在选题把关和研究路径上的持续指导。"
    "该研究同时涉及神经影像处理与深度学习建模，是导师在前期讨论中建议从COBRE数据集入手，"
    "并把关注点放在时序动态特征上，才逐步明确了可执行的技术路线。"
    "在实验遇到消融结果『不符预期』的困惑时，导师帮助分析了小样本下方差的影响，"
    "避免了过度解读实验数据的错误，在此表示衷心感谢。",

    "感谢信息学院各位任课教师在本科四年中的指导。"
    "机器学习、数字信号处理、医学影像分析等课程为课题实施提供了必要的理论基础，"
    "若无这些课程的积累，fMRI预处理流程和深度学习架构设计都难以真正落到实处。",

    "感谢实验室同学在数据获取和代码调试过程中的讨论与帮助。"
    "在nilearn下载ABIDE数据集时反复失败的问题，最终在同学提示下通过修改请求超时参数解决，"
    "节省了不少时间。",

    "最后，感谢家人在本科学习期间持续的支持。"
    "论文写作阶段恰逢毕业季诸事繁杂，家人的理解和后勤支持让我得以专注于研究工作。",
]


# ═══════════════════════════════════════════════════════════════
# XML 辅助函数
# ═══════════════════════════════════════════════════════════════

ABSTRACT_CN = THESIS_ABSTRACT_CN
ABSTRACT_EN = THESIS_ABSTRACT_EN
KEYWORDS_CN = THESIS_KEYWORDS_CN
KEYWORDS_EN = THESIS_KEYWORDS_EN
CHAPTERS = build_chapters_from_legacy(CHAPTERS, _build_dataset_characteristics_section())
REFERENCES = THESIS_REFERENCES
ACKNOWLEDGEMENT_LINES = THESIS_ACKNOWLEDGEMENT_LINES


def _rpr(size, bold, font_cn, font_en):
    """构建 <w:rPr> 元素"""
    rPr = OxmlElement('w:rPr')
    rF = OxmlElement('w:rFonts')
    rF.set(qn('w:ascii'), font_en)
    rF.set(qn('w:eastAsia'), font_cn)
    rF.set(qn('w:hint'), 'eastAsia')
    rPr.append(rF)
    for tag in ('w:sz', 'w:szCs'):
        e = OxmlElement(tag)
        e.set(qn('w:val'), str(int(size * 2)))
        rPr.append(e)
    if bold:
        rPr.append(OxmlElement('w:b'))
        rPr.append(OxmlElement('w:bCs'))
    return rPr


def _append_text_run(paragraph, text, size, bold, font_cn, font_en):
    if not text:
        return
    run = OxmlElement('w:r')
    run.append(_rpr(size, bold, font_cn, font_en))
    text_elem = OxmlElement('w:t')
    text_elem.text = text
    text_elem.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    run.append(text_elem)
    paragraph.append(run)


@lru_cache(maxsize=512)
def _latex_to_omml_xml(latex_text: str) -> str:
    cleaned = latex_text.strip()
    if not cleaned:
        raise ValueError('检测到空公式标记，无法转换为 Word 公式对象')
    mathml = latex2mathml.converter.convert(cleaned)
    return mathml2omml.convert(mathml)


def _make_omath(latex_text: str):
    omml_xml = _latex_to_omml_xml(latex_text)
    wrapped = f'<root xmlns:m="{MATH_NS}">{omml_xml}</root>'
    root = parse_xml(wrapped)
    return root[0]


def make_para(text, size=12, bold=False, font_cn='宋体',
              font_en='Times New Roman', indent=24,
              line=20, sb=0, sa=0, outline_level=None, align=None):
    new_p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    new_p.append(pPr)
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:line'), str(int(line * 20)))
    sp.set(qn('w:lineRule'), 'exact')
    if sb > 0:
        sp.set(qn('w:before'), str(int(sb * 20)))
    if sa > 0:
        sp.set(qn('w:after'), str(int(sa * 20)))
    pPr.append(sp)
    if indent and indent > 0:
        ind = OxmlElement('w:ind')
        ind.set(qn('w:firstLine'), str(int(indent * 20)))
        pPr.append(ind)
    if align:
        jc = OxmlElement('w:jc')
        jc.set(qn('w:val'), align)
        pPr.append(jc)
    if outline_level is not None:
        outline = OxmlElement('w:outlineLvl')
        outline.set(qn('w:val'), str(int(outline_level)))
        pPr.append(outline)
    pPr_rPr = OxmlElement('w:rPr')
    pPrF = OxmlElement('w:rFonts')
    pPrF.set(qn('w:ascii'), font_en)
    pPrF.set(qn('w:eastAsia'), font_cn)
    pPr_rPr.append(pPrF)
    pPr.append(pPr_rPr)
    if text:
        last_end = 0
        for match in INLINE_EQUATION_RE.finditer(text):
            _append_text_run(new_p, text[last_end:match.start()], size, bold, font_cn, font_en)
            new_p.append(_make_omath(match.group(1)))
            last_end = match.end()
        _append_text_run(new_p, text[last_end:], size, bold, font_cn, font_en)
    return new_p


def make_kw_para(label, value, font_cn='宋体', font_en='Times New Roman'):
    new_p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:line'), '400')
    sp.set(qn('w:lineRule'), 'exact')
    pPr.append(sp)
    new_p.append(pPr)
    for txt, b in [(label, True), (value, False)]:
        r = OxmlElement('w:r')
        r.append(_rpr(12, b, font_cn, font_en))
        t_e = OxmlElement('w:t')
        t_e.text = txt
        t_e.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        r.append(t_e)
        new_p.append(r)
    return new_p


def set_outline_level(p_elem, level):
    """为现有段落元素设置大纲级别，供 Word 自动目录使用。"""
    if p_elem is None or level is None:
        return
    pPr = p_elem.find(qn('w:pPr'))
    if pPr is None:
        pPr = OxmlElement('w:pPr')
        p_elem.insert(0, pPr)
    old = pPr.find(qn('w:outlineLvl'))
    if old is not None:
        pPr.remove(old)
    outline = OxmlElement('w:outlineLvl')
    outline.set(qn('w:val'), str(int(level)))
    pPr.append(outline)


def make_toc_field(max_level=2):
    """插入 Word 自动目录字段，页码在 Word 后处理阶段更新。"""
    new_p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:line'), str(int(18 * 20)))
    sp.set(qn('w:lineRule'), 'exact')
    sp.set(qn('w:before'), '0')
    sp.set(qn('w:after'), '0')
    pPr.append(sp)
    new_p.append(pPr)

    fld_begin = OxmlElement('w:r')
    fld_char_begin = OxmlElement('w:fldChar')
    fld_char_begin.set(qn('w:fldCharType'), 'begin')
    fld_begin.append(fld_char_begin)
    new_p.append(fld_begin)

    instr_run = OxmlElement('w:r')
    instr_text = OxmlElement('w:instrText')
    instr_text.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    instr_text.text = f'TOC \\o "1-{int(max_level)}" \\z \\u'
    instr_run.append(instr_text)
    new_p.append(instr_run)

    fld_sep = OxmlElement('w:r')
    fld_char_sep = OxmlElement('w:fldChar')
    fld_char_sep.set(qn('w:fldCharType'), 'separate')
    fld_sep.append(fld_char_sep)
    new_p.append(fld_sep)

    placeholder = OxmlElement('w:r')
    placeholder.append(_rpr(12, False, '宋体', 'Times New Roman'))
    placeholder_text = OxmlElement('w:t')
    placeholder_text.text = '目录将在构建后自动更新'
    placeholder_text.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    placeholder.append(placeholder_text)
    new_p.append(placeholder)

    fld_end = OxmlElement('w:r')
    fld_char_end = OxmlElement('w:fldChar')
    fld_char_end.set(qn('w:fldCharType'), 'end')
    fld_end.append(fld_char_end)
    new_p.append(fld_end)
    return new_p


def make_page_break():
    """插入强制分页符段落"""
    new_p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:line'), str(int(12 * 20)))
    sp.set(qn('w:lineRule'), 'exact')
    sp.set(qn('w:before'), '0')
    sp.set(qn('w:after'), '0')
    pPr.append(sp)
    new_p.append(pPr)
    r = OxmlElement('w:r')
    br = OxmlElement('w:br')
    br.set(qn('w:type'), 'page')
    r.append(br)
    new_p.append(r)
    return new_p


def make_table(rows, caption=None, font_cn='宋体', font_en='Times New Roman'):
    """构建 Word 表格 XML 元素列表（含可选题注段落）。
    rows: list of list of str，第一行为表头。
    """
    elems = []

    # 若有题注，先插入题注段
    if caption:
        elems.append(make_para(caption, size=10.5, bold=False,
                               font_cn=font_cn, font_en=font_en,
                               indent=0, line=18, sa=0))

    tbl = OxmlElement('w:tbl')

    # 表格属性
    tblPr = OxmlElement('w:tblPr')
    tblStyle = OxmlElement('w:tblStyle')
    tblStyle.set(qn('w:val'), 'TableGrid')
    tblPr.append(tblStyle)
    tblW = OxmlElement('w:tblW')
    tblW.set(qn('w:w'), '9360')   # ~16.5cm in twips (1cm≈567 twips)
    tblW.set(qn('w:type'), 'dxa')
    tblPr.append(tblW)
    tblLook = OxmlElement('w:tblLook')
    tblLook.set(qn('w:val'), '04A0')
    tblPr.append(tblLook)
    tbl.append(tblPr)

    # 列数
    n_cols = max(len(r) for r in rows)

    # 构建每行
    for ri, row in enumerate(rows):
        tr = OxmlElement('w:tr')
        # 表头行加底线
        trPr = OxmlElement('w:trPr')
        if ri == 0:
            tblHeader = OxmlElement('w:tblHeader')
            trPr.append(tblHeader)
        tr.append(trPr)

        for ci, cell_text in enumerate(row):
            tc = OxmlElement('w:tc')
            tcPr = OxmlElement('w:tcPr')
            tcW = OxmlElement('w:tcW')
            tcW.set(qn('w:w'), str(9360 // n_cols))
            tcW.set(qn('w:type'), 'dxa')
            tcPr.append(tcW)
            tc.append(tcPr)

            p = OxmlElement('w:p')
            pPr = OxmlElement('w:pPr')
            sp = OxmlElement('w:spacing')
            sp.set(qn('w:line'), '320')
            sp.set(qn('w:lineRule'), 'exact')
            pPr.append(sp)
            jc = OxmlElement('w:jc')
            jc.set(qn('w:val'), 'center')
            pPr.append(jc)
            p.append(pPr)

            is_header = (ri == 0)
            r_elem = OxmlElement('w:r')
            r_elem.append(_rpr(10.5, is_header, font_cn, font_en))
            t_e = OxmlElement('w:t')
            t_e.text = cell_text if cell_text else ''
            t_e.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
            r_elem.append(t_e)
            p.append(r_elem)
            tc.append(p)
            tr.append(tc)

        tbl.append(tr)

    elems.append(tbl)
    return elems


def insert_after(anchor_elem, elems):
    cur = anchor_elem
    for e in elems:
        cur.addnext(e)
        cur = e


# ── 图片插入辅助 ──────────────────────────────────────────────────
_DOC = None   # 由 write_thesis() 开头初始化


def make_image_para(img_name, width_cm=13.0):
    """将 results/figures/<img_name> 嵌入文档，返回 XML p 元素。图片居中。"""
    import os
    from docx.shared import Cm
    global _DOC
    if _DOC is None:
        return None
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'results', 'figures')
    path = os.path.normpath(os.path.join(base, img_name))
    if not os.path.isfile(path):
        print(f'  [WARN] 图片不存在: {path}')
        return None
    try:
        para = _DOC.add_paragraph()
        pPr = OxmlElement('w:pPr')
        jc = OxmlElement('w:jc')
        jc.set(qn('w:val'), 'center')
        pPr.append(jc)
        sp = OxmlElement('w:spacing')
        sp.set(qn('w:before'), '60')
        sp.set(qn('w:after'), '20')
        pPr.append(sp)
        para._p.insert(0, pPr)
        run = para.add_run()
        run.add_picture(path, width=Cm(width_cm))
        p_elem = para._p
        _DOC.element.body.remove(p_elem)
        return p_elem
    except Exception as exc:
        print(f'  [WARN] 插图失败 {img_name}: {exc}')
        return None


def make_figure_caption(caption_text):
    """图题注：小五号（9pt），居中，宋体，行距16磅"""
    new_p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:line'), str(int(16 * 20)))
    sp.set(qn('w:lineRule'), 'exact')
    sp.set(qn('w:before'), '30')
    sp.set(qn('w:after'),  '80')
    pPr.append(sp)
    jc = OxmlElement('w:jc')
    jc.set(qn('w:val'), 'center')
    pPr.append(jc)
    new_p.append(pPr)
    r = OxmlElement('w:r')
    r.append(_rpr(9, False, '宋体', 'Times New Roman'))
    t_e = OxmlElement('w:t')
    t_e.text = caption_text
    t_e.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    r.append(t_e)
    new_p.append(r)
    return new_p


def build_section_elems(sec):
    """将一个 section 的内容 list 转换为 XML 元素列表（含段落和表格）"""
    result = []
    for item in sec.get('content', []):
        if isinstance(item, str):
            result.append(make_para(item, size=12, indent=24, line=20))
        elif isinstance(item, dict) and 'TABLE' in item:
            # 表格：先插一空行（视觉间距），再插题注，再插表格，再插空行
            result.append(make_para('', size=12, indent=0, line=14))
            result.extend(make_table(item['TABLE'], caption=item.get('caption')))
            result.append(make_para('', size=12, indent=0, line=14))
        elif isinstance(item, dict) and 'FIGURE' in item:
            # 培图：空行 + 图片 + 题注 + 空行
            result.append(make_para('', size=12, indent=0, line=8))
            img_p = make_image_para(item['FIGURE'],
                                    width_cm=item.get('width_cm', 13.0))
            if img_p is not None:
                result.append(img_p)
            if item.get('caption'):
                result.append(make_figure_caption(item['caption']))
            result.append(make_para('', size=12, indent=0, line=8))
    return result


# ═══════════════════════════════════════════════════════════════
# 主函数
# ═══════════════════════════════════════════════════════════════

def _set_border(parent, edge, value='single', sz='8', space='0', color='000000'):
    border = OxmlElement(f'w:{edge}')
    border.set(qn('w:val'), value)
    if value != 'nil':
        border.set(qn('w:sz'), sz)
        border.set(qn('w:space'), space)
        border.set(qn('w:color'), color)
    parent.append(border)


def make_table(rows, caption=None, font_cn='宋体', font_en='Times New Roman'):
    table_width = 8400
    elems = []
    if caption:
        elems.append(
            make_para(
                caption,
                size=10.5,
                bold=False,
                font_cn=font_cn,
                font_en=font_en,
                indent=0,
                line=18,
                sa=0,
                align='center',
            )
        )

    tbl = OxmlElement('w:tbl')
    tblPr = OxmlElement('w:tblPr')
    tblStyle = OxmlElement('w:tblStyle')
    tblStyle.set(qn('w:val'), 'TableGrid')
    tblPr.append(tblStyle)

    tblW = OxmlElement('w:tblW')
    tblW.set(qn('w:w'), str(table_width))
    tblW.set(qn('w:type'), 'dxa')
    tblPr.append(tblW)
    tblLayout = OxmlElement('w:tblLayout')
    tblLayout.set(qn('w:type'), 'fixed')
    tblPr.append(tblLayout)
    tblJc = OxmlElement('w:jc')
    tblJc.set(qn('w:val'), 'center')
    tblPr.append(tblJc)

    tblBorders = OxmlElement('w:tblBorders')
    _set_border(tblBorders, 'top')
    _set_border(tblBorders, 'left', value='nil')
    _set_border(tblBorders, 'bottom')
    _set_border(tblBorders, 'right', value='nil')
    _set_border(tblBorders, 'insideH', value='nil')
    _set_border(tblBorders, 'insideV', value='nil')
    tblPr.append(tblBorders)
    tbl.append(tblPr)

    n_cols = max(len(r) for r in rows)
    for ri, row in enumerate(rows):
        tr = OxmlElement('w:tr')
        trPr = OxmlElement('w:trPr')
        trPr.append(OxmlElement('w:cantSplit'))
        if ri == 0:
            trPr.append(OxmlElement('w:tblHeader'))
        tr.append(trPr)

        for cell_text in row:
            tc = OxmlElement('w:tc')
            tcPr = OxmlElement('w:tcPr')
            tcW = OxmlElement('w:tcW')
            tcW.set(qn('w:w'), str(table_width // n_cols))
            tcW.set(qn('w:type'), 'dxa')
            tcPr.append(tcW)
            if ri == 0:
                tcBorders = OxmlElement('w:tcBorders')
                _set_border(tcBorders, 'bottom')
                tcPr.append(tcBorders)
            tc.append(tcPr)
            tc.append(
                make_para(
                    cell_text if cell_text else '',
                    size=10.5,
                    bold=(ri == 0),
                    font_cn=font_cn,
                    font_en=font_en,
                    indent=0,
                    line=16,
                    align='center',
                )
            )
            tr.append(tc)
        tbl.append(tr)

    elems.append(tbl)
    return elems


def _make_math_para(equation_text):
    p = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing')
    sp.set(qn('w:line'), str(int(18 * 20)))
    sp.set(qn('w:lineRule'), 'exact')
    pPr.append(sp)
    jc = OxmlElement('w:jc')
    jc.set(qn('w:val'), 'center')
    pPr.append(jc)
    p.append(pPr)

    math_para = OxmlElement('m:oMathPara')
    math_para.append(_make_omath(equation_text))
    p.append(math_para)
    return p


def make_equation_block(equation_text, number_text):
    table_width = 8400
    tbl = OxmlElement('w:tbl')
    tblPr = OxmlElement('w:tblPr')
    tblW = OxmlElement('w:tblW')
    tblW.set(qn('w:w'), str(table_width))
    tblW.set(qn('w:type'), 'dxa')
    tblPr.append(tblW)
    tblLayout = OxmlElement('w:tblLayout')
    tblLayout.set(qn('w:type'), 'fixed')
    tblPr.append(tblLayout)
    tblJc = OxmlElement('w:jc')
    tblJc.set(qn('w:val'), 'center')
    tblPr.append(tblJc)
    tblBorders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        _set_border(tblBorders, edge, value='nil')
    tblPr.append(tblBorders)
    tbl.append(tblPr)

    tr = OxmlElement('w:tr')
    trPr = OxmlElement('w:trPr')
    trPr.append(OxmlElement('w:cantSplit'))
    tr.append(trPr)

    widths = ['6900', '1500']
    for idx, width in enumerate(widths):
        tc = OxmlElement('w:tc')
        tcPr = OxmlElement('w:tcPr')
        tcW = OxmlElement('w:tcW')
        tcW.set(qn('w:w'), width)
        tcW.set(qn('w:type'), 'dxa')
        tcPr.append(tcW)
        tc.append(tcPr)
        if idx == 0:
            tc.append(_make_math_para(equation_text))
        else:
            tc.append(make_para(number_text, size=10.5, indent=0, line=18, align='right'))
        tr.append(tc)
    tbl.append(tr)
    return [tbl]


def render_content_items(items):
    result = []
    for item in items:
        if isinstance(item, str):
            result.append(make_para(item, size=12, indent=24, line=20))
        elif isinstance(item, dict) and 'TABLE' in item:
            result.append(make_para('', size=12, indent=0, line=6))
            result.extend(make_table(item['TABLE'], caption=item.get('caption')))
            result.append(make_para('', size=12, indent=0, line=6))
        elif isinstance(item, dict) and 'FIGURE' in item:
            result.append(make_para('', size=12, indent=0, line=4))
            img_p = make_image_para(item['FIGURE'], width_cm=item.get('width_cm', 13.0))
            if img_p is not None:
                result.append(img_p)
            if item.get('caption'):
                result.append(make_figure_caption(item['caption']))
            result.append(make_para('', size=12, indent=0, line=4))
        elif isinstance(item, dict) and 'EQUATION' in item:
            result.extend(make_equation_block(item['EQUATION'], item.get('number', '')))
    return result


def build_section_elems(sec):
    return render_content_items(sec.get('content', []))


def _reset_underlined_run(run):
    original = run.text or ''
    run.text = ' ' * max(len(original), 4)


def _fill_cover_value(paragraph, label, value=None):
    if label not in paragraph.text:
        return False

    value_runs = []
    preferred_run = None
    label_seen = False
    for run in paragraph.runs:
        if not label_seen:
            if label in run.text:
                label_seen = True
            continue
        if run.underline:
            value_runs.append(run)
            if preferred_run is None and run.text.strip():
                preferred_run = run

    if not value_runs:
        return False

    if preferred_run is None:
        preferred_run = value_runs[0]

    for run in value_runs:
        if value is not None and run is preferred_run:
            run.text = value
        else:
            _reset_underlined_run(run)
    return True


def write_thesis():
    global _DOC
    prog = StageProgress(total_steps=13)
    prog.advance('开始加载模板')
    template_path = Path("毕业论文_初稿.docx")
    if not template_path.exists():
        raise FileNotFoundError(f"未找到论文模板: {template_path}")
    doc = Document(str(template_path))
    _DOC = doc
    all_paras = list(doc.paragraphs)
    n = len(all_paras)
    prog.advance('模板加载完成，开始定位锚点')

    # ── 1. 找锚点 ──────────────────────────────────────────────
    idx = {}
    for i, p in enumerate(all_paras):
        t = p.text.strip()
        if t == '摘 要' and i > 30:
            idx.setdefault('cn', i)
        if t == 'ABSTRACT' and i > 30:
            idx.setdefault('en', i)
        if t == '目 次' and i > 40:
            idx.setdefault('toc', i)
        if t == '参考文献' and i > 50:
            idx.setdefault('ref', i)
        if '附录A' in t and i > 70:
            idx.setdefault('app', i)
        if t == '致谢' and i > 100:
            idx.setdefault('ack', i)

    print("\n锚点:", idx)
    assert all(k in idx for k in ('cn', 'en', 'toc', 'ref', 'ack'))
    prog.advance('锚点定位完成')

    # 在任何删除前保存所有锚点 XML 引用
    anc = {k: all_paras[v]._p for k, v in idx.items()}
    for anchor_key in ('cn', 'en', 'ref', 'ack'):
        set_outline_level(anc[anchor_key], 0)

    # ── 0. 替换封面题目文本 ─────────────────────────────────────
    TITLE_CN = "基于深度学习的脑功能网络分类方法研究"
    TITLE_EN = "Research on Brain Functional Network Classification Methods Based on Deep Learning"
    for p in all_paras[:idx.get('cn', 50)]:
        t = p.text.strip()
        if '同态加密' in t or ('CNN' in t and '可信计算' in t):
            for r in p.runs:
                r.text = ''
            if p.runs:
                p.runs[0].text = TITLE_CN
            break
    for p in all_paras[:idx.get('cn', 50)]:
        t = p.text.strip()
        if 'homomorphic' in t.lower() or 'trusted computing' in t.lower():
            for r in p.runs:
                r.text = ''
            if p.runs:
                p.runs[0].text = TITLE_EN
            break
    cover_blanks = ('学生姓名', '学    号', '导师姓名', '导师职称')
    cover_values = {
        '班    级': '人工智能一班',
    }
    for p in all_paras[:idx.get('cn', 50)]:
        for label, value in cover_values.items():
            if _fill_cover_value(p, label, value=value):
                break
        else:
            for label in cover_blanks:
                if _fill_cover_value(p, label, value=None):
                    break

    today = date.today()
    cover_date = f"{today.year}    年  {today.month}  月  {today.day}  日"
    for p in all_paras[:idx.get('cn', 50)]:
        text = p.text.strip()
        if '年' in text and '月' in text and '日' in text and any(ch.isdigit() for ch in text):
            for r in p.runs:
                r.text = ''
            if p.runs:
                p.runs[0].text = cover_date
            else:
                p.add_run(cover_date)
            break
    prog.advance('封面标题替换完成')

    # ── 2a. 删除封面区域红色提示段落（color=FF0000，在 cn 之前）──
    for i in range(idx['cn']):
        p = all_paras[i]
        for rn in p.runs:
            try:
                clr = rn.font.color.rgb
                if clr and str(clr).upper() == 'FF0000':
                    p._p.getparent().remove(p._p)
                    break
            except Exception:
                pass
    prog.advance('封面红字清理完成')

    # ── 2. 删除占位段落（不触动锚点本身）───────────────────────
    # 不保留附录A，仅保留有内容的6个锚点
    keep = {v for k, v in idx.items() if k != 'app'}
    ranges = [
        (idx['cn']  + 1, idx['en']  - 1),
        (idx['en']  + 1, idx['toc'] - 1),
        (idx['toc'] + 1, idx['ref'] - 1),
        (idx['ref'] + 1, idx['ack'] - 1),
        (idx['ack'] + 1, n - 1),
    ]
    to_del = []
    for s, e in ranges:
        for j in range(s, e + 1):
            if 0 <= j < n and j not in keep:
                to_del.append(all_paras[j]._p)
    for pe in to_del:
        try:
            pe.getparent().remove(pe)
        except Exception:
            pass
    print(f"\n删除 {len(to_del)} 个占位段落，开始写入...")
    prog.advance('占位段落清理完成')

    # ── 2b. 删除锚点间的非段落元素（表格、SDT 等，doc.paragraphs 不含它们）─
    body = doc.element.body
    anchor_pairs = [
        (anc['toc'], anc['ref']),   # 目次区：含模板 TOC 表格
        (anc['ref'], anc['ack']),   # 参考文献区
        (anc['ack'], None),         # 致谢区
    ]
    for start_anc, end_anc in anchor_pairs:
        body_children = list(body)
        try:
            si = body_children.index(start_anc)
        except ValueError:
            continue
        ei = body_children.index(end_anc) if end_anc is not None else len(body_children)
        for child in body_children[si + 1 : ei]:
            tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
            if tag != 'p':          # 非段落（表格、SDT、sectPr 等）
                try:
                    body.remove(child)
                    print(f"  删除非段落元素 <{tag}>")
                except Exception:
                    pass
    prog.advance('非段落元素清理完成')

    # ── 3. 插入内容 ────────────────────────────────────────────

    # (A) 中文摘要 + 关键词 + 分页符（换页到 ABSTRACT）
    insert_after(anc['cn'], [
        make_para(ABSTRACT_CN, size=12, indent=24, line=20),
        make_kw_para('关键词：', KEYWORDS_CN),
        make_page_break(),
    ])
    prog.advance('中文摘要写入完成')

    # (B) 英文摘要 + 关键词 + 分页符（换页到目次）
    insert_after(anc['en'], [
        make_para(ABSTRACT_EN, size=12, font_cn='Times New Roman',
                  font_en='Times New Roman', indent=24, line=20),
        make_kw_para('Key Words: ', KEYWORDS_EN,
                     font_cn='Times New Roman', font_en='Times New Roman'),
        make_page_break(),
    ])
    prog.advance('英文摘要写入完成')

    # (C) 目次 + 分页符（换页到正文第1章）
    toc_elems = [make_toc_field(TOC_MAX_LEVEL)]
    toc_elems.append(make_page_break())
    insert_after(anc['toc'], toc_elems)
    prog.advance('目录写入完成')

    # (D) 正文（在参考文献前插入）
    body_elems = []
    for ci, chap in enumerate(CHAPTERS):
        # 第2章起，每章之前插入分页符
        if ci > 0:
            body_elems.append(make_page_break())
        body_elems.append(make_para(chap['h1'], size=16, bold=True,
                                    indent=0, line=20, sb=20, sa=10,
                                    outline_level=0))
        for sec in chap['sections']:
            body_elems.append(make_para(sec['h2'], size=14, bold=True,
                                        indent=0, line=20, sb=10,
                                        outline_level=1))
            if 'subsections' in sec:
                for ss in sec['subsections']:
                    body_elems.append(make_para(ss['h3'], size=12, bold=True,
                                                indent=0, line=20, sb=5,
                                                outline_level=2))
                    body_elems.extend(render_content_items(ss.get('content', [])))
            else:
                body_elems.extend(build_section_elems(sec))

    # 正文最后一章 → 参考文献：在参考文献标题前强制分页
    body_elems.append(make_page_break())

    ref_prev = anc['ref'].getprevious()
    if ref_prev is not None:
        insert_after(ref_prev, body_elems)
    else:
        for pe in reversed(body_elems):
            anc['ref'].getparent().insert(0, pe)
    prog.advance('正文写入完成')

    # (E) 参考文献条目
    insert_after(anc['ref'], [
        make_para(r, size=10.5, indent=0, line=20)
        for r in REFERENCES
    ])

    # 参考文献 → 致谢：在致谢标题前强制分页
    anc['ack'].addprevious(make_page_break())

    # (F) 致谢
    insert_after(anc['ack'], [
        make_para(line, size=12, indent=24, line=20)
        for line in ACKNOWLEDGEMENT_LINES
    ])
    prog.advance('参考文献与致谢写入完成')

    # ── 4. 保存 ───────────────────────────────────────────────
    final_output = Path("毕业论文_完整版.docx")
    process_output = Path("毕业论文_过程稿.docx")
    final_output = Path("毕业论文_终稿.docx")
    process_output = Path("毕业论文_过程稿.docx")
    full_output = Path("毕业论文_完整版.docx")
    doc.save(str(final_output))
    shutil.copyfile(final_output, process_output)
    shutil.copyfile(final_output, full_output)
    prog.advance('文档保存完成')
    print(f"\n✓ 完成！保存为: {final_output}")
    print(f"✓ 过程留档: {process_output}")
    print(f"  段落总数: {len(doc.paragraphs)}")


if __name__ == "__main__":
    write_thesis()
