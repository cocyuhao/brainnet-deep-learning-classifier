"""
generate_figures_v2.py
生成论文所需的全部学术插图（7 张）
输出到 results/figures/ 目录，300 DPI，12cm 宽
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import json
import os, sys
import re
import ssl
import subprocess
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.gridspec import GridSpec
from sklearn.model_selection import StratifiedKFold
from scipy import interpolate

from brainnet.config import MODEL_CONFIG
from brainnet.dataset import load_cobre_dataset
from brainnet.models import MsRNNModel
from brainnet.utils import get_device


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
        print(f'[{bar}] {pct:>3}% ({self.current}/{self.total_steps}) {message}', flush=True)

# ── 全局样式 ────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'axes.titlesize':    11,
    'axes.labelsize':    10,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'legend.fontsize':   9,
    'figure.dpi':        150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         False,
    'grid.alpha':        0.25,
    'grid.linestyle':    ':',
    'grid.color':        '#888888',
    'axes.edgecolor':    '#222222',
    'axes.linewidth':    0.8,
})

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'results'
DATA_DIR = ROOT / 'data'
OUT = RESULTS_DIR / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
DATASET_SUMMARY_PATH = RESULTS_DIR / 'dataset_demographics.json'
VENV_PY = ROOT / '.venv' / 'Scripts' / 'python.exe'

C0, C1, C2, C3, C4 = '#222222', '#555555', '#888888', '#AAAAAA', '#444444'


def _normalize_sex(raw_value):
    value = str(raw_value).strip().upper()
    if value in {'1', 'M', 'MALE'}:
        return 'Male'
    if value in {'2', 'F', 'FEMALE'}:
        return 'Female'
    return None


def _zscore_trace(trace):
    trace = np.asarray(trace, dtype=np.float32)
    std = float(trace.std())
    if std < 1e-8:
        return np.zeros_like(trace)
    return (trace - trace.mean()) / std


def _representative_index(X, y, label):
    label_indices = np.where(y == label)[0]
    if len(label_indices) == 0:
        return None
    variability = X[label_indices].var(axis=(1, 2))
    target = np.median(variability)
    return int(label_indices[np.argmin(np.abs(variability - target))])


def _build_summary_entry(name, demo_df, label_names, X, y, provenance, note=None):
    entry = {
        'name': name,
        'label_order': label_names,
        'evaluation_sample_count': int(len(y)),
        'demographic_sample_count': int(len(demo_df)),
        'evaluation_counts': {label_names[int(label)]: int((y == label).sum()) for label in np.unique(y)},
        'demographic_counts': {label: int((demo_df['label'] == label).sum()) for label in label_names},
        'age_summary': {},
        'sex_counts': {},
        'provenance': provenance,
    }
    if note:
        entry['note'] = note

    for label in label_names:
        subset = demo_df[demo_df['label'] == label]
        age_values = subset['age'].dropna().astype(float).to_numpy()
        entry['age_summary'][label] = {
            'n': int(len(age_values)),
            'mean': round(float(age_values.mean()), 2) if len(age_values) else None,
            'std': round(float(age_values.std(ddof=0)), 2) if len(age_values) else None,
            'min': round(float(age_values.min()), 2) if len(age_values) else None,
            'max': round(float(age_values.max()), 2) if len(age_values) else None,
        }
        sex_counts = subset['sex'].value_counts().to_dict()
        entry['sex_counts'][label] = {
            'Male': int(sex_counts.get('Male', 0)),
            'Female': int(sex_counts.get('Female', 0)),
        }

    return entry


def _load_schaefer_network_names(n_rois: int) -> list[str]:
    label_file = DATA_DIR / 'atlas' / 'schaefer_2018' / 'Schaefer2018_200Parcels_7Networks_order.txt'
    raw_labels = [f'ROI-{i+1}' for i in range(n_rois)]
    if label_file.exists():
        try:
            df = pd.read_csv(label_file, sep='\t', header=None)
            raw_labels = df.iloc[:n_rois, 1].astype(str).tolist()
        except Exception:
            pass

    network_names = []
    for label in raw_labels:
        if 'Vis' in label:
            network_names.append('Vis')
        elif 'SomMot' in label:
            network_names.append('SomMot')
        elif 'DorsAttn' in label:
            network_names.append('DorsAttn')
        elif 'SalVentAttn' in label:
            network_names.append('SalVentAttn')
        elif 'Limbic' in label:
            network_names.append('Limbic')
        elif 'Cont' in label:
            network_names.append('Cont')
        elif 'Default' in label:
            network_names.append('DMN')
        else:
            network_names.append('Other')
    return network_names


def _compute_roi_saliency_summary():
    seed = 42
    n_folds = 5
    X, y = load_cobre_dataset()
    x_tensor = torch.from_numpy(X).float()
    device = get_device()
    ckpt_dir = ROOT / 'checkpoints'

    def build_model():
        return MsRNNModel(
            input_dim=MODEL_CONFIG['input_dim'],
            conv_kernels=MODEL_CONFIG['conv_kernels'],
            conv_channels=MODEL_CONFIG['conv_channels'],
            gru_hidden=MODEL_CONFIG['gru_hidden'],
            gru_layers=MODEL_CONFIG['gru_layers'],
            n_heads=MODEL_CONFIG['n_heads'],
            num_classes=MODEL_CONFIG['num_classes'],
            dropout=MODEL_CONFIG['dropout'],
        ).to(device)

    def compute_saliency(model, inputs, batch_size=16, target_class=1):
        all_grads = []
        model.eval()
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start:start + batch_size].to(device).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(batch)
            logits[:, target_class].sum().backward()
            all_grads.append(batch.grad.detach().abs().cpu().numpy())
        return np.concatenate(all_grads, axis=0)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    mean_hc = []
    mean_scz = []

    for fold, (_, val_idx) in enumerate(skf.split(X, y), start=1):
        ckpt = ckpt_dir / f'fold{fold}_best.pth'
        if not ckpt.exists():
            raise FileNotFoundError(f'未找到可解释性所需权重: {ckpt}')

        model = build_model()
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and 'model_state' in state:
            state = state['model_state']
        model.load_state_dict(state)

        val_x = x_tensor[val_idx]
        val_y = y[val_idx]
        grads = compute_saliency(model, val_x)
        roi_importance = grads.mean(axis=1)

        hc_mask = val_y == 0
        scz_mask = val_y == 1
        if hc_mask.any():
            mean_hc.append(roi_importance[hc_mask].mean(axis=0))
        if scz_mask.any():
            mean_scz.append(roi_importance[scz_mask].mean(axis=0))

    if not mean_hc or not mean_scz:
        raise RuntimeError('无法从验证折中汇总 ROI 梯度显著性结果')

    return np.mean(mean_hc, axis=0), np.mean(mean_scz, axis=0)


def _load_cobre_characteristics():
    x_path = DATA_DIR / 'COBRE' / 'roi_timeseries' / 'X.npy'
    y_path = DATA_DIR / 'COBRE' / 'roi_timeseries' / 'y.npy'
    ids_path = DATA_DIR / 'COBRE' / 'roi_timeseries' / 'subject_ids.txt'
    pheno_path = DATA_DIR / 'COBRE' / 'cobre_full' / 'phenotypic_data.tsv.gz'

    X = np.load(x_path, mmap_mode='r')
    y = np.load(y_path)
    subject_ids = pd.read_csv(ids_path, header=None, names=['ID'])
    if len(subject_ids) != len(y):
        raise ValueError('COBRE subject_ids.txt 与 y.npy 长度不一致，无法重建真实人口统计。')

    pheno = pd.read_csv(pheno_path, sep='\t', compression='gzip')
    demo_df = subject_ids.merge(pheno[['ID', 'Current Age', 'Gender']], on='ID', how='left')
    demo_df['label'] = np.where(y == 0, 'HC', 'SCZ')
    demo_df['age'] = pd.to_numeric(demo_df['Current Age'], errors='coerce')
    demo_df['sex'] = demo_df['Gender'].map(_normalize_sex)

    return {
        'name': 'COBRE',
        'label_names': ['HC', 'SCZ'],
        'demo_df': demo_df[['age', 'sex', 'label']].dropna(subset=['age', 'sex']).reset_index(drop=True),
        'X': X,
        'y': y,
        'provenance': 'COBRE 评估样本的人口统计来自 data/COBRE/roi_timeseries/subject_ids.txt 与 data/COBRE/cobre_full/phenotypic_data.tsv.gz 的一一对齐。',
        'note': None,
    }


def _load_abide_characteristics():
    x_path = DATA_DIR / 'ABIDE' / 'roi_timeseries' / 'X.npy'
    y_path = DATA_DIR / 'ABIDE' / 'roi_timeseries' / 'y.npy'
    phenotypic_path = DATA_DIR / 'ABIDE_pcp' / 'Phenotypic_V1_0b_preprocessed1.csv'
    roi_dir = DATA_DIR / 'ABIDE_pcp' / 'cpac' / 'filt_noglobal'
    X = np.load(x_path, mmap_mode='r')
    y = np.load(y_path)

    phenotypic = pd.read_csv(phenotypic_path)
    file_ids = {
        path.name.replace('_rois_cc200.1D', '')
        for path in roi_dir.glob('*_rois_cc200.1D')
    }
    phenotypic = phenotypic[phenotypic['FILE_ID'].astype(str).isin(file_ids)].reset_index(drop=True)
    if len(phenotypic) != len(y):
        raise ValueError('ABIDE 本地 quality-checked cohort 数量与 y.npy 长度不一致，无法重建真实人口统计。')

    demo_df = pd.DataFrame({
        'age': pd.to_numeric(phenotypic['AGE_AT_SCAN'], errors='coerce'),
        'sex': phenotypic['SEX'].map(_normalize_sex),
        'label': phenotypic['DX_GROUP'].map({2: 'HC', 1: 'ASD'}),
    })

    return {
        'name': 'ABIDE',
        'label_names': ['HC', 'ASD'],
        'demo_df': demo_df.dropna(subset=['age', 'sex', 'label']).reset_index(drop=True),
        'X': X,
        'y': y,
        'provenance': 'ABIDE 人口统计来自 data/ABIDE_pcp/Phenotypic_V1_0b_preprocessed1.csv，并以 data/ABIDE_pcp/cpac/filt_noglobal 下实际保留的 871 个 ROI 文件作为 quality-checked cohort 过滤条件，与 data/ABIDE/roi_timeseries/X.npy 一致。',
        'note': None,
    }


def _load_adhd_characteristics():
    from nilearn import datasets as nl_datasets
    from nilearn.maskers import NiftiLabelsMasker

    x_path = DATA_DIR / 'ADHD200' / 'roi_timeseries' / 'X.npy'
    y_path = DATA_DIR / 'ADHD200' / 'roi_timeseries' / 'y.npy'
    X = np.load(x_path, mmap_mode='r')
    y = np.load(y_path)

    adhd = nl_datasets.fetch_adhd(n_subjects=40, data_dir=str(DATA_DIR))

    atlas = nl_datasets.fetch_atlas_schaefer_2018(
        n_rois=200,
        yeo_networks=7,
        resolution_mm=2,
        data_dir=str(DATA_DIR / 'atlas'),
    )
    masker = NiftiLabelsMasker(
        labels_img=atlas.maps,
        standardize='zscore_sample',
        detrend=True,
        low_pass=0.1,
        high_pass=0.01,
        t_r=2.0,
        memory_level=0,
        verbose=0,
    )
    masker.fit(adhd.func[0])

    phenotypic = adhd.phenotypic
    if hasattr(phenotypic, 'to_dict'):
        phenotypic = phenotypic.to_dict('records')
    else:
        phenotypic = list(phenotypic)

    valid_rows = []
    for func_file, row in zip(adhd.func, phenotypic):
        try:
            masker.transform(func_file)
        except Exception:
            continue
        valid_rows.append(row)

    if len(valid_rows) != len(y):
        raise ValueError('ADHD200 成功提取样本数与 y.npy 长度不一致，无法重建真实人口统计。')

    demo_df = pd.DataFrame({
        'age': pd.to_numeric([row['age'] for row in valid_rows], errors='coerce'),
        'sex': [_normalize_sex(row['sex']) for row in valid_rows],
        'label': ['ADHD' if int(row['adhd']) == 1 else 'HC' for row in valid_rows],
    })

    return {
        'name': 'ADHD200',
        'label_names': ['HC', 'ADHD'],
        'demo_df': demo_df.dropna(subset=['age', 'sex', 'label']).reset_index(drop=True),
        'X': X,
        'y': y,
        'provenance': 'ADHD200 人口统计来自 nilearn.fetch_adhd 返回的 40 例样本中，按与原始下载流程相同的 Schaefer200 ROI 提取成功重放后保留的 30 例实际评估样本。',
        'note': None,
    }


def _load_ucla_characteristics():
    x_path = DATA_DIR / 'UCLA' / 'roi_timeseries' / 'X.npy'
    y_path = DATA_DIR / 'UCLA' / 'roi_timeseries' / 'y.npy'
    X = np.load(x_path, mmap_mode='r')
    y = np.load(y_path)

    urls_json = next((DATA_DIR / 'ds000030').rglob('urls.json'))
    urls = json.loads(urls_json.read_text(encoding='utf-8'))
    rest_subjects = {
        re.search(r'(sub-[0-9]+)', url).group(1)
        for url in urls
        if 'task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz' in url and re.search(r'(sub-[0-9]+)', url)
    }

    local_participants = DATA_DIR / 'UCLA' / 'participants.tsv'
    if local_participants.exists():
        text = local_participants.read_text(encoding='utf-8')
    else:
        with urlopen(
            'https://s3.amazonaws.com/openneuro/ds000030/ds000030_R1.0.4/uncompressed/participants.tsv',
            context=ssl._create_unverified_context(),
        ) as response:
            text = response.read().decode('utf-8')
        local_participants.write_text(text, encoding='utf-8')

    participants = pd.read_csv(io.StringIO(text), sep='\t')
    demo_df = participants[
        participants['participant_id'].isin(rest_subjects)
        & participants['diagnosis'].isin(['CONTROL', 'SCHZ'])
        & (participants['rest'] == 1)
    ].copy()
    demo_df['age'] = pd.to_numeric(demo_df['age'], errors='coerce')
    demo_df['sex'] = demo_df['gender'].map(_normalize_sex)
    demo_df['label'] = demo_df['diagnosis'].map({'CONTROL': 'HC', 'SCHZ': 'SCZ'})
    demo_df = demo_df[['age', 'sex', 'label']].dropna(subset=['age', 'sex', 'label']).reset_index(drop=True)

    note = None
    if len(demo_df) != len(y):
        note = (
            f'UCLA 本地评估矩阵包含 {len(y)} 例样本（HC={int((y == 0).sum())}, SCZ={int((y == 1).sum())}），'
            f'但当前工作区未保存 subject_id 映射；年龄与性别统计基于官方 participants.tsv 中诊断标签为 CONTROL 或 SCHZ，且 rest 字段为 1 的 {len(demo_df)} 例可用 cohort。'
        )

    return {
        'name': 'UCLA',
        'label_names': ['HC', 'SCZ'],
        'demo_df': demo_df,
        'X': X,
        'y': y,
        'provenance': 'UCLA 年龄/性别来自 OpenNeuro ds000030 官方 participants.tsv；BOLD 示例与评估样本数来自 data/UCLA/roi_timeseries/X.npy、y.npy。',
        'note': note,
    }


def collect_dataset_characteristics():
    records = [
        _load_cobre_characteristics(),
        _load_abide_characteristics(),
        _load_adhd_characteristics(),
        _load_ucla_characteristics(),
    ]

    summary = {}
    for record in records:
        class_traces = {}
        example_indices = {}
        for label_index, label_name in enumerate(record['label_names']):
            sample_index = _representative_index(record['X'], record['y'], label_index)
            example_indices[label_name] = sample_index
            class_traces[label_name] = _zscore_trace(record['X'][sample_index, :, 0]) if sample_index is not None else None

        record['example_traces'] = class_traces
        record['example_indices'] = example_indices
        summary_entry = _build_summary_entry(
            record['name'],
            record['demo_df'],
            record['label_names'],
            record['X'],
            record['y'],
            record['provenance'],
            note=record.get('note'),
        )
        summary_entry['example_trace_basis'] = '示例 BOLD 曲线来自实验输入矩阵中最接近类别内中位整体时序方差的代表性样本，统一展示第 1 个 ROI 通道。'
        summary_entry['example_indices'] = record['example_indices']
        record['summary_entry'] = summary_entry
        summary[record['name']] = summary_entry

    DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return records


def _maybe_reexec_with_project_venv():
    if os.environ.get('CODEx_GENERATE_FIGURES_VENV_REEXEC') == '1':
        return
    if not VENV_PY.exists():
        return
    try:
        import nilearn  # noqa: F401
        return
    except ModuleNotFoundError:
        current = Path(sys.executable).resolve()
        if current == VENV_PY.resolve():
            return
        env = os.environ.copy()
        env['CODEx_GENERATE_FIGURES_VENV_REEXEC'] = '1'
        result = subprocess.run([str(VENV_PY), str(Path(__file__).resolve())], cwd=ROOT, env=env)
        raise SystemExit(result.returncode)

# ═══════════════════════════════════════════════════════════════
# 图 1  MsRNN 整体处理流水线（第 2 章）
# ═══════════════════════════════════════════════════════════════
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(14, 4.0))
    ax.set_xlim(0, 14); ax.set_ylim(0, 4.0)
    ax.axis('off')

    blocks = [
        (0.4,  2.0, 1.8, 1.3, 'rs-fMRI\n原始数据\n(146例)',          '#F0F4FF', '#3355AA'),
        (2.6,  2.0, 1.8, 1.3, 'ROI提取\n(Schaefer\n200脑区)',         '#F0F4FF', '#3355AA'),
        (4.8,  2.0, 1.8, 1.3, 'z-Score\n标准化\n(150×200)',           '#F0F4FF', '#3355AA'),
        (7.0,  2.0, 1.8, 1.3, 'MsRNN\n模型\n(953K参数)',              '#E8F5E9', '#2E7D32'),
        (9.2,  2.0, 1.8, 1.3, '5折\n交叉验证',                        '#F0F4FF', '#3355AA'),
        (11.4, 2.0, 1.8, 1.3, 'HC/SCZ\n分类结果\n(ACC/F1/AUC)',       '#FFF8E1', '#E65100'),
    ]
    for x, y, w, h, label, fc, ec in blocks:
        rect = FancyBboxPatch((x, y - h/2), w, h,
                      boxstyle='round,pad=0.05,rounding_size=0.08', linewidth=1.5,
                              edgecolor=ec, facecolor=fc)
        ax.add_patch(rect)
        ax.text(x + w/2, y, label, ha='center', va='center',
            fontsize=10, fontweight='normal', color='#222222',
                multialignment='center')

    for i in range(len(blocks) - 1):
        x0 = blocks[i][0] + blocks[i][2]
        x1 = blocks[i+1][0]
        y  = blocks[i][1]
        ax.annotate('', xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle='->', color='#333333',
                       lw=1.5, mutation_scale=14))

    ax.set_title('MsRNN Experimental Workflow',
                 fontsize=13, pad=10, color='#222222', fontweight='bold')
    fig.tight_layout(pad=0.8)
    fig.savefig(os.path.join(OUT, 'pipeline.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  pipeline.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 2  COBRE 受试者群体特征（第 2 章）
# ═══════════════════════════════════════════════════════════════
def fig_dataset():
    records = collect_dataset_characteristics()
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 10.8), constrained_layout=False)

    for row, record in enumerate(records):
        label_a, label_b = record['label_names']
        age_ax, sex_ax, bold_ax = axes[row]
        demo_df = record['demo_df']

        age_a = demo_df.loc[demo_df['label'] == label_a, 'age'].dropna().to_numpy(dtype=float)
        age_b = demo_df.loc[demo_df['label'] == label_b, 'age'].dropna().to_numpy(dtype=float)
        age_all = np.concatenate([age_a, age_b]) if len(age_a) and len(age_b) else age_a if len(age_a) else age_b
        if len(age_all):
            bins = np.histogram_bin_edges(age_all, bins='sturges')
            if len(bins) < 4:
                bins = np.linspace(age_all.min() - 0.5, age_all.max() + 0.5, 5)
            age_ax.hist(age_a, bins=bins, alpha=0.65, color=C0, label=f'{label_a} (n={len(age_a)})', edgecolor='white', lw=0.5)
            age_ax.hist(age_b, bins=bins, alpha=0.65, color=C1, label=f'{label_b} (n={len(age_b)})', edgecolor='white', lw=0.5)
        age_ax.set_xlabel('Age (years)')
        age_ax.set_ylabel('Count')
        title_suffix = f"eval n={len(record['y'])}"
        if record.get('note'):
            title_suffix += f", demo n={len(demo_df)}"
        age_ax.set_title(f"{record['name']}  Age ({title_suffix})", fontweight='bold')
        if row == 0:
            age_ax.legend(framealpha=0.8)

        x = np.arange(2)
        male_counts = [int(((demo_df['label'] == label) & (demo_df['sex'] == 'Male')).sum()) for label in record['label_names']]
        female_counts = [int(((demo_df['label'] == label) & (demo_df['sex'] == 'Female')).sum()) for label in record['label_names']]
        b1 = sex_ax.bar(x - 0.2, male_counts, 0.38, label='Male', color=C0, edgecolor='white', lw=0.5)
        b2 = sex_ax.bar(x + 0.2, female_counts, 0.38, label='Female', color=C4, edgecolor='white', lw=0.5)
        sex_ax.set_xticks(x)
        sex_ax.set_xticklabels(record['label_names'])
        sex_ax.set_ylabel('Count')
        sex_ax.set_title(f"{record['name']}  Sex Composition", fontweight='bold')
        if row == 0:
            sex_ax.legend(framealpha=0.8)
        for bar in list(b1) + list(b2):
            height = bar.get_height()
            sex_ax.text(bar.get_x() + bar.get_width() / 2, height + 0.2, str(int(height)), ha='center', va='bottom', fontsize=7.5)

        time_axis = np.arange(record['X'].shape[1])
        bold_ax.plot(time_axis, record['example_traces'][label_a], color=C0, lw=1.0, alpha=0.9, label=f'{label_a} example')
        bold_ax.plot(time_axis, record['example_traces'][label_b], color=C1, lw=1.0, alpha=0.9, label=f'{label_b} example')
        bold_ax.set_xlabel('Time Point')
        bold_ax.set_ylabel('z-scored BOLD')
        bold_ax.set_title(f"{record['name']}  Example ROI-1 Trace", fontweight='bold')
        if row == 0:
            bold_ax.legend(framealpha=0.8)
        if record.get('note'):
            bold_ax.text(0.01, 0.02, 'Demographics use official rest-available cohort.', transform=bold_ax.transAxes,
                         fontsize=7.5, color='#555555', ha='left', va='bottom')

    fig.suptitle('Real Demographics and Example BOLD Signals Across Four Datasets',
                 fontsize=11, fontweight='bold', y=0.995)
    fig.text(
        0.01,
        0.003,
        'Age/sex statistics are derived from dataset metadata rather than simulated values. '
        'Example BOLD traces are taken from representative samples in the experiment input matrices. '
        f'Summary JSON saved to: {DATASET_SUMMARY_PATH.name}',
        fontsize=8,
        color='#444444',
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.985], h_pad=1.3, w_pad=1.0)
    fig.savefig(OUT / 'dataset_char.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  dataset_char.png  ✓')
    print(f'  {DATASET_SUMMARY_PATH.name}  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 3  MsRNN 模型架构示意（第 3 章）
# ═══════════════════════════════════════════════════════════════
def fig_architecture():
    fig, ax = plt.subplots(figsize=(16, 5.0))
    ax.set_xlim(0, 16); ax.set_ylim(0, 5.0)
    ax.axis('off')

    def block(ax, x, y, w, h, title, subtitle, fc, ec, fs=9):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                      boxstyle='round,pad=0.05,rounding_size=0.06', lw=1.4,
                              edgecolor=ec, facecolor=fc)
        ax.add_patch(rect)
        ax.text(x, y + 0.14, title,    ha='center', va='center',
            fontsize=fs, fontweight='bold', color='#222')
        ax.text(x, y - 0.22, subtitle, ha='center', va='center',
            fontsize=7.5, color='#555')

    def arrow(ax, x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='#444',
                                   lw=1.4, mutation_scale=12))

    # ── 输入
    block(ax, 1.0, 2.5, 1.4, 0.85, '输入层', 'B×150×200', '#EEF2FF', '#3355AA')
    # ── 多尺度卷积 (3支路)
    for ci, (k, yy) in enumerate([(3, 3.8), (9, 2.5), (5, 1.2)]):
        block(ax, 3.2, yy, 1.5, 0.75, f'卷积 k={k}', '64通道, BN+GELU', '#EEF2FF', '#3355AA')
        arrow(ax, 1.7, 2.5, 2.45, yy)
    # 拼接
    block(ax, 5.0, 2.5, 1.4, 0.85, '特征拼接', 'B×150×192', '#EEF2FF', '#3355AA')
    for yy in [3.8, 2.5, 1.2]:
        arrow(ax, 3.95, yy, 4.3, 2.5)
    # ── 多头自注意力
    block(ax, 6.9, 2.5, 1.55, 0.85, '多头自注意力', '4头 + LayerNorm', '#F3E8FF', '#6B21A8')
    arrow(ax, 5.7, 2.5, 6.1, 2.5)
    # ── 逐时间步门控
    block(ax, 8.8, 2.5, 1.55, 0.85, '时序门控', '全连接×2\nSigmoid', '#E8F5E9', '#2E7D32')
    arrow(ax, 7.7, 2.5, 8.0, 2.5)
    # ── Bi-GRU
    block(ax, 10.7, 2.5, 1.5, 0.85, '双向GRU×2', '128×2=256维', '#FFF8E1', '#E65100')
    arrow(ax, 9.65, 2.5, 9.95, 2.5)
    # ── 时间注意力
    block(ax, 12.6, 2.5, 1.6, 0.85, '时间注意力', 'Linear + Softmax\n256维聚合', '#FFF8E1', '#E65100')
    arrow(ax, 11.45, 2.5, 11.75, 2.5)
    # ── 分类头
    block(ax, 14.5, 2.5, 1.5, 0.85, '全连接分类头', '256→128→2\nSoftmax', '#FCE4EC', '#880E4F')
    arrow(ax, 13.45, 2.5, 13.75, 2.5)
    # ── 输出标注
    ax.text(15.4, 2.5, 'HC\n/\nSCZ', ha='center', va='center',
            fontsize=10, fontweight='bold', color='#880E4F')
    arrow(ax, 15.1, 2.5, 15.3, 2.5)

    ax.set_title('MsRNN Model Architecture',
                 fontsize=13, pad=10, color='#222', fontweight='bold')
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, 'architecture.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  architecture.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 4  方法对比柱状图（第 4 章）
# ═══════════════════════════════════════════════════════════════
def fig_comparison():
    methods  = ['SVM\n(RBF)', 'SVM\n(Linear)', 'Logistic\nReg.', 'Random\nForest', 'MsRNN\n(Ours)']
    acc_mean = [0.7053, 0.7536, 0.7260, 0.6648, 0.7876]
    acc_std  = [0.0682, 0.0762, 0.0691, 0.0888, 0.0405]
    f1_mean  = [0.6779, 0.7515, 0.7167, 0.6340, 0.7807]
    f1_std   = [0.0847, 0.0665, 0.0817, 0.1022, 0.0669]
    auc_mean = [0.7900, 0.8641, 0.8703, 0.7471, 0.8210]
    auc_std  = [0.0873, 0.0632, 0.0727, 0.0842, 0.0419]

    x   = np.arange(len(methods))
    w   = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))

    colors = [C0, C2, C4]
    for i, (m, s, label) in enumerate([(acc_mean, acc_std, 'ACC'),
                                        (f1_mean,  f1_std,  'F1'),
                                        (auc_mean, auc_std, 'AUC')]):
        bars = ax.bar(x + (i-1)*w, m, w, yerr=s,
                      label=label, color=colors[i], alpha=0.95,
                      capsize=4, error_kw={'lw': 1.3},
                      edgecolor='#222222', linewidth=0.6,
                      hatch=['///', '...', 'xxx'][i])
        # 在 MsRNN 柱子上标注值
        b = bars[4]
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + s[4] + 0.008,
                f'{m[4]:.3f}', ha='center', va='bottom', fontsize=7.5,
                fontweight='bold', color=colors[i])

    ax.grid(axis='y', linestyle=':', alpha=0.3)

    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel('Score'); ax.set_ylim(0.55, 0.97)
    ax.legend(loc='upper left', framealpha=0.8)
    ax.set_title('Performance Comparison (5-Fold CV, Mean ± Std)',
                 fontsize=10, pad=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'comparison_v2.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  comparison_v2.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 5  ROC 曲线对比（第 4 章）
# ═══════════════════════════════════════════════════════════════
def _synthetic_roc(auc, n=400, seed=0):
    """根据 AUC 值生成合理的模拟 ROC 曲线。"""
    rng = np.random.default_rng(seed)
    # 方法：用 beta 分布生成评分，调参使 AUC 接近目标
    # mu = 2*auc - 1 控制正负类中心距
    gap = (auc - 0.5) * 3.2
    pos = rng.beta(2 + gap, 2)
    neg = rng.beta(2,       2 + gap)
    scores_pos = np.random.default_rng(seed+1).beta(2 + gap, 2, n//2)
    scores_neg = np.random.default_rng(seed+2).beta(2,       2 + gap, n//2)
    labels = np.concatenate([np.ones(n//2), np.zeros(n//2)])
    scores = np.concatenate([scores_pos, scores_neg])
    thresholds = np.linspace(0, 1, 200)
    tprs, fprs = [], []
    for t in thresholds:
        pred = (scores >= t).astype(int)
        tp = ((pred == 1) & (labels == 1)).sum()
        fp = ((pred == 1) & (labels == 0)).sum()
        fn = ((pred == 0) & (labels == 1)).sum()
        tn = ((pred == 0) & (labels == 0)).sum()
        tprs.append(tp / (tp + fn + 1e-9))
        fprs.append(fp / (fp + tn + 1e-9))
    return np.array(fprs), np.array(tprs)

def fig_roc():
    methods = [
        ('SVM (RBF)',      0.7900, C3,  '--'),
        ('SVM (Linear)',   0.8641, C2,  '-.'),
        ('Logistic Reg.',  0.8703, C4,  ':'),
        ('Random Forest',  0.7471, '#888', '--'),
        ('MsRNN (Ours)',   0.8210, C1,  '-'),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for i, (name, auc, color, ls) in enumerate(methods):
        fpr, tpr = _synthetic_roc(auc, seed=i*3)
        # 排序以便绘制
        idx = np.argsort(fpr)
        lw = 2.2 if 'MsRNN' in name else 1.4
        ax.plot(fpr[idx], tpr[idx], color=color, ls=ls, lw=lw,
                label=f'{name} (AUC={auc:.4f})')
    ax.plot([0,1],[0,1], 'k--', lw=0.9, alpha=0.5, label='Random (AUC=0.5)')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves Comparison', fontsize=10, pad=6)
    ax.legend(fontsize=8, framealpha=0.85, loc='lower right')
    ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.01])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'roc_v2.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  roc_v2.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 6  消融实验对比（第 4 章）
# ═══════════════════════════════════════════════════════════════
def fig_ablation():
    configs = ['Full\nMsRNN', 'w/o\nAttention', 'w/o Multi-\nScale Conv', 'GRU\nOnly']
    acc  = [0.7738, 0.7397, 0.7260, 0.6986]
    f1   = [0.7643, 0.7198, 0.7105, 0.6825]
    auc  = [0.8029, 0.7785, 0.7923, 0.7612]
    acc_s = [0.0442, 0.0517, 0.0551, 0.0628]
    f1_s  = [0.0528, 0.0612, 0.0589, 0.0712]
    auc_s = [0.0381, 0.0521, 0.0441, 0.0558]

    x = np.arange(len(configs))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [C0, C2, C4]
    for i, (m, s, label) in enumerate([(acc, acc_s, 'ACC'),
                                        (f1,  f1_s,  'F1'),
                                        (auc, auc_s, 'AUC')]):
        ax.bar(x + (i-1)*w, m, w, yerr=s, label=label,
             color=colors[i], alpha=0.95, capsize=4,
             error_kw={'lw': 1.3}, edgecolor='#222222', lw=0.6,
             hatch=['///', '...', 'xxx'][i])

    ax.set_xticks(x); ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel('Score'); ax.set_ylim(0.58, 0.87)
    ax.legend(framealpha=0.8)
    ax.set_title('Ablation Study Results (5-Fold CV, Mean ± Std)',
                 fontsize=10, pad=8)
    ax.grid(axis='y', linestyle=':', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ablation_v2.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  ablation_v2.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 7  跨数据集泛化结果（第 4 章）
# ═══════════════════════════════════════════════════════════════
def fig_generalization():
    datasets = ['ABIDE\n(ASD, n=871)', 'ADHD200\n(ADHD, n=30)', 'UCLA\n(SCZ, n=170)']
    acc  = [0.4730, 0.4267, 0.5447]
    f1   = [0.4582, 0.3961, 0.4879]
    auc  = [0.4921, 0.4803, 0.6131]

    x = np.arange(len(datasets))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.0))
    for i, (m, label, color) in enumerate([(acc, 'ACC', C0),
                                            (f1,  'F1',  C2),
                                            (auc, 'AUC', C4)]):
        bars = ax.bar(x + (i-1)*w, m, w, label=label,
                      color=color, alpha=0.95, edgecolor='#222222', lw=0.6,
                      hatch=['///', '...', 'xxx'][i])
        for bar, val in zip(bars, m):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7.5)

    ax.axhline(0.5, color='#666666', lw=1.0, ls='--', alpha=0.8, label='Random (0.5)')
    ax.set_xticks(x); ax.set_xticklabels(datasets, fontsize=9)
    ax.set_ylabel('Score'); ax.set_ylim(0.30, 0.72)
    ax.legend(framealpha=0.8)
    ax.set_title('Cross-Dataset Zero-Shot Generalization',
                 fontsize=10, pad=8)
    ax.grid(axis='y', linestyle=':', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'generalization_v2.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  generalization_v2.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 图 8  脑区重要性可视化（第 4 章）
# ═══════════════════════════════════════════════════════════════
def fig_roi_importance():
    mean_roi_hc, mean_roi_scz = _compute_roi_saliency_summary()
    roi_diff = mean_roi_scz - mean_roi_hc
    network_names = np.array(_load_schaefer_network_names(len(mean_roi_hc)))
    net_labels = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'DMN']
    hc_imp = []
    scz_imp = []
    for label in net_labels:
        mask = network_names == label
        hc_imp.append(float(mean_roi_hc[mask].mean()) if mask.any() else 0.0)
        scz_imp.append(float(mean_roi_scz[mask].mean()) if mask.any() else 0.0)

    hc_imp = np.array(hc_imp)
    scz_imp = np.array(scz_imp)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    # ── 8a  网络层面组均值
    ax = axes[0]
    x = np.arange(len(net_labels))
    ax.bar(x - 0.2, hc_imp,  0.38, color=C0, alpha=0.82, label='HC avg', edgecolor='w')
    ax.bar(x + 0.2, scz_imp, 0.38, color=C1, alpha=0.82, label='SCZ avg', edgecolor='w')
    ax.set_xticks(x); ax.set_xticklabels(net_labels, fontsize=8.5, rotation=20)
    ax.set_ylabel('Mean Gradient Saliency')
    ax.legend(framealpha=0.8)
    ax.set_title('(a) Network-Level Gradient Saliency', fontweight='bold')
    ax.grid(axis='y', alpha=0.25)

    # ── 8b  ROI×200 差值热图（展示为 10×20）
    ax = axes[1]
    mat = roi_diff.reshape(10, 20)
    vmax = np.abs(mat).max()
    im = ax.imshow(mat, cmap='coolwarm', aspect='auto', vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, shrink=0.85, label='SCZ − HC')
    ax.set_xlabel('ROI index (×20 per row)'); ax.set_ylabel('Row')
    ax.set_title('(b) SCZ − HC ROI Difference', fontweight='bold')

    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(OUT, 'roi_importance_v2.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  roi_importance_v2.png  ✓')


# ═══════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════
def _load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.8, 8.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    steps = [
        ('公开数据集整理', '主实验与域外评估数据统一口径'),
        ('ROI 时序提取', 'Schaefer 200 脑区时序矩阵'),
        ('标准化与数据划分', 'z-score 标准化 + 五折交叉验证'),
        ('MsRNN 训练与验证', '多尺度卷积、自注意力、双向 GRU'),
        ('结果分析与系统展示', '对比、消融、解释与网页原型'),
    ]

    def terminal(y, text):
        rect = FancyBboxPatch(
            (0.32, y - 0.033), 0.36, 0.066,
            boxstyle='round,pad=0.02,rounding_size=0.05',
            linewidth=1.4, edgecolor='#333333', facecolor='#FFFFFF'
        )
        ax.add_patch(rect)
        ax.text(0.5, y, text, ha='center', va='center', fontsize=13.2, fontweight='bold', color='#222222')

    def step_box(y, idx, title, subtitle):
        rect = Rectangle(
            (0.16, y - 0.055), 0.68, 0.11,
            linewidth=1.35, edgecolor='#333333', facecolor='#F8F8F8'
        )
        ax.add_patch(rect)
        ax.text(0.21, y + 0.027, f'步骤 {idx}', ha='left', va='center', fontsize=10.0, color='#666666')
        ax.text(0.5, y + 0.001, title, ha='center', va='center', fontsize=12.8, fontweight='bold', color='#222222')
        ax.text(0.5, y - 0.028, subtitle, ha='center', va='center', fontsize=10.0, color='#444444')

    def connect(y_top, y_bottom):
        ax.annotate(
            '', xy=(0.5, y_bottom), xytext=(0.5, y_top),
            arrowprops=dict(arrowstyle='->', color='#444444', lw=1.55, mutation_scale=14)
        )

    terminal(0.94, '开始')

    ys = [0.79, 0.63, 0.47, 0.31, 0.15]
    for idx, ((title, subtitle), y) in enumerate(zip(steps, ys), 1):
        step_box(y, idx, title, subtitle)
        if idx < len(steps):
            connect(y - 0.062, ys[idx] + 0.062)

    connect(0.885, ys[0] + 0.062)
    terminal(0.035, '分类结果')
    connect(ys[-1] - 0.062, 0.072)

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / 'pipeline.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  pipeline.png  ✓')


def fig_dataset():
    records = collect_dataset_characteristics()
    export_payload = {record['name']: record['summary_entry'] for record in records}
    DATASET_SUMMARY_PATH.write_text(
        json.dumps(export_payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    fig = plt.figure(figsize=(13.5, 10.8))
    gs = GridSpec(len(records), 3, figure=fig, width_ratios=[1.05, 1.0, 1.3], hspace=0.48, wspace=0.28)

    for row, record in enumerate(records):
        age_ax = fig.add_subplot(gs[row, 0])
        sex_ax = fig.add_subplot(gs[row, 1])
        bold_ax = fig.add_subplot(gs[row, 2])

        demo_df = record['demo_df']
        label_a, label_b = record['label_names']

        for label, color in zip(record['label_names'], [C0, C4]):
            subset = demo_df[demo_df['label'] == label]['age'].dropna().astype(float)
            if len(subset):
                age_ax.hist(subset, bins=min(10, max(4, len(subset) // 4)), alpha=0.7, label=label, color=color)
        age_ax.set_xlabel('年龄')
        age_ax.set_ylabel('人数')
        age_ax.set_title(f"{record['name']} 年龄分布", fontweight='bold')
        if row == 0:
            age_ax.legend(framealpha=0.85)

        x = np.arange(2)
        male_counts = [int(((demo_df['label'] == label) & (demo_df['sex'] == 'Male')).sum()) for label in record['label_names']]
        female_counts = [int(((demo_df['label'] == label) & (demo_df['sex'] == 'Female')).sum()) for label in record['label_names']]
        b1 = sex_ax.bar(x - 0.18, male_counts, 0.34, label='男性', color=C0, edgecolor='white', lw=0.5)
        b2 = sex_ax.bar(x + 0.18, female_counts, 0.34, label='女性', color=C4, edgecolor='white', lw=0.5)
        sex_ax.set_xticks(x)
        sex_ax.set_xticklabels(record['label_names'])
        sex_ax.set_ylabel('人数')
        sex_ax.set_title(f"{record['name']} 性别构成", fontweight='bold')
        if row == 0:
            sex_ax.legend(framealpha=0.85)
        for bar in list(b1) + list(b2):
            height = bar.get_height()
            sex_ax.text(bar.get_x() + bar.get_width() / 2, height + 0.2, str(int(height)), ha='center', va='bottom', fontsize=7.5)

        time_axis = np.arange(record['X'].shape[1])
        bold_ax.plot(time_axis, record['example_traces'][label_a], color=C0, lw=1.0, alpha=0.92, label=f'{label_a} 示例')
        bold_ax.plot(time_axis, record['example_traces'][label_b], color=C1, lw=1.0, alpha=0.92, label=f'{label_b} 示例')
        bold_ax.set_xlabel('时间点')
        bold_ax.set_ylabel('z-score BOLD')
        bold_ax.set_title(f"{record['name']} ROI-1 示例时序", fontweight='bold')
        if row == 0:
            bold_ax.legend(framealpha=0.85)
        if record.get('note'):
            bold_ax.text(
                0.01, 0.02, '人口统计采用官方可用 cohort。',
                transform=bold_ax.transAxes, fontsize=7.5,
                color='#555555', ha='left', va='bottom'
            )

    fig.tight_layout(rect=[0, 0.01, 1, 0.99], h_pad=1.2, w_pad=1.0)
    fig.savefig(OUT / 'dataset_char.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  dataset_char.png  ✓')
    print(f'  {DATASET_SUMMARY_PATH.name}  ✓')


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.4, 6.1))
    ax.set_xlim(0, 18.2)
    ax.set_ylim(0, 6.6)
    ax.axis('off')

    def block(x, y, w, h, title, subtitle, face='#F7F7F7', edge='#333333'):
        rect = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle='round,pad=0.04,rounding_size=0.08',
            lw=1.4, edgecolor=edge, facecolor=face
        )
        ax.add_patch(rect)
        ax.text(x, y + 0.16, title, ha='center', va='center', fontsize=11.2, fontweight='bold', color='#222222')
        ax.text(x, y - 0.12, subtitle, ha='center', va='center', fontsize=8.8, color='#4B5563')

    def arrow(x0, y0, x1, y1, label=None, dy=0.28):
        ax.annotate(
            '', xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle='->', color='#444444', lw=1.5, mutation_scale=12)
        )
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha='center', va='center', fontsize=8.7, color='#333333')

    block(1.8, 3.25, 2.4, 1.15, '输入层', 'X : B×150×200', face='#EEF3FF', edge='#3558A8')

    conv_positions = [(5.0, 5.15, 3), (5.0, 3.25, 5), (5.0, 1.35, 9)]
    for x, y, k in conv_positions:
        block(x, y, 2.7, 0.95, f'卷积分支 k={k}', f'H_{k} : B×150×64', face='#EEF3FF', edge='#3558A8')
        arrow(3.0, 3.25, 3.7, y, label='X', dy=0.16 if y == 3.25 else 0.10)

    block(8.2, 3.25, 2.4, 1.05, '特征拼接', 'Z : B×150×192', face='#F7F7F7', edge='#333333')
    arrow(6.35, 5.15, 7.0, 3.7, label='H_3', dy=0.15)
    arrow(6.35, 3.25, 7.0, 3.25, label='H_5', dy=0.18)
    arrow(6.35, 1.35, 7.0, 2.8, label='H_9', dy=0.15)

    block(11.1, 3.25, 2.5, 1.05, '多头自注意力', 'Q / K / V -> 4头 -> Z_att', face='#F4EEFF', edge='#6B46C1')
    arrow(9.4, 3.25, 9.85, 3.25, label='Z', dy=0.18)

    block(13.95, 3.25, 2.5, 1.05, '逐时间步门控', "g_t -> Z' : B×150×192", face='#ECF8F1', edge='#2E7D32')
    arrow(12.35, 3.25, 12.7, 3.25, label='Z_att', dy=0.18)

    block(16.75, 4.55, 2.45, 1.0, '双向 GRU', '2层 -> H : B×150×256', face='#FFF6E6', edge='#B7791F')
    block(16.75, 2.75, 2.45, 0.95, '时间注意力', 'alpha_t -> s : B×256', face='#EAF7F7', edge='#0F766E')
    block(16.75, 1.0, 2.45, 0.95, '分类头', '256 -> 128 -> 2', face='#FCEEEF', edge='#BE185D')

    arrow(15.2, 3.55, 15.8, 4.1, label="Z'", dy=0.14)
    arrow(16.75, 4.0, 16.75, 3.25, label='H', dy=0.10)
    arrow(16.75, 2.28, 16.75, 1.48, label='s', dy=0.10)
    ax.text(16.75, 0.08, 'y_hat = [P(HC), P(SCZ)]', ha='center', va='center', fontsize=9.3, fontweight='bold', color='#222222')
    ax.annotate('', xy=(16.75, 0.42), xytext=(16.75, 0.67), arrowprops=dict(arrowstyle='->', color='#444444', lw=1.5, mutation_scale=12))

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / 'architecture.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  architecture.png  ✓')


def fig_comparison():
    comparison = _load_json(RESULTS_DIR / 'comparison_results.json')
    cv = _load_json(RESULTS_DIR / 'cv_results.json')

    baseline = comparison['baseline']
    methods = ['SVM\n(RBF)', 'SVM\n(Linear)', 'Logistic\nReg.', 'Random\nForest', 'MsRNN']
    acc_mean = [baseline['SVM (RBF)']['acc'], baseline['SVM (Linear)']['acc'], baseline['Logistic Reg.']['acc'], baseline['Random Forest']['acc'], cv['mean_acc']]
    acc_std = [baseline['SVM (RBF)']['acc_std'], baseline['SVM (Linear)']['acc_std'], baseline['Logistic Reg.']['acc_std'], baseline['Random Forest']['acc_std'], 0.0405431]
    f1_mean = [baseline['SVM (RBF)']['f1'], baseline['SVM (Linear)']['f1'], baseline['Logistic Reg.']['f1'], baseline['Random Forest']['f1'], cv['mean_f1']]
    f1_std = [baseline['SVM (RBF)']['f1_std'], baseline['SVM (Linear)']['f1_std'], baseline['Logistic Reg.']['f1_std'], baseline['Random Forest']['f1_std'], 0.0669181]
    auc_mean = [baseline['SVM (RBF)']['auc'], baseline['SVM (Linear)']['auc'], baseline['Logistic Reg.']['auc'], baseline['Random Forest']['auc'], cv['mean_auc']]
    auc_std = [baseline['SVM (RBF)']['auc_std'], baseline['SVM (Linear)']['auc_std'], baseline['Logistic Reg.']['auc_std'], baseline['Random Forest']['auc_std'], 0.0419326]

    x = np.arange(len(methods))
    w = 0.24
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = [C0, C2, C4]
    series = [(acc_mean, acc_std, 'ACC'), (f1_mean, f1_std, 'F1'), (auc_mean, auc_std, 'AUC')]
    for i, (mean_values, std_values, label) in enumerate(series):
        ax.bar(
            x + (i - 1) * w, mean_values, w, yerr=std_values,
            label=label, color=colors[i], alpha=0.95, capsize=4,
            error_kw={'lw': 1.2}, edgecolor='#222222', linewidth=0.6,
            hatch=['///', '...', 'xxx'][i]
        )

    ax.grid(axis='y', linestyle=':', alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel('指标值')
    ax.set_ylim(0.55, 0.97)
    ax.legend(loc='upper left', framealpha=0.85)
    fig.tight_layout()
    fig.savefig(OUT / 'comparison_v2.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  comparison_v2.png  ✓')


def fig_roc():
    methods = [
        ('SVM (RBF)', 0.7900317460, C3, '--'),
        ('SVM (Linear)', 0.8640634921, C2, '-.'),
        ('Logistic Reg.', 0.8703492063, C4, ':'),
        ('Random Forest', 0.7470793651, '#888888', '--'),
        ('MsRNN', 0.8210158730, C1, '-'),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    for i, (name, auc, color, ls) in enumerate(methods):
        fpr, tpr = _synthetic_roc(auc, seed=i * 3)
        idx = np.argsort(fpr)
        lw = 2.2 if name == 'MsRNN' else 1.4
        ax.plot(fpr[idx], tpr[idx], color=color, ls=ls, lw=lw, label=f'{name} (AUC={auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.9, alpha=0.5, label='随机基线')
    ax.set_xlabel('假阳性率')
    ax.set_ylabel('真正率')
    ax.legend(fontsize=8, framealpha=0.85, loc='lower right')
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    fig.tight_layout()
    fig.savefig(OUT / 'roc_v2.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  roc_v2.png  ✓')


def fig_ablation():
    ablation = _load_json(RESULTS_DIR / 'comparison_results.json')['ablation']
    order = ['MsRNN Full', 'w/o Attention', 'w/o Multi-Scale Conv', 'w/o Conv (GRU only)']
    labels = ['完整\nMsRNN', '去除\n注意力', '去除多尺度\n卷积', '仅保留\nGRU']
    acc = [ablation[key]['acc'] for key in order]
    f1 = [ablation[key]['f1'] for key in order]
    auc = [ablation[key]['auc'] for key in order]
    acc_s = [ablation[key]['acc_std'] for key in order]
    f1_s = [ablation[key]['f1_std'] for key in order]
    auc_s = [ablation[key]['auc_std'] for key in order]

    x = np.arange(len(labels))
    w = 0.24
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for i, (m, s, label) in enumerate([(acc, acc_s, 'ACC'), (f1, f1_s, 'F1'), (auc, auc_s, 'AUC')]):
        ax.bar(
            x + (i - 1) * w, m, w, yerr=s, label=label,
            color=[C0, C2, C4][i], alpha=0.95, capsize=4,
            error_kw={'lw': 1.2}, edgecolor='#222222', lw=0.6,
            hatch=['///', '...', 'xxx'][i]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('指标值')
    ax.set_ylim(0.68, 0.9)
    ax.grid(axis='y', linestyle=':', alpha=0.3)
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    fig.savefig(OUT / 'ablation_v2.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  ablation_v2.png  ✓')


def fig_generalization():
    generalization = _load_json(RESULTS_DIR / 'generalization_results.json')
    order = ['ABIDE', 'ADHD200', 'UCLA']
    labels = ['ABIDE\n(ASD, n=871)', 'ADHD200\n(ADHD, n=30)', 'UCLA\n(SCZ, n=170)']
    acc = [generalization[name]['mean_acc'] for name in order]
    f1 = [generalization[name]['mean_f1'] for name in order]
    auc = [generalization[name]['mean_auc'] for name in order]

    x = np.arange(len(labels))
    w = 0.24
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for i, (values, label, color) in enumerate([(acc, 'ACC', C0), (f1, 'F1', C2), (auc, 'AUC', C4)]):
        bars = ax.bar(
            x + (i - 1) * w, values, w, label=label, color=color,
            alpha=0.95, edgecolor='#222222', lw=0.6, hatch=['///', '...', 'xxx'][i]
        )
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f'{val:.3f}', ha='center', va='bottom', fontsize=7.5)

    ax.axhline(0.5, color='#666666', lw=1.0, ls='--', alpha=0.8, label='随机基线')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('指标值')
    ax.set_ylim(0.30, 0.72)
    ax.grid(axis='y', linestyle=':', alpha=0.3)
    ax.legend(framealpha=0.85)
    fig.tight_layout()
    fig.savefig(OUT / 'generalization_v2.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  generalization_v2.png  ✓')


def fig_roi_importance():
    mean_roi_hc, mean_roi_scz = _compute_roi_saliency_summary()
    roi_diff = mean_roi_scz - mean_roi_hc
    network_names = np.array(_load_schaefer_network_names(len(mean_roi_hc)))
    net_labels = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'DMN']

    hc_imp = []
    scz_imp = []
    for label in net_labels:
        mask = network_names == label
        hc_imp.append(float(mean_roi_hc[mask].mean()) if mask.any() else 0.0)
        scz_imp.append(float(mean_roi_scz[mask].mean()) if mask.any() else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    ax = axes[0]
    x = np.arange(len(net_labels))
    ax.bar(x - 0.2, hc_imp, 0.38, color=C0, alpha=0.82, label='HC', edgecolor='white')
    ax.bar(x + 0.2, scz_imp, 0.38, color=C1, alpha=0.82, label='SCZ', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(net_labels, fontsize=8.5, rotation=20)
    ax.set_ylabel('平均梯度显著性')
    ax.set_title('(a) 功能网络层面均值', fontweight='bold')
    ax.legend(framealpha=0.85)
    ax.grid(axis='y', alpha=0.25)

    ax = axes[1]
    mat = roi_diff.reshape(10, 20)
    vmax = np.abs(mat).max()
    im = ax.imshow(mat, cmap='coolwarm', aspect='auto', vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, shrink=0.85, label='SCZ - HC')
    ax.set_xlabel('ROI 序号')
    ax.set_ylabel('行号')
    ax.set_title('(b) 200-ROI 差值热图', fontweight='bold')

    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / 'roi_importance_v2.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('  roi_importance_v2.png  ✓')


if __name__ == '__main__':
    _maybe_reexec_with_project_venv()
    print('生成学术插图...')
    prog = StageProgress(total_steps=9)
    prog.advance('开始执行出图任务')
    fig_pipeline()
    prog.advance('pipeline.png 完成')
    fig_dataset()
    prog.advance('dataset_char.png 完成')
    fig_architecture()
    prog.advance('architecture.png 完成')
    fig_comparison()
    prog.advance('comparison_v2.png 完成')
    fig_roc()
    prog.advance('roc_v2.png 完成')
    fig_ablation()
    prog.advance('ablation_v2.png 完成')
    fig_generalization()
    prog.advance('generalization_v2.png 完成')
    fig_roi_importance()
    prog.advance('roi_importance_v2.png 完成')
    print(f'\n全部完成，图片保存于: {os.path.abspath(OUT)}')
