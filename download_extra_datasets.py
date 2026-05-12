"""
额外数据集下载与 ROI 时间序列提取
─────────────────────────────────────────────────────────
数据集 1: ABIDE     (自闭症 vs HC, ~1100 人)
           nilearn fetch_abide_pcp → ROI CC200 直接可用
数据集 2: ADHD-200  (多动症 vs HC, 40人 nilearn样本)
           fetch_adhd → NIfTI → Schaefer200 masker 提取
数据集 3: UCLA ds000030 (SCZ/双相/ADHD vs HC, ~272人)
           fetch_ds000030_urls → 下载 NIfTI → masker 提取

输出目录:
  data/ABIDE/roi_timeseries/X.npy  y.npy
  data/ADHD200/roi_timeseries/X.npy  y.npy
  data/UCLA/roi_timeseries/X.npy  y.npy

运行方式:
  python code/download_extra_datasets.py [--dataset abide|adhd|ucla|all]
  python code/download_extra_datasets.py --dataset abide
"""

import sys, os, argparse, warnings, ssl
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

# 绕过 SSL 验证（国内网络环境）
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

import numpy as np
from tqdm import tqdm

# ─── 解析参数 ──────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="all",
                    choices=["abide", "adhd", "ucla", "all"],
                    help="选择要下载的数据集")
parser.add_argument("--n_abide",  type=int, default=None,
                    help="ABIDE 最大被试数（None=全部, ~1100人）")
parser.add_argument("--n_adhd",   type=int, default=40,
                    help="ADHD-200 被试数（nilearn样本最多40人）")
args = parser.parse_args()

DATA_ROOT  = Path("data")
ATLAS_DIR  = DATA_ROOT / "atlas"
T_TARGET   = 150        # 统一截断到 150 帧
ATLAS_DIR.mkdir(parents=True, exist_ok=True)

# ─── 加载 Schaefer 200 图谱（共用） ───────────────────────────
print("=" * 60)
print("加载 Schaefer 200 ROI 图谱（用于 ADHD/UCLA）...")
from nilearn import datasets as nl_datasets
from nilearn.maskers import NiftiLabelsMasker

atlas = nl_datasets.fetch_atlas_schaefer_2018(
    n_rois=200, yeo_networks=7, resolution_mm=2,
    data_dir=str(ATLAS_DIR),
)
atlas_img    = atlas.maps
atlas_labels = atlas.labels
print(f"  Schaefer 200 图谱加载成功，{len(atlas_labels)} 个 ROI")

masker_schaefer = NiftiLabelsMasker(
    labels_img=atlas_img,
    standardize=True, detrend=True,
    low_pass=0.1, high_pass=0.01, t_r=2.0,
    memory_level=0, verbose=0,
)
masker_schaefer.fit()


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════
def align_timeseries(ts_list, t_target=T_TARGET):
    """统一时间步到 t_target（截断或补零）"""
    out = []
    for ts in ts_list:
        T = ts.shape[0]
        if T >= t_target:
            out.append(ts[:t_target])
        else:
            pad = np.zeros((t_target - T, ts.shape[1]), dtype=np.float32)
            out.append(np.vstack([ts, pad]))
    return out


def save_dataset(X, y, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X.astype(np.float32))
    np.save(out_dir / "y.npy", y.astype(np.int64))
    print(f"\n[OK] {name} 已保存 → {out_dir}")
    print(f"     X={X.shape}  HC={int((y==0).sum())}  Patient={int((y==1).sum())}")


# ══════════════════════════════════════════════════════════════
# 数据集 1: ABIDE
# ══════════════════════════════════════════════════════════════
def download_abide(n_subjects=None):
    """
    使用 nilearn fetch_abide_pcp 下载 ABIDE I 数据集。
    - pipeline=cpac, band_pass_filtering=True
    - derivatives=['rois_cc200'] → 200 ROI 时间序列 .1D 文件（已提取！）
    - 标签: DX_GROUP 1=Autism, 2=Control → 转为 1=ASD, 0=HC
    """
    print("\n" + "=" * 60)
    print("数据集 1: ABIDE I  (自闭症 vs 健康对照)")
    print("=" * 60)

    out_dir = DATA_ROOT / "ABIDE" / "roi_timeseries"
    if (out_dir / "X.npy").exists():
        print("  [跳过] ABIDE X.npy 已存在，如需重新下载请删除该文件")
        return

    print("  下载中（首次约 2-5 GB，请耐心等待）...")

    # 增大 nilearn 内部超时，减少因网络波动导致的中断
    import nilearn.datasets._utils as _nlu
    _orig_timeout = getattr(_nlu, '_DOWNLOAD_TIMEOUT', None)
    try:
        _nlu._DOWNLOAD_TIMEOUT = 120   # 120s 超时
    except Exception:
        pass

    max_retry = 5
    abide = None
    for attempt in range(1, max_retry + 1):
        try:
            abide = nl_datasets.fetch_abide_pcp(
                data_dir     = str(DATA_ROOT),
                n_subjects   = n_subjects,
                pipeline     = "cpac",
                band_pass_filtering = True,
                global_signal_regression = False,
                derivatives  = ["rois_cc200"],
                quality_checked = True,
                verbose      = 0,
            )
            break
        except Exception as e:
            print(f"  [!] 第 {attempt}/{max_retry} 次下载失败: {type(e).__name__}: {e}")
            if attempt < max_retry:
                import time as _t
                wait = 10 * attempt
                print(f"  {wait}s 后自动重试...")
                _t.sleep(wait)
            else:
                raise

    if abide is None:
        print("  [!] ABIDE 下载失败，跳过")
        return

    print(f"  下载完成，共 {len(abide.rois_cc200)} 个被试")
    print("  提取时间序列...")

    X_list, y_list = [], []
    # phenotypic 新版为 DataFrame，需按行迭代；转为 dict 列表兼容新旧版本
    pheno_rows = (abide.phenotypic.to_dict('records')
                  if hasattr(abide.phenotypic, 'to_dict')
                  else list(abide.phenotypic))
    pbar = tqdm(zip(abide.rois_cc200, pheno_rows),
                total=len(abide.rois_cc200),
                desc="  ABIDE ROI序列", unit="subj", ncols=80)

    for roi_data, pheno in pbar:
        try:
            # 新版 nilearn 直接返回 ndarray (T, 200)；旧版返回文件路径字符串
            if isinstance(roi_data, np.ndarray):
                ts = roi_data.astype(np.float32)
            else:
                ts = np.loadtxt(roi_data).astype(np.float32)

            if ts.ndim != 2 or ts.shape[1] != 200:
                continue
            label = 1 if int(pheno["DX_GROUP"]) == 1 else 0   # 1=ASD, 0=HC
            X_list.append(ts)
            y_list.append(label)
            pbar.set_postfix(ASD=sum(l==1 for l in y_list),
                             HC=sum(l==0 for l in y_list))
        except Exception as e:
            name = roi_data if isinstance(roi_data, str) else f"subj_{len(X_list)}"
            pbar.write(f"  [!] 跳过 {name}: {e}")

    if not X_list:
        print("  [!] ABIDE: 未收集到任何有效被试，跳过保存")
        return
    X_aligned = align_timeseries(X_list)
    X = np.stack(X_aligned, axis=0)
    y = np.array(y_list, dtype=np.int64)
    save_dataset(X, y, out_dir, "ABIDE")


# ══════════════════════════════════════════════════════════════
# 数据集 2: ADHD-200
# ══════════════════════════════════════════════════════════════
def download_adhd(n_subjects=40):
    """
    使用 nilearn fetch_adhd 下载 ADHD-200 样本（最多 40 人）。
    - 原始 4D NIfTI → Schaefer200 masker 提取 ROI 时间序列
    - 标签: adhd=1, control=0
    注意：nilearn 仅提供 40 人样本；完整数据集需 NITRC 账号。
    """
    print("\n" + "=" * 60)
    print(f"数据集 2: ADHD-200 样本 ({n_subjects} 人)")
    print("=" * 60)

    out_dir = DATA_ROOT / "ADHD200" / "roi_timeseries"
    if (out_dir / "X.npy").exists():
        print("  [跳过] ADHD200 X.npy 已存在")
        return

    print("  下载中（约 400 MB）...")
    adhd = nl_datasets.fetch_adhd(
        n_subjects = n_subjects,
        data_dir   = str(DATA_ROOT),
    )
    print(f"  下载完成，共 {len(adhd.func)} 个被试")
    print("  使用 Schaefer200 掩模提取 ROI 时间序列...")

    X_list, y_list = [], []
    # phenotypic 新版为 DataFrame，需按行迭代
    pheno_rows = (adhd.phenotypic.to_dict('records')
                  if hasattr(adhd.phenotypic, 'to_dict')
                  else list(adhd.phenotypic))
    pbar = tqdm(zip(adhd.func, pheno_rows),
                total=len(adhd.func),
                desc="  ADHD ROI序列", unit="subj", ncols=80)

    for func_file, pheno in pbar:
        try:
            ts = masker_schaefer.transform(func_file)   # (T, 200)
            label = 1 if int(pheno["adhd"]) == 1 else 0
            X_list.append(ts.astype(np.float32))
            y_list.append(label)
            pbar.set_postfix(ADHD=sum(l==1 for l in y_list),
                             HC=sum(l==0 for l in y_list))
        except Exception as e:
            pbar.write(f"  [!] 跳过 {Path(func_file).name}: {e}")

    if not X_list:
        print("  [!] 未提取到有效数据，跳过保存")
        return

    X_aligned = align_timeseries(X_list)
    X = np.stack(X_aligned, axis=0)
    y = np.array(y_list, dtype=np.int64)
    save_dataset(X, y, out_dir, "ADHD-200")


# ══════════════════════════════════════════════════════════════
# 数据集 3: UCLA Consortium ds000030
# ══════════════════════════════════════════════════════════════
def download_ucla():
    """
    UCLA Consortium (ds000030): SCZ + 双相 + ADHD vs HC (~272人)
    使用 nilearn fetch_ds000030_urls 获取下载链接，
    再逐个下载 + Schaefer200 masker 提取。
    仅做 Control vs SCZ 二分类 (稳健对比)。
    """
    print("\n" + "=" * 60)
    print("数据集 3: UCLA ds000030 (精神分裂症 vs HC)")
    print("=" * 60)

    out_dir = DATA_ROOT / "UCLA" / "roi_timeseries"
    if (out_dir / "X.npy").exists():
        print("  [跳过] UCLA X.npy 已存在")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    print("  获取文件列表...")
    import requests, io, csv, gzip
    import urllib.request

    # nilearn 提供 ds000030 数据 URL 列表；新版返回 (urls_path, urls) 元组
    _urls_result = nl_datasets.fetch_ds000030_urls(data_dir=str(DATA_ROOT))
    urls = _urls_result[1] if isinstance(_urls_result, tuple) else _urls_result
    print(f"  共 {len(urls)} 个文件链接")

    # 过滤出 REST fMRI（fmriprep 预处理 MNI 空间）和表型文件
    rest_urls = [u for u in urls
                 if "task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz" in u]
    pheno_urls = [u for u in urls if "participants.tsv" in u]
    print(f"  resting-state fMRI: {len(rest_urls)} 个")
    print(f"  表型文件: {len(pheno_urls)} 个")

    if not rest_urls:
        print("  [!] 未找到 resting-state 文件 URL，请检查 nilearn 版本")
        return

    # 下载表型文件
    print("  下载表型数据...")
    pheno_url = pheno_urls[0] if pheno_urls else None
    labels_dict = {}   # sub-xxx -> label (0=HC, 1=SCZ)

    if pheno_url:
        try:
            resp = requests.get(pheno_url, timeout=60, verify=False)
            reader = csv.DictReader(io.StringIO(resp.text), delimiter="\t")
            for row in reader:
                sid  = row.get("participant_id", "").strip()
                diag = row.get("diagnosis", "").strip().upper()
                if diag == "CONTROL":
                    labels_dict[sid] = 0
                elif diag == "SCHZ":
                    labels_dict[sid] = 1
                # 双相/ADHD 暂时跳过，只做二分类
            print(f"  表型读取: HC={sum(v==0 for v in labels_dict.values())}  "
                  f"SCZ={sum(v==1 for v in labels_dict.values())}")
        except Exception as e:
            print(f"  [!] 表型下载失败: {e}")
    else:
        print("  [!] 未找到表型文件 URL")

    # 逐个下载并提取 ROI 时间序列
    X_list, y_list, ids_list = [], [], []
    tmp_dir = DATA_ROOT / "UCLA" / "tmp_nii"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 预先筛选有标签的被试，过滤无关url
    valid_urls = []
    for u in rest_urls:
        parts = u.split("/")
        sid = next((p for p in parts if p.startswith("sub-")), None)
        if sid and sid in labels_dict:
            valid_urls.append((sid, u))
    print(f"  有标签的 resting-state 被试: {len(valid_urls)} 人")

    subj_bar = tqdm(valid_urls, desc="  UCLA 被试", unit="subj",
                    ncols=90, leave=True)
    for sub_id, url in subj_bar:
        label    = labels_dict[sub_id]
        nii_path = tmp_dir / f"{sub_id}_rest_bold.nii.gz"

        # 若未下载则下载（带字节进度+速度）
        if not nii_path.exists():
            try:
                resp  = requests.get(url, timeout=180, verify=False, stream=True)
                total = int(resp.headers.get("Content-Length", 0))
                with open(nii_path, "wb") as f, \
                     tqdm(total=total, unit="B", unit_scale=True,
                          unit_divisor=1024, desc=f"    {sub_id}",
                          ncols=90, leave=False) as dl_bar:
                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                        f.write(chunk)
                        dl_bar.update(len(chunk))
            except Exception as e:
                subj_bar.write(f"  [!] 下载失败 {sub_id}: {e}")
                if nii_path.exists():
                    nii_path.unlink()   # 清理不完整文件
                continue

        # 提取 ROI 时间序列
        try:
            ts = masker_schaefer.transform(str(nii_path))   # (T, 200)
            X_list.append(ts.astype(np.float32))
            y_list.append(label)
            ids_list.append(sub_id)
            subj_bar.set_postfix(SCZ=sum(l==1 for l in y_list),
                                 HC=sum(l==0 for l in y_list))
        except Exception as e:
            subj_bar.write(f"  [!] 提取失败 {sub_id}: {e}")
        finally:
            # 立即删除临时文件，避免磁盘占满
            if nii_path.exists():
                nii_path.unlink()

    if not X_list:
        print("  [!] 未提取到有效数据")
        return

    # 清理临时文件（可选，节省空间）
    print("  清理临时 NIfTI 文件...")
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    X_aligned = align_timeseries(X_list)
    X = np.stack(X_aligned, axis=0)
    y = np.array(y_list, dtype=np.int64)
    save_dataset(X, y, out_dir, "UCLA ds000030")


# ══════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import time

    tasks = []
    if args.dataset in ("abide", "all"):   tasks.append(("ABIDE",   lambda: download_abide(n_subjects=args.n_abide)))
    if args.dataset in ("adhd",  "all"):   tasks.append(("ADHD-200",lambda: download_adhd(n_subjects=args.n_adhd)))
    if args.dataset in ("ucla",  "all"):   tasks.append(("UCLA",    download_ucla))

    t_total = time.time()
    outer = tqdm(tasks, desc="[总进度] 数据集", unit="dataset",
                 ncols=90, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    for ds_name, fn in outer:
        outer.set_description(f"[总进度] {ds_name}")
        t0 = time.time()
        fn()
        elapsed = (time.time() - t0) / 60
        outer.write(f"  [{ds_name}] 完成，耗时 {elapsed:.1f} 分钟")

    print("\n" + "=" * 60)
    print(f"全部完成！总耗时 {(time.time()-t_total)/60:.1f} 分钟")
    print("各数据集保存位置：")
    for ds, subdir in [("ABIDE",  "data/ABIDE/roi_timeseries"),
                       ("ADHD200","data/ADHD200/roi_timeseries"),
                       ("UCLA",   "data/UCLA/roi_timeseries")]:
        x = Path(subdir) / "X.npy"
        status = f"X={np.load(x).shape}" if x.exists() else "未下载"
        print(f"  {ds:<10}: {subdir}  [{status}]")
