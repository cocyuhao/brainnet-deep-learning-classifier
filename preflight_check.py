from __future__ import annotations

import hashlib
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
LEGACY_DIR = FIG_DIR / "_legacy_20260303"
THESIS_FILE = ROOT / "毕业论文_终稿.docx"
PROCESS_FILE = ROOT / "毕业论文_过程稿.docx"
FULL_FILE = ROOT / "毕业论文_完整版.docx"
REPORT_FILE = ROOT / "results" / "SUBMISSION_CHECK.md"
TARGET_TITLE = "基于深度学习的脑功能网络分类方法研究"

REQUIRED_FIGURES = [
    "dataset_char.png",
    "architecture.png",
    "pipeline.png",
    "comparison_v2.png",
    "roc_v2.png",
    "ablation_v2.png",
    "roi_importance_v2.png",
    "generalization_v2.png",
    "system_homepage_crop.png",
    "system_diagnose_crop.png",
    "system_demo_result.png",
]

REQUIRED_HEADINGS = [
    "摘 要",
    "ABSTRACT",
    "第1章  绪论",
    "1.1  研究背景与意义",
    "1.2  国内外研究现状",
    "1.2.1  基于传统机器学习的方法",
    "1.2.2  基于深度学习的方法",
    "1.3  本文研究内容",
    "1.4  章节安排",
    "第2章  基于fMRI的脑功能网络分类方法研究",
    "2.1  fMRI成像原理与基本特点",
    "2.2  脑功能网络表示与分类建模范式",
    "2.3  数据集与群体统计",
    "2.4  ROI时序信号提取与脑区划分",
    "2.5  数据预处理与标准化流程",
    "2.6  数据划分与实验任务设定",
    "2.7  本章小结",
    "第3章  MsRNN模型架构",
    "3.1  整体框架",
    "3.2  基于多尺度卷积的局部时序特征提取",
    "3.3  基于自注意力与逐时间步门控的特征重标定",
    "3.4  基于双向门控机制的时序动态建模",
    "3.5  基于时间注意力的序列聚合与分类",
    "3.6  本章小结",
    "第4章  实验结果与分析",
    "4.1  评估指标",
    "4.2  对比方法与实验设置",
    "4.3  与基线方法对比",
    "4.4  消融实验",
    "4.5  可解释性分析",
    "4.6  跨数据集泛化评估",
    "4.7  系统原型与交互展示",
    "4.8  本章小结",
    "第5章  结论与展望",
    "5.1  总结",
    "5.2  不足与展望",
    "参考文献",
    "致谢",
]

FORBIDDEN_MARKERS = [
    "基于空间注意力的脑区特征选择",
    "Spatial Attention Feature Importance",
    "Fig.",
    "Sim1",
    "Sim5",
    "Sim6",
    "system_demo_clean.png",
]

PERSONAL_INFO_VALUES = ["于昊", "2221380008", "邹爱笑", "讲师"]
PERSONAL_INFO_LABELS = ["学生姓名", "学    号", "导师姓名", "导师职称"]
COVER_CLASS_HINT = "人工智能"

RISK_PHRASE_LIMITS = {
    "本文": 10,
    "本研究": 8,
    "值得注意的是": 4,
    "可以看出": 4,
}

INFO_PHRASES = ["说明", "提示", "表明"]


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_docx_paragraphs(path: Path) -> list[str]:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.findall(".//w:p", ns):
        text = "".join(node.text or "" for node in para.findall(".//w:t", ns)).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def read_docx_xml(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        return zf.read("word/document.xml").decode("utf-8", errors="ignore")


def contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def count_reference_entries(paragraphs: list[str]) -> tuple[int, int, int]:
    in_refs = False
    total = 0
    chinese = 0
    english = 0
    for para in paragraphs:
        text = para.strip()
        if text == "参考文献":
            in_refs = True
            continue
        if in_refs and text == "致谢":
            break
        if in_refs and re.match(r"^\[\d+\]", text):
            total += 1
            if contains_cjk(text[4:]):
                chinese += 1
            else:
                english += 1
    return total, chinese, english


def extract_figure_captions(paragraphs: list[str]) -> list[tuple[int, int, str]]:
    captions: list[tuple[int, int, str]] = []
    for para in paragraphs:
        match = re.match(r"^图(\d+)-(\d+)\s{2}", para)
        if match:
            captions.append((int(match.group(1)), int(match.group(2)), para))
    return captions


def check_figure_sequence(captions: list[tuple[int, int, str]]) -> tuple[bool, str]:
    by_chapter: dict[int, list[int]] = {}
    for chapter, seq, _ in captions:
        by_chapter.setdefault(chapter, []).append(seq)

    problems: list[str] = []
    for chapter in sorted(by_chapter):
        nums = by_chapter[chapter]
        expected = list(range(1, len(nums) + 1))
        if nums != expected:
            problems.append(f"第{chapter}章图号实际为 {nums}，期望为 {expected}")
    return (not problems, "；".join(problems) if problems else "按章连续")


def format_status(ok: bool) -> str:
    return "[OK]" if ok else "[FAIL]"


def parse_keyword_count(text: str, label: str) -> int | None:
    pattern = rf"{re.escape(label)}\s*([^\n\r]+)"
    match = re.search(pattern, text)
    if not match:
        return None
    raw = match.group(1).strip()
    parts = [item.strip() for item in re.split(r"[；;]", raw) if item.strip()]
    return len(parts)


def analyze_toc(xml_text: str) -> tuple[bool, str]:
    match = re.search(r'TOC \\o (?:&quot;|")1-(\d+)(?:&quot;|")([^<]*)', xml_text)
    if not match:
        return False, "未检测到 TOC 字段"
    level = int(match.group(1))
    switches = match.group(2)
    if level != 3:
        return False, f"目录层级为 1-{level}"
    if "\\h" in switches:
        return False, "仍包含超链接开关 \\h"
    if "\\u" not in switches:
        return False, "缺少 \\u 开关"
    return True, "目录字段为 3 级且已关闭超链接"


def check_cover_info(text: str, paragraphs: list[str]) -> tuple[bool, str]:
    missing_labels = [label for label in PERSONAL_INFO_LABELS if label not in text]
    found_values = [value for value in PERSONAL_INFO_VALUES if value in text]
    if missing_labels:
        return False, "缺少封面字段标签: " + " / ".join(missing_labels)
    if found_values:
        return False, "仍存在个人信息值: " + " / ".join(found_values)

    class_line = next((p for p in paragraphs if p.strip().startswith("班")), "")
    if not class_line or COVER_CLASS_HINT not in class_line:
        return False, "班级信息不够明确"
    return True, "封面仅保留字段标签，班级信息明确且个人信息值已清空"


def check_cover_date(paragraphs: list[str]) -> tuple[bool, str]:
    for paragraph in paragraphs[:30]:
        match = re.search(r"(\d{4})\s*年\s*(\d+)\s*月\s*(\d+)\s*日", paragraph)
        if not match:
            continue
        year, month, day = map(int, match.groups())
        if month < 3:
            return False, f"封面日期仍为 {year}年{month}月{day}日"
        return True, f"封面日期为 {year}年{month}月{day}日"
    return False, "未检测到封面日期"


def check_file_sync(lines: list[str]) -> bool:
    ok = True
    hashes: dict[str, str] = {}
    for path in (THESIS_FILE, PROCESS_FILE, FULL_FILE):
        if not path.exists():
            lines.append(f"- [FAIL] 缺少文件: {path.name}")
            ok = False
            continue
        hashes[path.name] = file_hash(path)
        lines.append(f"- [OK] 文件存在: {path.name}")
    if len(hashes) == 3:
        synced = len(set(hashes.values())) == 1
        lines.append(f"- {format_status(synced)} 三份文档哈希一致")
        ok = ok and synced
    return ok


def check() -> tuple[bool, str]:
    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append("# 论文提交前自检报告")
    lines.append("")
    lines.append(f"- 检查时间: {now}")
    lines.append(f"- 工作目录: {ROOT}")
    lines.append("")

    all_ok = True

    lines.append("## 1) 文档产物与同步")
    all_ok = check_file_sync(lines) and all_ok
    lines.append("")

    lines.append("## 2) 图表资产")
    for name in REQUIRED_FIGURES:
        path = FIG_DIR / name
        if path.exists():
            st = path.stat()
            lines.append(f"- [OK] {name} | {st.st_size} bytes | {fmt_time(st.st_mtime)}")
        else:
            lines.append(f"- [FAIL] 缺失 {name}")
            all_ok = False
    lines.append("")

    paragraphs: list[str] = []
    text = ""
    xml_text = ""
    if THESIS_FILE.exists():
        try:
            paragraphs = read_docx_paragraphs(THESIS_FILE)
            text = "\n".join(paragraphs)
            xml_text = read_docx_xml(THESIS_FILE)
        except Exception as exc:
            lines.append("## 3) 正文解析")
            lines.append(f"- [FAIL] 无法解析终稿正文: {exc}")
            lines.append("")
            all_ok = False

    if paragraphs:
        lines.append("## 3) 正文结构与规范")

        title_ok = TARGET_TITLE in text
        lines.append(f"- {format_status(title_ok)} 标题检查: {TARGET_TITLE}")
        all_ok = all_ok and title_ok

        cover_ok, cover_msg = check_cover_info(text, paragraphs)
        lines.append(f"- {format_status(cover_ok)} 封面个人信息: {cover_msg}")
        all_ok = all_ok and cover_ok

        cover_date_ok, cover_date_msg = check_cover_date(paragraphs)
        lines.append(f"- {format_status(cover_date_ok)} 封面日期: {cover_date_msg}")
        all_ok = all_ok and cover_date_ok

        missing_headings = [heading for heading in REQUIRED_HEADINGS if heading not in paragraphs]
        headings_ok = not missing_headings
        lines.append(
            f"- {format_status(headings_ok)} 必需标题完整性: "
            f"{'全部存在' if headings_ok else '缺少 ' + ' / '.join(missing_headings)}"
        )
        all_ok = all_ok and headings_ok

        kw_cn = parse_keyword_count(text, "关键词：")
        kw_en = parse_keyword_count(text, "Key Words:")
        kw_ok = kw_cn is not None and kw_en is not None and kw_cn <= 5 and kw_en <= 5
        lines.append(
            f"- {format_status(kw_ok)} 关键词数量: 中文={kw_cn if kw_cn is not None else '未找到'}，"
            f"英文={kw_en if kw_en is not None else '未找到'}"
        )
        all_ok = all_ok and kw_ok

        toc_ok, toc_msg = analyze_toc(xml_text)
        lines.append(f"- {format_status(toc_ok)} 自动目录字段: {toc_msg}")
        all_ok = all_ok and toc_ok

        ref_total, ref_cn, ref_en = count_reference_entries(paragraphs)
        ref_ok = ref_total >= 15 and ref_cn >= 2
        lines.append(f"- {format_status(ref_ok)} 参考文献数量: 共 {ref_total} 条，其中中文 {ref_cn} 条、英文 {ref_en} 条")
        all_ok = all_ok and ref_ok

        figure_captions = extract_figure_captions(paragraphs)
        figure_ok, figure_msg = check_figure_sequence(figure_captions)
        lines.append(f"- {format_status(figure_ok)} 图号顺序检查: {figure_msg}")
        all_ok = all_ok and figure_ok

        found_forbidden = [marker for marker in FORBIDDEN_MARKERS if marker in text]
        forbidden_ok = not found_forbidden
        lines.append(
            f"- {format_status(forbidden_ok)} 旧术语/旧残留: "
            f"{'未发现' if forbidden_ok else ' / '.join(found_forbidden)}"
        )
        all_ok = all_ok and forbidden_ok

        quote_count = text.count("“") + text.count("”") + text.count('"')
        quote_ok = quote_count == 0
        lines.append(f"- {format_status(quote_ok)} 双引号残留: {quote_count} 处")
        all_ok = all_ok and quote_ok

        lines.append("")
        lines.append("## 4) 文字风格预检")
        lines.append("- 说明: 以下结果用于压降模板化表述风险，不替代学校正式查重。")
        for phrase, limit in RISK_PHRASE_LIMITS.items():
            count = text.count(phrase)
            ok = count <= limit
            status = "[OK]" if ok else "[WARN]"
            lines.append(f"- {status} 高频表达“{phrase}”: {count} 次（建议 ≤ {limit} 次）")
        for phrase in INFO_PHRASES:
            count = text.count(phrase)
            lines.append(f"- [INFO] 常见分析词“{phrase}”: {count} 次")
        lines.append("")

    lines.append("## 5) 当前 figures 目录")
    current_pngs = sorted(x.name for x in FIG_DIR.glob("*.png"))
    lines.append(f"- 共 {len(current_pngs)} 张: {', '.join(current_pngs) if current_pngs else '无'}")
    lines.append("")

    lines.append("## 6) 旧图归档")
    if LEGACY_DIR.exists():
        legacy_pngs = sorted(x.name for x in LEGACY_DIR.glob("*.png"))
        lines.append(f"- 归档目录存在: {LEGACY_DIR.name}")
        lines.append(f"- 归档图片数: {len(legacy_pngs)}")
    else:
        lines.append("- [WARN] 未发现旧图归档目录")

    report = "\n".join(lines) + "\n"
    REPORT_FILE.write_text(report, encoding="utf-8")
    return all_ok, report


if __name__ == "__main__":
    ok, report = check()
    print(report)
    raise SystemExit(0 if ok else 1)
