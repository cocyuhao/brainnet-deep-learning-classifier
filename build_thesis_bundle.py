"""
一键构建论文主产物：
1) 生成图表（code/generate_figures_v2.py）
2) 生成正文（code/write_thesis_v2.py）
3) Word 后处理（code/update_word_fields.ps1）
4) 提交前自检（code/preflight_check.py）

运行：
  python code/build_thesis_bundle.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PY = Path(sys.executable).resolve()
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
MAIN_DOC = ROOT / "毕业论文_终稿.docx"
PROCESS_DOC = ROOT / "毕业论文_过程稿.docx"
FULL_DOC = ROOT / "毕业论文_完整版.docx"


def stage_bar(current: int, total: int, message: str, width: int = 30) -> None:
    total = max(1, total)
    current = max(0, min(current, total))
    ratio = current / total
    filled = int(width * ratio)
    bar = "█" * filled + "·" * (width - filled)
    pct = int(ratio * 100)
    print(f"[{bar}] {pct:>3}% ({current}/{total}) {message}", flush=True)


def run_step(step_no: int, total_steps: int, title: str, cmd: list[str]) -> None:
    stage_bar(step_no - 1, total_steps, f"准备执行：{title}")
    print(f"\n[{step_no}/{total_steps}] {title}")
    print(f"命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        stage_bar(step_no, total_steps, f"失败：{title}")
        raise SystemExit(result.returncode)
    stage_bar(step_no, total_steps, f"完成：{title}")


def resolve_python() -> str:
    if VENV_PY.exists():
        return str(VENV_PY)
    return str(DEFAULT_PY)


def sync_outputs() -> None:
    shutil.copy2(MAIN_DOC, PROCESS_DOC)
    shutil.copy2(MAIN_DOC, FULL_DOC)


def main() -> None:
    total_steps = 4
    start = datetime.now()
    py = resolve_python()
    print(f"构建开始: {start.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python解释器: {py}")

    run_step(
        1,
        total_steps,
        "生成论文图表",
        [py, str(ROOT / "code" / "generate_figures_v2.py")],
    )

    run_step(
        2,
        total_steps,
        "生成论文正文",
        [py, str(ROOT / "code" / "write_thesis_v2.py")],
    )

    run_step(
        3,
        total_steps,
        "更新目录、页码与 Word 样式",
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "code" / "update_word_fields.ps1"),
            str(MAIN_DOC),
        ],
    )

    sync_outputs()

    run_step(
        4,
        total_steps,
        "执行提交前自检",
        [py, str(ROOT / "code" / "preflight_check.py")],
    )

    sync_outputs()

    end = datetime.now()
    elapsed = end - start
    print("\n构建完成")
    print(f"结束时间: {end.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {elapsed}")
    print(f"图表目录: {ROOT / 'results' / 'figures'}")
    print(f"主产物: {MAIN_DOC}")
    print(f"同步副本: {PROCESS_DOC}")
    print(f"同步副本: {FULL_DOC}")
    print(f"自检报告: {ROOT / 'results' / 'SUBMISSION_CHECK.md'}")


if __name__ == "__main__":
    main()
