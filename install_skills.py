#!/usr/bin/env python3
"""
批量安装 zephyrwang6/myskill 中的所有 skill 到 ~/.claude/skills
然后执行正式截图
"""
import shutil
import sys
from pathlib import Path

SKILLS_DIR = Path.home() / ".claude" / "skills"
SOURCE_DIR = Path("C:/Users/Yy199/Desktop/未命名/clones/myskill-src/myskill-main")

def install_skills():
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    skills = [d for d in SOURCE_DIR.iterdir()
              if d.is_dir() and (d / "SKILL.md").exists() and not d.name.startswith(".")]
    print(f"Found {len(skills)} skills in source")
    installed, skipped = 0, 0
    for skill_dir in sorted(skills):
        dest = SKILLS_DIR / skill_dir.name
        if dest.exists():
            skipped += 1
            continue
        shutil.copytree(str(skill_dir), str(dest))
        print(f"  [+] {skill_dir.name}")
        installed += 1
    print(f"\nDone: {installed} installed, {skipped} already existed")
    print(f"Skills dir: {SKILLS_DIR}")

if __name__ == "__main__":
    install_skills()
