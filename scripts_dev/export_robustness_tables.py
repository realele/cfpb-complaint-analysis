#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 docs/robustness.md 的 §2 表 1、§3 表 2 原样导出成 CSV（T8b）。

数据源就是报告正文的那两张 Markdown 表——本脚本不重算数字，只做格式转换，保证
"报告里看到什么、CSV 里就是什么"。数字的上游事实源仍是 `data/attack_results.json`
（见 docs/robustness.md §2 / §3 的表注）。

运行::

    python scripts_dev/export_robustness_tables.py

输出（UTF-8 with BOM，Excel 直接双击不乱码）::

    data/robustness_tables/table1_attack_categories.csv
    data/robustness_tables/table2_batch_stress.csv
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "robustness.md"
OUT_DIR = ROOT / "data" / "robustness_tables"

SECTIONS = (
    ("## 2. 表 1：", "table1_attack_categories.csv"),
    ("## 3. 表 2：", "table2_batch_stress.csv"),
)


def extract_table(lines: list[str], heading: str) -> list[list[str]]:
    """取某个章节标题之后的第一张 Markdown 表，返回去粗体的单元格矩阵。"""
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows: list[list[str]] = []
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if rows:
                break  # 表格已结束
            continue
        cells = [cell.strip().replace("**", "") for cell in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue  # 分隔行不是数据
        rows.append(cells)
    if len(rows) < 2:
        raise ValueError(f"{heading} 之后没找到 Markdown 表（只有 {len(rows)} 行）")
    return rows


def main() -> None:
    lines = DOC.read_text(encoding="utf-8").splitlines()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for heading, filename in SECTIONS:
        rows = extract_table(lines, heading)
        path = OUT_DIR / filename
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            csv.writer(handle).writerows(rows)
        print(f"{path.relative_to(ROOT)}  <- {heading.rstrip('：')}（{len(rows) - 1} 行数据）")


if __name__ == "__main__":
    main()
