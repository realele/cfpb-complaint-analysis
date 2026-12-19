#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T12 图 24：三场景端到端演示结果对照。只读 demo/results.json，不产生新数字。

图 24 ``figures/fig24_scenarios.png`` 回答一个具体问题：
**三个演示场景的真实结果如何对照——高置信 vs 低置信的概率分布，以及每条通路的最终裁决？**

- 左：场景 1（正常成功，ok）与场景 2（困难但有效，warning）的三类概率条形对照，
  标出 τ=0.55 与 max_p；直观看到"降档"就是最大概率落到 τ 之下。
- 右：五个演示分支（S1 / S2 / S3a-CLI / S3a-API / S3b 坏编码 + 恢复）的路径、预期、实际与结论，
  用颜色区分成功 / 降档 / 拒绝 / 输入错误 / 恢复。

运行::

    C:/Users/ASUS/anaconda3/python.exe scripts_dev/make_demo_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "demo" / "results.json"
FIG = ROOT / "figures" / "fig24_scenarios.png"

C_TEAL = "#2e7d6e"
C_BLUE = "#2e6e8e"
C_AMBER = "#b5894a"
C_RED = "#b00020"
C_GREY = "#5b6b73"
C_LIGHT = "#9aa5ab"
CLASS_ORDER = ["Closed with explanation", "Closed with non-monetary relief",
               "Closed with monetary relief"]
CLASS_CN = ["解释结案", "非货币救济结案", "货币救济结案"]


def main() -> int:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    sc = data["scenarios"]
    s1 = sc["s1"]
    s2 = sc["s2"]

    fig = plt.figure(figsize=(13.6, 6.2), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.28], wspace=0.28)

    # ---- 左：概率条形对照 ------------------------------------------------ #
    ax = fig.add_subplot(gs[0, 0])
    p1 = [s1["probabilities"][c] for c in CLASS_ORDER]
    p2 = [s2["probabilities"][c] for c in CLASS_ORDER]
    x = np.arange(len(CLASS_ORDER))
    w = 0.36
    max1 = s1["confidence"]["max_probability"]
    max2 = s2["confidence"]["max_probability"]
    b1 = ax.bar(x - w / 2, p1, w,
                label=f"场景1 ok：max_p={max1:.3f} ≥ τ（tier=high）",
                color=C_TEAL, alpha=0.88, zorder=3)
    b2 = ax.bar(x + w / 2, p2, w,
                label=f"场景2 warning：max_p={max2:.3f} < τ（tier=low）",
                color=C_AMBER, alpha=0.88, zorder=3)
    tau = s1["confidence"]["tau"]
    ax.axhline(tau, color=C_RED, linestyle="--", linewidth=1.6, zorder=4,
               label=f"τ={tau:g}（低置信度阈值）")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.9, color="#1f2a2e")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{cn}\n({en.split('Closed with ')[-1]})"
                        for cn, en in zip(CLASS_CN, CLASS_ORDER)], fontsize=8.0)
    ax.set_ylabel("类别概率")
    ax.set_ylim(0, 1.22)
    ax.set_title("场景 1 vs 场景 2：三类概率分布与降档阈值", fontsize=10.5)
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)
    ax.spines[["top", "right"]].set_visible(False)

    # ---- 右：五分支裁决矩阵 ---------------------------------------------- #
    ax2 = fig.add_subplot(gs[0, 1])
    # 列宽重排：场景列较长（"S1 正常成功" 6 字），若 通路 列紧跟其后会把 CLI/API 的首字母压住，
    # 表现为 "正常成功LI" / "困难有效PI" 的缺字形。放宽 xlim 并拉开各列锚点，逐列留足间距。
    ax2.set_xlim(0, 3.6)
    ax2.set_ylim(0, 5.7)
    ax2.axis("off")
    ax2.set_title("三场景 × 通路：预期 vs 实际（全部 PASS）", fontsize=10.5)

    rows = [
        ("S1 正常成功", "CLI", "ok / exit 0", f"{s1['status']} / exit {s1['exit_code']}", "ok（高置信）", C_TEAL),
        ("S2 困难有效", "API", "warning / 200", f"{s2['status']} / {s2['http_code']}", "warning（降档+披露）", C_AMBER),
        ("S3a 畸形输入", "CLI", "rejected / 1", f"{sc['s3a_cli']['status']} / exit {sc['s3a_cli']['exit_code']}", "rejected", C_RED),
        ("S3a 畸形输入", "API", "rejected / 422", f"{sc['s3a_api']['status']} / {sc['s3a_api']['http_code']}", "rejected", C_RED),
        ("S3b 坏编码", "CLI batch", "exit 3 / 输出保留",
         f"exit {sc['s3b_bad']['exit_code']} / 保留={sc['s3b_bad']['output_unchanged']}", "输入错误", C_GREY),
        ("S3b 恢复", "CLI batch", "exit 0 / 无 rejected",
         f"exit {sc['s3b_recovered']['exit_code']} / rejected=0", "恢复成功", C_BLUE),
    ]
    # 列头（锚点右移、列间距加大；场景 0.12 / 通路 0.90 / 预期 1.55 / 实际 2.35 / 结论 3.05）
    for cx, label in zip([0.12, 0.90, 1.55, 2.35, 3.05], ["场景", "通路", "预期", "实际", "结论"]):
        ax2.text(cx, 5.42, label, fontsize=8.6, color=C_GREY, fontweight="bold", va="center")
    ax2.axhline(5.22, color=C_LIGHT, linewidth=0.8)
    for idx, (scene, path, exp, act, concl, color) in enumerate(rows):
        y = 4.86 - idx * 0.82
        ax2.add_patch(FancyBboxPatch((0.02, y - 0.30), 3.56, 0.66,
                                     boxstyle="round,pad=0.02,rounding_size=0.05",
                                     facecolor="#fbfcfc", edgecolor=C_LIGHT, linewidth=0.6))
        ax2.add_patch(FancyBboxPatch((0.02, y - 0.30), 0.05, 0.66,
                                     boxstyle="round,pad=0.0",
                                     facecolor=color, edgecolor=color, linewidth=0.0))
        ax2.text(0.12, y, scene, fontsize=8.5, color="#1f2a2e", va="center")
        ax2.text(0.90, y, path, fontsize=8.2, color=C_GREY, va="center")
        ax2.text(1.55, y, exp, fontsize=8.0, color=C_GREY, va="center")
        ax2.text(2.35, y, act, fontsize=8.0, color="#1f2a2e", va="center")
        ax2.text(3.05, y, concl, fontsize=8.4, color=color, fontweight="bold", va="center")
    ax2.text(0.02, 0.10,
             f"数据来源：demo/results.json（由 demo/run_all.py 真实运行产生）\n"
             f"断言：{data['summary']['passed']}/{data['summary']['total_checks']} PASS；"
             f"日志：demo/logs/*.txt；重现：C:/Users/ASUS/anaconda3/python.exe demo/run_all.py",
             fontsize=7.6, color=C_GREY, va="bottom")

    fig.suptitle("图 24  三场景端到端演示结果对照（CLI + API 真实运行，非回放）",
                 fontsize=12.5, y=0.99)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {FIG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
