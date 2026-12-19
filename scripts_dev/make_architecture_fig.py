#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T13 图 25：系统架构图（三层 + 唯一预测路径）。代码生成，不手画、不截图。

事实源：docs/architecture.md（= 决策日志 #28「CLI 为主接口 + API 薄封装，两层共用服务层」的落地）。

图 25 ``figures/fig25_architecture.png`` 回答：**两条 Provider 通路在哪里分叉、在哪里合并、
最终从哪里读模型？** 接口层 CLI/API 分叉 → 服务层四步流水线（唯一预测路径）→ 产物层 joblib+卡片。

运行::

    C:/Users/ASUS/anaconda3/python.exe scripts_dev/make_architecture_fig.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig25_architecture.png"

C_TEAL = "#2e7d6e"
C_BLUE = "#2e6e8e"
C_AMBER = "#b5894a"
C_RED = "#b00020"
C_GREY = "#5b6b73"
C_LIGHT = "#9aa5ab"
C_INK = "#1f2a2e"

LAYER_BG = {0: "#eef5f3", 1: "#eef3f6", 2: "#f6f2ea"}
LAYER_EDGE = {0: C_TEAL, 1: C_BLUE, 2: C_AMBER}


def box(ax, x, y, w, h, title, lines, fc, ec, *, fs_title=10.0, fs_body=8.0,
        title_offset=0.30, line_h=0.195):
    """画一个带标题+多行正文的框。标题在框上部，正文从标题下方依次排列。"""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.012,rounding_size=0.06",
                                facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=3))
    ax.text(x + w / 2, y + h - title_offset, title, ha="center", va="center",
            fontsize=fs_title, color=ec, fontweight="bold", zorder=4)
    start = y + h - title_offset - 0.28
    for i, line in enumerate(lines):
        ax.text(x + w / 2, start - i * line_h, line, ha="center", va="top",
                fontsize=fs_body, color=C_INK, zorder=4, linespacing=1.05)


def arrow(ax, x1, y1, x2, y2, color, *, label=None, lx=0, ly=0, rad=0.0, lw=1.5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=color, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center",
                fontsize=7.6, color=color, zorder=5,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none"})


def main() -> int:
    fig, ax = plt.subplots(figsize=(13.6, 9.4), dpi=150)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 9.4)
    ax.axis("off")

    # ---- 标题 ----------------------------------------------------------- #
    ax.text(6.8, 9.02, "阶段四系统架构：三层 + 唯一预测路径",
            ha="center", va="center", fontsize=15.0, color=C_INK, fontweight="bold")
    ax.text(6.8, 8.68, "决策 #28：CLI 为主接口 + HTTP API 薄封装，两层共用服务层（事实源 docs/architecture.md）",
            ha="center", va="center", fontsize=9.0, color=C_GREY)

    # ================= 接口层（分叉的两条通路） ============================= #
    ax.add_patch(FancyBboxPatch((0.35, 6.85), 12.9, 1.55,
                                boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=LAYER_BG[0], edgecolor=LAYER_EDGE[0],
                                linewidth=1.4, zorder=1))
    ax.text(0.60, 8.17, "接口层（Provider，薄封装）", fontsize=10.8, color=C_TEAL, fontweight="bold", zorder=4)
    box(ax, 0.75, 7.00, 5.7, 0.92,
        "CLI   src/cli.py",
        ["predict / batch / version · 退出码 0/1/2/3 · 无业务规则"],
        "#ffffff", C_TEAL, fs_title=9.8, fs_body=8.0, title_offset=0.26, line_h=0.18)
    box(ax, 6.85, 7.00, 5.7, 0.92,
        "API   src/api.py",
        ["POST /predict · GET /health,/version · status→HTTP 200/422 · 响应原样透传"],
        "#ffffff", C_TEAL, fs_title=9.8, fs_body=7.8, title_offset=0.26, line_h=0.18)
    ax.text(12.98, 8.17, "输入：5 个原始特征（Product / Issue / Company / State / Submitted via）",
            ha="right", va="center", fontsize=8.0, color=C_GREY, zorder=4)

    # ================= 服务层（核心，唯一预测路径） ========================= #
    ax.add_patch(FancyBboxPatch((0.35, 4.05), 12.9, 2.55,
                                boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=LAYER_BG[1], edgecolor=LAYER_EDGE[1],
                                linewidth=1.6, zorder=1))
    ax.text(0.60, 6.38, "服务层  PredictionService.predict   —— 唯一预测路径",
            fontsize=10.8, color=C_BLUE, fontweight="bold", zorder=4)
    ax.text(12.98, 6.38, "合并：两条通路调用同一个 predict",
            ha="right", va="center", fontsize=8.2, color=C_TEAL, fontweight="bold", zorder=4)
    steps = [
        (0.75, "① 校验", ["5 字段齐全 / 类型", "空串 / 长度≤200", "State 形态校验"]),
        (4.00, "② 预处理", ["单条清洗", "Product 归并→cleaning", "State/Via 填 Unknown", "unseen_value 标记"]),
        (7.25, "③ 推理", ["encoder.transform", "MultinomialNB", "三类概率 + argmax"]),
        (10.50, "④ 输出策略", ["status 三档(τ=0.55)", "13 键恒定形状", "monetary 披露 /", "needs_review"]),
    ]
    for x, title, lines in steps:
        box(ax, x, 4.30, 2.85, 1.82, title, lines,
            "#ffffff", C_BLUE, fs_title=9.8, fs_body=7.9, title_offset=0.28, line_h=0.205)
    for x1, x2 in [(3.60, 4.00), (6.85, 7.25), (10.10, 10.50)]:
        arrow(ax, x1, 5.20, x2, 5.20, C_BLUE)
    ax.text(6.8, 4.15, "校验不过 → status=rejected（13 键不变，prediction/probabilities=None，不抛异常）",
            ha="center", va="center", fontsize=7.8, color=C_GREY, zorder=4)

    # 两条通路 → 服务层（合并）
    arrow(ax, 3.60, 7.00, 5.10, 6.55, C_TEAL, label="record", lx=-0.45, ly=0.12, rad=0.12)
    arrow(ax, 9.70, 7.00, 8.20, 6.55, C_TEAL, label="record", lx=0.45, ly=0.12, rad=-0.12)

    # ================= 产物层 ============================================= #
    ax.add_patch(FancyBboxPatch((0.35, 1.55), 12.9, 2.05,
                                boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=LAYER_BG[2], edgecolor=LAYER_EDGE[2],
                                linewidth=1.4, zorder=1))
    ax.text(0.60, 3.38, "产物层  models/", fontsize=10.8, color=C_AMBER, fontweight="bold", zorder=4)
    box(ax, 0.75, 1.80, 5.7, 1.42,
        "nb_v1.joblib",
        ["format=cfpb-nb-bundle/1", "encoder + MultinomialNB + label/code 映射", "features(5) + classes(3)"],
        "#ffffff", C_AMBER, fs_title=10.0, fs_body=8.0, title_offset=0.28, line_h=0.21)
    box(ax, 6.85, 1.80, 5.7, 1.42,
        "nb_v1.model_card.json",
        ["version / environment.scikit_learn=1.7.2", "训练数据指纹 + 验证指标", "启动期硬校验的对照来源"],
        "#ffffff", C_AMBER, fs_title=10.0, fs_body=8.0, title_offset=0.28, line_h=0.21)
    ax.text(6.8, 1.62, "启动硬校验：格式号 / 内部版本 / features 顺序 / 卡片版本 / sklearn 版本任一不符 → 拒绝启动（不降级）",
            ha="center", va="center", fontsize=7.6, color=C_RED, zorder=4)

    # 服务层 → 产物层：启动时加载（单向）
    arrow(ax, 6.8, 4.05, 6.8, 3.60, C_AMBER, label="启动时加载（read-only）", lx=1.75, ly=0)

    # 底部图注
    ax.text(6.8, 0.62,
            "不变量：ok/warning 同为成功（退出码 0 / HTTP 200）；rejected 13 键不变、prediction=null；"
            "CLI/API 结果逐字一致。规则单点在 service.py，Provider 不复制。",
            ha="center", va="center", fontsize=8.2, color=C_INK,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f8f9", "edgecolor": C_LIGHT,
                  "linewidth": 0.8})
    ax.text(6.8, 0.22,
            "来源：docs/architecture.md；复现 C:/Users/ASUS/anaconda3/python.exe scripts_dev/make_architecture_fig.py",
            ha="center", va="center", fontsize=7.4, color=C_GREY)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"已生成 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
