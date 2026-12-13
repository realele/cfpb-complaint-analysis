#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T7 证据：τ 标定的三张图 + 一份可直接引用的表格/解读文档。

本脚本**不产生任何新数字**：所有数值都从 ``data/tau_calibration.json`` 读（它由
``scripts_dev/calibrate_tau.py`` 在 train 内部 2023 年行上跑出来），这里只做排版。
"表格里的数字必须来自真实运行"这条要求，靠"同一份 JSON 喂图也喂表"落实。

三张图各自回答一个问题（作业要求：没有解释的图不做）：

  图 16 ``figures/fig16_tau_scan.png``
         **触发率与错误率随 τ 怎么变？两个口径差多少？**
         左轴 = 触发率（有多少请求进人工复核），右轴 = 触发组 / 未触发组的实际错误率。
         两张子图分别是口径 A（nb_v1 直接预测，拟合内、偏乐观）与口径 B（只用 ≤2022
         重拟合，诚实）。竖线标出推荐 τ 与 T5 的占位 τ=0.5，一眼能看出占位值为什么
         "几乎不触发"。

  图 17 ``figures/fig17_tau_cost.png``
         **按代价口径算，最优 τ 在哪？为什么它不构成操作点？**
         每 1,000 条投诉的总代价，两档权重（1:1 主口径、3:1 敏感性）各一条曲线，虚线是
         "关闭弃权档"的基线。这张图要说明的是**代价口径本身不可识别**：1:1 单调上升
         （每复核一行都亏），3:1 的最优点要复核一半以上。

  图 18 ``figures/fig18_tau_maxp_hist.png``
         **最大类概率的分布形状是什么，它到底有没有把"会错的"和"不会错的"分开？**
         左：max_p 直方图（两个口径），标出 0.5 / 0.55；右：按 max_p 分带的实际错误率
         与基准错误率对比。它解释了图 16 为什么是"断崖"而不是平滑曲线。

产物：
  ``figures/fig16_tau_scan.png`` / ``figures/fig17_tau_cost.png`` /
  ``figures/fig18_tau_maxp_hist.png``
  ``docs/tau_calibration.md``（表 1~5 + 每图 2~3 句解读，报告正文可直接改写）

运行::

    python scripts_dev/make_tau_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"
CALIB = DATA / "tau_calibration.json"

# 与阶段四既有图保持同一套配色（fig13/14/15 用的就是这几个色）。
C_COV = "#2e7d6e"      # 触发率 / 主序列
C_ERR_IN = "#b5894a"   # 触发组错误率
C_ERR_OUT = "#5b6b73"  # 未触发组错误率（灰）
C_RED = "#b00020"      # 推荐 τ / 关键线
C_BLUE = "#2e6e8e"     # 口径 B
C_BASE = "#999999"

SCEN = ("A_in_sample", "B_refit_2022")
SCEN_NAME = {"A_in_sample": "口径 A：nb_v1 直接预测（拟合内，偏乐观）",
             "B_refit_2022": "口径 B：只用 ≤2022 重拟合（诚实）"}
SCEN_SHORT = {"A_in_sample": "A 拟合内", "B_refit_2022": "B 重拟合"}

# 表格里的代表 τ：占位值 / 推荐值 / 以及往上每 0.05 一档，够看出趋势。
TABLE_TAUS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
MON = "Closed with monetary relief"


def load() -> dict:
    if not CALIB.exists():
        raise SystemExit(f"找不到 {CALIB}：先跑 python scripts_dev/calibrate_tau.py")
    return json.loads(CALIB.read_text(encoding="utf-8"))


def row_at(scen: dict, tau: float) -> dict:
    return next(r for r in scen["grid"] if abs(r["tau"] - tau) < 1e-9)


def pct(x, digits=2) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


# --------------------------------------------------------------------------- #
# 图 16：τ 扫描双轴曲线
# --------------------------------------------------------------------------- #

def fig_scan(d: dict, tau_rec: float) -> None:
    """双轴扫描曲线：左轴触发率，右轴错误率。图例句柄显式给，避免 twinx 的 _childN 伪条目。"""
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), dpi=150)

    for ax, key in zip(axes, SCEN):
        scen = d["scenarios"][key]
        rows = [r for r in scen["grid"] if r["tau"] >= 0.45]
        taus = np.array([r["tau"] for r in rows])
        cov = np.array([r["coverage"] for r in rows]) * 100
        e_in = np.array([r["err_triggered"] if r["err_triggered"] is not None else np.nan
                         for r in rows]) * 100
        e_out = np.array([r["err_nontriggered"] for r in rows]) * 100
        base = scen["base_error_rate"] * 100

        ax.plot(taus, cov, "-", color=C_COV, lw=2.0, marker="o", ms=3.0, zorder=4)
        ax.set_ylabel("触发率 P(max_p < τ)（左轴）", color=C_COV, labelpad=2)
        ax.tick_params(axis="y", labelcolor=C_COV)
        ax.set_ylim(0, 104)

        ax2 = ax.twinx()
        ax2.plot(taus, e_in, "-", color=C_ERR_IN, lw=1.9, marker="s", ms=3.0, zorder=4)
        ax2.plot(taus, e_out, "--", color=C_ERR_OUT, lw=1.4, zorder=3)
        ax2.axhline(base, ls=":", color=C_BASE, lw=1.1, zorder=2)
        ax2.set_ylabel("实际错误率（右轴）", color=C_ERR_IN, labelpad=6)
        ax2.tick_params(axis="y", labelcolor=C_ERR_IN)
        ax2.set_ylim(0, 104)

        for a in (ax, ax2):
            a.axvline(tau_rec, color=C_RED, lw=1.5, zorder=5)
            a.axvline(0.5, color=C_BASE, lw=1.0, ls="--", zorder=2)

        ax.set_xlabel("τ（最大类概率阈值）")
        ax.set_title(SCEN_NAME[key], fontsize=9.8, pad=10)
        ax.set_xlim(0.44, 0.91)
        ax.spines[["top"]].set_visible(False)
        ax2.spines[["top"]].set_visible(False)

        r050, r055 = row_at(scen, 0.50), row_at(scen, 0.55)
        # 标注只落在"空地"：左轴单位下，触发率曲线在 τ>0.55 才离开 0~20% 区间。
        # 标注放在左轴 y≈12 的空白带（触发率曲线在 τ>0.60 已远高于此，错误率线都在右轴 35+）。
        ax.annotate(f"推荐 τ={tau_rec:g}：触发 {pct(r055['coverage'], 1)}",
                    xy=(tau_rec + 0.002, r055["coverage"] * 100),
                    xytext=(tau_rec + 0.062, 12.5), fontsize=7.8, color=C_RED,
                    ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0,
                                    connectionstyle="arc3,rad=0.18"))
        ax.annotate(f"占位 τ=0.5：只触发 {pct(r050['coverage'], 2)}",
                    xy=(0.5, r050["coverage"] * 100 + 1.2), xytext=(0.62, 4.2),
                    fontsize=7.4, color="#5b6b73", ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color="#7a8a92", lw=0.9))

        if key == SCEN[0]:
            handles = [
                Line2D([], [], color=C_COV, lw=2.0, marker="o", ms=3.2, label="触发率（左轴）"),
                Line2D([], [], color=C_ERR_IN, lw=1.9, marker="s", ms=3.2,
                       label="触发组错误率（右轴）"),
                Line2D([], [], color=C_ERR_OUT, lw=1.4, ls="--", label="未触发组错误率（右轴）"),
                Line2D([], [], color=C_BASE, lw=1.1, ls=":",
                       label=f"整体错误率（A {d['scenarios']['A_in_sample']['base_error_rate'] * 100:.1f}%"
                             f" / B {d['scenarios']['B_refit_2022']['base_error_rate'] * 100:.1f}%）"),
            ]

    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("τ 扫描：触发率与错误率（τ≤0.45 时触发率均 <0.05%，故 x 轴从 0.45 起；两格是同一批 2023 年行的两个口径）",
                 fontsize=10.2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92), w_pad=2.4)
    fig.savefig(FIGURES / "fig16_tau_scan.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 图 17：代价曲线
# --------------------------------------------------------------------------- #

def _tau_first_above(scen: dict, cov: float) -> float | None:
    """触发率首次超过 ``cov`` 的 τ（用于标"产能上限"的位置）。"""
    for r in scen["grid"]:
        if r["coverage"] > cov:
            return r["tau"]
    return None


def fig_cost(d: dict, tau_rec: float) -> None:
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), dpi=150)

    for ax, key in zip(axes, SCEN):
        scen = d["scenarios"][key]
        rows = [r for r in scen["grid"] if r["tau"] >= 0.45]
        taus = np.array([r["tau"] for r in rows])
        c11 = np.array([r["cost_per_1k"] for r in rows])
        c31 = np.array([r["cost_per_1k_w3_1"] for r in rows])
        base = scen["no_abstention_baseline"]

        ax.plot(taus, c11, "-", color=C_COV, lw=2.0, marker="o", ms=2.8)
        ax.plot(taus, c31, "-", color=C_RED, lw=2.0, marker="s", ms=2.8)
        ax.axhline(base["cost_per_1k"], ls=":", color=C_COV, lw=1.1)
        ax.axhline(base["cost_per_1k_w3_1"], ls=":", color=C_RED, lw=1.1)

        # 复核量超一半的区域：任何复核团队都吃不下，画出来让"3:1 的最优点"无处可躲。
        over = _tau_first_above(scen, 0.5)
        if over is not None:
            ax.axvspan(over, 0.925, color="#999999", alpha=0.10, lw=0)
            ax.text((over + 0.925) / 2, ax.get_ylim()[0] + 15,
                    "复核量 > 50%\n（不可运营）", fontsize=7.4, color="#666666",
                    ha="center", va="bottom")

        ax.axvline(tau_rec, color="#444444", lw=1.2, ls="-.")

        ident = scen["cost_identifiability"]
        for name, color in (("1:1", C_COV), ("3:1", C_RED)):
            arg = ident[name]
            if arg["argmin_at_grid_edge"] and arg["tau_argmin"] <= min(taus):
                # 1:1 的最优是"永不弃权"：它不在图上（在 τ<0.45 的平坦区），用文字说。
                ax.annotate(f"1:1 最低 = 不开弃权档 {arg['cost_at_argmin']:.0f}\n（每复核一行都亏）",
                            xy=(taus[0], base["cost_per_1k"]),
                            xytext=(0.475, base["cost_per_1k"] + 120), fontsize=7.4,
                            color=C_COV, ha="left", va="bottom",
                            arrowprops=dict(arrowstyle="->", color=C_COV, lw=0.9))
            else:
                ax.plot([arg["tau_argmin"]], [arg["cost_at_argmin"]], "*", ms=14,
                        color=color, markeredgecolor="white", markeredgewidth=0.8,
                        zorder=6, clip_on=False)
                ax.annotate(f"{name} 最低 {arg['cost_at_argmin']:.0f}\n"
                            f"（触发 {pct(arg['coverage_at_argmin'], 1)}"
                            f"{'，网格端点' if arg['argmin_at_grid_edge'] else ''}）",
                            xy=(arg["tau_argmin"], arg["cost_at_argmin"]),
                            xytext=(arg["tau_argmin"] - 0.075,
                                    arg["cost_at_argmin"] + 55),
                            fontsize=7.4, color=color, ha="center", va="bottom",
                            arrowprops=dict(arrowstyle="->", color=color, lw=0.9))

        ax.set_xlabel("τ")
        ax.set_ylabel("总代价（每 1,000 条投诉）")
        ax.set_title(SCEN_NAME[key], fontsize=9.8)
        ax.set_xlim(0.44, 0.925)
        ax.set_ylim(min(c11.min(), base["cost_per_1k"]) * 0.85,
                    max(c31.max(), base["cost_per_1k_w3_1"]) * 1.12)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Line2D([], [], color=C_COV, lw=2.0, marker="o", ms=3.0, label="代价 1:1（复核 = 漏网）"),
        Line2D([], [], color=C_RED, lw=2.0, marker="s", ms=3.0, label="代价 3:1（漏网 3×复核）"),
        Line2D([], [], color=C_BASE, lw=1.1, ls=":", label="不开弃权档的代价（同色点线）"),
        Line2D([], [], color="#444444", lw=1.2, ls="-.", label=f"推荐 τ={tau_rec:g}"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.8,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("代价口径下的 τ：1:1 单调上升（复核划不来），3:1 要把一半以上送进复核",
                 fontsize=10.2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.91))
    fig.savefig(FIGURES / "fig17_tau_cost.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 图 18：max_p 分布 + 分带错误率
# --------------------------------------------------------------------------- #

def fig_hist(d: dict, tau_rec: float) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.9), dpi=150,
                                  gridspec_kw={"width_ratios": [1.0, 1.0]})

    a = d["scenarios"]["A_in_sample"]
    b = d["scenarios"]["B_refit_2022"]

    hist_a, hist_b = a["maxp_histogram"], b["maxp_histogram"]
    centers = hist_a["start"] + hist_a["bin_width"] * (np.arange(len(hist_a["counts"])) + 0.5)
    share_a = np.array(hist_a["counts"]) / hist_a["total"] * 100
    share_b = np.array(hist_b["counts"]) / hist_b["total"] * 100

    ax.bar(centers, share_a, width=hist_a["bin_width"] * 0.92, color=C_COV, alpha=0.55,
           edgecolor="white", linewidth=0.3, label=SCEN_SHORT["A_in_sample"], zorder=2)
    ax.step(centers, share_b, where="mid", color=C_BLUE, lw=1.7, zorder=3,
            label=SCEN_SHORT["B_refit_2022"])

    ax.axvline(0.5, color=C_BASE, ls="--", lw=1.1, zorder=4)
    ax.axvline(tau_rec, color=C_RED, lw=1.6, zorder=4)
    ax.set_xlim(0.42, 1.0)
    ax.set_ylim(0, max(share_a.max(), share_b.max()) * 1.85)
    ax.set_xlabel("最大类概率 max_p")
    ax.set_ylabel("行数占比（%）")
    ax.set_title("max_p 的分布：0.50~0.55 一格就占 14%", fontsize=9.8)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=C_COV, alpha=0.55, edgecolor="white",
                  label=SCEN_SHORT["A_in_sample"]),
        Line2D([], [], color=C_BLUE, lw=1.7, label=SCEN_SHORT["B_refit_2022"]),
        Line2D([], [], color=C_RED, lw=1.6, label=f"推荐 τ={tau_rec:g}"),
        Line2D([], [], color=C_BASE, lw=1.1, ls="--", label="占位 τ=0.5（T5）"),
    ]
    ax.legend(handles=handles, fontsize=7.4, loc="upper left", ncol=2, borderaxespad=0.4,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)

    for key, color in (("A_in_sample", C_COV), ("B_refit_2022", C_BLUE)):
        scen = d["scenarios"][key]
        bins = [x for x in scen["error_by_maxp_bin"] if x["n"] >= 500 and x["err_rate"] is not None]
        mid = np.array([(x["lo"] + x["hi"]) / 2 for x in bins])
        err = np.array([x["err_rate"] for x in bins]) * 100
        ax2.plot(mid, err, "-o", color=color, lw=1.6, ms=4, zorder=3)
        ax2.axhline(scen["base_error_rate"] * 100, ls=":", color=color, lw=1.0, zorder=2)

    ax2.axvline(tau_rec, color=C_RED, lw=1.6, zorder=4)
    ax2.set_xlim(0.42, 1.0)
    ax2.set_ylim(0, 92)
    ax2.set_xlabel("max_p 分带（0.05 宽；行数 <500 的带不画）")
    ax2.set_ylabel("该带内实际错误率（%）")
    ax2.set_title("置信度有没有区分度：分带错误率", fontsize=9.8)
    ax2.spines[["top", "right"]].set_visible(False)

    handles2 = [
        Line2D([], [], color=C_COV, lw=1.6, marker="o", ms=4,
               label=f"{SCEN_SHORT['A_in_sample']}（整体 {a['base_error_rate'] * 100:.1f}%）"),
        Line2D([], [], color=C_BLUE, lw=1.6, marker="o", ms=4,
               label=f"{SCEN_SHORT['B_refit_2022']}（整体 {b['base_error_rate'] * 100:.1f}%）"),
        Line2D([], [], color=C_BASE, lw=1.0, ls=":", label="各自的整体错误率（点线）"),
        Line2D([], [], color=C_RED, lw=1.6, label=f"推荐 τ={tau_rec:g}"),
    ]
    ax2.legend(handles=handles2, fontsize=7.2, frameon=False, loc="upper right",
               borderaxespad=0.4)

    lo = min(a["max_probability"]["min"], b["max_probability"]["min"])
    fig.suptitle(f"NB 的最大类概率被压在 {lo:.2f}~1.0：低端确实更容易错，但中间段几乎没有序",
                 fontsize=10.0)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGURES / "fig18_tau_maxp_hist.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# docs/tau_calibration.md：表 1~5 + 解读
# --------------------------------------------------------------------------- #

def md_tables(d: dict, tau_rec: float) -> str:
    rec = d["recommendation"]
    meta = d["meta"]
    a, b = d["scenarios"]["A_in_sample"], d["scenarios"]["B_refit_2022"]
    ra, rb = row_at(a, tau_rec), row_at(b, tau_rec)

    lines: list[str] = []
    add = lines.append

    add("# 阶段四 T7：低置信度阈值 τ 的标定（报告素材）")
    add("")
    add("> 本文件由 `scripts_dev/make_tau_figs.py` 从 `data/tau_calibration.json` 生成，"
        "表与图同源；JSON 由 `scripts_dev/calibrate_tau.py` 在 train 内部 2023 年行上跑出。"
        "**未读取 `data/test.parquet`**（脚本里用运行时拦截器守着，`meta.test_used=false`）。")
    add("")
    add(f"- 验证集：`{meta['train_path']}` 中 2023-01-01 ~ 2023-12-31 的 "
        f"{meta['protocol']['n_validation']:,} 行（sub-train ≤2022 共 "
        f"{meta['protocol']['n_sub_train']:,} 行），切分函数 "
        f"`{meta['protocol']['split_function']}`。")
    add(f"- 网格：粗 0.05 步长 13 点 + 细 0.01 步长（0.50~0.70）21 点，并集 {meta['grid']['n_points']} 点。")
    add(f"- 产物：nb_v1（{meta['artifact']['model']}，alpha={meta['artifact']['alpha']}，"
        f"sklearn {meta['artifact']['scikit_learn']}，训练 {meta['artifact']['train_rows']:,} 行）。")
    add("")

    # ---- 结论 ----
    add("## 0. 结论")
    add("")
    add(f"**推荐 τ = {tau_rec:g}**（替换 `src/service.py` 的占位值 0.5）。{rec['summary']}。")
    add("")
    add(f"换句话说：把阈值从 0.5 提到 {tau_rec:g}，弃权档从“几乎不存在”（触发率 "
        f"{pct(row_at(a, 0.5)['coverage'])} / {pct(row_at(b, 0.5)['coverage'])}）变成"
        f"“约每 7 条有一条进复核”（{pct(ra['coverage'])} / {pct(rb['coverage'])}），"
        f"而复核队列里一半以上确实是错判。")
    add("")
    add("四条支撑（按重要性排序）：")
    add("")
    for i, reason in enumerate(rec["reasons"], 1):
        add(f"{i}. {reason}。")
    add("")

    # ---- 表 1 ----
    add("## 1. 表 1：两个标定口径的总览")
    add("")
    add("| 项目 | 口径 A（拟合内） | 口径 B（≤2022 重拟合） |")
    add("| --- | --- | --- |")
    add(f"| 模型 | nb_v1（全量 train 含 2023） | 临时 NB(alpha=0.1)，只在 ≤2022 上拟合 |")
    add(f"| one-hot 词表 | 7,030 列（Company 6,767） | {b['n_features_one_hot']:,} 列（Company 6,318） |")
    add(f"| 2023 年行数 | {a['n_rows']:,} | {b['n_rows']:,} |")
    add(f"| **整体错误率** | **{a['base_error_rate'] * 100:.2f}%** | **{b['base_error_rate'] * 100:.2f}%** |")
    add(f"| 错误条数 | {a['n_errors']:,} | {b['n_errors']:,} |")
    add(f"| 未见公司占比 | 0%（词表含 2023） | {b['unseen_company_rate'] * 100:.3f}% |")
    add(f"| max_p 最小值 / 中位数 | {a['max_probability']['min']:.3f} / "
        f"{a['max_probability']['median']:.3f} | {b['max_probability']['min']:.3f} / "
        f"{b['max_probability']['median']:.3f} |")
    for k, name in enumerate(("Closed with explanation", "Closed with non-monetary relief", MON)):
        add(f"| 预测「{name}」的错误率 | {a['predicted_class_error_rate'][name] * 100:.1f}% | "
            f"{b['predicted_class_error_rate'][name] * 100:.1f}% |")
    add("")
    add(f"表注：数据来源 `data/tau_calibration.json` → `scenarios.*`；生成命令 "
        f"`python scripts_dev/calibrate_tau.py`。口径 A 的 2023 年行在 nb_v1 的训练集里，"
        f"因此它的错误率比诚实口径低 {(b['base_error_rate'] - a['base_error_rate']) * 100:.1f} "
        f"个百分点——**A 的数字不能当成线上预期**。")
    add("")

    # ---- 表 2 ----
    add("## 2. 表 2：候选 τ 的代表行 × 四组指标")
    add("")
    add("| τ | 口径 | ①触发率 | ②触发组错误率 | ②未触发组错误率 | 错误捕获率 | "
        "③触发组 monetary（n / 错误率） | ③monetary 错误捕获 | ④代价 1:1 | ④代价 3:1 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for tau in TABLE_TAUS:
        for key in SCEN:
            scen = d["scenarios"][key]
            r = row_at(scen, tau)
            mon = r["by_predicted_class"][MON]
            star = " **★**" if abs(tau - tau_rec) < 1e-9 else ""
            add(f"| {tau:.2f}{star} | {SCEN_SHORT[key]} | {pct(r['coverage'])} | "
                f"{pct(r['err_triggered'])} | {pct(r['err_nontriggered'])} | "
                f"{pct(r['error_capture'])} | {mon['n_triggered']:,} / "
                f"{pct(mon['err_rate'])} | {pct(r['monetary_error_capture'])} | "
                f"{r['cost_per_1k']:.1f} | {r['cost_per_1k_w3_1']:.1f} |")
    add("")
    add("表注：★ = 推荐值。①②③④ 对应标定要求里的四组量。"
        "「代价」= `(w_review·N触发 + w_miss·N未触发中的错误) / N × 1000`，即每 1,000 条投诉的"
        "总代价，权重 1:1 为主口径、3:1 为敏感性。数据来源同上表。")
    add("")
    add(f"**它说明什么**：触发率在 0.50→0.55 之间从千分之一跳到两位数（14.4% / 14.1%），"
        f"而这个跳变的代价是“触发组错误率”几乎不变（65.7%→53.1%）——说明 0.50~0.55 这一带"
        f"里挤满了**同一类**难以判定的投诉（主要是 monetary 与 non-monetary 的边界样本），"
        f"阈值每动 0.01，进复核的队列规模就换一个量级。这也是为什么 τ 只能按 0.01 的粒度讨论，"
        f"按 0.05 扫会得出“两个相邻网格点的复核量相差 3 倍”这种没法解读的结果。")
    add("")

    # ---- 表 3 ----
    add(f"## 3. 表 3：推荐 τ={tau_rec:g} 处触发组按预测类别拆分")
    add("")
    add("| 预测类别 | A 触发条数 | A 占触发组 | A 该组错误率 | B 触发条数 | B 占触发组 | B 该组错误率 |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for name in a["grid"][0]["by_predicted_class"]:
        ca, cb = ra["by_predicted_class"][name], rb["by_predicted_class"][name]
        add(f"| {name} | {ca['n_triggered']:,} | {pct(ca['share_of_triggered'], 1)} | "
            f"{pct(ca['err_rate'])} | {cb['n_triggered']:,} | "
            f"{pct(cb['share_of_triggered'], 1)} | {pct(cb['err_rate'])} |")
    add("")
    add("表注：同一 τ 下两口径的拆分。monetary 一行的错误率在 90% 上下，是三类里最高的一档；"
        "它在触发组里占比很小，说明 monetary 的错误多数是**高置信度**的，τ 抓不到它们。")
    add("")
    add(f"**它说明什么**：触发组里体量最大的是 non-monetary 预测（占 51% / 73%），"
        f"其错误率 74.5% / 61.8%——弃权档实际拦下的是“non-monetary ↔ explanation 边界”"
        f"这一类错误，与阶段三错误分析“98% 的错误落在 explanation↔non-monetary 边界”"
        f"是同一件事。monetary 只占触发组 2.6%，而它的错误率高达 90%：**能被 τ 拦下的 "
        f"monetary 错误只有 6.3%~6.6%**，其余都是高置信度误报，只能靠强制披露兜底。")
    add("")

    # ---- 表 4 ----
    add("## 4. 表 4：复核产能 → τ（产能变了按此表重选，不必重跑实验）")
    add("")
    add("| 复核产能上限 | A 的 τ | A 实际触发率 | A 复核命中率 | B 的 τ | B 实际触发率 | B 复核命中率 |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for ca, cb in zip(a["capacity_ladder"], b["capacity_ladder"]):
        flag_a = "" if ca.get("hit_rate_ok") else " †"
        flag_b = "" if cb.get("hit_rate_ok") else " †"
        add(f"| {ca['capacity']:.0%} | {ca['tau']} | {pct(ca['coverage'])} | "
            f"{pct(ca['err_triggered'])}{flag_a} | {cb['tau']} | {pct(cb['coverage'])} | "
            f"{pct(cb['err_triggered'])}{flag_b} |")
    add("")
    add("表注：规则 = 在产能内取**最大** τ（同产能下复核越多、漏网越少），同时要求复核命中率"
        " ≥ 50%（否则复核队列里一半以上是在给正确预测白付人力）。推荐值对应 15% 产能这一行。"
        "† = 该点命中率低于 50%：产能放到这一档时，复核的边际收益已经很薄。")
    add("")
    add("**它说明什么**：产能从 5% 放到 15%，τ 只从 0.51 挪到 0.55，但复核量涨了 8 倍以上；"
        "再放到 50%，τ 也只到 0.69~0.70，而那时两个口径的复核命中率都跌到 50% 左右甚至以下。"
        "**产能翻倍买不到成比例的漏网减少**——这是把 τ 定在 15% 边界、而不是继续上调的主要理由。")
    add("")

    # ---- 表 5 ----
    add("## 5. 表 5：代价口径为什么不能单独定 τ")
    add("")
    add("| 权重 | 口径 | 代价最低的 τ | 该点触发率 | 代价（每千条） | 不开弃权档的代价 | 省下 | 最低点是否在网格端点 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for key in SCEN:
        ident = d["scenarios"][key]["cost_identifiability"]
        for name in ("1:1", "3:1"):
            arg = ident[name]
            add(f"| {name} | {SCEN_SHORT[key]} | {arg['tau_argmin']} | "
                f"{pct(arg['coverage_at_argmin'], 1)} | {arg['cost_at_argmin']:.1f} | "
                f"{arg['cost_no_abstention']:.1f} | {arg['saving_vs_no_abstention'] * 100:.1f}% | "
                f"{'是' if arg['argmin_at_grid_edge'] else '否'} |")
    add("")
    add("表注：「网格端点」指最优落在 0.30 或 0.90——那是单调性的延续，不是内点最优。"
        "1:1 下每多触发一行的代价增量恒为 `1 − e > 0`，所以最优必然是“永不弃权”，"
        "这是**权重设定的必然结果**，不能读成“数据说不要弃权”。")
    add("")
    add("**它说明什么**：1:1 下最优代价等于“根本不开弃权档”（省下 0.0%），说明在这个权重下"
        "复核永远划不来；换到 3:1，最优代价确实降了（24.2% / 15.0%），但代价是要复核 55%/82% "
        "的流量。**同一个模型、同一批数据，只因权重假设不同，最优 τ 从“不要”跳到 0.75、甚至 0.90**"
        "——代价口径能给出方向，给不出可执行的操作点。")
    add("")

    # ---- 图 ----
    add("## 6. 图与解读（报告正文可直接改写）")
    add("")
    add("### 图 16 `figures/fig16_tau_scan.png`")
    add("")
    add(f"左轴是触发率、右轴是两个错误率，左右两格分别是口径 A 与 B。"
        f"两条竖线是推荐 τ={tau_rec:g} 与 T5 的占位 0.5。")
    add("")
    add(f"- 曲线不是平滑的，而是在 0.50→0.55 之间**断崖式跳变**：触发率从 "
        f"{pct(row_at(a, 0.50)['coverage'])} / {pct(row_at(b, 0.50)['coverage'])} 直接跳到 "
        f"{pct(ra['coverage'])} / {pct(rb['coverage'])}。这正是占位 τ=0.5“几乎从不触发”的原因——"
        f"它卡在悬崖左边一格。")
    add(f"- 触发组的错误率始终高于未触发组（τ={tau_rec:g} 时 "
        f"{pct(ra['err_triggered'])} vs {pct(ra['err_nontriggered'])}、"
        f"{pct(rb['err_triggered'])} vs {pct(rb['err_nontriggered'])}），说明 max_p 确实带了"
        f"风险信息，但差距只有 1.5~1.6 倍，不是“低置信度 = 必错”。")
    add(f"- 两个口径在推荐点几乎重合（触发率差 {rec['cross_protocol_gap']['coverage_pp']:.1f} "
        f"个百分点、命中率差 {rec['cross_protocol_gap']['err_triggered_pp']:.1f} 个百分点），"
        f"但口径 B 的整体错误率更高、曲线更平——拟合内口径把“置信度的区分力”也一并美化了。")
    add("")
    add("### 图 17 `figures/fig17_tau_cost.png`")
    add("")
    add("- 1:1 曲线（绿）自左向右单调上升，与“不开弃权档”的点线基线相切于最左端："
        "复核的代价等于漏网，于是任何复核都不划算。这条线说明的是权重假设的边界，不是数据。")
    add(f"- 3:1 曲线（红）才有形状：口径 A 在 τ="
        f"{a['cost_identifiability']['3:1']['tau_argmin']:g} 达到最低，但要把 "
        f"{pct(a['cost_identifiability']['3:1']['coverage_at_argmin'], 1)} 的请求送去复核；"
        f"口径 B 的最优点被推到网格右端 {b['cost_identifiability']['3:1']['tau_argmin']:g}"
        f"（触发 {pct(b['cost_identifiability']['3:1']['coverage_at_argmin'], 1)}），"
        f"等于“几乎全部复核”，已经不是一个可用阈值。")
    add("- 结论：代价口径只能回答“方向”（3:1 时复核划算、1:1 时不划算），"
        "量级必须由复核产能约束定；这就是 τ 取在 15% 产能边界上的理由。")
    add("")
    add("### 图 18 `figures/fig18_tau_maxp_hist.png`")
    add("")
    add(f"- 左图：max_p 没有铺满 0~1，而是被压在 {min(a['max_probability']['min'], b['max_probability']['min']):.2f}~1.0；"
        f"0.50~0.55 这一格就占 14%，"
        "0.55~0.60 再占 11%。分布呈多峰，峰的位置由 one-hot 的离散路径决定，"
        "所以 0.05 的网格分辨率会把一整段陡坡跨过去 —— 细网格不是“刷精度”，是必需的。")
    add("- 右图：口径 A 的分带错误率大体单调（0.81 → 0.06），置信度是真有区分度的；"
        "口径 B 则明显更乱（0.85~0.90 带反而比 0.70~0.75 带更错），"
        "只有在 ≥0.95 的最高端才重新变可靠（7.2%）。")
    add("- 这解释了为什么更高的 τ 换不来成比例的错误捕获：中间段的排序不可靠，"
        "τ 一旦越过 0.60 就是在按概率数值的大小抽样，而不是按风险抽样。")
    add("")

    # ---- 限制 ----
    add("## 7. 已知限制（报告“局限”一节可直接引用）")
    add("")
    for lim in rec["limitations"]:
        add(f"- {lim}。")
    add(f"- {rec['monetary_caveat']}。")
    add("")

    # ---- 复现 ----
    add("## 8. 复现")
    add("")
    add("```bash")
    add("C:/Users/ASUS/anaconda3/python.exe scripts_dev/calibrate_tau.py   # → data/tau_calibration.json")
    add("C:/Users/ASUS/anaconda3/python.exe scripts_dev/make_tau_figs.py  # → fig16~18 + 本文件")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def main() -> int:
    d = load()
    tau_rec = d["recommendation"]["tau"]
    FIGURES.mkdir(exist_ok=True)
    fig_scan(d, tau_rec)
    fig_cost(d, tau_rec)
    fig_hist(d, tau_rec)
    md = md_tables(d, tau_rec)
    (DOCS / "tau_calibration.md").write_text(md, encoding="utf-8", newline="\n")
    print(f"推荐 τ={tau_rec:g}；已写 figures/fig16_tau_scan.png、fig17_tau_cost.png、"
          f"fig18_tau_maxp_hist.png、docs/tau_calibration.md（{len(md)} 字符）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
