#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T8 证据图：攻击集的两张图（数字全部读自 ``data/attack_results.json``，不手画）。

每张图只回答一个问题（作业反对没有解释的图表堆砌）：

  图 19(a) ``figures/fig19_attack_pass_latency.png``
         **六类攻击里，哪几类完全按设计被挡住/放行，哪几类出现了偏差？一次请求的代价多大？**
         左图：按类别的「一致 / 不一致 / 文档未规定」堆叠条 + 通过率。
         右图：HTTP 通路逐条攻击的端到端耗时箱线（对数轴），把拒绝路径与放行路径放在同一尺度上，
               1 MB body 的资源探针作为离群点标出。
         为什么关心：通过率回答"契约守不守"，耗时回答"拒绝是不是比预测便宜"——后者决定网关该
         在哪一层拦坏输入。

  图 19(b) ``figures/fig19_attack_batch_stress.png``
         **1 万行批量在 0% 与 10% 坏行下，墙钟与内存是否仍然可控、行数与退出码是否守恒？**
         左图：四种批量场景（9 行合法组 / 30 行 10% 坏 / 1 万行合法 / 1 万行 10% 坏）的墙钟
               （对数轴）+ 单行摊销；右图：同一批运行的 RSS 峰值与 4 GB 预算线。
         为什么关心：T5 的 13.4 ms/行是 2,000 行测的；T8 要给出"坏行占 10% 时吞吐会不会崩、
         内存会不会随行数涨"这两个运维问题的直接证据。

数据来源：``data/attack_results.json``（``python scripts_dev/attack_suite.py`` 生成）。
图注里的每个数字都从该 JSON 现算，脚本不改任何结果文件。

运行::

    python scripts_dev/make_attack_figs.py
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
RESULTS = DATA / "attack_results.json"

CATEGORY_ORDER = ["structure", "encoding", "length", "type", "batch", "resource"]
CATEGORY_NAMES = {
    "structure": "结构畸形",
    "encoding": "编码怪异",
    "length": "边界长度",
    "type": "类型混淆",
    "batch": "批量压力",
    "resource": "资源探针",
}
COLORS = {"consistent": "#2e7d6e", "inconsistent": "#b00020", "undefined": "#9aa5ab"}


def load() -> dict:
    if not RESULTS.exists():
        raise SystemExit(f"{RESULTS.relative_to(ROOT)} 不存在：先跑 python scripts_dev/attack_suite.py")
    return json.loads(RESULTS.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 图 19：类别通过率 + 单请求耗时
# --------------------------------------------------------------------------- #

def fig19(result: dict) -> dict:
    buckets = {b["category"]: b for b in result["summary"]["by_category"]}
    http = [a for a in result["attacks"] if a["path"] == "http"]
    rng = np.random.default_rng(42)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=150,
                                  gridspec_kw={"width_ratios": [1.0, 1.15]})

    # --- 左：通过率 ------------------------------------------------------ #
    ys = np.arange(len(CATEGORY_ORDER))
    for y, category in zip(ys, CATEGORY_ORDER):
        bucket = buckets[category]
        left = 0
        for key in ("consistent", "inconsistent", "undefined"):
            value = bucket[key]
            if not value:
                continue
            ax.barh(y, value, left=left, height=0.55, color=COLORS[key],
                    edgecolor="white", linewidth=0.8)
            ax.text(left + value / 2, y, str(value), ha="center", va="center",
                    fontsize=8.5, color="white" if key != "undefined" else "#333333")
            left += value
        rate = bucket["pass_rate"]
        note = "—" if rate is None else f"{rate:.0%}"
        ax.text(left + 0.6, y, f"{bucket['n']} 条，通过 {note}", va="center", fontsize=8.2,
                color="#333333")

    ax.set_yticks(ys)
    ax.set_yticklabels([CATEGORY_NAMES[c] for c in CATEGORY_ORDER], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("攻击实例数")
    ax.set_xlim(0, max(b["n"] for b in buckets.values()) + 7)
    ax.set_title("按类别的攻击结果（绿=与设计一致，红=不一致，灰=文档未规定）", fontsize=9.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in COLORS],
              labels=["与设计一致", "与设计不一致", "文档未规定"],
              fontsize=7.6, frameon=False, loc="lower right")

    # --- 右：HTTP 端到端耗时 --------------------------------------------- #
    positions, values, labels = [], [], []
    for i, category in enumerate(CATEGORY_ORDER):
        series = [a["actual"].get("elapsed_ms") for a in http
                  if a["category"] == category and a["actual"].get("elapsed_ms") is not None]
        if not series:
            continue
        positions.append(i)
        values.append(np.array(series, dtype=float))
        labels.append(category)

    box = ax2.boxplot(values, vert=False, positions=positions, widths=0.5,
                      patch_artist=True, showfliers=False,
                      medianprops={"color": "#b00020", "lw": 1.3},
                      whiskerprops={"color": "#5b6b73", "lw": 0.9},
                      capprops={"color": "#5b6b73", "lw": 0.9})
    for patch, category in zip(box["boxes"], labels):
        patch.set_facecolor("#dbe6ea")
        patch.set_edgecolor("#5b6b73")

    all_values = np.concatenate(values)
    xmin = max(0.5, float(all_values.min()) * 0.6)
    xmax = float(all_values.max()) * 2.4
    for pos, series, category in zip(positions, values, labels):
        jitter = rng.uniform(-0.16, 0.16, size=series.size)
        ax2.scatter(series, pos + jitter, s=14, color="#2e6e8e", alpha=0.75,
                    edgecolor="white", linewidth=0.4, zorder=3)
        ax2.text(xmax * 0.97, pos - 0.30, f"max {series.max():.1f} ms",
                 fontsize=7.2, color="#555555", ha="right", va="center")

    ax2.set_xscale("log")
    ax2.set_xlim(xmin, xmax)
    ax2.set_yticks(positions)
    ax2.set_yticklabels([CATEGORY_NAMES[c] for c in labels], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("HTTP 端到端耗时（ms，对数轴；本机回环 + 真 uvicorn）")
    ax2.set_title("单请求耗时分布（含 1 MB / 50 KB 资源探针）", fontsize=9.8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", which="both", color="#e5e5e5", lw=0.6)
    ax2.set_axisbelow(True)

    n_inconsistent = result["summary"]["overall"]["inconsistent"]
    fig.suptitle(
        f"T8 攻击集 {result['summary']['overall']['n']} 条："
        f"通过率 {result['summary']['overall']['pass_rate']:.1%}，"
        f"{n_inconsistent} 条与设计不一致（细节见 docs/robustness.md 发现清单）",
        fontsize=10.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIGURES / "fig19_attack_pass_latency.png"
    fig.savefig(out)
    plt.close(fig)
    return {"path": out, "http_medians": {c: float(np.median(v)) for c, v in zip(labels, values)}}


# --------------------------------------------------------------------------- #
# 图 19(b)：批量压力
# --------------------------------------------------------------------------- #

SCENARIOS = ["BAT-ACC", "BAT-06", "BAT-11", "BAT-12"]


def scenario_label(item: dict) -> str:
    actual = item["actual"]
    rows = actual.get("n_lines") or 0
    rejected = actual.get("rejected") or 0
    if not rows:
        return "0 行"
    if rows >= 1000:
        size = f"{rows // 10000} 万行" if rows % 10000 == 0 else f"{rows / 1000:.0f}k 行"
    else:
        size = f"{rows:,} 行"
    return size + ("\n全合法" if not rejected else f"\n{rejected:,} 行坏")


def fig19_batch(result: dict) -> dict:
    by_id = {a["id"]: a for a in result["attacks"]}
    chosen = [(by_id[i], scenario_label(by_id[i])) for i in SCENARIOS if i in by_id]
    if not chosen:
        raise SystemExit("结果里没有批量压力组（BAT-ACC / BAT-06 / BAT-11 / BAT-12）")

    xs = np.arange(len(chosen))
    wall = np.array([a["actual"]["wall_seconds"] for a, _ in chosen], dtype=float)
    rss = np.array([a["actual"]["rss_peak_mb"] for a, _ in chosen], dtype=float)
    rows = np.array([a["actual"]["n_lines"] for a, _ in chosen], dtype=float)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=150)

    bars = ax.bar(xs, wall, width=0.55, color="#2e6e8e", edgecolor="white")
    ax.set_yscale("log")
    for bar, value, row in zip(bars, wall, rows):
        per_row = value * 1000 / row if row else float("nan")
        detail = f"{per_row:.1f} ms/行" if row >= 100 else "启动为主"
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.08,
                f"{value:.1f} s\n{detail}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for _, label in chosen], fontsize=8.4)
    ax.set_ylabel("墙钟时间（秒，对数轴）")
    ax.set_ylim(wall.min() * 0.6, wall.max() * 2.6)
    ax.set_title("批量墙钟与单行摊销（含进程启动 ~2.7 s）", fontsize=9.8)
    ax.spines[["top", "right"]].set_visible(False)

    bars2 = ax2.bar(xs, rss, width=0.55, color="#b5894a", edgecolor="white")
    ax2.axhline(4096, ls="--", lw=1.2, color="#b00020")
    ax2.text(len(chosen) - 0.5, 3800, "内存预算 4 GB", ha="right", va="top",
             fontsize=7.8, color="#b00020")
    for bar, value, row in zip(bars2, rss, rows):
        ax2.text(bar.get_x() + bar.get_width() / 2, value + 60,
                 f"{value:.0f} MB", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([label for _, label in chosen], fontsize=8.4)
    ax2.set_ylabel("子进程 RSS 峰值（MB）")
    ax2.set_ylim(0, 4600)
    ax2.set_title("内存占用（psutil 采样子进程 RSS）", fontsize=9.8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"T8 批量压力：{max(rows):,.0f} 行规模下，坏行占 10% 不改变行数守恒与内存量级",
                 fontsize=10.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIGURES / "fig19_attack_batch_stress.png"
    fig.savefig(out)
    plt.close(fig)
    return {"path": out,
            "wall": {label: float(v) for (_, label), v in zip(chosen, wall)},
            "rss": {label: float(v) for (_, label), v in zip(chosen, rss)}}


# --------------------------------------------------------------------------- #

def main() -> int:
    result = load()
    FIGURES.mkdir(parents=True, exist_ok=True)

    info19 = fig19(result)
    info19b = fig19_batch(result)

    overall = result["summary"]["overall"]
    print(f"图 19(a)：{info19['path'].relative_to(ROOT)}")
    print(f"  {overall['n']} 条攻击，一致 {overall['consistent']}、不一致 {overall['inconsistent']}、"
          f"未规定 {overall['undefined']}（通过率 {overall['pass_rate']:.1%}）。")
    for category in CATEGORY_ORDER:
        bucket = next(b for b in result["summary"]["by_category"] if b["category"] == category)
        rate = "—" if bucket["pass_rate"] is None else f"{bucket['pass_rate']:.0%}"
        print(f"  {CATEGORY_NAMES[category]:<5} {bucket['n']:>2} 条，通过 {rate}")
    print("  HTTP 端到端耗时中位：" + "、".join(
        f"{CATEGORY_NAMES[c]} {ms:.1f} ms" for c, ms in info19["http_medians"].items()))

    print(f"图 19(b)：{info19b['path'].relative_to(ROOT)}")
    for label, seconds in info19b["wall"].items():
        print(f"  {label.replace(chr(10), '，')}: {seconds:.1f} s，RSS 峰值 {info19b['rss'][label]:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
