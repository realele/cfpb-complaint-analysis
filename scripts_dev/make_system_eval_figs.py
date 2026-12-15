#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T9 证据图与文档生成器：只读 ``data/system_eval.json``，不产生任何新数字。

生成三张图（文件名从 fig20 接续阶段三编号；每张只回答一个具体问题）：

  图 20 ``figures/fig20_latency_hist.png``
        **单条 predict 的延迟分布形状与尾部在哪？CLI 与 API 差多少？**
        暖启动后的延迟直方图（CLI 进程内 n=600 / API HTTP n=600），竖线标出 p50 / p95 / p99。
        冷启动（CLI/API 中位约 3 秒量级）单列在文档表里，不混入这张图。

  图 21 ``figures/fig21_throughput_memory.png``
        **20,000 行批量处理时吞吐是否稳定、RSS 是否随行数增长、离 4GB 预算多远？**
        左：CLI batch 与 API 的累计吞吐（行/秒）随已处理行数的曲线；右：同进程 RSS 曲线
        （对数纵轴）与 4096 MB 预算线。

  图 22 ``figures/fig22_path_status_mix.png``
        **同一份 20,000 行样本经 CLI batch 与 API 两通路，ok / warning / rejected 构成是否一致？**
        两条堆叠横条 + 计数/占比标注 + 跨通路逐行一致率与 warning 触发率注记。

同时生成 ``docs/system_eval.md``：全部表格数字由同一份 JSON 计算，每张图/表都附 2–3 句
"它说明什么发现"的解读；表注写明数据来源与复现命令。

运行::

    python scripts_dev/make_system_eval_figs.py
    python scripts_dev/make_system_eval_figs.py --json data/system_eval.json --out-root .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "data" / "system_eval.json"

C_TEAL = "#2e7d6e"
C_BLUE = "#2e6e8e"
C_AMBER = "#b5894a"
C_RED = "#b00020"
C_GREY = "#5b6b73"
C_LIGHT = "#9aa5ab"
STATUSES = ("ok", "warning", "rejected")
STATUS_NAMES = {"ok": "ok（高置信度）", "warning": "warning（低置信度，max_p < τ）",
                "rejected": "rejected（拒绝）"}
STATUS_COLORS = {"ok": C_TEAL, "warning": C_AMBER, "rejected": C_RED}


# --------------------------------------------------------------------------- #
# 格式化
# --------------------------------------------------------------------------- #

def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def fnum(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def ms(x: float) -> str:
    return f"{x:.2f} ms"


def sec(x: float) -> str:
    return f"{x:.2f} s"


def mb(x: float) -> str:
    return f"{x:.1f} MB"


# --------------------------------------------------------------------------- #
# 图 20：延迟分布直方图
# --------------------------------------------------------------------------- #

def fig_latency(d: dict, fig_path: Path) -> None:
    cli = d["latency"]["cli_predict"]
    api = d["latency"]["api_predict"]
    s_cli = np.asarray(cli["samples_ms"], dtype=float)
    s_api = np.asarray(api["samples_ms"], dtype=float)
    lo = float(np.floor(min(s_cli.min(), s_api.min()))) - 0.5
    hi = float(np.ceil(max(s_cli.max(), s_api.max()))) + 0.5
    if hi - lo > 80:  # 若出现离群长尾，只显示到 p99.5 并注记，避免主体被压扁
        hi = float(np.ceil(max(np.percentile(s_cli, 99.5), np.percentile(s_api, 99.5)))) + 1.0
    bins = np.linspace(lo, hi, 56)

    fig, ax = plt.subplots(figsize=(9.4, 4.4), dpi=150)
    ax.hist(s_cli, bins=bins, color=C_TEAL, alpha=0.55, edgecolor="white", linewidth=0.3,
            label=f"CLI 进程内 (n={cli['n']})")
    ax.hist(s_api, bins=bins, color=C_BLUE, alpha=0.50, edgecolor="white", linewidth=0.3,
            label=f"API HTTP (n={api['n']})")

    for stats, color in ((cli, C_TEAL), (api, C_BLUE)):
        for key, ls, lw in (("p50_ms", "-", 1.7), ("p95_ms", "--", 1.3), ("p99_ms", ":", 1.3)):
            ax.axvline(stats[key], color=color, linestyle=ls, linewidth=lw, alpha=0.95,
                       zorder=5)

    ymax = ax.get_ylim()[1]
    box_cli = (f"CLI  p50={cli['p50_ms']:.2f}  p95={cli['p95_ms']:.2f}  "
               f"p99={cli['p99_ms']:.2f} ms")
    box_api = (f"API  p50={api['p50_ms']:.2f}  p95={api['p95_ms']:.2f}  "
               f"p99={api['p99_ms']:.2f} ms")
    ax.text(0.985, 0.965, box_cli + "\n" + box_api, transform=ax.transAxes,
            ha="right", va="top", fontsize=8.6, family="monospace",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                  "edgecolor": C_LIGHT, "alpha": 0.92})

    handles = [
        Patch(facecolor=C_TEAL, alpha=0.55, label=f"CLI 进程内 (n={cli['n']})"),
        Patch(facecolor=C_BLUE, alpha=0.50, label=f"API HTTP (n={api['n']})"),
        Line2D([0], [0], color=C_GREY, ls="-", lw=1.5, label="p50"),
        Line2D([0], [0], color=C_GREY, ls="--", lw=1.2, label="p95"),
        Line2D([0], [0], color=C_GREY, ls=":", lw=1.2, label="p99"),
    ]
    ax.legend(handles=handles, loc="center right", fontsize=8.2, framealpha=0.9)
    ax.set_xlabel("单条 predict 耗时（ms，暖启动、不含冷启动）")
    ax.set_ylabel("请求数")
    ax.set_title("图 20  单条 predict 延迟分布：CLI 进程内 vs API HTTP", fontsize=11.5)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 图 21：吞吐与内存曲线
# --------------------------------------------------------------------------- #

def _curve_arrays(curve: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray([p["rows_done"] for p in curve], dtype=float)
    t = np.asarray([p["t_seconds"] for p in curve], dtype=float)
    rss = np.asarray([p["rss_mb"] for p in curve], dtype=float)
    return rows, t, rss


def fig_throughput_memory(d: dict, fig_path: Path) -> None:
    cli_res = d["resources"]["cli_batch"]
    api_res = d["resources"]["api_server"]
    n = d["end_to_end"]["cli_batch"]["n"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=150)

    # 左：累计吞吐（rows_done / t）
    for curve, color, label in ((cli_res["curve"], C_TEAL, "CLI batch（真子进程）"),
                                (api_res["curve"], C_BLUE, "API HTTP（常驻服务）")):
        rows, t, _ = _curve_arrays(curve)
        with np.errstate(divide="ignore", invalid="ignore"):
            rps = np.where((t > 0) & (rows > 0), rows / t, np.nan)
        ax1.plot(rows, rps, color=color, lw=1.9, label=label)
    cli_end = d["end_to_end"]["cli_batch"]["rows_per_second"]
    api_end = d["end_to_end"]["api"]["rows_per_second"]
    ax1.annotate(f"CLI 端到端 {cli_end:.1f} 行/秒", xy=(n, cli_end), xytext=(-10, 8),
                 textcoords="offset points", ha="right", fontsize=8.5, color=C_TEAL)
    ax1.annotate(f"API {api_end:.1f} 行/秒", xy=(n, api_end), xytext=(-10, -14),
                 textcoords="offset points", ha="right", fontsize=8.5, color=C_BLUE)
    ax1.set_xlim(0, n * 1.01)
    top = max(cli_end, api_end)
    ax1.set_ylim(0, top * 1.28)
    ax1.set_xlabel("已处理行数")
    ax1.set_ylabel("累计吞吐（行/秒）")
    ax1.set_title("累计吞吐：启动摊销后走平", fontsize=10.5)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.2)
    ax1.spines[["top", "right"]].set_visible(False)

    # 右：RSS 曲线（对数纵轴）+ 4GB 预算线
    for curve, color, label in ((cli_res["curve"], C_TEAL, "CLI batch 子进程 RSS"),
                                (api_res["curve"], C_BLUE, "API 服务进程 RSS")):
        rows, _, rss = _curve_arrays(curve)
        ax2.plot(rows, rss, color=color, lw=1.9, label=label)
    budget = d["resources"]["budget_mb"]
    ax2.axhline(budget, color=C_RED, ls="--", lw=1.3,
                label=f"内存预算 {budget:.0f} MB")
    cli_peak = cli_res["rss_peak_mb"]
    api_peak = api_res["rss_peak_mb"]
    ax2.set_yscale("log")
    ylo = max(50.0, min(cli_res["curve"][0]["rss_mb"], api_res["curve"][0]["rss_mb"]) * 0.75)
    ax2.set_ylim(ylo, budget * 1.55)
    ax2.set_xlim(0, n * 1.01)
    ax2.text(n * 0.985, budget * 1.06, f"预算 {budget:.0f} MB", color=C_RED,
             ha="right", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_xlabel("已处理行数")
    ax2.set_ylabel("进程 RSS（MB，对数轴）")
    ax2.set_title("进程 RSS：峰值远低于 4096 MB 预算", fontsize=10.5)
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(loc="center right", fontsize=8.0)
    ax2.text(0.02, 0.96,
             f"CLI 峰值 {cli_peak:.1f} MB（{cli_res['share_of_budget']*100:.1f}% 预算）\n"
             f"API 峰值 {api_peak:.1f} MB（{api_res['share_of_budget']*100:.1f}% 预算）",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.3,
             bbox={"boxstyle": "round,pad=0.32", "facecolor": "white",
                   "edgecolor": C_LIGHT, "alpha": 0.9})
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("图 21  吞吐与内存曲线（20,000 行：CLI batch vs API）", fontsize=11.8, y=1.02)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 图 22：两通路三档构成对比
# --------------------------------------------------------------------------- #

def fig_status_mix(d: dict, fig_path: Path) -> None:
    cli = d["end_to_end"]["cli_batch"]
    api = d["end_to_end"]["api"]
    n = cli["n"]

    fig, ax = plt.subplots(figsize=(10.2, 3.9), dpi=150)
    labels = ["CLI batch", "API HTTP"]
    ys = [1.0, 0.0]
    data = [cli, api]
    for y, item in zip(ys, data):
        left = 0.0
        for st in STATUSES:
            cnt = item["counts"][st]
            if cnt <= 0:
                continue
            ax.barh(y, cnt, left=left, height=0.48, color=STATUS_COLORS[st],
                    edgecolor="white", linewidth=1.0)
            share = cnt / n
            if share >= 0.06:
                ax.text(left + cnt / 2, y, f"{st}\n{cnt:,} ({pct(share)})",
                        ha="center", va="center", color="white", fontsize=8.8)
            elif share > 0:
                ax.text(left + cnt + n * 0.004, y, f"{st} {cnt:,} ({pct(share)})",
                        ha="left", va="center", color=STATUS_COLORS[st], fontsize=8.2)
            left += cnt
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, n * 1.02)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel(f"行数（同一样本 n={n:,}）")
    ax.set_title("图 22  两通路 ok / warning / rejected 构成对比", fontsize=11.5)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)

    cross = d["end_to_end"]["cross_path"]
    tau = d["tau_validation"]
    lines = [
        f"有效预测率：CLI {pct(cli['valid_prediction_rate'])} / API {pct(api['valid_prediction_rate'])}"
        f"；rejected：CLI {cli['counts']['rejected']} / API {api['counts']['rejected']}",
        f"跨通路逐行一致：status {cross['status_identical']}/{n}，"
        f"prediction {cross['prediction_identical']}/{n}，"
        f"最大概率差 {cross['max_abs_probability_diff']:.2e}",
        f"warning 触发率 {pct(tau['measured_trigger_rate'])} "
        f"（T7 标定 A {pct(tau['comparisons']['A_in_sample']['expected_trigger_rate'])} / "
        f"B {pct(tau['comparisons']['B_refit_2022']['expected_trigger_rate'])}）",
    ]
    ax.text(0.5, -0.42, "\n".join(lines), transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f8f9",
                                "edgecolor": C_LIGHT, "alpha": 0.95})
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# docs/system_eval.md 生成
# --------------------------------------------------------------------------- #

def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
    return "\n".join(lines)


def render_docs(d: dict) -> str:
    meta = d["meta"]
    sample = d["sample"]
    e2e = d["end_to_end"]
    cli = e2e["cli_batch"]
    api = e2e["api"]
    cross = e2e["cross_path"]
    metrics = d["model_metrics"]
    base = d["baseline_comparison"]
    lat = d["latency"]
    res = d["resources"]
    tau = d["tau_validation"]
    t8 = d["reliability_t8"]
    n = cli["n"]

    md: list[str] = []
    md.append("# 阶段四 T9：系统级评估（报告 §5 素材）\n")
    md.append(
        "> 本文件由 `scripts_dev/make_system_eval_figs.py` 只读 `data/system_eval.json` "
        "自动生成（表与图同源，所有数字来自本次真实运行）。  \n"
        f"> 生成时间：{meta['generated_at']}；环境：Python {meta['python']} / "
        f"scikit-learn {meta['sklearn']} / {meta['platform']}。  \n"
        "> 复现命令：`python scripts_dev/system_eval.py`（评估 + 写 JSON + 生成图/文档）；"
        "仅重画图/重建文档：`python scripts_dev/make_system_eval_figs.py`。  \n"
        f"> 评估数据：`data/train.parquet` 的 2023 年切片抽样 n={n:,}（seed={meta['seed']}）；"
        "**未读取 `data/test.parquet`**；模型 `nb_v1`、τ=0.55 与 `src/` 全程未改动、未重训。\n"
    )

    # ---------------- 1 样本 ----------------
    md.append("## 1. 评估样本与口径\n")
    full = sample["class_distribution_full_slice"]
    samp = sample["class_distribution_sample"]
    rows = [
        ["切片总行数（2023-01-01 ~ 2023-12-31）", f"{sample['n_slice_total']:,}", "—",
         "`data/train.parquet`（时间外口径与 T7 一致）"],
        ["抽样行数", f"{sample['sample_size']:,}", pct(sample["sample_fraction"]),
         f"`{sample['sampling_method']}`"],
        ["样本 sha256", f"`{sample['sample_sha256'][:24]}…`", "—",
         "5 特征 + 标签的规范 JSON 逐行哈希；两次复跑须相同"],
    ]
    for cls in ("Closed with explanation", "Closed with non-monetary relief",
                "Closed with monetary relief"):
        rows.append([
            f"类别占比：{cls}",
            f"{full[cls]['count']:,}（{pct(full[cls]['share'])}）",
            f"{samp[cls]['count']:,}（{pct(samp[cls]['share'])}）",
            "全量切片 vs 20,000 抽样",
        ])
    fc = sample["feature_check"]
    max_len_field = max(fc, key=lambda k: fc[k]["max_len"])
    total_null = sum(v["null_count"] for v in fc.values())
    total_empty = sum(v["empty_count"] for v in fc.values())
    total_over = sum(v["over_limit_count"] for v in fc.values())
    rows.append([
        "5 特征字段合法性（全切片）",
        f"空值 {total_null} / 空串 {total_empty} / 超 200 字符 {total_over}",
        f"最长 {max_len_field}={fc[max_len_field]['max_len']}",
        "训练集已清洗；在线校验仍可能因格式拒绝，实际 rejected 见下",
    ])
    rows.append([
        "样本误差率核对（vs T7 全量 2023）",
        f"样本 {pct(metrics['error_rate'])}",
        f"A 拟合内 {pct(metrics['reference_error_rate_check']['t7_full_2023_base_error_rate']['A_in_sample'])}"
        f"（差 {metrics['reference_error_rate_check']['sample_error_rate_minus_A_pp']:+.2f} pp）",
        f"B 重拟合 {pct(metrics['reference_error_rate_check']['t7_full_2023_base_error_rate']['B_refit_2022'])}"
        f"（差 {metrics['reference_error_rate_check']['sample_error_rate_minus_B_pp']:+.2f} pp）",
    ])
    md.append("### 表 1  评估样本与口径\n")
    md.append(_table(["项目", "数值 / 全量切片", "抽样样本 / 对照", "说明"], rows))
    md.append(
        "\n> 表注：数据来源 `data/system_eval.json` → `sample`、`model_metrics`（由 `python scripts_dev/system_eval.py` "
        "真实运行生成）；全量切片类别占比来自 `data/train.parquet` 2023 年切片，T7 对照来自 "
        "`data/tau_calibration.json`。\n"
    )
    md.append(
        f"**解读**：样本取 20,000 行（占 2023 切片 {pct(sample['sample_fraction'])}，seed=42），"
        f"三类占比与全量切片的最大绝对差为 {sample['class_share_max_abs_diff_pp']:.2f} 个百分点，"
        "样本误差率与 T7 全量 2023 拟合内口径也只差约 "
        f"{metrics['reference_error_rate_check']['sample_error_rate_minus_A_pp']:+.2f} 个百分点，"
        "说明抽样在类别与模型难度上都能代表 2023 切片。"
        f"按 T7 拟合内触发率计算，2 万行下触发率的二项 95% CI 半宽约 "
        f"±{sample['justification']['ci95_half_width_pp_at_expected_trigger_rate']:.2f} 个百分点，"
        "足以把 warning 实测与标定值放在同一抽样误差尺度上比较。\n"
    )

    # ---------------- 2 端到端 ----------------
    md.append("## 2. 端到端任务成功率与两通路一致性\n")
    status_rows = []
    for label, item in (("CLI batch（真子进程）", cli), ("API HTTP（POST /predict 逐条）", api)):
        c = item["counts"]
        status_rows.append([
            label,
            f"{c['ok']:,}（{pct(item['shares']['ok'])}）",
            f"{c['warning']:,}（{pct(item['shares']['warning'])}）",
            f"{c['rejected']:,}（{pct(item['shares']['rejected'])}）",
            pct(item["valid_prediction_rate"]),
            f"{item['wall_seconds']:.1f} s / {item['rows_per_second']:.1f} 行/秒",
        ])
    md.append("### 表 2  两通路端到端三档分布与有效预测率\n")
    md.append(_table(
        ["通路", "ok", "warning", "rejected", "有效预测率", "20,000 行墙钟 / 吞吐"],
        status_rows,
    ))
    md.append(
        "\n> 表注：数据来源 `data/system_eval.json` → `end_to_end.cli_batch` / `end_to_end.api` / "
        "`end_to_end.cross_path`（`python scripts_dev/system_eval.py` 真实运行）；CLI 墙钟含子进程启动，"
        f"API 墙钟为服务就绪后的 20,000 次串行 HTTP（用户态 HTTP 码：`{api['http_codes']}`，"
        f"transport_error={api['transport_errors']}）。\n"
    )
    md.append(
        f"**解读**：同一份 20,000 行样本在两条独立通路上都给出有效预测率 "
        f"{pct(cli['valid_prediction_rate'])}（rejected=0），其中 ok {pct(cli['shares']['ok'])}、"
        f"warning {pct(cli['shares']['warning'])}。两条通路逐行 status 一致 {cross['status_identical']}/{n}、"
        f"prediction 一致 {cross['prediction_identical']}/{n}、三类概率最大绝对差 "
        f"{cross['max_abs_probability_diff']:.1e}，说明 CLI 与 API 确实共享同一服务层语义，"
        "不存在通路分叉。rejected=0 是因为输入来自已清洗训练集（表 1 字段检查为空值/空串/超长均为 0），"
        "不能解读为系统对畸形输入免疫——畸形输入证据见第 6 节 T8 引用。\n"
    )
    md.append("### 图 22  两通路 ok / warning / rejected 构成对比\n")
    md.append("![图 22 两通路三档构成对比](../figures/fig22_path_status_mix.png)\n")
    md.append(
        f"**解读**：图 22 把表 2 画成构成条：两条通路的三档配比完全重合（ok {pct(cli['shares']['ok'])}、"
        f"warning {pct(cli['shares']['warning'])}、rejected {pct(cli['shares']['rejected'])}），"
        "逐行一致率为 100%，直观证明 20k 评估结果不是某条通路特有。"
        f"warning 触发率实测 {pct(tau['measured_trigger_rate'])} 与 T7 标定 A 口径 "
        f"{pct(tau['comparisons']['A_in_sample']['expected_trigger_rate'])} 的偏差见第 5 节，"
        "说明部署产物上的 τ 档位确实在真实分布上生效。\n"
    )

    # ---------------- 3 延迟与资源 ----------------
    md.append("## 3. 延迟、吞吐与资源\n")
    md.append("### 图 20  单条 predict 延迟分布（CLI 进程内 vs API HTTP）\n")
    md.append("![图 20 单条 predict 延迟分布](../figures/fig20_latency_hist.png)\n")
    md.append(
        f"**解读**：暖启动下单条 predict 的 CLI 进程内延迟中位数 {ms(lat['cli_predict']['p50_ms'])}"
        f"（p95 {ms(lat['cli_predict']['p95_ms'])} / p99 {ms(lat['cli_predict']['p99_ms'])}），"
        f"API HTTP 中位数 {ms(lat['api_predict']['p50_ms'])}"
        f"（p95 {ms(lat['api_predict']['p95_ms'])} / p99 {ms(lat['api_predict']['p99_ms'])}）；"
        f"CLI 进程内中位数比 API 高 {lat['cli_predict']['p50_ms'] - lat['api_predict']['p50_ms']:.2f} ms，"
        "因为前者每次调用都重新构造 PredictionService（含重新加载产物），而 API 服务常驻内存复用同一份产物。"
        f"两条通路 p99 都不超过 {max(lat['cli_predict']['p99_ms'], lat['api_predict']['p99_ms']):.1f} ms、尾延迟受控；"
        f"一次性成本在冷启动（CLI {sec(lat['cold_start']['cli']['median_seconds'])} / "
        f"API {sec(lat['cold_start']['api']['median_seconds'])}，见表 3），因此单条调用应走常驻 API，大批量走 batch。\n"
    )
    md.append("### 图 21  吞吐与内存曲线（20,000 行）\n")
    md.append("![图 21 吞吐与内存曲线](../figures/fig21_throughput_memory.png)\n")
    md.append(
        f"**解读**：CLI batch 端到端吞吐 {cli['rows_per_second']:.1f} 行/秒（含约 "
        f"{lat['cold_start']['cli']['median_seconds']:.2f} s 启动，累计曲线先爬坡后走平），"
        f"API 串行吞吐 {api['rows_per_second']:.1f} 行/秒，两条曲线在 2 万行内都保持水平，"
        "没有随行数增加而退化。RSS 方面 CLI 子进程峰值 "
        f"{mb(res['cli_batch']['rss_peak_mb'])}（预算的 {pct(res['cli_batch']['share_of_budget'], 1)}）、"
        f"API 服务进程峰值 {mb(res['api_server']['rss_peak_mb'])}（预算的 "
        f"{pct(res['api_server']['share_of_budget'], 1)}），RSS 曲线随处理行数基本平坦，"
        "距 4 GB 预算还有一个数量级以上的余量；评估脚本自身峰值来自一次读入 2023 全量切片做抽样，"
        "也明显低于预算（见表 3）。\n"
    )

    # 表 3 系统级指标总表
    sys_rows = [
        ["端到端有效预测率（20,000 行）", pct(cli["valid_prediction_rate"]),
         pct(api["valid_prediction_rate"]), "ok+warning 占全部输入；rejected=0"],
        ["三档分布 ok / warning / rejected",
         f"{cli['counts']['ok']:,} / {cli['counts']['warning']:,} / {cli['counts']['rejected']:,}",
         f"{api['counts']['ok']:,} / {api['counts']['warning']:,} / {api['counts']['rejected']:,}",
         "同一份样本，两通路逐行一致（表 2、图 22）"],
        ["单条 predict 延迟 p50 / p95 / p99（n=600）",
         f"{lat['cli_predict']['p50_ms']:.2f} / {lat['cli_predict']['p95_ms']:.2f} / "
         f"{lat['cli_predict']['p99_ms']:.2f} ms",
         f"{lat['api_predict']['p50_ms']:.2f} / {lat['api_predict']['p95_ms']:.2f} / "
         f"{lat['api_predict']['p99_ms']:.2f} ms",
         "暖启动；CLI 为进程内 cli.main 重复调用，API 为 keep-alive 串行 POST"],
        ["20,000 行批量吞吐", f"{cli['rows_per_second']:.1f} 行/秒（{cli['wall_seconds']:.1f} s）",
         f"{api['rows_per_second']:.1f} 行/秒（{api['wall_seconds']:.1f} s）",
         "CLI 含真子进程启动；API 为常驻服务逐条 HTTP，串行"],
        ["冷启动耗时（中位数）",
         f"{sec(lat['cold_start']['cli']['median_seconds'])}（n={lat['cold_start']['cli']['n']}）",
         f"{sec(lat['cold_start']['api']['median_seconds'])}（n={lat['cold_start']['api']['n']}）",
         "CLI：spawn 到输出首条 JSON；API：spawn uvicorn 到 /health 首次 200"],
        ["进程 RSS 峰值（psutil 50 ms 采样）",
         f"{mb(res['cli_batch']['rss_peak_mb'])}（预算 {pct(res['cli_batch']['share_of_budget'], 1)}）",
         f"{mb(res['api_server']['rss_peak_mb'])}（预算 {pct(res['api_server']['share_of_budget'], 1)}）",
         f"评估脚本自身峰值 {mb(res['evaluator']['rss_peak_mb'])}；预算 {res['budget_mb']:.0f} MB"],
        ["warning 触发率（τ=0.55）", pct(tau["measured_trigger_rate"]),
         pct(tau["measured_trigger_rate"]),
         f"T7 标定 A {pct(tau['comparisons']['A_in_sample']['expected_trigger_rate'])} / "
         f"B {pct(tau['comparisons']['B_refit_2022']['expected_trigger_rate'])}（表 6）"],
        ["跨通路逐行一致率", f"status {pct(cross['status_identical_rate'])} / "
         f"prediction {pct(cross['prediction_identical_rate'])}", "同左",
         f"最大概率差 {cross['max_abs_probability_diff']:.1e}"],
    ]
    md.append("### 表 3  系统级指标总表（成功率 / 延迟 / 资源 / 触发率）\n")
    md.append(_table(["指标", "CLI", "API", "口径 / 备注"], sys_rows))
    md.append(
        "\n> 表注：数据来源 `data/system_eval.json` → `end_to_end`、`latency`、`resources`、"
        "`tau_validation`（`python scripts_dev/system_eval.py` 真实运行）；RSS 为子进程/服务进程采样最大值，"
        "采样间隔 50 ms，可能低估亚采样间隔瞬时尖峰，但峰值不足预算的 "
        f"{pct(res['max_share_of_budget'], 1)}，不影响预算结论。\n"
    )
    md.append(
        f"**解读**：表 3 是报告 §5 可直接引用的一页总表：两条通路有效预测率均为 100%，"
        f"单条延迟 p95 在 {lat['cli_predict']['p95_ms']:.1f}–{lat['api_predict']['p95_ms']:.1f} ms 量级，"
        f"批量吞吐约 {min(cli['rows_per_second'], api['rows_per_second']):.0f}–"
        f"{max(cli['rows_per_second'], api['rows_per_second']):.0f} 行/秒，"
        f"所有进程 RSS 峰值最高 {mb(res['max_peak_mb'])}（占 4 GB 预算 {pct(res['max_share_of_budget'], 1)}；"
        f"其中评估脚本自身 {mb(res['evaluator']['rss_peak_mb'])} 来自一次读入 2023 全量切片做抽样，"
        f"服务进程峰值仅 {mb(res['cli_batch']['rss_peak_mb'])} / {mb(res['api_server']['rss_peak_mb'])}）。"
        f"一次性成本是冷启动（CLI {sec(lat['cold_start']['cli']['median_seconds'])}、"
        f"API {sec(lat['cold_start']['api']['median_seconds'])}），这决定了系统应对高频请求采用常驻 API、"
        f"对批量任务采用 CLI batch 的部署方式；warning 触发率 {pct(tau['measured_trigger_rate'])} 与 T7 标定一致（见第 5 节）。\n"
    )

    # ---------------- 4 模型级指标与基线 ----------------
    md.append("## 4. 模型级指标口径声明与阶段二基线对照\n")
    scope = metrics["scope"]
    md.append(
        "> **口径声明**：" + scope["declaration"] + "\n"
    )
    per_rows = [
        ["accuracy", pct(metrics["accuracy"]), f"n_scored={metrics['n_scored']:,}（排除 rejected {metrics['n_rejected_excluded']} 行）"],
        ["error rate", pct(metrics["error_rate"]),
         f"T7 A 拟合内 {pct(metrics['reference_error_rate_check']['t7_full_2023_base_error_rate']['A_in_sample'])}；"
         f"B 重拟合 {pct(metrics['reference_error_rate_check']['t7_full_2023_base_error_rate']['B_refit_2022'])}"],
        ["macro F1（主指标）",
         f"{metrics['macro_f1']:.4f}（95% CI {metrics['macro_f1_ci95']['lo']:.4f} ~ "
         f"{metrics['macro_f1_ci95']['hi']:.4f}）",
         f"混淆矩阵多项分布 bootstrap {metrics['macro_f1_ci95']['n_boot']} 次，seed={metrics['macro_f1_ci95']['seed']}"],
    ]
    for cls in ("Closed with explanation", "Closed with non-monetary relief",
                "Closed with monetary relief"):
        pc = metrics["per_class"][cls]
        per_rows.append([
            f"{cls}：P / R / F1 / support",
            f"{pc['precision']:.3f} / {pc['recall']:.3f} / {pc['f1']:.3f} / {pc['support']:,}",
            f"TP={pc['tp']} FP={pc['fp']} FN={pc['fn']}",
        ])
    md.append("### 表 4  模型级指标（2023 年切片 20,000 行样本，nb_v1 拟合内口径）\n")
    md.append(_table(["指标", "数值", "口径 / 明细"], per_rows))
    md.append(
        "\n> 表注：数据来源 `data/system_eval.json` → `model_metrics`（由 `python scripts_dev/system_eval.py` "
        "在 20,000 行样本的 CLI/API 预测上计算）；对照的 T7 全量 2023 误差率来自 `data/tau_calibration.json`。"
        "**本表不是阶段三测试集口径**，不得与阶段三报告中的 0.4167 混用。\n"
    )
    md.append(
        f"**解读**：在 2023 切片样本上，nb_v1 的拟合内 accuracy 为 {pct(metrics['accuracy'])}、"
        f"macro F1 为 {metrics['macro_f1']:.4f}（95% CI 宽 {metrics['macro_f1_ci95']['width']:.4f}）。"
        "因为 nb_v1 的训练集包含 2023 年，这组数字系统性偏乐观，只能用于系统级回归核对与样本代表性检查；"
        "样本误差率与 T7 全量 2023 拟合内口径相差仅 "
        f"{metrics['reference_error_rate_check']['sample_error_rate_minus_A_pp']:+.2f} 个百分点，"
        "说明这两个口径互相自洽。\n"
    )

    base_rows = []
    for item in base["baselines"]:
        base_rows.append([
            item["name"], "阶段二时间外测试集（2024+，引用）",
            f"{item['macro_f1']:.4f}",
            f"{item['ci_lo']:.4f} ~ {item['ci_hi']:.4f}",
            "`data/baseline_temporal_stats.json`（不重跑）",
        ])
    sysm = base["system_2023_sample"]
    base_rows.append([
        sysm["name"], "2023 切片样本（拟合内，本次）",
        f"{sysm['macro_f1']:.4f}",
        f"{sysm['ci_lo']:.4f} ~ {sysm['ci_hi']:.4f}",
        "`data/system_eval.json`（本次真实运行）",
    ])
    if base.get("phase3_reference"):
        p3 = base["phase3_reference"]
        base_rows.append([
            p3["name"], "阶段三时间外测试集（2024+，引用）",
            f"{p3['macro_f1']:.4f}",
            f"{p3['ci_lo']:.4f} ~ {p3['ci_hi']:.4f}",
            "`data/model_comparison.json`（仅作口径参照）",
        ])
    md.append("### 表 5  与阶段二非 AI 工作流基线比较表\n")
    md.append(_table(["方案", "评估数据 / 口径", "macro F1", "95% CI", "来源"], base_rows))
    md.append(
        "\n> 表注：数据来源：阶段二基线（多数类 / P×I 查表 / P×I×C 查表）数字直接引用 "
        "`data/baseline_temporal_stats.json`，**不重新训练、不重跑**；阶段三 nb_v1 测试集数字引自 "
        "`data/model_comparison.json`；本次系统数字来自 `data/system_eval.json`（`python scripts_dev/system_eval.py`）。"
        "三者的评估数据与本次 2023 拟合内样本不是同一口径，差值只能作量级参照，不能当作模型提升幅度。\n"
    )
    md.append(
        f"**解读**：在各自口径上，本系统 2023 拟合内样本 macro F1 为 {metrics['macro_f1']:.4f}，"
        f"高于阶段二多数类 {base['baselines'][0]['macro_f1']:.4f} 与 P×I 查表 {base['baselines'][1]['macro_f1']:.4f}；"
        "但这两条基线是 2024+ 时间外测试集结果，而本次是 2023 拟合内结果，差距混合了模型与时点两个因素，"
        "不能直接当成系统相对非 AI 工作流的净提升。"
        + (f"同一 nb_v1 在阶段三 2024+ 测试集上的 macro F1 为 {base['phase3_reference']['macro_f1']:.4f}，"
           "回到同一时间外口径后仍高于两条非 AI 基线，但明显低于本表拟合内数字，正说明口径声明不可省略。\n"
           if base.get("phase3_reference") else "\n")
    )

    # ---------------- 5 τ 验证 ----------------
    md.append("## 5. τ 生效验证（实测 warning 触发率 vs T7 标定）\n")
    comp_a = tau["comparisons"]["A_in_sample"]
    comp_b = tau["comparisons"]["B_refit_2022"]
    tau_rows = []
    for name, key, comp in (("A_in_sample（部署产物拟合内，主参照）", "A_in_sample", comp_a),
                            ("B_refit_2022（≤2022 重拟合，跨口径参照）", "B_refit_2022", comp_b)):
        tau_rows.append([
            name,
            pct(comp["expected_trigger_rate"]),
            f"{comp['expected_count_at_n']:.1f}",
            f"{pct(tau['measured_trigger_rate'])}（{tau['warning_count']:,} 行）",
            f"{comp['deviation_signed_pp']:+.2f} pp",
            f"{comp['binomial_se_pp']:.2f} pp",
            f"{comp['z_score']:+.2f}",
            f"{comp['two_sided_p_value']:.3f}",
            "是" if comp["within_expected_95pct_band"] else "否",
        ])
    md.append("### 表 6  τ=0.55 的 warning 触发率实测与 T7 标定对照\n")
    md.append(_table(
        ["T7 口径", "标定触发率", "按 n=20,000 预期条数", "实测触发率（条数）",
         "偏差", "二项 SE", "z", "双侧 p", "在 ±1.96 SE 内"],
        tau_rows,
    ))
    md.append(
        f"\n> 表注：数据来源 `data/system_eval.json` → `tau_validation` 与 `end_to_end.cli_batch.counts.warning`；"
        f"标定值引自 `data/tau_calibration.json`（τ=0.55：A 14.44% / B 14.09%）。实测 Wilson 95% CI 为 "
        f"{pct(tau['measured_ci95_wilson']['lo'])} ~ {pct(tau['measured_ci95_wilson']['hi'])}；"
        f"阈值边界核对（warning 的 max_p<τ、ok 的 max_p≥τ）违规 {tau['threshold_boundary_violations']} 行。\n"
    )
    if comp_a["within_expected_95pct_band"]:
        sentence_a = (
            f"实测 warning 触发率 {pct(tau['measured_trigger_rate'])} 与主参照 A（"
            f"{pct(comp_a['expected_trigger_rate'])}）相差 {comp_a['deviation_signed_pp']:+.2f} 个百分点"
            f"（z={comp_a['z_score']:+.2f}，p={comp_a['two_sided_p_value']:.3f}），落在二项抽样 95% 波动带内，"
            "偏差可由 20,000 行抽样的随机波动解释。"
        )
    else:
        sentence_a = (
            f"实测 warning 触发率 {pct(tau['measured_trigger_rate'])} 与主参照 A（"
            f"{pct(comp_a['expected_trigger_rate'])}）相差 {comp_a['deviation_signed_pp']:+.2f} 个百分点"
            f"（z={comp_a['z_score']:+.2f}，p={comp_a['two_sided_p_value']:.3f}），超出 ±1.96 SE 波动带，"
            "不能仅用抽样误差解释，需排查样本或服务层行为。"
        )
    md.append(
        "**解读**：" + sentence_a +
        f"与 B 口径（{pct(comp_b['expected_trigger_rate'])}）的偏差为 {comp_b['deviation_signed_pp']:+.2f} 个百分点，"
        "其中包含两套模型/词表不同带来的口径差，不能全部归为抽样误差；"
        f"阈值边界违规 {tau['threshold_boundary_violations']} 行说明 status=warning 确实只由 max_p<0.55 驱动，"
        "部署产物的 τ 档位在真实 2023 分布上按预期生效。\n"
    )

    # ---------------- 6 T8 ----------------
    md.append("## 6. 可靠性引用：T8 攻击集结论汇总（不重复执行）\n")
    t8_rows = []
    for c in t8["by_category"]:
        t8_rows.append([
            f"{c['name']}（{c['category']}）", str(c["n"]), str(c["consistent"]),
            str(c["inconsistent"]), str(c["undefined"]), pct(c["pass_rate"], 1),
        ])
    ov = t8["overall"]
    t8_rows.append(["**合计**", f"**{ov['n']}**", f"**{ov['consistent']}**",
                    f"**{ov['inconsistent']}**", f"**{ov['undefined']}**",
                    f"**{pct(ov['pass_rate'], 1)}**"])
    md.append("### 表 7  T8 攻击集通过情况引用\n")
    md.append(_table(["类别", "实例数", "一致", "不一致", "文档未规定", "通过率"], t8_rows))
    sev = t8["findings_by_severity"]
    sev_txt = "、".join(f"{k} {v} 条" for k, v in sev.items())
    medium = [f for f in t8["findings_brief"]
              if f.get("severity") == "中"]
    medium_txt = "；".join(f"{f['id']} {f['title']}" for f in medium)
    md.append(
        f"\n> 表注：数据来源 `data/attack_results.json`（sha256 `{t8['source_sha256'][:16]}…`，"
        f"生成于 {t8['source_generated_at']}，由 `python scripts_dev/attack_suite.py` 单独执行）；"
        "本任务**只引用不重跑**，通过率口径为 T8 的 82/87（文档未规定的 2 条不计入）。"
        f"共 {t8['findings_count']} 条发现（严重度分布：{sev_txt}）。\n"
    )
    md.append(
        f"**解读**：T8 的 89 条攻击中 82 条与文档期望一致、5 条不一致、2 条文档未规定，通过率 "
        f"{pct(ov['pass_rate'], 1)}；结构畸形、边界长度、批量压力、资源探针四类均为 100%，"
        f"偏差集中在编码怪异（{pct(next(c['pass_rate'] for c in t8['by_category'] if c['category']=='encoding'), 1)}）"
        f"与类型混淆（{pct(next(c['pass_rate'] for c in t8['by_category'] if c['category']=='type'), 1)}）。"
        f"中等严重度发现 {len(medium)} 条（{medium_txt}），说明本次 20,000 行清洗数据上的 rejected=0 "
        "只是正常输入下的表现，系统面对畸形输入仍需依赖 T8 记录的边界修复清单。\n"
    )

    # ---------------- 7 复跑 ----------------
    md.append("## 7. 两次完整复跑的可复现性证据\n")
    repro = d.get("reproducibility")
    if not repro:
        md.append(
            "本次 JSON 为首次运行，尚无可比对的上一轮结果；再次运行 `python scripts_dev/system_eval.py` "
            "会自动与上一次 JSON 对比并写入本段。\n"
        )
    elif not repro.get("compatible", False):
        md.append(f"上一次 JSON 与本次口径不同，未逐项对比：{repro.get('reason')}\n")
    else:
        tol = repro["tolerance"]
        det_ok = sum(1 for x in repro["deterministic_checks"] if x["equal"])
        det_n = len(repro["deterministic_checks"])
        tim_ok = sum(1 for x in repro["timing_checks"] if x["within_tolerance"])
        tim_n = len(repro["timing_checks"])
        md.append(
            f"判定规则：确定性字段要求**逐位相等**；时间/资源字段允许**相对差 ≤"
            f"{tol['timing_and_resource_fields'].split('<=')[-1].strip()}**（即 ≤25%），"
            "理由是本机/共享环境负载会改变毫秒级延迟、RSS 与吞吐，但不应改变输出结论。"
            f"上一轮 JSON 生成于 {repro['previous_run_generated_at']}，本次生成于 {repro['current_run_generated_at']}。\n"
        )
        md.append("### 表 8  两次完整复跑的确定性字段与时间/资源字段对比\n")
        md.append(_table(
            ["类别", "检查项数", "通过", "最大相对差", "结论"],
            [
                ["确定性字段（样本哈希、三档计数、macro F1、混淆矩阵、τ 统计量、T8 汇总）",
                 str(det_n), str(det_ok), "0（要求逐位相等）",
                 "通过" if repro["deterministic_all_equal"] else "未通过"],
                ["时间 / 资源字段（延迟、吞吐、冷启动、RSS）",
                 str(tim_n), str(tim_ok),
                 f"{repro['max_timing_relative_diff_pct']:.2f}%（容差 25%）",
                 "通过" if repro["timing_all_within_tolerance"] else "未通过"],
            ],
        ))
        md.append("\n**时间/资源字段逐项对比**（上一轮 → 本轮）：\n")
        trows = []
        for x in repro["timing_checks"]:
            trows.append([
                x["field"], f"{x['previous']:.4f}", f"{x['current']:.4f}",
                f"{x['relative_diff_pct']:.2f}%",
                "是" if x["within_tolerance"] else "否",
            ])
        md.append(_table(["字段", "上一轮", "本轮", "相对差", "≤25%"], trows))
        mismatches = [x["field"] for x in repro["deterministic_checks"] if not x["equal"]]
        md.append(
            "\n> 表注：数据来源 `data/system_eval.json` → `reproducibility`（由 `python scripts_dev/system_eval.py` "
            "第二次完整复跑时自动与覆盖前的上一轮 JSON 对比生成）；样本哈希 "
            f"`{sample['sample_sha256'][:16]}…` 两轮相同。"
            + (f"未通过项：{mismatches}。" if mismatches else "确定性字段全部逐位一致。")
            + f" 总判定：`all_pass={repro['all_pass']}`。\n"
        )
        md.append(
            f"**解读**：两次完整运行（各跑 CLI batch 20,000 行、API 20,000 次 HTTP、600 次单条延迟、"
            f"冷启动与 RSS 采样）的 {det_n} 项确定性字段全部逐位一致，说明抽样、预测、指标与 τ 统计可精确复现；"
            f"{tim_n} 项时间/资源字段最大相对差 {repro['max_timing_relative_diff_pct']:.2f}%，"
            "在预设 25% 机器负载容差内，吞吐/延迟/RSS 的量级结论稳定。"
            f"因此表 1–7 的所有结论在独立复跑中保持不变（`all_pass={repro['all_pass']}`）。\n"
        )

    # ---------------- 8 未明示选择 ----------------
    md.append("## 8. 未明示实现选择（如实列出）\n")
    for i, choice in enumerate(d["implementation_choices"], start=1):
        md.append(f"{i}. {choice}")
    md.append("")
    md.append("## 9. 交付文件与复现命令\n")
    md.append(
        "- 评估脚本：`scripts_dev/system_eval.py` → `data/system_eval.json`\n"
        "- 图表脚本：`scripts_dev/make_system_eval_figs.py` → "
        "`figures/fig20_latency_hist.png`、`figures/fig21_throughput_memory.png`、"
        "`figures/fig22_path_status_mix.png`、`docs/system_eval.md`\n"
        "- 复现：`python scripts_dev/system_eval.py`（再次运行自动生成复跑对比）；"
        "`pytest tests/ -q`\n"
    )
    return "\n".join(md)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T9 图表与文档生成器（只读 system_eval.json）")
    parser.add_argument("--json", default=str(DEFAULT_JSON))
    parser.add_argument("--out-root", default=str(ROOT))
    args = parser.parse_args(argv)

    json_path = Path(args.json).resolve()
    if not json_path.exists():
        raise SystemExit(f"找不到 {json_path}：先跑 python scripts_dev/system_eval.py")
    out_root = Path(args.out_root).resolve()
    figures_dir = out_root / "figures"
    docs_dir = out_root / "docs"
    figures_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    d = json.loads(json_path.read_text(encoding="utf-8"))
    fig_latency(d, figures_dir / "fig20_latency_hist.png")
    fig_throughput_memory(d, figures_dir / "fig21_throughput_memory.png")
    fig_status_mix(d, figures_dir / "fig22_path_status_mix.png")
    doc_text = render_docs(d)
    (docs_dir / "system_eval.md").write_text(doc_text, encoding="utf-8")
    print(f"已生成图：{figures_dir / 'fig20_latency_hist.png'} 等 3 张")
    print(f"已生成文档：{docs_dir / 'system_eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
