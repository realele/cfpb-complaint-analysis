#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T5 证据图：CLI 批量通路的两张图 + 两份 CSV（全部数字来自真实运行）。

回答两个具体问题（作业要求"每张图回答一个具体问题"，没有解释的图不做）：

  图 13  ``figures/fig13_cli_status_mix.png``
         **批量接口在真实投诉上给出的三档结论是什么配比，为什么 warning 档几乎不出现？**
         做法：从 ``data/train.parquet`` 抽 2,000 行真实记录（种子 42）写成 JSONL，整个文件过一遍
         ``python src/cli.py batch``，统计输出文件里每行的 ``status``；右图再画这些行的
         ``confidence.max_probability`` 分布并标出 τ=0.5，解释左图的配比从哪来。
         为什么关心：阶段四的立身之本是"系统可靠性"，而三档输出只有在真实数据上跑过才知道它的
         分布——如果一个档位在真实数据上恒为 0，报告里就不能拿它当卖点。

  图 14  ``figures/fig14_cli_batch_timing.png``
         **批量跑 N 行要多久？固定启动开销与单行成本各占多少？**
         做法：同一份 2,000 行输入，分别用 ``--max-rows 100/500/1000/2000`` 跑 3 次，量墙钟时间，
         做一次线性拟合，读出截距（≈ 进程启动 + 导入 + 加载产物）与斜率（≈ 单行预测成本）。
         为什么关心：这决定"能不能 for 循环调 predict"，也是接口文档 §7.2「单进程」限制的定量依据。

产物：
  ``figures/fig13_cli_status_mix.png``
  ``figures/fig14_cli_batch_timing.png``
  ``data/cli_status_distribution.csv``   图 13 的数据源（status, count, share）
  ``data/cli_batch_evidence.csv``        图 14 的数据源（n_rows, repeat, wall_seconds, ... 汇总计数）

纪律：只读 ``data/train.parquet``（**不读 test.parquet**，禁止事项）；不重训；不改任何阈值；
所有时间都是本机实测，跑不同机器数字会变，故 CSV 与图注都写明采集环境。

运行::

    python scripts_dev/make_cli_figs.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
CLI = SRC / "cli.py"

WORK = DATA / "cli_bench"          # 中间文件目录（data/ 已 gitignore）
SAMPLE_JSONL = WORK / "input_2000.jsonl"

N_ROWS = 2000
SIZES = (100, 500, 1000, 2000)
REPEATS = 3
SEED = 42

STATUSES = ["ok", "warning", "rejected"]
STATUS_NAMES = {"ok": "ok", "warning": "warning（低置信度）", "rejected": "rejected（拒绝）"}
STATUS_COLORS = {"ok": "#2e7d6e", "warning": "#b5894a", "rejected": "#b00020"}


# --------------------------------------------------------------------------- #
# 0. 造输入：从 train.parquet 抽真实行（只读 5 个特征列）
# --------------------------------------------------------------------------- #

def build_sample() -> pd.DataFrame:
    if not (DATA / "train.parquet").exists():
        raise SystemExit("data/train.parquet 不存在：先跑 src/split_temporal.py")

    import pyarrow.parquet as pq

    features = ["Product", "Issue", "Company", "State", "Submitted via"]
    frame = pq.ParquetFile(DATA / "train.parquet").read_row_group(0, columns=features).to_pandas()
    if len(frame) < N_ROWS:
        raise SystemExit(f"第一个 row group 只有 {len(frame)} 行，不够 {N_ROWS}")
    sample = frame.sample(n=N_ROWS, random_state=SEED).reset_index(drop=True)

    WORK.mkdir(parents=True, exist_ok=True)
    with SAMPLE_JSONL.open("w", encoding="utf-8", newline="\n") as handle:
        for record in sample.to_dict(orient="records"):
            handle.write(json.dumps({k: (None if pd.isna(v) else str(v)) for k, v in record.items()},
                                    ensure_ascii=False) + "\n")
    return sample


# --------------------------------------------------------------------------- #
# 1. 跑批 + 计时
# --------------------------------------------------------------------------- #

def run_batch(n_rows: int, out_path: Path) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(CLI), "batch",
         "--input", str(SAMPLE_JSONL), "--output", str(out_path),
         "--max-rows", str(n_rows)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    wall = time.perf_counter() - t0
    if proc.returncode not in (0, 1):
        raise SystemExit(f"batch 失败（退出码 {proc.returncode}）：{proc.stderr}")

    summary = next((line for line in proc.stderr.splitlines() if line.startswith("批处理汇总")), "")
    counts = {"ok": 0, "warning": 0, "rejected": 0}
    for part in summary.replace("批处理汇总：", "").split():
        key, _, value = part.partition("=")
        if key in counts:
            counts[key] = int(value)
    return {"n_rows": n_rows, "wall_seconds": wall, "exit_code": proc.returncode, **counts}


def measure() -> pd.DataFrame:
    rows = []
    for repeat in range(1, REPEATS + 1):
        for n_rows in SIZES:
            out_path = WORK / f"out_{n_rows}_{repeat}.jsonl"
            row = run_batch(n_rows, out_path)
            row["repeat"] = repeat
            rows.append(row)
            print(f"  N={n_rows:<5} repeat={repeat}  {row['wall_seconds']:.2f}s  "
                  f"ok={row['ok']} warning={row['warning']} rejected={row['rejected']}  "
                  f"exit={row['exit_code']}")
    frame = pd.DataFrame(rows)
    frame["rows_per_second"] = frame["n_rows"] / frame["wall_seconds"]
    return frame[["n_rows", "repeat", "wall_seconds", "rows_per_second",
                  "ok", "warning", "rejected", "exit_code"]]


# --------------------------------------------------------------------------- #
# 2. 图 13：真实数据上的三档配比
# --------------------------------------------------------------------------- #

def fig_status_mix(out_path: Path) -> pd.DataFrame:
    results = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    total = len(results)
    counts = {status: sum(1 for r in results if r["status"] == status) for status in STATUSES}
    # 两个"附加信号"：与 status 独立的轴，一并统计（报告里要分开说）
    unseen_any = sum(1 for r in results if r["unseen_fields"])
    review = sum(1 for r in results if r["needs_review"])
    monetary = sum(1 for r in results if r["prediction"] == "Closed with monetary relief")
    max_probs = np.array([r["confidence"]["max_probability"] for r in results
                          if r["confidence"] is not None])
    tau = next(r["confidence"]["tau"] for r in results if r["confidence"] is not None)

    table = pd.DataFrame([
        {"status": status, "count": counts[status], "share": counts[status] / total}
        for status in STATUSES
    ])
    table.to_csv(DATA / "cli_status_distribution.csv", index=False, encoding="utf-8")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5), dpi=150,
                                  gridspec_kw={"width_ratios": [1.0, 1.35]})

    # 左：三档配比
    xs = np.arange(len(STATUSES))
    vals = [counts[s] for s in STATUSES]
    bars = ax.bar(xs, vals, width=0.55, color=[STATUS_COLORS[s] for s in STATUSES],
                  edgecolor="white")
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value + total * 0.02,
                f"{value:,}\n({value / total:.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([STATUS_NAMES[s] for s in STATUSES], fontsize=9)
    ax.set_ylim(0, total * 1.2)
    ax.set_ylabel(f"行数（共 {total:,} 行）")
    ax.set_title("三档输出配比", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.5, 0.72,
            f"未见取值 {unseen_any} 行\n建议复核 {review} 行\n判 monetary {monetary} 行",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.8, color="#555555")

    # 右：最大类概率分布 + τ 线（解释左图为什么 warning 几乎为 0）
    ax2.hist(max_probs, bins=40, range=(0, 1), color="#2e6e8e", alpha=0.85,
             edgecolor="white", linewidth=0.4)
    ax2.axvline(tau, ls="--", lw=1.3, color="#b00020")
    below = int((max_probs < tau).sum())
    ax2.text(tau - 0.015, ax2.get_ylim()[1] * 0.92,
             f"τ={tau:g}（占位）\n低于 τ：{below} 行（{below / total:.2%}）",
             ha="right", va="top", fontsize=8, color="#b00020")
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("confidence.max_probability")
    ax2.set_ylabel("行数")
    ax2.set_title("最大类概率分布（决定是否进 warning 档）", fontsize=10.5)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"CLI 批量通路在真实投诉上的输出（data/train.parquet 抽样 {total:,} 行，seed={SEED}）",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "fig13_cli_status_mix.png")
    plt.close(fig)
    return table.assign(unseen_any=unseen_any, needs_review=review, monetary=monetary,
                        total=total, below_tau=below)


# --------------------------------------------------------------------------- #
# 3. 图 14：耗时 vs 行数
# --------------------------------------------------------------------------- #

def fig_timing(evidence: pd.DataFrame) -> tuple[float, float]:
    grouped = evidence.groupby("n_rows")["wall_seconds"].median()
    sizes = grouped.index.to_numpy(dtype=float)
    walls = grouped.to_numpy()
    slope, intercept = np.polyfit(sizes, walls, 1)   # 秒/行，秒

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    ax.scatter(evidence["n_rows"], evidence["wall_seconds"], s=26, color="#9db2bf",
               edgecolor="#5b6b73", linewidth=0.6, label=f"单次实测（{REPEATS} 次/规模）", zorder=3)
    ax.plot(sizes, grouped.values, "o-", color="#2e6e8e", lw=1.6, ms=5,
            label="中位数", zorder=4)
    grid = np.linspace(0, sizes.max() * 1.02, 50)
    ax.plot(grid, intercept + slope * grid, "--", color="#b00020", lw=1.2,
            label=f"线性拟合：{intercept:.2f}s + {slope * 1000:.1f}ms/行")
    ax.set_xlabel("--max-rows N（行）")
    ax.set_ylabel("墙钟时间（秒）")
    ax.set_title("CLI 批量的固定启动开销与单行成本", fontsize=10.5)
    ax.set_xlim(0, sizes.max() * 1.05)
    ax.set_ylim(0, walls.max() * 1.15)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.annotate(f"截距 {intercept:.2f}s ≈ 进程启动 + 导入 + 加载产物\n"
                f"N=2,000 时启动占比 {intercept / walls[-1]:.0%}",
                xy=(sizes[-1], walls[-1]), xytext=(sizes[-1] * 0.42, walls.max() * 1.02),
                fontsize=7.8, color="#555555",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig14_cli_batch_timing.png")
    plt.close(fig)
    return float(intercept), float(slope)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    print(f"[1/4] 抽样 {N_ROWS} 行 → {SAMPLE_JSONL.relative_to(ROOT)}")
    build_sample()

    print(f"[2/4] 计时：{len(SIZES)} 种规模 × {REPEATS} 次（每次一个独立进程）")
    evidence = measure()
    evidence.to_csv(DATA / "cli_batch_evidence.csv", index=False, encoding="utf-8")

    print("[3/4] 图 13：真实数据的三档配比")
    mix = fig_status_mix(WORK / f"out_{N_ROWS}_{REPEATS}.jsonl")

    print("[4/4] 图 14：耗时 vs 行数")
    intercept, slope = fig_timing(evidence)

    med = evidence.groupby("n_rows")["wall_seconds"].median()
    total = int(mix["total"].iloc[0])
    print("\n=== 读图：fig13_cli_status_mix.png ===")
    print(f"  {total:,} 行真实投诉里 ok {int(mix.loc[mix.status == 'ok', 'count'].iloc[0]):,} 行"
          f"（{mix.loc[mix.status == 'ok', 'share'].iloc[0]:.1%}）、"
          f"warning {int(mix.loc[mix.status == 'warning', 'count'].iloc[0]):,} 行"
          f"（{mix.loc[mix.status == 'warning', 'share'].iloc[0]:.1%}）、"
          f"rejected {int(mix.loc[mix.status == 'rejected', 'count'].iloc[0]):,} 行。")
    print(f"  最大类概率 < τ 的 {int(mix['below_tau'].iloc[0])} 行"
          f"（{mix['below_tau'].iloc[0] / total:.2%}）；含未见取值 {int(mix['unseen_any'].iloc[0])} 行、"
          f"建议复核 {int(mix['needs_review'].iloc[0])} 行、判 monetary {int(mix['monetary'].iloc[0])} 行。")
    print("\n=== 读图：fig14_cli_batch_timing.png ===")
    print(f"  拟合：固定开销 {intercept:.2f}s，单行 {slope * 1000:.1f} ms；"
          f"N={SIZES[0]} 中位 {med.loc[SIZES[0]]:.2f}s、N={SIZES[-1]} 中位 {med.loc[SIZES[-1]]:.2f}s。")
    print(f"  折合吞吐 N={SIZES[-1]}：{SIZES[-1] / med.loc[SIZES[-1]]:.0f} 行/秒。")
    print(f"\nCSV：data/cli_status_distribution.csv、data/cli_batch_evidence.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
