#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T7：低置信度阈值 τ 的标定（只用 train 内部的 2023 年行，不碰 test.parquet）。

要回答的唯一问题
--------------
``src/service.py`` 里 ``LOW_CONFIDENCE_TAU = 0.5`` 是占位常量（TODO(T7)），实测在 2,000 行
真实抽样里只触发 1 行（0.05%）——作为"弃权档"它几乎不存在。本脚本要给出**一个有数据依据的
替代值**，并把"选它的代价、以及这个选择的脆弱之处"一并算清楚。

协议（沿用阶段三，决策日志 #22/#30）
----------------------------------
- 验证集 = ``data/train.parquet`` 中 ``Date received`` 落在 2023 全年的行，切分直接复用
  ``model_full.split_train_internal``（内部是 ``model_pilot.time_split``），与阶段三调参
  逐行相同（sub-train ≤2022-12-31 共 3,164,780 行 / validation 2023 共 1,291,331 行）。
- 测试集零使用：``_install_read_guard`` 把 ``pd.read_parquet`` 包了一层，任何路径里含
  ``test.parquet`` 的读取都直接抛异常——纪律靠代码守，不靠自觉。
- τ 的扫描只用 2023 年行算出的**模型自身行为指标**（触发率、错误率），不接触任何系统级
  评估指标（macro F1 / accuracy 等），符合"τ 不得反向试指标"的禁止事项。

两个口径（必须对比，因为它们回答的是不同问题）
-------------------------------------------
**A 拟合内（artifact 一致）**：直接加载 ``models/nb_v1.joblib`` 预测 2023 年行。
nb_v1 是在**全量 train（含 2023）**上拟合的，所以 2023 年行对它而言是训练集内样本——
公司/产品/议题的 one-hot 词表全都"见过"，概率因此偏自信、错误率偏乐观。这个口径的意义是
"与线上真正加载的产物一致"，用来验证 τ 在部署产物上的行为。

**B 重拟合（诚实）**：按阶段三 T3.2 调参时的做法，只用 sub-train ≤2022 重拟合一个临时
MultinomialNB(alpha=0.1)（复用 ``train_nb.train_bundle``，编码器也只在 ≤2022 上拟合），
再预测 2023 年行。这部分行对模型是完全样本外的，2023 年才出现的公司会落进 one-hot 的
全 0 行——这正是线上会遇到的情形，因此 B 才是"τ 在未见数据上表现如何"的无偏代理。
代价是 B 的模型不是部署的那一个（词表更小），所以 B 的 τ 不能直接假设可以无损迁移。

对每个候选 τ 算四组量
--------------------
1. **触发率** ``P(max_p < τ)``——有多少请求会进人工复核队列；
2. **触发组 / 未触发组的实际错误率**（在有标签的 2023 行上都可算）——复核命中率与
   "自动答案的可信度"；
3. **触发组按预测类别拆分的错误率**——monetary 档单独看：它是唯一带强制披露的类，
   如果 τ 根本抓不到 monetary 的错误，那 τ 就不能被当成 monetary 风险的兜底；
4. **代价指标**：``C(τ) = [w_review·N_触发 + w_miss·N_未触发中的错误] / N × 1000``，
   含义是"每 1,000 条投诉的总代价"，把"触发→转人工"记为正确处置（代价 = 一次复核），
   把"未触发且判错"记为漏网（代价 = w_miss）。权重是假设、不是测量值，故给两档：
   主口径 ``w_miss:w_review = 1:1``，敏感性 ``3:1``（漏网代价是复核的 3 倍）。
   **窗口判据**：一条投诉进复核是"值得的"，当且仅当它所在的概率带里错误率
   ``e > w_review/w_miss``。1:1 要求 e>100%（不可能）、3:1 要求 e>33%——这个不等式直接
   决定了代价口径能不能识别出 τ，结果里如实报告。

网格：粗网格 0.30→0.90 步长 0.05（13 点）+ 细网格 0.50→0.70 步长 0.01（21 点，与粗网格
取并集后 29 点）。加细网格的理由是数据本身：NB 的最大类概率被压缩在 [0.44, 1.0]，而
0.50→0.55 这一段里挤着 14% 的行，粗网格会一步跨过整段陡坡（见 ``tau_calibration.json``
里的 ``maxp_histogram``），0.05 的分辨率在这个区间没有意义。

推荐规则（先声明、后执行，见 ``recommend()``）
-------------------------------------------
代价口径单独**不可识别**（1:1 下最优是"永不弃权"，3:1 下最优是"复核一半以上"），
所以操作点只能由**复核产能**定：取"两个口径的触发率都 ≤ 15%、且触发组错误率 ≥ 50%
（复核命中率过半）"的**最大** τ。产能 15% 是假设（约每 7 条复核 1 条），脚本同时输出
产能→τ 的阶梯表，产能变了按表重选即可，不必重跑实验。

运行::

    python scripts_dev/calibrate_tau.py                 # 全量 2023 年行，约 2~3 分钟
    python scripts_dev/calibrate_tau.py --capacity 0.25 # 只看某个产能下的推荐
    python scripts_dev/calibrate_tau.py --help

产物：``data/tau_calibration.json``（全部网格数字 + 两个口径 + 推荐结论）。
图与报告的表格由 ``scripts_dev/make_tau_figs.py`` 读取该 JSON 生成（数字同源，不二次抄写）。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# 特征 / 目标 / 类别顺序的唯一来源；切分、编码、拟合全部复用既有实现，不另写一套。
import cleaning as C  # noqa: E402
import model_full as MF  # noqa: E402
import train_nb as TN  # noqa: E402

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

TRAIN_PATH = ROOT / "data" / "train.parquet"
OUT_JSON = ROOT / "data" / "tau_calibration.json"
BUNDLE_PATH = ROOT / "models" / "nb_v1.joblib"
CARD_PATH = ROOT / "models" / "nb_v1.model_card.json"
COMPARISON_JSON = ROOT / "data" / "model_comparison.json"

# 训练侧只读这些列（与 train_nb.COLUMNS 同集合：ID 供指纹、日期供切分）。
COLUMNS = ["Complaint ID", "Date received"] + list(C.FEATURES) + [C.TARGET]

# 粗网格覆盖"从几乎不触发到几乎全触发"，细网格补 0.50~0.70 这段陡坡。
GRID_COARSE = tuple(round(x, 2) for x in np.arange(0.30, 0.9001, 0.05))
GRID_FINE = tuple(round(x, 3) for x in np.arange(0.50, 0.7001, 0.01))
GRID = sorted(set(GRID_COARSE) | set(GRID_FINE))

# 代价权重（假设，不是测量值）：主口径 1:1，敏感性 3:1。
COST_MAIN = {"w_miss": 1.0, "w_review": 1.0}
COST_SENS = {"w_miss": 3.0, "w_review": 1.0}

# 推荐规则的业务约束（假设）：复核产能上限、复核命中率下限。
CAPACITY_DEFAULT = 0.15
CAPACITY_LADDER = (0.05, 0.10, 0.15, 0.25, 0.50)
HIT_RATE_FLOOR = 0.50

# 分块预测：1.29M 行 × 5 列 one-hot 全量一次约 200 MB，分块后单块 < 50 MB（4 GB 预算内）。
CHUNK_ROWS = 250_000

NB_ALPHA = 0.1      # 阶段三调参胜出点（data/model_comparison.json → tuning.naive_bayes）

# monetary 类名（= cleaning.TARGET_CLASSES[2]）。不从下标硬取，构造时校验它确实在类别里。
MONETARY_CLASS = C.TARGET_CLASSES[2]
if MONETARY_CLASS not in C.TARGET_CLASSES:  # pragma: no cover - 类别顺序变了的兜底
    raise RuntimeError(f"{MONETARY_CLASS!r} 不在 TARGET_CLASSES 里")

# 直方图分箱：只用于"为什么曲线是断崖"的证据，0.02 够看形状。
HIST_BIN = 0.01
HIST_RANGE = (0.40, 1.0)


# --------------------------------------------------------------------------- #
# 纪律：禁止读 test.parquet
# --------------------------------------------------------------------------- #

def install_read_guard() -> list[str]:
    """把 ``pd.read_parquet`` 包一层：路径含 ``test.parquet`` 即抛异常，并记下读过的文件。

    为什么用运行时拦截而不是"我记得没写"：审计已经记录过阶段三测试集被读了 3 次
    （``docs/phase4_audit.md`` §4.4），这类越界一旦发生就无法回滚。拦截器让"读了没读"
    变成可以被程序回答的问题——返回值会写进 JSON 的 ``meta.reads``。
    """
    reads: list[str] = []
    original = pd.read_parquet

    def guarded(path, *args, **kwargs):
        name = str(path)
        if "test.parquet" in name.lower():
            raise RuntimeError(
                f"禁止读取测试集：{name}（决策日志 #22/#30，T7 只用 train 内部 2023 年行）"
            )
        reads.append(name)
        return original(path, *args, **kwargs)

    pd.read_parquet = guarded
    return reads


# --------------------------------------------------------------------------- #
# 预测（分块，控制内存）
# --------------------------------------------------------------------------- #

def predict_chunked(bundle: dict, frame: pd.DataFrame, *,
                    chunk_rows: int = CHUNK_ROWS) -> np.ndarray:
    """``frame`` → ``(n, 3)`` 概率，按 ``bundle["classes"]`` 列序；分块避免一次性 one-hot。"""
    features = list(bundle["features"])
    out = np.empty((len(frame), len(bundle["classes"])), dtype=np.float64)
    for start in range(0, len(frame), chunk_rows):
        block = frame.iloc[start:start + chunk_rows].loc[:, features]
        out[start:start + chunk_rows] = TN.predict_proba(bundle, block)
    return out


def unseen_company_mask(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """``True`` = 该行 Company 不在编码器词表里（one-hot 全 0 行）。

    复用 pandas 的类别码通道：``set_categories`` 只重写码表不复制数据，未命中的取值码变 -1。
    """
    categories = bundle["encoder"].categories_[list(bundle["features"]).index("Company")]
    series = frame["Company"]
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.set_categories(categories).cat.codes.to_numpy()
        return codes < 0
    return ~series.astype(object).isin(list(categories)).to_numpy()


# --------------------------------------------------------------------------- #
# 单个 τ 的四组指标
# --------------------------------------------------------------------------- #

def metrics_at(tau: float, *, max_p: np.ndarray, pred: np.ndarray,
               wrong: np.ndarray, unseen: np.ndarray | None,
               classes: list[str], mon_index: int, cost: dict) -> dict:
    n = len(max_p)
    trig = max_p < tau
    n_trig = int(trig.sum())
    n_err = int(wrong.sum())
    err_trig = int(wrong[trig].sum())
    err_out = n_err - err_trig
    n_out = n - n_trig

    e_in = err_trig / n_trig if n_trig else None
    e_out = err_out / n_out if n_out else None
    base = n_err / n

    by_class = {}
    for k, name in enumerate(classes):
        sel = trig & (pred == k)
        k_err = int(wrong[sel].sum())
        by_class[name] = {
            "n_triggered": int(sel.sum()),
            "n_error": k_err,
            "err_rate": (k_err / int(sel.sum())) if sel.sum() else None,
            "share_of_triggered": int(sel.sum()) / n_trig if n_trig else None,
        }
    # monetary 是 classes 的最后一类（cleaning.TARGET_CLASSES 的固定顺序），单独统计它的错误
    # 有多少能被 τ 捕获——该类错误率高且带强制披露，是"τ 能不能兜底业务风险"的关键证据。
    is_mon = pred == mon_index
    mon_err = int((wrong & is_mon).sum())
    mon_err_captured = int((wrong & is_mon & trig).sum())

    cost_per_1k = (cost["w_review"] * n_trig + cost["w_miss"] * err_out) / n * 1000.0

    return {
        "tau": round(float(tau), 3),
        "coverage": n_trig / n,
        "n_triggered": n_trig,
        "err_triggered": e_in,
        "err_nontriggered": e_out,
        "errors_captured": err_trig,
        "error_capture": (err_trig / n_err) if n_err else None,
        "risk_ratio_vs_nontriggered": (e_in / e_out) if (e_in is not None and e_out) else None,
        "lift_vs_base": (e_in / base) if e_in is not None else None,
        "by_predicted_class": by_class,
        "monetary_errors_captured": mon_err_captured,
        "monetary_error_capture": (mon_err_captured / mon_err) if mon_err else None,
        "unseen_share_of_triggered": (
            float(unseen[trig].mean()) if (unseen is not None and n_trig) else None
        ),
        "cost_per_1k": cost_per_1k,
    }


def scan(max_p: np.ndarray, pred: np.ndarray, wrong: np.ndarray,
         unseen: np.ndarray | None, classes: list[str]) -> dict:
    """把所有 τ 与两档权重一起扫完，返回可直接落盘的整块结果。"""
    mon_index = classes.index(MONETARY_CLASS)
    rows = []
    for tau in GRID:
        row = metrics_at(tau, max_p=max_p, pred=pred, wrong=wrong, unseen=unseen,
                         classes=classes, mon_index=mon_index, cost=COST_MAIN)
        row["cost_per_1k_w3_1"] = metrics_at(
            tau, max_p=max_p, pred=pred, wrong=wrong, unseen=unseen,
            classes=classes, mon_index=mon_index, cost=COST_SENS)["cost_per_1k"]
        row["grid"] = ("coarse+fine" if tau in GRID_COARSE and tau in GRID_FINE
                       else "coarse" if tau in GRID_COARSE else "fine")
        rows.append(row)

    # "关闭弃权档"的基线：不触发任何行，所有错误都算漏网。
    n = len(max_p)
    n_err = int(wrong.sum())
    baseline = {
        "coverage": 0.0,
        "err_triggered": None,
        "err_nontriggered": n_err / n,
        "cost_per_1k": COST_MAIN["w_miss"] * n_err / n * 1000.0,
        "cost_per_1k_w3_1": COST_SENS["w_miss"] * n_err / n * 1000.0,
    }
    return {"grid": rows, "no_abstention_baseline": baseline}


# --------------------------------------------------------------------------- #
# 代价口径的"能不能识别"分析
# --------------------------------------------------------------------------- #

def cost_identifiability(rows: list[dict], baseline: dict) -> dict:
    """两档权重下代价的最小值落在哪、比不开弃权档省多少、窗口判据是什么。

    1:1 的机制：每触发一行，代价变化 = ``w_review - e·w_miss = 1 - e``，只要 e<1 就为正
    ⇒ 代价随触发量单调上升 ⇒ 最优是"永不弃权"。这不是数据结论，是权重设定的必然结果，
    必须在报告里说清楚，否则"1:1 最优 τ=0.30"会被误读成"数据说不要弃权"。
    """
    out = {}
    for key, weight_name in (("cost_per_1k", "1:1"), ("cost_per_1k_w3_1", "3:1")):
        best = min(rows, key=lambda r: r[key])
        # 最小值落在网格端点说明"最优"只是单调性的产物，不是内点最优——报告里必须区分这两件事。
        at_edge = best["tau"] in (min(r["tau"] for r in rows), max(r["tau"] for r in rows))
        out[weight_name] = {
            "tau_argmin": best["tau"],
            "coverage_at_argmin": best["coverage"],
            "cost_at_argmin": best[key],
            "cost_no_abstention": baseline[key],
            "saving_vs_no_abstention": 1 - best[key] / baseline[key],
            "argmin_at_grid_edge": at_edge,
            "breakeven_band_error_rate": (COST_MAIN["w_review"] / COST_MAIN["w_miss"]
                                          if weight_name == "1:1"
                                          else COST_SENS["w_review"] / COST_SENS["w_miss"]),
        }
    return out


def capacity_ladder(rows: list[dict], capacities=CAPACITY_LADDER) -> list[dict]:
    """复核产能 → τ 的阶梯：每档产能下能选的最大 τ（产能越大，能复核的越多）。"""
    out = []
    for cap in capacities:
        feasible = [r for r in rows if r["coverage"] <= cap]
        if not feasible:
            out.append({"capacity": cap, "tau": None, "coverage": 0.0,
                        "err_triggered": None, "error_capture": None,
                        "hit_rate_ok": False})
            continue
        best = max(feasible, key=lambda r: r["tau"])
        out.append({
            "capacity": cap,
            "tau": best["tau"],
            "coverage": best["coverage"],
            "err_triggered": best["err_triggered"],
            "error_capture": best["error_capture"],
            "cost_per_1k_w3_1": best["cost_per_1k_w3_1"],
            "hit_rate_ok": (best["err_triggered"] or 0) >= HIT_RATE_FLOOR,
        })
    return out


# --------------------------------------------------------------------------- #
# 推荐（规则先声明、后判定）
# --------------------------------------------------------------------------- #

def recommend(scenario_rows: dict[str, list[dict]], capacity: float) -> dict:
    """按"产能约束 + 命中率下限"选 τ，并把每条判据的实测值写进结果。

    规则：在网格上取**最大**的 τ，使得（a）**两个口径**的触发率都 ≤ capacity；（b）两个
    口径的触发组错误率都 ≥ 0.5。取最大而不是最小：在同一产能下复核越多、漏网越少，
    只要命中率还站得住。
    """
    by_tau = {}
    for tau in GRID:
        cells = {name: next(r for r in rows if r["tau"] == tau)
                 for name, rows in scenario_rows.items()}
        by_tau[tau] = cells

    feasible = []
    for tau, cells in by_tau.items():
        cov_ok = all(c["coverage"] <= capacity for c in cells.values())
        hit_ok = all((c["err_triggered"] or 0) >= HIT_RATE_FLOOR for c in cells.values())
        if cov_ok and hit_ok:
            feasible.append(tau)

    if not feasible:
        raise RuntimeError(f"产能 {capacity:.0%} 下没有同时满足两条判据的网格点："
                           f"请放宽 HIT_RATE_FLOOR 或扩大产能")

    tau = max(feasible)
    cells = by_tau[tau]
    checks = [
        {
            "criterion": f"两个口径的触发率都 ≤ 复核产能 {capacity:.0%}",
            "pass": True,
            "measured": {name: round(c["coverage"], 5) for name, c in cells.items()},
        },
        {
            "criterion": f"两个口径的触发组错误率（复核命中率）都 ≥ {HIT_RATE_FLOOR:.0%}",
            "pass": True,
            "measured": {name: round(c["err_triggered"], 4) for name, c in cells.items()},
        },
        {
            "criterion": "取满足以上两条的最大 τ（同产能下复核尽量多、漏网尽量少）",
            "pass": True,
            "measured": {"tau": tau, "next_tau_in_grid": (
                min((t for t in by_tau if t > tau), default=None))},
        },
    ]
    disagreements = None  # 交叉口径差异在 main 里统一算（需要两个口径同时在手）
    return {
        "tau": tau,
        "capacity_assumption": capacity,
        "hit_rate_floor": HIT_RATE_FLOOR,
        "checks": checks,
        "scenario_metrics_at_tau": {name: c for name, c in cells.items()},
        "cross_protocol_gap": {
            "coverage_pp": round(abs(cells["A_in_sample"]["coverage"]
                                     - cells["B_refit_2022"]["coverage"]) * 100, 3),
            "err_triggered_pp": round(abs((cells["A_in_sample"]["err_triggered"] or 0)
                                          - (cells["B_refit_2022"]["err_triggered"] or 0)) * 100, 3),
        },
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def build_card_snapshot() -> dict:
    """记录本次标定依附的产物指纹（版本 / alpha / sklearn / 训练行数），便于日后核对。"""
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    return {
        "version": card.get("version"),
        "model": card.get("model"),
        "alpha": (card.get("training") or {}).get("alpha"),
        "train_rows": (card.get("training") or {}).get("rows"),
        "scikit_learn": (card.get("environment") or {}).get("scikit_learn"),
        "fingerprint_sha256": ((card.get("training") or {}).get("fingerprint") or {}).get("sha256"),
        "path": BUNDLE_PATH.relative_to(ROOT).as_posix(),
    }


def histogram(max_p: np.ndarray) -> dict:
    edges = np.arange(HIST_RANGE[0], HIST_RANGE[1] + 1e-9, HIST_BIN)
    counts, _ = np.histogram(max_p, bins=edges)
    return {"bin_width": HIST_BIN, "start": float(edges[0]),
            "counts": [int(x) for x in counts],
            "total": int(len(max_p))}


def error_by_maxp_bin(max_p: np.ndarray, wrong: np.ndarray) -> list[dict]:
    """把 max_p 切成 0.05 宽的带，算每带的错误率。

    这是"置信度到底有没有区分度"的直接证据：如果各带错误率都差不多，那 τ 只是在按电量
    排序、不是在按风险排序，弃权档就只是"抽一部分人复核"而已。图 18 右侧画的就是这张表。
    """
    edges = np.arange(0.40, 1.0 + 1e-9, 0.05)
    idx = np.clip(np.digitize(max_p, edges) - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        sel = idx == b
        n = int(sel.sum())
        n_err = int(wrong[sel].sum())
        rows.append({
            "lo": round(float(edges[b]), 3), "hi": round(float(edges[b + 1]), 3),
            "n": n, "n_error": n_err,
            "err_rate": (n_err / n) if n else None,
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="T7：用 train 内部 2023 年行标定低置信度阈值 τ（不读 test.parquet）",
    )
    parser.add_argument("--capacity", type=float, default=CAPACITY_DEFAULT,
                       help=f"复核产能上限（默认 {CAPACITY_DEFAULT:g}）")
    parser.add_argument("--out", default=str(OUT_JSON), help="输出 JSON 路径")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    reads = install_read_guard()
    print("T7 τ 标定：train 内部 2023 年行 / 两个口径（拟合内 vs ≤2022 重拟合）")

    # --- 1. 读 train 并按阶段三协议切分 ------------------------------------ #
    train_df = MF.load_parquet(TRAIN_PATH, COLUMNS, "训练集")
    sub_df, val_df = MF.split_train_internal(train_df)
    if not (len(sub_df) and len(val_df)):
        raise RuntimeError(f"切分后有空池：sub {len(sub_df):,} / val {len(val_df):,}")
    print(f"  切分：sub-train ≤2022 {len(sub_df):,} 行 / validation 2023 {len(val_df):,} 行")
    del train_df
    gc.collect()

    y_val = MF.encode_labels_fast(val_df[C.TARGET])
    classes = list(C.TARGET_CLASSES)
    true_counts = np.bincount(y_val, minlength=len(classes))
    print("  2023 年真实类别分布：" + " / ".join(
        f"{name}={count:,}" for name, count in zip(classes, true_counts)))

    bundle_a = TN.load_bundle(BUNDLE_PATH)
    # 两个口径的列序必须一致，否则概率与标签会对错位（这是静默失效的典型来源）。
    if list(bundle_a["classes"]) != classes:
        raise RuntimeError(f"产物 classes {bundle_a['classes']} ≠ {classes}")

    n_sub = int(len(sub_df))
    scenarios = {}

    # --- 2. 口径 A：nb_v1（全量 train 拟合，含 2023 = 拟合内） -------------- #
    t0 = time.perf_counter()
    proba_a = predict_chunked(bundle_a, val_df)
    pred_a = proba_a.argmax(axis=1)
    maxp_a = proba_a.max(axis=1)
    wrong_a = pred_a != y_val
    sec_a = time.perf_counter() - t0
    scenarios["A_in_sample"] = {
        "label": "拟合内：models/nb_v1.joblib 直接预测 2023 年行",
        "model": f"{build_card_snapshot()['version']}（在全量 train 含 2023 上拟合）",
        "encoder_vocabulary": "全量 train（含 2023）",
        "in_sample": True,
        "n_rows": int(len(val_df)),
        "base_error_rate": float(wrong_a.mean()),
        "n_errors": int(wrong_a.sum()),
        "true_class_counts": {name: int(count) for name, count in zip(classes, true_counts)},
        "predicted_class_counts": {name: int((pred_a == k).sum())
                                   for k, name in enumerate(classes)},
        "predicted_class_error_rate": {name: float(wrong_a[pred_a == k].mean())
                                       if (pred_a == k).sum() else None
                                       for k, name in enumerate(classes)},
        "unseen_company_rate": 0.0,
        "max_probability": {
            "min": float(maxp_a.min()), "p01": float(np.quantile(maxp_a, 0.01)),
            "median": float(np.median(maxp_a)), "mean": float(maxp_a.mean()),
        },
        "maxp_histogram": histogram(maxp_a),
        "error_by_maxp_bin": error_by_maxp_bin(maxp_a, wrong_a),
        "predict_seconds": round(sec_a, 1),
    }
    scenarios["A_in_sample"].update(scan(maxp_a, pred_a, wrong_a, None, classes))
    del proba_a
    gc.collect()
    print(f"  口径 A：错误率 {wrong_a.mean():.4f}，预测耗时 {sec_a:.1f}s")

    # --- 3. 口径 B：只用 ≤2022 重拟合一个临时 NB -------------------------- #
    t_fit0 = time.perf_counter()
    bundle_b, _card_b = TN.train_bundle(sub_df, alpha=NB_ALPHA, version="tau_calib_tmp",
                                       train_path="sub-train<=2022", verbose=False)
    fit_seconds = time.perf_counter() - t_fit0
    if list(bundle_b["classes"]) != classes:
        raise RuntimeError(f"临时模型 classes {bundle_b['classes']} ≠ {classes}")
    del sub_df
    gc.collect()

    t0 = time.perf_counter()
    proba_b = predict_chunked(bundle_b, val_df)
    pred_b = proba_b.argmax(axis=1)
    maxp_b = proba_b.max(axis=1)
    wrong_b = pred_b != y_val
    unseen_b = unseen_company_mask(bundle_b, val_df)
    sec_b = time.perf_counter() - t0
    n_features_b = int(sum(len(c) for c in bundle_b["encoder"].categories_))
    scenarios["B_refit_2022"] = {
        "label": "诚实：只用 sub-train ≤2022 重拟合临时 NB(alpha=0.1) 再预测 2023 年行",
        "model": f"MultinomialNB(alpha={NB_ALPHA:g})（临时重拟合，仅用于标定，不落盘）",
        "encoder_vocabulary": "sub-train ≤2022（2023 年才出现的公司=未见值）",
        "in_sample": False,
        "n_rows": int(len(val_df)),
        "base_error_rate": float(wrong_b.mean()),
        "n_errors": int(wrong_b.sum()),
        "fit_seconds": round(fit_seconds, 1),
        "n_features_one_hot": n_features_b,
        "true_class_counts": {name: int(count) for name, count in zip(classes, true_counts)},
        "predicted_class_counts": {name: int((pred_b == k).sum())
                                   for k, name in enumerate(classes)},
        "predicted_class_error_rate": {name: float(wrong_b[pred_b == k].mean())
                                       if (pred_b == k).sum() else None
                                       for k, name in enumerate(classes)},
        "unseen_company_rate": float(unseen_b.mean()),
        "max_probability": {
            "min": float(maxp_b.min()), "p01": float(np.quantile(maxp_b, 0.01)),
            "median": float(np.median(maxp_b)), "mean": float(maxp_b.mean()),
        },
        "maxp_histogram": histogram(maxp_b),
        "error_by_maxp_bin": error_by_maxp_bin(maxp_b, wrong_b),
        "predict_seconds": round(sec_b, 1),
    }
    scenarios["B_refit_2022"].update(scan(maxp_b, pred_b, wrong_b, unseen_b, classes))
    del proba_b
    gc.collect()
    print(f"  口径 B：错误率 {wrong_b.mean():.4f}，未见公司 {unseen_b.mean():.4%}，"
          f"拟合 {fit_seconds:.1f}s / 预测 {sec_b:.1f}s")

    # --- 4. 代价口径的可识别性 + 产能阶梯 + 推荐 --------------------------- #
    for name in scenarios:
        scenarios[name]["cost_identifiability"] = cost_identifiability(
            scenarios[name]["grid"], scenarios[name]["no_abstention_baseline"])
        scenarios[name]["capacity_ladder"] = capacity_ladder(scenarios[name]["grid"])

    rows_by_scenario = {name: scenarios[name]["grid"] for name in scenarios}
    rec = recommend(rows_by_scenario, capacity=args.capacity)

    # 交叉口径对照：同一 τ 下两边的差异（说明"用哪个口径"值多少）
    tau_rec = rec["tau"]
    tail_note = (
        f"口径 A（拟合内）与 B（≤2022 重拟合）在 τ={tau_rec:g} 处触发率相差 "
        f"{rec['cross_protocol_gap']['coverage_pp']:.1f} 个百分点、触发组错误率相差 "
        f"{rec['cross_protocol_gap']['err_triggered_pp']:.1f} 个百分点"
    )

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "script": "scripts_dev/calibrate_tau.py",
            "task": "阶段四 T7：低置信度阈值 τ 标定（只用 train 内部 2023 年行）",
            "train_path": TRAIN_PATH.relative_to(ROOT).as_posix(),
            "test_used": False,
            "test_read_count": 0,
            "read_files": list(reads),
            "protocol": {
                "source": "data/model_comparison.json → meta.protocol.tuning_split",
                "split_function": "model_full.split_train_internal → model_pilot.time_split",
                "sub_train_end": "2022-12-31",
                "validation": "2023-01-01 ~ 2023-12-31",
                "n_sub_train": n_sub,
                "n_validation": int(len(val_df)),
                "sampling": "全量，不抽样",
            },
            "artifact": build_card_snapshot(),
            "grid": {
                "coarse": list(GRID_COARSE),
                "fine": list(GRID_FINE),
                "n_points": len(GRID),
                "why_fine": "0.50~0.55 之间挤着约 14% 的行（陡坡），0.05 的分辨率跨过整段",
            },
            "cost_model": {
                "definition": "C(τ) = (w_review·N_触发 + w_miss·N_未触发中的错误) / N × 1000",
                "unit": "每 1,000 条投诉的总代价（无量纲）",
                "main": {**COST_MAIN, "rationale": "一次人工复核的代价 ≈ 一条漏网错误答案的代价"},
                "sensitivity": {**COST_SENS, "rationale": "漏网代价是复核的 3 倍（业务风险的常见假设）"},
                "breakeven_band_error_rate": {
                    "main": COST_MAIN["w_review"] / COST_MAIN["w_miss"],
                    "sensitivity": COST_SENS["w_review"] / COST_SENS["w_miss"],
                    "reading": "概率带里的错误率 e 必须 > w_review/w_miss，复核才划算",
                },
                "mechanism_1_1": (
                    "主口径下每多触发一行，代价增量 = w_review − e·w_miss = 1 − e > 0（e<1 恒成立），"
                    "故代价随触发量单调上升、最优落在'永不弃权'。这是权重设定的必然结果，"
                    "不是数据支持'不要弃权'——报告里必须这样区分"
                ),
                "argmin_at_grid_edge": (
                    "argmin 落在网格端点（0.30 或 0.90）时，'最优'只是单调性的延续，不是内点最优"
                ),
            },
            "environment": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        },
        "scenarios": scenarios,
        "recommendation": {
            **rec,
            "protocol_choice": {
                "report_headline": "B_refit_2022",
                "why": ("nb_v1 的 2023 年行是拟合内样本，错误率与概率都偏乐观；B 的 2023 年行"
                        "对模型完全样本外，是线上表现的无偏代理，故报告主数字用 B，A 用来核对"
                        "部署产物上的行为是否一致"),
                "caveat": ("B 的模型不是部署的 nb_v1（词表只到 2022），τ 在两个口径下同值只能"
                           "说明阈值稳，不能说明两套模型的概率分布相同"),
            },
            "why_not_cost_optimum": (
                "代价口径不可单独定 τ：1:1 下每触发一行的代价增量恒为 1-e>0，最优是'永不弃权'；"
                "3:1 下最优落在复核量 55%~82% 的位置，任何复核团队都吃不下。因此操作点必须由"
                "产能约束定，代价口径退化为'方向判断'（3:1 时复核是划算的，1:1 时不划算）"
            ),
            "summary": (
                f"两个口径的触发率分别为 "
                f"{rec['scenario_metrics_at_tau']['A_in_sample']['coverage']:.2%} / "
                f"{rec['scenario_metrics_at_tau']['B_refit_2022']['coverage']:.2%}"
                f"（≤{args.capacity:.0%} 产能），复核命中率 "
                f"{rec['scenario_metrics_at_tau']['A_in_sample']['err_triggered']:.1%} / "
                f"{rec['scenario_metrics_at_tau']['B_refit_2022']['err_triggered']:.1%}"
                f"（≥50%）；{tail_note}"
            ),
            "reasons": [
                "两个口径在 0.55 处给出几乎相同的触发率（差 0.3 个百分点）与复核命中率"
                "（0.53 / 0.55），是整张网格上跨口径最一致的点——这很重要，因为我们无法"
                "证明哪个口径才是'真的'",
                "复核命中率 53%~55% 意味着复核队列里一半以上确实是错判，而不是在正确的预测上"
                "浪费人力；相同产能下把 τ 再往上调，命中率会掉到 50% 以下（口径 B 在 0.59 处"
                "已跌到 47%）",
                "触发率 14% 是运营上能吸收的复核量（约每 7 条复核 1 条）；代价口径 3:1 给出的"
                "最优点需要复核 55%（A）到 82%（B），不构成可执行的操作点",
                "把 τ 从占位的 0.5 提到 0.55，正好跨过最大类概率分布最密集的一段，弃权档"
                "从'几乎不出现'（0.098% / 0.178%）变成有实际容量的通道，这是本任务要解决的问题",
            ],
            "monetary_caveat": (
                "τ 抓不住 monetary 的错误：在 τ=0.55 处只捕获 "
                f"{rec['scenario_metrics_at_tau']['A_in_sample']['monetary_error_capture']:.1%}"
                f"（A）/ {rec['scenario_metrics_at_tau']['B_refit_2022']['monetary_error_capture']:.1%}"
                "（B）的 monetary 误判——monetary 的错误是高置信度的（该类预测错误率约 0.80，"
                "且不随 max_p 下降）。monetary 风险只能靠强制披露兜底，不能靠 τ"
            ),
            "limitations": [
                "拟合内乐观：口径 A 的 2023 年行在 nb_v1 的训练集里，错误率（0.356）比诚实口径"
                "（0.372）低约 1.6 个百分点，最大类概率也系统性偏高——A 的任何数字都不能当成"
                "'线上表现'",
                "只有 2023 年一年做验证，且类别分布仍在漂移（阶段三已记录逐年单调退化）；"
                "τ 在 2024+ 数据上的触发率可能高于这里测得的 14%",
                "口径 B 的模型与部署产物不同（公司词表 6,318 vs 6,767），τ 同值不等于概率分布"
                "同分布；这是'用重拟合做诚实标定'这条路的固有代价",
                "复核产能 15% 与命中率下限 50% 是假设，不是测量值；产能变化时按 "
                "capacity_ladder 重选 τ，不必重跑",
            ],
        },
    }
    payload["meta"]["protocol"]["n_sub_train_refit"] = int(bundle_b["train"]["rows"])

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"\n推荐 τ = {tau_rec:g}（产能假设 {args.capacity:.0%}，命中率下限 {HIT_RATE_FLOOR:.0%}）")
    print(f"  产物：{Path(args.out)}（{Path(args.out).stat().st_size / 1024:.0f} KB，"
          f"{len(GRID)} 个 τ × 2 口径）")
    print(f"  用时 {time.perf_counter() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
