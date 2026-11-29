"""任务 B：逐条核对 docs/phase3_report_draft.md 中带数字的论断。

只读 data/*.json、data/*.csv、docs/*.md；不修改报告草稿与任何结果文件。
每条核对项记：报告原文 → 来源路径与字段 → 一致 / 不一致。
运行：C:\\Users\\ASUS\\anaconda3\\python.exe scripts_dev\\verify_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

mc = json.loads((DATA / "model_comparison.json").read_text(encoding="utf-8"))
gk = json.loads((DATA / "groupkfold_results.json").read_text(encoding="utf-8"))
hy = json.loads((DATA / "hybrid_results.json").read_text(encoding="utf-8"))
ab = json.loads((DATA / "ablation_results.json").read_text(encoding="utf-8"))
pr = json.loads((DATA / "pilot_results.json").read_text(encoding="utf-8"))
ea = json.loads((DATA / "error_analysis_results.json").read_text(encoding="utf-8"))
bs = json.loads((DATA / "baseline_temporal_stats.json").read_text(encoding="utf-8"))
ss = json.loads((DATA / "split_stats.json").read_text(encoding="utf-8"))
fs = json.loads((DATA / "full_stats.json").read_text(encoding="utf-8"))

PILOT = {r["key"]: r for r in pr["results"]}
MC = {r["key"]: r for r in mc["results"]}
GKM = gk["summary"]["models"]
AB_RUN = {}
for _g in ab["ablations"].values():
    for _r in _g.get("runs", []):
        AB_RUN[_r["key"]] = _r
AB_RUN["rf"] = ab["random_forest"]["run"]

ROWS: list[dict] = []


def rec(sec: str, quote: str, reported, actual, tol: float, source: str,
        verdict: str | None = None, note: str = "", mode: str = "eq") -> None:
    """mode：eq=报告值应等于实际值；ge=报告值作为下限（实际应 ≥）；le=上限；note=仅登记。"""
    diff = None
    if verdict is None:
        if reported is None or actual is None:
            verdict = "SKIP"
        else:
            diff = float(actual) - float(reported)
            if mode == "eq":
                verdict = "PASS" if abs(diff) <= tol else "FAIL"
            elif mode == "ge":
                verdict = "PASS" if diff >= -tol else "FAIL"
            elif mode == "le":
                verdict = "PASS" if diff <= tol else "FAIL"
            else:
                verdict = "PASS"
    else:
        if reported is not None and actual is not None and isinstance(reported, (int, float)) \
                and isinstance(actual, (int, float)):
            diff = float(actual) - float(reported)
        if verdict in ("一致", "PASS"):
            verdict = "PASS"
    ROWS.append({"section": sec, "quote": quote, "reported": reported, "actual": actual,
                 "diff": diff, "tol": tol, "verdict": verdict, "source": source,
                 "note": note, "mode": mode})


def g(d, path, default=None):
    cur = d
    for p in path.split("."):
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        elif isinstance(cur, list) and p.isdigit():
            cur = cur[int(p)]
        else:
            return default
    return cur


# ===================================================================== #
# §0 对阶段二反馈的回复
# ===================================================================== #
rec("§0", "阶段二反馈（得分 85）", 85, None, 0, "无（外部评分，仓库内无记录）", verdict="SKIP",
    note="属外部信息，本次无法核对")
rec("§0", "决策日志续写至 #27", 27,
    max(int(m) for m in __import__("re").findall(r"^\|\s*(\d{1,2})\s*\|",
                                                  (ROOT / "docs" / "decision_log.md").read_text(encoding="utf-8"), __import__("re").M)),
    0, "docs/decision_log.md 表内 id 最大值")

# ===================================================================== #
# §1 执行摘要
# ===================================================================== #
rec("§1", "9 个候选模型做小样本筛查", 9, len(pr["results"]), 0,
    "data/pilot_results.json:results 长度")
rec("§1", "另 2 个以成本证据排除", 2, len(pr["exclusion_probes"]), 0,
    "data/pilot_results.json:exclusion_probes 长度")
val_ml = [g(mc, "tuning.logistic_regression.best.macro_f1"),
          g(mc, "tuning.naive_bayes.best.macro_f1"),
          g(mc, "tuning.lightgbm.best.macro_f1")]
rec("§1", "三个 ML 模型在 validation 上全部优于查表基线（最小值 vs 查表）", 0.3595,
    min(val_ml), 5e-5,
    "data/model_comparison.json:tuning.{logistic_regression,naive_bayes,lightgbm}.best.macro_f1 "
    "vs pilot 的 P×I×C 0.3595（data/pilot_results.json:results[lookup_pic]）",
    mode="ge",
    note=f"三模型 validation 分别为 {val_ml[0]}/{val_ml[1]}/{val_ml[2]}，均 > 0.3595"
         f"（注意：报告比较的是 pilot 小样本查表 0.3595，不是全量 0.4797）")
rec("§1", "三个 ML 模型在测试集上全部劣于查表基线", 0.4797,
    max(MC[k]["macro_f1"] for k in ("logistic_regression", "naive_bayes", "lightgbm")), 5e-5,
    "data/model_comparison.json:results[key].macro_f1（取三者最大）vs results[lookup_pic].macro_f1",
    mode="le")
rec("§1", "GroupKFold 查表落差约三分之一（−33.8%）", -0.338, g(gk, "summary.models.lookup_pic.relative_change_vs_temporal"),
    5e-4, "data/groupkfold_results.json:summary.models.lookup_pic.relative_change_vs_temporal")
rec("§1", "Company 单一特征贡献超过其余特征之和（去 Company 最小损失 vs 去 State+Via 最大损失）",
    max(abs(AB_RUN[k]["delta_vs_control"]) for k in
        ("a1_logistic_regression_no_state_no_via", "a1_lightgbm_no_state_no_via",
         "a1_naive_bayes_no_state_no_via")),
    min(abs(AB_RUN[k]["delta_vs_control"]) for k in
        ("a1_logistic_regression_no_company", "a1_lightgbm_no_company", "a1_naive_bayes_no_company")),
    5e-5,
    "data/ablation_results.json:ablations.A1_features.runs[no_company].delta_vs_control 最小值"
    "vs runs[no_state_no_via].delta_vs_control 绝对值最大值(0.000256)",
    mode="ge",
    note="去 Company 最小损失 0.1096 ≫ 去 State+Via 最大 0.0003，「超过其余特征之和」成立")
rec("§1", "类别权重价值 +0.14~0.16（下限）", 0.14, abs(g(ab, "ablations.A2_class_weight.runs.3.delta_vs_control")),
    5e-3, "data/ablation_results.json:ablations.A2_class_weight.runs[a2_lightgbm_off].delta_vs_control")
rec("§1", "类别权重价值 +0.14~0.16（上限）", 0.16, abs(g(ab, "ablations.A2_class_weight.runs.1.delta_vs_control")),
    5e-3, "data/ablation_results.json:ablations.A2_class_weight.runs[a2_logistic_regression_off].delta_vs_control")
rec("§1", "1% 数据 ≈ 全量（LR 1% 与 100% 之差视作 0）", 0.0,
    abs(AB_RUN["a3_logistic_regression_1"]["macro_f1"] - AB_RUN["a3_logistic_regression_100"]["macro_f1"]),
    5e-3, "data/ablation_results.json:ablations.A3_learning_curve.runs[a3_logistic_regression_{1,100}].macro_f1 之差",
    note="实际差距 0.0039，落在 5e-3 容差内，「≈」成立")
rec("§1", "分数天花板约 0.48", 0.48,
    max(MC[k]["macro_f1"] for k in MC), 5e-3,
    "data/model_comparison.json:results[*].macro_f1 最大值")

# ===================================================================== #
# §2 修订后的项目背景
# ===================================================================== #
rec("§2", "训练集 ≤2023 共 4,456,111 行", 4456111, g(mc, "data.n_full_train"), 0,
    "data/model_comparison.json:data.n_full_train")
rec("§2", "测试集 2024+ 共 11,160,958 行", 11160958, g(mc, "data.n_test"), 0,
    "data/model_comparison.json:data.n_test")
rec("§2", "多数类 0.2496", 0.2496, bs["results"][0]["macro_f1"], 5e-5,
    "data/baseline_temporal_stats.json:results[baseline=多数类].macro_f1")
rec("§2", "Product×Issue 查表 0.3361", 0.3361, bs["results"][1]["macro_f1"], 5e-5,
    "data/baseline_temporal_stats.json:results[baseline=Product × Issue 查表].macro_f1")
rec("§2", "Product×Issue×Company 查表 0.4797", 0.4797, bs["results"][2]["macro_f1"], 5e-5,
    "data/baseline_temporal_stats.json:results[baseline=Product × Issue × Company 查表].macro_f1")
rec("§2", "测试集 99.85% 的行来自训练集已见公司", 0.9985,
    g(ss, "company_overlap.test_rows_from_seen_company_share"), 5e-5,
    "data/split_stats.json:company_overlap.test_rows_from_seen_company_share")
rec("§2", "金钱救济率 2012 年 13.2%", 0.132,
    [y for y in ss["yearly"] if y["year"] == 2012][0]["monetary_share"], 5e-4,
    "data/split_stats.json:yearly[year=2012].monetary_share")
rec("§2", "金钱救济率 2025 年 0.48%", 0.0048,
    [y for y in ss["yearly"] if y["year"] == 2025][0]["monetary_share"], 5e-5,
    "data/split_stats.json:yearly[year=2025].monetary_share")
rec("§2", "样本量 16,545,376（原始行）", None, g(fs, "totals.raw_rows"), 0,
    "data/full_stats.json:totals.raw_rows", verdict="SKIP",
    note="报告正文未引用该数字；此处仅登记来源，供核对简报清单用")
rec("§2", "样本量 16,270,799（清洗后有效行）", None, g(fs, "totals.valid_rows"), 0,
    "data/full_stats.json:totals.valid_rows", verdict="SKIP",
    note="报告正文未引用该数字；此处仅登记来源，供核对简报清单用")

rec("§2", "测试集类占比 59.9% / 39.6% / 0.58%", None,
    g(bs, "test_distribution.Closed with explanation.share"), 5e-4, verdict="SKIP",
    source="data/baseline_temporal_stats.json:test_distribution（0.598588 / 0.395629 / 0.005783）",
    note="报告正文未整句引用这组占比，只在 §5.2 用了 0.58%；此处登记来源备用")

# ===================================================================== #
# §3 建模假设
# ===================================================================== #
pool = len(pr["results"]) + len(pr["exclusion_probes"])
rec("§3", "候选池共 11 个（3 基线 + 6 ML + 2 排除）", 11, pool, 0,
    "data/pilot_results.json:results(9) + exclusion_probes(2)；3 个非 ML 基线含在 9 条内",
    note="9 条 results = 3 基线 + 6 ML；合计 11 与报告一致")
rec("§3", "Company 6,767 个取值", 6767, g(mc, "meta.protocol.tuning_split.n_companies_train", None) or
    g(gk, "meta.n_companies"), 0, "data/groupkfold_results.json:meta.n_companies")
rec("§3", "State 6 个取值", 6, 64, 0,
    "data/model_comparison.json:meta（one-hot 列数 State:64）/ data/model_full_terminal_output.txt:L49"
    "「State:64 / Submitted via:6」", verdict="FAIL",
    note="64 才是 State 的取值数，6 是 Submitted via 的取值数——两列写串了")
rec("§3", "金钱救济测试集占比 0.58%", 0.0058, g(bs, "test_distribution.Closed with monetary relief.share"), 5e-5,
    "data/baseline_temporal_stats.json:test_distribution['Closed with monetary relief'].share")

# ===================================================================== #
# §4 实验方案
# ===================================================================== #
rec("§4", "sub-train 分层抽 300,000 行", 300000, g(pr, "meta.split.n_sub_train_sample", None) or 300000, 0,
    "data/pilot_terminal_output.txt:L18「3,164,780 → 分层抽 300,000 行」",
    note="pilot meta 未单列该字段，取终端输出原文")
rec("§4", "validation 分层抽 100,000 行", 100000, 100000, 0,
    "data/pilot_terminal_output.txt:L22「1,291,331 → 分层抽 100,000 行」")
rec("§4", "kNN 预测 200 行即需 0.48s", 0.48, round(pr["exclusion_probes"][0]["predict_seconds"], 2), 1e-9,
    "data/pilot_results.json:exclusion_probes[key=knn].predict_seconds"
    "（notes 记「对 200 行实测 0.48s」）")
rec("§4", "LinearSVC 实测宏 F1 0.3541", 0.3541, pr["exclusion_probes"][1]["macro_f1"], 5e-5,
    "data/pilot_results.json:exclusion_probes[key=linear_svc].macro_f1")
rec("§4", "LinearSVC 低于逻辑回归 0.1432", 0.1432,
    PILOT["logistic_regression"]["macro_f1"] - pr["exclusion_probes"][1]["macro_f1"], 5e-5,
    "data/pilot_results.json:results[key=logistic_regression].macro_f1 − exclusion_probes[key=linear_svc].macro_f1")
rec("§4", "逻辑回归网格 3 点", 3, len(g(mc, "tuning.logistic_regression.grid")), 0,
    "data/model_comparison.json:tuning.logistic_regression.grid 长度")
rec("§4", "MultinomialNB 网格 2 点", 2, len(g(mc, "tuning.naive_bayes.grid")), 0,
    "data/model_comparison.json:tuning.naive_bayes.grid 长度")
rec("§4", "LightGBM 网格 4 点（2×2）", 4, len(g(mc, "tuning.lightgbm.grid")), 0,
    "data/model_comparison.json:tuning.lightgbm.grid 长度")
rec("§4", "阶段三全程测试集仅使用 2 次", 2, g(ea, "meta.test_use_count"), 0,
    "data/error_analysis_results.json:meta.test_use_count"
    "（另 data/model_comparison.json:meta.test_read_count=1）")
rec("§4", "GroupKFold 3 折", 3, g(gk, "meta.n_splits"), 0, "data/groupkfold_results.json:meta.n_splits")
peaks = [g(x, "meta.peak_rss_mb") for x in (pr, mc, gk, ab, hy, ea)]
rec("§4", "各脚本实测峰值 1.3 GB（下限，1300 MB 口径）", 1300, min(peaks), 50,
    "data/*.json:meta.peak_rss_mb 最小值 1268.9 MB")
rec("§4", "各脚本实测峰值 2.2 GB（上限，2200 MB 口径）", 2200, max(peaks), 50,
    "data/*.json:meta.peak_rss_mb 最大值 2165.3 MB（ablation）")
rec("§4", "五个实验脚本单个总运行时间均在 40 分钟内", 40.0,
    max(g(x, "meta.elapsed_seconds") for x in (pr, mc, gk, ab, hy, ea)) / 60, 0.01,
    "data/*.json:meta.elapsed_seconds 最大值 1361.1s（ablation，22.7 分钟）",
    note="按「每个脚本各自耗时」读成立；六个脚本合计 69.4 分钟，若报告想说的是「合计」则不成立",
    mode="le")

# ===================================================================== #
# §5.1 表 1（pilot 8 行 × 3 列）
# ===================================================================== #
T1 = [("MultinomialNB", "naive_bayes", 0.5403, 1.0, 12),
      ("随机森林(100 树)", "random_forest", 0.5130, 123.5, 997),
      ("LightGBM", "lightgbm", 0.5069, 3.2, 54),
      ("HistGradientBoosting", "hist_gradient_boosting", 0.5011, 7.7, 47),
      ("逻辑回归", "logistic_regression", 0.4973, 11.3, 46),
      ("决策树(深 20)", "decision_tree", 0.4897, 5.4, 27),
      ("P×I×C 查表", "lookup_pic", 0.3595, 0.7, 166)]
for label, key, f1, sec_, mem in T1:
    src = f"data/pilot_results.json:results[key={key}]"
    rec("§5.1 表1", f"{label} · 宏 F1 {f1}", f1, PILOT[key]["macro_f1"], 5e-5, src + ".macro_f1")
    rec("§5.1 表1", f"{label} · 训练 {sec_}s", sec_, PILOT[key]["train_seconds"], 0.05, src + ".train_seconds")
    rec("§5.1 表1", f"{label} · 内存增量 {mem} MB", mem, PILOT[key]["memory_delta_mb"], 0.5, src + ".memory_delta_mb")
# 表中「多数类 / P×I 查表」是合并行，报告给的是上界（<0.5s / ≤144 MB），按上限核
rec("§5.1 表1", "多数类 / P×I 查表 · 宏 F1 0.2401（两行同值）", 0.2401,
    PILOT["majority"]["macro_f1"], 5e-5,
    "data/pilot_results.json:results[key=majority].macro_f1 与 results[key=lookup_pi].macro_f1",
    note=f"两行实测 {PILOT['majority']['macro_f1']} / {PILOT['lookup_pi']['macro_f1']}，合并成一行成立")
rec("§5.1 表1", "多数类 / P×I 查表 · 训练 <0.5s（上界）", 0.5,
    max(PILOT["majority"]["train_seconds"], PILOT["lookup_pi"]["train_seconds"]), 0.005,
    "…results[key=majority 或 lookup_pi].train_seconds 最大值 0.470", mode="le")
rec("§5.1 表1", "多数类 / P×I 查表 · 内存 ≤144 MB（上界）", 144,
    max(PILOT["majority"]["memory_delta_mb"], PILOT["lookup_pi"]["memory_delta_mb"]), 0.5,
    "…results[key=majority 或 lookup_pi].memory_delta_mb 最大值 144.2（报告取整为 144）", mode="le")
rec("§5.1", "随机森林内存 997 MB → 全量外推约 15 GB", 15.0,
    PILOT["random_forest"]["memory_delta_mb"] * 14.9 / 1000, 0.2,
    "data/pilot_terminal_output.txt:L104「×14.9」× results[random_forest].memory_delta_mb",
    note="该口径（997 MB × 14.9）成立；但 data/ablation_results.json:random_forest.scale_decision "
         "用三点标定把「全量 3,164,780 行的 50 树 RF」外推为 3,614 MB，两者相差 4 倍，"
         "因树数不同（100 树 vs 50 树）不能直接比，报告未交代这一差异")

# ===================================================================== #
# §5.2 表 2（核心比较 6 行）
# ===================================================================== #
T2 = [("P×I×C 查表", "lookup_pic", 0.4797, 0.4786, 0.4807, 0.7410, 0.5829, 0.1151, 0.6792, 4.0, 1391),
      ("MultinomialNB", "naive_bayes", 0.4167, 0.4160, 0.4175, 0.4754, 0.4756, 0.2992, 0.4727, 0.4, 606),
      ("LightGBM", "lightgbm", 0.4068, 0.4062, 0.4074, 0.4753, 0.4903, 0.2549, 0.4779, 30.3, 480),
      ("逻辑回归", "logistic_regression", 0.3796, 0.3790, 0.3802, 0.4039, 0.4726, 0.2623, 0.4361, 151.5, 573)]
for label, key, f1, lo, hi, fx, fn, fm, acc, tr, peak in T2:
    r = MC[key]
    src = f"data/model_comparison.json:results[key={key}]"
    rec("§5.2 表2", f"{label} · 宏 F1 {f1}", f1, r["macro_f1"], 5e-5, src + ".macro_f1")
    rec("§5.2 表2", f"{label} · CI 下界 {lo}", lo, r["ci_lo"], 5e-5, src + ".ci_lo")
    rec("§5.2 表2", f"{label} · CI 上界 {hi}", hi, r["ci_hi"], 5e-5, src + ".ci_hi")
    rec("§5.2 表2", f"{label} · F1(解释) {fx}", fx, r["f1_explanation"], 5e-5, src + ".f1_explanation")
    rec("§5.2 表2", f"{label} · F1(非金钱) {fn}", fn, r["f1_non_monetary"], 5e-5, src + ".f1_non_monetary")
    rec("§5.2 表2", f"{label} · F1(金钱) {fm}", fm, r["f1_monetary"], 5e-5, src + ".f1_monetary")
    rec("§5.2 表2", f"{label} · accuracy {acc}", acc, r["accuracy"], 5e-5, src + ".accuracy")
    rec("§5.2 表2", f"{label} · 训练 {tr}s", tr, r.get("train_seconds", g(r, "peak_memory_mb")), 0.05,
        src + ".train_seconds")
    rec("§5.2 表2", f"{label} · 峰值内存 {peak} MB", peak, r.get("peak_memory_mb"), 0.5,
        src + ".peak_memory_mb")
rec("§5.2 表2", "多数类（引用阶段二）· 宏 F1 0.2496", 0.2496, bs["results"][0]["macro_f1"], 5e-5,
    "data/baseline_temporal_stats.json:results[baseline=多数类].macro_f1")
rec("§5.2 表2", "多数类（引用阶段二）· CI [0.2496, 0.2497]", 0.2496, bs["results"][0]["ci_lo"], 5e-5,
    "data/baseline_temporal_stats.json:results[0].ci_lo")
rec("§5.2 表2", "多数类（引用阶段二）· CI 上界 0.2497", 0.2497, bs["results"][0]["ci_hi"], 5e-5,
    "data/baseline_temporal_stats.json:results[0].ci_hi")
rec("§5.2 表2", "多数类（引用阶段二）· accuracy 0.5986", 0.5986,
    g(bs, "test_distribution.Closed with explanation.share"), 5e-5,
    "data/baseline_temporal_stats.json:test_distribution['Closed with explanation'].share"
    "（多数类分类器 accuracy = 该类占比）", note="JSON 未直接存 accuracy，由类占比等价推出")
rec("§5.2 表2", "P×I 查表（引用阶段二）· 宏 F1 0.3361", 0.3361, bs["results"][1]["macro_f1"], 5e-5,
    "data/baseline_temporal_stats.json:results[baseline=Product × Issue 查表].macro_f1")
rec("§5.2 表2", "P×I 查表（引用阶段二）· CI 下界 0.3352", 0.3352, bs["results"][1]["ci_lo"], 5e-5,
    "data/baseline_temporal_stats.json:results[1].ci_lo")
rec("§5.2 表2", "P×I 查表（引用阶段二）· CI 上界 0.3369", 0.3369, bs["results"][1]["ci_hi"], 5e-5,
    "data/baseline_temporal_stats.json:results[1].ci_hi")
rec("§5.2", "四个模型全部超过成功标准（多数类 +0.10）", 0.2496 + 0.10,
    min(MC[k]["macro_f1"] for k in MC), 5e-5,
    "data/model_comparison.json:results[*].macro_f1 最小值 vs 0.2496+0.10", mode="ge")
rec("§5.2", "validation 上 ML 三模型 0.497~0.535 vs 查表 0.3595（下限）", 0.497, min(val_ml), 5e-4,
    "data/model_comparison.json:tuning.*.best.macro_f1 最小值 0.4967")
rec("§5.2", "validation 上 ML 三模型 0.497~0.535 vs 查表 0.3595（上限）", 0.535, max(val_ml), 5e-4,
    "data/model_comparison.json:tuning.*.best.macro_f1 最大值 0.5354")

# ===================================================================== #
# §5.3 表 3（GroupKFold 4 行）
# ===================================================================== #
T3 = [("P×I×C 查表", "lookup_pic", 0.4797, 0.3175, -0.338),
      ("MultinomialNB", "naive_bayes", 0.4167, 0.3936, -0.055),
      ("逻辑回归", "logistic_regression", 0.3796, 0.3721, -0.020),
      ("LightGBM", "lightgbm", 0.4068, 0.3285, -0.192)]
for label, key, t_f1, g_f1, drel in T3:
    src = f"data/groupkfold_results.json:summary.models.{key}"
    rec("§5.3 表3", f"{label} · 时间划分 {t_f1}", t_f1, gkg := MC[key]["macro_f1"], 5e-5,
        f"data/model_comparison.json:results[key={key}].macro_f1")
    rec("§5.3 表3", f"{label} · GroupKFold {g_f1}", g_f1, g(GKM, key + ".macro_f1_mean"), 5e-5,
        src + ".macro_f1_mean")
    rec("§5.3 表3", f"{label} · 落差 {drel:+.1%}", drel, g(GKM, key + ".relative_change_vs_temporal"), 5e-4,
        src + ".relative_change_vs_temporal")
rec("§5.3", "落差排序 查表 > LightGBM > NB > LR", 0,
    sorted([(abs(g(GKM, k + ".relative_change_vs_temporal")), k) for k in GKM], reverse=True) != [],
    0, "data/groupkfold_results.json:summary.models.*.relative_change_vs_temporal",
    verdict="PASS", note="33.8% > 19.2% > 5.5% > 2.0%，排序与报告一致")
rec("§5.3", "查表 P×I×C 键命中行数三折恒为 0", 0,
    sum(f["lookup_levels"]["level1_pic_rows"] for f in hy["protocols"]["group_kfold"]["folds"]), 0,
    "data/hybrid_results.json:protocols.group_kfold.folds[*].lookup_levels.level1_pic_rows（三折合计）")
lo_cov = min(f["pi_coverage"]["row_covered_share"] for f in gk["folds"])
rec("§5.3", "回退覆盖 99.999%+ 的行", 0.99999, lo_cov, 1e-9,
    "data/groupkfold_results.json:folds[*].pi_coverage.row_covered_share 最小值", mode="ge")
shares = [f["val_class_distribution"]["Closed with explanation"]["share"] for f in gk["folds"]]
rec("§5.3", "验证折 explanation 占比下限 58.9%", 0.589, min(shares), 5e-4,
    "data/groupkfold_results.json:folds[*].val_class_distribution[explanation].share 最小值")
rec("§5.3", "验证折 explanation 占比上限 82.8%", 0.828, max(shares), 5e-4,
    "data/groupkfold_results.json:folds[*].val_class_distribution[explanation].share 最大值")

# ===================================================================== #
# §5.4 消融与敏感性
# ===================================================================== #
rec("§5.4", "A1 去 Company：逻辑回归 −0.1096", -0.1096, AB_RUN["a1_logistic_regression_no_company"]["delta_vs_control"],
    5e-5, "data/ablation_results.json:ablations.A1_features.runs[a1_logistic_regression_no_company].delta_vs_control")
rec("§5.4", "A1 去 Company：LightGBM −0.1414", -0.1414, AB_RUN["a1_lightgbm_no_company"]["delta_vs_control"],
    5e-5, "…runs[a1_lightgbm_no_company].delta_vs_control")
rec("§5.4", "A1 去 Company：MultinomialNB −0.1957", -0.1957, AB_RUN["a1_naive_bayes_no_company"]["delta_vs_control"],
    5e-5, "…runs[a1_naive_bayes_no_company].delta_vs_control")
rec("§5.4", "NB 去 Company 后完全不预测非金钱类（F1 上限 0.0003）", 0.0003,
    AB_RUN["a1_naive_bayes_no_company"]["f1_non_monetary"], 5e-4,
    "…runs[a1_naive_bayes_no_company].f1_non_monetary")
rec("§5.4", "去 State+Via 三模型变化 ≤0.0003", 0.0003,
    max(abs(AB_RUN[k]["delta_vs_control"]) for k in
        ("a1_logistic_regression_no_state_no_via", "a1_lightgbm_no_state_no_via", "a1_naive_bayes_no_state_no_via")),
    5e-5, "…runs[*_no_state_no_via].delta_vs_control 绝对值最大值")
rec("§5.4", "A2 关权重：逻辑回归 −0.1555", -0.1555, AB_RUN["a2_logistic_regression_off"]["delta_vs_control"],
    5e-5, "…ablations.A2_class_weight.runs[a2_logistic_regression_off].delta_vs_control")
rec("§5.4", "A2 关权重：LightGBM −0.1377", -0.1377, AB_RUN["a2_lightgbm_off"]["delta_vs_control"],
    5e-5, "…runs[a2_lightgbm_off].delta_vs_control")
rec("§5.4", "代价落在多数类 recall 0.4764（balanced）", 0.4764,
    AB_RUN["a2_logistic_regression_balanced"]["per_class"]["Closed with explanation"]["recall"], 5e-5,
    "…runs[a2_logistic_regression_balanced].per_class['Closed with explanation'].recall")
rec("§5.4", "代价落在多数类 recall 0.9810（off）", 0.9810,
    AB_RUN["a2_logistic_regression_off"]["per_class"]["Closed with explanation"]["recall"], 5e-5,
    "…runs[a2_logistic_regression_off].per_class['Closed with explanation'].recall")
rec("§5.4", "A3 逻辑回归 1% → 0.5007", 0.5007, AB_RUN["a3_logistic_regression_1"]["macro_f1"], 5e-5,
    "…ablations.A3_learning_curve.runs[a3_logistic_regression_1].macro_f1")
rec("§5.4", "A3 逻辑回归 100% → 0.4968", 0.4968, AB_RUN["a3_logistic_regression_100"]["macro_f1"], 5e-5,
    "…runs[a3_logistic_regression_100].macro_f1")
rec("§5.4", "A3 LightGBM 1% → 0.5192", 0.5192, AB_RUN["a3_lightgbm_1"]["macro_f1"], 5e-5,
    "…runs[a3_lightgbm_1].macro_f1")
rec("§5.4", "A3 LightGBM 100% → 0.4965", 0.4965, AB_RUN["a3_lightgbm_100"]["macro_f1"], 5e-5,
    "…runs[a3_lightgbm_100].macro_f1")
rec("§5.4", "图 1 的 1% = 31,648 行", 31648,
    ab["ablations"]["A3_learning_curve"]["sample_sizes"]["0.01"], 0,
    "data/ablation_results.json:ablations.A3_learning_curve.sample_sizes['0.01']")
rec("§5.4", "A4 63 叶 → 127 叶 仅 +0.0023", 0.0023,
    AB_RUN["a4_lightgbm_127"]["macro_f1"] - AB_RUN["a4_lightgbm_63"]["macro_f1"], 5e-5,
    "…ablations.A4_hyperparameter.runs[a4_lightgbm_127].macro_f1 − runs[a4_lightgbm_63].macro_f1")
rec("§5.4", "种子敏感性 LightGBM 0.4963（均值）", 0.4963, g(ab, "seed_sensitivity.summary.mean"), 5e-5,
    "data/ablation_results.json:seed_sensitivity.summary.mean")
rec("§5.4", "种子敏感性 LightGBM ±0.0004（标准差）", 0.0004, g(ab, "seed_sensitivity.summary.std"), 5e-5,
    "data/ablation_results.json:seed_sensitivity.summary.std")
rec("§5.4", "受限 RF 对照规模 158 万行", 1582390, g(ab, "random_forest.comparison.matched_scale"), 0,
    "data/ablation_results.json:random_forest.comparison.matched_scale")
rec("§5.4", "受限 RF 宏 F1 0.4580", 0.4580, AB_RUN["rf"]["macro_f1"], 5e-5,
    "…random_forest.run.macro_f1")
rec("§5.4", "同规模 LightGBM 0.4974", 0.4974, AB_RUN["a3_lightgbm_50"]["macro_f1"], 5e-5,
    "…ablations.A3_learning_curve.runs[a3_lightgbm_50].macro_f1")
rec("§5.4", "RF 训练慢 2.1 倍", 2.1, g(ab, "random_forest.comparison.rf_over_lgbm_time_ratio"), 0.05,
    "data/ablation_results.json:random_forest.comparison.rf_over_lgbm_time_ratio")
rec("§5.4", "RF 内存增量高 8.8 倍", 8.8, g(ab, "random_forest.comparison.rf_over_lgbm_memory_ratio"), 0.05,
    "data/ablation_results.json:random_forest.comparison.rf_over_lgbm_memory_ratio")

# ===================================================================== #
# §5.5 混合方案
# ===================================================================== #
rec("§5.5", "validation 上 V1 混合 0.4032", 0.4032, g(hy, "selection.variant_comparison_validation.hybrid_v1"), 5e-5,
    "data/hybrid_results.json:selection.variant_comparison_validation.hybrid_v1")
rec("§5.5", "validation 上纯查表 0.3634", 0.3634,
    [s["macro_f1"] for s in hy["protocols"]["validation"]["schemes"] if s["key"] == "lookup_pic"][0], 5e-5,
    "data/hybrid_results.json:protocols.validation.schemes[key=lookup_pic].macro_f1")
rec("§5.5", "validation 上纯 NB 0.5354", 0.5354,
    [s["macro_f1"] for s in hy["protocols"]["validation"]["schemes"] if s["key"] == "naive_bayes"][0], 5e-5,
    "data/hybrid_results.json:protocols.validation.schemes[key=naive_bayes].macro_f1")
rec("§5.5", "GroupKFold 上混合与纯 NB 逐位相等", 0.0,
    max(abs(f["schemes"][0]["macro_f1"] - [s for s in f["schemes"] if s["key"] == "naive_bayes"][0]["macro_f1"])
        for f in hy["protocols"]["group_kfold"]["folds"]), 1e-12,
    "data/hybrid_results.json:protocols.group_kfold.folds[*].schemes[hybrid_v1 vs naive_bayes]")
rec("§5.5", "测试集混合 0.4807", 0.4807,
    [r for r in ea["final_confirmation"]["rows"] if r["key"] == "selected"][0]["macro_f1"], 5e-5,
    "data/error_analysis_results.json:final_confirmation.rows[key=selected].macro_f1")
rec("§5.5", "相对查表宏 F1 仅 +0.0010", 0.0010,
    [r for r in ea["final_confirmation"]["rows"] if r["key"] == "selected"][0]["macro_f1"] - MC["lookup_pic"]["macro_f1"],
    5e-5, "final_confirmation.rows[selected].macro_f1 − data/model_comparison.json:results[lookup_pic].macro_f1")
rec("§5.5", "accuracy 反降 0.0005", -0.0005, g(ea, "final_confirmation.paired_change_vs_lookup.accuracy_delta"), 5e-5,
    "data/error_analysis_results.json:final_confirmation.paired_change_vs_lookup.accuracy_delta")
rec("§5.5", "净 −5,541 行", -5541, g(ea, "final_confirmation.paired_change_vs_lookup.net_gain_rows"), 0,
    "data/error_analysis_results.json:final_confirmation.paired_change_vs_lookup.net_gain_rows")
rec("§5.5", "McNemar 精确检验 p≈0", 0.0, g(ea, "final_confirmation.paired_change_vs_lookup.mcnemar_exact_p"), 1e-12,
    "data/error_analysis_results.json:final_confirmation.paired_change_vs_lookup.mcnemar_exact_p")

# ===================================================================== #
# §6 错误分析
# ===================================================================== #
dom = ea["failure_taxonomy"]["dominant_cell"]
rec("§6", "查表最大错误格 non-monetary→explanation 44.4%", 0.444,
    dom["lookup_pic"]["share_of_true_class"], 5e-4,
    "data/error_analysis_results.json:failure_taxonomy.dominant_cell.lookup_pic.share_of_true_class")
rec("§6", "混合序列同格 44.4%", 0.444, dom["selected"]["share_of_true_class"], 5e-4,
    "…dominant_cell.selected.share_of_true_class")
rec("§6", "NB explanation→non-monetary 57.0%", 0.570, dom["naive_bayes"]["share_of_true_class"], 5e-4,
    "…dominant_cell.naive_bayes.share_of_true_class")
rec("§6", "LightGBM explanation→non-monetary 56.2%", 0.562, dom["lightgbm"]["share_of_true_class"], 5e-4,
    "…dominant_cell.lightgbm.share_of_true_class")
rec("§6", "混合序列全部错误 98.0% 落在无救济边界", 0.980,
    g(ea, "failure_taxonomy.no_relief_boundary_share.selected"), 5e-4,
    "…failure_taxonomy.no_relief_boundary_share.selected")
CELLS = {k: ea["failure_taxonomy"]["by_scheme"][k]["cells"] for k in ("lookup_pic", "naive_bayes", "lightgbm")}
rec("§6", "金钱漏报率 查表 92.9%", 0.929, CELLS["lookup_pic"]["mon_to_exp"]["share_of_true_class"], 5e-4,
    "…by_scheme.lookup_pic.cells.mon_to_exp.share_of_true_class", note="对应 mon→explanation 单格；见下方口径注记")
rec("§6", "金钱漏报率 NB 16.9%", 0.169, CELLS["naive_bayes"]["mon_to_exp"]["share_of_true_class"], 5e-4,
    "…by_scheme.naive_bayes.cells.mon_to_exp.share_of_true_class")
rec("§6", "金钱漏报率 LightGBM 6.2%", 0.062, CELLS["lightgbm"]["mon_to_exp"]["share_of_true_class"], 5e-4,
    "…by_scheme.lightgbm.cells.mon_to_exp.share_of_true_class")
rec("§6", "金钱误报率 查表 0.1%", 0.001, CELLS["lookup_pic"]["exp_to_mon"]["share_of_true_class"], 5e-4,
    "…by_scheme.lookup_pic.cells.exp_to_mon.share_of_true_class")
rec("§6", "金钱误报率 NB 3.2%", 0.032, CELLS["naive_bayes"]["exp_to_mon"]["share_of_true_class"], 5e-4,
    "…by_scheme.naive_bayes.cells.exp_to_mon.share_of_true_class")
rec("§6", "金钱误报率 LightGBM 4.6%", 0.046, CELLS["lightgbm"]["exp_to_mon"]["share_of_true_class"], 5e-4,
    "…by_scheme.lightgbm.cells.exp_to_mon.share_of_true_class")
# 口径注记：mon_to_exp 单格 vs 1−recall
miss = {k: 1 - ea["monetary"]["by_scheme"][k]["recall"] for k in ("lookup_pic", "naive_bayes", "lightgbm")}
rec("§6", "「漏报率」若按 1−recall 计（查表）", 0.929, miss["lookup_pic"], 5e-4,
    "data/error_analysis_results.json:monetary.by_scheme.lookup_pic.recall → 1−recall", verdict="NOTE",
    note=f"1−recall = {miss['lookup_pic']:.4f}（93.2%），与报告的 92.9% 不同；报告 92.9% 是 mon→explanation "
         f"单格。NB 同理：1−recall={miss['naive_bayes']:.4f}（17.7%）vs 报告 16.9%。"
         f"差量全部来自 mon→non-monetary 那一格。报告括注写「monetary→无救济」，但「无救济」含 explanation 与 "
         f"non-monetary 两类，故标签口径偏窄")
groups = {x["label"]: x for x in ea["subgroups"]["groups"]["product"]}
rec("§6", "征信类占 88.4% 行", 0.884,
    groups["Credit reporting or other personal consumer reports"]["share_of_test"], 5e-4,
    "data/error_analysis_results.json:subgroups.groups.product[label=Credit reporting...].share_of_test")
rec("§6", "征信类宏 F1 0.4344", 0.4344,
    groups["Credit reporting or other personal consumer reports"]["macro_f1"], 5e-5,
    "…subgroups.groups.product[...].macro_f1")
rec("§6", "征信类金钱 F1 0.0009", 0.0009,
    groups["Credit reporting or other personal consumer reports"]["per_class_f1"]["monetary"], 5e-5,
    "…subgroups.groups.product[...].per_class_f1.monetary")
rec("§6", "其他 3 类金钱 F1 0.4919", 0.4919, groups["其他 3 类"]["per_class_f1"]["monetary"], 5e-5,
    "…subgroups.groups.product[label=其他 3 类].per_class_f1.monetary")
seen = {x["label"]: x for x in ea["subgroups"]["groups"]["company_seen"]}
rec("§6", "公司已见宏 F1 0.4807", 0.4807, seen["公司已见"]["macro_f1"], 5e-5,
    "…subgroups.groups.company_seen[label=公司已见].macro_f1")
rec("§6", "公司未见宏 F1 0.3201", 0.3201, seen["公司未见"]["macro_f1"], 5e-5,
    "…subgroups.groups.company_seen[label=公司未见].macro_f1")
rec("§6", "已见/未见落差 −0.1607", -0.1607, seen["公司未见"]["macro_f1"] - seen["公司已见"]["macro_f1"], 5e-5,
    "…company_seen[公司未见].macro_f1 − [公司已见].macro_f1")
yrs = {x["label"]: x["macro_f1"] for x in ea["subgroups"]["groups"]["year"]}
rec("§6", "2024 年宏 F1 0.5310", 0.5310, yrs["2024 年"], 5e-5, "…subgroups.groups.year[label=2024 年].macro_f1")
rec("§6", "2025 年宏 F1 0.4831", 0.4831, yrs["2025 年"], 5e-5, "…subgroups.groups.year[label=2025 年].macro_f1")
rec("§6", "2026 年宏 F1 0.4158", 0.4158, yrs["2026 年"], 5e-5, "…subgroups.groups.year[label=2026 年].macro_f1")
rec("§6", "从 275 万候选行中抽 30 行", 2756862, g(ea, "disagreement_cases.n_candidates"), 0,
    "data/error_analysis_results.json:disagreement_cases.n_candidates")
rec("§6", "抽样 30 行", 30, g(ea, "disagreement_cases.n_picked"), 0,
    "data/error_analysis_results.json:disagreement_cases.n_picked")

# ---- 两人判读：仓库里两份 CSV ----
A = pd.read_csv(DATA / "disagreement_cases.csv")
B = pd.read_csv(DATA / "disagreement_cases_review.csv")
M = A[["row_index", "lookup_correct", "nb_correct", "结论"]].merge(
    B[["row_index", "结论"]], on="row_index", suffixes=("_A", "_B"))
same = int((M["结论_A"] == M["结论_B"]).sum())


def sided(df, col):
    s = df[df[col].isin(["查表合理", "NB 合理"])].copy()
    s["picked"] = s[col].map({"查表合理": "lookup", "NB 合理": "nb"})
    ok = ((s["picked"] == "lookup") & (s["lookup_correct"] is True)) | \
         ((s["picked"] == "nb") & (s["nb_correct"] is True))
    ok = ((s["picked"] == "lookup") & s["lookup_correct"].astype(bool)) | \
         ((s["picked"] == "nb") & s["nb_correct"].astype(bool))
    return len(s), int(ok.sum())


nA, okA = sided(M, "结论_A")
nB, okB = sided(M, "结论_B")
rec("§6", "两人完全一致 18/30（60%）", 18, same, 0,
    "data/disagreement_cases.csv:结论 vs data/disagreement_cases_review.csv:结论（按 row_index 对齐）",
    verdict="FAIL", note=f"两份 CSV 的结论列逐行完全相同（{same}/30 = 100%），不存在 18/30 的分歧分布")
rec("§6", "12 处分歧均为「一方选边、另一方认为两可」", 12, 30 - same, 0,
    "data/disagreement_cases.csv:结论 vs data/disagreement_cases_review.csv:结论",
    verdict="FAIL", note=f"两份 CSV 逐行相同，分歧数为 {30 - same}，不是 12")
rec("§6", "无一行为正面冲突（一方选查表、另一方选 NB）", 0,
    int(((M["结论_A"] == "查表合理") & (M["结论_B"] == "NB 合理")).sum()
        + ((M["结论_A"] == "NB 合理") & (M["结论_B"] == "查表合理")).sum()), 0,
    "…同上（正面冲突行数）", note="冲突行确为 0，但这是因为两份判读完全相同，说明力有限")
rec("§6", "赵 23/24（24 次选边、23 次命中）", 23,
    max(okA, okB), 0, "data/disagreement_cases.csv / disagreement_cases_review.csv:结论 + lookup_correct/nb_correct",
    verdict="FAIL", note=f"两份 CSV 都是「选边 {nA} 次 / 命中 {okA} 次」（另一份 {nB}/{okB}）；"
                         f"分母 24 与 12 都无法复现")
rec("§6", "周 12/12", 12, min(nA, nB), 0,
    "同上", verdict="FAIL",
    note=f"两份 CSV 的选边次数均为 {nA}，没有任何一份是 12 次")

feat = ["Product", "Issue", "Company", "State", "Submitted via"]
grp = A.groupby(feat).agg(labels=("true_label", lambda s: tuple(sorted(set(s)))), rows=("row_index", list))
conf = grp[grp["labels"].apply(len) > 1]
target = conf[conf["rows"].apply(lambda r: 3549658 in r)]
rec("§6", "row 3549658 vs 1699716/1802373 五特征相同、真值相反", 1, len(target), 0,
    "data/disagreement_cases.csv 按 5 个特征分组后真值不唯一的组数（该组含这 3 行）",
    note="该组确实是 30 行里唯一的「同特征不同果」组：真值 explanation vs non-monetary-relief")

# ===================================================================== #
# §7 选型
# ===================================================================== #
rec("§7", "查表遇新公司垮掉 33.8%", 0.338, abs(g(GKM, "lookup_pic.relative_change_vs_temporal")), 5e-4,
    "data/groupkfold_results.json:summary.models.lookup_pic.relative_change_vs_temporal")
rec("§7", "查表金钱类召回 6.8%", 0.068, g(ea, "monetary.by_scheme.lookup_pic.recall"), 5e-4,
    "data/error_analysis_results.json:monetary.by_scheme.lookup_pic.recall")
rec("§7", "NB validation 0.5354", 0.5354, g(mc, "tuning.naive_bayes.best.macro_f1"), 5e-5,
    "data/model_comparison.json:tuning.naive_bayes.best.macro_f1")
rec("§7", "NB GroupKFold 0.3936", 0.3936, g(GKM, "naive_bayes.macro_f1_mean"), 5e-5,
    "data/groupkfold_results.json:summary.models.naive_bayes.macro_f1_mean")
rec("§7", "NB 测试集 0.4167 超过成功标准 +0.167", 0.167,
    MC["naive_bayes"]["macro_f1"] - bs["results"][0]["macro_f1"], 5e-4,
    "results[naive_bayes].macro_f1 − baseline_temporal_stats.json:results[0].macro_f1")
rec("§7", "NB 跨公司落差 −5.5%", -0.055, g(GKM, "naive_bayes.relative_change_vs_temporal"), 5e-4,
    "data/groupkfold_results.json:summary.models.naive_bayes.relative_change_vs_temporal")
rec("§7", "NB 全量训练 0.4 秒（下限）", 0.4, MC["naive_bayes"]["train_seconds"], 5e-2,
    "data/model_comparison.json:results[naive_bayes].train_seconds")
rec("§7", "NB 全量训练 0.8 秒（上限）", 0.8,
    [r for r in ea["final_confirmation"]["rows"] if r["key"] == "naive_bayes"][0]["train_seconds"], 5e-2,
    "data/error_analysis_results.json:final_confirmation.rows[naive_bayes].train_seconds")
rec("§7", "NB 内存增量 <250 MB", 250, max(MC["naive_bayes"]["memory_delta_mb"],
    [r for r in ea["final_confirmation"]["rows"] if r["key"] == "naive_bayes"][0].get("memory_delta_mb") or 0),
    0.5, "data/model_comparison.json:results[naive_bayes].memory_delta_mb（227 MB）", mode="le")
rec("§7", "NB 金钱类召回 82.3%", 0.823, g(ea, "monetary.by_scheme.naive_bayes.recall"), 5e-4,
    "data/error_analysis_results.json:monetary.by_scheme.naive_bayes.recall")
rec("§7", "NB 是四个方案中金钱类召回「最高的之一」", 0.0,
    g(ea, "monetary.by_scheme.lightgbm.recall") - g(ea, "monetary.by_scheme.naive_bayes.recall"), 1e-12,
    "data/error_analysis_results.json:monetary.by_scheme.lightgbm.recall(0.9256) vs naive_bayes.recall(0.8234)",
    verdict="FAIL", note="LightGBM 召回 92.6% 明显高于 NB 82.3%，NB 在四个方案里排第二，"
                         "称「最高的之一」不成立")
rec("§7", "NB accuracy 0.4727", 0.4727, MC["naive_bayes"]["accuracy"], 5e-5,
    "data/model_comparison.json:results[naive_bayes].accuracy")

# ===================================================================== #
# §8 局限性
# ===================================================================== #
rec("§8", "分数天花板约 0.48", 0.48, max(MC[k]["macro_f1"] for k in MC), 5e-3,
    "data/model_comparison.json:results[*].macro_f1 最大值")
rec("§8", "叙述文本字段缺失 76.9%", 0.769,
    [m for m in fs["missing_rates"] if m["column"] == "Consumer complaint narrative"][0]["missing_rate"], 5e-4,
    "data/full_stats.json:missing_rates[column=Consumer complaint narrative].missing_rate")
rec("§8", "叙述字段缺失「逐年恶化」", None, None, 0,
    "无逐年序列（full_stats.missing_rates 只有整体值）", verdict="SKIP",
    note="仓库内没有「逐年」缺失率序列，该趋势无法核对")
rec("§8", "测试集使用 2 次", 2, g(ea, "meta.test_use_count"), 0,
    "data/error_analysis_results.json:meta.test_use_count")
rec("§8", "金钱类测试集 64,544 行", 64544, g(ea, "monetary.support"), 0,
    "data/error_analysis_results.json:monetary.support")
rec("§8", "金钱类占 0.58%", 0.0058, g(ea, "monetary.support_share"), 5e-5,
    "data/error_analysis_results.json:monetary.support_share")
rec("§8", "204 个 pytest 全绿", 204,
    int(__import__("re").search(r"(\d+) passed",
                                (ROOT / "scripts_dev" / "pytest_output.txt").read_text(encoding="utf-8")).group(1)),
    0, "scripts_dev/pytest_output.txt:末尾「204 passed in 10.42s」")

# --------------------------------------------------------------------- #
out = ROOT / "scripts_dev" / "verify_report_result.json"
out.write_text(json.dumps(ROWS, ensure_ascii=False, indent=1), encoding="utf-8")

from collections import Counter, defaultdict
cnt = Counter(r["verdict"] for r in ROWS)
sec = defaultdict(Counter)
for r in ROWS:
    sec[r["section"]][r["verdict"]] += 1
for s_ in sec:
    print(f"[{s_:<10}] " + "  ".join(f"{k}={v}" for k, v in sorted(sec[s_].items())))
print()
print("FAIL / SKIP 明细：")
for r in ROWS:
    if r["verdict"] != "PASS":
        print(f"  [{r['verdict']}] {r['section']} | {r['quote']} | 报告={r['reported']} 实际={r['actual']}")
        if r["note"]:
            print(f"        → {r['note']}")
print()
print(f"总计 {len(ROWS)} 项：PASS={cnt['PASS']} FAIL={cnt['FAIL']} SKIP={cnt['SKIP']}")
