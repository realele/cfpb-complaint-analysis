#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T9 系统级评估产物（data/system_eval.json + 图 20~22 + docs/system_eval.md）的一致性测试。

这些测试**不跑模型、不读任何 parquet、不起服务**（评估本身由 ``scripts_dev/system_eval.py``
负责，完整跑一轮约 10 分钟，不适合放进 pytest 常规回归）。这里只钉住四件事：

  1. 口径纪律：未读 test.parquet；样本来自 2023 切片；抽样 n≥20,000、seed=42。
  2. 数字自洽：两通路三档计数/占比/有效预测率、跨通路逐行一致、latency 分位数可从
     samples 重算、模型级 P/R/F1 可从混淆矩阵重算、τ 偏差统计量可从计数重算。
  3. 引用一致：T8 汇总与 data/attack_results.json 一致；阶段二基线数字与
     data/baseline_temporal_stats.json 一致；τ 标定值与 data/tau_calibration.json 一致。
  4. 证据齐全：三张图与 docs/system_eval.md 存在且由 JSON 同源生成；复跑对比块全通过。

运行::

    pytest tests/test_system_eval.py -q
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"

EVAL = DATA / "system_eval.json"
TAU = DATA / "tau_calibration.json"
BASELINE = DATA / "baseline_temporal_stats.json"
COMPARISON = DATA / "model_comparison.json"
ATTACK = DATA / "attack_results.json"
REPORT = DOCS / "system_eval.md"

CLASSES = [
    "Closed with explanation",
    "Closed with non-monetary relief",
    "Closed with monetary relief",
]
STATUSES = ("ok", "warning", "rejected")
FIG_FILES = [
    "fig20_latency_hist.png",
    "fig21_throughput_memory.png",
    "fig22_path_status_mix.png",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def d() -> dict:
    if not EVAL.exists():
        pytest.skip("data/system_eval.json 不存在：先跑 python scripts_dev/system_eval.py")
    return load_json(EVAL)


# --------------------------------------------------------------------------- #
# 1. 口径与样本纪律
# --------------------------------------------------------------------------- #

def test_meta_discipline(d):
    meta = d["meta"]
    assert meta["test_used"] is False
    assert meta["test_read_count"] == 0
    assert all("test.parquet" not in p.lower() for p in meta["read_files"])
    assert any("train.parquet" in p for p in meta["read_files"])
    assert meta["seed"] == 42
    assert meta["sample_size"] >= 20000
    assert meta["sample_size"] == d["sample"]["sample_size"]
    assert meta["tau"] == 0.55
    assert d["tau_validation"]["tau"] == 0.55


def test_sample_is_from_2023_slice(d):
    s = d["sample"]
    assert s["n_slice_total"] == 1291331
    assert s["test_parquet_used"] is False
    assert s["seed"] == 42
    assert s["date_range"] == "2023-01-01 ~ 2023-12-31"
    assert len(s["sample_sha256"]) == 64
    total = sum(v["count"] for v in s["class_distribution_sample"].values())
    assert total == s["sample_size"]
    assert sum(v["count"] for v in s["class_distribution_full_slice"].values()) == s["n_slice_total"]
    assert sum(v["share"] for v in s["class_distribution_sample"].values()) == pytest.approx(1.0)
    assert sum(v["share"] for v in s["class_distribution_full_slice"].values()) == pytest.approx(1.0)
    # 2023 切片字段检查：清洗后无空值/空串/超 200 字符
    fc = s["feature_check"]
    assert sum(v["null_count"] for v in fc.values()) == 0
    assert sum(v["empty_count"] for v in fc.values()) == 0
    assert sum(v["over_limit_count"] for v in fc.values()) == 0
    assert s["class_share_max_abs_diff_pp"] < 2.0  # 2 万行抽样不应有大的类别偏移
    assert s["justification"]["ci95_half_width_pp_at_expected_trigger_rate"] > 0


# --------------------------------------------------------------------------- #
# 2. 端到端两通路与一致性
# --------------------------------------------------------------------------- #

def test_two_paths_counts_reconcile(d):
    n = d["end_to_end"]["cli_batch"]["n"]
    assert d["end_to_end"]["api"]["n"] == n == d["meta"]["sample_size"]
    for key in ("cli_batch", "api"):
        item = d["end_to_end"][key]
        counts = item["counts"]
        assert set(counts) == set(STATUSES)
        assert sum(counts.values()) == n
        for st in STATUSES:
            assert item["shares"][st] == pytest.approx(counts[st] / n)
        assert item["valid_count"] == counts["ok"] + counts["warning"]
        assert item["valid_prediction_rate"] == pytest.approx(item["valid_count"] / n)
        assert item["rejected_rate"] == pytest.approx(counts["rejected"] / n)
        assert sum(item["shares"].values()) == pytest.approx(1.0)
    cli = d["end_to_end"]["cli_batch"]
    api = d["end_to_end"]["api"]
    assert cli["exit_code"] == 0
    assert cli["n"] == n and api["n"] == n
    assert api["transport_errors"] == 0
    assert api["http_codes"] == {"200": n}
    assert cli["shares"]["rejected"] == 0.0
    assert cli["valid_prediction_rate"] == 1.0
    assert cli["wall_seconds"] > 0 and api["wall_seconds"] > 0
    assert cli["rows_per_second"] == pytest.approx(n / cli["wall_seconds"])
    assert api["rows_per_second"] == pytest.approx(n / api["wall_seconds"])


def test_cross_path_identical(d):
    cross = d["end_to_end"]["cross_path"]
    n = d["meta"]["sample_size"]
    assert cross["n_compared"] == n
    assert cross["all_identical"] is True
    assert cross["status_identical"] == n
    assert cross["prediction_identical"] == n
    assert cross["status_identical_rate"] == pytest.approx(1.0)
    assert cross["prediction_identical_rate"] == pytest.approx(1.0)
    assert cross["max_abs_probability_diff"] <= 1e-12
    # 两通路三档计数一致
    assert d["end_to_end"]["cli_batch"]["counts"] == d["end_to_end"]["api"]["counts"]


# --------------------------------------------------------------------------- #
# 3. 延迟、资源、冷启动
# --------------------------------------------------------------------------- #

def test_latency_distributions(d):
    for key in ("cli_predict", "api_predict"):
        item = d["latency"][key]
        assert item["n"] >= 500
        assert item["n_requested"] >= 500
        samples = np.asarray(item["samples_ms"], dtype=float)
        assert len(samples) == item["n"]
        assert np.all(samples > 0)
        assert item["p50_ms"] <= item["p95_ms"] <= item["p99_ms"] <= item["max_ms"]
        assert item["p50_ms"] == pytest.approx(float(np.percentile(samples, 50)), abs=0.01)
        assert item["p95_ms"] == pytest.approx(float(np.percentile(samples, 95)), abs=0.01)
        assert item["p99_ms"] == pytest.approx(float(np.percentile(samples, 99)), abs=0.01)
        assert item["mean_ms"] == pytest.approx(float(samples.mean()), abs=0.01)


def test_cold_starts(d):
    cold = d["latency"]["cold_start"]
    for key in ("cli", "api"):
        item = cold[key]
        assert item["n"] >= 1
        vals = item["values_seconds"]
        assert len(vals) == item["n"]
        assert all(v > 0 for v in vals)
        assert item["median_seconds"] == pytest.approx(float(np.median(vals)), abs=1e-3)
        assert item["min_seconds"] <= item["median_seconds"] <= item["max_seconds"]
        assert 0.5 < item["median_seconds"] < 15.0


def test_resources_and_budget(d):
    res = d["resources"]
    assert res["budget_mb"] == 4096.0
    n = d["meta"]["sample_size"]
    peaks = {
        "cli": res["cli_batch"]["rss_peak_mb"],
        "api": res["api_server"]["rss_peak_mb"],
        "eval": res["evaluator"]["rss_peak_mb"],
    }
    assert all(v > 0 for v in peaks.values())
    assert res["max_peak_mb"] == pytest.approx(max(peaks.values()))
    assert res["within_budget"] is True
    assert res["max_peak_mb"] < res["budget_mb"]
    for key in ("cli_batch", "api_server"):
        curve = res[key]["curve"]
        assert len(curve) >= 2
        rows = [p["rows_done"] for p in curve]
        ts = [p["t_seconds"] for p in curve]
        assert rows[-1] == n
        assert rows == sorted(rows)
        assert ts == sorted(ts)
        assert max(p["rss_mb"] for p in curve) <= res[key]["rss_peak_mb"] + 0.5
        assert res[key]["share_of_budget"] == pytest.approx(
            res[key]["rss_peak_mb"] / res["budget_mb"])


# --------------------------------------------------------------------------- #
# 4. 模型级指标与基线引用
# --------------------------------------------------------------------------- #

def test_model_metrics_recompute_from_confusion_matrix(d):
    m = d["model_metrics"]
    n = d["meta"]["sample_size"]
    assert m["n_scored"] + m["n_rejected_excluded"] == n
    cm = np.asarray(m["confusion_matrix"]["matrix"], dtype=float)
    assert m["confusion_matrix"]["labels"] == CLASSES
    assert cm.shape == (3, 3)
    assert int(cm.sum()) == m["n_scored"]
    assert m["accuracy"] == pytest.approx(float(np.trace(cm) / cm.sum()))
    assert m["error_rate"] == pytest.approx(1.0 - m["accuracy"])
    f1s = []
    for i, cls in enumerate(CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        pc = m["per_class"][cls]
        assert pc["precision"] == pytest.approx(precision)
        assert pc["recall"] == pytest.approx(recall)
        assert pc["f1"] == pytest.approx(f1)
        assert pc["support"] == int(tp + fn)
        assert pc["tp"] == int(tp) and pc["fp"] == int(fp) and pc["fn"] == int(fn)
        f1s.append(f1)
    assert m["macro_f1"] == pytest.approx(float(np.mean(f1s)))
    ci = m["macro_f1_ci95"]
    assert ci["lo"] <= m["macro_f1"] <= ci["hi"]
    assert ci["width"] == pytest.approx(ci["hi"] - ci["lo"])
    assert m["scope"]["in_sample"] is True
    assert m["scope"]["comparable_to_phase3_test"] is False
    assert "0.4167" in m["scope"]["declaration"]


def test_baseline_comparison_quotes_sources(d):
    base = d["baseline_comparison"]
    source = load_json(BASELINE)
    by_name = {r["baseline"]: r for r in source["results"]}
    assert len(base["baselines"]) == len(source["results"])
    for item in base["baselines"]:
        # 名称与原 JSON 对应（阶段二结果名）
        key = item["name"]
        assert key in by_name
        assert item["macro_f1"] == pytest.approx(by_name[key]["macro_f1"])
        assert item["ci_lo"] == pytest.approx(by_name[key]["ci_lo"])
        assert item["ci_hi"] == pytest.approx(by_name[key]["ci_hi"])
        assert "引用" in item["scope"]
    sysm = base["system_2023_sample"]
    m = d["model_metrics"]
    assert sysm["macro_f1"] == pytest.approx(m["macro_f1"])
    assert sysm["ci_lo"] == pytest.approx(m["macro_f1_ci95"]["lo"])
    assert sysm["ci_hi"] == pytest.approx(m["macro_f1_ci95"]["hi"])
    comp = load_json(COMPARISON)
    nb = next(r for r in comp["results"] if str(r["name"]).startswith("MultinomialNB"))
    p3 = base["phase3_reference"]
    assert p3 is not None
    assert p3["macro_f1"] == pytest.approx(nb["macro_f1"])
    assert p3["macro_f1"] == pytest.approx(0.41674, abs=0.0001)


# --------------------------------------------------------------------------- #
# 5. τ 生效验证
# --------------------------------------------------------------------------- #

def test_tau_validation_recomputes(d):
    tv = d["tau_validation"]
    calib = load_json(TAU)
    rec = calib["recommendation"]["scenario_metrics_at_tau"]
    n = tv["n_rows"]
    assert n == d["meta"]["sample_size"]
    assert tv["warning_count"] == d["end_to_end"]["cli_batch"]["counts"]["warning"]
    assert tv["warning_count"] == d["end_to_end"]["api"]["counts"]["warning"]
    measured = tv["warning_count"] / n
    assert tv["measured_trigger_rate"] == pytest.approx(measured)
    assert tv["measured_trigger_rate_pct"] == pytest.approx(measured * 100)
    assert tv["threshold_boundary_violations"] == 0
    for key in ("A_in_sample", "B_refit_2022"):
        comp = tv["comparisons"][key]
        expected = rec[key]["coverage"]
        assert comp["expected_trigger_rate"] == pytest.approx(expected)
        assert comp["deviation_signed_pp"] == pytest.approx((measured - expected) * 100)
        assert comp["deviation_abs_pp"] == pytest.approx(abs(measured - expected) * 100)
        se = math.sqrt(expected * (1 - expected) / n)
        assert comp["binomial_se"] == pytest.approx(se)
        assert comp["z_score"] == pytest.approx((measured - expected) / se)
        assert comp["within_expected_95pct_band"] == (abs(comp["z_score"]) <= 1.96)
    # 标定值 14.44% / 14.09% 量级（四舍五入后）
    assert round(tv["comparisons"]["A_in_sample"]["expected_trigger_rate_pct"], 2) == 14.44
    assert round(tv["comparisons"]["B_refit_2022"]["expected_trigger_rate_pct"], 2) == 14.09
    # 主参照 A：不应出现离谱偏差（>4 SE）
    assert abs(tv["comparisons"]["A_in_sample"]["z_score"]) < 4.0
    lo, hi = tv["measured_ci95_wilson"]["lo"], tv["measured_ci95_wilson"]["hi"]
    assert lo <= measured <= hi


# --------------------------------------------------------------------------- #
# 6. T8 可靠性引用
# --------------------------------------------------------------------------- #

def test_t8_reference_matches_source(d):
    ref = d["reliability_t8"]
    src = load_json(ATTACK)
    assert ref["reused_without_rerun"] is True
    assert ref["source"] == "data/attack_results.json"
    assert ref["overall"] == src["summary"]["overall"]
    assert len(ref["by_category"]) == len(src["summary"]["by_category"])
    for got, orig in zip(ref["by_category"], src["summary"]["by_category"]):
        for key in ("category", "name", "n", "consistent", "inconsistent",
                    "undefined", "pass_rate"):
            assert got[key] == orig[key]
    assert ref["findings_count"] == len(src["findings"])
    assert sum(ref["findings_by_severity"].values()) == ref["findings_count"]
    # T15（Z2-F1）：T8 记录的是 Windows 工作树 CRLF 字节的哈希，而仓库根的
    # `.gitattributes` 现在把文本统一按 LF 检出（`* text=auto eol=lf`）。这里比对
    # 行尾等价的三份字节（原样 / 统一 LF / 统一 CRLF）的 sha256：任何非行尾内容改动
    # 仍会让三个哈希全部变化，测试照样失败。
    raw = ATTACK.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    accepted = {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }
    assert ref["source_sha256"] in accepted


# --------------------------------------------------------------------------- #
# 7. 图表与文档、复跑证据
# --------------------------------------------------------------------------- #

def test_figures_and_docs_generated(d):
    for name in FIG_FILES:
        path = FIGURES / name
        assert path.exists(), f"缺少图 {path}"
        assert path.stat().st_size > 5000, f"图文件过小：{path}"
    assert REPORT.exists()
    text = REPORT.read_text(encoding="utf-8")
    for name in FIG_FILES:
        assert f"../figures/{name}" in text
    for marker in ("表 1", "表 2", "表 3", "表 4", "表 5", "表 6", "表 7", "表 8",
                   "解读", "数据来源", "scripts_dev/system_eval.py", "未明示实现选择"):
        assert marker in text, f"文档缺少 {marker}"
    # 文档数字来自 JSON（抽样哈希前缀、macro F1 与触发率）
    assert d["sample"]["sample_sha256"][:24] in text
    assert f"{d['model_metrics']['macro_f1']:.4f}" in text
    assert f"{d['tau_validation']['measured_trigger_rate_pct']:.2f}%" in text
    # 文档确实写到图表来源命令
    assert "python scripts_dev/make_system_eval_figs.py" in text
    # figure_specs 与生成文件对应
    spec_files = {Path(x["file"]).name for x in d["figure_specs"]}
    assert spec_files == set(FIG_FILES)


def test_reproducibility_evidence(d):
    repro = d.get("reproducibility")
    assert repro is not None, "缺少复跑对比块：需完整复跑两次 scripts_dev/system_eval.py"
    assert repro.get("compatible") is True
    assert repro["deterministic_all_equal"] is True
    assert repro["timing_all_within_tolerance"] is True
    assert repro["all_pass"] is True
    assert len(repro["deterministic_checks"]) >= 20
    assert len(repro["timing_checks"]) >= 10
    assert all(x["equal"] for x in repro["deterministic_checks"])
    assert all(x["within_tolerance"] for x in repro["timing_checks"])
    assert all(x["tolerance"] == 0.25 for x in repro["timing_checks"])
    assert repro["max_timing_relative_diff_pct"] <= 25.0
    fields = {x["field"] for x in repro["deterministic_checks"]}
    assert {"sample_sha256", "cli.warning", "api.warning",
            "model.macro_f1", "tau.measured_trigger_rate"} <= fields


def test_implementation_choices_listed(d):
    choices = d["implementation_choices"]
    assert isinstance(choices, list) and len(choices) >= 8
    assert all(isinstance(c, str) and len(c) > 10 for c in choices)
    text = REPORT.read_text(encoding="utf-8")
    assert choices[0][:20] in text
