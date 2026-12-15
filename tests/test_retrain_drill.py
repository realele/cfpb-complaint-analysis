#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T10：重训演练产物与门禁逻辑的固化测试（只读产物，不重训）。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts_dev"
for path in (str(SRC), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

DRILL_JSON = ROOT / "data" / "retrain_drill.json"
FIG_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"

EXPECTED_FIGS = [
    "fig23_version_timeline.png",
    "fig23_gate_decision.png",
    "fig23_retrain_cost.png",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def drill() -> dict:
    return json.loads(DRILL_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def drill_module():
    path = SCRIPTS / "retrain_drill.py"
    spec = importlib.util.spec_from_file_location("retrain_drill_t10", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# 1. 产物存在与纪律（不读 test.parquet、不覆盖 nb_v1、旧版本成对保留）
# --------------------------------------------------------------------------- #

def test_deliverables_exist():
    assert DRILL_JSON.is_file()
    for name in EXPECTED_FIGS:
        p = FIG_DIR / name
        assert p.is_file() and p.stat().st_size > 10_000, p
    for name in ("retraining_ops.md",):
        assert (ROOT / "docs" / name).is_file()


def test_meta_discipline(drill):
    meta = drill["meta"]
    assert meta["test_used"] is False
    assert meta["test_read_count"] == 0
    assert all("test.parquet" not in f for f in meta["read_files"])
    assert meta["train_path"] == "data/train.parquet"
    assert meta["figures_generated"] is True


def test_nb_v1_never_overwritten(drill):
    inc = drill["versions"]["incumbent"]
    assert inc["sha256_before"] == inc["sha256_after"]
    assert inc["unchanged"] is True
    assert _sha256(MODELS_DIR / "nb_v1.joblib") == inc["sha256_before"]["joblib_sha256"]
    assert _sha256(MODELS_DIR / "nb_v1.model_card.json") == \
        inc["sha256_before"]["card_sha256"]
    assert drill["rejection_drill"]["nb_v1_unchanged"] is True


def test_models_dir_has_nb_v0_pair_and_no_bad_candidate(drill):
    files = sorted(p.name for p in MODELS_DIR.iterdir())
    assert "nb_v0.joblib" in files
    assert "nb_v0.model_card.json" in files
    assert "nb_v1.joblib" in files
    assert "nb_v1.model_card.json" in files
    assert not any("nb_drill_bad" in name for name in files)
    assert set(files) == {
        "nb_v0.joblib", "nb_v0.model_card.json",
        "nb_v1.joblib", "nb_v1.model_card.json",
    }
    assert not Path(drill["rejection_drill"]["artifact"]["temporary_dir"]).exists()


def test_nb_v0_card_is_paired_and_carries_gate_audit(drill):
    card = json.loads((MODELS_DIR / "nb_v0.model_card.json").read_text(encoding="utf-8"))
    assert card["version"] == "nb_v0"
    assert card["artifact"]["file"] == "nb_v0.joblib"
    assert card["training"]["rows"] == 3164780
    assert card["training"]["guard"]["fit_date_max"] == "2022-12-31"
    audit = card["retraining_audit"]
    assert audit["gate"]["decision"] == drill["gate"]["decision"] == "reject"
    assert audit["gate"]["deltas"] == drill["gate"]["deltas"]
    assert audit["gate"]["incumbent_version"] == "nb_v1"
    assert audit["gate"]["checks"] == drill["gate"]["checks"]
    assert card["measurements"]["total_seconds"] is not None
    assert card["measurements"]["peak_rss_mb"] is not None
    assert card["environment"]["scikit_learn"] == drill["meta"]["sklearn"]


def test_nb_v0_bundle_loads_and_predicts_shape():
    import train_nb

    bundle = train_nb.load_bundle(MODELS_DIR / "nb_v0.joblib")
    assert bundle["version"] == "nb_v0"
    frame = [{
        "Product": "Credit card",
        "Issue": "Getting a credit card",
        "Company": "SYNCHRONY FINANCIAL",
        "State": "IL",
        "Submitted via": "Web",
    }]
    proba = train_nb.predict_proba(bundle, frame)
    assert proba.shape == (1, 3)
    assert abs(float(proba.sum()) - 1.0) < 1e-6


# --------------------------------------------------------------------------- #
# 2. 时间切分与门禁规则
# --------------------------------------------------------------------------- #

def test_split_is_temporal_and_disjoint(drill):
    split = drill["split"]
    assert split["sub_train_rows"] == 3164780
    assert split["validation_rows"] == 1291331
    assert split["sub_train_date_max"] == "2022-12-31"
    assert split["validation_date_min"] == "2023-01-01"
    assert split["validation_date_max"] == "2023-12-31"
    assert split["disjoint"] is True


def test_gate_function_rule_boundaries(drill_module):
    evaluate = drill_module.evaluate_gate
    inc = {"macro_f1": 0.5000, "per_class": {"Closed with monetary relief": {"precision": 0.2000}}}
    tol = {"macro_tol": 0.005, "monetary_tol": 0.010}

    # 两项与基准相等 → allow
    same = evaluate(inc, inc, **tol)
    assert same["decision"] == "allow"
    assert same["failed_metrics"] == []

    # 恰好落在容差下限 → 含等号，allow
    floor = evaluate(inc, {
        "macro_f1": 0.4950,
        "per_class": {"Closed with monetary relief": {"precision": 0.1900}},
    }, **tol)
    assert floor["decision"] == "allow"
    assert all(c["passed"] for c in floor["checks"])

    # macro F1 越过容差 1e-6 → reject，且仅该项失败
    macro_fail = evaluate(inc, {
        "macro_f1": 0.494999,
        "per_class": {"Closed with monetary relief": {"precision": 0.2000}},
    }, **tol)
    assert macro_fail["decision"] == "reject"
    assert macro_fail["failed_metrics"] == ["macro_f1"]

    # monetary precision 越过容差 → reject，且仅该项失败
    monetary_fail = evaluate(inc, {
        "macro_f1": 0.5000,
        "per_class": {"Closed with monetary relief": {"precision": 0.189999}},
    }, **tol)
    assert monetary_fail["decision"] == "reject"
    assert monetary_fail["failed_metrics"] == ["monetary_precision"]


def test_gate_nb_v0_vs_nb_v1_matches_rule(drill, drill_module):
    gate = drill["gate"]
    assert gate["decision"] == "reject"
    assert gate["failed_metrics"] == ["macro_f1"]
    assert gate["tolerances"] == {"macro_f1": 0.005, "monetary_precision": 0.010}
    inc, cand = gate["incumbent"], gate["candidate"]
    assert inc["macro_f1"] == 0.545829
    assert cand["macro_f1"] == 0.535363
    assert inc["monetary_precision"] == 0.199752
    assert cand["monetary_precision"] == 0.204452
    assert gate["deltas"]["macro_f1"] == pytest.approx(
        cand["macro_f1"] - inc["macro_f1"], abs=1e-6)
    assert gate["deltas"]["monetary_precision"] == pytest.approx(
        cand["monetary_precision"] - inc["monetary_precision"], abs=1e-6)
    assert gate["deltas"]["macro_f1"] < -gate["tolerances"]["macro_f1"]
    assert gate["deltas"]["monetary_precision"] >= -gate["tolerances"]["monetary_precision"]
    # 用纯函数按 JSON 里的指标重算，结论必须一致
    recomputed = drill_module.evaluate_gate(inc, cand)
    assert recomputed["decision"] == gate["decision"]
    assert recomputed["checks"] == gate["checks"]
    assert gate["validation_slice"]["rows"] == 1291331
    assert gate["scoring_seconds"]["total_wall"] > 0


def test_bad_candidate_passes_structural_checks_but_gate_rejects(drill):
    bad = drill["rejection_drill"]
    structural = bad["structural_startup_check"]
    assert structural["started"] is True
    assert structural["health_http"] == 200
    assert structural["health_status"] == "ok"
    assert all(structural["health_checks"].values())
    assert structural["card_sklearn_version"] == structural["sklearn_version"]
    assert structural["features_match"] is True
    assert structural["bundle_format"] == "cfpb-nb-bundle/1"

    gate = bad["gate"]
    assert gate["decision"] == "reject"
    assert set(gate["failed_metrics"]) == {"macro_f1", "monetary_precision"}
    assert bad["metrics"]["macro_f1"] == 0.151299
    assert bad["metrics"]["monetary_precision"] == 0.000156
    assert gate["deltas"]["macro_f1"] < -0.3
    assert gate["deltas"]["monetary_precision"] < -0.1
    assert bad["artifact"]["in_models_dir"] is False
    assert bad["artifact"]["cleaned_up"] is True
    assert bad["training_slice"]["rows"] == 20000


def test_service_pointer_stays_on_nb_v1_after_rejections(drill):
    after = drill["service_after_rejection"]
    assert after["resolved_model_version"] == "nb_v1"
    assert after["version_payload_model_version"] == "nb_v1"
    assert after["signature_equals_baseline"] is True
    assert after["nb_v1_unchanged"] is True
    assert drill["rejection_drill"]["service_after_rejection"]["pointer_kept_nb_v1"] is True


# --------------------------------------------------------------------------- #
# 3. 回滚演练
# --------------------------------------------------------------------------- #

def test_rollback_drill_versions_and_restore(drill):
    rb = drill["rollback_drill"]
    base = rb["baseline"]
    rollback = rb["rollback_to"]
    restored = rb["restored"]
    ver = rb["verification"]

    assert base["resolved_model_version"] == "nb_v1"
    assert rollback["resolved_model_version"] == "nb_v0"
    assert restored["resolved_model_version"] == "nb_v1"
    for state in (base, rollback, restored):
        assert state["health_http"] == 200 and state["health_ok"] is True
        assert state["version_payload"]["model_version"] == state["resolved_model_version"]
        assert len(state["predictions"]) == 3

    assert ver["app_default_version_baseline"] == "nb_v1"
    assert ver["app_default_version_rollback"] == "nb_v0"
    assert ver["app_default_version_restored"] == "nb_v1"
    assert ver["model_version_changed_probes"] == 3
    assert ver["prediction_label_changed_probes"] == 0
    assert ver["probe_count"] == 3
    assert ver["max_abs_probability_delta"] > 0.01
    assert ver["restored_identical_to_baseline"] is True
    assert ver["in_process_rollback_construct_ms"] < 1000
    assert ver["cli_rollback_to_nb_v0"]["returncode"] == 0
    assert ver["cli_rollback_to_nb_v0"]["model_version"] == "nb_v0"
    assert ver["cli_restored_nb_v1"]["returncode"] == 0
    assert ver["cli_restored_nb_v1"]["model_version"] == "nb_v1"
    assert ver["cli_rollback_to_nb_v0"]["wall_seconds"] > 0
    assert rb["nb_v0_artifact_present"] is True


# --------------------------------------------------------------------------- #
# 4. 成本、资源、交叉核对、图表与报告步骤
# --------------------------------------------------------------------------- #

def test_cost_and_resources_within_budget(drill):
    cost = drill["cost_claim"]
    timing = drill["timing"]
    res = drill["resources"]
    assert cost["nb_v0_train_total_seconds"] > cost["nb_v0_fit_seconds"] > 0
    assert cost["gate_eval_seconds"] > 0
    assert cost["retrain_plus_gate_seconds"] == pytest.approx(
        cost["nb_v0_train_total_seconds"] + cost["gate_eval_seconds"], abs=0.05)
    assert cost["validation_rows"] == 1291331
    assert 0 < cost["gate_seconds_per_1000_rows"] < 0.1
    assert timing["pipeline_total_seconds"] > 0
    assert timing["end_to_end_with_figures_seconds"] >= timing["pipeline_total_seconds"]
    assert res["within_budget"] is True
    assert 0 < res["peak_rss_mb"] <= res["budget_mb"] == 4096.0
    assert res["peak_rss_mb"] == cost["peak_rss_mb"]


def test_cross_checks_match_t7(drill):
    cc = drill["cross_checks"]
    assert cc["nb_v1_error_rate_vs_T7_A_in_sample"]["match_within_1e-6"] is True
    assert cc["nb_v0_error_rate_vs_T7_B_refit_2022"]["match_within_1e-6"] is True
    assert drill["gate"]["incumbent"]["error_rate"] == 0.35605
    assert drill["gate"]["candidate"]["error_rate"] == 0.371914


def test_drill_steps_table_complete_and_all_pass(drill):
    steps = drill["drill_steps"]
    assert [s["id"] for s in steps] == list(range(1, 9))
    for step in steps:
        assert step["expected"] and step["actual"] and step["evidence"]
        assert step["conclusion"].startswith("PASS"), step
    # 第 3 步的关键结论：门禁对 nb_v0 判 REJECT
    assert "REJECT" in steps[2]["actual"]
    # 第 6 步的关键结论：坏候选被门禁拦住、nb_v1 未被覆盖
    assert "REJECT" in steps[5]["actual"]
    assert "哈希不变=True" in steps[5]["actual"]


def test_figures_generated_and_referenced(drill):
    figs = drill["figures"]
    assert figs["generated"] is True
    assert figs["files"] == EXPECTED_FIGS
    assert figs["render_seconds"] > 0
    for name in EXPECTED_FIGS:
        p = FIG_DIR / name
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert p.stat().st_size > 50_000
