#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T7 产物（``data/tau_calibration.json`` + τ 常量）的一致性测试。

这些测试**不跑模型、不读任何 parquet**（连 train 都不读）：标定实验本身由
``scripts_dev/calibrate_tau.py`` 负责，这里只钉住三件事——

  1. **内部自洽**：JSON 里的触发率、错误率、代价和各自的计数能互相对上；
     网格的单调性成立；推荐 τ 在网格里、在两个口径里都有对应的行。
  2. **推荐规则可复核**：推荐点确实满足"两个口径触发率 ≤ 产能、命中率 ≥ 下限"，
     且**再往上一格就不满足**（否则"取最大 τ"这条规则没被执行）。
  3. **常量不漂移**：``service.LOW_CONFIDENCE_TAU`` 必须等于 JSON 的推荐值；
     报告素材（三张图 + 文档）存在，且文档里引用的 τ 与 JSON 一致。

为什么值得单独一个文件：τ 是唯一一个"改了服务行为却不会有任何测试变红"的常量，
它同时被 ``src/service.py``、``docs/interface.md``、报告正文三处引用。把"三处必须
是同一个数"写成测试，比在三个地方各写一遍注释可靠。

运行::

    pytest tests/test_tau.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import service as S  # noqa: E402

CALIB = ROOT / "data" / "tau_calibration.json"
COMPARISON = ROOT / "data" / "model_comparison.json"
REPORT = ROOT / "docs" / "tau_calibration.md"
FIGURES = [ROOT / "figures" / name for name in
           ("fig16_tau_scan.png", "fig17_tau_cost.png", "fig18_tau_maxp_hist.png")]

SCEN = ("A_in_sample", "B_refit_2022")


@pytest.fixture(scope="module")
def calib() -> dict:
    if not CALIB.exists():
        pytest.skip("data/tau_calibration.json 不存在：先跑 scripts_dev/calibrate_tau.py")
    return json.loads(CALIB.read_text(encoding="utf-8"))


def rows(calib: dict, key: str) -> list[dict]:
    return calib["scenarios"][key]["grid"]


# --------------------------------------------------------------------------- #
# 1. 实验纪律
# --------------------------------------------------------------------------- #

def test_test_parquet_never_read(calib):
    """测试集零使用是决策日志 #22/#30 的硬约束，JSON 必须自己留下证据。"""
    meta = calib["meta"]
    assert meta["test_used"] is False
    assert meta["test_read_count"] == 0
    assert all("test.parquet" not in name.lower() for name in meta["read_files"])
    assert any("train.parquet" in name for name in meta["read_files"])


def test_protocol_matches_phase3_split(calib):
    """验证集口径必须与阶段三调参一致：同一份 model_comparison.json 的 tuning_split。"""
    reference = json.loads(COMPARISON.read_text(encoding="utf-8"))
    tuning = reference["meta"]["protocol"]["tuning_split"]
    protocol = calib["meta"]["protocol"]
    assert protocol["n_validation"] == tuning["n_validation"]
    assert protocol["n_sub_train"] == tuning["n_sub_train"]
    assert protocol["sub_train_end"] == tuning["sub_train_end"]
    assert protocol["validation"] == f"{tuning['validation_start']} ~ {tuning['validation_end']}"


# --------------------------------------------------------------------------- #
# 2. 内部自洽
# --------------------------------------------------------------------------- #

def test_grid_is_the_declared_union(calib):
    grid = calib["meta"]["grid"]
    coarse, fine = set(grid["coarse"]), set(grid["fine"])
    assert grid["n_points"] == len(coarse | fine)
    for key in SCEN:
        assert [r["tau"] for r in rows(calib, key)] == sorted(coarse | fine)


def test_each_row_counts_reconcile(calib):
    """触发条数、各类拆分、错误条数三者必须互相对上（差一条就说明统计口径错了）。"""
    for key in SCEN:
        n_rows = calib["scenarios"][key]["n_rows"]
        n_errors = calib["scenarios"][key]["n_errors"]
        for r in rows(calib, key):
            by_class = r["by_predicted_class"]
            assert sum(c["n_triggered"] for c in by_class.values()) == r["n_triggered"]
            assert sum(c["n_error"] for c in by_class.values()) == r["errors_captured"]
            assert r["n_triggered"] == pytest.approx(r["coverage"] * n_rows, abs=1)
            assert r["errors_captured"] <= n_errors
            if r["n_triggered"]:
                assert r["err_triggered"] == pytest.approx(
                    r["errors_captured"] / r["n_triggered"])
            assert r["error_capture"] == pytest.approx(r["errors_captured"] / n_errors)


def test_cost_formula_recomputes(calib):
    """代价指标必须能从计数重算出来（权重是假设，公式是契约）。"""
    for key in SCEN:
        n_rows = calib["scenarios"][key]["n_rows"]
        n_errors = calib["scenarios"][key]["n_errors"]
        for r in rows(calib, key):
            missed = n_errors - r["errors_captured"]
            assert r["cost_per_1k"] == pytest.approx(
                (r["n_triggered"] + missed) / n_rows * 1000, rel=1e-9)
            assert r["cost_per_1k_w3_1"] == pytest.approx(
                (r["n_triggered"] + 3 * missed) / n_rows * 1000, rel=1e-9)


def test_monotonicity(calib):
    """τ 越大触发的越多、捕获的错误越多——这两条是定义决定的，不成立就是算错了。"""
    for key in SCEN:
        grid = rows(calib, key)
        for prev, cur in zip(grid, grid[1:]):
            assert cur["coverage"] >= prev["coverage"]
            assert cur["errors_captured"] >= prev["errors_captured"]
            assert cur["monetary_errors_captured"] >= prev["monetary_errors_captured"]


# --------------------------------------------------------------------------- #
# 3. 推荐规则
# --------------------------------------------------------------------------- #

def test_recommendation_is_max_feasible_tau(calib):
    """推荐点满足两条判据，且网格上一格违反至少一条（验证"取最大"确实被执行）。"""
    rec = calib["recommendation"]
    tau = rec["tau"]
    capacity = rec["capacity_assumption"]
    floor = rec["hit_rate_floor"]

    at_tau = {key: next(r for r in rows(calib, key) if r["tau"] == tau) for key in SCEN}
    for key in SCEN:
        assert at_tau[key]["coverage"] <= capacity
        assert at_tau[key]["err_triggered"] >= floor

    bigger = [r["tau"] for r in rows(calib, SCEN[0]) if r["tau"] > tau]
    assert bigger, "推荐点之后网格必须还有点，否则'最大可行'无从验证"
    next_tau = min(bigger)
    next_rows = {key: next(r for r in rows(calib, key) if r["tau"] == next_tau) for key in SCEN}
    violated = any(r["coverage"] > capacity or r["err_triggered"] < floor
                   for r in next_rows.values())
    assert violated, f"τ={next_tau} 仍满足两条判据，推荐值应更大"


def test_cross_protocol_gap_is_small(calib):
    """两个口径在推荐点必须接近——这是"τ 不是某个口径的偶然产物"的证据。"""
    gap = calib["recommendation"]["cross_protocol_gap"]
    assert gap["coverage_pp"] < 2.0
    assert gap["err_triggered_pp"] < 5.0


def test_placeholder_tau_is_nearly_inert(calib):
    """占位 0.5 几乎不触发、0.55 跨过断崖：这是本任务立项时的观察，必须还能复现。"""
    for key in SCEN:
        at_050 = next(r for r in rows(calib, key) if r["tau"] == 0.50)
        at_055 = next(r for r in rows(calib, key) if r["tau"] == 0.55)
        assert at_050["coverage"] < 0.005
        assert 0.05 < at_055["coverage"] < 0.25
        assert at_055["coverage"] / max(at_050["coverage"], 1e-9) > 20


# --------------------------------------------------------------------------- #
# 4. 落地点：常量 / 文档 / 图
# --------------------------------------------------------------------------- #

def test_service_constant_matches_calibration(calib):
    """τ 常量的唯一事实源是 JSON；两处不一致说明有人只改了一边。"""
    assert S.LOW_CONFIDENCE_TAU == calib["recommendation"]["tau"]
    assert S.LOW_CONFIDENCE_TAU != 0.5, "0.5 是 T5 的占位值，T7 应已替换"


def test_warning_text_has_no_placeholder_wording(calib):
    """告警文案不能再自称"占位/待标定"——它会被 CLI 打印、被 interface.md 引用。"""
    text = S.LOW_CONFIDENCE_WARNING.format(p=0.5, tau=S.LOW_CONFIDENCE_TAU)
    assert "占位" not in text and "待 T7" not in text
    assert "tau_calibration.json" in text
    assert "建议人工复核" in text


def test_report_and_figures_exist(calib):
    """报告素材是交付物的一部分：文档里的 τ 必须与 JSON 一致，三张图必须在。"""
    assert REPORT.exists()
    assert f"{calib['recommendation']['tau']:g}" in REPORT.read_text(encoding="utf-8")
    for path in FIGURES:
        assert path.exists() and path.stat().st_size > 10_000, f"{path.name} 缺失或过小"
