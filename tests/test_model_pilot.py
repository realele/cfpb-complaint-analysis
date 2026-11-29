#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/model_pilot.py 的自动化测试（T3.1）。

覆盖作业要求的三项 + 若干回归保护：

  1. **抽样可复现性**：同种子同结果、换种子不同、分层比例不漂、行数精确；
  2. **时间边界不交叉**：sub-train ≤ 2022-12-31 < validation，且边界当天的行归位正确；
  3. **pilot_results.json 结构完整**：9 个模型的字段齐全（真实产物存在时校验，
     不存在时用合成记录校验 schema，保证新克隆也能跑通）；
  4. 评估函数与 sklearn 的 macro F1 / 分类别 F1 一致；
  5. ``_record`` 的输出必然包含 ``REQUIRED_RESULT_FIELDS`` 的全部键；
  6. ``ResourceProbe`` 能给出非负的内存增量。

测试全部用合成数据，不依赖 data/ 下的真实 parquet——单测跑得快，也不会因为
数据文件缺失而红。

运行::

    pytest tests/test_model_pilot.py -v
    pytest -q                     # 全量（含阶段一/二/三的旧测试）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import model_pilot as MP  # noqa: E402

TARGET = MP.TARGET
FEATURES = MP.FEATURES
EXP = "Closed with explanation"
NONMON = "Closed with non-monetary relief"
MON = "Closed with monetary relief"
CLASSES = list(MP.TARGET_CLASSES)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "data" / "pilot_results.json"


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #

def make_frame(n_exp: int, n_nonmon: int, n_mon: int, start: str, freq_days: int = 7) -> pd.DataFrame:
    """构造带日期、按三类数量指定的合成 DataFrame。

    行序固定（先 explanation、再 non-monetary、最后 monetary），日期从 start 起
    按 ``freq_days`` 天递增。这样时间切分的期望结果是可手算的。
    """
    labels = [EXP] * n_exp + [NONMON] * n_nonmon + [MON] * n_mon
    n = len(labels)
    dates = pd.date_range(start=start, periods=n, freq=f"{freq_days}D")
    return pd.DataFrame({
        "Date received": dates,
        TARGET: labels,
        "Product": ["Credit reporting or other personal consumer reports"] * n,
        "Issue": ["Incorrect information on your report"] * n,
        "Company": ["EQUIFAX, INC."] * n,
        "State": ["CA"] * n,
        "Submitted via": ["Web"] * n,
    })


@pytest.fixture(scope="module")
def split_frame() -> pd.DataFrame:
    """跨 2022 / 2023 边界的合成数据：前 60 行在 2022 年，后 40 行在 2023 年。"""
    early = make_frame(40, 15, 5, start="2022-06-01", freq_days=3)   # 60 行，2022-06-01 ~ 2022-11-25
    late = make_frame(20, 15, 5, start="2023-01-05", freq_days=9)    # 40 行，2023-01-05 ~ 2023-12-14
    return pd.concat([early, late], ignore_index=True)


# --------------------------------------------------------------------------- #
# 1. 抽样可复现性（作业要求项）
# --------------------------------------------------------------------------- #

def test_01_sampling_is_reproducible_with_same_seed():
    """同一种子抽两次，得到的行号必须完全一致。"""
    y = np.array([EXP] * 600 + [NONMON] * 300 + [MON] * 100)
    a = MP.stratified_sample_indices(y, 200, seed=42)
    b = MP.stratified_sample_indices(y, 200, seed=42)
    np.testing.assert_array_equal(a, b)


def test_02_sampling_changes_with_different_seed():
    """换种子必须换样本，否则 random_state 没生效。"""
    y = np.array([EXP] * 600 + [NONMON] * 300 + [MON] * 100)
    a = MP.stratified_sample_indices(y, 200, seed=42)
    b = MP.stratified_sample_indices(y, 200, seed=43)
    assert not np.array_equal(a, b)


def test_03_sampling_is_stratified_and_exact():
    """行数精确等于 n，每个类别的抽取比例与总体一致（±2 个百分点）。"""
    y = np.array([EXP] * 700 + [NONMON] * 250 + [MON] * 50)
    idx = MP.stratified_sample_indices(y, 300, seed=7)

    assert len(idx) == 300
    assert len(np.unique(idx)) == 300, "抽样不应出现重复行号"
    assert np.all(np.diff(idx) > 0), "返回的行号应升序（与原始行序解耦）"

    picked = y[idx]
    for cls in (EXP, NONMON, MON):
        overall = float(np.mean(y == cls))
        sampled = float(np.mean(picked == cls))
        assert abs(sampled - overall) < 0.02, f"{cls} 分层失败：{sampled:.3f} vs {overall:.3f}"


def test_04_sampling_rejects_impossible_sizes():
    """抽样行数非法时要报错，而不是静默返回错的结果。"""
    y = np.array([EXP] * 10 + [NONMON] * 5)
    with pytest.raises(ValueError):
        MP.stratified_sample_indices(y, 0)
    with pytest.raises(ValueError):
        MP.stratified_sample_indices(y, len(y) + 1)


def test_05_sample_frame_keeps_counts_reproducible(split_frame):
    """sample_frame 同种子两次调用得到完全相同的数据（端到端可复现）。"""
    a = MP.sample_frame(split_frame, 50, 42, "test")
    b = MP.sample_frame(split_frame, 50, 42, "test")
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 50


# --------------------------------------------------------------------------- #
# 2. 时间边界不交叉（作业要求项）
# --------------------------------------------------------------------------- #

def test_06_time_split_has_no_overlap(split_frame):
    """sub-train 最晚日期必须早于 validation 最早日期，且两侧都非空。"""
    sub, val = MP.time_split(split_frame)

    assert not sub.empty and not val.empty
    assert sub["Date received"].max() <= MP.SUB_TRAIN_END
    assert val["Date received"].min() >= MP.VAL_START
    assert sub["Date received"].max() < val["Date received"].min()


def test_07_time_split_boundary_rows_land_on_correct_side():
    """cutoff 当天（含 23:59:59）的行属 sub-train，2023-01-01 00:00 的行属 validation。"""
    df = pd.DataFrame({
        "Date received": pd.to_datetime([
            "2022-12-31 00:00:00",
            "2022-12-31 23:59:59",
            "2023-01-01 00:00:00",
            "2023-12-31 23:59:59",
            "2024-01-01 00:00:00",
        ]),
        TARGET: [EXP, EXP, NONMON, MON, EXP],
        "Product": ["p"] * 5,
        "Issue": ["i"] * 5,
        "Company": ["c"] * 5,
        "State": ["s"] * 5,
        "Submitted via": ["w"] * 5,
    })
    sub, val = MP.time_split(df)

    assert len(sub) == 2, "2022-12-31 的两行都应进 sub-train"
    assert len(val) == 2, "2023 年的两行都应进 validation"
    assert val["Date received"].max() < pd.Timestamp("2024-01-01"), "2024 年的行不该进 validation"


def test_08_time_split_raises_when_a_side_is_empty():
    """validation 池为空时必须报错，而不是返回空表让下游算出 0 分。"""
    df = make_frame(10, 5, 2, start="2022-01-01", freq_days=1)
    with pytest.raises(ValueError):
        MP.time_split(df)


# --------------------------------------------------------------------------- #
# 3. 评估与记录结构
# --------------------------------------------------------------------------- #

def test_09_evaluate_matches_sklearn():
    """evaluate_predictions 的 macro F1 与分类别 F1 必须与 sklearn 完全一致。"""
    rng = np.random.default_rng(0)
    y_true = rng.choice(CLASSES, size=500, p=[0.6, 0.35, 0.05])
    y_pred = rng.choice(CLASSES, size=500, p=[0.55, 0.4, 0.05])

    out = MP.evaluate_predictions(y_true, y_pred)

    assert out["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0), abs=1e-6)
    for key, cls in zip(MP.F1_KEYS, CLASSES):
        assert out[key] == pytest.approx(
            f1_score(y_true, y_pred, labels=[cls], average="macro", zero_division=0), abs=1e-6)
    assert 0.0 <= out["accuracy"] <= 1.0
    assert np.array(out["confusion_matrix"]).sum() == len(y_true)


def test_10_record_has_all_required_fields():
    """_record 产出的字典必须包含 REQUIRED_RESULT_FIELDS 的每个键（schema 契约）。"""
    metrics = MP.evaluate_predictions([EXP, NONMON, MON], [EXP, EXP, MON])
    rec = MP._record("k", "名字", "线性", metrics, 1.0, 0.1, None, notes="n")

    for field in MP.REQUIRED_RESULT_FIELDS:
        assert field in rec, f"结果记录缺少字段 {field}"
    assert rec["key"] == "k"
    assert rec["status"] == "OK"
    assert rec["interpretability"] == MP.INTERPRETABILITY["线性"]
    # 6 位小数四舍五入后仍在合法区间
    assert 0.0 <= rec["macro_f1"] <= 1.0


def test_11_record_without_metrics_keeps_none():
    """SKIPPED / 无法评估的模型也要有完整字段（值为 None），前端/测试不会 KeyError。"""
    rec = MP._record("lightgbm", "LightGBM", "提升集成", None, None, None, None,
                     notes="未安装", status="SKIPPED")
    for field in MP.REQUIRED_RESULT_FIELDS:
        assert field in rec
    assert rec["status"] == "SKIPPED"
    assert rec["macro_f1"] is None
    assert "per_class" not in rec, "没有指标时不应生成 per_class"


def test_12_resource_probe_reports_memory():
    """ResourceProbe 应给出峰值与增量，且增量非负。"""
    with MP.ResourceProbe() as probe:
        _ = [float(i) for i in range(200_000)]
    if MP.psutil is None:  # pragma: no cover
        pytest.skip("psutil 未安装，跳过内存探测测试")
    assert probe.peak_mb is not None
    assert probe.peak_mb >= probe.rss_before_mb
    assert probe.delta_mb >= 0.0


# --------------------------------------------------------------------------- #
# 4. pilot_results.json 结构完整（作业要求项）
# --------------------------------------------------------------------------- #

MODEL_KEYS = ["majority", "lookup_pi", "lookup_pic", "logistic_regression",
              "decision_tree", "naive_bayes", "random_forest",
              "hist_gradient_boosting", "lightgbm"]


@pytest.mark.skipif(not RESULTS_JSON.exists(),
                    reason="data/pilot_results.json 尚未生成（先跑 python src/model_pilot.py）")
def test_13_pilot_results_json_is_complete():
    """真实产物：9 个模型 + 划分口径 + 时间戳 + 排除佐证，字段一个不少。"""
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # --- meta：划分口径与时间戳 ---
    meta = payload["meta"]
    assert meta["generated_at"], "缺少运行时间戳"
    assert meta["seed"] == MP.SEED
    assert meta["split"]["cutoff_sub_train_end"] == "2022-12-31"
    assert meta["split"]["validation_start"] == "2023-01-01"
    assert meta["split"]["n_sub_train_sample"] > 0
    assert meta["split"]["n_validation_sample"] > 0
    assert meta["test_used"] is False, "pilot 不允许使用测试集"

    # --- results：9 个模型，每个字段齐全 ---
    results = payload["results"]
    assert len(results) == 9, f"应有 9 个模型，实际 {len(results)}"
    keys = [r["key"] for r in results]
    assert keys == MODEL_KEYS, f"模型清单/顺序不符：{keys}"

    for rec in results:
        for field in MP.REQUIRED_RESULT_FIELDS:
            assert field in rec, f"{rec.get('key')} 缺少字段 {field}"
        if rec["status"] == "OK":
            assert rec["macro_f1"] is not None
            for key in MP.F1_KEYS:
                assert 0.0 <= rec[key] <= 1.0, f"{rec['key']}.{key} 越界：{rec[key]}"
            assert rec["train_seconds"] >= 0 and rec["predict_seconds"] >= 0

    # --- 排名与建议 ---
    assert len(payload["ranking"]) == len([r for r in results if r["status"] == "OK"])
    assert payload["recommendation"]["lines"], "建议文本为空"
    assert payload["recommendation"]["enter_full_comparison"], "没有推荐任何模型进正式对照"

    # --- 排除佐证 ---
    probes = payload["exclusion_probes"]
    assert {p["key"] for p in probes} == {"knn", "linear_svc"}
    for probe in probes:
        assert probe["status"] == "EXCLUDED"
        assert probe["excluded_reason"]


def test_14_json_roundtrip_is_serializable():
    """结果必须能被 json 原样写盘（没有 numpy 标量混进去）。"""
    metrics = MP.evaluate_predictions([EXP, NONMON, MON], [EXP, EXP, MON])
    rec = MP._record("k", "n", "线性", metrics, 0.5, 0.05, None, notes="x")
    text = json.dumps({"results": [rec]}, ensure_ascii=False)
    assert json.loads(text)["results"][0]["macro_f1"] == rec["macro_f1"]
