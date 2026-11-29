#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/model_ablation.py 的自动化测试（T3.4）。

覆盖任务书要求的四项：

  1. **消融配置与对照点的特征列差集**：去掉 Company 后 one-hot 列数恰好减少
     Company 的**观测**类别数；再去掉 State + Submitted via 后恰好减少这两列之和。
  2. **学习曲线抽样比例正确且逐级嵌套**：1% ⊂ 10% ⊂ 50% ⊂ 100%，每级行数
     与比例相符、类别比例与总体一致。
  3. **种子敏感性三次运行的配置除种子外完全一致**（配置构造与 JSON 自检两层）。
  4. **结果 JSON 结构完整性**：结构不合法必须抛错，合法必须通过。

另外钉住两个容易静默失效的点：

  5. ``observed_categories`` 必须忽略 dtype 里「声明了但本份数据没出现」的类别
     —— T3.3 踩过同一个坑（子表保留整份类别表，导致未见公司被当成已见）；
  6. ``CodeEncoder`` 对未见取值必须给 -1（LightGBM 走缺失分支），不能悄悄变成
     某个已见类别的码。

测试全部用合成数据，不依赖 data/ 下的真实 parquet；真实产物存在时额外校验一次。

运行::

    pytest tests/test_model_ablation.py -v
    pytest -q                     # 全量
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import model_ablation as AB  # noqa: E402
import model_full as MF  # noqa: E402

TARGET = AB.TARGET
FEATURES = AB.FEATURES
EXP = "Closed with explanation"
NONMON = "Closed with non-monetary relief"
MON = "Closed with monetary relief"
CLASSES = list(AB.TARGET_CLASSES)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "data" / "ablation_results.json"


# --------------------------------------------------------------------------- #
# 合成数据
# --------------------------------------------------------------------------- #

def make_frame(rows: list[dict], *, categorical: bool = True) -> pd.DataFrame:
    """按行字典造含 FEATURES + TARGET 的 DataFrame（默认 category dtype，与 parquet 一致）。"""
    df = pd.DataFrame(rows)
    for col in FEATURES:
        df[col] = df[col].astype(str)
        if categorical:
            df[col] = df[col].astype("category")
    df[TARGET] = df[TARGET].astype(str)
    return df


def make_biased_frame(n_per_class: int = 2000, seed: int = 0) -> pd.DataFrame:
    """三类不均衡、特征与类别有相关性的合成集，供抽样与上下文测试用。"""
    rng = np.random.default_rng(seed)
    labels = [EXP] * int(n_per_class * 0.6) + [NONMON] * int(n_per_class * 0.35) \
        + [MON] * int(n_per_class * 0.05)
    n = len(labels)
    rows = []
    for i in range(n):
        y = labels[i]
        rows.append({
            "Product": f"P{rng.integers(0, 3)}",
            "Issue": f"I{rng.integers(0, 5)}",
            "Company": f"C{rng.integers(0, 6)}_{y[:3]}",
            "State": f"S{rng.integers(0, 4)}",
            "Submitted via": f"V{rng.integers(0, 2)}",
            TARGET: y,
        })
    return make_frame(rows)


# --------------------------------------------------------------------------- #
# 1. 特征列差集
# --------------------------------------------------------------------------- #

def test_feature_sets_are_subsequences_of_features():
    """三套特征必须是 FEATURES 的子序列：列序一变，one-hot 列与 LightGBM 下标就错位。"""
    for name, feats in AB.FEATURE_SETS.items():
        assert list(feats) == [f for f in FEATURES if f in feats], name
        assert set(feats) <= set(FEATURES), name
    assert len(AB.FEATURE_SETS["full"]) == 5
    assert len(AB.FEATURE_SETS["no_company"]) == 4
    assert len(AB.FEATURE_SETS["no_state_no_via"]) == 3
    assert "Company" in AB.FEATURE_SETS["full"]
    assert "Company" not in AB.FEATURE_SETS["no_company"]
    assert "State" not in AB.FEATURE_SETS["no_state_no_via"]
    assert "Submitted via" not in AB.FEATURE_SETS["no_state_no_via"]


def test_drop_company_reduces_one_hot_columns_by_company_cardinality():
    """去 Company 后 one-hot 列数恰好减少 Company 的观测类别数（其余列不变）。"""
    sub = make_biased_frame(600)
    val = sub.iloc[:50]
    ctx = AB.RunContext(sub, val)

    enc_full, X_full = ctx.sparse(AB.FEATURE_SETS["full"])
    enc_no_c, X_no_c = ctx.sparse(AB.FEATURE_SETS["no_company"])

    n_company = len(AB.observed_categories(sub["Company"]))
    assert n_company > 1
    assert enc_full.n_features_in_ == 5
    assert enc_no_c.n_features_in_ == 4
    assert X_full.shape[1] - X_no_c.shape[1] == n_company
    assert AB.n_one_hot_columns(enc_full) - AB.n_one_hot_columns(enc_no_c) == n_company


def test_feature_set_columns_match_observed_vocabulary():
    """三套特征的 one-hot 列数都等于「各自特征观测类别数之和」。

    注意不能拿「4 特征 → 3 特征」的列数差去对 State+Via 的类别数：3 特征集把
    Company 加了回来，差值里同时含「加回 Company」与「删掉 State+Via」两项。
    """
    sub = make_biased_frame(600)
    ctx = AB.RunContext(sub, sub.iloc[:50])
    for name, feats in AB.FEATURE_SETS.items():
        enc, X = ctx.sparse(feats)
        expected = sum(len(AB.observed_categories(sub[col])) for col in feats)
        assert X.shape[1] == expected, name
        assert AB.n_one_hot_columns(enc) == expected, name
        assert list(enc.feature_names_in_) == list(feats), name

    enc_min, _ = ctx.sparse(AB.FEATURE_SETS["no_state_no_via"])
    assert "State" not in list(enc_min.feature_names_in_)
    assert "Submitted via" not in list(enc_min.feature_names_in_)


def test_observed_categories_ignores_unused_dtype_categories():
    """子表里「声明了但没出现」的类别不能进入编码表（T3.3 踩过的坑）。"""
    sub = make_biased_frame(600)
    # iloc 取子表：category dtype 仍带着整份类别表
    small = sub.iloc[:60]
    declared = set(sub["Company"].cat.categories)
    observed = set(AB.observed_categories(small["Company"]))
    assert observed <= declared
    assert observed == set(small["Company"].astype(str))
    assert len(observed) < len(declared) or len(observed) == len(declared)


def test_one_hot_vocabulary_follows_observed_categories():
    """one-hot 的 categories_ 只含观测到的取值，列数不等于 dtype 声明的类别数。"""
    sub = make_biased_frame(600)
    small = sub.iloc[:40]
    ctx = AB.RunContext(small, sub.iloc[40:60])
    enc, _ = ctx.sparse(AB.FEATURE_SETS["full"])
    for col, cats in zip(AB.FEATURE_SETS["full"], enc.categories_):
        assert set(cats) == set(small[col].astype(str)), col


# --------------------------------------------------------------------------- #
# 2. 学习曲线抽样
# --------------------------------------------------------------------------- #

def test_nested_indices_sizes_match_fractions():
    y = MF.encode_labels_fast(make_biased_frame(4000)[TARGET])
    idx = AB.nested_stratified_indices(y, AB.CURVE_FRACTIONS, seed=42)
    for f in AB.CURVE_FRACTIONS:
        expected = len(y) if f >= 1.0 else int(len(y) * f)
        assert abs(len(idx[f]) - expected) <= len(CLASSES)   # 每类四舍五入的累积误差
    assert len(idx[1.0]) == len(y)
    assert len(set(idx[1.0].tolist())) == len(y)             # 100% 不重不漏


def test_nested_indices_are_strictly_nested():
    """1% ⊂ 10% ⊂ 50% ⊂ 100%：否则曲线上的点不是「同一批数据多看一点」。"""
    y = MF.encode_labels_fast(make_biased_frame(4000)[TARGET])
    idx = AB.nested_stratified_indices(y, AB.CURVE_FRACTIONS, seed=42)
    ordered = sorted(AB.CURVE_FRACTIONS)
    for a, b in zip(ordered, ordered[1:]):
        assert np.all(np.isin(idx[a], idx[b])), f"{a} 不是 {b} 的子集"
        assert len(np.setdiff1d(idx[b], idx[a])) > 0


def test_nested_indices_keep_class_proportions():
    df = make_biased_frame(4000)
    y = MF.encode_labels_fast(df[TARGET])
    overall = AB.class_share(y)
    idx = AB.nested_stratified_indices(y, (0.01, 0.1, 0.5), seed=42)
    for f in (0.01, 0.1, 0.5):
        share = AB.class_share(y[idx[f]])
        for cls in CLASSES:
            assert abs(share[cls] - overall[cls]) < 0.02, (f, cls, share[cls], overall[cls])


def test_nested_indices_deterministic_and_seed_sensitive():
    y = MF.encode_labels_fast(make_biased_frame(3000)[TARGET])
    a = AB.nested_stratified_indices(y, (0.1, 0.5), seed=42)
    b = AB.nested_stratified_indices(y, (0.1, 0.5), seed=42)
    c = AB.nested_stratified_indices(y, (0.1, 0.5), seed=7)
    assert np.array_equal(a[0.1], b[0.1]) and np.array_equal(a[0.5], b[0.5])
    assert not np.array_equal(a[0.5], c[0.5])


def test_nested_indices_reject_tiny_fraction():
    """比例小到某类别一行都取不到时必须报错，而不是静默产出空类别。"""
    y = np.array([0] * 100 + [1] * 3 + [2] * 2, dtype=np.int8)
    with pytest.raises(ValueError):
        AB.nested_stratified_indices(y, (0.01,), seed=42)


# --------------------------------------------------------------------------- #
# 3. 种子敏感性配置
# --------------------------------------------------------------------------- #

def test_lgbm_config_differs_only_in_seed():
    cfgs = [AB.lgbm_config(features=AB.FEATURE_SETS["full"], seed=s) for s in (0, 1, 42)]
    base = cfgs[0]
    for cfg in cfgs[1:]:
        diff = {k for k in base if base[k] != cfg[k]}
        assert diff == {"seed"}, diff
    assert [c["seed"] for c in cfgs] == [0, 1, 42]


def test_lgbm_config_records_expected_values():
    cfg = AB.lgbm_config(num_leaves=63, learning_rate=0.1, n_rounds=94,
                         features=AB.FEATURE_SETS["full"], seed=42)
    assert cfg["num_leaves"] == 63 and cfg["learning_rate"] == 0.1
    assert cfg["n_estimators"] == 94 and cfg["class_weight"] == "balanced"
    assert cfg["deterministic"] is True
    assert cfg["categorical_features"] == list(FEATURES)


def test_weight_ablation_turns_off_class_weight_only():
    on = AB.lgbm_config(features=AB.FEATURE_SETS["full"])
    off = AB.lgbm_config(features=AB.FEATURE_SETS["full"], class_weight=None)
    assert {k for k in on if on[k] != off[k]} == {"class_weight"}
    assert AB.lr_config(class_weight=None)["class_weight"] is None
    assert AB.lr_config()["class_weight"] == "balanced"


# --------------------------------------------------------------------------- #
# 4. CodeEncoder 的未见类别
# --------------------------------------------------------------------------- #

def test_code_encoder_maps_unseen_to_minus_one():
    train = make_biased_frame(300)
    unseen = make_frame([{**{c: "ZZZ_UNSEEN" for c in FEATURES}, TARGET: EXP}] * 2)
    enc = AB.CodeEncoder(FEATURES).fit(train)
    codes = enc.transform(unseen)
    assert codes.shape == (2, len(FEATURES))
    assert (codes == -1).all()


def test_code_encoder_uses_observed_categories_only():
    sub = make_biased_frame(400)
    enc = AB.CodeEncoder(FEATURES).fit(sub.iloc[:50])
    for col in FEATURES:
        assert list(enc.categories_[col]) == AB.observed_categories(sub.iloc[:50][col])


# --------------------------------------------------------------------------- #
# 5. 结果 JSON 结构（合成 payload + 真实产物）
# --------------------------------------------------------------------------- #

def _metrics(n: int = 120, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(CLASSES), n).astype(np.int8)
    p = rng.integers(0, len(CLASSES), n).astype(np.int8)
    return MF.metrics_from_codes(y, p, n_boot=0)


def _run(key: str, model: str, *, group: str = "g", fraction: float = 1.0,
         seed: int = 42, n_rows: int = 100, metrics: dict | None = None,
         config: dict | None = None) -> dict:
    m = metrics or _metrics()
    return AB.make_run_record(
        key=key, group=group, model=model, label="l", features=AB.FEATURE_SETS["full"],
        config=config or {"seed": seed}, metrics=m, fit_seconds=1.0,
        predict_seconds=0.5, probe=None, n_train_rows=n_rows,
        train_fraction=fraction, n_features_one_hot=10,
        control_f1=m["macro_f1"], notes="",
    )


def build_payload() -> dict:
    """按 validate_results_payload 的契约造一份最小合法 payload。"""
    n_val = 120
    controls = {k: _run(f"control_{k}", k, group="control")
                for k in ("logistic_regression", "lightgbm", "naive_bayes")}
    for rec in controls.values():
        rec["delta_vs_control"] = 0.0
        rec["relative_change_vs_control"] = 0.0

    a1 = {"runs": [dict(controls["lightgbm"], key=f"a1_{i}")
                   for i in range(6)]}
    a2 = {"runs": [dict(controls["logistic_regression"], key=f"a2_{i}")
                   for i in range(4)]}

    a3_runs = []
    sizes = [100, 1000, 5000, 10000]
    for model in ("logistic_regression", "lightgbm"):
        for size in sizes:
            rec = dict(controls[model], key=f"a3_{model}_{size}")
            rec["n_train_rows"] = size
            rec["train_fraction"] = size / sizes[-1]
            a3_runs.append(rec)
    a3 = {
        "fractions": list(AB.CURVE_FRACTIONS),
        "sample_sizes": {f"{f:.2f}": s for f, s in zip(AB.CURVE_FRACTIONS, sizes)},
        "runs": a3_runs,
    }

    seed_runs = []
    for s in AB.SEED_SET:
        rec = dict(controls["lightgbm"], key=f"seed_{s}")
        rec["config"] = AB.lgbm_config(features=AB.FEATURE_SETS["full"], seed=s)
        rec["n_train_rows"] = 1000
        seed_runs.append(rec)

    rf_run = _run("rf", "random_forest", group="RF", fraction=0.5, n_rows=500)

    return {
        "meta": {
            "generated_at": "2026-01-01T00:00:00+08:00",
            "script": "src/model_ablation.py",
            "seed": 42,
            "test_used": False,
            "peak_rss_mb": 1024.0,
            "elapsed_seconds": 10.0,
            "n_validation_rows": n_val,
            "protocol": {},
            "control_verification": {"status": "PASS", "max_abs_diff": 0.0},
        },
        "controls": controls,
        "ablations": {
            "A1_features": a1,
            "A2_class_weight": a2,
            "A3_learning_curve": a3,
            "A4_hyperparameter": {"runs": [], "status": "SKIPPED"},
        },
        "seed_sensitivity": {"seeds": list(AB.SEED_SET), "runs": seed_runs,
                             "summary": {}, "status": "OK"},
        "random_forest": {
            "config": AB.rf_config(),
            "run": rf_run,
            "comparison": {"text": "…"},
            "scale_decision": {"projected_full_delta_mb": 3600.0, "budget_mb": 4096.0},
        },
        "decision_log_suggestion": {"id": 25, "text": "…"},
    }


def test_validate_accepts_well_formed_payload():
    AB.validate_results_payload(build_payload())


@pytest.mark.parametrize("section", ["meta", "controls", "ablations",
                                     "seed_sensitivity", "random_forest",
                                     "decision_log_suggestion"])
def test_validate_rejects_missing_section(section):
    payload = build_payload()
    payload.pop(section)
    with pytest.raises(ValueError):
        AB.validate_results_payload(payload)


def test_validate_rejects_test_set_usage():
    payload = build_payload()
    payload["meta"]["test_used"] = True
    with pytest.raises(ValueError):
        AB.validate_results_payload(payload)


def test_validate_rejects_seed_config_mismatch():
    """三次运行除 seed 外还有差异时，自检必须拦下（否则「只变种子」无从谈起）。"""
    payload = build_payload()
    payload["seed_sensitivity"]["runs"][1]["config"]["num_leaves"] = 127
    with pytest.raises(ValueError):
        AB.validate_results_payload(payload)


def test_validate_rejects_bad_confusion_matrix():
    payload = build_payload()
    payload["ablations"]["A1_features"]["runs"][0]["confusion_matrix"][0][0] += 5
    with pytest.raises(ValueError):
        AB.validate_results_payload(payload)


def test_validate_rejects_non_increasing_curve():
    payload = build_payload()
    curve = payload["ablations"]["A3_learning_curve"]
    curve["sample_sizes"]["0.50"] = curve["sample_sizes"]["0.10"]
    with pytest.raises(ValueError):
        AB.validate_results_payload(payload)


def test_delta_is_computed_from_control():
    m = _metrics()
    rec = _run("x", "lightgbm", metrics=m)
    assert rec["delta_vs_control"] == pytest.approx(0.0, abs=1e-9)
    rec2 = AB.make_run_record(
        key="y", group="g", model="lightgbm", label="l", features=AB.FEATURE_SETS["full"],
        config={}, metrics=m, fit_seconds=1.0, predict_seconds=0.5, probe=None,
        n_train_rows=100, train_fraction=1.0, n_features_one_hot=10,
        control_f1=m["macro_f1"] + 0.05, notes="",
    )
    assert rec2["delta_vs_control"] == pytest.approx(-0.05, abs=1e-6)
    assert rec2["relative_change_vs_control"] == pytest.approx(-0.05 / (m["macro_f1"] + 0.05),
                                                              abs=1e-6)


@pytest.mark.skipif(not RESULTS_JSON.exists(), reason="真实产物 data/ablation_results.json 尚未生成")
def test_real_results_payload_is_valid():
    with open(RESULTS_JSON, encoding="utf-8") as f:
        payload = json.load(f)
    AB.validate_results_payload(payload)
    assert payload["meta"]["test_used"] is False
    assert payload["meta"]["within_memory_budget"] is True
    assert payload["meta"]["control_verification"]["status"] in ("PASS", "WARN")
    # 学习曲线每模型四个点，且 100% 点就是对照点
    curve = payload["ablations"]["A3_learning_curve"]["runs"]
    for model in ("logistic_regression", "lightgbm"):
        pts = sorted([r for r in curve if r["model"] == model],
                     key=lambda r: r["n_train_rows"])
        assert len(pts) == len(AB.CURVE_FRACTIONS)
        assert pts[-1]["is_control"] is True
    # RF 与同规模 LightGBM 对照
    rf = payload["random_forest"]
    assert rf["run"]["n_train_rows"] == rf["comparison"]["matched_scale"]
    assert rf["scale_decision"]["projected_full_delta_mb"] > 0
