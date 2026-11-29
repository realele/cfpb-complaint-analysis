#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/model_error_analysis.py 的自动化测试（T3.5 阶段 B）。

任务书要求钉住的三件事：

  1. **不一致案例抽样的分层正确性**：配额不超过各层容量、总数为 30、同一行不重复、
     抽中的行必须真的"查表与 NB 不一致且恰好一个正确"。
  2. **子组行数加总等于测试集总行数**：三组切分（Product / 公司已见 / 年份）各自
     加总都必须等于总行数，否则"某类样本被静默丢掉"会以"子组更好"的形式藏起来。
  3. **JSON 结构完整性**：缺字段、test_use_count 不是 2、子组行数对不上、
     归因缺一类，都必须抛错。

另外钉住三个容易算错的地方：

  4. ``failure_cells`` 的分母是"该类真实样本数"，不是全测试集；
  5. ``subgroup_block`` 的 macro F1 只在**实际出现过的类别**上平均（零支持类别
     不得被记 0 分拖累子组，否则小类子组会假性崩塌）；
  6. ``allocate_quotas`` 在需求超过容量时不会假装凑够，也不会重复抽同一行。

测试全部用合成数据，不依赖 data/ 下的真实 parquet；真实产物存在时额外校验一次。

运行::

    pytest tests/test_model_error_analysis.py -v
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

import model_error_analysis as EA  # noqa: E402

EXP = EA.EXP
NONMON = EA.NONMON
MON = EA.MON
CLASSES = list(EA.CLASSES)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "data" / "error_analysis_results.json"


# --------------------------------------------------------------------------- #
# 1. 失败分类法
# --------------------------------------------------------------------------- #

def test_failure_cells_counts_and_denominators():
    """六个格子各数一遍；分母是"该类真实样本数"而不是全测试集。"""
    y = np.array([0, 0, 1, 1, 2], dtype=np.int8)          # exp exp nonmon nonmon mon
    pred = np.array([1, 0, 0, 1, 0], dtype=np.int8)       # nonmon exp exp nonmon exp
    out = EA.failure_cells(y, pred)

    cells = out["cells"]
    assert cells["exp_to_nonmon"]["n"] == 1
    assert cells["exp_to_nonmon"]["share_of_true_class"] == pytest.approx(0.5)   # /2 个 exp
    assert cells["nonmon_to_exp"]["n"] == 1
    assert cells["nonmon_to_exp"]["share_of_true_class"] == pytest.approx(0.5)   # /2 个 nonmon
    assert cells["mon_to_exp"]["n"] == 1
    assert cells["mon_to_exp"]["share_of_true_class"] == pytest.approx(1.0)      # /1 个 mon
    assert cells["exp_to_mon"]["n"] == 0
    assert cells["nonmon_to_mon"]["n"] == 0

    assert out["n_wrong"] == 3
    assert out["error_rate"] == pytest.approx(0.6)
    assert out["supports"] == {EXP: 2, NONMON: 2, MON: 1}


def test_failure_taxonomy_boundary_share():
    """无赔偿边界占比 = (exp→nonmon + nonmon→exp) / 全部错误。"""
    y = np.array([0, 0, 1, 2], dtype=np.int8)
    pred = np.array([1, 2, 0, 0], dtype=np.int8)          # 三个错误都在边界/漏报上
    tax = EA.build_failure_taxonomy({"m": pred}, y)
    # exp→nonmon 1、exp→mon 1、nonmon→exp 1、mon→exp 1 → 边界 2/4
    assert tax["no_relief_boundary_share"]["m"] == pytest.approx(0.5)
    assert tax["by_scheme"]["m"]["n_wrong"] == 4


# --------------------------------------------------------------------------- #
# 2. 子组：零支持类别不能被记 0 分
# --------------------------------------------------------------------------- #

def test_subgroup_block_macro_uses_present_classes_only():
    """某子组没有 monetary 行时，macro F1 只在出现过的两类上平均。

    若按三个类平均，缺失的 monetary 会被记 0 分，子组 macro 直接掉三分之一——
    那不是模型变差，是分母里多了一个不存在的类别。
    """
    y = np.array([0, 0, 1, 1], dtype=np.int8)             # 只有 exp / nonmon
    pred = np.array([0, 1, 1, 1], dtype=np.int8)
    mask = np.ones(4, dtype=bool)
    blk = EA.subgroup_block(y, pred, mask, "demo")

    assert blk["n_classes_present"] == 2
    assert blk["classes_present"] == ["explanation", "non-monetary"]
    f1_exp = blk["per_class_f1"]["explanation"]
    f1_non = blk["per_class_f1"]["non-monetary"]
    assert blk["macro_f1"] == pytest.approx((f1_exp + f1_non) / 2, abs=1e-6)
    assert blk["macro_f1_three_classes"] == pytest.approx((f1_exp + f1_non + 0.0) / 3,
                                                          abs=1e-6)
    assert blk["monetary_support"] == 0


def test_subgroup_block_empty_group_is_safe():
    blk = EA.subgroup_block(np.array([0], dtype=np.int8), np.array([0], dtype=np.int8),
                            np.array([False]), "empty")
    assert blk["n_rows"] == 0
    assert blk["macro_f1"] is None


def test_subgroup_analysis_totals_match_total_rows():
    """三组切分的行数加总都必须等于总行数（脚本里也是硬断言）。"""
    n = 40
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, n).astype(np.int8)
    pred = rng.integers(0, 3, n).astype(np.int8)
    product_codes = rng.integers(0, 12, n).astype(np.int8)
    product_labels = [f"产品{i}" for i in range(12)]
    company_mask = rng.random(n) > 0.3
    years = rng.choice([2024, 2025, 2026], n).astype(np.int16)

    out = EA.subgroup_analysis(y, pred, product_codes=product_codes,
                               product_labels=product_labels,
                               company_mask=company_mask, years=years)
    assert out["totals"]["product"] == n
    assert out["totals"]["company_seen"] == n
    assert out["totals"]["year"] == n
    assert len(out["groups"]["product"]) == EA.TOP_N_PRODUCTS + 1   # 前 8 + 其他
    assert len(out["groups"]["company_seen"]) == 2


# --------------------------------------------------------------------------- #
# 3. 配额分配
# --------------------------------------------------------------------------- #

def test_allocate_quotas_respects_capacity_and_total():
    sizes = {"a": 100, "b": 50, "c": 5}
    q = EA.allocate_quotas(sizes, 30)
    assert sum(q.values()) == 30
    assert all(q[k] <= sizes[k] for k in sizes)


def test_allocate_quotas_spreads_evenly_when_capacity_allows():
    sizes = {"a": 100, "b": 100, "c": 100}
    q = EA.allocate_quotas(sizes, 29)
    assert sum(q.values()) == 29
    assert max(q.values()) - min(q.values()) <= 1


def test_allocate_quotas_does_not_pretend_when_capacity_is_short():
    """需求超过总容量时，总数只能是容量之和，不能靠重复抽同一行凑数。"""
    sizes = {"a": 2, "b": 1, "c": 0}
    q = EA.allocate_quotas(sizes, 30)
    assert sum(q.values()) == 3
    assert q["c"] == 0
    assert q["a"] <= 2 and q["b"] <= 1


def test_allocate_quotas_ignores_empty_cells():
    sizes = {"a": 50, "b": 0, "c": 0}
    q = EA.allocate_quotas(sizes, 10)
    assert q == {"a": 10, "b": 0, "c": 0}


# --------------------------------------------------------------------------- #
# 4. 不一致案例抽样
# --------------------------------------------------------------------------- #

def _disagreement_fixture():
    """构造四类行：都错、都对、只有一个对且不一致、一致但都对。

    只有"不一致且恰好一个正确"的行才是候选。
    """
    rows = []
    # 6 行 exp：查表对 / NB 错
    for _ in range(6):
        rows.append((0, 0, 1))
    # 3 行 nonmon：查表错 / NB 对
    for _ in range(3):
        rows.append((1, 0, 1))
    # 2 行 mon：查表错 / NB 对（mon 支持很小）
    for _ in range(2):
        rows.append((2, 0, 2))
    # 4 行"都错"（不是候选）
    for _ in range(4):
        rows.append((1, 2, 0))
    # 5 行"都对且一致"（不是候选）
    for _ in range(5):
        rows.append((0, 0, 0))
    arr = np.array(rows, dtype=np.int8)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def test_sample_disagreement_cases_only_picks_valid_rows():
    y, lookup, nb = _disagreement_fixture()
    out = EA.sample_disagreement_cases(y, lookup, nb, n_cases=10, seed=42)
    idx = np.array(out["row_indices"])

    assert out["n_candidates"] == 11          # 6 + 3 + 2
    assert out["n_picked"] == 10
    assert len(set(idx.tolist())) == 10       # 不重复
    # 抽中的每一行都必须真的"不一致且恰好一个正确"
    for i in idx:
        assert lookup[i] != nb[i]
        assert (lookup[i] == y[i]) ^ (nb[i] == y[i])


def test_sample_disagreement_cases_respects_cell_capacity():
    """mon 那层只有 2 行，配额不能超过 2。"""
    y, lookup, nb = _disagreement_fixture()
    out = EA.sample_disagreement_cases(y, lookup, nb, n_cases=30, seed=42)
    assert out["quotas"]["monetary|nb"] <= 2
    assert out["quotas"]["monetary|lookup"] == 0
    assert sum(out["quotas"].values()) == out["n_picked"]
    assert out["n_picked"] == 11              # 候选只有 11 行，凑不满 30


def test_sample_disagreement_cases_is_deterministic():
    y, lookup, nb = _disagreement_fixture()
    a = EA.sample_disagreement_cases(y, lookup, nb, n_cases=6, seed=42)
    b = EA.sample_disagreement_cases(y, lookup, nb, n_cases=6, seed=42)
    assert a["row_indices"] == b["row_indices"]


def test_sample_disagreement_cases_stratifies_across_cells():
    """三个非空层都要有代表，不能被最大的那一层占满。"""
    y, lookup, nb = _disagreement_fixture()
    out = EA.sample_disagreement_cases(y, lookup, nb, n_cases=6, seed=42)
    non_empty = [k for k, v in out["quotas"].items() if v > 0]
    assert len(non_empty) == 3                # exp|lookup、nonmon|nb、mon|nb
    assert all(out["quotas"][k] >= 2 for k in non_empty)


def test_build_disagreement_frame_has_required_columns():
    y, lookup, nb = _disagreement_fixture()
    sampled = EA.sample_disagreement_cases(y, lookup, nb, n_cases=6, seed=42)
    frame = pd.DataFrame({
        "Product": ["P"] * len(y), "Issue": ["I"] * len(y),
        "Company": ["C"] * len(y), "State": ["CA"] * len(y),
        "Submitted via": ["Web"] * len(y),
    })
    df = EA.build_disagreement_frame(frame, y, lookup, nb, sampled)
    for col in ("Product", "Issue", "Company", "State", "Submitted via",
                "true_label", "lookup_pred", "nb_pred", "error_type",
                "lookup_correct", "nb_correct", "cell"):
        assert col in df.columns, col
    assert len(df) == sampled["n_picked"]
    assert set(df["true_label"]).issubset(set(CLASSES))
    assert (df["lookup_correct"] ^ df["nb_correct"]).all()


# --------------------------------------------------------------------------- #
# 4b. 配对分析（只看不一致行）
# --------------------------------------------------------------------------- #

def test_paired_change_analysis_counts_only_changed_rows():
    """只在两条预测不一致的行上统计，且"改对 + 改错 + 都错"等于改动行数。"""
    y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int8)
    base = np.array([0, 1, 0, 1, 2, 0], dtype=np.int8)     # 1 错、2 错、5 错
    new = np.array([0, 0, 1, 1, 2, 2], dtype=np.int8)      # 全对

    out = EA.paired_change_analysis(y, base, new)
    # 不一致行：索引 1、2、5（共 3 行）；new 全对 → 改对 3、改错 0
    assert out["n_changed"] == 3
    assert out["n_new_better"] == 3
    assert out["n_base_better"] == 0
    assert out["n_both_wrong"] == 0
    assert out["net_gain_rows"] == 3
    assert out["mcnemar_exact_p"] == pytest.approx(0.25)    # 3/3 的双侧精确检验
    assert out["n_changed"] == (out["n_new_better"] + out["n_base_better"]
                               + out["n_both_wrong"])


def test_paired_change_analysis_handles_regression():
    """新方案改错更多时，净收益必须为负——不能只报"改对了多少"。"""
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    base = np.array([0, 0, 1, 1], dtype=np.int8)           # 全对
    new = np.array([1, 0, 1, 0], dtype=np.int8)            # 索引 0、3 改错
    out = EA.paired_change_analysis(y, base, new)
    assert out["n_changed"] == 2
    assert out["n_new_better"] == 0
    assert out["n_base_better"] == 2
    assert out["net_gain_rows"] == -2


def test_paired_change_analysis_identical_predictions():
    y = np.array([0, 1], dtype=np.int8)
    pred = np.array([0, 1], dtype=np.int8)
    out = EA.paired_change_analysis(y, pred, pred)
    assert out["n_changed"] == 0
    assert "完全一致" in out["note"]


def test_paired_change_analysis_splits_changed_rows_by_true_class():
    """改动行必须按真实类别拆开——macro F1 与 accuracy 分歧的答案只在这张表里。"""
    y = np.array([0, 0, 0, 2, 2], dtype=np.int8)
    base = np.array([0, 0, 0, 0, 0], dtype=np.int8)     # 真实 2 的两行都错
    new = np.array([1, 1, 0, 2, 0], dtype=np.int8)      # 0→1 两行改错；2→2 改对、2→0 仍错

    out = EA.paired_change_analysis(y, base, new)
    per = out["per_class_changed"]
    assert per["0"] == {"n_changed": 2, "new_better": 0, "base_better": 2,
                        "net_gain_rows": -2}
    assert per["2"] == {"n_changed": 1, "new_better": 1, "base_better": 0,
                        "net_gain_rows": 1}
    # 按类净收益加总必须等于整体净收益，否则拆分口径不一致
    assert sum(v["net_gain_rows"] for v in per.values()) == out["net_gain_rows"]
    assert sum(v["n_changed"] for v in per.values()) == out["n_changed"]


def test_accuracy_delta_equals_net_gain_over_rows():
    """未改动的行两条序列相同，所以 accuracy 变化恰好等于净收益 ÷ 总行数。"""
    y = np.array([0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int8)
    base = np.array([0, 1, 1, 1, 2, 2, 0, 0], dtype=np.int8)
    new = np.array([0, 0, 1, 0, 2, 2, 0, 2], dtype=np.int8)

    out = EA.paired_change_analysis(y, base, new)
    assert out["accuracy_delta"] == pytest.approx(
        out["net_gain_rows"] / len(y), abs=1e-6)
    assert out["accuracy_delta"] == pytest.approx(
        (new == y).mean() - (base == y).mean(), abs=1e-6)


def test_describe_paired_flags_opposite_directions():
    """净亏但 macro F1 上升时，文字必须说"方向相反"，不能写成"提升来自净收益"。"""
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    base = np.array([0, 0, 1, 1], dtype=np.int8)    # 全对
    new = np.array([1, 0, 1, 1], dtype=np.int8)     # 索引 0 改错 → 净 -1
    paired = EA.paired_change_analysis(y, base, new)

    lines = EA.describe_paired(paired, macro_f1_delta=0.0010)
    joined = "\n".join(lines)
    assert "方向相反" in joined
    assert "净亏" in joined
    # 反例：不得出现把提升归因于净收益的表述
    assert "提升就来自" not in joined


def test_describe_paired_same_direction_text():
    """净赚且 macro F1 上升时，文字说"同向"，不给矛盾解释。"""
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    base = np.array([1, 0, 1, 1], dtype=np.int8)
    new = np.array([0, 0, 1, 1], dtype=np.int8)
    paired = EA.paired_change_analysis(y, base, new)

    joined = "\n".join(EA.describe_paired(paired, macro_f1_delta=0.0020))
    assert "方向相反" not in joined
    assert "同向" in joined


def test_describe_paired_without_macro_delta_still_reports_accuracy():
    y = np.array([0, 1], dtype=np.int8)
    base = np.array([1, 1], dtype=np.int8)
    new = np.array([0, 1], dtype=np.int8)
    joined = "\n".join(EA.describe_paired(EA.paired_change_analysis(y, base, new)))
    assert "accuracy 变化" in joined


def test_class_split_text_separates_gainers_and_losers():
    per = {"0": {"n_changed": 5, "new_better": 0, "base_better": 5, "net_gain_rows": -5},
           "2": {"n_changed": 3, "new_better": 3, "base_better": 0, "net_gain_rows": 3}}
    gain, loss = EA.class_split_text(per)
    assert gain == "monetary"           # 短标签
    assert loss == "explanation"
    assert EA.class_split_text(None) == ("无", "无")


# --------------------------------------------------------------------------- #
# 5. 三口径对照
# --------------------------------------------------------------------------- #

def test_build_cross_protocol_maps_selected_to_test_row():
    """选定方案的"测试集"一栏要取 selected 行，而不是按同名键去找。"""
    hybrid_payload = {
        "selection": {"selected": "hybrid_v1"},
        "protocols": {
            "validation": {"schemes": [
                {"key": "hybrid_v1", "macro_f1": 0.40},
                {"key": "hybrid_v2", "macro_f1": 0.36},
                {"key": "lookup_pic", "macro_f1": 0.36},
                {"key": "naive_bayes", "macro_f1": 0.53},
            ]},
            "group_kfold": {"summary": {
                "hybrid_v1": {"macro_f1_mean": 0.39},
                "hybrid_v2": {"macro_f1_mean": 0.39},
                "lookup_pic": {"macro_f1_mean": 0.31},
                "naive_bayes": {"macro_f1_mean": 0.39},
            }},
        },
    }
    test_rows = [{"key": "lookup_pic", "macro_f1": 0.48},
                 {"key": "naive_bayes", "macro_f1": 0.42},
                 {"key": "lightgbm", "macro_f1": 0.41},
                 {"key": "selected", "macro_f1": 0.485}]
    cross = EA.build_cross_protocol(hybrid_payload, test_rows)
    rows = {r["key"]: r for r in cross["rows"]}
    assert rows["hybrid_v1"]["test"] == pytest.approx(0.485)
    assert rows["hybrid_v1"]["validation"] == pytest.approx(0.40)
    assert rows["naive_bayes"]["test"] == pytest.approx(0.42)
    assert rows["hybrid_v2"]["test"] is None          # 未评估的变体不编数字


def test_build_cross_protocol_without_hybrid_payload():
    cross = EA.build_cross_protocol(None, [{"key": "lookup_pic", "macro_f1": 0.48}])
    assert cross["rows"] == []
    assert "缺少" in cross["note"]


# --------------------------------------------------------------------------- #
# 6. JSON 结构自检
# --------------------------------------------------------------------------- #

def _cells(n=1):
    return {code: {"true": "x", "predicted": "y", "description": "d", "n": n,
                   "share_of_true_class": 0.1, "share_of_all_rows": 0.01}
            for code, _, _, _ in EA.ERROR_CELLS}


def _minimal_payload() -> dict:
    n = 100
    rows = [
        {"key": k, "name": k, "macro_f1": 0.4, "ci_lo": 0.39, "ci_hi": 0.41,
         "ci_width": 0.02, "f1_explanation": 0.5, "f1_non_monetary": 0.4,
         "f1_monetary": 0.1, "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
         "n_rows": n}
        for k in ("lookup_pic", "naive_bayes", "lightgbm", "selected")
    ]
    return {
        "meta": {"test_used": True, "test_use_count": 2, "smoke": False,
                 "purpose": "确认选定方案 + 错误分析；未用于任何调参或选型"},
        "final_confirmation": {"n_test_rows": n, "selected_scheme": "hybrid_v1",
                               "rows": rows,
                               "paired_change_vs_lookup": {"n_changed": 1},
                               "repro_check": {"status": "PASS"}},
        "cross_protocol": {"rows": [], "note": ""},
        "failure_taxonomy": {"by_scheme": {k: {"cells": _cells()} for k in
                                          ("lookup_pic", "naive_bayes", "lightgbm", "selected")}},
        "subgroups": {"totals": {"product": n, "company_seen": n, "year": n}, "groups": {}},
        "disagreement_cases": {"n_picked": 3, "quotas": {"a": 2, "b": 1}},
        "monetary": {"by_scheme": {}, "support": 1, "support_share": 0.01, "text": ""},
        "attribution": {"data": ["x"], "representation": ["x"],
                        "optimization": ["x"], "task_ambiguity": ["x"]},
        "decision_log_suggestions": {"27": {"id": 27}},
    }


def test_validate_payload_accepts_valid_structure():
    EA.validate_results_payload(_minimal_payload())


def test_validate_payload_rejects_wrong_test_use_count():
    p = _minimal_payload()
    p["meta"]["test_use_count"] = 1
    with pytest.raises(ValueError, match="使用次数"):
        EA.validate_results_payload(p)


def test_validate_payload_requires_explicit_no_tuning_statement():
    """purpose 里必须写明"未用于调参/选型"，否则测试集纪律没有落点。"""
    p = _minimal_payload()
    p["meta"]["purpose"] = "看看测试集效果"
    with pytest.raises(ValueError, match="未用于"):
        EA.validate_results_payload(p)


def test_validate_payload_rejects_missing_final_scheme():
    p = _minimal_payload()
    p["final_confirmation"]["rows"] = p["final_confirmation"]["rows"][:3]
    with pytest.raises(ValueError, match="方案序列"):
        EA.validate_results_payload(p)


def test_validate_payload_rejects_subgroup_total_mismatch():
    p = _minimal_payload()
    p["subgroups"]["totals"]["year"] = 99
    with pytest.raises(ValueError, match="行数加总"):
        EA.validate_results_payload(p)


def test_validate_payload_rejects_missing_attribution_category():
    p = _minimal_payload()
    p["attribution"]["optimization"] = []
    with pytest.raises(ValueError, match="归因"):
        EA.validate_results_payload(p)


def test_validate_payload_rejects_missing_paired_analysis():
    """配对分析是本任务结论的关键证据，缺了就不许落盘。"""
    p = _minimal_payload()
    del p["final_confirmation"]["paired_change_vs_lookup"]
    with pytest.raises(ValueError, match="配对分析"):
        EA.validate_results_payload(p)


def test_validate_payload_rejects_failed_repro():
    p = _minimal_payload()
    p["final_confirmation"]["repro_check"]["status"] = "FAIL"
    with pytest.raises(ValueError, match="复现"):
        EA.validate_results_payload(p)


# --------------------------------------------------------------------------- #
# 7. 真实产物（存在时）
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not RESULTS_JSON.exists(), reason="真实产物尚未生成")
def test_real_results_payload_is_valid():
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    EA.validate_results_payload(payload)
    assert payload["meta"]["test_use_count"] == 2
    assert payload["final_confirmation"]["repro_check"]["status"] == "PASS"
    csv_path = Path(payload["disagreement_cases"]["csv_path"])
    assert csv_path.exists()
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    assert len(df) == payload["disagreement_cases"]["n_picked"]
    assert (df["lookup_correct"] ^ df["nb_correct"]).all()


def test_smoke_output_never_overwrites_production_artifact():
    """冒烟产物必须与正式产物分开，否则抽样运行的 SKIPPED 会污染真实结论。"""
    assert Path(EA.smoke_path(EA.OUTPUT_JSON)) == Path("data/error_analysis_results_smoke.json")
    assert Path(EA.smoke_path(EA.DISAGREEMENT_CSV)) == Path("data/disagreement_cases_smoke.csv")
