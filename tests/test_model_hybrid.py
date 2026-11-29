#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/model_hybrid.py 的自动化测试（T3.5 阶段 A）。

任务书要求钉住的三件事：

  1. **路由规则正确性**（合成数据）：已见 P×I×C 组合走查表、未见走 NB；V1 与 V2
     各自的边界（尤其是"公司已见但组合未见"这一块行——两个变体唯一的分歧点）。
  2. **GroupKFold 口径的退化性**：公司全部未见过时，两套掩码必须全 False，混合
     与纯 NB 逐位相同。这是路由规则的定义使然，不是巧合，所以用断言钉住。
  3. **JSON 结构完整性**：缺字段、test_used=True、方案行数对不上都必须抛错。

另外钉住两个容易静默失效的点：

  4. ``seen_company_mask`` 在 dtype 不一致时**不能**静默返回全 False（T3.3 那类
     "静默失效"的同族问题）；
  5. ``lookup_levels`` 与 ``apply_lookup_chain`` 的三级行数必须一致（两条独立实现
     的交叉校验）。

测试全部用合成数据，不依赖 data/ 下的真实 parquet；真实产物存在时额外校验一次。

运行::

    pytest tests/test_model_hybrid.py -v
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

import model_groupkfold as GK  # noqa: E402
import model_hybrid as HY  # noqa: E402

TARGET = HY.TARGET
FEATURES = HY.FEATURES
EXP = "Closed with explanation"
NONMON = "Closed with non-monetary relief"
MON = "Closed with monetary relief"
CLASSES = list(HY.TARGET_CLASSES)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "data" / "hybrid_results.json"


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


def build_chain(rows: list[dict]) -> dict:
    """用一行代码建查表链（复用 T3.3 的实现，保证与生产路径同一份逻辑）。"""
    return GK.fit_lookup_chain(make_frame(rows))


def base_row(product="P1", issue="I1", company="A", state="CA", via="Web", target=EXP):
    return {"Product": product, "Issue": issue, "Company": company,
            "State": state, "Submitted via": via, TARGET: target}


# --------------------------------------------------------------------------- #
# 1. 查表命中掩码
# --------------------------------------------------------------------------- #

def test_lookup_hit_mask_marks_seen_combos_only():
    """已见组合为 True、未见组合为 False，行级与组合级统计都对得上。"""
    chain = build_chain([base_row()] * 3 + [base_row(company="B")] * 2)
    frame = make_frame([
        base_row(),                       # 已见 (P1,I1,A)
        base_row(company="B"),            # 已见 (P1,I1,B)
        base_row(company="Z"),            # 未见
        base_row(issue="I9"),             # 未见
    ])
    mask, stats = HY.lookup_hit_mask(frame, chain["pic"], HY.LOOKUP_PIC_KEYS)
    assert mask.tolist() == [True, True, False, False]
    assert stats["n_hit_rows"] == 2
    assert stats["n_unique_combos"] == 4
    assert stats["n_hit_combos"] == 2
    assert stats["row_hit_share"] == pytest.approx(0.5)


def test_lookup_hit_mask_handles_missing_values_like_baseline():
    """缺失值按 "<missing>" 归一（与 baseline_temporal 的 astype(str) 口径一致）。"""
    df_rows = [dict(base_row(), State=np.nan)]
    frame = pd.DataFrame(df_rows)
    for col in FEATURES:
        frame[col] = frame[col].astype("category")
    frame[TARGET] = frame[TARGET].astype(str)

    chain = GK.fit_lookup_chain(frame.copy())
    mask, stats = HY.lookup_hit_mask(frame, chain["pic"], HY.LOOKUP_PIC_KEYS)
    # 键只含 Product/Issue/Company，State 缺失不影响命中；这里主要验证不抛错
    assert mask.all()
    assert stats["n_unique_combos"] == 1


# --------------------------------------------------------------------------- #
# 2. 公司级掩码
# --------------------------------------------------------------------------- #

def test_seen_company_mask_matches_training_companies():
    train = make_frame([base_row(company="A"), base_row(company="B")])
    frame = make_frame([base_row(company="A"), base_row(company="C"),
                        base_row(company="B")])
    companies = HY.observed_values(train["Company"])
    mask, stats = HY.seen_company_mask(frame, companies)
    assert mask.tolist() == [True, False, True]
    assert stats["n_seen_rows"] == 2
    assert stats["seen_row_share"] == pytest.approx(2 / 3)


def test_seen_company_mask_ignores_unobserved_categories_in_train():
    """训练侧子表的 dtype 里留着未出现的公司时，不能把它当成"已见过"。

    T3.3 踩过同一个坑（``iloc`` 保留整份类别表）：这里 ``observed_values`` 必须
    只取实际出现的公司，否则 B 会漏到"已见"里去。
    """
    full = make_frame([base_row(company="A"), base_row(company="B")])
    sub = full.iloc[[0]].copy()          # 只取 A，但 dtype 里仍有 B
    assert "B" in list(sub["Company"].cat.categories)   # 前提：dtype 确实还带着 B

    companies = HY.observed_values(sub["Company"])
    assert companies == ["A"]
    mask, _ = HY.seen_company_mask(full, companies)
    assert mask.tolist() == [True, False]


def test_seen_company_mask_detects_dtype_mismatch_instead_of_all_false():
    """int 类别的列配字符串集合时，``Series.isin`` 会静默返回全 False。

    本实现按类别标签逐项比对，所以必须仍然判对。这条测试是为了防止有人
    为了"简洁"改回 ``series.isin(known)``。
    """
    frame = pd.DataFrame({
        "Company": pd.Series([1, 2, 1]).astype("category"),
    })
    mask, stats = HY.seen_company_mask(frame, [1])
    assert mask.tolist() == [True, False, True]
    assert stats["n_seen_rows"] == 2


# --------------------------------------------------------------------------- #
# 3. 路由
# --------------------------------------------------------------------------- #

def test_route_takes_lookup_when_mask_true():
    lookup = np.array([0, 1, 2], dtype=np.int8)
    ml = np.array([2, 2, 0], dtype=np.int8)
    mask = np.array([True, False, True])
    out = HY.route(lookup, ml, mask)
    assert out.tolist() == [0, 2, 2]
    assert out.dtype == np.int8


def test_route_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        HY.route(np.zeros(3, dtype=np.int8), np.zeros(2, dtype=np.int8),
                 np.ones(3, dtype=bool))


def test_v1_v2_differ_exactly_on_seen_company_but_unseen_combo():
    """V1 与 V2 的唯一分歧：公司已见、但 P×I×C 组合未见的那批行。

    构造：训练集里公司 A 只有 (P1, I1)；评估集里出现 (P2, I2, A)。
      - 公司 A 已见 → V2 走查表链（P×I 未命中 → 全局多数类）
      - 组合 (P2,I2,A) 未见 → V1 走 NB
    两者在这行上的预测应当不同（本例中人为让 NB 给 MON、多数类给 EXP）。
    """
    chain = build_chain([base_row()] * 3 + [base_row(company="B")] * 2)
    frame = make_frame([base_row(product="P2", issue="I2", company="A")])
    y = np.array([CLASSES.index(EXP)], dtype=np.int8)

    level, _ = HY.lookup_levels(frame, chain)
    assert level.tolist() == [3]                    # 组合未见、P×I 也未见

    pic_mask = level == 1
    company_mask, _ = HY.seen_company_mask(frame, ["A"])   # 训练集只有公司 A
    assert pic_mask.tolist() == [False]
    assert company_mask.tolist() == [True]          # 公司 A 已见

    lookup_pred = np.array([CLASSES.index(chain["global_majority"])], dtype=np.int8)
    nb_pred = np.array([CLASSES.index(MON)], dtype=np.int8)
    v1 = HY.route(lookup_pred, nb_pred, pic_mask)
    v2 = HY.route(lookup_pred, nb_pred, company_mask)
    assert v1.tolist() == [CLASSES.index(MON)]      # V1 → NB
    assert v2.tolist() == [CLASSES.index(EXP)]      # V2 → 查表（多数类）
    del y


def test_both_variants_agree_on_seen_combo():
    """组合已见时两个变体必然一致（V1 走查表，V2 也走查表）。"""
    chain = build_chain([base_row()] * 3)
    frame = make_frame([base_row()])
    level, _ = HY.lookup_levels(frame, chain)
    company_mask, _ = HY.seen_company_mask(frame, ["A"])
    lookup_pred = np.array([1], dtype=np.int8)
    nb_pred = np.array([2], dtype=np.int8)
    assert HY.route(lookup_pred, nb_pred, level == 1).tolist() == [1]
    assert HY.route(lookup_pred, nb_pred, company_mask).tolist() == [1]


# --------------------------------------------------------------------------- #
# 4. GroupKFold 口径的退化性
# --------------------------------------------------------------------------- #

def test_groupkfold_routing_degenerates_to_nb():
    """公司零重叠时，两套掩码全 False，混合与纯 NB 逐位相同。

    这条不是"观察到的现象"，而是路由规则的定义推论：P×I×C 键含公司键、
    公司级路由键就是公司本身。``evaluate_block`` 用 assert 守它。
    """
    df = make_frame(
        [base_row(company="A", target=EXP)] * 4
        + [base_row(company="B", target=NONMON)] * 4
        + [base_row(product="P2", company="C", target=EXP)] * 4
        + [base_row(product="P2", company="D", target=MON)] * 4
    )
    folds = GK.group_kfold_indices(df, n_splits=2)
    train_idx, val_idx = folds[0]
    train_df = GK.subset_with_observed_categories(df, train_idx)
    val_df = GK.subset_with_observed_categories(df, val_idx)
    GK.assert_no_company_overlap(train_df, val_df)

    chain = GK.fit_lookup_chain(train_df)
    level, _ = HY.lookup_levels(val_df, chain)
    companies = HY.observed_values(train_df["Company"])
    company_mask, cstats = HY.seen_company_mask(val_df, companies)

    assert (level == 1).sum() == 0
    assert cstats["n_seen_rows"] == 0
    assert not company_mask.any()


# --------------------------------------------------------------------------- #
# 5. 层级交叉校验
# --------------------------------------------------------------------------- #

def test_lookup_levels_matches_apply_lookup_chain():
    """``lookup_levels`` 与 ``apply_lookup_chain`` 的三级行数必须逐项相等。"""
    chain = build_chain(
        [base_row()] * 3 + [base_row(company="B")] * 2
        + [base_row(product="P2", issue="I2", company="A")] * 2
    )
    frame = make_frame([
        base_row(),                                        # 组合已见 → level 1
        base_row(company="B"),                             # 组合已见 → level 1
        base_row(product="P2", issue="I2", company="Z"),   # P×I 已见 → level 2
        base_row(product="P9", issue="I9", company="Z"),   # 都未命中 → level 3
    ])
    _, stats = GK.apply_lookup_chain(frame, chain)
    level, lvl_stats = HY.lookup_levels(frame, chain, expect=stats)
    assert level.tolist() == [1, 1, 2, 3]
    assert lvl_stats["level1_pic_rows"] == stats["level1_pic_rows"] == 2
    assert lvl_stats["level2_pi_rows"] == stats["level2_pi_rows"] == 1
    assert lvl_stats["level3_majority_rows"] == stats["level3_majority_rows"] == 1
    assert lvl_stats["cross_check_vs_apply_lookup_chain"] == "PASS"


def test_lookup_levels_raises_on_mismatch():
    """传进来的参照统计对不上时必须抛错，而不是静默采用其中一份。"""
    chain = build_chain([base_row()] * 3)
    frame = make_frame([base_row()])
    with pytest.raises(AssertionError):
        HY.lookup_levels(frame, chain, expect={"level1_pic_rows": 99,
                                               "level2_pi_rows": 0,
                                               "level3_majority_rows": 0})


def test_lookup_levels_marks_pi_hit_as_level_two():
    """组合未见但 P×I 已见 → level 2；两者都未见 → level 3。"""
    chain = build_chain([base_row(product="P1", issue="I1", company="A")] * 3)
    frame = make_frame([
        base_row(product="P1", issue="I1", company="Z"),   # P×I 命中 → 2
        base_row(product="P9", issue="I9", company="Z"),   # 都未命中 → 3
    ])
    level, _ = HY.lookup_levels(frame, chain)
    assert level.tolist() == [2, 3]


# --------------------------------------------------------------------------- #
# 6. 路由统计
# --------------------------------------------------------------------------- #

def test_routing_stats_shares_sum_to_one():
    mask = np.array([True, True, False, False], dtype=bool)
    level = np.array([1, 2, 3, 3], dtype=np.int8)
    stats = HY.routing_stats(mask, level, "demo")
    assert stats["n_lookup_rows"] == 2
    assert stats["n_ml_rows"] == 2
    assert stats["lookup_share"] + stats["ml_share"] == pytest.approx(1.0)
    inner = stats["lookup_side_levels"]
    assert inner["level1_share_of_lookup"] + inner["level2_share_of_lookup"] \
        + inner["level3_share_of_lookup"] == pytest.approx(1.0)


def test_routing_stats_handles_empty_lookup_side():
    """查表侧一行都没有时（GroupKFold 的情形）不能除零。"""
    mask = np.zeros(5, dtype=bool)
    level = np.full(5, 3, dtype=np.int8)
    stats = HY.routing_stats(mask, level, "empty")
    assert stats["lookup_share"] == 0.0
    assert stats["lookup_side_levels"]["level1_share_of_lookup"] is None


# --------------------------------------------------------------------------- #
# 7. 选型规则
# --------------------------------------------------------------------------- #

def _scheme(key, f1):
    return {"key": key, "name": HY.SCHEME_TITLES[key], "n_rows": 100,
            "macro_f1": f1, "accuracy": f1,
            "f1_explanation": f1, "f1_non_monetary": f1, "f1_monetary": f1,
            "per_class": {}, "confusion_matrix": [[1]], "predicted_share": {},
            "delta_vs_lookup": None, "delta_vs_nb": None}


def _protocols(v1, v2, lookup, nb, gk_nb, gk_lookup):
    validation = {"schemes": [_scheme("hybrid_v1", v1), _scheme("hybrid_v2", v2),
                              _scheme("lookup_pic", lookup), _scheme("naive_bayes", nb)],
                  "n_eval_rows": 100, "routing": {
                      "hybrid_v1": {"lookup_share": 0.9, "ml_share": 0.1},
                      "hybrid_v2": {"lookup_share": 0.95, "ml_share": 0.05}}}
    summary = {k: {"name": HY.SCHEME_TITLES[k], "macro_f1_mean": m,
                   "macro_f1_std": 0.0, "per_fold": [m] * 3, "min": m, "max": m}
               for k, m in (("hybrid_v1", gk_nb), ("hybrid_v2", gk_nb),
                            ("lookup_pic", gk_lookup), ("naive_bayes", gk_nb))}
    return validation, summary


def gk_block(summary: dict) -> dict:
    """把 summary 包成 select_scheme 需要的 group_kfold 结构。"""
    return {"summary": summary}


def test_selection_accepts_hybrid_when_both_checks_pass():
    validation, summary = _protocols(v1=0.50, v2=0.48, lookup=0.48, nb=0.45,
                                     gk_nb=0.40, gk_lookup=0.32)
    sel = HY.select_scheme(validation, gk_block(summary))
    assert sel["decision"] == "hybrid"
    assert sel["selected"] == "hybrid_v1"
    assert sel["checks"]["validation_hybrid_ge_lookup"]["pass"] is True


def test_selection_rejects_hybrid_when_below_lookup_on_validation():
    """validation 上混合低于纯查表 → 直接否掉混合，与 GroupKFold 无关。"""
    validation, summary = _protocols(v1=0.40, v2=0.39, lookup=0.48, nb=0.45,
                                     gk_nb=0.40, gk_lookup=0.32)
    sel = HY.select_scheme(validation, gk_block(summary))
    assert sel["decision"] == "pure"
    assert sel["selected"] == "naive_bayes"     # GroupKFold 更高的那个纯方案


def test_selection_tolerance_is_applied_to_groupkfold_check():
    """GroupKFold 上混合低 NB 0.0019（在 0.002 容差内）应通过；低 0.0021 应否决。"""
    validation, summary = _protocols(v1=0.50, v2=0.50, lookup=0.48, nb=0.45,
                                     gk_nb=0.4000, gk_lookup=0.32)
    summary["hybrid_v1"]["macro_f1_mean"] = 0.4000 - 0.0019
    summary["hybrid_v2"]["macro_f1_mean"] = 0.4000 - 0.0019
    assert HY.select_scheme(validation, gk_block(summary))["decision"] == "hybrid"

    summary["hybrid_v1"]["macro_f1_mean"] = 0.4000 - 0.0021
    summary["hybrid_v2"]["macro_f1_mean"] = 0.4000 - 0.0021
    assert HY.select_scheme(validation, gk_block(summary))["decision"] == "pure"


def test_selection_prefers_v1_on_tie():
    validation, summary = _protocols(v1=0.50, v2=0.50, lookup=0.48, nb=0.45,
                                     gk_nb=0.40, gk_lookup=0.32)
    sel = HY.select_scheme(validation, gk_block(summary))
    assert sel["selected"] == "hybrid_v1"
    assert sel["variant_comparison_validation"]["margin"] == 0.0


def test_selection_reports_pure_scheme_dominance():
    """纯方案在两个口径上都不劣于混合时，必须被记为"支配"，不能悄悄略过。"""
    validation, summary = _protocols(v1=0.50, v2=0.48, lookup=0.48, nb=0.55,
                                     gk_nb=0.40, gk_lookup=0.32)
    sel = HY.select_scheme(validation, gk_block(summary))
    assert sel["decision"] == "hybrid"          # 规则仍判混合
    keys = [d["key"] for d in sel["dominated_by_pure_scheme"]]
    assert keys == ["naive_bayes"]              # 但 NB 两个口径都更高
    assert sel["validation_ranking"][0] == "naive_bayes"


# --------------------------------------------------------------------------- #
# 8. JSON 结构
# --------------------------------------------------------------------------- #

def _minimal_payload() -> dict:
    validation, summary = _protocols(v1=0.50, v2=0.48, lookup=0.48, nb=0.45,
                                     gk_nb=0.40, gk_lookup=0.32)
    folds = [{"label": f"groupkfold_fold{i}", "fold": i, "schemes": validation["schemes"],
              "degenerate_routing": {"is_degenerate": True}} for i in (1, 2, 3)]
    gk = {"n_splits": 3, "folds": folds, "summary": summary}
    sel = HY.select_scheme(validation, gk)
    return {
        "meta": {"test_used": False, "test_read_count": 0, "smoke": False},
        "routing_rules": {},
        "protocols": {"validation": validation, "group_kfold": gk},
        "selection": sel,
        "decision_log_suggestions": {"26": {"id": 26}},
    }


def test_validate_payload_accepts_valid_structure():
    HY.validate_results_payload(_minimal_payload())


def test_validate_payload_rejects_missing_top_key():
    p = _minimal_payload()
    del p["selection"]
    with pytest.raises(ValueError, match="缺少顶层字段"):
        HY.validate_results_payload(p)


def test_validate_payload_rejects_test_usage():
    """阶段 A 只要碰了测试集就必须自检失败。"""
    p = _minimal_payload()
    p["meta"]["test_used"] = True
    with pytest.raises(ValueError):
        HY.validate_results_payload(p)

    p2 = _minimal_payload()
    p2["meta"]["test_read_count"] = 1
    with pytest.raises(ValueError):
        HY.validate_results_payload(p2)


def test_validate_payload_rejects_row_count_mismatch():
    p = _minimal_payload()
    p["protocols"]["validation"]["schemes"][0]["n_rows"] = 999
    with pytest.raises(ValueError, match="行数"):
        HY.validate_results_payload(p)


def test_validate_payload_rejects_non_degenerate_groupkfold():
    """GroupKFold 的折叠若没有退化标记，说明路由键被动过，必须拒绝。"""
    p = _minimal_payload()
    p["protocols"]["group_kfold"]["folds"][0]["degenerate_routing"]["is_degenerate"] = False
    with pytest.raises(ValueError, match="退化"):
        HY.validate_results_payload(p)


# --------------------------------------------------------------------------- #
# 9. 真实产物（存在时）
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not RESULTS_JSON.exists(), reason="真实产物尚未生成")
def test_real_results_payload_is_valid():
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    HY.validate_results_payload(payload)
    assert payload["meta"]["test_used"] is False
    assert len(payload["protocols"]["group_kfold"]["folds"]) == HY.N_SPLITS


def test_smoke_output_never_overwrites_production_artifact():
    """冒烟必须另存：抽样选型一旦覆盖 hybrid_results.json，阶段 B 会拿它去确认。"""
    assert Path(HY.smoke_path(HY.OUTPUT_JSON)) == Path("data/hybrid_results_smoke.json")
    assert HY.smoke_path(HY.OUTPUT_JSON) != HY.OUTPUT_JSON
