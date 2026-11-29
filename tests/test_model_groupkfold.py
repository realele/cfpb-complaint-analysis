#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/model_groupkfold.py 的自动化测试（T3.3）。

覆盖任务书要求的四项 + 若干回归保护：

  1. **GroupKFold 公司零重叠**（合成数据）：每折 ``assert_no_company_overlap``
     返回 PASS；同时反向验证——公司一旦串折，断言必须抛错（不是打印警告）。
  2. **查表回退链在全未见公司上的行为**：验证折公司一家都不在训练折时，
     P×I×C 必然全未命中 → 落 P×I → 再落全局多数类；并核对各级行占比。
  3. **折间行数全覆盖且无重复**：3 折验证集并集 = 全集、两两交集为空；
     反向验证残缺/重叠的划分会被 ``validate_partition`` 拦下。
  4. **结果 JSON 结构完整性**：优先校验真实产物 ``data/groupkfold_results.json``；
     文件不存在时用合成 payload 校验同一套 schema（新克隆也能跑通）。

另外钉住三个容易静默失效的点：

  5. 折内子表必须删掉 dtype 里未观测的类别——否则 CategoryCodeEncoder 会把
     验证折公司收进编码表，LightGBM 认为「见过」，分组实验当场失效；
  6. 编码器类别表一旦含验证折公司，``assert_encoder_ignores_val_companies`` 必须抛错；
  7. 本脚本超参与 T3.2 最终选点一致（``verify_config_against_t32``），
     不一致则两组评估不可比。

测试全部用合成数据，不依赖 data/ 下的真实 parquet。

运行::

    pytest tests/test_model_groupkfold.py -v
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

import model_full as MF  # noqa: E402
import model_groupkfold as GK  # noqa: E402

TARGET = GK.TARGET
FEATURES = GK.FEATURES
EXP = "Closed with explanation"
NONMON = "Closed with non-monetary relief"
MON = "Closed with monetary relief"
CLASSES = list(GK.TARGET_CLASSES)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "data" / "groupkfold_results.json"
COMPARISON_JSON = Path(__file__).resolve().parents[1] / "data" / "model_comparison.json"


# --------------------------------------------------------------------------- #
# 合成数据
# --------------------------------------------------------------------------- #

def make_frame(rows: list[dict], *, categorical: bool = True) -> pd.DataFrame:
    """按行字典造一份含 FEATURES + TARGET 的 DataFrame。

    ``categorical=True`` 时把特征列做成 category dtype（与 parquet 实际一致），
    这样才能测出「iloc 保留整份类别表」那个坑。
    """
    df = pd.DataFrame(rows)
    for col in FEATURES:
        df[col] = df[col].astype(str)
        if categorical:
            df[col] = df[col].astype("category")
    df[TARGET] = df[TARGET].astype(str)
    return df


def make_company_frame(n_companies: int = 12, rows_per_company: int = 4) -> pd.DataFrame:
    """每家公司若干行、类别交替，用于切分与覆盖性测试。"""
    rows = []
    labels = [EXP, NONMON, MON]
    for c in range(n_companies):
        for r in range(rows_per_company):
            rows.append({
                "Product": f"P{r % 3}",
                "Issue": f"I{r % 2}",
                "Company": f"Company_{c:02d}",
                "State": "CA",
                "Submitted via": "Web",
                TARGET: labels[(c + r) % 3],
            })
    return make_frame(rows)


# --------------------------------------------------------------------------- #
# 1. 零重叠：正向 PASS + 反向必须抛错
# --------------------------------------------------------------------------- #

def test_groupkfold_zero_overlap_all_folds():
    """3 折里每一折训练折与验证折的公司交集必须为空。"""
    df = make_company_frame(n_companies=12, rows_per_company=4)
    folds = GK.group_kfold_indices(df, n_splits=3)

    assert len(folds) == 3
    for k, (tr_idx, va_idx) in enumerate(folds, start=1):
        train_df = GK.subset_with_observed_categories(df, tr_idx)
        val_df = GK.subset_with_observed_categories(df, va_idx)
        info = GK.assert_no_company_overlap(train_df, val_df, fold=k)
        assert info["n_overlap"] == 0
        assert info["check"] == "PASS"
        # 公司数相加必须等于总组数（既不重也不漏）
        assert info["n_train_companies"] + info["n_val_companies"] == 12
        # 行层面同理
        assert len(train_df) + len(val_df) == len(df)


def test_overlap_assertion_raises_when_company_shared():
    """公司串折时必须抛 AssertionError —— 这条实验的全部意义压在这个硬断言上。"""
    train_df = make_frame([
        {"Product": "P0", "Issue": "I0", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
        {"Product": "P0", "Issue": "I0", "Company": "B", "State": "CA",
         "Submitted via": "Web", TARGET: NONMON},
    ])
    val_df = make_frame([
        {"Product": "P1", "Issue": "I1", "Company": "B", "State": "CA",
         "Submitted via": "Web", TARGET: MON},
    ])
    with pytest.raises(AssertionError, match="公司重叠"):
        GK.assert_no_company_overlap(train_df, val_df)


# --------------------------------------------------------------------------- #
# 2. 查表回退链：P×I×C → P×I → 全局多数类
# --------------------------------------------------------------------------- #

def test_lookup_chain_fallback_on_unseen_companies():
    """验证折公司全未见时，查表必须逐级回退，且各级行占比可核对。

    训练折（公司 A、B）：
      (P1, I1) 出现 5 行，全部 explanation  → P×I 查表 = explanation
      (P2, I2) 出现 2 行，全部 non-monetary  → P×I 查表 = non-monetary
      → 全局多数类 = explanation（5 > 2）

    验证折（公司 C，未见）：
      (P1, I1) → P×I×C 未命中、P×I 命中 → level 2，预测 explanation
      (P2, I2) → P×I×C 未命中、P×I 命中 → level 2，预测 non-monetary
      (P9, I9) → 两级都未命中 → level 3，预测全局多数类 explanation
    """
    train_df = make_frame(
        [{"Product": "P1", "Issue": "I1", "Company": "A", "State": "CA",
          "Submitted via": "Web", TARGET: EXP}] * 3
        + [{"Product": "P1", "Issue": "I1", "Company": "B", "State": "CA",
            "Submitted via": "Web", TARGET: EXP}] * 2
        + [{"Product": "P2", "Issue": "I2", "Company": "A", "State": "CA",
            "Submitted via": "Web", TARGET: NONMON}] * 2
    )
    val_df = make_frame([
        {"Product": "P1", "Issue": "I1", "Company": "C", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
        {"Product": "P2", "Issue": "I2", "Company": "C", "State": "CA",
         "Submitted via": "Web", TARGET: NONMON},
        {"Product": "P9", "Issue": "I9", "Company": "C", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ])

    chain = GK.fit_lookup_chain(train_df)
    assert chain["global_majority"] == EXP
    assert chain["n_pic_combos"] == 3          # (P1,I1,A) (P1,I1,B) (P2,I2,A)
    assert chain["n_pi_combos"] == 2           # (P1,I1) (P2,I2)

    preds, stats = GK.apply_lookup_chain(val_df, chain)

    assert [CLASSES[i] for i in preds] == [EXP, NONMON, EXP]
    # 公司全未见 → P×I×C 命中必须为 0（本任务的核心机制）
    assert stats["level1_pic_rows"] == 0
    assert stats["n_pic_hit_combos"] == 0
    # 两级 P×I 命中 2 行，剩 1 行退回全局多数类
    assert stats["level2_pi_rows"] == 2
    assert stats["level3_majority_rows"] == 1
    assert stats["n_total"] == 3
    assert stats["pi_covered_rows"] == 2
    assert stats["pi_covered_share"] == pytest.approx(2 / 3, abs=1e-6)
    assert stats["level2_share"] == pytest.approx(2 / 3, abs=1e-6)
    assert stats["level3_share"] == pytest.approx(1 / 3, abs=1e-6)
    assert stats["global_majority"] == EXP

    # 组合层面的命中率必须按去重后的 P×I 组合计：3 个组合（P1I1 / P2I2 / P9I9）
    # 命中 2 个。若误按 P×I×C 级别的行数去数，会得到「分子 > 分母」的荒谬值。
    assert stats["n_unique_val_pi_combos"] == 3
    assert stats["n_pi_hit_combos"] == 2
    assert 0.0 <= stats["n_unique_val_pi_hit_share"] <= 1.0


def test_lookup_chain_hits_pic_when_company_is_shared():
    """对照组：公司见过时 P×I×C 应当命中（证明上面的 level1=0 不是实现写死）。"""
    train_df = make_frame([
        {"Product": "P1", "Issue": "I1", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: MON},
        {"Product": "P1", "Issue": "I1", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: MON},
    ])
    val_df = make_frame([
        {"Product": "P1", "Issue": "I1", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: MON},
    ])
    chain = GK.fit_lookup_chain(train_df)
    preds, stats = GK.apply_lookup_chain(val_df, chain)
    assert [CLASSES[i] for i in preds] == [MON]
    assert stats["level1_pic_rows"] == 1
    assert stats["n_pic_hit_combos"] == 1


def test_lookup_chain_empty_train_falls_back_to_majority():
    """训练折只有一类时，P×I 查表也全命中该类的分支；空组合走多数类。"""
    train_df = make_frame([
        {"Product": "P1", "Issue": "I1", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: MON},
    ])
    val_df = make_frame([
        {"Product": "P8", "Issue": "I8", "Company": "Z", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ])
    chain = GK.fit_lookup_chain(train_df)
    preds, stats = GK.apply_lookup_chain(val_df, chain)
    assert [CLASSES[i] for i in preds] == [MON]
    assert stats["level3_majority_rows"] == 1


# --------------------------------------------------------------------------- #
# 3. 折间覆盖：并集 = 全集、两两不交
# --------------------------------------------------------------------------- #

def test_fold_partition_covers_all_rows_exactly_once():
    df = make_company_frame(n_companies=12, rows_per_company=4)
    folds = GK.group_kfold_indices(df, n_splits=3)

    val_idx_all = np.concatenate([v for _, v in folds])
    assert len(val_idx_all) == len(df)
    assert len(np.unique(val_idx_all)) == len(df)          # 无重复
    assert set(val_idx_all.tolist()) == set(range(len(df)))  # 全覆盖

    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            assert len(np.intersect1d(folds[i][1], folds[j][1])) == 0


def test_validate_partition_rejects_missing_rows():
    """少一行的划分必须被拦下——否则 F1 会「看起来正常」但少算了样本。"""
    df = make_company_frame(n_companies=6, rows_per_company=2)
    folds = GK.group_kfold_indices(df, n_splits=3)
    broken = [(tr, va[:-1]) for tr, va in folds]
    with pytest.raises(ValueError, match="未覆盖全集"):
        GK.validate_partition(broken, len(df))


def test_validate_partition_rejects_duplicate_rows():
    df = make_company_frame(n_companies=6, rows_per_company=2)
    folds = GK.group_kfold_indices(df, n_splits=3)
    dup = list(folds)
    dup[1] = (dup[1][0], np.concatenate([dup[1][1], folds[0][1][:1]]))
    with pytest.raises(ValueError, match="重复"):
        GK.validate_partition(dup, len(df))


def test_n_splits_more_than_groups_raises():
    df = make_company_frame(n_companies=2, rows_per_company=2)
    with pytest.raises(ValueError, match="超过组数"):
        GK.group_kfold_indices(df, n_splits=3)


# --------------------------------------------------------------------------- #
# 4. 编码器不得看到验证折公司（分组实验的静默失效点）
# --------------------------------------------------------------------------- #

def test_subset_drops_unused_company_categories():
    """iloc 子表会保留整份 dtype 类别表，必须显式删掉未观测类别。"""
    df = make_frame([
        {"Product": "P0", "Issue": "I0", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
        {"Product": "P0", "Issue": "I0", "Company": "B", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
        {"Product": "P0", "Issue": "I0", "Company": "C", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ])
    assert len(df["Company"].cat.categories) == 3

    sub = GK.subset_with_observed_categories(df, np.array([0]))
    assert list(sub["Company"].cat.categories) == ["A"]

    # 未处理时确实会带上全部类别（这正是那个坑）
    naive = df.iloc[[0]]
    assert len(naive["Company"].cat.categories) == 3

    # CategoryCodeEncoder 读的是 dtype 类别表：未处理 → 含 B/C；处理后 → 只剩 A
    enc_naive = MF.CategoryCodeEncoder().fit(naive)
    assert set(enc_naive.categories_["Company"]) == {"A", "B", "C"}
    enc_clean = MF.CategoryCodeEncoder().fit(sub)
    assert set(enc_clean.categories_["Company"]) == {"A"}


def test_encoder_leak_check_raises_on_val_company():
    """编码器类别表含验证折公司时必须抛错（dict 与 list 两种输入都要覆盖）。"""
    train_df = make_frame([
        {"Product": "P0", "Issue": "I0", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ])
    val_df = make_frame([
        {"Product": "P0", "Issue": "I0", "Company": "B", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ])
    clean_encoder = MF.CategoryCodeEncoder().fit(train_df)
    info = GK.assert_encoder_ignores_val_companies(clean_encoder.categories_, val_df)
    assert info["n_leaked"] == 0 and info["check"] == "PASS"

    # 人为把 B 塞进类别表：两种结构都要被抓到
    dirty_dict = {k: v for k, v in clean_encoder.categories_.items()}
    dirty_dict["Company"] = pd.Index(["A", "B"])
    with pytest.raises(AssertionError, match="验证折公司"):
        GK.assert_encoder_ignores_val_companies(dirty_dict, val_df)

    dirty_list = [clean_encoder.categories_[col] for col in FEATURES]
    dirty_list[FEATURES.index("Company")] = pd.Index(["A", "B"])
    with pytest.raises(AssertionError, match="验证折公司"):
        GK.assert_encoder_ignores_val_companies(dirty_list, val_df)


def test_company_group_codes_rejects_missing_company():
    df = make_frame([
        {"Product": "P0", "Issue": "I0", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ])
    df.loc[0, "Company"] = np.nan
    with pytest.raises(ValueError, match="缺失值"):
        GK.company_group_codes(df)


def test_company_group_codes_works_for_object_dtype():
    """非 category 列（合成数据常见）也要能拿到整数码。"""
    df = make_frame([
        {"Product": "P0", "Issue": "I0", "Company": "A", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
        {"Product": "P0", "Issue": "I0", "Company": "B", "State": "CA",
         "Submitted via": "Web", TARGET: EXP},
    ], categorical=False)
    codes = GK.company_group_codes(df)
    assert codes.tolist() == [0, 1]
    assert (codes >= 0).all()


# --------------------------------------------------------------------------- #
# 5. 小工具：编码与类别分布
# --------------------------------------------------------------------------- #

def test_class_distribution_shares_sum_to_one():
    codes = np.array([0, 0, 0, 1, 2], dtype=np.int8)
    dist = GK.class_distribution(codes)
    assert dist[EXP]["n"] == 3
    assert dist[EXP]["share"] == pytest.approx(0.6, abs=1e-6)
    assert dist[MON]["share"] == pytest.approx(0.2, abs=1e-6)
    assert sum(d["share"] for d in dist.values()) == pytest.approx(1.0, abs=1e-6)


def test_encode_predictions_rejects_unknown_label():
    with pytest.raises(ValueError, match="未知类别"):
        GK.encode_predictions(["Closed with explanation", "Something else"])
    assert GK.encode_predictions([MON, EXP]).tolist() == [2, 0]


# --------------------------------------------------------------------------- #
# 6. 结果 JSON 结构完整性
# --------------------------------------------------------------------------- #

def _fake_metrics(n_rows: int, offset: int = 0) -> dict:
    """造一组合法的指标记录（混淆矩阵总数 = n_rows）。"""
    y_true = np.zeros(n_rows, dtype=np.int8)
    y_pred = np.zeros(n_rows, dtype=np.int8)
    # 让每折数字略有差异，避免测试退化成「全部相等」
    k = min(offset, n_rows)
    y_pred[:k] = 1
    return MF.metrics_from_codes(y_true, y_pred, n_boot=0)


def build_synthetic_payload() -> dict:
    """按生产代码的组装路径造一份最小合法 payload（新克隆无真实产物时用）。"""
    temporal = {"values": dict(GK.TEMPORAL_F1_FALLBACK),
                "source": "内置常量", "from_json": False}
    folds = []
    for k in (1, 2, 3):
        n_val = 10
        metrics = _fake_metrics(n_val, offset=k)
        models = {}
        for key, _, _ in GK.MODEL_SPECS:
            models[key] = GK._model_record(
                key, metrics, fit_seconds=1.0, predict_seconds=0.1, probe=None,
                fit_rows=20, hyperparameters={"k": k}, notes="synthetic",
            )
        folds.append({
            "fold": k,
            "n_train_rows": 20,
            "n_val_rows": n_val,
            "n_train_companies": 8,
            "n_val_companies": 4,
            "company_overlap": {"n_train_companies": 8, "n_val_companies": 4,
                                "n_overlap": 0, "check": "PASS"},
            "train_class_distribution": GK.class_distribution(np.zeros(20, dtype=np.int8)),
            "val_class_distribution": GK.class_distribution(np.zeros(n_val, dtype=np.int8)),
            "pi_coverage": {"row_covered_share": 0.5},
            "models": models,
        })
    summary = GK.build_summary(folds, temporal)
    return {
        "meta": {"generated_at": "2026-01-01T00:00:00+08:00",
                 "script": "src/model_groupkfold.py",
                 "n_splits": GK.N_SPLITS, "group_key": GK.GROUP_KEY,
                 "test_used": False, "n_train_rows": 30,
                 "protocol": {}, "peak_rss_mb": 100.0, "elapsed_seconds": 1.0},
        "folds": folds,
        "summary": summary,
        "temporal_comparison": GK.build_temporal_comparison(summary, temporal),
    }


def test_json_schema_with_synthetic_payload():
    payload = build_synthetic_payload()
    GK.validate_results_payload(payload)          # 不抛错即通过
    assert len(payload["folds"]) == 3
    assert payload["summary"]["models"]["lookup_pic"]["macro_f1_std"] >= 0


def test_json_schema_rejects_broken_records():
    payload = build_synthetic_payload()

    # 混淆矩阵总数与验证折行数不符
    bad = json.loads(json.dumps(payload))
    bad["folds"][0]["models"]["lookup_pic"]["confusion_matrix"][0][0] += 1
    with pytest.raises(ValueError, match="混淆矩阵总数"):
        GK.validate_results_payload(bad)

    # 公司重叠不为 0
    bad = json.loads(json.dumps(payload))
    bad["folds"][1]["company_overlap"]["n_overlap"] = 2
    with pytest.raises(ValueError, match="公司重叠"):
        GK.validate_results_payload(bad)

    # 差值不自洽
    bad = json.loads(json.dumps(payload))
    bad["temporal_comparison"]["rows"][0]["delta_vs_temporal"] += 0.01
    with pytest.raises(ValueError, match="差值不自洽"):
        GK.validate_results_payload(bad)

    # 缺折
    bad = json.loads(json.dumps(payload))
    bad["folds"] = bad["folds"][:2]
    with pytest.raises(ValueError, match="期望 3"):
        GK.validate_results_payload(bad)


@pytest.mark.skipif(not RESULTS_JSON.exists(),
                    reason="data/groupkfold_results.json 尚未生成（跑完 T3.3 后生效）")
def test_real_results_json_structure():
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    GK.validate_results_payload(payload)

    meta = payload["meta"]
    assert meta["test_used"] is False
    assert meta["group_key"] == "Company"
    assert meta["n_splits"] == 3

    for fold in payload["folds"]:
        assert fold["company_overlap"]["n_overlap"] == 0
        assert fold["models"]["lookup_pic"]["fallback"]["level1_pic_rows"] == 0
        assert fold["models"]["lightgbm"]["status"] in ("OK", "SKIPPED")
        if fold["models"]["lightgbm"]["status"] == "OK":
            rate = fold["models"]["lightgbm"]["unseen_rate"]["Company"]["unseen_rate"]
            assert rate == pytest.approx(1.0)

    # 与时间划分的差值必须真的等于「GK 均值 − 时间划分」
    for row in payload["temporal_comparison"]["rows"]:
        if row["delta_vs_temporal"] is None:
            continue
        assert row["delta_vs_temporal"] == pytest.approx(
            row["gkfold_mean"] - row["temporal_macro_f1"], abs=1e-6)


# --------------------------------------------------------------------------- #
# 7. 配置与 T3.2 同源
# --------------------------------------------------------------------------- #

def test_config_matches_t32_selection():
    """折内不调参的前提是「配置和 T3.2 一致」，否则两组评估不可比。"""
    check = GK.verify_config_against_t32(COMPARISON_JSON)
    if not COMPARISON_JSON.exists():
        assert check["checked"] is False
    else:
        assert check["checked"] is True
        assert check["mismatches"] == []


def test_config_check_skips_when_file_missing(tmp_path):
    check = GK.verify_config_against_t32(tmp_path / "nope.json")
    assert check["checked"] is False
    assert "跳过" in check["note"]
