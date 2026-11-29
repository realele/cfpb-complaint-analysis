#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/model_full.py 的自动化测试（T3.2）。

覆盖作业要求的三项 + 若干回归保护：

  1. **调参网格选择的确定性**：``select_best`` 同输入同输出、平局取网格先后顺序；
     端到端再验一次——``tune_naive_bayes`` 在同一份合成数据上跑两遍，网格成绩与
     最终选点必须逐个相同（NB 无随机性，最适合当这个"确定性"的标尺）。
  2. **最终模型只在 train 上拟合的协议检查**（合成数据模拟）：
     - ``guard_final_fit`` 在训练侧混进 2024 年行时抛错；
     - ``guard_test_window`` 在测试侧早于训练侧最晚日期时抛错；
     - ``fit_final_one_hot`` 的 ``n_fit_rows`` 等于传入的 train 行数，且编码器的
       类别表里不含"只在测试集出现"的公司。
  3. **model_comparison.json 结构完整**：4 个模型的字段齐全、CI 包住点估计、
   混淆矩阵总数等于测试集行数、引用的 2 条基线数字与阶段二一致（真实产物存在时
   校验；不存在时用合成记录校验 schema，保证新克隆也能跑通）。
  4. 评估函数与 sklearn 的 macro F1 / 分类别 F1 一致；Bootstrap 与阶段二实现同值。
  5. 标签编码（category 整数通道）与 ``baseline_temporal._encode_labels`` 等价。
  6. 类别冻结编码：未见类别 → -1，同一字符串在训练/测试两张表里拿到同一个码。
  7. 分块预测与一次性预测给出完全相同的结果（分块只是省内存，不许改变结果）。

测试全部用合成数据，不依赖 data/ 下的真实 parquet——单测跑得快，也不会因为
数据文件缺失而红。

运行::

    pytest tests/test_model_full.py -v
    pytest -q                     # 全量（含阶段一/二/三的全部测试）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import OneHotEncoder

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import baseline_temporal as BT  # noqa: E402
import model_full as MF  # noqa: E402

TARGET = MF.TARGET
FEATURES = MF.FEATURES
EXP = "Closed with explanation"
NONMON = "Closed with non-monetary relief"
MON = "Closed with monetary relief"
CLASSES = list(MF.TARGET_CLASSES)

RESULTS_JSON = Path(__file__).resolve().parents[1] / "data" / "model_comparison.json"


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #

def make_frame(
    n_exp: int, n_nonmon: int, n_mon: int, *, start: str, freq_days: int = 1,
    companies=("EQUIFAX, INC.", "TRANSUNION INTERMEDIATE HOLDINGS, INC."),
    products=("Credit reporting or other personal consumer reports",),
) -> pd.DataFrame:
    """构造带日期、按三类数量指定、类别列已转 category 的合成 DataFrame。

    行序固定（先 explanation、再 non-monetary、最后 monetary），日期从 start 起
    等间隔递增。公司/产品在行间轮转，保证类别基数 > 1（否则编码器只有一列，
    "未见类别 → -1" 这条就测不出来）。
    """
    labels = [EXP] * n_exp + [NONMON] * n_nonmon + [MON] * n_mon
    n = len(labels)
    return pd.DataFrame({
        "Date received": pd.date_range(start=start, periods=n, freq=f"{freq_days}D"),
        TARGET: pd.Categorical(labels, categories=CLASSES),
        "Product": pd.Categorical([products[i % len(products)] for i in range(n)]),
        "Issue": pd.Categorical(
            [f"Issue {i % 3}" for i in range(n)]
        ),
        "Company": pd.Categorical([companies[i % len(companies)] for i in range(n)]),
        "State": pd.Categorical([["CA", "TX", "NY"][i % 3] for i in range(n)]),
        "Submitted via": pd.Categorical([["Web", "Phone"][i % 2] for i in range(n)]),
    })


@pytest.fixture(scope="module")
def split_frame() -> pd.DataFrame:
    """跨 2022 / 2023 边界的合成训练集：前 60 行 2022 年，后 40 行 2023 年。"""
    early = make_frame(40, 15, 5, start="2022-06-01", freq_days=3)   # 2022-06-01 ~ 2022-11-25
    late = make_frame(20, 15, 5, start="2023-01-05", freq_days=9)    # 2023-01-05 ~ 2023-12-14
    return pd.concat([early, late], ignore_index=True)


@pytest.fixture(scope="module")
def one_hot_bundle(split_frame):
    """在 split_frame 上拟合 one-hot 编码器 + 逻辑回归，供预测一致性等测试复用。"""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X = encoder.fit_transform(split_frame[FEATURES])
    y = MF.encode_labels_fast(split_frame[TARGET])
    model = LogisticRegression(max_iter=200, C=1.0, class_weight="balanced", random_state=42)
    model.fit(X, y)
    return encoder, model


# --------------------------------------------------------------------------- #
# 1. 时间切分与协议门禁（"最终模型只在 train 上拟合"）
# --------------------------------------------------------------------------- #

def test_01_split_train_internal_has_no_overlap(split_frame):
    """sub-train 最晚日期必须早于 validation 最早日期，且两侧都非空。"""
    sub, val = MF.split_train_internal(split_frame)

    assert not sub.empty and not val.empty
    assert sub["Date received"].max() <= MF.SUB_TRAIN_END
    assert val["Date received"].min() >= MF.VAL_START
    assert sub["Date received"].max() < val["Date received"].min()


def test_02_guard_final_fit_records_rows_and_passes(split_frame):
    """干净数据上门禁通过，并记录拟合行数与日期范围。"""
    guard = MF.guard_final_fit(split_frame)

    assert guard["n_fit_rows"] == len(split_frame)
    assert guard["leakage_check"] == "PASS"
    assert guard["fit_date_max"] <= "2023-12-31"


def test_03_guard_final_fit_rejects_test_period_rows():
    """训练侧混进 2024 年的行时必须抛错，而不是安静地继续拟合。"""
    leaky = make_frame(10, 5, 2, start="2024-03-01")

    with pytest.raises(ValueError, match="测试期数据不得进入训练"):
        MF.guard_final_fit(leaky)


def test_04_guard_test_window_rejects_crossing():
    """测试侧最早日期不晚于训练侧最晚日期时必须抛错。"""
    train_max = pd.Timestamp("2023-12-31 23:59:59")
    good = make_frame(3, 2, 1, start="2024-01-01")
    bad = make_frame(3, 2, 1, start="2023-06-01")

    out = MF.guard_test_window(good, train_max)
    assert out["leakage_check"] == "PASS"
    assert out["test_date_min"] == "2024-01-01"

    with pytest.raises(ValueError):
        MF.guard_test_window(bad, train_max)


def test_05_guard_final_fit_checks_both_sides_when_given_test(split_frame):
    """同时传 train / test 时两侧都要查：正常组合通过，交叉组合抛错。"""
    train = make_frame(20, 10, 4, start="2022-01-01")
    test_ok = make_frame(6, 3, 1, start="2024-01-01")

    out = MF.guard_final_fit(train, test_ok)
    assert out["test_date_min"] == "2024-01-01"
    assert out["n_fit_rows"] == len(train)

    with pytest.raises(ValueError):
        MF.guard_final_fit(train, make_frame(6, 3, 1, start="2022-06-01"))


def test_06_final_one_hot_fits_only_on_train(split_frame):
    """``fit_final_one_hot`` 只在传入的 train 上拟合：行数一致、编码器不见测试集公司。

    这条是作业要求的"最终模型只在 train 上拟合"的正面验证：合成训练集的公司只有
    {-1 家...}，测试集里塞一家训练集没有的公司，编码器的类别表里不应出现它。
    """
    train = split_frame.copy()
    test_only_company = "NEVER SEEN BANK, N.A."
    test = make_frame(5, 3, 1, start="2024-02-01",
                      companies=("EQUIFAX, INC.", test_only_company))

    fit = MF.fit_final_one_hot(train, c_lr=1.0, alpha_nb=1.0, max_iter=200)

    assert fit["info"]["n_fit_rows"] == len(train)
    assert fit["info"]["guard"]["leakage_check"] == "PASS"
    company_cats = set(fit["encoder"].categories_[FEATURES.index("Company")])
    assert test_only_company not in company_cats
    # 训练集里出现过的公司必须都在类别表里（否则等于丢特征）
    assert set(train["Company"].astype(str).unique()) <= company_cats

    # 测试集里那家没见过的公司 → one-hot 全 0（handle_unknown='ignore'）
    X_test = fit["encoder"].transform(test[FEATURES])
    company_start = sum(len(c) for c in fit["encoder"].categories_[:FEATURES.index("Company")])
    company_width = len(fit["encoder"].categories_[FEATURES.index("Company")])
    col_sum = np.asarray(
        X_test[:, company_start:company_start + company_width].sum(axis=1)
    ).ravel()
    unseen_rows = (test["Company"].astype(str) == test_only_company).to_numpy()
    assert unseen_rows.any()
    assert col_sum[unseen_rows].sum() == 0.0


# --------------------------------------------------------------------------- #
# 2. 调参选择确定性（作业要求项）
# --------------------------------------------------------------------------- #

def test_07_select_best_picks_max_and_is_deterministic():
    """同输入同输出，且取 macro F1 最大的点。"""
    grid = [
        {"point": {"C": 0.1}, "macro_f1": 0.40},
        {"point": {"C": 1.0}, "macro_f1": 0.55},
        {"point": {"C": 10.0}, "macro_f1": 0.52},
    ]
    first = MF.select_best(grid)
    second = MF.select_best(grid)

    assert first["macro_f1"] == 0.55
    assert first is second or first == second
    assert first["point"]["C"] == 1.0


def test_08_select_best_tie_breaks_to_first_point():
    """平局取网格先后顺序（先出现者胜），不依赖 dict 顺序或随机性。"""
    grid = [
        {"point": {"alpha": 0.1}, "macro_f1": 0.5},
        {"point": {"alpha": 1.0}, "macro_f1": 0.5},
    ]
    assert MF.select_best(grid)["point"]["alpha"] == 0.1


def test_09_select_best_rejects_empty_grid():
    with pytest.raises(ValueError):
        MF.select_best([])


def test_10_grid_builders_are_fixed_and_complete():
    """三个网格的规模与顺序必须固定（报告里的"调参轨迹"按这个顺序编号）。"""
    lr = MF.build_lr_grid()
    nb = MF.build_nb_grid()
    lgbm = MF.build_lgbm_grid()

    assert [p["C"] for p in lr] == list(MF.LR_CS) == [0.1, 1.0, 10.0]
    assert [p["alpha"] for p in nb] == list(MF.NB_ALPHAS) == [0.1, 1.0]
    assert len(lgbm) == len(MF.LGBM_LEAVES) * len(MF.LGBM_LRS) == 4
    # 顺序：num_leaves 外层、learning_rate 内层
    assert [(p["num_leaves"], p["learning_rate"]) for p in lgbm] == [
        (31, 0.05), (31, 0.1), (63, 0.05), (63, 0.1),
    ]


def test_11_tuning_selection_is_deterministic(split_frame):
    """端到端确定性：同一份合成数据上跑两遍调参，网格成绩与选点逐个相同。"""
    sub, val = MF.split_train_internal(split_frame)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X_sub = encoder.fit_transform(sub[FEATURES])
    X_val = encoder.transform(val[FEATURES])
    y_sub = MF.encode_labels_fast(sub[TARGET])
    y_val = MF.encode_labels_fast(val[TARGET])

    a = MF.tune_naive_bayes(X_sub, y_sub, X_val, y_val)
    b = MF.tune_naive_bayes(X_sub, y_sub, X_val, y_val)

    assert [g["macro_f1"] for g in a["grid"]] == [g["macro_f1"] for g in b["grid"]]
    assert a["selected_params"] == b["selected_params"]
    assert a["best"]["point"] == b["best"]["point"]


# --------------------------------------------------------------------------- #
# 3. 指标、Bootstrap 与标签编码
# --------------------------------------------------------------------------- #

def test_12_metrics_match_sklearn():
    """macro F1 / 分类别 F1 / 混淆矩阵必须与 sklearn 完全一致。"""
    rng = np.random.default_rng(0)
    y_true = rng.choice(3, size=3000, p=[0.6, 0.35, 0.05])
    y_pred = rng.choice(3, size=3000, p=[0.55, 0.4, 0.05])

    out = MF.metrics_from_codes(y_true, y_pred, n_boot=0)

    assert out["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0), abs=1e-6)
    for i, cls in enumerate(CLASSES):
        assert out["per_class"][cls]["f1"] == pytest.approx(
            f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0), abs=1e-6)
    assert np.array_equal(
        np.asarray(out["confusion_matrix"]),
        confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))
    assert out["n_rows"] == 3000


def test_13_bootstrap_matches_phase2_implementation():
    """CI 必须与阶段二的 bootstrap_macro_f1 同值（同种子、同实现），且包住点估计。"""
    rng = np.random.default_rng(7)
    y_true = rng.choice(3, size=5000, p=[0.6, 0.35, 0.05])
    y_pred = rng.choice(3, size=5000, p=[0.5, 0.45, 0.05])

    out = MF.metrics_from_codes(y_true, y_pred, n_boot=200, seed=BT.BOOTSTRAP_SEED)
    _, lo, hi = BT.bootstrap_macro_f1(
        y_true.astype(np.int8), y_pred.astype(np.int8), n_boot=200,
        seed=BT.BOOTSTRAP_SEED, n_classes=3)

    assert out["ci_lo"] == round(lo, 6)
    assert out["ci_hi"] == round(hi, 6)
    assert out["ci_width"] == pytest.approx(hi - lo, abs=1e-6)
    assert out["ci_lo"] <= out["macro_f1"] <= out["ci_hi"]
    assert out["bootstrap"]["n_boot"] == 200

    again = MF.metrics_from_codes(y_true, y_pred, n_boot=200, seed=BT.BOOTSTRAP_SEED)
    assert again["ci_lo"] == out["ci_lo"] and again["ci_hi"] == out["ci_hi"]


def test_14_encode_labels_fast_matches_baseline_encoding(split_frame):
    """category 整数通道的编码结果必须与阶段二的字符串映射逐行相同。"""
    fast = MF.encode_labels_fast(split_frame[TARGET])
    ref = BT._encode_labels(split_frame[TARGET], CLASSES)

    assert np.array_equal(fast, ref)
    # 非 category 输入退回阶段二实现，结果也要一致
    as_object = split_frame[TARGET].astype(str)
    assert np.array_equal(MF.encode_labels_fast(as_object), ref)


def test_15_encode_labels_fast_rejects_unknown_class():
    """目标列出现非三分类取值时必须报错（不能悄悄编码成 0）。"""
    s = pd.Series(pd.Categorical(["Closed with explanation", "In progress"]))
    with pytest.raises(ValueError, match="未知类别"):
        MF.encode_labels_fast(s)


def test_16_check_class_order_rejects_string_labels(split_frame):
    """用字符串标签拟合时 classes_ 是字典序，必须当场抛错（防列序错位）。"""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X = encoder.fit_transform(split_frame[FEATURES])
    y_str = split_frame[TARGET].astype(str)

    model = LogisticRegression(max_iter=200, random_state=42).fit(X, y_str)
    # 字典序：[explanation, monetary, non-monetary] ≠ TARGET_CLASSES 的顺序
    assert list(model.classes_)[1] == MON

    with pytest.raises(ValueError, match="classes_"):
        MF.check_class_order(model)

    y_codes = MF.encode_labels_fast(split_frame[TARGET])
    ok_model = LogisticRegression(max_iter=200, random_state=42).fit(X, y_codes)
    assert np.array_equal(MF.check_class_order(ok_model), np.arange(3))


# --------------------------------------------------------------------------- #
# 4. 类别冻结编码与分块预测
# --------------------------------------------------------------------------- #

def test_17_category_code_encoder_freezes_categories():
    """训练侧冻结码表：同一字符串在两份数据里拿到同一个码，未见类别为 -1。"""
    train = make_frame(10, 5, 2, start="2022-01-01", companies=("A", "B"))
    other = make_frame(4, 2, 1, start="2024-01-01", companies=("A", "C"))

    enc = MF.CategoryCodeEncoder().fit(train)
    codes_train = enc.transform(train[FEATURES])
    codes_other = enc.transform(other[FEATURES])

    company_col = FEATURES.index("Company")
    # "A" 在两张表里都应是 0 号码（不是各自表内的相对位置）
    assert codes_train[train["Company"].astype(str) == "A", company_col].min() == 0
    assert codes_other[other["Company"].astype(str) == "A", company_col].min() == 0
    # "C" 训练集没见过 → -1
    assert set(codes_other[other["Company"].astype(str) == "C", company_col]) == {-1}
    assert enc.n_categories["Company"] == 2


def test_18_category_code_encoder_accepts_object_dtype():
    """非 category 输入也要给出同样的码（生产里 parquet 读出来是 category，
    但测试/手工构造的数据常常是 object）。"""
    train = make_frame(6, 3, 1, start="2022-01-01", companies=("A", "B"))
    as_object = train.copy()
    for col in FEATURES:
        as_object[col] = as_object[col].astype(str)

    enc = MF.CategoryCodeEncoder().fit(train)
    assert np.array_equal(enc.transform(train[FEATURES]), enc.transform(as_object[FEATURES]))


def test_19_chunked_prediction_equals_full_prediction(one_hot_bundle, split_frame):
    """分块预测只是为了省内存，结果必须与一次性预测逐行相同。"""
    encoder, model = one_hot_bundle

    full = model.predict(encoder.transform(split_frame[FEATURES])).astype(np.int8)
    chunked = MF.predict_codes_one_hot(model, encoder, split_frame, chunk_rows=7)

    assert len(chunked) == len(split_frame)
    assert chunked.dtype == np.int8
    assert np.array_equal(full, chunked)


def test_19b_lookup_input_is_memory_only_not_semantics():
    """``_lookup_input`` 只做内存适配：预转 object 后的查表必须与原路径逐行相同。

    这是全流程唯一"绕过既有实现"的地方（把键列先转 object 再交给
    ``BT.build_lookup``，避开 category 上 ``astype(str)`` 的 3.9 GB 瞬时尖峰），
    所以用等价性测试把它钉死：组合数、索引、每个组合的多数类都必须一模一样，
    包括"平局按类别名字母序打破"这条规则。
    """
    # 构造带平局的数据：同一 (P, I, C) 下 explanation 与 non-monetary 各两行
    rows = []
    for _ in range(2):
        rows.append((EXP, "P1", "I1", "C1"))
        rows.append((NONMON, "P1", "I1", "C1"))
    for _ in range(3):
        rows.append((MON, "P2", "I2", "C2"))
    rows.append((EXP, "P2", "I2", "C2"))
    df = pd.DataFrame(rows, columns=[TARGET, "Product", "Issue", "Company"])
    for col in [TARGET, "Product", "Issue", "Company"]:
        df[col] = pd.Categorical(df[col])

    keys = ("Product", "Issue", "Company")
    direct = BT.build_lookup(df, keys)
    prepped = BT.build_lookup(MF._lookup_input(df, keys), keys)
    prepped_again = BT.build_lookup(MF._lookup_input(df, keys), keys)

    pd.testing.assert_series_equal(direct, prepped)
    pd.testing.assert_series_equal(prepped, prepped_again)
    # 平局规则：explanation 与 non-monetary 都是 2 行 → 取字母序在前的 explanation
    assert prepped.loc[("P1", "I1", "C1")] == EXP
    # 非平局：MON 3 票胜出
    assert prepped.loc[("P2", "I2", "C2")] == MON


def test_20_balanced_weights_match_sklearn_formula():
    """sample weight 与 class_weight='balanced' 的公式一致（两个模型口径相同）。"""
    y = np.array([0] * 60 + [1] * 30 + [2] * 10, dtype=np.int8)
    w = MF.balanced_weights(y)

    counts = np.bincount(y, minlength=3)
    for c in range(3):
        expected = len(y) / (3 * counts[c])
        assert np.allclose(w[y == c], expected)


def test_21_balanced_weights_rejects_missing_class():
    with pytest.raises(ValueError, match="没有样本"):
        MF.balanced_weights(np.array([0, 0, 1, 1], dtype=np.int8), n_classes=3)


# --------------------------------------------------------------------------- #
# 5. 结果记录与 JSON 结构（作业要求项）
# --------------------------------------------------------------------------- #

def test_22_final_record_has_all_required_fields():
    """结果记录必须包含 REQUIRED_RESULT_FIELDS 的每个键（schema 契约）。"""
    y_true = np.array([0, 1, 2, 0])
    y_pred = np.array([0, 0, 2, 0])
    metrics = MF.metrics_from_codes(y_true, y_pred, n_boot=50)
    baselines = {"majority": {"macro_f1": 0.25}, "lookup_pic": {"macro_f1": 0.48}}

    rec = MF._final_record(
        "k", "名字", "线性", metrics, train_seconds=1.0, predict_seconds=0.1,
        probe=None, fit_rows=100, hyperparameters={"C": 1.0}, notes="n",
        baselines=baselines,
    )

    for field in MF.REQUIRED_RESULT_FIELDS:
        assert field in rec, f"结果记录缺少字段 {field}"
    assert rec["status"] == "OK"
    assert rec["delta_vs_majority"] == pytest.approx(rec["macro_f1"] - 0.25, abs=1e-6)
    assert rec["delta_vs_lookup_pic"] == pytest.approx(rec["macro_f1"] - 0.48, abs=1e-6)


def test_23_tuning_record_has_required_fields():
    """调参轨迹的每个网格点也必须字段齐全。"""
    metrics = MF.metrics_from_codes(np.array([0, 1, 2]), np.array([0, 1, 1]), n_boot=0)
    rec = MF._tuning_record({"C": 0.1}, metrics, 1.0, 0.2, None)

    for field in MF.REQUIRED_TUNING_FIELDS:
        assert field in rec, f"调参记录缺少字段 {field}"
    assert rec["params"] == {"C": 0.1}


def test_24_result_record_is_json_serializable():
    """结果必须能被 json 原样写盘（没有 numpy 标量混进去）。"""
    metrics = MF.metrics_from_codes(np.array([0, 1, 2]), np.array([0, 0, 2]), n_boot=50)
    rec = MF._final_record(
        "k", "n", "查表", metrics, train_seconds=0.5, predict_seconds=0.05,
        probe=None, fit_rows=3, hyperparameters={}, notes="x",
        baselines={"majority": {"macro_f1": 0.2}, "lookup_pic": {"macro_f1": 0.3}},
    )
    text = json.dumps({"results": [rec]}, ensure_ascii=False)
    assert json.loads(text)["results"][0]["macro_f1"] == rec["macro_f1"]


MODEL_KEYS = ["lookup_pic", "logistic_regression", "lightgbm", "naive_bayes"]


@pytest.mark.skipif(not RESULTS_JSON.exists(),
                    reason="data/model_comparison.json 尚未生成（先跑 python src/model_full.py）")
def test_25_model_comparison_json_is_complete():
    """真实产物：协议 + 调参轨迹 + 4 个模型最终指标 + 引用的基线，字段一个不少。"""
    payload = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # --- meta：协议、种子、时间戳、环境、内存 ---
    meta = payload["meta"]
    assert meta["generated_at"]
    assert meta["seed"] == MF.SEED
    assert meta["test_used"] is True
    assert meta["test_read_count"] == 1, "测试集只允许读一次"
    assert meta["peak_rss_mb"] is not None
    # 工程约束也是验收项：内存峰值 ≤ 预算、总时长 < 60 分钟
    assert meta["peak_rss_mb"] <= meta["memory_budget_gb"] * 1024, (
        f"内存峰值 {meta['peak_rss_mb']} MB 超出预算 {meta['memory_budget_gb']} GB")
    assert meta["elapsed_seconds"] < 3600, f"总时长 {meta['elapsed_seconds']}s 超过 60 分钟"
    assert meta["environment"]["python"]
    protocol = meta["protocol"]
    assert protocol["selection_rule"]
    assert protocol["tuning_split"]["sub_train_end"] == "2022-12-31"
    assert protocol["evaluation"]["bootstrap"]["n_boot"] == 1000
    assert protocol["evaluation"]["bootstrap"]["seed"] == 42

    # --- 调参轨迹：3 个模型、每点字段齐全、最优成绩不劣于任何点 ---
    tuning = payload["tuning"]
    for key, n_points in (("logistic_regression", 3), ("lightgbm", 4), ("naive_bayes", 2)):
        t = tuning[key]
        assert len(t["grid"]) == n_points, f"{key} 网格点数不符：{len(t['grid'])}"
        for rec in t["grid"]:
            for field in MF.REQUIRED_TUNING_FIELDS:
                assert field in rec, f"{key} 调参记录缺少字段 {field}"
        assert t["best"]["macro_f1"] == max(r["macro_f1"] for r in t["grid"])
        assert t["selected_params"] == t["best"]["params"]

    # --- 结果：4 个模型、顺序固定、字段齐全、CI 关系自洽 ---
    results = payload["results"]
    assert [r["key"] for r in results] == MODEL_KEYS
    n_test = payload["data"]["n_test"]
    assert n_test == MF.N_TEST_ROWS_REFERENCE

    for rec in results:
        for field in MF.REQUIRED_RESULT_FIELDS:
            assert field in rec, f"{rec.get('key')} 缺少字段 {field}"
        if rec["status"] != "OK":
            continue
        assert rec["fit_rows"] > 0, f"{rec['key']} 未记录拟合行数"
        assert rec["ci_lo"] <= rec["macro_f1"] <= rec["ci_hi"], f"{rec['key']} 的 CI 未包住点估计"
        assert 0.0 <= rec["macro_f1"] <= 1.0
        for key in ("f1_explanation", "f1_non_monetary", "f1_monetary"):
            assert 0.0 <= rec[key] <= 1.0, f"{rec['key']}.{key} 越界：{rec[key]}"
        assert len(rec["per_class"]) == 3
        assert np.asarray(rec["confusion_matrix"]).sum() == n_test
        assert rec["train_seconds"] >= 0 and rec["predict_seconds"] >= 0
        # 三个类别的 support 之和 = 测试集行数
        assert sum(v["support"] for v in rec["per_class"].values()) == n_test

    # --- 引用基线：数字与阶段二一致、注明来源 ---
    ref = payload["referenced_baselines"]
    assert ref["majority"]["macro_f1"] == pytest.approx(0.249632, abs=1e-6)
    assert ref["lookup_pi"]["macro_f1"] == pytest.approx(0.336056, abs=1e-6)
    assert "baseline_temporal_stats.json" in ref["majority"]["source"]
    assert ref["lookup_pic"]["macro_f1"] is not None

    # --- 决策日志建议条目 ---
    entries = payload["decision_log_suggestions"]
    assert set(entries) == {"22", "23"}
    assert entries["22"]["text"] and entries["23"]["text"]
