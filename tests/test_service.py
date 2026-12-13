#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/service.py 的自动化测试（阶段四 T4：在线服务层）。

本文件要钉住的是四类东西：

  1. **正常路径的形状**——概率行和为 1（容差 1e-6）、列序 = 卡片 ``classes``、
     预测类别在 ``classes`` 内、未见公司只打标记不影响预测；
  2. **校验边界**——缺字段 / 非字符串 / 空串 / 超长 → ``"rejected"`` 且错误码与字段名
     正确；State 的两条边界（形态非法 = 拒绝，形态合法但未出现 = 打标记）各自覆盖；
  3. **三档语义**——低置信度 → ``"warning"`` + "建议人工复核"；monetary 预测必然携带
     precision≈0.18 的定量披露；sklearn 版本错配 → 拒绝启动；
  4. **批量-在线一致性**——两条独立证据：
     a) 已清洗 parquet 抽 1,000 行（种子 42）逐行过 ``preprocess``，与 parquet 原值逐字段
        相等（验证幂等性）；
     b) 从原始 ``data/sample.csv`` 取真实行、并注入旧产品名，走 ``clean_data`` 批量路径
        与 ``preprocess`` 单条路径，逐字段比对（这才是"原始输入 → 两条路径一致"的严格版）。

纪律：不读 ``data/test.parquet``；不重训；τ 在本文件里不调（T7 已标定为 0.55，本文件只核对
"常量 == ``data/tau_calibration.json`` 的推荐值"）；总耗时 < 60 s。

运行::

    pytest tests/test_service.py -v
    pytest -q                     # 全量
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cleaning as C  # noqa: E402
import service as S  # noqa: E402

MODELS = ROOT / "models"
REAL_BUNDLE = MODELS / "nb_v1.joblib"
REAL_CARD = MODELS / "nb_v1.model_card.json"
TRAIN_PARQUET = ROOT / "data" / "train.parquet"
SAMPLE_CSV = ROOT / "data" / "sample.csv"

CLASSES = list(C.TARGET_CLASSES)
EXP, NONMON, MON = CLASSES

# 真实输入（全部取自训练期类别表，因此不该出现 unseen 标记）：0.614 的最高概率，落在 ok 档。
OK_RECORD = {
    "Product": "Credit reporting or other personal consumer reports",
    "Issue": "Incorrect information on your report",
    "Company": "EQUIFAX, INC.",
    "State": "GA",
    "Submitted via": "Web",
}

# 训练集里挑出来的真实低置信度行（最高类概率 0.442 < τ）：同一组特征在数据里三个标签都出现过，
# 正是阶段三"explanation↔non-monetary 边界模糊"的现场样本。
LOW_CONF_RECORD = {
    "Product": "Credit card",
    "Issue": "Getting a credit card",
    "Company": "Bread Financial Holdings, Inc.",
    "State": "PA",
    "Submitted via": "Web",
}

# 训练集里模型判 monetary 且高度自信的真实行（最高类概率 1.0）。
MONETARY_RECORD = {
    "Product": "Credit card",
    "Issue": "Problem with a purchase shown on your statement",
    "Company": "Financial Solutions Group, LLC",
    "State": "HI",
    "Submitted via": "Web",
}


def record(**overrides) -> dict:
    """以 OK_RECORD 为底，按字段覆盖。"""
    out = dict(OK_RECORD)
    out.update(overrides)
    return out


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="session")
def svc() -> S.PredictionService:
    """真实产物只在仓库里存在时才构造（缺失时跳过，保证新克隆不因二进制缺失而红）。"""
    if not (REAL_BUNDLE.exists() and REAL_CARD.exists()):
        pytest.skip("models/nb_v1.joblib / .model_card.json 不存在（未导出产物）")
    return S.PredictionService("nb_v1", models_dir=MODELS)


@pytest.fixture(scope="session")
def cleaned_sample() -> pd.DataFrame:
    """data/train.parquet 第一个 row group 的 1,000 行（种子 42）。只读 5 个特征列。"""
    if not TRAIN_PARQUET.exists():
        pytest.skip("data/train.parquet 不存在")
    import pyarrow.parquet as pq

    frame = pq.ParquetFile(TRAIN_PARQUET).read_row_group(
        0, columns=list(C.FEATURES)).to_pandas()
    return frame.sample(n=1000, random_state=42)


# --------------------------------------------------------------------------- #
# 1. 正常路径
# --------------------------------------------------------------------------- #

def test_normal_prediction_shape_and_probabilities(svc):
    out = svc.predict(OK_RECORD)

    assert out["status"] == S.STATUS_OK
    assert out["model_version"] == "nb_v1"
    assert out["prediction"] in CLASSES
    assert out["classes"] == CLASSES
    # 列序 = 卡片 classes 顺序（dict 保序）
    assert list(out["probabilities"].keys()) == CLASSES
    probs = np.array(list(out["probabilities"].values()), dtype=float)
    assert probs.shape == (3,)
    assert np.all(probs >= 0) and np.all(probs <= 1)
    assert abs(probs.sum() - 1.0) <= 1e-6
    assert CLASSES[int(probs.argmax())] == out["prediction"]
    # 置信度说明与三档
    assert out["confidence"]["tau"] == S.LOW_CONFIDENCE_TAU
    assert out["confidence"]["tier"] == "high"
    assert out["confidence"]["max_probability"] == pytest.approx(float(probs.max()))
    assert out["errors"] == [] and out["warnings"] == []
    assert out["needs_review"] is False
    # 全部取值都在训练期类别表里
    assert out["unseen_fields"] == []
    assert out["unseen_company"] is False
    assert out["imputed_fields"] == []


def test_prediction_is_deterministic(svc):
    a, b = svc.predict(OK_RECORD), svc.predict(dict(OK_RECORD))
    assert a["probabilities"] == b["probabilities"]
    assert a["prediction"] == b["prediction"]


def test_unseen_company_is_flagged_not_rejected(svc):
    """未见公司的语义：**不拒绝**，仍然给答案，只打标记（决策草稿 T4-①/②）。

    T7 把 τ 从 0.5 提到 0.55 后，这条用例的状态从 `ok` 变成了 `warning`：
    Company 整列 one-hot 变成全 0 行后，概率回落到先验附近（max_p 从 0.614 掉到 0.522），
    跌破 τ。**语义没变**（不是拒绝、不是没有预测），变的是置信度档——这恰好说明
    "没见过这家公司"和"模型不确定"在真实输入上会同时出现；`status` 仍只由 max_p 决定，
    未见标记仍走 `unseen_value` / `warnings`，两条轴没有被合并。
    """
    out = svc.predict(record(Company="__UNSEEN_COMPANY_XYZ__"))
    assert out["status"] != S.STATUS_REJECTED
    assert out["errors"] == []
    assert out["prediction"] in CLASSES
    assert out["unseen_company"] is True
    assert out["unseen_value"]["Company"] is True
    assert out["unseen_fields"] == ["Company"]
    assert abs(sum(out["probabilities"].values()) - 1.0) <= 1e-6
    assert any("Company" in w for w in out["warnings"])
    # 全 0 的 Company 行把概率压到 τ 之下：这是 T7 之后可复现的行为，不是偶然。
    assert out["confidence"]["max_probability"] < S.LOW_CONFIDENCE_TAU
    assert out["status"] == S.STATUS_WARNING
    assert out["confidence"]["tier"] == "low"


def test_seen_company_stays_ok_after_tau_bump(svc):
    """对照组：同样的输入、只把 Company 换成训练期见过的，就回到 ok 档。"""
    out = svc.predict(OK_RECORD)
    assert out["status"] == S.STATUS_OK
    assert out["confidence"]["max_probability"] >= S.LOW_CONFIDENCE_TAU


def test_unseen_product_is_flagged(svc):
    out = svc.predict(record(Product="Cryptocurrency wallet"))
    assert out["status"] == S.STATUS_OK
    assert out["unseen_value"]["Product"] is True
    assert out["unseen_company"] is False


# --------------------------------------------------------------------------- #
# 2. State 的两条边界：形态非法 = 拒绝；形态合法但未出现 = 打标记
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value", ["ZZ", "California", " Puerto Rico ", "us"])
def test_state_wellformed_but_unseen_is_marked(svc, value):
    """格式合法但训练期没有的州取值：不是错误，只是没有信号。"""
    out = svc.predict(record(State=value))
    assert out["status"] == S.STATUS_OK
    assert out["unseen_value"]["State"] is True
    assert out["prediction"] in CLASSES
    assert abs(sum(out["probabilities"].values()) - 1.0) <= 1e-6


@pytest.mark.parametrize("value", ["12345", "94103", "CA123", "!!@##", "北京", "Ã©Ã©"])
def test_state_bad_format_is_rejected(svc, value):
    """纯数字 / 带数字 / 符号汤 / 非 ASCII（含中文与 mojibake）：形态非法，直接拒绝。"""
    out = svc.predict(record(State=value))
    assert out["status"] == S.STATUS_REJECTED
    assert out["prediction"] is None and out["probabilities"] is None
    codes = {(e["code"], e["field"]) for e in out["errors"]}
    assert (S.ERROR_INVALID_FORMAT, "State") in codes
    assert len(out["errors"]) == 1  # 只报了这一个问题，没有连带误报


def test_state_absent_value_is_imputed_but_key_absent_is_rejected(svc):
    """值为 None → 按清洗契约填 "Unknown"；键缺失 → 缺字段错误。两种"没有"要分开。"""
    imputed = svc.predict(record(State=None, **{"Submitted via": None}))
    assert imputed["status"] == S.STATUS_OK
    assert imputed["imputed_fields"] == ["State", "Submitted via"]
    # 被服务补成 "Unknown" 的字段不算"未见取值"
    assert imputed["unseen_value"]["State"] is False
    assert imputed["unseen_value"]["Submitted via"] is False
    assert imputed["warnings"] == []

    missing = record()
    missing.pop("State")
    out = svc.predict(missing)
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_MISSING_FIELD
    assert out["errors"][0]["field"] == "State"


def test_preprocess_fills_unknown_and_normalizes_product(svc):
    """preprocess 的规则来源：State 填 Unknown、旧产品名归并成现行名。"""
    frame = svc.preprocess({"Product": "Credit reporting",
                            "Issue": "Incorrect information on your report",
                            "Company": "EQUIFAX, INC.", "State": "  ",
                            "Submitted via": None})
    assert list(frame.columns) == list(C.FEATURES)
    assert frame.shape == (1, 5)
    assert frame.at[0, "Product"] == "Credit reporting or other personal consumer reports"
    assert frame.at[0, "State"] == "Unknown"
    assert frame.at[0, "Submitted via"] == "Unknown"
    assert frame.at[0, "Issue"] == "Incorrect information on your report"


# --------------------------------------------------------------------------- #
# 3. 输入校验：缺字段 / 非字符串 / 空串 / 超长
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("field", list(C.FEATURES))
def test_missing_field_reports_field_name(svc, field):
    broken = record()
    broken.pop(field)
    out = svc.predict(broken)
    assert out["status"] == S.STATUS_REJECTED
    assert [(e["code"], e["field"]) for e in out["errors"]] == [
        (S.ERROR_MISSING_FIELD, field)]


@pytest.mark.parametrize("bad", [42, 3.5, ["Credit card"], {"a": 1}, True, b"Credit card"])
def test_non_string_value_is_rejected(svc, bad):
    out = svc.predict(record(Product=bad))
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_INVALID_TYPE
    assert out["errors"][0]["field"] == "Product"


def test_empty_string_is_rejected(svc):
    for field in C.FEATURES:
        out = svc.predict(record(**{field: "   "}))
        assert out["status"] == S.STATUS_REJECTED, field
        assert out["errors"][0]["code"] == S.ERROR_EMPTY_STRING
        assert out["errors"][0]["field"] == field


def test_too_long_value_is_rejected_at_threshold(svc):
    at_limit = "x" * S.FIELD_MAX_LEN
    over = "x" * (S.FIELD_MAX_LEN + 1)

    # 恰好等于上限不拒（边界是"大于"，不是"大于等于"）
    assert svc.predict(record(Product=at_limit))["status"] == S.STATUS_OK
    # 超一个字符就拒
    out = svc.predict(record(Product=over))
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_TOO_LONG
    assert out["errors"][0]["field"] == "Product"


def test_product_nan_is_rejected_but_issue_nan_is_passed_through(svc):
    """Product 缺失无法由服务补出（清洗契约要求上游非空）；Issue 缺失按透传处理。"""
    out = svc.predict(record(Product=None))
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_MISSING_VALUE
    assert out["errors"][0]["field"] == "Product"

    passed = svc.predict(record(Issue=float("nan")))
    assert passed["status"] == S.STATUS_OK
    assert passed["imputed_fields"] == []


@pytest.mark.parametrize("bad", [None, [], "a string", 42, ("x",)])
def test_non_mapping_record_is_rejected(svc, bad):
    out = svc.predict(bad)
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_INVALID_RECORD


def test_predict_never_raises_on_hostile_input(svc):
    """任何输入都不允许抛未捕获异常——这是服务层对调用方的承诺。"""
    hostile = [
        record(Company=[]), record(Issue=10 ** 9),
        record(State=";" * 500), record(**{"Submitted via": {"nested": "dict"}}),
        {"Product": "Credit card"}, {}, {"Product": None, "Issue": None,
                                         "Company": None, "State": None,
                                         "Submitted via": None},
    ]
    for item in hostile:
        out = svc.predict(item)
        assert isinstance(out, dict)
        assert out["status"] in (S.STATUS_OK, S.STATUS_WARNING, S.STATUS_REJECTED)


def test_result_keys_are_uniform_across_statuses(svc, monkeypatch):
    ok = svc.predict(OK_RECORD)
    rejected = svc.predict({})
    monkeypatch.setattr(svc, "_predict_proba",
                        lambda frame: np.array([[0.4, 0.35, 0.25]]))
    warning = svc.predict(OK_RECORD)
    assert ok["status"] == S.STATUS_OK and warning["status"] == S.STATUS_WARNING
    assert set(ok) == set(warning) == set(rejected)


# --------------------------------------------------------------------------- #
# 4. 三档：低置信度与 monetary 披露
# --------------------------------------------------------------------------- #

def test_low_confidence_tier_uses_tau(svc, monkeypatch):
    """τ 已由 T7 标定（0.5 → 0.55）；本测试核对"常量与标定产物一致"以及"分档线就是它"。

    这里刻意**不写死 0.55**：数字的唯一事实源是 ``data/tau_calibration.json``，常量只是它的
    镜像。谁改了常量却没重跑标定（或反过来），这条会红——比"断言等于某个字面值"更能防漂移。
    """
    calibration = json.loads(
        (ROOT / "data" / "tau_calibration.json").read_text(encoding="utf-8"))
    tau = S.LOW_CONFIDENCE_TAU
    assert tau == calibration["recommendation"]["tau"]
    assert 0.0 < tau < 1.0

    # 概率按 τ 现算，这样 τ 以后再变，这条测的是"分档逻辑"而不是"某个数字"。
    below = tau - 0.10
    monkeypatch.setattr(
        svc, "_predict_proba",
        lambda frame: np.array([[below, (1 - below) * 0.6, (1 - below) * 0.4]]))
    out = svc.predict(OK_RECORD)

    assert out["status"] == S.STATUS_WARNING
    assert out["confidence"]["tier"] == "low"
    assert out["confidence"]["tau"] == tau
    assert out["confidence"]["max_probability"] == pytest.approx(below)
    assert out["needs_review"] is True
    assert any("建议人工复核" in w for w in out["warnings"])
    assert out["prediction"] == EXP  # 仍然给答案，只是标注不确定


def test_real_low_confidence_record_triggers_warning(svc):
    """真实数据里的一行（不是构造的）：最高类概率 0.442 < τ，必须进 warning 档。"""
    out = svc.predict(LOW_CONF_RECORD)
    assert out["confidence"]["max_probability"] < S.LOW_CONFIDENCE_TAU
    assert out["status"] == S.STATUS_WARNING
    assert any("建议人工复核" in w for w in out["warnings"])


def test_monetary_prediction_forces_precision_disclosure(svc, monkeypatch):
    monkeypatch.setattr(svc, "_predict_proba",
                        lambda frame: np.array([[0.05, 0.10, 0.85]]))
    out = svc.predict(OK_RECORD)

    assert out["prediction"] == MON
    assert S.MONETARY_PRECISION_DISCLOSURE in out["warnings"]
    assert "precision≈0.18" in S.MONETARY_PRECISION_DISCLOSURE
    assert out["needs_review"] is True
    # 披露不改三档语义：置信度足够时 status 仍是 ok
    assert out["status"] == S.STATUS_OK


def test_real_monetary_record_carries_disclosure(svc):
    out = svc.predict(MONETARY_RECORD)
    assert out["prediction"] == MON
    assert S.MONETARY_PRECISION_DISCLOSURE in out["warnings"]
    assert out["needs_review"] is True
    assert out["confidence"]["max_probability"] >= S.LOW_CONFIDENCE_TAU


# --------------------------------------------------------------------------- #
# 5. 启动期校验
# --------------------------------------------------------------------------- #

def test_sklearn_version_mismatch_refuses_startup(svc, monkeypatch):
    expected = json.loads(REAL_CARD.read_text(encoding="utf-8"))["environment"][
        "scikit_learn"]
    monkeypatch.setattr(S, "current_sklearn_version", lambda: "1.9.0")

    with pytest.raises(S.SklearnVersionMismatch) as excinfo:
        S.PredictionService("nb_v1", models_dir=MODELS)

    message = str(excinfo.value)
    assert expected in message and "1.9.0" in message   # 两个版本号都在
    assert isinstance(excinfo.value, S.ServiceStartupError)
    assert excinfo.value.expected == expected
    assert excinfo.value.actual == "1.9.0"


def test_bundle_format_mismatch_refuses_startup(tmp_path):
    import joblib

    bundle = {"format": "cfpb-nb-bundle/2", "version": "nb_bad",
              "features": list(C.FEATURES), "classes": CLASSES,
              "encoder": None, "model": None}
    joblib.dump(bundle, tmp_path / "nb_bad.joblib")
    (tmp_path / "nb_bad.model_card.json").write_text(json.dumps({
        "version": "nb_bad",
        "environment": {"scikit_learn": S.current_sklearn_version()},
    }), encoding="utf-8")

    with pytest.raises(S.BundleIntegrityError, match="格式"):
        S.PredictionService("nb_bad", models_dir=tmp_path)


def test_missing_artifact_refuses_startup(tmp_path):
    with pytest.raises(S.ServiceStartupError, match="找不到"):
        S.PredictionService("nb_v1", models_dir=tmp_path)


def test_service_does_not_import_clean_data_or_model_full():
    """架构约束：服务层只借 cleaning 的常量/函数，不许把 clean_data 或 model_full 拉进来。"""
    assert not hasattr(S, "clean_data")

    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import service;"
        "print('model_full' in sys.modules, 'clean_data' in dir(service))" % SRC
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True)
    assert out.stdout.split() == ["False", "False"], out.stdout


# --------------------------------------------------------------------------- #
# 6. 批量-在线一致性
# --------------------------------------------------------------------------- #

def test_preprocess_is_idempotent_on_cleaned_parquet(svc, cleaned_sample):
    """已清洗输入（train.parquet）过单条 preprocess 必须逐字段不变。"""
    mismatches = []
    for _, row in cleaned_sample.iterrows():
        raw = {field: row[field] for field in C.FEATURES}
        frame = svc.preprocess(raw)
        for field in C.FEATURES:
            got, want = frame.at[0, field], row[field]
            if got != want:
                mismatches.append((field, want, got))
    assert mismatches == [], f"前 5 处不一致：{mismatches[:5]}"


def test_preprocess_matches_batch_cleaning_on_raw_rows(svc, capsys):
    """原始输入 → 两条路径逐字段一致（严格版）。

    数据：``data/sample.csv`` 前 4,000 行里目标值属于三主类的真实行；再注入 3 行旧产品名
    （sample.csv 是 2024+ 数据，本身已用现行名称，注入才能让 Product 归并规则在两条路径上
    都被执行到）。批量侧调 ``cleaning.clean_data(dedupe=False)``（保留原始索引，便于对齐），
    在线侧对同一原始行调 ``service.preprocess``。
    """
    if not SAMPLE_CSV.exists():
        pytest.skip("data/sample.csv 不存在")

    usecols = list(C.FEATURES) + [C.TARGET, "Complaint ID"]
    raw = pd.read_csv(SAMPLE_CSV, usecols=usecols, nrows=4000, dtype=str)
    raw = raw[raw[C.TARGET].isin(CLASSES)].copy()

    injected = pd.DataFrame([
        {"Complaint ID": "900000001", "Product": "Credit reporting",
         "Issue": "Incorrect information on your report", "Company": "EQUIFAX, INC.",
         "State": "TX", "Submitted via": "Web", C.TARGET: EXP},
        {"Complaint ID": "900000002", "Product": "Money transfers",
         "Issue": "Other transaction problem", "Company": "VENMO",
         "State": "  ", "Submitted via": "Web", C.TARGET: NONMON},
        {"Complaint ID": "900000003", "Product": "Bank account or service",
         "Issue": "Managing an account", "Company": "WELLS FARGO & COMPANY",
         "State": "CA", "Submitted via": "Phone", C.TARGET: EXP},
    ])
    raw = pd.concat([raw, injected], ignore_index=True)

    batch, mapping = C.clean_data(raw, dedupe=False, label="raw")
    capsys.readouterr()  # 批量的统计日志不该混进测试输出

    # 证据一：这条测试确实执行到了 Product 归并规则（否则"一致"是空转）
    assert len(mapping) == 3 and batch["Product"].ne("Credit reporting").all()
    assert (raw.loc[batch.index, "Product"] != batch["Product"]).sum() == 3

    mismatches = []
    for idx in batch.index:
        original = {field: raw.at[idx, field] for field in C.FEATURES}
        frame = svc.preprocess(original)
        cleaned = batch.loc[idx]
        for field in C.FEATURES:
            got, want = frame.at[0, field], cleaned[field]
            same = (got == want) or (pd.isna(got) and pd.isna(want))
            if not same:
                mismatches.append((idx, field, want, got))
    assert mismatches == [], f"前 5 处不一致：{mismatches[:5]}"
    assert len(batch) > 3000  # 不是空跑


def test_service_predict_on_cleaned_rows_matches_batch_encoding(svc, cleaned_sample):
    """抽样 20 行跑完整 predict：概率行和为 1，且与直接调 encoder+model 的结果逐位相同。"""
    rows = cleaned_sample.head(20)
    frames = pd.concat([svc.preprocess({f: r[f] for f in C.FEATURES})
                        for _, r in rows.iterrows()], ignore_index=True)
    direct = svc.bundle["model"].predict_proba(svc.bundle["encoder"].transform(frames))

    for i, (_, row) in enumerate(rows.iterrows()):
        out = svc.predict({f: row[f] for f in C.FEATURES})
        assert out["status"] in (S.STATUS_OK, S.STATUS_WARNING)
        got = np.array([out["probabilities"][c] for c in CLASSES])
        assert np.allclose(got, direct[i], atol=1e-12)
