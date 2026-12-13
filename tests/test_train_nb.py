#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/train_nb.py 的自动化测试（阶段四 T3：模型训练与持久化）。

作业要求钉住的四件事 + 两条回归保护：

  1. **产物存在且可加载**——``nb_v1.joblib`` 是一个自描述的 dict，``load_bundle`` 能
     校验通过；``models/`` 缺失时该组用例跳过（新克隆不因二进制产物缺失而红），
     同一批断言在小样本产物上**无条件**再跑一遍。
  2. **预测概率行和为 1**（容差 1e-6），且形状是 ``(n, 3)``、列序等于
     ``bundle['classes']``。
  3. **未见公司取值不报错**，且确实走"全 0 编码"路径（``Company`` 那一段列的非零元
     为 0），概率仍是三分类。
  4. **卡片必填字段齐全**，且卡片记录的行数与实际 parquet 的行数一致——分别对
     ``data/train.parquet``（元数据读取，不载入 445 万行）和小样本 parquet 各验一次。

两条回归保护：

  5. **确定性**：同一份小样本连训两次，预测概率逐位相同、卡片除
     ``trained_at`` / ``measurements`` 外逐键相同（阶段四可复现性验收的最小版）；
  6. **内存门禁真的会拦**：把预算 monkeypatch 成极小值后 ``main`` 必须返回非零码且
     **不写卡片**（审计 §7 风险 8 说的"只有打印没有门禁"）。

另外用子进程验一条架构约束：``import train_nb`` 不得顺带 import ``model_full``
（"加载方不需要 model_full"这条要求的机械检查）。

全部用合成数据 + 小样本 parquet：不读测试集、不做全量训练，总耗时 < 60 s。

运行::

    pytest tests/test_train_nb.py -v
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

import train_nb as T  # noqa: E402

CLASSES = list(T.TARGET_CLASSES)
EXP, NONMON, MON = CLASSES

MODELS_DIR = ROOT / "models"
REAL_BUNDLE = MODELS_DIR / "nb_v1.joblib"
REAL_CARD = MODELS_DIR / "nb_v1.model_card.json"
TRAIN_PARQUET = ROOT / "data" / "train.parquet"
COMPARISON_JSON = ROOT / "data" / "model_comparison.json"

REQUIRED_CARD_KEYS = (
    "version", "model", "trained_at", "artifact", "environment", "training",
    "encoder", "labels", "validation_metrics", "seed", "measurements",
)


# --------------------------------------------------------------------------- #
# 合成数据与小样本产物
# --------------------------------------------------------------------------- #

def synthetic_frame(n: int = 400, seed: int = 42) -> pd.DataFrame:
    """造一份"形状与真数据同构"的小表：7 列、category dtype、三分类目标。"""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Complaint ID": np.arange(1, n + 1, dtype="int64"),
        "Date received": pd.to_datetime("2021-01-01")
                         + pd.to_timedelta(rng.integers(0, 1000, n), unit="D"),
        "Product": pd.Categorical(rng.choice(
            ["Credit card", "Checking or savings account", "Mortgage"], n)),
        "Issue": pd.Categorical(rng.choice(
            ["Billing dispute", "Incorrect information", "Managing an account"], n)),
        "Company": pd.Categorical(rng.choice(
            [f"COMPANY_{i}" for i in range(10)], n)),
        "State": pd.Categorical(rng.choice(["CA", "TX", "NY", "Unknown"], n)),
        "Submitted via": pd.Categorical(rng.choice(["Web", "Phone", "Referral"], n)),
        T.TARGET: pd.Categorical(rng.choice(CLASSES, n), categories=CLASSES),
    })


@pytest.fixture(scope="session")
def tiny(tmp_path_factory) -> dict:
    """写一份小样本 parquet，跑一次 CLI（默认参数以外的全流程），返回路径与产物。"""
    work = tmp_path_factory.mktemp("train_nb")
    parquet = work / "train_tiny.parquet"
    synthetic_frame().to_parquet(parquet, index=False)
    out_dir = work / "out"
    rc = T.main(["--train", str(parquet), "--out-dir", str(out_dir),
                 "--version", "nb_tiny"])
    assert rc == 0, f"小样本训练应以 0 退出，实际 {rc}"
    return {
        "dir": work,
        "parquet": parquet,
        "out": out_dir,
        "bundle_path": out_dir / "nb_tiny.joblib",
        "card_path": out_dir / "nb_tiny.model_card.json",
    }


def company_columns(bundle: dict) -> slice:
    """``Company`` 在 7,030 列里对应的列区间（按 categories_ 的拼接顺序算）。"""
    start = 0
    for col, cats in zip(bundle["features"], bundle["encoder"].categories_):
        if col == "Company":
            return slice(start, start + len(cats))
        start += len(cats)
    raise AssertionError("features 里没有 Company")


def one_row(bundle: dict, **overrides) -> dict:
    """用每个特征的第一个合法取值造一行，再按 overrides 覆盖。"""
    row = {c: cats[0] for c, cats in zip(bundle["features"], bundle["encoder"].categories_)}
    row.update(overrides)
    return row


# --------------------------------------------------------------------------- #
# 1. 产物存在且可加载
# --------------------------------------------------------------------------- #

def test_bundle_written_and_loadable(tiny):
    assert tiny["bundle_path"].exists() and tiny["bundle_path"].stat().st_size > 0

    bundle = T.load_bundle(tiny["bundle_path"])
    assert bundle["format"] == T.BUNDLE_FORMAT
    assert bundle["features"] == list(T.FEATURES)
    assert bundle["classes"] == CLASSES
    assert bundle["version"] == "nb_tiny"
    # 整体序列化：编码器、模型、双向类别映射必须同时在
    assert bundle["encoder"] is not None and bundle["model"] is not None
    assert bundle["label_to_code"] == {name: i for i, name in enumerate(CLASSES)}
    assert bundle["code_to_label"] == {i: name for i, name in enumerate(CLASSES)}
    assert bundle["model"].classes_.tolist() == [0, 1, 2]
    assert bundle["n_features_one_hot"] == sum(bundle["feature_cardinalities"].values())


def test_bundle_rejects_foreign_payload(tmp_path):
    """不是 dict / 格式号不对的产物要被拒，而不是"看起来能加载"。"""
    import joblib

    bad = tmp_path / "bad.joblib"
    joblib.dump({"format": "something-else/9", "features": [], "classes": [],
                 "encoder": None, "model": None}, bad)
    with pytest.raises(ValueError, match="格式"):
        T.load_bundle(bad)

    joblib.dump([1, 2, 3], tmp_path / "list.joblib")
    with pytest.raises(TypeError):
        T.load_bundle(tmp_path / "list.joblib")


def test_real_artifact_loadable():
    """真实产物存在时必须可加载（缺失时跳过，保证新克隆可跑）。"""
    if not REAL_BUNDLE.exists():
        pytest.skip("models/nb_v1.joblib 不存在（未导出产物）")
    bundle = T.load_bundle(REAL_BUNDLE)
    assert bundle["version"] == "nb_v1"
    assert bundle["alpha"] == pytest.approx(0.1)
    assert bundle["n_features_one_hot"] == 7030
    assert bundle["feature_cardinalities"]["Company"] == 6767


# --------------------------------------------------------------------------- #
# 2. 概率行和为 1
# --------------------------------------------------------------------------- #

def test_probabilities_sum_to_one(tiny):
    bundle = T.load_bundle(tiny["bundle_path"])
    rows = [one_row(bundle)]
    rows += [one_row(bundle, Company=v) for v in bundle["encoder"].categories_[2][:5]]
    rows += [one_row(bundle, Company="__UNSEEN_COMPANY__"), one_row(bundle, State="ZZ")]

    proba = T.predict_proba(bundle, rows)
    assert proba.shape == (len(rows), len(CLASSES))
    assert np.all(np.isfinite(proba)) and (proba >= 0).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    # 单条 dict 与 DataFrame 两条入口必须同结果
    single = T.predict_proba(bundle, rows[0])
    assert single.shape == (1, len(CLASSES))
    assert np.array_equal(single[0], proba[0])
    # 标签就是概率 argmax 按 classes 反查
    labels = T.predict_labels(bundle, rows)
    assert labels.tolist() == [CLASSES[i] for i in proba.argmax(axis=1)]


def test_predict_requires_all_features(tiny):
    bundle = T.load_bundle(tiny["bundle_path"])
    broken = one_row(bundle)
    broken.pop("Company")
    with pytest.raises(KeyError, match="Company"):
        T.predict_proba(bundle, broken)


# --------------------------------------------------------------------------- #
# 3. 未见公司 → 全 0 编码路径
# --------------------------------------------------------------------------- #

def test_unseen_company_ignored_path(tiny):
    bundle = T.load_bundle(tiny["bundle_path"])
    col = company_columns(bundle)
    seen = one_row(bundle, Company=bundle["encoder"].categories_[2][0])
    unseen = one_row(bundle, Company="COMPANY_NOT_IN_TRAINING_SET")

    x_seen = bundle["encoder"].transform(pd.DataFrame([seen])[bundle["features"]])
    x_unseen = bundle["encoder"].transform(pd.DataFrame([unseen])[bundle["features"]])
    assert x_seen[:, col].nnz == 1, "已见公司应当激活 Company 段的 1 列"
    assert x_unseen[:, col].nnz == 0, "未见公司应当让 Company 段全 0（handle_unknown=ignore）"
    # 其余特征一个不差地保留 → 两行编码只在 Company 段不同
    assert (x_seen[:, : col.start].nnz, x_seen[:, col.stop:].nnz) == \
           (x_unseen[:, : col.start].nnz, x_unseen[:, col.stop:].nnz)

    proba = T.predict_proba(bundle, unseen)
    assert proba.shape == (1, len(CLASSES))
    assert proba.sum() == pytest.approx(1.0, abs=1e-6)


def test_unseen_value_in_every_feature_is_not_fatal(tiny):
    bundle = T.load_bundle(tiny["bundle_path"])
    all_unseen = {c: f"__NEVER_SEEN_{c}__" for c in bundle["features"]}
    proba = T.predict_proba(bundle, all_unseen)
    assert proba.shape == (1, 3)
    assert np.allclose(proba.sum(), 1.0, atol=1e-6)


# --------------------------------------------------------------------------- #
# 4. 卡片
# --------------------------------------------------------------------------- #

def test_card_required_fields(tiny):
    card = json.loads(tiny["card_path"].read_text(encoding="utf-8"))
    for key in REQUIRED_CARD_KEYS:
        assert key in card, f"卡片缺字段 {key}"

    assert card["version"] == "nb_tiny"
    assert card["model"] == "MultinomialNB"
    assert card["training"]["alpha"] == pytest.approx(0.1)
    assert card["training"]["train_path"]
    assert isinstance(card["training"]["rows"], int)
    assert card["labels"]["classes"] == CLASSES
    assert card["encoder"]["n_features"] == sum(
        card["encoder"]["feature_cardinalities"].values())
    for lib in ("python", "scikit_learn", "joblib"):
        assert card["environment"][lib], f"environment.{lib} 为空"
    assert "无随机状态" in card["seed"]

    fp = card["training"]["fingerprint"]
    assert fp["algorithm"] == T.FINGERPRINT_ALGORITHM
    assert len(fp["sha256"]) == 64 and fp["n_rows"] == card["training"]["rows"]

    # 指标只记指针：不得出现 macro_f1 这类数值字段
    vm = card["validation_metrics"]
    assert vm["source"] == T.COMPARISON_JSON
    assert vm["pointers"]["macro_f1"].startswith("results[key=naive_bayes].")
    assert "macro_f1" not in vm and "f1_monetary" not in vm


def _resolve_pointer(doc, pointer: str):
    """解析 ``results[key=naive_bayes].macro_f1`` / ``tuning.naive_bayes`` 这类路径。"""
    node = doc
    for part in pointer.split("."):
        if "[" in part:
            name, _, cond = part.partition("[")
            key, _, value = cond.rstrip("]").partition("=")
            node = next(item for item in node[name] if str(item[key]) == value)
        else:
            node = node[part]
    return node


def test_card_pointers_resolve():
    """卡片里的指标指针必须能在阶段三产物里解析到——否则"只记引用"等于死链。"""
    if not COMPARISON_JSON.exists():
        pytest.skip("data/model_comparison.json 不存在")
    card_path = REAL_CARD if REAL_CARD.exists() else None
    if card_path is None:
        pytest.skip("models/nb_v1.model_card.json 不存在")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    doc = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    for name, pointer in card["validation_metrics"]["pointers"].items():
        value = _resolve_pointer(doc, pointer)
        assert value is not None, f"指针 {name} → {pointer} 解析为 None"
    macro = _resolve_pointer(doc, card["validation_metrics"]["pointers"]["macro_f1"])
    assert isinstance(macro, float) and 0.0 < macro < 1.0


def test_card_rows_match_small_parquet(tiny):
    card = json.loads(tiny["card_path"].read_text(encoding="utf-8"))
    import pyarrow.parquet as pq

    assert card["training"]["rows"] == pq.ParquetFile(tiny["parquet"]).metadata.num_rows


def test_card_rows_match_train_parquet():
    """真实卡片记录的行数 = train.parquet 实际行数（只读 parquet 元数据，不载入）。"""
    if not REAL_CARD.exists() or not TRAIN_PARQUET.exists():
        pytest.skip("真实产物或 train.parquet 不存在")
    import pyarrow.parquet as pq

    card = json.loads(REAL_CARD.read_text(encoding="utf-8"))
    n_parquet = pq.ParquetFile(TRAIN_PARQUET).metadata.num_rows
    assert card["training"]["rows"] == n_parquet == 4_456_111
    assert card["training"]["fingerprint"]["n_rows"] == n_parquet


# --------------------------------------------------------------------------- #
# 5. 确定性（可复现性验收的最小版）
# --------------------------------------------------------------------------- #

def test_two_runs_are_equivalent(tiny, tmp_path):
    second = tmp_path / "second"
    rc = T.main(["--train", str(tiny["parquet"]), "--out-dir", str(second),
                 "--version", "nb_tiny"])
    assert rc == 0

    first_bundle = T.load_bundle(tiny["bundle_path"])
    second_bundle = T.load_bundle(second / "nb_tiny.joblib")
    frame = pd.DataFrame([
        one_row(first_bundle),
        one_row(first_bundle, Company="__UNSEEN__"),
        one_row(first_bundle, State="__UNSEEN__", Product="__UNSEEN__"),
    ])
    p1 = T.predict_proba(first_bundle, frame)
    p2 = T.predict_proba(second_bundle, frame)
    assert p1.tobytes() == p2.tobytes(), "同一份数据两次训练的概率必须逐位相同"

    c1 = json.loads(tiny["card_path"].read_text(encoding="utf-8"))
    c2 = json.loads((second / "nb_tiny.model_card.json").read_text(encoding="utf-8"))
    assert set(c1) == set(c2)
    diff = {k for k in c1 if c1[k] != c2[k]}
    # 只允许"测量类"字段不同；trained_at 精度到秒，小样本两次训练可能落在同一秒内，
    # 因此它出现在 diff 里是允许的、不出现也不算错。
    assert "measurements" in diff
    assert diff <= {"measurements", "trained_at"}


def test_fingerprint_is_row_order_invariant():
    """指纹只认 ID 集合，不认行序（审计 §7 风险 6 的直接对应）。"""
    frame = synthetic_frame(50)
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    a = T.fingerprint_complaint_ids(frame["Complaint ID"])
    b = T.fingerprint_complaint_ids(shuffled["Complaint ID"])
    assert a["sha256"] == b["sha256"]
    # 数量或取值一变，指纹必须变
    dropped = frame.iloc[:-1]["Complaint ID"]
    assert T.fingerprint_complaint_ids(dropped)["sha256"] != a["sha256"]
    bumped = frame["Complaint ID"] + 1
    assert T.fingerprint_complaint_ids(bumped)["sha256"] != a["sha256"]


# --------------------------------------------------------------------------- #
# 6. 内存门禁
# --------------------------------------------------------------------------- #

def test_memory_gate_threshold():
    assert T.enforce_memory_budget(4096.0, stage="test") == 4096.0  # 等于算达标
    with pytest.raises(T.MemoryBudgetError):
        T.enforce_memory_budget(4096.1, stage="test")
    assert T.enforce_memory_budget(None, stage="test") is None  # 量不到不拦
    assert issubclass(T.MemoryBudgetError, RuntimeError)


def test_main_exits_nonzero_when_budget_exceeded(tiny, tmp_path, monkeypatch):
    """预算被压到极小值时：非零退出码、且不留卡片（门禁在写产物之前）。"""
    monkeypatch.setattr(T, "MEMORY_BUDGET_GB", 0.001)
    out_dir = tmp_path / "over_budget"
    rc = T.main(["--train", str(tiny["parquet"]), "--out-dir", str(out_dir),
                 "--version", "nb_over"])
    assert rc == 2
    assert not (out_dir / "nb_over.model_card.json").exists()
    assert not (out_dir / "nb_over.joblib").exists()


# --------------------------------------------------------------------------- #
# 7. 架构约束：加载侧不依赖 model_full
# --------------------------------------------------------------------------- #

def test_import_does_not_pull_model_full():
    code = ("import sys; sys.path.insert(0, r'%s'); import train_nb; "
            "print('model_full' in sys.modules)" % SRC)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == "False", "import train_nb 不应顺带 import model_full"


def test_predict_without_model_full_in_process(tiny):
    """在本进程里只持有 bundle 也能预测（bundle 自描述，不查全局常量）。"""
    code = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from train_nb import load_bundle, predict_proba\n"
        "b = load_bundle(r'%s')\n"
        "p = predict_proba(b, {k: v[0] for k, v in zip(b['features'], b['encoder'].categories_)})\n"
        "assert p.shape == (1, 3) and abs(p.sum() - 1.0) < 1e-6\n"
        "print('OK', 'model_full' in sys.modules)\n"
    ) % (SRC, tiny["bundle_path"])
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == "OK False"
