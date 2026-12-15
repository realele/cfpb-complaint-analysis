#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T8：鲁棒性回归测试（只固化「期望与实际一致」的用例）。

这份文件是 ``scripts_dev/attack_suite.py`` 的**快速回归镜像**，不是它的替代：

- 攻击集负责"广"：89 条实例、6 个类别、CLI/HTTP 两条通路、1 万行压力与 RSS 采样，
  产物是 ``data/attack_results.json``（报告与 ``docs/robustness.md`` 的数字来源）。
- 本文件负责"快"：只把攻击集里**与设计一致**的边界固化成 pytest（约 30~40 秒），
  每次改代码都能跑；1 万行压力、RSS 采样这类证据型用例不进 pytest（慢且看的是同一份实现）。

为什么有些攻击**没有**变成测试
------------------------------
T8 的纪律：攻击发现的"实际行为不合理"不写成测试——那等于把 bug 钉成契约。
本任务的发现（非 UTF-8 输入文件让批处理崩溃、HTTP 非法 UTF-8 body 返回 400 + 2 键、
NaN/Infinity 字面量被当合法 JSON 等）全部只进 ``data/attack_results.json`` 的 ``findings``
与 ``docs/robustness.md`` 的发现清单，修复走单独任务审批。所以这里不会看到
``test_gbk_file_exits_3`` 之类"按现状写"的用例，也不会看到会一直红的用例。

覆盖（与攻击集同构）
--------------------
1. 结构 / 类型：坏 JSON、非 object body、未知字段、嵌套 object、数组当值、数字 / true / null；
2. 编码：emoji / 零宽字符 / RTL / 中英混排——State 一律 422，Company 一律 200 + unseen 标记；
3. 长度：空串、纯空白、1 字符、200（放行）、201（拒绝）、10 KB（拒绝）；
4. 批量：坏行不中断、行行对应、BOM、空文件、无尾随换行、10% 坏行；
5. 参数：路径不存在 / 输入输出同路径 / --max-rows 0 → 退出码 3；
6. 跨通路：同一条坏 record 在 CLI batch 与 HTTP 上给出同一个 ``errors[].code``。

纪律：不读 ``data/test.parquet``；不改阈值；不重训；总耗时 < 120 s。

运行::

    pytest tests/test_robustness.py -q
    pytest tests/ -q          # 全量（本文件必须仍是绿的）
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import api  # noqa: E402
import service as S  # noqa: E402

MODELS = ROOT / "models"
CLI = SRC / "cli.py"

FEATURES = ["Product", "Issue", "Company", "State", "Submitted via"]

BASE_RECORD = {
    "Product": "Credit reporting or other personal consumer reports",
    "Issue": "Incorrect information on your report",
    "Company": "EQUIFAX, INC.",
    "State": "GA",
    "Submitted via": "Web",
}


def record(**overrides):
    out = dict(BASE_RECORD)
    out.update(overrides)
    return out


def run_cli(args: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


# --------------------------------------------------------------------------- #
# Fixtures：产物只加载一次（pytest 预算 < 120 s 的关键）
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="session")
def svc() -> S.PredictionService:
    if not (MODELS / "nb_v1.joblib").exists() or not (MODELS / "nb_v1.model_card.json").exists():
        pytest.skip("models/nb_v1.* 不存在（未导出产物）")
    return S.PredictionService("nb_v1", models_dir=MODELS)


@pytest.fixture(scope="session")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


# --------------------------------------------------------------------------- #
# 1. 结构畸形：HTTP 层请求体错误一律 422 + 13 键
# --------------------------------------------------------------------------- #

BAD_BODIES = {
    "bad_json": b"{oops",
    "array_body": b"[1, 2, 3]",
    "string_body": b'"just a string"',
    "number_body": b"42",
    "null_body": b"null",
    "nested_value": json.dumps(record(Product={"a": 1})).encode(),
    "array_value": json.dumps(record(Product=["Credit card"])).encode(),
}


@pytest.mark.parametrize("name", sorted(BAD_BODIES))
def test_http_bad_body_is_422_with_result_shape(client, name):
    resp = client.post("/predict", content=BAD_BODIES[name],
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 422
    body = resp.json()
    assert len(body) == 13, "422 的 body 必须仍是服务层 13 键形状"
    assert body["status"] == "rejected"
    assert body["prediction"] is None and body["probabilities"] is None
    assert body["errors"][0]["code"] in {"invalid_body", "invalid_record"}
    assert body["errors"][0]["field"] in {"Product", None}


def test_http_unknown_field_is_rejected(client):
    resp = client.post("/predict", json=record(Bogus="x"))
    assert resp.status_code == 422
    body = resp.json()
    assert len(body) == 13
    assert body["errors"][0]["code"] == "invalid_body"
    assert body["errors"][0]["field"] == "Bogus"


def test_http_null_product_is_missing_value_not_type_error(client):
    resp = client.post("/predict", json=record(Product=None))
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["code"] == "missing_value"
    assert resp.json()["errors"][0]["field"] == "Product"


# --------------------------------------------------------------------------- #
# 2. 编码怪异：State 白名单 vs Company 自由文本（有意的不对称）
# --------------------------------------------------------------------------- #

ODD_STATE_VALUES = ["😀", "G\u200bA", "الرياض", "加州CA", "Ã©Ã©", "12345"]


@pytest.mark.parametrize("value", ODD_STATE_VALUES)
def test_odd_state_is_invalid_format(svc, value):
    out = svc.predict(record(State=value))
    assert out["status"] == S.STATUS_REJECTED
    assert [(e["code"], e["field"]) for e in out["errors"]] == [
        (S.ERROR_INVALID_FORMAT, "State")]


ODD_COMPANY_VALUES = ["ACME 😀 LLC", "EQUIFAX,\u200b INC.", "شركة الراجحي",
                      "中国银行 Bank of China", "Ã©Ã©"]


@pytest.mark.parametrize("value", ODD_COMPANY_VALUES)
def test_odd_company_is_flagged_not_rejected(svc, value):
    out = svc.predict(record(Company=value))
    assert out["status"] in (S.STATUS_OK, S.STATUS_WARNING)  # 给出了答案
    assert out["errors"] == []
    assert out["prediction"] in out["classes"]
    assert out["unseen_company"] is True
    assert out["unseen_fields"] == ["Company"]
    assert abs(sum(out["probabilities"].values()) - 1.0) <= 1e-6


def test_http_odd_company_is_200_and_odd_state_is_422(client):
    ok = client.post("/predict", json=record(Company="ACME 😀 LLC"))
    assert ok.status_code == 200
    assert ok.json()["unseen_company"] is True

    bad = client.post("/predict", json=record(State="😀"))
    assert bad.status_code == 422
    assert bad.json()["errors"][0]["code"] == "invalid_format"


# --------------------------------------------------------------------------- #
# 3. 边界长度
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value,code", [
    ("", "empty_string"),
    ("   ", "empty_string"),
    ("A" * 201, "too_long"),
    ("A" * 10_000, "too_long"),
])
def test_state_length_rejections(svc, value, code):
    out = svc.predict(record(State=value))
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == code


@pytest.mark.parametrize("value", ["A", "A" * 200])
def test_state_at_or_below_limit_is_accepted(svc, value):
    out = svc.predict(record(State=value))
    assert out["status"] in (S.STATUS_OK, S.STATUS_WARNING)
    assert out["unseen_value"]["State"] is True
    assert abs(sum(out["probabilities"].values()) - 1.0) <= 1e-6


def test_company_length_boundary(svc):
    at_limit = svc.predict(record(Company="C" * S.FIELD_MAX_LEN))
    assert at_limit["status"] in (S.STATUS_OK, S.STATUS_WARNING)
    over = svc.predict(record(Company="C" * (S.FIELD_MAX_LEN + 1)))
    assert over["status"] == S.STATUS_REJECTED
    assert over["errors"][0]["code"] == S.ERROR_TOO_LONG


def test_http_length_boundaries(client):
    ok = client.post("/predict", json=record(State="A" * 200))
    assert ok.status_code == 200
    for body, code in ((record(State="A" * 201), "too_long"),
                       (record(State="A" * 10_000), "too_long"),
                       (record(State=""), "empty_string")):
        resp = client.post("/predict", json=body)
        assert resp.status_code == 422
        assert resp.json()["errors"][0]["code"] == code


def test_http_one_megabyte_field_is_rejected_quickly(client):
    """资源探针的下限断言：1 MB 字段必须被拒绝，且拒绝路径不该慢到像在算模型。"""
    resp = client.post("/predict", json=record(Product="x" * 1_000_000))
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["code"] == "too_long"
    assert resp.elapsed.total_seconds() < 2.0


# --------------------------------------------------------------------------- #
# 4. 类型混淆
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value", [42, True, ["Credit card"], {"a": 1}, 3.5])
def test_non_string_feature_is_invalid_type(svc, value):
    out = svc.predict(record(Product=value))
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_INVALID_TYPE
    assert out["errors"][0]["field"] == "Product"


def test_product_none_is_missing_value(svc):
    out = svc.predict(record(Product=None))
    assert out["status"] == S.STATUS_REJECTED
    assert out["errors"][0]["code"] == S.ERROR_MISSING_VALUE


def test_string_nan_is_a_value_not_a_missing_value(svc):
    out = svc.predict(record(Product="NaN"))
    assert out["status"] in (S.STATUS_OK, S.STATUS_WARNING)
    assert out["errors"] == []
    assert out["unseen_value"]["Product"] is True


def test_http_type_confusion(client):
    for body in (record(Product=42), record(Product=True), record(Product={"a": 1})):
        resp = client.post("/predict", json=body)
        assert resp.status_code == 422
        assert resp.json()["errors"][0]["code"] == "invalid_body"
    ok = client.post("/predict", json=record(Product="NaN"))
    assert ok.status_code == 200
    assert ok.json()["unseen_value"]["Product"] is True


# --------------------------------------------------------------------------- #
# 5. 批量通路：坏行不中断、行行对应、文件形态
# --------------------------------------------------------------------------- #

def test_batch_mixed_bad_lines_do_not_abort(tmp_path):
    lines = [
        json.dumps(BASE_RECORD),
        "this line is not json at all",
        "[1, 2, 3]",
        json.dumps({k: v for k, v in BASE_RECORD.items() if k != "Company"}),
        json.dumps(record(State="12345")),
        json.dumps(BASE_RECORD),
    ]
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    proc = run_cli(["batch", "--input", str(src), "--output", str(dst)])
    assert proc.returncode == 1

    results = [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines()]
    assert len(results) == len(lines), "坏行也占一个位置，输出必须与输入逐行对应"
    codes = [r["errors"][0]["code"] if r["errors"] else None for r in results]
    assert codes == [None, "invalid_json", "invalid_record", "missing_field",
                     "invalid_format", None]
    assert "总行数=6" in proc.stderr and "rejected=4" in proc.stderr


def test_batch_file_forms_bom_empty_and_no_trailing_newline(tmp_path):
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(b"\xef\xbb\xbf" + (json.dumps(BASE_RECORD) + "\n").encode()
                    + (json.dumps(BASE_RECORD) + "\n").encode())
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    no_tail = tmp_path / "no_tail.jsonl"
    no_tail.write_bytes((json.dumps(BASE_RECORD) + "\n" + json.dumps(BASE_RECORD)).encode())

    for name, expected_lines in (("bom", 2), ("empty", 0), ("no_tail", 2)):
        src = tmp_path / f"{name}.jsonl"
        dst = tmp_path / f"{name}_out.jsonl"
        proc = run_cli(["batch", "--input", str(src), "--output", str(dst)])
        assert proc.returncode == 0, (name, proc.stderr[-500:])
        out_lines = dst.read_text(encoding="utf-8").splitlines() if dst.exists() else []
        assert len(out_lines) == expected_lines, name


def test_batch_ten_percent_bad_rows_is_bounded(tmp_path):
    rows = [json.dumps(BASE_RECORD) for _ in range(30)]
    for i in range(0, 30, 10):
        rows[i] = '{"Product": "Credit card", '  # 坏 JSON
    src = tmp_path / "mix.jsonl"
    dst = tmp_path / "mix_out.jsonl"
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")

    proc = run_cli(["batch", "--input", str(src), "--output", str(dst)])
    assert proc.returncode == 1
    out_lines = dst.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == 30
    rejected = sum(json.loads(line)["status"] == "rejected" for line in out_lines)
    assert rejected == 3
    assert "总行数=30" in proc.stderr and "rejected=3" in proc.stderr


# --------------------------------------------------------------------------- #
# 6. 参数 / 路径错误 → 退出码 3（文档 §4）
# --------------------------------------------------------------------------- #

def test_cli_usage_errors_exit_3(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(BASE_RECORD) + "\n", encoding="utf-8")
    dst = tmp_path / "out.jsonl"

    assert run_cli(["batch", "--input", str(tmp_path / "nope.jsonl"),
                    "--output", str(dst)]).returncode == 3
    assert run_cli(["batch", "--input", str(src), "--output", str(src)]).returncode == 3
    assert run_cli(["batch", "--input", str(src), "--output", str(dst),
                    "--max-rows", "0"]).returncode == 3
    assert run_cli(["predict", "--bogus", "x"]).returncode == 3
    assert run_cli(["predict", "--product", "Credit card", "--state"]).returncode == 3


# --------------------------------------------------------------------------- #
# 7. 跨通路一致：同一个坏 record 在 CLI 与 HTTP 上给出同一个 errors[].code
# --------------------------------------------------------------------------- #

CROSS_PATH_CASES = {
    "state_numeric": (record(State="12345"), "invalid_format", "State"),
    "state_empty": (record(State=""), "empty_string", "State"),
    "state_overlong": (record(State="A" * 201), "too_long", "State"),
    "missing_company": ({k: v for k, v in BASE_RECORD.items() if k != "Company"},
                        "missing_field", "Company"),
    "product_null": (record(Product=None), "missing_value", "Product"),
}


def test_cli_and_http_report_same_service_error_code(tmp_path, client):
    for name, (item, expected_code, expected_field) in CROSS_PATH_CASES.items():
        http = client.post("/predict", json=item)
        assert http.status_code == 422, name
        assert http.json()["errors"][0]["code"] == expected_code, name

        src = tmp_path / f"{name}.jsonl"
        dst = tmp_path / f"{name}_out.jsonl"
        src.write_text(json.dumps(item) + "\n", encoding="utf-8")
        proc = run_cli(["batch", "--input", str(src), "--output", str(dst)])
        assert proc.returncode == 1, name
        cli_out = json.loads(dst.read_text(encoding="utf-8").splitlines()[0])
        assert cli_out["errors"][0]["code"] == expected_code, name
        assert cli_out["errors"][0]["field"] == expected_field, name
