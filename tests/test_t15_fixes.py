#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T15：Z1–Z4 独立验证发现的四类修复回归（Z2-F1 / Z2-F3 / Z4-F1 / Z4-F2）。

只钉修复后的行为与文档契约，不重复 T8 的 89 条攻击集或 T8b 的 F1–F3 用例：

- Z2-F1：``.gitattributes`` 声明全仓 ``* text=auto eol=lf``，Windows ``core.autocrlf=true``
  的新克隆也按 LF 检出文本/JSON 证据文件（模型卡字节哈希不漂）；
- Z2-F3：README 有「数据获取」段（CFPB 原始 CSV 直链、``split_temporal.py`` 重新生成
  train/test parquet、缺数据时自动 skip 的 4 条用例清单）；
- Z4-F1：CLI batch 对嵌套深度 > 100 层的行在 ``json.loads`` 前预检拒为 ``invalid_body``，
  ``json.loads`` 仍抛 ``RecursionError`` 时兜底拒为 ``invalid_json``；两者都只标记该行、
  不中断后续行、不截断输出、stderr 有正常汇总；
- Z4-F2：API ``POST /predict`` 的超深 body（数组整体或 ``Product`` 嵌套，触发解析器
  ``RecursionError``）在 T8b F2 的同一条 ``StarletteHTTPException`` 处理器路径里折成
  422 + 13 键 + ``invalid_body``，不再漏 1 键 400。

不读 ``data/test.parquet``；不改任何阈值。
"""

from __future__ import annotations

import json
import re
import shutil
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
import cli  # noqa: E402

BASE_RECORD = {
    "Product": "Credit card",
    "Issue": "Getting a credit card",
    "Company": "CAPITAL ONE FINANCIAL CORPORATION",
    "State": "TX",
    "Submitted via": "Web",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def _run_batch_inproc(tmp_path: Path, lines: list[str], name: str,
                      capsys) -> tuple[int, str, list[dict]]:
    src = tmp_path / f"{name}_in.jsonl"
    dst = tmp_path / f"{name}_out.jsonl"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    capsys.readouterr()  # 清掉上一个用例的输出
    rc = cli.main(["batch", "--input", str(src), "--output", str(dst)])
    captured = capsys.readouterr()
    records = [json.loads(line) for line in
               dst.read_text(encoding="utf-8").splitlines()]
    return rc, captured.err, records


# --------------------------------------------------------------------------- #
# Z2-F1：.gitattributes 全仓 LF
# --------------------------------------------------------------------------- #

def test_gitattributes_declares_eol_lf_for_all_text():
    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s*\*\s+text=auto\s+eol=lf\s*$", attrs), \
        ".gitattributes 必须有 `* text=auto eol=lf` 规则"
    # 本机/新克隆上的模型卡是 LF 字节（test_retrain_drill 按字节 sha256 比对）
    for rel in ("models/nb_v1.model_card.json", "models/nb_v0.model_card.json"):
        raw = (ROOT / rel).read_bytes()
        assert b"\r\n" not in raw, f"{rel} 不应被检出为 CRLF"

    if shutil.which("git") is None:
        pytest.skip("git 不在 PATH，跳过 check-attr 实测")
    targets = ["models/nb_v1.model_card.json", "data/system_eval.json",
               "docs/interface.md", "src/cli.py", "README.md"]
    proc = subprocess.run(
        ["git", "check-attr", "eol", "--", *targets],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr
    for line in proc.stdout.splitlines():
        assert line.endswith(": lf"), f"期望 eol=lf，实际：{line}"


# --------------------------------------------------------------------------- #
# Z2-F3：README 数据获取与 skip 清单
# --------------------------------------------------------------------------- #

def test_readme_documents_data_acquisition_and_skipped_tests():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "### 数据获取" in readme
    assert "https://www.consumerfinance.gov/data-research/consumer-complaints/" in readme
    assert "https://files.consumerfinance.gov/ccdb/complaints.csv.zip" in readme
    assert "src/split_temporal.py" in readme
    assert "data/train.parquet" in readme and "data/test.parquet" in readme
    for test_name in (
        "test_preprocess_is_idempotent_on_cleaned_parquet",
        "test_service_predict_on_cleaned_rows_matches_batch_encoding",
        "test_preprocess_matches_batch_cleaning_on_raw_rows",
        "test_card_rows_match_train_parquet",
    ):
        assert test_name in readme, f"README 应列出缺数据时会 skip 的 {test_name}"
    assert "pytest.skip" in readme


# --------------------------------------------------------------------------- #
# Z4-F1：CLI batch 超深 JSON 不崩溃/不截断
# --------------------------------------------------------------------------- #

def test_max_nesting_depth_scanner_ignores_brackets_in_strings():
    assert cli._max_nesting_depth("[" * 150 + "0" + "]" * 150) == 150
    assert cli._max_nesting_depth('{"Product": "[[[{{{{[[[["}') == 1
    assert cli._max_nesting_depth(
        '{"Product": "a\\"[[[[{{{{", "Issue": "]]]]}}}}"}') == 1
    # escaped backslash 后的引号会结束字符串：`"\\\\"` 是完整字符串值
    assert cli._max_nesting_depth('{"Product": "\\\\", "Issue": "x"}') == 1


def test_batch_depth_100_boundary_is_parsed_not_precheck_rejected(tmp_path, capsys):
    deep_100 = "[" * cli.MAX_JSON_NESTING_DEPTH + "0" + "]" * cli.MAX_JSON_NESTING_DEPTH
    rc, err, records = _run_batch_inproc(
        tmp_path, [json.dumps(BASE_RECORD), deep_100, json.dumps(BASE_RECORD)],
        "depth100", capsys,
    )
    assert rc == cli.EXIT_REJECTED == 1
    assert len(records) == 3
    assert records[0]["status"] == records[2]["status"] == "ok"
    assert records[1]["status"] == "rejected" and len(records[1]) == 13
    assert records[1]["errors"][0]["code"] == "invalid_record"
    assert "批处理汇总：总行数=3 ok=2 warning=0 rejected=1" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("depth", [101, 3000, 10000])
def test_batch_depth_over_limit_is_rejected_without_abort(tmp_path, capsys, depth):
    deep = "[" * depth + "0" + "]" * depth
    original = [json.dumps(BASE_RECORD), deep, json.dumps(BASE_RECORD)]
    rc, err, records = _run_batch_inproc(tmp_path, original, f"deep{depth}", capsys)
    assert rc == cli.EXIT_REJECTED == 1
    assert len(records) == 3, "超深行不能中断/截断整批"
    assert [r["status"] for r in records] == ["ok", "rejected", "ok"]
    assert all(len(r) == 13 for r in records)
    assert records[0]["prediction"] and records[2]["prediction"]
    assert records[1]["errors"][0]["code"] == "invalid_body"
    assert records[1]["errors"][0]["field"] is None
    detail = records[1]["errors"][0]["detail"]
    assert "嵌套深度" in detail and str(depth) in detail and "上限 100" in detail
    assert "原文未回显" in detail
    assert "批处理汇总：总行数=3 ok=2 warning=0 rejected=1" in err
    assert "Traceback" not in err and "RecursionError" not in err
    assert "[" * 101 not in (tmp_path / f"deep{depth}_out.jsonl").read_text(
        encoding="utf-8")


def test_batch_stack_recursion_error_fallback_is_invalid_json(tmp_path, capsys,
                                                             monkeypatch):
    """即使预检被越过，json.loads 的 RecursionError 也只记该行 rejected/invalid_json。"""
    real_loads = cli.json.loads

    def fake_loads(text, *args, **kwargs):
        if "__FORCE_RECURSION__" in text:
            raise RecursionError(
                "maximum recursion depth exceeded while decoding a JSON array")
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(cli.json, "loads", fake_loads)
    bad_record = {**BASE_RECORD, "Company": "__FORCE_RECURSION__"}
    original = [json.dumps(BASE_RECORD), json.dumps(bad_record),
                json.dumps(BASE_RECORD)]
    rc, err, records = _run_batch_inproc(tmp_path, original, "recursion", capsys)
    assert rc == cli.EXIT_REJECTED == 1
    assert len(records) == 3
    assert [r["status"] for r in records] == ["ok", "rejected", "ok"]
    assert all(len(r) == 13 for r in records)
    assert records[1]["errors"][0]["code"] == "invalid_json"
    assert records[1]["errors"][0]["field"] is None
    assert "第 2 行" in records[1]["errors"][0]["detail"]
    assert "RecursionError" in records[1]["errors"][0]["detail"]
    assert "批处理汇总：总行数=3 ok=2 warning=0 rejected=1" in err
    assert "Traceback" not in err


# --------------------------------------------------------------------------- #
# Z4-F2：API 超深 body → 422 + 13 键（不再 400 + 1 键）
# --------------------------------------------------------------------------- #

def _deep_bodies():
    return [
        pytest.param("[" * 3000 + "0" + "]" * 3000, id="array_depth3000"),
        pytest.param("[" * 10000 + "0" + "]" * 10000, id="array_depth10000"),
        pytest.param('{"Product": ' + "[" * 3000 + "0" + "]" * 3000 + "}",
                     id="nested_Product_depth3000"),
    ]


@pytest.mark.parametrize("body", _deep_bodies())
def test_api_deep_nested_body_is_422_with_service_shape(client, body):
    resp = client.post("/predict", content=body.encode("utf-8"),
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 422, f"不能漏 400，实际 {resp.status_code}"
    payload = resp.json()
    assert len(payload) == 13, "422 的 body 必须仍是服务层 13 键形状"
    assert "detail" not in payload, "不能再漏 FastAPI 默认的 1 键 detail 响应"
    assert payload["status"] == "rejected"
    assert payload["prediction"] is None and payload["probabilities"] is None
    assert payload["confidence"] is None and payload["errors"]
    assert payload["errors"][0]["code"] == api.ERROR_INVALID_BODY
    assert payload["errors"][0]["field"] is None
    detail = payload["errors"][0]["detail"]
    assert "嵌套过深" in detail and "递归深度超限" in detail and "原文不回显" in detail
    assert len(resp.content) < 2000, "错误响应不得回显超深 body 原文"
    assert "Traceback" not in resp.text
    assert client.get("/health").status_code == 200


def test_api_nested_body_below_parser_limit_still_422_invalid_body(client):
    """解析器能解析的深嵌套仍走 Pydantic 校验 → 422 + 13 键 invalid_body（行为不回退）。"""
    body = '{"Product": ' + "[" * 2000 + "0" + "]" * 2000 + "}"
    resp = client.post("/predict", content=body.encode("utf-8"),
                       headers={"Content-Type": "application/json"})
    assert resp.status_code == 422
    payload = resp.json()
    assert len(payload) == 13
    assert payload["status"] == "rejected"
    assert payload["errors"][0]["code"] == api.ERROR_INVALID_BODY
    assert payload["errors"][0]["field"] == "Product"
