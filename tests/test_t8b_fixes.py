#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T8b：只测 F1 / F2 / F3 三条修复，不重复 T8 的广谱攻击。

T8 的纪律是"发现不合理行为只记录、不写成测试"（见 tests/test_robustness.py 模块文档）。
T8b 修复后，三条发现从"记录"变成"契约"，本文件把**修好之后的行为**钉住：

- F1：CLI batch 打开输出前流式预检输入编码 → 坏文件退 3、已有输出不被截断；
- F2：HTTP body 非法 UTF-8 → 422 + 服务层同形 13 键（invalid_body），不再是 400 + 1 键；
- F3：CLI batch 的未知字段与 API extra="forbid" 对齐，同为 invalid_body + 同一 field。

另外各有一条"没误伤别的"的守卫：404 仍是默认 1 键形状、--max-rows 之后行的坏字节不拦本次运行、
错误文案不回显 body 原文。仍不读 data/test.parquet，不改任何阈值。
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
import cli  # noqa: E402

CLI = SRC / "cli.py"

BASE_RECORD = {
    "Product": "Credit reporting or other personal consumer reports",
    "Issue": "Incorrect information on your report",
    "Company": "EQUIFAX, INC.",
    "State": "GA",
    "Submitted via": "Web",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def run_batch(src: Path, dst: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI), "batch", "--input", str(src), "--output", str(dst), *extra],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120.0,
    )


def out_records(dst: Path) -> list[dict]:
    return [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- #
# F1：输入编码预检
# --------------------------------------------------------------------------- #

def test_gbk_input_exits_3_and_leaves_existing_output_untouched(tmp_path):
    """T8 F1 复现：GBK 文件曾让 batch 崩溃、退出码 1、输出被 open("w") 截断为 0 字节。"""
    src = tmp_path / "gbk.jsonl"
    record = {**BASE_RECORD, "Company": "中文公司名"}  # 中文是触发 GBK 与 UTF-8 差异的关键
    src.write_bytes(json.dumps(record, ensure_ascii=False).encode("gbk") + b"\n")

    dst = tmp_path / "out.jsonl"
    sentinel = '{"status": "already here"}\n'
    dst.write_text(sentinel, encoding="utf-8")

    proc = run_batch(src, dst)
    assert proc.returncode == cli.EXIT_USAGE == 3
    assert "编码非法" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert dst.read_text(encoding="utf-8") == sentinel, "坏输入绝不能截断已有输出"


def test_invalid_byte_after_valid_line_creates_no_output(tmp_path):
    """坏字节在第 2 行也一样：整批不处理，--output 连创建都不创建。"""
    src = tmp_path / "mixed_encoding.jsonl"
    src.write_bytes(
        (json.dumps(BASE_RECORD) + "\n").encode("utf-8")
        + (json.dumps(BASE_RECORD) + "\n").encode("utf-8").replace(b"EQUIFAX", b"\xffEQUIFAX")
    )
    dst = tmp_path / "never_created.jsonl"

    proc = run_batch(src, dst)
    assert proc.returncode == 3
    assert not dst.exists()


def test_max_rows_still_validates_whole_file_encoding(tmp_path):
    """编码是文件级检查：--max-rows 1 也拦尾部坏字节，且输出不被截断。

    这不是额外加严，而是对齐文本模式读文件的真实行为：TextIOWrapper 按缓冲区预读，
    --max-rows 1 时同一缓冲区里第 2 行的坏字节本来就会在读取第 1 行时抛错。与其给一个
    随缓冲区大小浮动的语义，不如明确"整文件验编码"。
    """
    src = tmp_path / "tail_bad.jsonl"
    src.write_bytes(
        (json.dumps(BASE_RECORD) + "\n").encode("utf-8") + b'{"Product": "\xff"}\n'
    )
    dst = tmp_path / "out.jsonl"
    sentinel = "KEEP\n"
    dst.write_text(sentinel, encoding="utf-8")

    proc = run_batch(src, dst, "--max-rows", "1")
    assert proc.returncode == 3
    assert "编码非法" in proc.stderr
    assert dst.read_text(encoding="utf-8") == sentinel


def test_bom_input_still_accepted_after_preflight(tmp_path):
    """BOM 是文档明确支持的输入形态，预检不能把它当坏编码。"""
    src = tmp_path / "bom.jsonl"
    src.write_bytes(b"\xef\xbb\xbf" + (json.dumps(BASE_RECORD) + "\n").encode("utf-8"))
    dst = tmp_path / "out.jsonl"

    proc = run_batch(src, dst)
    assert proc.returncode == 0
    assert out_records(dst)[0]["status"] in {"ok", "warning"}


# --------------------------------------------------------------------------- #
# F2：请求体 UTF-8 解码失败
# --------------------------------------------------------------------------- #

def test_invalid_utf8_body_is_422_with_service_shape(client):
    """T8 F2 复现：HTTP body 含 0xff 曾漏出 400 + {"detail": ...}（1 键）。"""
    resp = client.post(
        "/predict", content=b'{"Product": "\xff"}',
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert len(body) == 13, "422 的 body 必须仍是服务层 13 键形状"
    assert "detail" not in body, "不能再漏 FastAPI 默认的 1 键响应"
    assert body["status"] == "rejected"
    assert body["prediction"] is None and body["probabilities"] is None
    assert body["confidence"] is None and body["errors"]
    assert body["errors"][0]["code"] == api.ERROR_INVALID_BODY
    assert body["errors"][0]["field"] is None
    assert "UTF-8" in body["errors"][0]["detail"]


def test_encoding_error_detail_does_not_echo_body(client):
    """错误文案只带解码器原话，不回显可能敏感的 body 原文。"""
    secret = b"SUPER_SECRET_COMPANY_NAME"
    resp = client.post(
        "/predict", content=b'{"Company": "' + secret + b'\xff"}',
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    assert b"SUPER_SECRET" not in resp.content


def test_other_http_errors_keep_fastapi_default_shape(client):
    """守卫：只接管解码失败的 400，404 等非目标 HTTP 异常仍走默认处理器。"""
    resp = client.get("/no-such-endpoint")
    assert resp.status_code == 404
    assert resp.json() == {"detail": "Not Found"}

    bad_json = client.post("/predict", content=b"{oops",
                           headers={"Content-Type": "application/json"})
    assert bad_json.status_code == 422
    assert len(bad_json.json()) == 13
    assert bad_json.json()["errors"][0]["code"] == api.ERROR_INVALID_BODY


# --------------------------------------------------------------------------- #
# F3：未知字段两通路对齐
# --------------------------------------------------------------------------- #

def test_cli_and_api_reject_unknown_field_with_same_code_and_field(tmp_path, client):
    """T8 F3 复现：同一条 record 曾 API 422 / CLI ok，现在两边都拒、code/field 一致。"""
    item = {**BASE_RECORD, "Bogus": "x"}
    src = tmp_path / "unknown.jsonl"
    src.write_text(json.dumps(item) + "\n", encoding="utf-8")
    dst = tmp_path / "out.jsonl"

    proc = run_batch(src, dst)
    assert proc.returncode == 1
    cli_result = out_records(dst)[0]
    assert cli_result["status"] == "rejected"
    assert len(cli_result) == 13
    assert cli_result["prediction"] is None

    http = client.post("/predict", json=item)
    assert http.status_code == 422
    http_result = http.json()
    assert len(http_result) == 13

    assert cli.ERROR_INVALID_BODY == api.ERROR_INVALID_BODY == "invalid_body"
    assert cli_result["errors"][0]["code"] == http_result["errors"][0]["code"] == "invalid_body"
    assert cli_result["errors"][0]["field"] == http_result["errors"][0]["field"] == "Bogus"


def test_cli_reports_every_unknown_field(tmp_path):
    """多个拼错字段逐条报，不让第一个挡住后面的诊断。"""
    item = {**BASE_RECORD, "Bogus": "x", "Submited via": "Web"}
    src = tmp_path / "unknowns.jsonl"
    src.write_text(json.dumps(item) + "\n", encoding="utf-8")
    dst = tmp_path / "out.jsonl"

    proc = run_batch(src, dst)
    assert proc.returncode == 1
    errors = out_records(dst)[0]["errors"]
    assert {e["field"] for e in errors} == {"Bogus", "Submited via"}
    assert all(e["code"] == "invalid_body" for e in errors)


def test_cli_predict_has_no_unknown_field_route():
    """predict 子命令只暴露 5 个选项；未知字段不可能从这里进来（架构守卫）。"""
    proc = subprocess.run(
        [sys.executable, str(CLI), "predict", "--bogus", "x"],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120.0,
    )
    assert proc.returncode == 3  # argparse 错误统一 3（与既有 --bogus 测试同契约）
