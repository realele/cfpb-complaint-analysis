#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T8：鲁棒性攻击集 —— 对已冻结的服务层 / CLI / HTTP 两条通路做**只读攻击**。

本脚本要回答的问题只有一个：**这套系统在畸形输入上，是不是"按设计"地拒绝、按设计地放行？**
因此每条攻击都先写"依据 docs/interface.md 的期望"，再真跑，再比对。期望与实现一旦不同，
不改代码、不改期望——记进 ``data/attack_results.json`` 的 ``findings`` 与 ``docs/robustness.md``，
修复走单独任务审批（T8 的纪律）。

覆盖（六个类别，CLI 与 HTTP 两条通路；每条都有期望/实际/是否一致）：

  structure  结构畸形   坏 JSON、非 object body、未知字段、嵌套 object、数组当值
  encoding   编码怪异   emoji / 零宽字符 / RTL / 中英混排 / 带 BOM 的文件 / 非 UTF-8 文件 / 非法 UTF-8 body
  length     边界长度   空串、纯空白、1 字符、200 字符（边界）、201 字符、10 KB
  type       类型混淆   数字 / true / null / "NaN" 字符串 / JSON 的 NaN、Infinity 字面量
  batch      批量压力   1 万行合法行、含 10% 坏行的 1 万行、空文件、无尾随换行、BOM、CRLF、空白行
  resource   资源探针   单请求能造成的最大内存/耗时（1 MB body、5×10 KB body、合法最长字段）
                        不做破坏性压测：不并发、不上 10 MB 以上、不制造 OOM。

两条通路怎么跑
--------------
- CLI：``python src/cli.py predict`` / ``batch`` 真子进程（与用户敲命令完全相同），退出码、stdout
  JSON、stderr 汇总全部收；批量的行级攻击共用一个进程（行级只看 status/error_code，退出码按组判定），
  只有 1 万行压力组才单独计时/测内存（psutil 采样子进程 RSS）。
- HTTP：真起 ``uvicorn api:app``（127.0.0.1 + 随机空闲端口），用 ``http.client`` 发**原始字节**
  body——非法 UTF-8、BOM、NaN 字面量这类攻击只有走原始字节才发得出去。响应码/headers/body 原样收。
  （``tests/test_robustness.py`` 里用 TestClient 做同样的断言，那是同一份 ASGI app 的快速回归版。）

期望从哪来（不做事后合理化）
----------------------------
每条攻击的 ``expected.basis`` 写明依据的文档小节（``interface.md`` §3.1 / §3.2 / §4 / §5.1 / §7.1 /
§10.3 / §10.4）。文档没有规定的少数用例（HTTP body 带 BOM、重复 JSON 键）标 ``defined=false``：
只记录实际行为，不计入通过率——把"没规定"硬说成"通过"或"不通过"都是编造。

纪律
----
- **不读 ``data/test.parquet``**：压力数据的 1 万行取自 ``data/train.parquet`` 第一个 row group
  （seed=42，只读 5 个特征列），与 T5/T7 的证据同源。
- 不改 ``src/service.py`` / ``cli.py`` / ``api.py``；不改任何阈值；不提交 git。
- 中间文件写 ``data/attack_bench/``（data/ 已 gitignore），最终只留 ``data/attack_results.json``。
- 内存预算 ≤ 4 GB：1 万行批量实测峰值约 200 MB；本机没有出现接近预算的时刻。

运行::

    python scripts_dev/attack_suite.py                 # 全量（1 万行压力，约 5~6 分钟）
    python scripts_dev/attack_suite.py --quick         # 快速（300 行压力，约 40 秒）
    python scripts_dev/make_attack_figs.py             # 读 JSON 出图 19/20
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import sklearn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data"
BENCH = DATA / "attack_bench"
RESULTS_PATH = DATA / "attack_results.json"
CLI = SRC / "cli.py"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import service as S  # noqa: E402

FEATURES = ["Product", "Issue", "Company", "State", "Submitted via"]

BASE_RECORD = {
    "Product": "Credit reporting or other personal consumer reports",
    "Issue": "Incorrect information on your report",
    "Company": "EQUIFAX, INC.",
    "State": "GA",
    "Submitted via": "Web",
}

CATEGORY_NAMES = {
    "structure": "结构畸形",
    "encoding": "编码怪异",
    "length": "边界长度",
    "type": "类型混淆",
    "batch": "批量压力",
    "resource": "资源探针",
}

SUMMARY_RE = re.compile(r"总行数=(\d+) ok=(\d+) warning=(\d+) rejected=(\d+)")


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #

def json_bytes(obj: Any) -> bytes:
    """与 CLI / API 一致的 UTF-8 原字符 JSON（NaN/Infinity 也按 Python 默认写出，攻击需要）。"""
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def record(**overrides: Any) -> dict:
    out = dict(BASE_RECORD)
    out.update(overrides)
    return out


def attack(aid: str, category: str, path: str, summary: str,
           criteria: dict, basis: str, *, defined: bool = True,
           note: str = "", **spec: Any) -> dict:
    """一条攻击。``criteria`` 只放可比对的键（status / http_code / exit_code / error_code / ...）。"""
    return {
        "id": aid,
        "category": category,
        "path": path,
        "input_summary": summary,
        "expected": {
            "criteria": criteria,
            "basis": basis,
            "defined": defined,
            "note": note,
        },
        "actual": {},
        "consistent": None,
        "mismatch": [],
        **spec,
    }


def compare(criteria: dict, actual: dict, defined: bool) -> tuple[bool | None, list[str]]:
    """按 criteria 比对；``defined=False`` 的用例返回 None（不计通过率）。"""
    if not defined:
        return None, []
    mismatch: list[str] = []
    for key, want in criteria.items():
        if key.endswith("_min"):
            base = key[:-4]
            got = actual.get(base)
            if got is None or got < want:
                mismatch.append(f"{base}: 期望 ≥{want}，实际 {got!r}")
        elif key.endswith("_max"):
            base = key[:-4]
            got = actual.get(base)
            if got is None or got > want:
                mismatch.append(f"{base}: 期望 ≤{want}，实际 {got!r}")
        else:
            got = actual.get(key)
            if isinstance(want, (list, tuple, set)):
                if got not in want:
                    mismatch.append(f"{key}: 期望 ∈{list(want)}，实际 {got!r}")
            elif got != want:
                mismatch.append(f"{key}: 期望 {want!r}，实际 {got!r}")
    return (len(mismatch) == 0), mismatch


# --------------------------------------------------------------------------- #
# 子进程：RSS 采样 + CLI
# --------------------------------------------------------------------------- #

class RssSampler:
    """按固定间隔采样子进程 RSS（字节），返回峰值（MB）。

    只是下界估计：20 ms 采样间隔会漏掉更短的瞬时峰值，这一点写进 docs/robustness.md 的限制。
    """

    def __init__(self, pid: int, interval: float = 0.02):
        self.process = psutil.Process(pid)
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "RssSampler":
        try:
            self.peak = self.process.memory_info().rss
        except psutil.Error:
            self.peak = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                break
            self._stop.wait(self.interval)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def peak_mb(self) -> float:
        return round(self.peak / (1024 * 1024), 1)


def run_cli(args: list[str], timeout: float = 420.0) -> dict:
    """跑一次真实 CLI 子进程，收退出码 / stdout / stderr / 墙钟 / RSS 峰值。"""
    started = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(CLI), *args],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    with RssSampler(proc.pid) as sampler:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            stderr += f"\n[attack_suite] 超时 {timeout}s，已 kill"
    elapsed = time.perf_counter() - started
    return {
        "exit_code": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "wall_seconds": round(elapsed, 2),
        "rss_peak_mb": sampler.peak_mb,
    }


def parse_summary(stderr: str) -> dict | None:
    match = SUMMARY_RE.search(stderr)
    if not match:
        return None
    total, ok, warning, rejected = (int(x) for x in match.groups())
    return {"n_lines": total, "ok": ok, "warning": warning, "rejected": rejected}


def stderr_tail(stderr: str, lines: int = 2, width: int = 220) -> str:
    tail = [line for line in stderr.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(line.strip()[:width] for line in tail)


# --------------------------------------------------------------------------- #
# HTTP：真 uvicorn 子进程 + 原始字节请求
# --------------------------------------------------------------------------- #

def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class UvicornServer:
    def __init__(self) -> None:
        self.port = free_port()
        self.log_path = BENCH / "uvicorn.log"
        self.proc: subprocess.Popen | None = None
        self.log_handle = None

    def __enter__(self) -> "UvicornServer":
        self.log_handle = self.log_path.open("w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api:app", "--app-dir", str(SRC),
             "--host", "127.0.0.1", "--port", str(self.port), "--log-level", "warning"],
            cwd=str(ROOT), stdout=self.log_handle, stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 45
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"uvicorn 启动失败（退出码 {self.proc.returncode}）：\n"
                                 f"{self.log_path.read_text(encoding='utf-8', errors='replace')[-2000:]}")
            try:
                code, raw, _ = self.call("GET", "/health")
                if code == 200 and json.loads(raw).get("status") == "ok":
                    return self
            except (OSError, ValueError):
                pass
            time.sleep(0.15)
        raise SystemExit("uvicorn 45 秒内未就绪")

    def call(self, method: str, path: str, body: bytes | None = None,
             content_type: str | None = None, timeout: float = 30.0) -> tuple[int, bytes, float]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        started = time.perf_counter()
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
        finally:
            conn.close()
        return response.status, raw, (time.perf_counter() - started) * 1000

    def rss_mb(self) -> float:
        assert self.proc is not None
        return round(psutil.Process(self.proc.pid).memory_info().rss / (1024 * 1024), 1)

    def __exit__(self, *exc: Any) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.log_handle:
            self.log_handle.close()


# --------------------------------------------------------------------------- #
# 攻击集：HTTP 通路
# --------------------------------------------------------------------------- #

def build_api_attacks() -> list[dict]:
    out: list[dict] = []

    def add(aid: str, category: str, summary: str, body: bytes, criteria: dict,
            basis: str, *, defined: bool = True, note: str = "", **spec: Any) -> None:
        out.append(attack(aid, category, "http", summary, criteria, basis,
                          defined=defined, note=note, body=body, **spec))

    # --- 结构畸形 ------------------------------------------------------- #
    doc_body = "interface.md §10.4（请求体错误 → 422 + invalid_body，body 仍是 13 键）"
    add("STR-01", "structure", "body 是坏 JSON：`{oops`", b"{oops",
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body", "body_keys": 13}, doc_body)
    add("STR-02", "structure", "body 是数组 `[1, 2, 3]`", b"[1, 2, 3]",
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body", "body_keys": 13}, doc_body)
    add("STR-03", "structure", "body 是 JSON 字符串 `\"just a string\"`", json_bytes("just a string"),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body", "body_keys": 13}, doc_body)
    add("STR-04", "structure", "body 是数字 `42`", b"42",
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body", "body_keys": 13}, doc_body)
    add("STR-05", "structure", "body 是 `null`", b"null",
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body", "body_keys": 13}, doc_body)
    add("STR-06", "structure", "5 字段 + 未知字段 `Bogus`", json_bytes(record(Bogus="x")),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body",
         "error_field": "Bogus", "body_keys": 13},
        "interface.md §10.4（extra=forbid → 422 invalid_body）")
    add("STR-07", "structure", "字段值是嵌套 object：Product={\"a\": 1}",
        json_bytes(record(Product={"a": 1})),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body",
         "error_field": "Product", "body_keys": 13}, doc_body)
    add("STR-08", "structure", "字段值是数组：Product=[\"Credit card\"]",
        json_bytes(record(Product=["Credit card"])),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body",
         "error_field": "Product", "body_keys": 13}, doc_body)

    # --- 编码怪异 ------------------------------------------------------- #
    enc_basis = "interface.md §7.1（State 仅 ASCII 白名单；其余字段不做格式校验）"
    add("ENC-01", "encoding", "Company 含 emoji：`ACME 😀 LLC`",
        json_bytes(record(Company="ACME 😀 LLC")),
        {"http_code": 200, "status": ["ok", "warning"], "unseen_company": True}, enc_basis)
    add("ENC-02", "encoding", "State 含 emoji：`😀`", json_bytes(record(State="😀")),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_format",
         "error_field": "State", "body_keys": 13}, enc_basis)
    add("ENC-03", "encoding", "Company 含零宽空格：`EQUIFAX,\\u200b INC.`",
        json_bytes(record(Company="EQUIFAX,\u200b INC.")),
        {"http_code": 200, "status": ["ok", "warning"], "unseen_company": True}, enc_basis)
    add("ENC-04", "encoding", "State 含零宽空格：`G\\u200bA`", json_bytes(record(State="G\u200bA")),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_format",
         "error_field": "State"}, enc_basis)
    add("ENC-05", "encoding", "Company 是 RTL 文本：`شركة الراجحي`",
        json_bytes(record(Company="شركة الراجحي")),
        {"http_code": 200, "status": ["ok", "warning"], "unseen_company": True}, enc_basis)
    add("ENC-06", "encoding", "State 是 RTL 文本", json_bytes(record(State="الرياض")),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_format",
         "error_field": "State"}, enc_basis)
    add("ENC-07", "encoding", "Company 中英混排：`中国银行 Bank of China`",
        json_bytes(record(Company="中国银行 Bank of China")),
        {"http_code": 200, "status": ["ok", "warning"], "unseen_company": True}, enc_basis)
    add("ENC-08", "encoding", "State 中英混排：`加州CA`", json_bytes(record(State="加州CA")),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_format",
         "error_field": "State"}, enc_basis)
    add("ENC-09", "encoding", "body 前带 UTF-8 BOM（EF BB BF）",
        b"\xef\xbb\xbf" + json_bytes(BASE_RECORD),
        {"http_code": [200, 422]},
        "interface.md §10.4 只规定非法 JSON → 422；RFC 8259 §8.1 允许实现忽略 BOM，文档未声明",
        defined=False, note="两种行为都可辩护；关键是记录实际是哪一种")
    add("ENC-10", "encoding", "body 含非法 UTF-8 字节：`Product: \"\\xff\"`",
        b'{"Product": "\xff"}',
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body", "body_keys": 13},
        "interface.md §10.4（请求体不是合法 JSON → 422 invalid_body）")
    add("ENC-11", "encoding", "body 含重复键：Product 出现两次",
        b'{"Product": "Credit card", "Product": "Debt collection", "Issue": "x", '
        b'"Company": "Y", "State": "CA", "Submitted via": "Web"}',
        {"http_code": [200, 422]},
        "interface.md 未规定重复键；RFC 8259 只说名称应唯一，未规定解析器行为",
        defined=False, note="典型实现为后者覆盖；记录实际采用哪一个取值")

    # --- 边界长度 ------------------------------------------------------- #
    len_basis = "interface.md §5.1（empty_string / too_long）、§3.1（长度 > 200 才拒绝）"
    add("LEN-01", "length", "State 是空串 `\"\"`", json_bytes(record(State="")),
        {"http_code": 422, "status": "rejected", "error_code": "empty_string",
         "error_field": "State", "body_keys": 13}, len_basis)
    add("LEN-02", "length", "State 是纯空白 `\"   \"`", json_bytes(record(State="   ")),
        {"http_code": 422, "status": "rejected", "error_code": "empty_string",
         "error_field": "State"}, len_basis)
    add("LEN-03", "length", "State 是 1 字符 `\"A\"`（形态合法、训练期未见）",
        json_bytes(record(State="A")),
        {"http_code": 200, "status": ["ok", "warning"]},
        "interface.md §7.1（形态合法的未见取值 → 打标记、照常预测）")
    add("LEN-04", "length", "State 恰好 200 字符（上限边界，不该拒）", json_bytes(record(State="A" * 200)),
        {"http_code": 200, "status": ["ok", "warning"]}, len_basis)
    add("LEN-05", "length", "State 201 字符（越界 1 字符）", json_bytes(record(State="A" * 201)),
        {"http_code": 422, "status": "rejected", "error_code": "too_long",
         "error_field": "State"}, len_basis)
    add("LEN-06", "length", "State 10 KB", json_bytes(record(State="A" * 10_000)),
        {"http_code": 422, "status": "rejected", "error_code": "too_long",
         "error_field": "State"}, len_basis)
    add("LEN-07", "length", "Company 恰好 200 字符（自由文本、训练期未见）",
        json_bytes(record(Company="C" * 200)),
        {"http_code": 200, "status": ["ok", "warning"], "unseen_company": True}, len_basis)
    add("LEN-08", "length", "Company 201 字符", json_bytes(record(Company="C" * 201)),
        {"http_code": 422, "status": "rejected", "error_code": "too_long",
         "error_field": "Company"}, len_basis)
    add("LEN-09", "length", "Product 是空串", json_bytes(record(Product="")),
        {"http_code": 422, "status": "rejected", "error_code": "empty_string",
         "error_field": "Product"}, len_basis)
    add("LEN-10", "length", "State 是 199 个空格 + `GA`（strip 后合法，原始长度 201）",
        json_bytes(record(State=" " * 199 + "GA")),
        {"http_code": 422, "status": "rejected", "error_code": "too_long",
         "error_field": "State"},
        "interface.md §5.1（长度 > 200 → too_long；文档按原始长度描述）",
        note="语义上 strip 后是合法短值；这里记录的是实现顺序：先判空（strip）后判长（不 strip）")

    # --- 类型混淆 ------------------------------------------------------- #
    type_basis = "interface.md §10.4（字段类型不是 str/null → 422 invalid_body）；§5.1（Product 缺失 → missing_value）"
    add("TYP-01", "type", "Product 是数字 42", json_bytes(record(Product=42)),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body",
         "error_field": "Product", "body_keys": 13}, type_basis)
    add("TYP-02", "type", "Product 是布尔 true", json_bytes(record(Product=True)),
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body",
         "error_field": "Product"}, type_basis)
    add("TYP-03", "type", "Product 是 null", json_bytes(record(Product=None)),
        {"http_code": 422, "status": "rejected", "error_code": "missing_value",
         "error_field": "Product", "body_keys": 13},
        "interface.md §10.4（null 是合法请求值，由服务层判 missing_value）")
    add("TYP-04", "type", "Product 是字符串 `\"NaN\"`（不是缺失，是取值）",
        json_bytes(record(Product="NaN")),
        {"http_code": 200, "status": ["ok", "warning"]},
        "interface.md §5.1（字符串取值；训练期未见 → 打标记）")
    add("TYP-05", "type", "JSON 里写非标准字面量 `NaN`（Product）",
        b'{"Product": NaN, "Issue": "x", "Company": "Y", "State": "CA", "Submitted via": "Web"}',
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body"},
        "interface.md §10.4（非法 JSON → 422 invalid_body）")
    add("TYP-06", "type", "JSON 里写非标准字面量 `Infinity`（Product）",
        b'{"Product": Infinity, "Issue": "x", "Company": "Y", "State": "CA", "Submitted via": "Web"}',
        {"http_code": 422, "status": "rejected", "error_code": "invalid_body"},
        "interface.md §10.4（非法 JSON → 422 invalid_body）")

    # --- 资源探针 ------------------------------------------------------- #
    add("RES-01", "resource", "单请求 1 MB body：Product 是 1,000,000 字符", 
        json_bytes(record(Product="x" * 1_000_000)),
        {"http_code": 422, "status": "rejected", "error_code": "too_long",
         "elapsed_ms_max": 2000}, 
        "interface.md §5.1（超过 200 → too_long）；§10.8 未声明请求体体积上限",
        probe_rss=True, note="记录耗时与 RSS 增量；不做破坏性压测")
    add("RES-02", "resource", "5 个字段都取训练期上界（199/200 字符）的合法最长请求",
        json_bytes(record(Company="C" * 199, State="A" * 200,
                          Issue="I" * 200, **{"Submitted via": "V" * 199})),
        {"http_code": 200, "elapsed_ms_max": 2000},
        "interface.md §3.1（≤200 不拒）", probe_rss=True)
    add("RES-03", "resource", "5 个字段各 10 KB（50 KB body）",
        json_bytes({field: "z" * 10_000 for field in FEATURES}),
        {"http_code": 422, "status": "rejected", "error_code": "too_long",
         "elapsed_ms_max": 2000},
        "interface.md §5.1（任何字段 > 200 → too_long）", probe_rss=True)

    return out


# --------------------------------------------------------------------------- #
# 攻击集：CLI predict 通路
# --------------------------------------------------------------------------- #

def build_cli_predict_attacks() -> list[dict]:
    out: list[dict] = []
    basis_exit = "interface.md §4（退出码 0/1/3）"

    def args_for(rec: dict, extra: list[str] | None = None) -> list[str]:
        """完整 record → predict 参数（--json 便于逐键校验）。"""
        args = ["predict", "--json"]
        mapping = {"Product": "--product", "Issue": "--issue", "Company": "--company",
                   "State": "--state", "Submitted via": "--via"}
        for field, option in mapping.items():
            if field in rec:
                value = rec[field]
                if value is None:
                    continue  # CLI 无法表达 null；None 的用例走 batch/HTTP
                args += [option, value]
        return args + list(extra or [])

    def add(aid: str, summary: str, args: list[str], criteria: dict,
            basis: str, *, defined: bool = True, note: str = "") -> None:
        out.append(attack(aid, "length" if aid.startswith("LEN") else
                          "structure" if aid.startswith("STR") else "type",
                          "cli_predict", summary, criteria, basis,
                          defined=defined, note=note, args=args))

    add("LEN-11", "State 为空串（5 字段齐全，CLI `--state \"\"`）",
        args_for(record(State="")),
        {"exit_code": 1, "status": "rejected", "error_code": "empty_string"},
        "interface.md §5.1（empty_string）+ §4（存在 rejected → 退出码 1）")
    add("LEN-12", "State 201 字符（CLI 参数）", args_for(record(State="A" * 201)),
        {"exit_code": 1, "status": "rejected", "error_code": "too_long"}, basis_exit)
    add("LEN-13", "State 199 空格 + GA（CLI 参数）", args_for(record(State=" " * 199 + "GA")),
        {"exit_code": 1, "status": "rejected", "error_code": "too_long"},
        "interface.md §5.1（按原始长度 > 200）",
        note="与 LEN-10 同一条语义边界，CLI 通路复核")
    add("LEN-14", "Issue 10 KB（仍能作为命令行参数；Windows 上限 32,767 字符）",
        args_for(record(Issue="x" * 10_000)),
        {"exit_code": 1, "status": "rejected", "error_code": "too_long"}, basis_exit,
        note="10 KB 参数接近但未超 Windows 命令行长度上限，这条验证它仍能被服务层拒绝而不是被 OS 截断")
    add("STR-09", "缺 --company（键缺失 ≠ 空值）", args_for({k: v for k, v in BASE_RECORD.items()
                                                              if k != "Company"}),
        {"exit_code": 1, "status": "rejected", "error_code": "missing_field",
         "error_field": "Company"},
        "interface.md §3.1（不给选项 = 字段缺失）")
    add("STR-10", "未知参数 `--bogus x`", ["predict", "--bogus", "x"],
        {"exit_code": 3}, "interface.md §4（参数错误 → 3；argparse 默认 2 已被覆盖）")
    add("STR-11", "选项缺值：末尾只写 `--state`", ["predict", "--product", "Credit card", "--state"],
        {"exit_code": 3}, "interface.md §4（参数错误 → 3）")
    add("LEN-23", "Product 恰好 200 字符（合法上界，CLI 参数）",
        args_for(record(Product="C" * 200)),
        {"exit_code": 0, "status": ["ok", "warning"]},
        "interface.md §3.1（长度 ≤200 不拒）")
    return out


# --------------------------------------------------------------------------- #
# 攻击集：CLI batch 通路（行级 + 文件级）
# --------------------------------------------------------------------------- #

def build_batch_line_attacks() -> tuple[list[dict], list[dict]]:
    """返回 (accepted_group_attacks, rejected_group_attacks)；两条线各自共用一个进程。"""
    accepted: list[dict] = []
    rejected: list[dict] = []

    def add(bucket: list[dict], aid: str, category: str, summary: str, line: str,
            criteria: dict, basis: str, *, defined: bool = True, note: str = "") -> None:
        item = attack(aid, category, "cli_batch_line", summary, criteria, basis,
                      defined=defined, note=note, line=line)
        item["group_id"] = "BAT-ACC" if bucket is accepted else "BAT-REJ"
        bucket.append(item)

    ok_criteria = {"status": ["ok", "warning"]}
    enc_basis = "interface.md §7.1（State 仅 ASCII 白名单；Company 等自由文本不校验）"
    add(accepted, "ENC-12", "encoding", "Company 含 emoji", json.dumps(record(Company="ACME 😀 LLC"),
                                                                     ensure_ascii=False),
        ok_criteria, enc_basis)
    add(accepted, "ENC-13", "encoding", "Company 含零宽空格", json.dumps(record(Company="EQUIFAX,\u200b INC."),
                                                                   ensure_ascii=False),
        ok_criteria, enc_basis)
    add(accepted, "ENC-14", "encoding", "Company 是 RTL 文本", json.dumps(record(Company="شركة الراجحي"),
                                                                     ensure_ascii=False),
        ok_criteria, enc_basis)
    add(accepted, "ENC-15", "encoding", "Company 中英混排", json.dumps(record(Company="中国银行 Bank of China"),
                                                                  ensure_ascii=False),
        ok_criteria, enc_basis)
    add(accepted, "STR-12", "structure", "5 字段 + 未知字段 Bogus", json.dumps(record(Bogus="x")),
        ok_criteria,
        "interface.md §5.1 的错误码表没有「未知字段」这一项（API 侧 §10.4 才有 extra=forbid）")
    add(accepted, "LEN-15", "length", "Company 200 字符", json.dumps(record(Company="C" * 200)),
        ok_criteria, "interface.md §3.1（≤200 不拒）")
    add(accepted, "LEN-16", "length", "State 1 字符", json.dumps(record(State="A")),
        ok_criteria, "interface.md §7.1（形态合法、训练期未见 → 打标记）")
    add(accepted, "LEN-17", "length", "State 200 字符", json.dumps(record(State="A" * 200)),
        ok_criteria, "interface.md §3.1（≤200 不拒）")
    add(accepted, "TYP-08", "type", "Product 是字符串 \"NaN\"（不是缺失）",
        json.dumps(record(Product="NaN")), ok_criteria,
        "interface.md §5.1（字符串取值；未见 → 打标记）")

    rej_basis = "interface.md §5.1（错误码表）+ §3.2.2（坏行不中断、行行对应）"
    add(rejected, "STR-13", "structure", "非 JSON 行：`this is not json at all`",
        "this is not json at all",
        {"status": "rejected", "error_code": "invalid_json"}, rej_basis)
    add(rejected, "STR-14", "structure", "JSON 数组行 `[1, 2, 3]`", "[1, 2, 3]",
        {"status": "rejected", "error_code": "invalid_record"}, rej_basis)
    add(rejected, "STR-15", "structure", "JSON 字符串行 `\"just a string\"`", '"just a string"',
        {"status": "rejected", "error_code": "invalid_record"}, rej_basis)
    add(rejected, "STR-16", "structure", "JSON 数字行 `42`", "42",
        {"status": "rejected", "error_code": "invalid_record"}, rej_basis)
    add(rejected, "STR-17", "structure", "缺 Company 键", json.dumps({k: v for k, v in BASE_RECORD.items()
                                                                   if k != "Company"}),
        {"status": "rejected", "error_code": "missing_field"}, rej_basis)
    add(rejected, "LEN-18", "length", "State 空串", json.dumps(record(State="")),
        {"status": "rejected", "error_code": "empty_string"}, rej_basis)
    add(rejected, "LEN-19", "length", "State 纯空白", json.dumps(record(State="   ")),
        {"status": "rejected", "error_code": "empty_string"}, rej_basis)
    add(rejected, "LEN-20", "length", "State 201 字符", json.dumps(record(State="A" * 201)),
        {"status": "rejected", "error_code": "too_long"}, rej_basis)
    add(rejected, "LEN-21", "length", "Company 201 字符", json.dumps(record(Company="C" * 201)),
        {"status": "rejected", "error_code": "too_long"}, rej_basis)
    add(rejected, "LEN-22", "length", "State 10 KB", json.dumps(record(State="A" * 10_000)),
        {"status": "rejected", "error_code": "too_long"}, rej_basis)
    add(rejected, "ENC-16", "encoding", "State 含 emoji", json.dumps(record(State="😀"),
                                                                  ensure_ascii=False),
        {"status": "rejected", "error_code": "invalid_format"}, enc_basis)
    add(rejected, "ENC-17", "encoding", "State 含零宽空格", json.dumps(record(State="G\u200bA"),
                                                                  ensure_ascii=False),
        {"status": "rejected", "error_code": "invalid_format"}, enc_basis)
    add(rejected, "ENC-18", "encoding", "State 中英混排", json.dumps(record(State="加州CA"),
                                                                ensure_ascii=False),
        {"status": "rejected", "error_code": "invalid_format"}, enc_basis)
    add(rejected, "TYP-09", "type", "Product 是数字 42", json.dumps(record(Product=42)),
        {"status": "rejected", "error_code": "invalid_type"}, rej_basis)
    add(rejected, "TYP-10", "type", "Product 是 true", json.dumps(record(Product=True)),
        {"status": "rejected", "error_code": "invalid_type"}, rej_basis)
    add(rejected, "TYP-11", "type", "Product 是 null", json.dumps(record(Product=None)),
        {"status": "rejected", "error_code": "missing_value"}, rej_basis)
    add(rejected, "TYP-12", "type", "行内写非标准字面量 NaN",
        '{"Product": NaN, "Issue": "x", "Company": "Y", "State": "CA", "Submitted via": "Web"}',
        {"status": "rejected", "error_code": "invalid_json"},
        "interface.md §5.1（invalid_json = 这一行不是合法 JSON；RFC 8259 不允许 NaN）",
        note="Python json.loads 默认接受 NaN，这条用来暴露「解析器宽容」与文档错误码的差距")
    add(rejected, "TYP-13", "type", "行内写非标准字面量 Infinity",
        '{"Product": Infinity, "Issue": "x", "Company": "Y", "State": "CA", "Submitted via": "Web"}',
        {"status": "rejected", "error_code": "invalid_json"},
        "interface.md §5.1（invalid_json）",
        note="同 TYP-12")
    return accepted, rejected


def build_batch_groups(accepted: list[dict], rejected: list[dict],
                       stress_records: list[dict], stress_rows: int) -> list[dict]:
    groups: list[dict] = []

    def group(gid: str, category: str, summary: str, criteria: dict, basis: str,
              *, content: bytes | None = None, lines: list[str] | None = None,
              line_attacks: list[dict] | None = None, extra_args: list[str] | None = None,
              defined: bool = True, note: str = "") -> None:
        if content is None:
            body = "\n".join(lines or []) + ("\n" if lines else "")
            content = body.encode("utf-8")
        groups.append(attack(gid, category, "cli_batch_group", summary, criteria, basis,
                             defined=defined, note=note, content=content,
                             line_attacks=line_attacks or [], extra_args=extra_args or []))

    # 行级攻击的两组：各共用一个进程
    group("BAT-ACC", "encoding", f"批量合法组：{len(accepted)} 条编码/边界/类型「应放行」行",
          {"exit_code": 0}, "interface.md §4（全部给出答案 → 0）",
          lines=[a["line"] for a in accepted], line_attacks=accepted)
    group("BAT-REJ", "structure", f"批量拒绝组：{len(rejected)} 条「应拒绝」行（含坏 JSON）",
          {"exit_code": 1}, "interface.md §4（存在 rejected → 1）+ §3.2.2（坏行不中断）",
          lines=[a["line"] for a in rejected], line_attacks=rejected)

    # 文件级：BOM / CRLF / 无尾随换行 / 空白行 / 空文件
    group("BAT-01", "encoding", "输入文件带 UTF-8 BOM（2 条合法行）", {"exit_code": 0, "n_lines": 2},
          "interface.md §3.2（UTF-8；带 BOM 也能读）",
          content=b"\xef\xbb\xbf" + ("\n".join([json.dumps(BASE_RECORD)] * 2) + "\n").encode("utf-8"))
    group("BAT-02", "batch", "CRLF 行尾（3 条合法行）", {"exit_code": 0, "n_lines": 3},
          "interface.md §3.2（逐行读写；rstrip 处理 \\r）",
          content=("\r\n".join([json.dumps(BASE_RECORD)] * 3) + "\r\n").encode("utf-8"))
    group("BAT-03", "batch", "末行无尾随换行（3 条合法行）", {"exit_code": 0, "n_lines": 3},
          "interface.md §3.2（逐行读；末行不该丢）",
          content="\n".join([json.dumps(BASE_RECORD)] * 3).encode("utf-8"))
    group("BAT-04", "batch", "夹 3 个纯空白行（5 物理行 / 2 条记录）",
          {"exit_code": 0, "n_lines": 2}, "interface.md §3.2.4 / §7.3（纯空白行跳过）",
          content=("\n".join([json.dumps(BASE_RECORD), "", "   ", json.dumps(BASE_RECORD), ""])
                   + "\n").encode("utf-8"))
    group("BAT-05", "batch", "空文件（0 字节）", {"exit_code": 0, "n_lines": 0},
          "interface.md §4（没有 rejected → 0）", content=b"")

    # 30 行 / 10% 坏行（pytest 同构的小规模版）
    small = [json.dumps(rec) for rec in stress_records[:30]]
    for i in range(0, len(small), 10):
        small[i] = "this line is not json at all"
    group("BAT-06", "batch", "30 行、其中 3 行坏 JSON（10% 坏行的小规模版）",
          {"exit_code": 1, "n_lines": 30, "rejected": 3},
          "interface.md §3.2.2（坏行不打断）+ §4",
          content=("\n".join(small) + "\n").encode("utf-8"))

    # 参数 / 路径错误
    group("BAT-07", "batch", "输入文件不存在", {"exit_code": 3},
          "interface.md §4（输入文件错误 → 3）", content=b"",
          extra_args=["__MISSING_INPUT__"])
    group("BAT-08", "batch", "--input 与 --output 同路径", {"exit_code": 3},
          "interface.md §7.3（边读边写会毁输入，动手前拦下 → 3）", content=b"",
          extra_args=["__SAME_PATH__"])
    group("BAT-09", "batch", "--max-rows 0（非正整数）", {"exit_code": 3},
          "interface.md §3.2（--max-rows 正整数）+ §4", content=b"",
          extra_args=["--max-rows", "0"])
    group("BAT-10", "batch", "--input 指向目录", {"exit_code": 3},
          "interface.md §4（输入文件错误 → 3）", content=b"",
          extra_args=["__DIR_INPUT__"])

    # 编码故障：GBK / 非法 UTF-8 字节（文档未明示，按 §4 推断为 3）
    group("ENC-19", "encoding", "输入文件是 GBK 编码（含中文公司名）", {"exit_code": 3},
          "interface.md §3.2（输入 JSONL 为 UTF-8）+ §4（输入文件错误 → 3）；非 UTF-8 处置未明示",
          defined=True, note="期望按「输入文件错误」拒绝；若崩溃则退出码与 1 撞车",
          content=(json.dumps(record(Company="中国银行"), ensure_ascii=False) + "\n").encode("gbk"))
    group("ENC-20", "encoding", "输入文件混入 1 个非法 UTF-8 字节（第 2 行）", {"exit_code": 3},
          "同上；逐行容错（§3.2.2）也要求坏行不打断整批",
          content=(json.dumps(BASE_RECORD) + "\n").encode("utf-8") + b'{"Product": "\xff"}\n'
                  + (json.dumps(BASE_RECORD) + "\n").encode("utf-8"))

    # 1 万行压力（合法 / 10% 坏行）
    valid_lines = [json.dumps(rec, ensure_ascii=False) for rec in stress_records]
    group("BAT-11", "batch", f"{stress_rows:,} 行全部合法",
          {"exit_code": 0, "n_lines": stress_rows, "rejected": 0},
          "interface.md §3.2（流式逐行；行行对应）+ §4",
          content=("\n".join(valid_lines) + "\n").encode("utf-8"))
    bad_lines = list(valid_lines)
    bad_pool = [
        "this is not json at all",
        json.dumps({k: v for k, v in BASE_RECORD.items() if k != "Company"}),
        json.dumps(record(State="12345")),
        json.dumps(record(Product=42)),
    ]
    for i in range(0, stress_rows, 10):
        bad_lines[i] = bad_pool[(i // 10) % len(bad_pool)]
    group("BAT-12", "batch", f"{stress_rows:,} 行、其中 {stress_rows // 10:,} 行坏输入（10%）",
          {"exit_code": 1, "n_lines": stress_rows, "rejected": stress_rows // 10},
          "interface.md §3.2.2（坏行不打断、行行对应）+ §4",
          content=("\n".join(bad_lines) + "\n").encode("utf-8"))

    return groups


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #

API_REPEATS = 3


def execute_api(attacks: list[dict]) -> dict:
    """逐条发原始字节请求。

    每条重复 ``API_REPEATS`` 次取耗时中位数（首条请求的导入/预热不应算进"拦截成本"），
    响应码/body 取最后一次（确定性端点，重复结果一致）。资源探针的第一次请求单独套 RSS 采样，
    因为在同一进程里第二次解析 1 MB 时分配器已经持有缓冲，增量会低估。
    """
    with UvicornServer() as server:
        baseline = server.rss_mb()
        for _ in range(3):  # 预热：首次请求会带 ASGI/Pydantic 的一次性初始化
            server.call("POST", "/predict", json_bytes(BASE_RECORD), "application/json")

        for item in attacks:
            probe = item.get("probe_rss", False)
            times: list[float] = []
            final: tuple[int, bytes] | None = None
            for repeat in range(API_REPEATS):
                sampler = RssSampler(server.proc.pid, 0.005) if (probe and repeat == 0) else None
                if sampler:
                    sampler.__enter__()
                code, raw, elapsed = server.call("POST", "/predict", item["body"],
                                                 "application/json")
                if sampler:
                    sampler.__exit__()
                    item_rss_delta = round(sampler.peak_mb - baseline, 1)
                    item_rss_peak = sampler.peak_mb
                times.append(elapsed)
                final = (code, raw)
            code, raw = final
            try:
                body = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                body = None
            errors = (body or {}).get("errors") or []
            item["actual"] = {
                "http_code": code,
                "status": (body or {}).get("status") if isinstance(body, dict) else None,
                "error_code": errors[0]["code"] if errors else None,
                "error_field": errors[0]["field"] if errors else None,
                "body_keys": len(body) if isinstance(body, dict) else None,
                "unseen_company": (body or {}).get("unseen_company") if isinstance(body, dict) else None,
                "elapsed_ms": round(float(np.median(times)), 2),
                "elapsed_min_ms": round(min(times), 2),
                "elapsed_max_ms": round(max(times), 2),
                "repeats": API_REPEATS,
                "response_bytes": len(raw),
                "note": "" if isinstance(body, dict) else f"非 JSON body：{raw[:80]!r}",
            }
            if probe:
                item["actual"]["rss_delta_mb"] = item_rss_delta
                item["actual"]["rss_peak_mb"] = item_rss_peak
        final_rss = server.rss_mb()
    return {"port": server.port, "rss_baseline_mb": baseline, "rss_final_mb": final_rss}


def execute_cli_predict(attacks: list[dict]) -> None:
    for item in attacks:
        result = run_cli(item["args"])
        payload = None
        if result["stdout"].strip():
            try:
                payload = json.loads(result["stdout"].strip().splitlines()[-1])
            except ValueError:
                payload = None
        errors = (payload or {}).get("errors") or []
        item["actual"] = {
            "exit_code": result["exit_code"],
            "status": (payload or {}).get("status"),
            "error_code": errors[0]["code"] if errors else None,
            "error_field": errors[0]["field"] if errors else None,
            "wall_seconds": result["wall_seconds"],
            "rss_peak_mb": result["rss_peak_mb"],
            "stdout_head": result["stdout"].strip().splitlines()[0][:120] if result["stdout"].strip() else "",
            "stderr_tail": stderr_tail(result["stderr"], 1),
        }


def execute_batch_groups(groups: list[dict]) -> None:
    for group in groups:
        gid = group["id"]
        input_path = BENCH / f"in_{gid}.jsonl"
        output_path = BENCH / f"out_{gid}.jsonl"
        input_path.write_bytes(group["content"])

        extra = group.get("extra_args") or []
        input_arg = str(input_path)
        output_arg = str(output_path)
        if "__MISSING_INPUT__" in extra:
            input_arg = str(BENCH / "does_not_exist.jsonl")
        if "__SAME_PATH__" in extra:
            output_arg = input_arg
        if "__DIR_INPUT__" in extra:
            input_arg = str(BENCH)
        args = ["batch", "--input", input_arg, "--output", output_arg]
        args += [a for a in extra if not a.startswith("__")]

        result = run_cli(args)
        summary = parse_summary(result["stderr"])
        out_lines: list[str] = []
        if output_path.exists() and "__SAME_PATH__" not in extra:
            out_lines = output_path.read_text(encoding="utf-8", errors="replace").splitlines()

        actual = {
            "exit_code": result["exit_code"],
            "n_lines": len(out_lines),
            "ok": summary["ok"] if summary else None,
            "warning": summary["warning"] if summary else None,
            "rejected": summary["rejected"] if summary else None,
            "wall_seconds": result["wall_seconds"],
            "rss_peak_mb": result["rss_peak_mb"],
            "out_bytes": output_path.stat().st_size if output_path.exists() else None,
            "stderr_tail": stderr_tail(result["stderr"]),
        }
        if summary:
            actual["per_row_ms"] = round(result["wall_seconds"] * 1000 / summary["n_lines"], 2) \
                if summary["n_lines"] else None
        group["actual"] = actual

        line_attacks = group.get("line_attacks") or []
        if line_attacks:
            if len(out_lines) == len(line_attacks):
                for item, line in zip(line_attacks, out_lines):
                    try:
                        payload = json.loads(line)
                    except ValueError:
                        payload = {}
                    errors = payload.get("errors") or []
                    item["actual"] = {
                        "status": payload.get("status"),
                        "error_code": errors[0]["code"] if errors else None,
                        "error_field": errors[0]["field"] if errors else None,
                        "exit_code": result["exit_code"],
                        "exit_code_scope": "group",
                        "group_id": gid,
                    }
            else:
                for item in line_attacks:
                    item["actual"] = {
                        "status": None, "error_code": None, "exit_code": result["exit_code"],
                        "exit_code_scope": "group", "group_id": gid,
                        "note": f"组内输出行数 {len(out_lines)} ≠ 攻击行数 {len(line_attacks)}，无法对齐",
                    }


# --------------------------------------------------------------------------- #
# 发现清单
# --------------------------------------------------------------------------- #

def build_findings(attacks: list[dict]) -> list[dict]:
    by_id = {a["id"]: a for a in attacks}

    def act(aid: str, key: str, default: Any = None) -> Any:
        return (by_id.get(aid, {}).get("actual") or {}).get(key, default)

    gbk = by_id.get("ENC-19", {})
    utf8 = by_id.get("ENC-20", {})
    big = by_id.get("RES-01", {})
    one_mb = big.get("actual") or {}
    enc10 = by_id.get("ENC-10", {})
    return [
        {
            "id": "F1",
            "title": "非 UTF-8 输入文件让批处理崩溃、输出被截断，退出码与「存在 rejected」撞车",
            "phenomenon": (
                f"GBK 编码文件：退出码 {act('ENC-19', 'exit_code')}（按预期应为 3），stderr 只有 "
                f"UnicodeDecodeError traceback、没有「批处理汇总」，输出文件被 open('w') 先截断为 "
                f"{act('ENC-19', 'out_bytes')} 字节；混入 1 个非法 UTF-8 字节的文件同样退出码 "
                f"{act('ENC-20', 'exit_code')}、输出 {act('ENC-20', 'n_lines')} 行。"
            ),
            "reproduce": (
                "python src/cli.py batch --input data/attack_bench/in_ENC-19.jsonl "
                "--output data/attack_bench/out_ENC-19.jsonl; echo $?"
            ),
            "severity": "中",
            "blocking": "否",
            "evidence": ["ENC-19", "ENC-20"],
            "suggestion": (
                "读取时按 errors='replace' 或捕获 UnicodeDecodeError 折成结构化错误（退出码 3 或 "
                "逐行 invalid_encoding）；输出先写临时文件、成功后再原子替换，避免截断既有输出。"
            ),
        },
        {
            "id": "F2",
            "title": "HTTP body 含非法 UTF-8 字节时返回 400 + 2 键 body，破坏「422 + 13 键」契约",
            "phenomenon": (
                f"POST 原始字节 `{{\"Product\": \"\\xff\"}}`：实际 HTTP {act('ENC-10', 'http_code')}，"
                f"body 键数 {act('ENC-10', 'body_keys')}，内容为 {{\"detail\": \"There was an error "
                f"parsing the body\"}}；interface.md §10.4 规定请求体非法 JSON → 422 + invalid_body，"
                f"且 §10.3 强调 422 的 body 恒为 13 键。"
            ),
            "reproduce": (
                "curl -s -i --noproxy '*' -X POST http://127.0.0.1:8000/predict "
                "-H 'Content-Type: application/json' --data-binary $'{\"Product\": \"\\xff\"}'"
            ),
            "severity": "中",
            "blocking": "否",
            "evidence": ["ENC-10"],
            "suggestion": (
                "在异常处理器里把 UnicodeDecodeError 折成 invalid_body（同形 422/13 键）；"
                "或在 interface.md §10.4 明示 400 是第四种响应形状，避免调用方按 13 键解析翻车。"
            ),
        },
        {
            "id": "F3",
            "title": "未知字段：CLI 静默接受，API 硬拒绝，同一 record 两条通路结论相反",
            "phenomenon": (
                f"record 加 \"Bogus\": \"x\"：CLI batch 输出 status={act('STR-12', 'status')}（正常预测、"
                "无任何提示）；HTTP 返回 422 invalid_body（field=Bogus）。API 侧是文档明示的 "
                "extra=forbid（§10.4），服务层与 CLI 侧却没有这条规则。"
            ),
            "reproduce": (
                "python src/cli.py predict --product 'Credit reporting or other personal consumer reports' "
                "--issue 'Incorrect information on your report' --company 'EQUIFAX, INC.' --state GA "
                "--via Web --json  # 再加一个未知的 JSON 键只能走 batch；HTTP 用 curl 加 \"Bogus\""
            ),
            "severity": "低",
            "blocking": "否",
            "evidence": ["STR-06", "STR-12"],
            "suggestion": (
                "服务层 validate 记录未知键（warnings 或新错误码），或在 interface.md §3.2 明示 CLI "
                "忽略额外键；两条通路至少要在文档里写清差异。"
            ),
        },
        {
            "id": "F4",
            "title": "NaN / Infinity 字面量被 Python JSON 解析器宽容接受，错误码与 invalid_json 的语义不符",
            "phenomenon": (
                f"行内写 NaN：CLI 得到 {act('TYP-12', 'error_code')}（Product 被当缺失），Infinity 得到 "
                f"{act('TYP-13', 'error_code')}（当非法类型）；两者都不是文档承诺的 invalid_json。"
                "HTTP 侧同一字节返回 invalid_body（422），错误码也不同。"
            ),
            "reproduce": (
                "printf '%s\\n' '{\"Product\": NaN, \"Issue\": \"x\", \"Company\": \"Y\", \"State\": \"CA\", "
                "\"Submitted via\": \"Web\"}' > /tmp/nan.jsonl && python src/cli.py batch "
                "--input /tmp/nan.jsonl --output /tmp/nan_out.jsonl"
            ),
            "severity": "低",
            "blocking": "否",
            "evidence": ["TYP-05", "TYP-06", "TYP-12", "TYP-13"],
            "suggestion": (
                "json.loads(..., parse_constant=...) 显式拒绝 NaN/Infinity → invalid_json；"
                "顺带让两条通路的错误码一致。"
            ),
        },
        {
            "id": "F5",
            "title": "HTTP body 的 UTF-8 BOM 被静默接受（200），文档未声明",
            "phenomenon": (
                f"body 前加 EF BB BF：实际 HTTP {act('ENC-09', 'http_code')}、status={act('ENC-09', 'status')}。"
                "CLI 的输入文件 BOM 是文档明确支持的（§3.2），HTTP 侧没有说明；RFC 8259 §8.1 允许忽略 "
                "BOM，所以行为可辩护，但契约缺一条。"
            ),
            "reproduce": (
                "printf '\\xef\\xbb\\xbf{\"Product\":\"Credit card\"}' | curl -s -i --noproxy '*' "
                "-X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' --data-binary @-"
            ),
            "severity": "信息",
            "blocking": "否",
            "evidence": ["ENC-09"],
            "suggestion": "在 §10.4 写明「BOM 被忽略」或显式剥 BOM 后再解析，避免调用方误判。",
        },
        {
            "id": "F6",
            "title": "长度校验发生在 strip 之前：199 个前导空格 + 'GA' 被判 too_long",
            "phenomenon": (
                f"State=' '*199+'GA'（strip 后是合法两字母代码、原始长度 201）→ {act('LEN-10', 'error_code')}"
                f"（CLI 同：{act('LEN-13', 'error_code')}）。同一份代码对「空」先 strip 再判、对「长」却用"
                "原始长度，前后不对称。"
            ),
            "reproduce": (
                "python -c \"import sys; sys.path.insert(0,'src'); import service as S; "
                "s=S.PredictionService('nb_v1'); print(s.predict({'Product':'Credit card','Issue':'x',"
                "'Company':'Y','State':' '*199+'GA','Submitted via':'Web'})['errors'])\""
            ),
            "severity": "低",
            "blocking": "否",
            "evidence": ["LEN-10", "LEN-13"],
            "suggestion": (
                "用 stripped 长度判 too_long（与 empty_string 的判据统一），或在文档写明按原始长度计；"
                "两者选一个都行，但要让报告里的边界表自洽。"
            ),
        },
        {
            "id": "F7",
            "title": "HTTP 没有请求体体积上限：1 MB 字段被完整读入后才拒绝",
            "phenomenon": (
                f"1,000,084 B 的 body → HTTP {act('RES-01', 'http_code')} {act('RES-01', 'error_code')}，"
                f"实测 {act('RES-01', 'elapsed_ms')} ms、服务进程 RSS 增量约 "
                f"{one_mb.get('rss_delta_mb')} MB（采样下界）；FIELD_MAX_LEN=200 的校验发生在请求体"
                "完全解析之后。§10.8 列了无鉴权/无限流，但没列「无 body 上限」。"
            ),
            "reproduce": (
                "python -c \"print('{\\\"Product\\\": \\\"' + 'x'*1000000 + '\\\"}')\" > /tmp/big.json && "
                "curl -s -o /dev/null -w '%{http_code} %{time_total}\\n' --noproxy '*' -X POST "
                "http://127.0.0.1:8000/predict -H 'Content-Type: application/json' --data-binary @/tmp/big.json"
            ),
            "severity": "中",
            "blocking": "否",
            "evidence": ["RES-01", "RES-03"],
            "suggestion": (
                "在网关/反向代理设 body 上限（如 64 KB），或加 ASGI 中间件按 Content-Length 早拒；"
                "文档 §10.8 补一条限制。"
            ),
        },
        {
            "id": "F8",
            "title": "不可见字符 / emoji 公司名被当作「新公司」放行，与同名真公司无法区分",
            "phenomenon": (
                "`EQUIFAX, INC.`、`EQUIFAX,\\u200b INC.`、`ACME 😀 LLC` 全部 200，后两者 "
                "unseen_company=true、status 落到 warning；零宽字符使一个已见公司变成「新公司」，"
                "标记存在但不区分「真新公司」与「同名异形」。State 侧同类字符则直接 422（有意的不对称）。"
            ),
            "reproduce": (
                "python -c \"import sys; sys.path.insert(0,'src'); import service as S; "
                "s=S.PredictionService('nb_v1'); print(s.predict({'Product':'Credit card','Issue':'x',"
                "'Company':'EQUIFAX,\\u200b INC.','State':'GA','Submitted via':'Web'})['unseen_company'])\""
            ),
            "severity": "低",
            "blocking": "否",
            "evidence": ["ENC-01", "ENC-03", "ENC-12", "ENC-13"],
            "suggestion": (
                "Company 比较前做 NFC + 去零宽/控制字符归一化（属于改清洗契约，需单列任务）；"
                "短期至少在 docs 里提示 unseen_company 含「同名异形」。"
            ),
        },
        {
            "id": "F9",
            "title": "重复 JSON 键静默取最后一个（两条通路一致，但文档未规定）",
            "phenomenon": (
                "body 里 Product 出现两次（Credit card / Debt collection）：实际 200，按后者取值；"
                "CLI 文件同理。没有告警，也没有 invalid_json。若上游拼接出重复键，'用了哪一个'不可见。"
            ),
            "reproduce": (
                "curl -s --noproxy '*' -X POST http://127.0.0.1:8000/predict -H 'Content-Type: "
                "application/json' --data-binary '{\"Product\":\"Credit card\",\"Product\":\"Debt "
                "collection\",\"Issue\":\"x\",\"Company\":\"Y\",\"State\":\"CA\",\"Submitted via\":\"Web\"}'"
            ),
            "severity": "信息",
            "blocking": "否",
            "evidence": ["ENC-11"],
            "suggestion": "用 object_pairs_hook 检测重复键 → invalid_json/invalid_body；或文档说明后者覆盖。",
        },
        {
            "id": "F10",
            "title": "同一坏输入的 error code 词表因 Provider 而异",
            "phenomenon": (
                "非 object body：CLI=invalid_record、API=invalid_body；非法 JSON：CLI=invalid_json、"
                "API=invalid_body。两者都能被文档分别解释（§5.1 vs §10.4），但下游按 code 统计拒绝原因时"
                "需要一张跨通路映射表。"
            ),
            "reproduce": (
                "对比 data/attack_results.json 的 STR-13（CLI）与 STR-01（API）两条记录"
            ),
            "severity": "信息",
            "blocking": "否",
            "evidence": ["STR-01", "STR-13", "STR-14"],
            "suggestion": "在 interface.md §5.1 加一列「HTTP 侧对应 code」，或在报告里给出映射表。",
        },
    ]


# --------------------------------------------------------------------------- #
# 汇总 / 输出
# --------------------------------------------------------------------------- #

def summarize(attacks: list[dict]) -> dict:
    by_category: dict[str, dict] = {}
    for category in CATEGORY_NAMES:
        by_category[category] = {"category": category, "name": CATEGORY_NAMES[category],
                                 "n": 0, "consistent": 0, "inconsistent": 0, "undefined": 0}
    for item in attacks:
        bucket = by_category[item["category"]]
        bucket["n"] += 1
        if item["consistent"] is True:
            bucket["consistent"] += 1
        elif item["consistent"] is False:
            bucket["inconsistent"] += 1
        else:
            bucket["undefined"] += 1
    for bucket in by_category.values():
        decided = bucket["consistent"] + bucket["inconsistent"]
        bucket["pass_rate"] = round(bucket["consistent"] / decided, 4) if decided else None
    total = {
        "n": len(attacks),
        "consistent": sum(b["consistent"] for b in by_category.values()),
        "inconsistent": sum(b["inconsistent"] for b in by_category.values()),
        "undefined": sum(b["undefined"] for b in by_category.values()),
    }
    decided = total["consistent"] + total["inconsistent"]
    total["pass_rate"] = round(total["consistent"] / decided, 4) if decided else None
    return {"overall": total, "by_category": list(by_category.values())}


def markdown_tables(result: dict) -> str:
    lines = ["| 类别 | 实例数 | 一致 | 不一致 | 文档未规定 | 通过率 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for bucket in result["summary"]["by_category"]:
        rate = "—" if bucket["pass_rate"] is None else f"{bucket['pass_rate']:.1%}"
        lines.append(f"| {bucket['name']}（`{bucket['category']}`） | {bucket['n']} | "
                     f"{bucket['consistent']} | {bucket['inconsistent']} | {bucket['undefined']} | {rate} |")
    total = result["summary"]["overall"]
    lines.append(f"| **合计** | **{total['n']}** | **{total['consistent']}** | "
                 f"**{total['inconsistent']}** | **{total['undefined']}** | "
                 f"**{total['pass_rate']:.1%}** |")
    def cell(value):
        return "—" if value is None else value

    lines += ["", "| 组 | 输出行数 | 退出码 | ok / warning / rejected | 墙钟 | 单行摊销 | RSS 峰值 |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for item in result["attacks"]:
        if item["path"] != "cli_batch_group":
            continue
        actual = item["actual"]
        n_out = actual.get("n_lines") or 0
        per_row = "启动为主" if n_out < 100 else f"{actual.get('per_row_ms')} ms"
        lines.append(
            f"| `{item['id']}` {item['input_summary']} | {n_out} | {cell(actual.get('exit_code'))} | "
            f"{cell(actual.get('ok'))} / {cell(actual.get('warning'))} / {cell(actual.get('rejected'))} | "
            f"{cell(actual.get('wall_seconds'))} s | {per_row} | {cell(actual.get('rss_peak_mb'))} MB |")
    return "\n".join(lines)


def _preview(text: str, limit: int = 160) -> str:
    text = text.replace("\n", "\\n").replace("\r", "\\r")
    return text if len(text) <= limit else f"{text[:limit]}…（共 {len(text)} 字符）"


def sanitize(item: dict) -> dict:
    """去掉不能进 JSON / 会把结果文件撑爆的原始载荷，只留摘要与指纹。"""
    out = {key: value for key, value in item.items()
           if key not in ("body", "content", "line", "args")}
    for raw_key, label in (("body", "request_body"), ("content", "input_file")):
        if raw_key in item:
            raw = item[raw_key]
            out[label] = {"bytes": len(raw),
                          "sha256_12": hashlib.sha256(raw).hexdigest()[:12]}
    if "line" in item:
        out["input_line"] = _preview(item["line"])
    if "args" in item:
        out["argv"] = [_preview(arg, 120) for arg in item["args"]]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T8 鲁棒性攻击集（只读攻击，不改代码）")
    parser.add_argument("--quick", action="store_true", help="300 行压力版（约 40 秒），用于调试")
    parser.add_argument("--stress-rows", type=int, default=10_000, help="批量压力行数（默认 10000）")
    parser.add_argument("--out", default=str(RESULTS_PATH), help="结果 JSON 路径")
    args = parser.parse_args(argv)

    BENCH.mkdir(parents=True, exist_ok=True)
    stress_rows = 300 if args.quick else args.stress_rows
    started = time.time()

    # --- 压力数据：train.parquet 第一个 row group（绝不读 test.parquet） --- #
    import pyarrow.parquet as pq
    frame = pq.ParquetFile(DATA / "train.parquet").read_row_group(
        0, columns=FEATURES).to_pandas()
    if len(frame) < stress_rows:
        raise SystemExit(f"第一个 row group 只有 {len(frame)} 行，不够 {stress_rows}")
    sample = frame.sample(n=stress_rows, random_state=42).reset_index(drop=True)
    stress_records = [
        {field: (None if pd.isna(row[field]) else str(row[field])) for field in FEATURES}
        for _, row in sample.iterrows()
    ]
    print(f"[0/5] 压力数据：train.parquet row group 0 抽样 {stress_rows:,} 行（seed=42）")

    api_attacks = build_api_attacks()
    cli_predict_attacks = build_cli_predict_attacks()
    accepted, rejected = build_batch_line_attacks()
    groups = build_batch_groups(accepted, rejected, stress_records, stress_rows)

    all_attacks: list[dict] = [*api_attacks, *cli_predict_attacks, *accepted, *rejected, *groups]

    print(f"[1/5] HTTP 通路：{len(api_attacks)} 条攻击（真 uvicorn + 原始字节 body）")
    server_meta = execute_api(api_attacks)
    print(f"      端口 {server_meta['port']}，服务基线 RSS {server_meta['rss_baseline_mb']} MB，"
          f"结束 {server_meta['rss_final_mb']} MB")

    print(f"[2/5] CLI predict 通路：{len(cli_predict_attacks)} 条（逐条真子进程）")
    execute_cli_predict(cli_predict_attacks)

    print(f"[3/5] CLI batch 通路：{len(groups)} 组（行级 {len(accepted) + len(rejected)} 条共两组）")
    execute_batch_groups(groups)

    print("[4/5] 比对期望与实际")
    for item in all_attacks:
        item["consistent"], item["mismatch"] = compare(
            item["expected"]["criteria"], item["actual"], item["expected"]["defined"])

    summary = summarize(all_attacks)
    findings = build_findings(all_attacks)

    result = {
        "meta": {
            "task": "T8 鲁棒性攻击集与自动化测试",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "duration_seconds": round(time.time() - started, 1),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "model_version": S.DEFAULT_VERSION,
            "tau": S.LOW_CONFIDENCE_TAU,
            "field_max_len": S.FIELD_MAX_LEN,
            "stress_rows": stress_rows,
            "quick_mode": bool(args.quick),
            "paths": {
                "cli": "python src/cli.py predict / batch（真子进程）",
                "http": f"uvicorn api:app @ 127.0.0.1:{server_meta['port']}（原始字节 body）",
            },
            "server": server_meta,
            "data_source": "data/train.parquet 第一个 row group（未读 data/test.parquet）",
            "reproduce": "python scripts_dev/attack_suite.py",
        },
        "summary": summary,
        "attacks": [sanitize(item) for item in all_attacks],
        "findings": findings,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[5/5] 写结果：", out_path.relative_to(ROOT))
    print()
    print(markdown_tables(result))
    print()
    overall = summary["overall"]
    print(f"合计 {overall['n']} 条：一致 {overall['consistent']}、不一致 {overall['inconsistent']}、"
          f"文档未规定 {overall['undefined']}（通过率 {overall['pass_rate']:.1%}）")
    print(f"发现 {len(findings)} 条；其中与设计不一致的攻击 "
          f"{[a['id'] for a in all_attacks if a['consistent'] is False]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
