#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T12 三个端到端演示场景——一键重跑 + 关键结果断言（真实运行系统，不回放旧结果）。

运行::

    C:/Users/ASUS/anaconda3/python.exe demo/run_all.py

它做四件事：

1. 用 **真实 CLI 子进程** 跑场景 1（正常成功）、场景 3a（畸形拒绝）、场景 3b（坏编码 batch
   + 修正后重跑）；用 **真实 uvicorn 服务 + curl** 跑场景 2（warning + unseen_company）与
   场景 3a 的 API 422 分支。所有 stdout/stderr 由子进程捕获后原样写入 ``demo/logs/*.txt``，
   命令与退出码一并记录——是实录，不是手编。
2. 每个场景的关键结果（退出码 / status / 字段 / 输出文件是否保留）都做断言，任一项不满足
   立即以非 0 退出，把演示变成可回归的冒烟测试。
3. 汇总 ``demo/results.json``（供图 24 与文档取数）。
4. 调用 ``scripts_dev/make_demo_figs.py`` 生成 ``figures/fig24_*``（报告素材）。

从不读取 ``data/test.parquet``；不修改 ``src/`` / ``tests/`` / ``models/``。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = r"C:\Users\ASUS\anaconda3\python.exe"  # 任务要求：所有命令显式使用此解释器
DEMO = ROOT / "demo"
INPUT = DEMO / "inputs"
OUTPUT = DEMO / "outputs"
LOGS = DEMO / "logs"
RESULTS = DEMO / "results.json"
FIG_SCRIPT = ROOT / "scripts_dev" / "make_demo_figs.py"

CHECKS: list[dict] = []


def _check(name: str, ok: bool, expected: str, actual: str) -> None:
    CHECKS.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name} | 预期={expected} | 实际={actual}")


def _cmd_str(cmd: list[str]) -> str:
    return " ".join(f'"{a}"' if " " in a else a for a in cmd)


def _record(name: str, cmd: list[str], *, cwd: Path = ROOT,
            timeout: int = 180) -> tuple[subprocess.CompletedProcess, float]:
    """真实执行一条命令，把命令 / 退出码 / 完整 stdout+stderr 原样写入日志。"""
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    elapsed = time.perf_counter() - t0
    text = (
        f"$ {_cmd_str(cmd)}\n"
        f"# cwd={cwd}\n"
        f"# exit_code={proc.returncode}\n"
        f"# elapsed_seconds={elapsed:.3f}\n"
        f"----- stdout -----\n{proc.stdout}"
        f"----- stderr -----\n{proc.stderr}"
    )
    (LOGS / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"[record] {name} -> exit={proc.returncode} ({elapsed:.2f}s)")
    return proc, elapsed


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _curl(url: str, method: str = "GET", body_file: Path | None = None) -> tuple[int, str, str]:
    """用 curl 发真实 HTTP 请求；返回 (http_code, body, 记录的命令文本)。"""
    cmd = ["curl", "-sS", "-X", method, url]
    if body_file is not None:
        cmd += ["-H", "Content-Type: application/json", "--data-binary", f"@{body_file}"]
    cmd += ["-w", "\n__HTTP_CODE__%{http_code}"]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=60)
    raw = proc.stdout
    marker = "__HTTP_CODE__"
    if marker in raw:
        body, code_txt = raw.rsplit(marker, 1)
        try:
            code = int(code_txt.strip())
        except ValueError:
            code = -1
    else:
        body, code = raw, -1
    if proc.stderr.strip():
        body += f"\n[curl stderr] {proc.stderr.strip()}"
    return code, body.strip(), _cmd_str(cmd)


def _start_server(port: int) -> tuple[subprocess.Popen, object]:
    cmd = [PY, "-m", "uvicorn", "api:app", "--app-dir", "src",
           "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"]
    log_handle = (LOGS / "api_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_handle,
                            stderr=subprocess.STDOUT)
    deadline = time.time() + 40
    last = None
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        try:
            code, body, _ = _curl(f"http://127.0.0.1:{port}/health")
            last = (code, body)
            if code == 200:
                return proc, log_handle
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"uvicorn 未能在 {port} 就绪；最后 /health={last}，日志见 demo/logs/api_server.log")


def _json_body(body: str) -> dict:
    """curl 返回体里可能混进 curl stderr 文本；截取第一个 JSON 对象。"""
    start = body.find("{")
    if start < 0:
        raise ValueError(f"响应不是 JSON：{body[:200]}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(body)):
        ch = body[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(body[start:i + 1])
    raise ValueError("响应 JSON 未闭合")


def main() -> int:
    for d in (INPUT, OUTPUT, LOGS):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("T12 端到端演示一键重跑（真实 CLI + 真实 uvicorn + 真实 curl）")
    print("=" * 72)

    # ---- 构造坏编码 batch 输入（GBK 字节，非合法 UTF-8）------------------ #
    bad_record = {"Product": "Debt collection", "Issue": "False statements or representation",
                  "Company": "中国银行", "State": "CA", "Submitted via": "Web"}
    bad_input = INPUT / "s3b_bad_encoding.jsonl"
    bad_input.write_bytes((json.dumps(bad_record, ensure_ascii=False) + "\n").encode("gbk"))
    print(f"[prepare] 生成坏编码输入 {bad_input.name}（GBK 字节 {bad_input.stat().st_size} B）")

    result: dict = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": PY,
            "interpreter_explicit": True,
            "test_parquet_read": False,
            "note": "全部场景由 demo/run_all.py 真实运行系统产生；日志见 demo/logs/。",
        },
        "scenarios": {},
    }

    # ---- 场景 1：正常成功（CLI）----------------------------------------- #
    print("\n[场景 1] 正常成功 · CLI 单条预测")
    rec1 = json.loads((INPUT / "s1_normal.json").read_text(encoding="utf-8"))
    cli1 = [PY, "src/cli.py", "predict",
            "--product", rec1["Product"], "--issue", rec1["Issue"],
            "--company", rec1["Company"], "--state", rec1["State"],
            "--via", rec1["Submitted via"], "--json"]
    p1, t1 = _record("s1_cli_predict_json", cli1)
    o1 = _json_body(p1.stdout)
    _check("S1 退出码=0", p1.returncode == 0, "0", str(p1.returncode))
    _check("S1 status=ok", o1.get("status") == "ok", "ok", str(o1.get("status")))
    _check("S1 tier=high", (o1.get("confidence") or {}).get("tier") == "high",
           "high", str((o1.get("confidence") or {}).get("tier")))
    _check("S1 unseen_company=false", o1.get("unseen_company") is False,
           "false", str(o1.get("unseen_company")))
    # 人类可读格式（展示概率表 + 置信度说明）
    cli1h = [a for a in cli1 if a != "--json"]
    p1h, _ = _record("s1_cli_predict_human", cli1h)
    _check("S1 人类可读输出含概率表", "概率（按 classes 顺序" in p1h.stdout,
           "含概率表", "含" if "概率（按 classes 顺序" in p1h.stdout else "缺")
    result["scenarios"]["s1"] = {
        "path": "CLI", "input": rec1, "status": o1.get("status"),
        "prediction": o1.get("prediction"), "probabilities": o1.get("probabilities"),
        "confidence": o1.get("confidence"), "unseen_company": o1.get("unseen_company"),
        "needs_review": o1.get("needs_review"), "exit_code": p1.returncode,
        "stdout": p1.stdout, "human_stdout": p1h.stdout, "seconds": t1,
    }

    # ---- 启动真实 uvicorn 服务 ------------------------------------------ #
    print("\n[准备] 启动真实 uvicorn 服务")
    port = _free_port()
    server, log_handle = _start_server(port)
    base = f"http://127.0.0.1:{port}"
    print(f"[server] pid={server.pid} url={base}（就绪检查通过）")
    try:
        # ---- 场景 2：困难但有效（API warning + unseen_company）----------- #
        print("\n[场景 2] 困难但有效 · API /predict（warning + unseen_company）")
        code_h, body_h, cmd_h = _curl(f"{base}/health")
        (LOGS / "s2_api_health.txt").write_text(
            f"$ {cmd_h}\n# exit_code(curl)=0\n# http_code={code_h}\n----- body -----\n{body_h}\n",
            encoding="utf-8")
        _check("S2 /health=200", code_h == 200, "200", str(code_h))

        body2 = INPUT / "s2_warning_unseen.json"
        code2, raw2, cmd2 = _curl(f"{base}/predict", "POST", body2)
        o2 = _json_body(raw2)
        (LOGS / "s2_api_predict.txt").write_text(
            f"$ {cmd2}\n# http_code={code2}\n----- body -----\n{raw2}\n", encoding="utf-8")
        _check("S2 HTTP=200", code2 == 200, "200", str(code2))
        _check("S2 status=warning", o2.get("status") == "warning", "warning", str(o2.get("status")))
        _check("S2 unseen_company=true", o2.get("unseen_company") is True,
               "true", str(o2.get("unseen_company")))
        _check("S2 needs_review=true", o2.get("needs_review") is True,
               "true", str(o2.get("needs_review")))
        _check("S2 tier=low", (o2.get("confidence") or {}).get("tier") == "low",
               "low", str((o2.get("confidence") or {}).get("tier")))
        warnings2 = o2.get("warnings") or []
        _check("S2 含未见值披露", any("训练期未出现" in w for w in warnings2),
               "含未见值警告", "含" if any("训练期未出现" in w for w in warnings2) else "缺")
        _check("S2 含人工复核建议", any("建议人工复核" in w for w in warnings2),
               "含复核建议", "含" if any("建议人工复核" in w for w in warnings2) else "缺")
        result["scenarios"]["s2"] = {
            "path": "API", "http_code": code2, "input": json.loads(body2.read_text(encoding="utf-8")),
            "status": o2.get("status"), "prediction": o2.get("prediction"),
            "probabilities": o2.get("probabilities"), "confidence": o2.get("confidence"),
            "unseen_company": o2.get("unseen_company"), "unseen_fields": o2.get("unseen_fields"),
            "needs_review": o2.get("needs_review"), "warnings": warnings2, "raw_body": raw2,
        }

        # ---- 场景 3a(b)：API 畸形输入 422 -------------------------------- #
        print("\n[场景 3a-API] 畸形输入 · API /predict（HTTP 422）")
        body3 = INPUT / "s3a_malformed.json"
        code3, raw3, cmd3 = _curl(f"{base}/predict", "POST", body3)
        o3 = _json_body(raw3)
        (LOGS / "s3a_api_predict.txt").write_text(
            f"$ {cmd3}\n# http_code={code3}\n----- body -----\n{raw3}\n", encoding="utf-8")
        err_codes3 = [e.get("code") for e in (o3.get("errors") or [])]
        _check("S3a-API HTTP=422", code3 == 422, "422", str(code3))
        _check("S3a-API status=rejected", o3.get("status") == "rejected",
               "rejected", str(o3.get("status")))
        _check("S3a-API 含 invalid_format+missing_field",
               "invalid_format" in err_codes3 and "missing_field" in err_codes3,
               "invalid_format,missing_field", ",".join(str(x) for x in err_codes3))
        result["scenarios"]["s3a_api"] = {
            "path": "API", "http_code": code3, "status": o3.get("status"),
            "error_codes": err_codes3, "errors": o3.get("errors"), "raw_body": raw3,
        }
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        log_handle.close()
        print(f"[server] 已停止 pid={server.pid}")

    # ---- 场景 3a(a)：CLI 畸形输入 exit 1 -------------------------------- #
    print("\n[场景 3a-CLI] 畸形输入 · CLI predict（退出码 1）")
    rec3 = json.loads((INPUT / "s3a_malformed.json").read_text(encoding="utf-8"))
    cli3 = [PY, "src/cli.py", "predict",
            "--product", rec3["Product"], "--issue", rec3["Issue"],
            "--company", rec3["Company"], "--state", rec3["State"], "--json"]
    p3, _ = _record("s3a_cli_predict", cli3)
    o3c = _json_body(p3.stdout)
    err_codes3c = [e.get("code") for e in (o3c.get("errors") or [])]
    _check("S3a-CLI 退出码=1", p3.returncode == 1, "1", str(p3.returncode))
    _check("S3a-CLI status=rejected", o3c.get("status") == "rejected",
           "rejected", str(o3c.get("status")))
    _check("S3a-CLI 含 invalid_format+missing_field",
           "invalid_format" in err_codes3c and "missing_field" in err_codes3c,
           "invalid_format,missing_field", ",".join(str(x) for x in err_codes3c))
    result["scenarios"]["s3a_cli"] = {
        "path": "CLI", "exit_code": p3.returncode, "status": o3c.get("status"),
        "error_codes": err_codes3c, "errors": o3c.get("errors"), "stdout": p3.stdout,
    }

    # ---- 场景 3b：坏编码 batch exit 3 且已有输出不被截断 ----------------- #
    print("\n[场景 3b] 坏编码 batch · 退出码 3 + 已有输出不被截断")
    sentinel = "# SENTINEL: this line must survive a rejected batch\n" + json.dumps({
        "status": "ok", "note": "pre-existing content"}, ensure_ascii=False) + "\n"
    out_bad = OUTPUT / "s3b_batch_output.jsonl"
    out_bad.write_text(sentinel, encoding="utf-8")
    before = out_bad.read_bytes()
    cli_bad = [PY, "src/cli.py", "batch", "--input", str(bad_input.relative_to(ROOT)),
               "--output", str(out_bad.relative_to(ROOT))]
    pb, _ = _record("s3b_batch_bad_encoding", cli_bad)
    after = out_bad.read_bytes()
    _check("S3b 坏编码退出码=3", pb.returncode == 3, "3", str(pb.returncode))
    _check("S3b 已有输出未被截断", after == before, "字节完全一致",
           "一致" if after == before else "已改变")
    _check("S3b stderr 指明编码非法", "编码非法" in pb.stderr,
           "含编码非法", "含" if "编码非法" in pb.stderr else "缺")
    result["scenarios"]["s3b_bad"] = {
        "path": "CLI", "exit_code": pb.returncode, "output_unchanged": after == before,
        "stderr": pb.stderr, "input_bytes": bad_input.stat().st_size,
    }

    # ---- 场景 3b 恢复：修正输入后重跑成功 ------------------------------- #
    print("\n[场景 3b-恢复] 修正输入 · 重跑 batch 成功")
    recovery_in = INPUT / "s3b_recovery.jsonl"
    out_ok = OUTPUT / "s3b_batch_recovered.jsonl"
    cli_ok = [PY, "src/cli.py", "batch", "--input", str(recovery_in.relative_to(ROOT)),
              "--output", str(out_ok.relative_to(ROOT))]
    pok, tok = _record("s3b_batch_recovered", cli_ok)
    lines = [json.loads(x) for x in out_ok.read_text(encoding="utf-8").splitlines() if x.strip()]
    n_rejected = sum(1 for x in lines if x.get("status") == "rejected")
    n_in = sum(1 for x in recovery_in.read_text(encoding="utf-8").splitlines() if x.strip())
    _check("S3b-恢复 退出码=0", pok.returncode == 0, "0", str(pok.returncode))
    _check("S3b-恢复 输出行数=输入行数", len(lines) == n_in, str(n_in), str(len(lines)))
    _check("S3b-恢复 无 rejected", n_rejected == 0, "0", str(n_rejected))
    result["scenarios"]["s3b_recovered"] = {
        "path": "CLI", "exit_code": pok.returncode, "rows_in": n_in, "rows_out": len(lines),
        "statuses": [x.get("status") for x in lines], "seconds": tok,
        "stderr": pok.stderr,
    }

    # ---- 汇总 + 生成图 --------------------------------------------------- #
    total = len(CHECKS)
    passed = sum(1 for c in CHECKS if c["ok"])
    result["checks"] = CHECKS
    result["summary"] = {
        "total_checks": total, "passed": passed, "failed": total - passed,
        "all_pass": passed == total,
    }
    RESULTS.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"断言汇总：{passed}/{total} PASS" + ("" if passed == total else " —— 存在 FAIL"))
    print(f"结果 JSON：{RESULTS.relative_to(ROOT)}")
    print("=" * 72)

    # 图 24 由 scripts_dev 中的脚本生成（报告证据要求）
    if FIG_SCRIPT.exists():
        print("\n[figure] 生成图 24 ...")
        pf = subprocess.run([PY, str(FIG_SCRIPT)], cwd=str(ROOT), capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=120)
        print(pf.stdout.strip() or pf.stderr.strip())
        if pf.returncode != 0:
            print("[figure] 生成失败，见上方输出", file=sys.stderr)
            return 2

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
