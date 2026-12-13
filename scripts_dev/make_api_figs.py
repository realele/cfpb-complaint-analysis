#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T6 证据：HTTP API 的请求-响应路径图 + 契约矩阵 + 实测耗时（全部数字来自真实运行）。

回答两个具体问题（作业要求"每张图回答一个具体问题"）：

  图 15  ``figures/fig15_api_call_path.png``
         **一次 ``POST /predict`` 从 socket 到响应经过哪些层，薄封装在服务层之外多花了多少时间？**
         左图：按层画出调用链（客户端 → uvicorn/ASGI → FastAPI 路由 + Pydantic → 服务层
         ``predict`` → ``JSONResponse``），并把"哪些 HTTP 码在哪一层产生"标在图上；右图：同一份
         产物下，直连 ``service.predict`` 与四个 HTTP 场景的实测中位耗时并列对比，两者的差就是
         "薄封装成本"（ASGI 分发 + 请求体解析 + JSON 序列化 + 回环）。
         为什么关心：薄封装的价值全在"不引入第二份判断"，代价全在这个差值上。差值小 → 说"HTTP
         这层几乎是免费的"有据；差值大 → 就得承认"HTTP 不是 CLI 的等价替代"。

  契约矩阵  ``data/api_contract_matrix.csv``
         **三个端点 × 每个场景 → 实际 HTTP 码 / 响应键数 / 错误码是什么？**
         做法：对真实运行的服务逐个发请求，把**响应本身**的 http 码、``status``、键数、错误码
         记下来（不是照文档抄）。``docs/interface.md`` §10.3 的对照表由这份 CSV 转写。

  耗时表  ``data/api_latency.csv``
         每个目标（直连服务层 / 四个 HTTP 场景）的 n / 中位 / 均值 / p95 / 最小 / 最大，单位 ms。

纪律：只读 ``models/`` 与 ``data/train.parquet``（**不读 test.parquet**，禁止事项）；不重训；
不改任何阈值；服务用真实 uvicorn 子进程起一次、测完在 ``finally`` 里关掉（不留后台进程）。

运行::

    python scripts_dev/make_api_figs.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import service as S  # noqa: E402

HOST = "127.0.0.1"
PORT = 8079
BASE = f"http://{HOST}:{PORT}"
REPEATS = 200          # 每个场景的测量次数
WARMUP = 20            # 预热次数（不进入统计）

CLASSES = ["Closed with explanation", "Closed with non-monetary relief",
           "Closed with monetary relief"]

OK_RECORD = {
    "Product": "Credit reporting or other personal consumer reports",
    "Issue": "Incorrect information on your report",
    "Company": "EQUIFAX, INC.",
    "State": "GA",
    "Submitted via": "Web",
}
LOW_CONF_RECORD = {
    "Product": "Credit card",
    "Issue": "Getting a credit card",
    "Company": "Bread Financial Holdings, Inc.",
    "State": "PA",
    "Submitted via": "Web",
}

# 契约矩阵的场景表：(端点, 场景名, 请求方式, 说明)
SCENARIOS = [
    ("/predict", "ok：5 字段齐全", "json", OK_RECORD),
    ("/predict", "warning：低置信度 + monetary 披露", "json", LOW_CONF_RECORD),
    ("/predict", "rejected：只给 Product（缺 4 个字段）", "json", {"Product": "Credit card"}),
    ("/predict", "rejected：State 形态非法（'12345'）", "json", {**OK_RECORD, "State": "12345"}),
    ("/predict", "rejected：State 是空字符串", "json", {**OK_RECORD, "State": "  "}),
    ("/predict", "rejected：Product = null", "json", {**OK_RECORD, "Product": None}),
    ("/predict", "rejected：Product 是数字 42", "json", {**OK_RECORD, "Product": 42}),
    ("/predict", "rejected：未知额外字段", "json", {**OK_RECORD, "Bogus": "x"}),
    ("/predict", "rejected：body 是数组", "json", [1, 2, 3]),
    ("/predict", "rejected：非法 JSON", "raw", b'{"Product": "Credit card"'),
    ("/health", "就绪", "none", None),
    ("/version", "产物自述", "none", None),
]


# --------------------------------------------------------------------------- #
# 0. 起服务（真实 uvicorn 子进程）
# --------------------------------------------------------------------------- #

def make_client(**kwargs) -> httpx.Client:
    """本地回环客户端：**trust_env=False**，绕开环境里的 HTTP_PROXY。

    这不是洁癖，是踩过的坑：本机 shell 里有 ``HTTP_PROXY=http://127.0.0.1:57918``（工具链的
    出网代理），``httpx`` 默认 ``trust_env=True`` 会把 ``127.0.0.1:8079`` 的请求也发给它，
    于是拿到一堆代理返回的 404（``{"detail": "Not Found"}``，1 个键）而服务端日志里根本没有
    这些请求。关掉 env 代理后所有请求直连本机服务。
    """
    return httpx.Client(base_url=BASE, timeout=30.0, trust_env=False, **kwargs)


def start_server() -> tuple[subprocess.Popen, float]:
    """起 uvicorn 子进程，轮询 /health 直到 200，返回 (进程, 启动秒数)。"""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--app-dir", str(SRC),
         "--host", HOST, "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.perf_counter() + 90
    with httpx.Client(timeout=2.0, trust_env=False) as probe:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"uvicorn 提前退出（退出码 {proc.returncode}）")
            try:
                if probe.get(f"{BASE}/health").status_code == 200:
                    return proc, time.perf_counter() - t0
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
    proc.terminate()
    raise SystemExit("uvicorn 90 秒内未就绪")


def stop_server(proc: subprocess.Popen) -> None:
    """收工：先 terminate，10 秒不走再 kill，并等它真的退出（不留后台进程）。"""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - 正常不会走到
        proc.kill()
        proc.wait(timeout=10)


# --------------------------------------------------------------------------- #
# 1. 契约矩阵（真发请求，读响应本身）
# --------------------------------------------------------------------------- #

def contract_matrix(client: httpx.Client) -> list[dict]:
    rows = []
    for path, scenario, kind, body in SCENARIOS:
        if kind == "json":
            resp = client.post(path, json=body) if path == "/predict" else client.get(path)
        elif kind == "raw":
            resp = client.post(path, content=body,
                               headers={"content-type": "application/json"})
        else:
            resp = client.get(path)
        payload = resp.json()
        error_codes = sorted({e["code"] for e in payload.get("errors", [])})
        rows.append({
            "endpoint": path,
            "scenario": scenario,
            "method": resp.request.method,
            "http_code": resp.status_code,
            "status_field": payload.get("status", ""),
            "n_keys": len(payload),
            "error_codes": ",".join(error_codes),
            "response_keys": "|".join(payload.keys()),
        })
        print(f"  {resp.request.method:<4} {path:<9} {resp.status_code}  "
              f"{len(payload):>2} 键  status={payload.get('status')!r:<12} "
              f"errors={','.join(error_codes) or '-'}   ← {scenario}")
    return rows


# --------------------------------------------------------------------------- #
# 2. 耗时实测
# --------------------------------------------------------------------------- #

def timed(client: httpx.Client, method: str, path: str, *, json_body=None,
          content=None, headers=None, n: int = REPEATS) -> dict:
    """发 n 次请求，返回统计量（ms）。先预热 WARMUP 次，避免把首次连接/导入算进中位数。"""
    kwargs: dict = {}
    if json_body is not None:
        kwargs["json"] = json_body
    if content is not None:
        kwargs["content"] = content
        kwargs["headers"] = headers

    for _ in range(WARMUP):
        client.request(method, path, **kwargs)

    times = []
    codes = set()
    for _ in range(n):
        t0 = time.perf_counter()
        resp = client.request(method, path, **kwargs)
        times.append((time.perf_counter() - t0) * 1000.0)
        codes.add(resp.status_code)
    arr = np.array(times)
    return {
        "n": n,
        "http_code": "/".join(str(c) for c in sorted(codes)),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def measure_direct(n: int = REPEATS) -> dict:
    """直连服务层：同一台机器、同一份产物、同一进程内调用 predict（不含任何 HTTP）。"""
    svc = S.PredictionService("nb_v1", models_dir=ROOT / "models")
    for _ in range(WARMUP):
        svc.predict(OK_RECORD)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        svc.predict(OK_RECORD)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "n": n, "http_code": "-",
        "median_ms": float(np.median(arr)), "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()), "max_ms": float(arr.max()),
    }


def latency_table(client: httpx.Client) -> list[dict]:
    rows = []
    direct = measure_direct()
    rows.append({"target": "service.predict（直连，无 HTTP）", "endpoint": "-",
                 "scenario": "ok（5 字段齐全）", **direct})
    print(f"  直连 service.predict  {direct['median_ms']:.2f} ms")

    specs = [
        ("POST /predict", "/predict", "ok（200）", dict(method="POST", json_body=OK_RECORD)),
        ("POST /predict", "/predict", "rejected（422，State 形态非法）",
         dict(method="POST", json_body={**OK_RECORD, "State": "12345"})),
        ("POST /predict", "/predict", "请求体错误（422，非法 JSON）",
         dict(method="POST", content=b'{"Product": "Credit card"',
              headers={"content-type": "application/json"})),
        ("GET /health", "/health", "就绪（200）", dict(method="GET")),
        ("GET /version", "/version", "产物自述（200）", dict(method="GET")),
    ]
    for target, path, scenario, kwargs in specs:
        stats = timed(client, path=path, **kwargs)
        rows.append({"target": target, "endpoint": path, "scenario": scenario, **stats})
        print(f"  {target:<14} {scenario:<28} {stats['median_ms']:7.2f} ms "
              f"(p95 {stats['p95_ms']:6.2f}, code {stats['http_code']})")
    return rows


# --------------------------------------------------------------------------- #
# 3. 图 15
# --------------------------------------------------------------------------- #

def draw_path_panel(ax, latency: dict) -> None:
    """左图：调用链分层示意（自上而下：客户端 → 服务 → 响应），标出哪些码在哪一层产生。"""
    ax.set_xlim(-0.6, 12.8)
    ax.set_ylim(0, 10)
    ax.axis("off")

    direct = latency["direct"]["median_ms"]
    ok_http = latency["predict_ok"]["median_ms"]
    overhead = ok_http - direct

    layers = [
        ("HTTP 客户端（curl / httpx）", "#eef2f5", "#9db2bf"),
        ("uvicorn · ASGI server（单进程、无鉴权、无限流）", "#eef2f5", "#9db2bf"),
        ("FastAPI 路由 + Pydantic 请求体校验\n"
         "非法 JSON / 非 object / 未知字段 / 类型错 → 422", "#eaf1e8", "#7d9d6f"),
        ("service.PredictionService.predict\n校验 · 弃权 · 披露 —— 唯一预测路径", "#f6ece2", "#b5894a"),
        ("JSONResponse（ensure_ascii=False → UTF-8）", "#eaf1e8", "#7d9d6f"),
        ("响应：200（ok / warning）或 422（rejected）\nbody = 服务层 13 键 dict，原样透传", "#eef2f5", "#9db2bf"),
    ]
    heights = [0.9, 0.9, 1.4, 1.4, 0.9, 1.2]
    gap = 0.45
    x0, width = 0.75, 5.45
    y = 9.25
    centers = []
    for (text, face, edge), h in zip(layers, heights):
        ax.add_patch(FancyBboxPatch((x0, y - h), width, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    linewidth=1.0, facecolor=face, edgecolor=edge))
        ax.text(x0 + width / 2, y - h / 2, text, ha="center", va="center", fontsize=8.0,
                color="#1f2a30", linespacing=1.45)
        centers.append(y - h / 2)
        y -= h + gap

    for upper, lower in zip(centers[:-1], centers[1:]):
        ax.add_patch(FancyArrowPatch((x0 + width / 2, upper - 0.52), (x0 + width / 2, lower + 0.62),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color="#5b6b73", linewidth=0.9))

    # 实测数字：贴着"服务层"那一格，说明薄封装的代价
    ax.plot([x0 + width, 6.9], [centers[3], centers[3]],
            color="#8a8a8a", lw=0.8, ls=":")
    ax.text(7.0, centers[3],
            f"直连 predict 中位 {direct:.1f} ms\n"
            f"HTTP 端到端中位 {ok_http:.1f} ms\n"
            f"差值 {overhead:.1f} ms（{overhead / ok_http:.0%} 的端到端耗时）\n"
            f"= ASGI 分发 + 请求体解析 + JSON 序列化 + 回环",
            fontsize=7.5, color="#333333", va="center", linespacing=1.6)

    # 左侧括号：标出"薄封装区间"（uvicorn → JSONResponse 这四层）
    ax.annotate("", xy=(0.18, centers[1] + 0.45), xytext=(0.18, centers[4] - 0.45),
                arrowprops=dict(arrowstyle="-", color="#b00020", lw=1.0, ls=(0, (4, 3))))
    ax.text(-0.12, (centers[1] + centers[4]) / 2, "薄封装区间（零业务判断）", rotation=90,
            fontsize=7.0, color="#b00020", va="center", ha="center")
    ax.text(x0, 9.5, "请求-响应分层（自上而下）", fontsize=9.2, color="#1f2a30")


def draw_latency_panel(ax, latency: dict) -> None:
    """右图：直连 vs 四个 HTTP 场景的中位耗时（误差棒 = p95）。"""
    order = [
        ("predict_ok", "POST /predict\nok (200)"),
        ("predict_rejected", "POST /predict\nrejected (422)"),
        ("predict_badbody", "POST /predict\n非法 JSON (422)"),
        ("health", "GET /health"),
        ("version", "GET /version"),
        ("direct", "service.predict\n直连（无 HTTP）"),
    ]
    labels = [label for _, label in order]
    medians = [latency[key]["median_ms"] for key, _ in order]
    p95 = [latency[key]["p95_ms"] for key, _ in order]
    colors = ["#2e6e8e", "#2e6e8e", "#7d9d6f", "#9db2bf", "#9db2bf", "#b5894a"]

    ys = np.arange(len(order))[::-1]
    ax.barh(ys, medians, height=0.55, color=colors, edgecolor="white")
    for y, med, high in zip(ys, medians, p95):
        ax.plot([med, high], [y, y], color="#5b6b73", lw=1.0)
        ax.plot([high], [y], marker="|", color="#5b6b73", ms=6)
        ax.text(max(med, high) + 0.35, y, f"{med:.1f} ms", va="center", fontsize=8)

    # 直连基线：一眼看出 HTTP 端点比直连多花了多少
    baseline = latency["direct"]["median_ms"]
    ax.axvline(baseline, color="#b5894a", lw=1.0, ls="--", alpha=0.85)
    ax.text(baseline + 0.3, 2.45, f"直连基线 {baseline:.1f} ms", rotation=90, fontsize=7.2,
            color="#8a6a3a", va="center", ha="left")

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(-0.65, len(order) - 0.05)
    ax.set_xlabel(f"单次调用墙钟时间（ms，中位；误差棒 = p95，每场景 n={REPEATS}）")
    ax.set_title("直连服务层 vs HTTP 端点", fontsize=10.5)
    ax.set_xlim(0, max(p95) * 1.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e4e8ea", lw=0.6)
    ax.set_axisbelow(True)


def fig_api(latency: dict, startup_seconds: float) -> None:
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12.2, 4.7), dpi=150, gridspec_kw={"width_ratios": [1.5, 1.0]})
    draw_path_panel(ax_left, latency)
    draw_latency_panel(ax_right, latency)
    fig.suptitle(
        f"HTTP API 的请求-响应路径与薄封装成本（uvicorn 启动 {startup_seconds:.2f}s，"
        f"单进程，本机实测）", fontsize=10.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "fig15_api_call_path.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    print(f"[1/5] 起 uvicorn（{HOST}:{PORT}，单 worker）")
    proc, startup_seconds = start_server()
    print(f"      就绪：{startup_seconds:.2f}s")
    try:
        print("[2/5] 契约矩阵（真发请求，读响应本身）")
        with make_client() as client:
            matrix = contract_matrix(client)
            print(f"[3/5] 耗时实测（每场景 n={REPEATS}，预热 {WARMUP}）")
            lat_rows = latency_table(client)
    finally:
        stop_server(proc)
        print(f"      服务已关闭（poll={proc.poll()}）")

    write_csv(DATA / "api_contract_matrix.csv", matrix)
    write_csv(DATA / "api_latency.csv", lat_rows)

    latency = {
        "direct": next(r for r in lat_rows if r["endpoint"] == "-"),
        "predict_ok": next(r for r in lat_rows if r["scenario"] == "ok（200）"),
        "predict_rejected": next(r for r in lat_rows
                                 if r["scenario"].startswith("rejected")),
        "predict_badbody": next(r for r in lat_rows if r["scenario"].startswith("请求体错误")),
        "health": next(r for r in lat_rows if r["endpoint"] == "/health"),
        "version": next(r for r in lat_rows if r["endpoint"] == "/version"),
    }

    print("[4/5] 图 15")
    fig_api(latency, startup_seconds)

    print("[5/5] 读图")
    direct = latency["direct"]["median_ms"]
    ok_http = latency["predict_ok"]["median_ms"]
    print(f"  fig15 左：直连 {direct:.1f} ms vs HTTP ok {ok_http:.1f} ms，"
          f"薄封装成本 {ok_http - direct:.1f} ms（{(ok_http - direct) / ok_http:.0%} 的端到端耗时）；"
          f"uvicorn 启动 {startup_seconds:.2f}s，摊到 n 次请求才划算。")
    print(f"  fig15 右：rejected {latency['predict_rejected']['median_ms']:.1f} ms、"
          f"非法 JSON {latency['predict_badbody']['median_ms']:.1f} ms、"
          f"/health {latency['health']['median_ms']:.1f} ms、"
          f"/version {latency['version']['median_ms']:.1f} ms。")
    print("  CSV：data/api_contract_matrix.csv、data/api_latency.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
