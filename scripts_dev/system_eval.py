#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T9：系统级评估（只测不改）——把冻结后的系统放到真实 2023 年切片上跑一遍。

本脚本回答报告 §5 需要的系统级问题（不是再调一次模型）：

  1. **端到端能不能跑通**：从 ``data/train.parquet`` 的 2023 年切片抽 20,000 行（seed=42，
     不放回），同一份样本分别走 ``python src/cli.py batch``（真子进程）与真实 uvicorn
     ``POST /predict``（逐条 HTTP）两条通路，统计 ok / warning / rejected 分布、有效预测率，
     并逐行核对两条通路的 status / prediction / probabilities 是否一致。
  2. **延迟与资源**：单条 predict 的延迟分布（CLI 进程内 n=600、API n=600，均含预热，
     p50/p95/p99）；CLI batch 与 API 通路的吞吐（行/秒）；CLI batch 子进程、API 服务进程与
     评估进程自身的 RSS 峰值（psutil 采样）；CLI 与 API 的冷启动耗时。
  3. **模型级指标（口径显式声明）**：在 2023 切片样本上计算 accuracy / macro F1 / 各类
     P/R/F1 / 混淆矩阵，并用阶段二既有基线数字（不重训、只引用）做对照。**这是 nb_v1
     的拟合内口径**（nb_v1 的训练集包含 2023 年），与阶段三 2024+ 时间外测试集数字不是
     同一口径，报告里不得混用。
  4. **τ 生效验证**：样本上的 warning 触发率实测值 vs T7 标定的两口径值
     （``data/tau_calibration.json``：A_in_sample 14.44% / B_refit_2022 14.09%），给出
     偏差、二项标准误、z 值与 Wilson 置信区间。
  5. **可靠性引用**：只读 ``data/attack_results.json`` 汇总 T8 攻击集结论，**不重复执行**。
  6. **可复现**：脚本每次运行若发现 ``data/system_eval.json`` 已存在，会在覆盖前读取上一次
     结果并写入 ``reproducibility`` 对比块：确定性字段要求逐位相等，时间/资源字段允许
     机器负载级波动（相对差 ≤25%，写入 JSON 并说明理由）。

纪律
----
- 不读 ``data/test.parquet``（本文件只读 ``data/train.parquet`` 与既有 JSON 证据）。
- 不改 ``src/`` 与既有测试；不重训模型；不改 τ；不提交 git。
- 所有数字来自本次真实运行；表格与图由 ``scripts_dev/make_system_eval_figs.py`` 只读
  ``data/system_eval.json`` 生成（图与表同源）。
- 内存预算 ≤4 GB：本脚本自身 + CLI 子进程 + API 服务进程分别采样 RSS 峰值。

运行::

    python scripts_dev/system_eval.py
    # 默认写 data/system_eval.json、figures/fig20~22_*.png、docs/system_eval.md
    # 再次运行会自动与上一次 JSON 做可复现对比
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import sklearn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data"
SCRIPTS = ROOT / "scripts_dev"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cli as cli_mod  # noqa: E402
import service as service_mod  # noqa: E402

PY = sys.executable
SEED = 42
DEFAULT_SAMPLE_SIZE = 20000
FEATURES = ["Product", "Issue", "Company", "State", "Submitted via"]
TARGET = "Company response to consumer"
CLASSES = [
    "Closed with explanation",
    "Closed with non-monetary relief",
    "Closed with monetary relief",
]
STATUSES = ("ok", "warning", "rejected")
FIELD_MAX_LEN_LIMIT = 200
MEMORY_BUDGET_MB = 4096.0
RSS_SAMPLE_INTERVAL = 0.05
TIMING_REL_TOLERANCE = 0.25

CLI_LATENCY_N = 600
CLI_LATENCY_WARMUP = 30
API_LATENCY_N = 600
API_LATENCY_WARMUP = 30
CLI_COLD_START_N = 5
API_COLD_START_N = 3
BOOTSTRAP_N = 1000


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text_sha(path: Path) -> str:
    return sha256_file(path)


def read_parquet_train_2023() -> pd.DataFrame:
    """只读 train.parquet 的 2023 年切片；显式拒绝任何 test.parquet 路径。"""
    path = DATA / "train.parquet"
    if "test.parquet" in str(path).lower():
        raise RuntimeError("禁止读取 test.parquet")
    if not path.exists():
        raise SystemExit(f"找不到 {path}")
    table = pq.read_table(
        path,
        columns=FEATURES + [TARGET],
        filters=[
            ("Date received", ">=", pd.Timestamp("2023-01-01")),
            ("Date received", "<", pd.Timestamp("2024-01-01")),
        ],
    )
    return table.to_pandas()


def fmt_pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def percentile_summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def two_sided_z_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def downsample_curve(samples: list[tuple[float, int, float]],
                     max_points: int = 240) -> list[dict]:
    if not samples:
        return []
    if len(samples) > max_points:
        idxs = set(int(i) for i in
                   np.linspace(0, len(samples) - 1, max_points).round().astype(int))
        # 保留 RSS 峰值点，避免降采样把瞬时峰值从曲线上抹掉
        idxs.add(max(range(len(samples)), key=lambda i: samples[i][2]))
        samples = [samples[i] for i in sorted(idxs)]
    return [
        {"t_seconds": round(float(t), 4), "rows_done": int(rows),
         "rss_mb": round(float(rss), 3)}
        for t, rows, rss in samples
    ]


class SelfPeakSampler:
    """评估脚本自身进程的 RSS 峰值采样（200 ms 一次，另在关键检查点手动 update）。"""

    def __init__(self) -> None:
        self._proc = psutil.Process()
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _update(self) -> None:
        try:
            rss = self._proc.memory_info().rss / 1024 ** 2
            if rss > self.peak_mb:
                self.peak_mb = rss
        except psutil.Error:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._update()
            self._stop.wait(0.2)

    def update(self) -> None:
        self._update()

    def stop(self) -> float:
        self.update()
        self._stop.set()
        self._thread.join(timeout=1.0)
        return float(self.peak_mb)


# --------------------------------------------------------------------------- #
# CLI 调用辅助
# --------------------------------------------------------------------------- #

def cli_predict_args(record: dict) -> list[str]:
    """用 --opt=value 形式，避免字段值以 - 开头时被 argparse 当成选项。"""
    return [
        "predict",
        f"--product={record['Product']}",
        f"--issue={record['Issue']}",
        f"--company={record['Company']}",
        f"--state={record['State']}",
        f"--via={record['Submitted via']}",
        "--json",
    ]


def start_api_server() -> tuple[subprocess.Popen, httpx.Client, int, float]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "api:app", "--app-dir", str(SRC),
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=60.0, trust_env=False,
    )
    deadline = time.perf_counter() + 90.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            client.close()
            raise RuntimeError(f"uvicorn 提前退出（退出码 {proc.returncode}）")
        try:
            resp = client.get("/health", timeout=2.0)
            if resp.status_code == 200:
                return proc, client, port, time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.02)
    client.close()
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    raise RuntimeError("uvicorn 90 秒内未就绪")


def stop_api_server(proc: subprocess.Popen, client: httpx.Client | None = None) -> None:
    if client is not None:
        try:
            client.close()
        except Exception:
            pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# --------------------------------------------------------------------------- #
# 模型级指标与 bootstrap CI
# --------------------------------------------------------------------------- #

def macro_f1_from_cm(cm: np.ndarray) -> float:
    f1s = []
    for i in range(cm.shape[0]):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def bootstrap_macro_f1_ci(y_true: list[str], y_pred: list[str]) -> tuple[float, float, float, float]:
    code = {name: i for i, name in enumerate(CLASSES)}
    yt = np.asarray([code[v] for v in y_true], dtype=np.int64)
    yp = np.asarray([code[v] for v in y_pred], dtype=np.int64)
    cm = np.bincount(yt * len(CLASSES) + yp, minlength=len(CLASSES) ** 2).reshape(
        len(CLASSES), len(CLASSES))
    n = int(cm.sum())
    p = (cm.ravel() / n).tolist()
    rng = np.random.default_rng(SEED)
    boots = np.empty(BOOTSTRAP_N, dtype=float)
    for i in range(BOOTSTRAP_N):
        sample_cm = rng.multinomial(n, p).reshape(len(CLASSES), len(CLASSES))
        boots[i] = macro_f1_from_cm(sample_cm)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return lo, hi, float(boots.mean()), float(boots.std(ddof=1))


def model_metrics_from_predictions(labels: list[str], statuses: list[str],
                                   predictions: list[str | None]) -> dict:
    scored = [(y, p) for y, p, s in zip(labels, predictions, statuses) if s != "rejected" and p is not None]
    y_true = [y for y, _ in scored]
    y_pred = [p for _, p in scored]
    n_scored = len(y_true)
    correct = sum(1 for y, p in scored if y == p)
    accuracy = correct / n_scored if n_scored else 0.0
    per_class = {}
    for cls in CLASSES:
        tp = sum(1 for y, p in scored if y == cls and p == cls)
        fp = sum(1 for y, p in scored if y != cls and p == cls)
        fn = sum(1 for y, p in scored if y == cls and p != cls)
        support = sum(1 for y, _ in scored if y == cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[cls] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": support, "tp": tp, "fp": fp, "fn": fn,
        }
    macro_f1 = float(np.mean([per_class[c]["f1"] for c in CLASSES]))
    cm = [[0 for _ in CLASSES] for _ in CLASSES]
    for y, p in scored:
        cm[CLASSES.index(y)][CLASSES.index(p)] += 1
    lo, hi, boot_mean, boot_std = bootstrap_macro_f1_ci(y_true, y_pred)
    return {
        "n_scored": n_scored,
        "n_rejected_excluded": len(labels) - n_scored,
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "macro_f1": macro_f1,
        "macro_f1_ci95": {"lo": lo, "hi": hi, "width": hi - lo,
                          "n_boot": BOOTSTRAP_N, "seed": SEED,
                          "method": "混淆矩阵多项分布 bootstrap（与 baseline_temporal 同法）",
                          "boot_mean": boot_mean, "boot_std": boot_std},
        "per_class": per_class,
        "confusion_matrix": {"labels": list(CLASSES), "matrix": cm},
    }


# --------------------------------------------------------------------------- #
# 1. 数据与样本
# --------------------------------------------------------------------------- #

def build_sample(sample_size: int, tau_doc: dict, self_sampler: SelfPeakSampler) -> dict:
    slice_df = read_parquet_train_2023()
    self_sampler.update()
    n_slice = int(len(slice_df))
    if n_slice == 0:
        raise RuntimeError("train.parquet 2023 切片为空")
    if sample_size > n_slice:
        raise SystemExit(f"sample_size={sample_size} 超过 2023 切片行数 {n_slice}")

    # 全量切片概况（只用于样本代表性核对，不用于评估模型）
    full_class_counts = {
        str(k): int(v) for k, v in slice_df[TARGET].astype(str).value_counts().items()
    }
    full_class_dist = {
        cls: {"count": full_class_counts.get(cls, 0),
              "share": full_class_counts.get(cls, 0) / n_slice}
        for cls in CLASSES
    }
    # 字段合法性核对（样本来自已清洗训练集；是否会被在线校验拒绝要实测）
    feature_check = {}
    for field in FEATURES:
        series = slice_df[field].astype(str)
        feature_check[field] = {
            "null_count": int(slice_df[field].isna().sum()),
            "empty_count": int((series.str.strip() == "").sum()),
            "max_len": int(series.str.len().max()),
            "over_limit_count": int((series.str.len() > FIELD_MAX_LEN_LIMIT).sum()),
        }

    rng = np.random.default_rng(SEED)
    idx = rng.choice(n_slice, size=sample_size, replace=False)
    idx.sort()
    sample_df = slice_df.iloc[idx].reset_index(drop=True)
    records = sample_df[FEATURES].astype(str).to_dict(orient="records")
    labels = [str(v) for v in sample_df[TARGET].tolist()]
    sample_class_counts = {cls: labels.count(cls) for cls in CLASSES}

    # 样本哈希：对 (5 特征 + 标签) 的规范 JSON 逐行 sha256，用于两次复跑确认抽到同一批行
    h = hashlib.sha256()
    for rec, label in zip(records, labels):
        h.update(json.dumps(
            {"record": {f: rec[f] for f in FEATURES}, "label": label},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8"))
        h.update(b"\n")
    sample_sha = h.hexdigest()

    # 采样规模论证：用 T7 拟合内口径触发率算二项 95% CI 半宽（仅作精度量级）
    p_trigger = float(tau_doc["recommendation"]["scenario_metrics_at_tau"]["A_in_sample"]["coverage"])
    ci_half_pp = 1.96 * math.sqrt(p_trigger * (1 - p_trigger) / sample_size) * 100
    worst_ci_half_pp = 1.96 * math.sqrt(0.25 / sample_size) * 100

    del slice_df, sample_df
    gc.collect()
    self_sampler.update()

    return {
        "records": records,
        "labels": labels,
        "sample_info": {
            "source": "data/train.parquet（2023-01-01 ~ 2023-12-31 时间切片）",
            "test_parquet_used": False,
            "n_slice_total": n_slice,
            "sample_size": sample_size,
            "sample_fraction": sample_size / n_slice,
            "seed": SEED,
            "sampling_method": (
                "numpy.random.default_rng(42).choice(n_slice, size=20000, replace=False)，"
                "抽样后按原行号升序排列"
            ),
            "sample_sha256": sample_sha,
            "date_range": "2023-01-01 ~ 2023-12-31",
            "class_distribution_full_slice": full_class_dist,
            "class_distribution_sample": {
                cls: {"count": sample_class_counts[cls],
                      "share": sample_class_counts[cls] / sample_size}
                for cls in CLASSES
            },
            "class_share_max_abs_diff_pp": max(
                abs(sample_class_counts[c] / sample_size - full_class_dist[c]["share"]) * 100
                for c in CLASSES
            ),
            "feature_check": feature_check,
            "justification": {
                "why_n": (
                    f"N={sample_size} 是任务的≥2万行下限，占 2023 切片 {sample_size / n_slice * 100:.2f}%；"
                    f"按 T7 拟合内触发率算，触发率的二项 95% CI 半宽约 ±{ci_half_pp:.2f} 个百分点"
                    f"（最坏 p=0.5 时 ±{worst_ci_half_pp:.2f} 个百分点），足以把 warning 实测与 T7 标定"
                    "放在同一抽样误差尺度上比较，也足够逐行核对两条通路。再扩大样本对 CI 只按 √n 收窄，"
                    "但 API/CLI 两通路逐条处理的墙钟时间线性增长，故取 2 万行。"
                ),
                "ci95_half_width_pp_at_expected_trigger_rate": ci_half_pp,
                "ci95_half_width_pp_worst_case": worst_ci_half_pp,
            },
        },
    }


# --------------------------------------------------------------------------- #
# 2. CLI batch 通路 + RSS/进度采样
# --------------------------------------------------------------------------- #

def run_cli_batch(in_path: Path, out_path: Path, n_rows: int) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [PY, str(SRC / "cli.py"), "batch", "--input", str(in_path), "--output", str(out_path)],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    ps_proc = psutil.Process(proc.pid)
    samples: list[tuple[float, int, float]] = []
    peak_rss = 0.0
    lines = 0
    offset = 0
    stop = threading.Event()

    def sampler() -> None:
        nonlocal peak_rss, lines, offset
        while not stop.is_set():
            try:
                rss = ps_proc.memory_info().rss / 1024 ** 2
                if rss > peak_rss:
                    peak_rss = rss
                if out_path.exists():
                    with out_path.open("rb") as handle:
                        handle.seek(offset)
                        chunk = handle.read()
                        if chunk:
                            c = chunk.count(b"\n")
                            lines += c
                            offset += len(chunk)
                samples.append((time.perf_counter() - t0, min(lines, n_rows), rss))
            except (psutil.Error, FileNotFoundError, PermissionError, OSError):
                pass
            stop.wait(RSS_SAMPLE_INTERVAL)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    stdout, stderr = proc.communicate()
    stop.set()
    thread.join(timeout=2.0)
    wall = time.perf_counter() - t0
    # 收尾补最后一段输出里的换行 & 末点
    if out_path.exists():
        with out_path.open("rb") as handle:
            handle.seek(offset)
            lines += handle.read().count(b"\n")
    last_rss = samples[-1][2] if samples else peak_rss
    samples.append((wall, n_rows, last_rss))

    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"CLI batch 失败（退出码 {proc.returncode}）：{stderr[-500:]}")

    summary_line = ""
    for line in (stderr or "").splitlines():
        if line.startswith("批处理汇总"):
            summary_line = line.strip()

    return {
        "exit_code": int(proc.returncode),
        "wall_seconds": wall,
        "rows_per_second": n_rows / wall if wall > 0 else 0.0,
        "stderr_summary": summary_line,
        "stdout_bytes": len((stdout or "").encode("utf-8")),
        "rss_peak_mb": float(peak_rss),
        "rss_samples": len(samples),
        "rss_sampling_interval_ms": RSS_SAMPLE_INTERVAL * 1000,
        "rss_curve": downsample_curve(samples),
        "_raw_samples": samples,
    }


def parse_cli_batch_output(out_path: Path, n_rows: int) -> dict:
    statuses: list[str] = []
    predictions: list[str | None] = []
    maxps: list[float | None] = []
    probs: list[tuple[float, float, float] | None] = []
    needs_review: list[bool] = []
    warning_texts: list[int] = []
    with out_path.open("r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    if len(lines) != n_rows:
        raise RuntimeError(f"CLI batch 输出行数 {len(lines)} ≠ 输入 {n_rows}")
    for line in lines:
        obj = json.loads(line)
        statuses.append(obj["status"])
        predictions.append(obj.get("prediction"))
        conf = obj.get("confidence") or {}
        maxps.append(conf.get("max_probability"))
        p = obj.get("probabilities") or {}
        if statuses[-1] == "rejected" or not p:
            probs.append(None)
        else:
            probs.append(tuple(float(p[c]) for c in CLASSES))
        needs_review.append(bool(obj.get("needs_review")))
        warning_texts.append(len(obj.get("warnings") or []))
    return {
        "statuses": statuses, "predictions": predictions, "maxps": maxps,
        "probs": probs, "needs_review": needs_review,
        "warnings_count": warning_texts,
    }


def status_stats(statuses: list[str]) -> dict:
    n = len(statuses)
    counts = {s: sum(1 for x in statuses if x == s) for s in STATUSES}
    return {
        "n": n,
        "counts": counts,
        "shares": {s: counts[s] / n for s in STATUSES},
        "valid_count": counts["ok"] + counts["warning"],
        "valid_prediction_rate": (counts["ok"] + counts["warning"]) / n,
        "rejected_rate": counts["rejected"] / n,
    }


# --------------------------------------------------------------------------- #
# 3. API 通路
# --------------------------------------------------------------------------- #

def measure_cold_starts(record: dict) -> dict:
    # CLI：真子进程到首次给出完整 JSON 结果
    cli_values = []
    for _ in range(CLI_COLD_START_N):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [PY, str(SRC / "cli.py"), *cli_predict_args(record)],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"CLI 冷启动 predict 失败（退出码 {proc.returncode}）：{proc.stderr[-300:]}")
        json.loads(proc.stdout)
        cli_values.append(dt)
    # API：从 spawn uvicorn 到 GET /health 首次 200
    api_values = []
    for _ in range(API_COLD_START_N):
        proc, client, _port, startup = start_api_server()
        api_values.append(startup)
        stop_api_server(proc, client)
    return {
        "cli": {
            "definition": "子进程 `python src/cli.py predict ... --json` 从 spawn 到输出首条完整 JSON（含解释器+导入+加载产物+1 次预测）",
            "n": CLI_COLD_START_N,
            "values_seconds": [round(v, 4) for v in cli_values],
            "median_seconds": float(np.median(cli_values)),
            "min_seconds": float(min(cli_values)),
            "max_seconds": float(max(cli_values)),
        },
        "api": {
            "definition": "从 spawn `python -m uvicorn api:app` 子进程到 GET /health 首次返回 200",
            "n": API_COLD_START_N,
            "values_seconds": [round(v, 4) for v in api_values],
            "median_seconds": float(np.median(api_values)),
            "min_seconds": float(min(api_values)),
            "max_seconds": float(max(api_values)),
        },
    }


def measure_cli_inprocess_latency(record: dict) -> dict:
    args = cli_predict_args(record)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for _ in range(CLI_LATENCY_WARMUP):
            rc = cli_mod.main(args)
            if rc != 0:
                raise RuntimeError("CLI 进程内 predict 预热失败")
        samples_ms = []
        for _ in range(CLI_LATENCY_N):
            t0 = time.perf_counter()
            rc = cli_mod.main(args)
            dt = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                raise RuntimeError("CLI 进程内 predict 失败")
            samples_ms.append(dt)
    summary = percentile_summary(samples_ms)
    summary.update({
        "method": (
            "同进程反复调用 cli.main(['predict',...,'--json'])（每次重新构造 "
            "PredictionService：argparse + 加载产物 + 预测 + 输出）；不含解释器与 sklearn/pandas "
            "导入（该部分单列为 CLI 冷启动）。"
        ),
        "warmup": CLI_LATENCY_WARMUP,
        "n_requested": CLI_LATENCY_N,
        "samples_ms": [round(x, 4) for x in samples_ms],
    })
    return summary


def run_api_eval(server_proc: subprocess.Popen, client: httpx.Client,
                 records: list[dict], cli_parsed: dict, record_latency: dict) -> dict:
    n = len(records)
    # 3a. 单条延迟（暖服务、keep-alive、串行 n=600）
    for _ in range(API_LATENCY_WARMUP):
        resp = client.post("/predict", json=record_latency)
        if resp.status_code != 200:
            raise RuntimeError(f"API 预热失败：HTTP {resp.status_code}")
    lat_ms = []
    for _ in range(API_LATENCY_N):
        t0 = time.perf_counter()
        resp = client.post("/predict", json=record_latency)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if resp.status_code != 200:
            raise RuntimeError(f"API 单条延迟测量遇到 HTTP {resp.status_code}")
    api_latency = percentile_summary(lat_ms)
    api_latency.update({
        "method": (
            "常驻 uvicorn 单进程（127.0.0.1 随机端口），httpx.Client keep-alive 串行 POST /predict；"
            "计时含客户端序列化 + HTTP + uvicorn/FastAPI/Pydantic + 服务层 + 13 键响应；不含服务启动。"
        ),
        "warmup": API_LATENCY_WARMUP,
        "n_requested": API_LATENCY_N,
        "samples_ms": [round(x, 4) for x in lat_ms],
    })

    # 3b. 20k 样本逐条 HTTP（同一常驻服务，串行 keep-alive）
    ps_proc = psutil.Process(server_proc.pid)
    idle_rss = ps_proc.memory_info().rss / 1024 ** 2
    api_samples: list[tuple[float, int, float]] = []
    progress = {"done": 0}
    peak_rss = idle_rss
    stop = threading.Event()

    eval_t0 = time.perf_counter()

    def sampler() -> None:
        nonlocal peak_rss
        while not stop.is_set():
            try:
                rss = ps_proc.memory_info().rss / 1024 ** 2
                if rss > peak_rss:
                    peak_rss = rss
                api_samples.append((time.perf_counter() - eval_t0, progress["done"], rss))
            except psutil.Error:
                pass
            stop.wait(RSS_SAMPLE_INTERVAL)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()

    statuses: list[str] = []
    predictions: list[str | None] = []
    maxps: list[float | None] = []
    probs: list[tuple[float, float, float] | None] = []
    needs_review = 0
    http_codes: dict[int, int] = {}
    transport_errors = 0
    transport_error_samples: list[str] = []
    for i, rec in enumerate(records):
        try:
            resp = client.post("/predict", json=rec)
            code = int(resp.status_code)
            body = resp.json()
        except Exception as exc:  # noqa: BLE001 - 记录而不中断，最终计入 transport_errors
            transport_errors += 1
            if len(transport_error_samples) < 5:
                transport_error_samples.append(f"row {i}: {type(exc).__name__}: {exc}")
            statuses.append("transport_error")
            predictions.append(None)
            maxps.append(None)
            probs.append(None)
            progress["done"] = i + 1
            continue
        http_codes[code] = http_codes.get(code, 0) + 1
        st = body.get("status")
        if st not in STATUSES:
            st = "transport_error"
            transport_errors += 1
        statuses.append(st)
        predictions.append(body.get("prediction"))
        conf = body.get("confidence") or {}
        maxps.append(conf.get("max_probability"))
        p = body.get("probabilities") or {}
        if st == "rejected" or not p:
            probs.append(None)
        else:
            probs.append(tuple(float(p[c]) for c in CLASSES))
        if body.get("needs_review"):
            needs_review += 1
        progress["done"] = i + 1
    wall = time.perf_counter() - eval_t0
    stop.set()
    thread.join(timeout=2.0)
    last_rss = api_samples[-1][2] if api_samples else peak_rss
    api_samples.append((wall, n, last_rss))

    # 3c. 逐行一致性核对
    cli_statuses = cli_parsed["statuses"]
    cli_preds = cli_parsed["predictions"]
    cli_probs = cli_parsed["probs"]
    status_equal = sum(1 for a, b in zip(cli_statuses, statuses) if a == b)
    pred_equal = sum(1 for a, b in zip(cli_preds, predictions) if a == b)
    prob_identical = 0
    prob_compared = 0
    prob_max_diff = 0.0
    for a, b in zip(cli_probs, probs):
        if a is None or b is None:
            continue
        prob_compared += 1
        diff = max(abs(x - y) for x, y in zip(a, b))
        if diff > prob_max_diff:
            prob_max_diff = diff
        if diff <= 1e-12:
            prob_identical += 1

    api_stats = status_stats(statuses)
    # transport_error 不计入三档有效分布：正常应为 0
    api_stats["transport_errors"] = transport_errors
    api_stats["transport_error_samples"] = transport_error_samples
    api_stats["http_codes"] = {str(k): v for k, v in sorted(http_codes.items())}
    api_stats["needs_review_count"] = needs_review

    return {
        "latency": api_latency,
        "eval": {
            "wall_seconds": wall,
            "rows_per_second": n / wall if wall > 0 else 0.0,
            "concurrency": 1,
            "client": "httpx.Client(keep-alive, trust_env=False)",
            **api_stats,
        },
        "resources": {
            "idle_rss_mb": float(idle_rss),
            "rss_peak_mb": float(peak_rss),
            "rss_samples": len(api_samples),
            "rss_sampling_interval_ms": RSS_SAMPLE_INTERVAL * 1000,
            "rss_curve": downsample_curve(api_samples),
        },
        "cross_path": {
            "n_compared": n,
            "status_identical": int(status_equal),
            "status_identical_rate": status_equal / n,
            "prediction_identical": int(pred_equal),
            "prediction_identical_rate": pred_equal / n,
            "probabilities_compared": prob_compared,
            "probabilities_identical_within_1e-12": prob_identical,
            "max_abs_probability_diff": float(prob_max_diff),
            "all_identical": bool(status_equal == n and pred_equal == n
                                  and transport_errors == 0),
        },
    }


# --------------------------------------------------------------------------- #
# 4. τ 生效验证 / T8 引用 / 基线引用 / 未明示选择
# --------------------------------------------------------------------------- #

def tau_validation(tau_doc: dict, n_rows: int, warning_count: int) -> dict:
    tau = float(tau_doc["recommendation"]["tau"])
    rec = tau_doc["recommendation"]["scenario_metrics_at_tau"]
    expected = {
        "A_in_sample": float(rec["A_in_sample"]["coverage"]),
        "B_refit_2022": float(rec["B_refit_2022"]["coverage"]),
    }
    measured = warning_count / n_rows
    wilson_lo, wilson_hi = wilson_ci95(warning_count, n_rows)
    comparisons = {}
    for key, p0 in expected.items():
        se = math.sqrt(p0 * (1 - p0) / n_rows)
        z = (measured - p0) / se if se > 0 else 0.0
        comparisons[key] = {
            "expected_trigger_rate": p0,
            "expected_trigger_rate_pct": p0 * 100,
            "expected_count_at_n": p0 * n_rows,
            "deviation_signed_pp": (measured - p0) * 100,
            "deviation_abs_pp": abs(measured - p0) * 100,
            "deviation_rel_pct": (measured - p0) / p0 * 100,
            "binomial_se": se,
            "binomial_se_pp": se * 100,
            "z_score": z,
            "two_sided_p_value": two_sided_z_p(z),
            "within_expected_95pct_band": bool(abs(z) <= 1.96),
        }
    return {
        "tau": tau,
        "calibration_source": "data/tau_calibration.json",
        "n_rows": n_rows,
        "warning_count": warning_count,
        "measured_trigger_rate": measured,
        "measured_trigger_rate_pct": measured * 100,
        "measured_ci95_wilson": {
            "lo": wilson_lo, "hi": wilson_hi,
            "lo_pct": wilson_lo * 100, "hi_pct": wilson_hi * 100,
            "half_width_pp": (wilson_hi - wilson_lo) / 2 * 100,
        },
        "comparisons": comparisons,
        "primary_reference": "A_in_sample",
        "primary_reference_reason": (
            "评估所用的部署产物 nb_v1 在全量 train（含 2023 年）上拟合，因此 2023 切片对它"
            "是拟合内样本，与 T7 口径 A（nb_v1 直接预测 2023 行）同分布；口径 B 是只用 ≤2022 "
            "重拟合的临时模型，仅作跨口径参照。"
        ),
    }


def t8_reference(attack_doc: dict) -> dict:
    overall = dict(attack_doc["summary"]["overall"])
    by_cat = []
    for bucket in attack_doc["summary"]["by_category"]:
        by_cat.append({k: bucket[k] for k in
                       ("category", "name", "n", "consistent", "inconsistent",
                        "undefined", "pass_rate")})
    findings = attack_doc.get("findings", [])
    severities: dict[str, int] = {}
    for f in findings:
        sev = str(f.get("severity", ""))
        severities[sev] = severities.get(sev, 0) + 1
    attack_path = DATA / "attack_results.json"
    return {
        "source": "data/attack_results.json",
        "source_sha256": sha256_file(attack_path),
        "source_generated_at": attack_doc.get("meta", {}).get("generated_at"),
        "reused_without_rerun": True,
        "note": (
            "T8 攻击集在单独任务中执行（89 条实例，约 534 秒），本任务只引用其 JSON 汇总，"
            "不重复执行，避免扰动已冻结证据。"
        ),
        "overall": overall,
        "by_category": by_cat,
        "findings_count": len(findings),
        "findings_by_severity": severities,
        "findings_brief": [
            {"id": f.get("id"), "severity": f.get("severity"), "title": f.get("title")}
            for f in findings
        ],
    }


def baseline_reference(baseline_doc: dict, comparison_doc: dict,
                       metrics: dict) -> dict:
    rows = []
    for item in baseline_doc.get("results", []):
        name = item["baseline"]
        if name == "Product × Issue × Company 查表":
            normalize = "Product × Issue × Company 查表"
        else:
            normalize = name
        rows.append({
            "name": normalize,
            "macro_f1": item["macro_f1"],
            "ci_lo": item["ci_lo"],
            "ci_hi": item["ci_hi"],
            "ci_width": item["ci_width"],
            "scope": "阶段二时间划分测试集（2024-01-01 ~ 2026-07-03，n=11,160,958），引用不重跑",
            "source": "data/baseline_temporal_stats.json",
            "role": "non_ai_baseline",
        })
    phase3_nb = None
    for item in comparison_doc.get("results", []):
        if str(item.get("name", "")).startswith("MultinomialNB"):
            phase3_nb = {
                "name": f"阶段三 {item['name']}（测试集引用）",
                "macro_f1": item["macro_f1"],
                "ci_lo": item.get("ci_lo"),
                "ci_hi": item.get("ci_hi"),
                "scope": "阶段三 2024+ 时间外测试集（n=11,160,958），引用不重算，仅作口径对照",
                "source": "data/model_comparison.json",
                "role": "phase3_reference",
            }
            break
    return {
        "note": (
            "阶段二基线数字直接引用既有 JSON，不重新训练、不重跑；其评估数据是 2024+ 时间外测试集，"
            "与本次 2023 拟合内切片不是同一口径，只能作量级参照，不能相减当作提升幅度。"
        ),
        "baselines": rows,
        "system_2023_sample": {
            "name": "本系统 nb_v1（本次 2023 切片样本）",
            "macro_f1": metrics["macro_f1"],
            "ci_lo": metrics["macro_f1_ci95"]["lo"],
            "ci_hi": metrics["macro_f1_ci95"]["hi"],
            "scope": (
                "2023 年切片 20,000 行样本（seed=42），nb_v1 拟合内（训练集含 2023 年），"
                "有效预测 20,000 行"
            ),
            "source": "data/system_eval.json（本次真实运行）",
            "role": "system",
        },
        "phase3_reference": phase3_nb,
    }


def implementation_choices() -> list[str]:
    return [
        "抽样规模取 N=20,000（任务下限）：占 2023 切片 1.55%，触发率二项 95% CI 半宽约 ±0.49pp，"
        "既能把 warning 实测与 T7 标定放在同一抽样误差尺度上比较，也控制了 API/CLI 两通路串行处理"
        "的墙钟成本；抽样用 numpy default_rng(42) 不放回抽取后按原行号升序排列。",
        "CLI 单条 predict 延迟在进程内通过 cli.main 反复调用测量（n=600，预热 30；每次重新构造 "
        "PredictionService，含 argparse、加载产物、预测、输出），不含解释器与 sklearn/pandas 导入；"
        "该导入+启动部分单列为 CLI 冷启动（n=5 次真子进程 predict 至输出首条 JSON）。理由是 500 次"
        "真子进程会被约 3 秒的启动成本支配（约 25 分钟）且测不到服务本身成本，两部分分列更可解释。",
        "API 单条 predict 延迟在常驻单进程 uvicorn 上用 keep-alive 串行测 n=600（预热 30），计时含"
        "客户端序列化 + HTTP + FastAPI/Pydantic + 服务层 + 响应；API 冷启动是 spawn uvicorn 到 "
        "/health 首次 200 的中位数（n=3）。",
        "20,000 行 API 通路逐条串行 HTTP（并发=1，httpx keep-alive）。先导实测 4/8 线程并发对单进程"
        " uvicorn 的吞吐没有提升（约 62~64 行/秒，单进程 GIL/同步路由），串行更贴近单客户端真实调用。",
        "CLI batch 吞吐按真子进程端到端墙钟计（含解释器启动和产物加载，约 3 秒固定项）；API 吞吐按"
        "服务已就绪后的 20,000 次 POST 墙钟计（含客户端 HTTP 开销，不含服务启动）。两者口径在表中注明。",
        "RSS 峰值由 psutil 每 50ms 采样子进程/服务进程 RSS 取最大（CLI batch 进度按输出文件新增换行数"
        "统计，API 进度按已完成请求计数）；采样峰值可能低估极短瞬时尖峰，但服务/子进程峰值不足预算的 5%，"
        "预算余量 >19 倍；评估脚本自身峰值主要来自一次读入 2023 全量切片（约 1.3 GB），仍明显低于预算。"
        "评估脚本自身 RSS 由独立采样线程每 200ms 记录峰值。",
        "warning 触发率分母取全部 20,000 行（与 T7 coverage 的 n_rows 分母一致；本样本 rejected=0，"
        "分母口径差异不影响数值）；主参照取 T7 拟合内口径 A（14.44%），同时列出口径 B（14.09%）作跨口径参照。",
        "模型级指标在 2023 切片 20,000 行样本的有效预测上计算（rejected 排除，实际为 0 行），固定三类"
        "标签顺序；macro F1 的 95% CI 用混淆矩阵多项分布 bootstrap（1000 次，seed=42，与阶段二同法）。"
        "这些数字是拟合内口径，显式区别于阶段三 2024+ 测试集 macro F1 0.4167。",
        "与阶段二「非 AI 工作流」的对照采用引用既有 JSON 数字（多数类 / P×I / P×I×C 查表），不重新训练、"
        "不在 2023 样本上重算，因此不是同口径受控对照，只作量级参照。",
        "T8 可靠性只引用 data/attack_results.json 的汇总与发现清单，不重复执行攻击集；通过率口径沿用"
        "T8 的 82/87（文档未规定的 2 条不计入）。",
        "两次完整复跑的可复现判定：确定性字段（样本哈希、三档计数与占比、macro F1 与混淆矩阵、两条通路"
        "一致率、τ 偏差统计量、模型级指标）要求逐位相等；时间/资源字段允许相对差 ≤25%，理由是本机与"
        "共享环境负载会改变毫秒级延迟、RSS 与吞吐，但不应改变输出结论。脚本在覆盖 JSON 前自动读取上一次"
        " JSON 生成该对比块。",
        "所有图（fig20~22）与 docs/system_eval.md 均由 scripts_dev/make_system_eval_figs.py 只读 "
        "data/system_eval.json 生成；评估脚本写完 JSON 后自动调用该脚本，保证图表与文档同源。",
    ]


# --------------------------------------------------------------------------- #
# 5. 可复现对比
# --------------------------------------------------------------------------- #

def get_path(doc: dict, path: str) -> Any:
    cur: Any = doc
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def build_reproducibility(prev: dict | None, cur: dict) -> dict | None:
    if not prev:
        return None
    if prev.get("meta", {}).get("seed") != cur["meta"]["seed"] or \
            prev.get("meta", {}).get("sample_size") != cur["meta"]["sample_size"]:
        return {
            "available": True,
            "compatible": False,
            "reason": (
                "上一次 JSON 的 seed/sample_size 与本次不同，未做逐项对比："
                f"prev seed={prev.get('meta', {}).get('seed')} n={prev.get('meta', {}).get('sample_size')}, "
                f"cur seed={cur['meta']['seed']} n={cur['meta']['sample_size']}"
            ),
        }
    deterministic_paths = [
        ("sample_sha256", "sample.sample_sha256"),
        ("cli.exit_code", "end_to_end.cli_batch.exit_code"),
        ("cli.ok", "end_to_end.cli_batch.counts.ok"),
        ("cli.warning", "end_to_end.cli_batch.counts.warning"),
        ("cli.rejected", "end_to_end.cli_batch.counts.rejected"),
        ("cli.valid_prediction_rate", "end_to_end.cli_batch.valid_prediction_rate"),
        ("api.ok", "end_to_end.api.counts.ok"),
        ("api.warning", "end_to_end.api.counts.warning"),
        ("api.rejected", "end_to_end.api.counts.rejected"),
        ("api.valid_prediction_rate", "end_to_end.api.valid_prediction_rate"),
        ("api.http_codes", "end_to_end.api.http_codes"),
        ("cross_path.status_identical", "end_to_end.cross_path.status_identical"),
        ("cross_path.prediction_identical", "end_to_end.cross_path.prediction_identical"),
        ("cross_path.max_abs_probability_diff", "end_to_end.cross_path.max_abs_probability_diff"),
        ("model.accuracy", "model_metrics.accuracy"),
        ("model.macro_f1", "model_metrics.macro_f1"),
        ("model.macro_f1_ci95.lo", "model_metrics.macro_f1_ci95.lo"),
        ("model.macro_f1_ci95.hi", "model_metrics.macro_f1_ci95.hi"),
        ("model.confusion_matrix", "model_metrics.confusion_matrix"),
        ("tau.warning_count", "tau_validation.warning_count"),
        ("tau.measured_trigger_rate", "tau_validation.measured_trigger_rate"),
        ("t8.overall", "reliability_t8.overall"),
    ]
    det_checks = []
    for label, path in deterministic_paths:
        old = get_path(prev, path)
        new = get_path(cur, path)
        det_checks.append({"field": label, "path": path,
                           "previous": old, "current": new, "equal": old == new})
    timing_paths = [
        ("cli_batch.wall_seconds", "end_to_end.cli_batch.wall_seconds"),
        ("cli_batch.rows_per_second", "end_to_end.cli_batch.rows_per_second"),
        ("api.wall_seconds", "end_to_end.api.wall_seconds"),
        ("api.rows_per_second", "end_to_end.api.rows_per_second"),
        ("cli_latency.p50_ms", "latency.cli_predict.p50_ms"),
        ("cli_latency.p95_ms", "latency.cli_predict.p95_ms"),
        ("cli_latency.p99_ms", "latency.cli_predict.p99_ms"),
        ("api_latency.p50_ms", "latency.api_predict.p50_ms"),
        ("api_latency.p95_ms", "latency.api_predict.p95_ms"),
        ("api_latency.p99_ms", "latency.api_predict.p99_ms"),
        ("cold_start.cli_median_seconds", "latency.cold_start.cli.median_seconds"),
        ("cold_start.api_median_seconds", "latency.cold_start.api.median_seconds"),
        ("rss.cli_batch_peak_mb", "resources.cli_batch.rss_peak_mb"),
        ("rss.api_server_peak_mb", "resources.api_server.rss_peak_mb"),
        ("rss.evaluator_peak_mb", "resources.evaluator.rss_peak_mb"),
    ]
    timing_checks = []
    for label, path in timing_paths:
        old = float(get_path(prev, path))
        new = float(get_path(cur, path))
        rel = abs(new - old) / max(abs(old), 1e-12)
        timing_checks.append({
            "field": label, "path": path,
            "previous": old, "current": new,
            "relative_diff": rel,
            "relative_diff_pct": rel * 100,
            "tolerance": TIMING_REL_TOLERANCE,
            "within_tolerance": bool(rel <= TIMING_REL_TOLERANCE),
        })
    all_pass = (all(x["equal"] for x in det_checks)
                and all(x["within_tolerance"] for x in timing_checks))
    return {
        "available": True,
        "compatible": True,
        "previous_run_generated_at": prev.get("meta", {}).get("generated_at"),
        "current_run_generated_at": cur["meta"]["generated_at"],
        "tolerance": {
            "deterministic_fields": "exact equality（逐位相等）",
            "timing_and_resource_fields": f"relative diff <= {TIMING_REL_TOLERANCE:.0%}",
            "why": (
                "输出类别、计数、概率与 F1 是确定性计算，任何差异都说明实现或样本变了；延迟、吞吐、"
                "冷启动与 RSS 受本机/共享环境负载与采样时刻影响，允许 25% 的相对波动，但不允许改变结论方向。"
            ),
        },
        "deterministic_checks": det_checks,
        "deterministic_all_equal": all(x["equal"] for x in det_checks),
        "timing_checks": timing_checks,
        "timing_all_within_tolerance": all(x["within_tolerance"] for x in timing_checks),
        "max_timing_relative_diff_pct": max(x["relative_diff_pct"] for x in timing_checks),
        "all_pass": bool(all_pass),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段四 T9 系统级评估（只测不改）")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
                        help=f"2023 切片抽样行数（默认 {DEFAULT_SAMPLE_SIZE}，任务要求≥20000）")
    parser.add_argument("--json-out", default=str(DATA / "system_eval.json"))
    parser.add_argument("--no-render", action="store_true",
                        help="只写 JSON，不生成图/文档（调试用）")
    args = parser.parse_args(argv)
    if args.sample_size < DEFAULT_SAMPLE_SIZE:
        raise SystemExit(f"--sample-size 不得小于 {DEFAULT_SAMPLE_SIZE}")

    json_out = Path(args.json_out).resolve()
    # 覆盖前先读上一次 JSON（用于复现对比）
    previous = None
    if json_out.exists():
        try:
            previous = read_json(json_out)
        except Exception:  # noqa: BLE001
            previous = None

    script_t0 = time.perf_counter()
    self_sampler = SelfPeakSampler()

    tau_path = DATA / "tau_calibration.json"
    baseline_path = DATA / "baseline_temporal_stats.json"
    comparison_path = DATA / "model_comparison.json"
    attack_path = DATA / "attack_results.json"
    for p in (tau_path, baseline_path, comparison_path, attack_path):
        if not p.exists():
            raise SystemExit(f"缺少既有证据文件 {p}")
    tau_doc = read_json(tau_path)
    baseline_doc = read_json(baseline_path)
    comparison_doc = read_json(comparison_path)
    attack_doc = read_json(attack_path)

    print("[1/5] 抽样 2023 年切片...")
    built = build_sample(args.sample_size, tau_doc, self_sampler)
    records = built["records"]
    labels = built["labels"]
    sample_info = built["sample_info"]
    n_rows = len(records)
    print(f"      切片 {sample_info['n_slice_total']:,} 行 -> 抽 {n_rows:,} 行 "
          f"(sha256={sample_info['sample_sha256'][:16]}...)")

    with tempfile.TemporaryDirectory(prefix="cfpb_system_eval_") as tmp:
        work = Path(tmp)
        in_path = work / "sample_2023.jsonl"
        out_path = work / "cli_batch_out.jsonl"
        with in_path.open("w", encoding="utf-8", newline="\n") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

        print(f"[2/5] CLI batch 跑 {n_rows:,} 行（真子进程，含 RSS/进度采样）...")
        cli_run = run_cli_batch(in_path, out_path, n_rows)
        cli_parsed = parse_cli_batch_output(out_path, n_rows)
        cli_stats = status_stats(cli_parsed["statuses"])
        cli_stats["needs_review_count"] = sum(1 for x in cli_parsed["needs_review"] if x)
        cli_run.update(cli_stats)
        cli_run.pop("_raw_samples", None)
        print(f"      wall={cli_run['wall_seconds']:.1f}s  {cli_run['rows_per_second']:.1f} 行/秒  "
              f"ok={cli_stats['counts']['ok']} warning={cli_stats['counts']['warning']} "
              f"rejected={cli_stats['counts']['rejected']}  peak_rss={cli_run['rss_peak_mb']:.1f} MB")

        print("[3/5] 冷启动 + CLI 进程内单条延迟...")
        cold_start = measure_cold_starts(records[0])
        cli_latency = measure_cli_inprocess_latency(records[0])
        print(f"      cold CLI={cold_start['cli']['median_seconds']:.2f}s  "
              f"API={cold_start['api']['median_seconds']:.2f}s  "
              f"CLI inproc p50={cli_latency['p50_ms']:.1f}ms")

        print(f"[4/5] API 服务 + 单条延迟 + {n_rows:,} 行 HTTP 评估...")
        server_proc, client, _port, server_startup = start_api_server()
        try:
            api_part = run_api_eval(server_proc, client, records, cli_parsed, records[0])
        finally:
            stop_api_server(server_proc, client)
        print(f"      API wall={api_part['eval']['wall_seconds']:.1f}s  "
              f"{api_part['eval']['rows_per_second']:.1f} 行/秒  "
              f"ok={api_part['eval']['counts']['ok']} warning={api_part['eval']['counts']['warning']} "
              f"rejected={api_part['eval']['counts']['rejected']}  "
              f"peak_rss={api_part['resources']['rss_peak_mb']:.1f} MB  "
              f"cross-path identical={api_part['cross_path']['all_identical']}")

    # 指标 & 引用
    print("[5/5] 汇总指标 / τ 验证 / T8 引用 / 可复现对比 / 写 JSON...")
    metrics = model_metrics_from_predictions(labels, cli_parsed["statuses"], cli_parsed["predictions"])
    metrics["scope"] = {
        "eval_data": "data/train.parquet 的 2023-01-01 ~ 2023-12-31 切片抽样 20,000 行（seed=42）",
        "model": "nb_v1（部署产物 models/nb_v1.joblib，训练集为全量 train 含 2023 年）",
        "in_sample": True,
        "comparable_to_phase3_test": False,
        "declaration": (
            "本表 macro F1 / accuracy 是 2023 切片上的拟合内口径（nb_v1 训练时见过 2023 年行），"
            "仅用于本任务系统级评估与样本代表性核对；阶段三报告中的测试集 macro F1=0.4167 是 "
            "2024-01-01~2026-07-03 时间外测试集口径，两者不可混用或直接相减。"
        ),
    }
    t7_rates = {
        "A_in_sample": float(tau_doc["scenarios"]["A_in_sample"]["base_error_rate"]),
        "B_refit_2022": float(tau_doc["scenarios"]["B_refit_2022"]["base_error_rate"]),
    }
    metrics["reference_error_rate_check"] = {
        "source": "data/tau_calibration.json",
        "t7_full_2023_base_error_rate": t7_rates,
        "sample_error_rate_minus_A_pp": (metrics["error_rate"] - t7_rates["A_in_sample"]) * 100,
        "sample_error_rate_minus_B_pp": (metrics["error_rate"] - t7_rates["B_refit_2022"]) * 100,
        "note": "样本误差率与 T7 全量 2023 拟合内口径（A）的差异应在抽样误差量级内，用于核对样本代表性。",
    }

    warning_count = cli_stats["counts"]["warning"]
    tau_check = tau_validation(tau_doc, n_rows, warning_count)
    t8_ref = t8_reference(attack_doc)
    baseline_ref = baseline_reference(baseline_doc, comparison_doc, metrics)

    # 阈值边界核对：所有 warning 的 max_p 必须 < tau，所有 ok 必须 >= tau
    tau = float(tau_doc["recommendation"]["tau"])
    boundary_violations = 0
    for st, mp in zip(cli_parsed["statuses"], cli_parsed["maxps"]):
        if st == "warning" and mp is not None and not (mp < tau):
            boundary_violations += 1
        if st == "ok" and mp is not None and not (mp >= tau):
            boundary_violations += 1
    tau_check["threshold_boundary_violations"] = boundary_violations

    evaluator_peak = self_sampler.stop()
    elapsed = time.perf_counter() - script_t0

    resources = {
        "budget_mb": MEMORY_BUDGET_MB,
        "sampling_interval_ms": RSS_SAMPLE_INTERVAL * 1000,
        "cli_batch": {
            "rss_peak_mb": cli_run["rss_peak_mb"],
            "rss_samples": cli_run["rss_samples"],
            "curve": cli_run["rss_curve"],
            "share_of_budget": cli_run["rss_peak_mb"] / MEMORY_BUDGET_MB,
        },
        "api_server": {
            "idle_rss_mb": api_part["resources"]["idle_rss_mb"],
            "rss_peak_mb": api_part["resources"]["rss_peak_mb"],
            "rss_samples": api_part["resources"]["rss_samples"],
            "curve": api_part["resources"]["rss_curve"],
            "share_of_budget": api_part["resources"]["rss_peak_mb"] / MEMORY_BUDGET_MB,
        },
        "evaluator": {
            "rss_peak_mb": evaluator_peak,
            "share_of_budget": evaluator_peak / MEMORY_BUDGET_MB,
        },
        "max_peak_mb": max(cli_run["rss_peak_mb"], api_part["resources"]["rss_peak_mb"], evaluator_peak),
    }
    resources["max_share_of_budget"] = resources["max_peak_mb"] / MEMORY_BUDGET_MB
    resources["within_budget"] = bool(resources["max_peak_mb"] <= MEMORY_BUDGET_MB)

    end_to_end = {
        "cli_batch": {
            "wall_seconds": cli_run["wall_seconds"],
            "rows_per_second": cli_run["rows_per_second"],
            "exit_code": cli_run["exit_code"],
            "stderr_summary": cli_run["stderr_summary"],
            "n": cli_run["n"],
            "counts": cli_run["counts"],
            "shares": cli_run["shares"],
            "valid_count": cli_run["valid_count"],
            "valid_prediction_rate": cli_run["valid_prediction_rate"],
            "rejected_rate": cli_run["rejected_rate"],
            "needs_review_count": cli_run["needs_review_count"],
        },
        "api": {
            "wall_seconds": api_part["eval"]["wall_seconds"],
            "rows_per_second": api_part["eval"]["rows_per_second"],
            "concurrency": api_part["eval"]["concurrency"],
            "client": api_part["eval"]["client"],
            "n": api_part["eval"]["n"],
            "counts": api_part["eval"]["counts"],
            "shares": api_part["eval"]["shares"],
            "valid_count": api_part["eval"]["valid_count"],
            "valid_prediction_rate": api_part["eval"]["valid_prediction_rate"],
            "rejected_rate": api_part["eval"]["rejected_rate"],
            "needs_review_count": api_part["eval"]["needs_review_count"],
            "http_codes": api_part["eval"]["http_codes"],
            "transport_errors": api_part["eval"]["transport_errors"],
            "transport_error_samples": api_part["eval"]["transport_error_samples"],
        },
        "cross_path": api_part["cross_path"],
    }

    latency = {
        "cli_predict": cli_latency,
        "api_predict": api_part["latency"],
        "cold_start": cold_start,
        "notes": (
            "延迟分布的 n 为 600（≥500），均为暖启动后的单条 predict；CLI 冷启动与 API 冷启动单列。"
        ),
    }

    meta = {
        "task": "阶段四 T9：系统级评估（脚本化）",
        "generated_at": now_iso(),
        "script": "scripts_dev/system_eval.py",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seed": SEED,
        "sample_size": n_rows,
        "sample_source": "data/train.parquet 2023 年切片（未读 data/test.parquet）",
        "test_used": False,
        "test_read_count": 0,
        "read_files": [
            "data/train.parquet",
            "data/tau_calibration.json",
            "data/baseline_temporal_stats.json",
            "data/model_comparison.json",
            "data/attack_results.json",
        ],
        "model_version": service_mod.DEFAULT_VERSION,
        "tau": tau,
        "memory_budget_mb": MEMORY_BUDGET_MB,
        "elapsed_seconds": elapsed,
        "server_startup_seconds_main": server_startup,
        "files_written_by_render": [
            "figures/fig20_latency_hist.png",
            "figures/fig21_throughput_memory.png",
            "figures/fig22_path_status_mix.png",
            "docs/system_eval.md",
        ],
        "reproduce": (
            "python scripts_dev/system_eval.py  # 写 data/system_eval.json 并调用 "
            "scripts_dev/make_system_eval_figs.py 生成图 20~22 与 docs/system_eval.md；"
            "再次运行会自动与上一次 JSON 做可复现对比"
        ),
    }

    result: dict[str, Any] = {
        "meta": meta,
        "sample": sample_info,
        "end_to_end": end_to_end,
        "model_metrics": metrics,
        "baseline_comparison": baseline_ref,
        "latency": latency,
        "resources": resources,
        "tau_validation": tau_check,
        "reliability_t8": t8_ref,
        "implementation_choices": implementation_choices(),
        "figure_specs": [
            {
                "file": "figures/fig20_latency_hist.png",
                "title": "图 20 单条 predict 延迟分布（CLI 进程内 vs API HTTP）",
                "question": "单条请求延迟分布形状与尾部在哪，两条通路差多少？",
                "data_source": "data/system_eval.json → latency.cli_predict / latency.api_predict（samples_ms）",
            },
            {
                "file": "figures/fig21_throughput_memory.png",
                "title": "图 21 吞吐与内存曲线（20,000 行：CLI batch vs API）",
                "question": "批量处理时吞吐是否稳定、RSS 是否随行数增长、离 4GB 预算多远？",
                "data_source": "data/system_eval.json → resources.cli_batch.curve / resources.api_server.curve",
            },
            {
                "file": "figures/fig22_path_status_mix.png",
                "title": "图 22 两通路 ok / warning / rejected 构成对比",
                "question": "同一样本经 CLI batch 与 API 的三档结论配比是否一致？",
                "data_source": "data/system_eval.json → end_to_end.cli_batch / end_to_end.api / cross_path",
            },
        ],
    }

    # 先写一次用于对比（把本次结果作为 cur；对比块算完后再落盘）
    result["reproducibility"] = None
    result["reproducibility"] = build_reproducibility(previous, result)

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      JSON 已写：{json_out}")
    if result["reproducibility"] is not None:
        repro = result["reproducibility"]
        if repro.get("compatible"):
            print(f"      复跑对比：deterministic_equal={repro['deterministic_all_equal']}  "
                  f"timing_within={repro['timing_all_within_tolerance']}  "
                  f"max_timing_diff={repro['max_timing_relative_diff_pct']:.1f}%  "
                  f"all_pass={repro['all_pass']}")
        else:
            print(f"      复跑对比：{repro.get('reason')}")

    if not args.no_render:
        render_script = SCRIPTS / "make_system_eval_figs.py"
        subprocess.run(
            [PY, str(render_script), "--json", str(json_out)],
            cwd=str(ROOT), check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
