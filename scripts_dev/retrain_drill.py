#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T10：重训运维设计与一次模拟演练（全程脚本化，不读 test.parquet）。

本脚本对应 ``docs/retraining_ops.md`` 的「要求 2 — 模拟演练」，只做演练，不改
``src/`` 与既有测试，也不覆盖 ``models/nb_v1.*``。流程：

1. 读 ``data/train.parquet``（8 列），复用 ``model_full.split_train_internal`` 切成
   sub-train（≤2022-12-31，3,164,780 行）与 validation（2023 全年，1,291,331 行）；
2. 用 sub-train 重训一个 **nb_v0**（模拟"旧版本/候选"），成对落盘到
   ``models/nb_v0.joblib`` + ``models/nb_v0.model_card.json``（``nb_v1.*`` 只读）；
3. 在 2023 全量验证切片上分别给 nb_v1（当前版本）与 nb_v0（候选）打分，跑门禁：
   候选须同时满足 ``macro F1 ≥ nb_v1 - 0.005`` 且
   ``monetary precision ≥ nb_v1 - 0.010``，才允许切换；
4. 在临时目录训练一个**故意损坏**的候选 ``nb_drill_bad``（≤2022 抽 2 万行、标签循环
   错位 +1），验证：结构/启动校验全过，但门禁拒绝、服务仍指向 nb_v1、nb_v1 字节未变；
5. 回滚演练：配置指针 ``CFPB_MODEL_VERSION`` 由默认 nb_v1 → nb_v0 → 恢复 nb_v1，
   用服务层 ``PredictionService`` + ``api.version_payload`` / ``health_report`` 验证
   行为（不起真实 uvicorn；并实测一次 CLI 子进程按 ``--model-version`` 切换的墙钟）；
6. 全程记录耗时/峰值 RSS，生成 ``data/retrain_drill.json`` 与三张
   ``figures/fig23_*.png``。

门禁容忍度是**预先写死的设计常量**（不是看结果后调出来的）：

- ``MACRO_F1_TOL = 0.005``：约等于 1% 相对降幅；2023 全量切片（129 万行）上
  macro F1 的 bootstrap 95% CI 半宽约 0.001 量级，0.005 远在抽样噪声之外，
  是"允许轻微等价波动、但不接受实质变差"的业务等价带；
- ``MONETARY_PRECISION_TOL = 0.010``：monetary 是 1.6% 占比的稀有类，precision
  在 0.20 附近，0.010 约 5% 相对降幅且高于其二项标准误数倍，既能容忍稀有类
  预测数波动，又不会让"稀有类 precision 明显恶化"的候选过关。

运行::

    python scripts_dev/retrain_drill.py
    python scripts_dev/retrain_drill.py --skip-figures
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import api as api_mod  # noqa: E402
import model_full as MF  # noqa: E402
import model_pilot as MP  # noqa: E402
import service as service_mod  # noqa: E402
import train_nb  # noqa: E402
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402

# --------------------------------------------------------------------------- #
# 配置（门禁容差是设计常量，先于演练结果固定）
# --------------------------------------------------------------------------- #

DEFAULT_TRAIN = ROOT / "data" / "train.parquet"
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_FIG_DIR = ROOT / "figures"
DEFAULT_OUT = ROOT / "data" / "retrain_drill.json"
SYSTEM_EVAL_JSON = ROOT / "data" / "system_eval.json"
TAU_CALIBRATION_JSON = ROOT / "data" / "tau_calibration.json"

INCUMBENT_VERSION = "nb_v1"
CANDIDATE_VERSION = "nb_v0"
BAD_VERSION = "nb_drill_bad"

NB_ALPHA = 0.1
BAD_SAMPLE_ROWS = 20_000
BAD_SEED = 42
SCORE_CHUNK_ROWS = 200_000

MACRO_F1_TOL = 0.005
MONETARY_PRECISION_TOL = 0.010

GATE_RULE_TEXT = (
    "候选在 2023 全年验证切片（1,291,331 行，train 内最新年份）上须同时满足："
    "macro F1 ≥ nb_v1 - 0.005 且 monetary precision ≥ nb_v1 - 0.010；"
    "两项任一失败即 reject，服务指针保持当前版本"
)

MEMORY_BUDGET_MB = 4096.0
MONETARY_CLASS = service_mod.MONETARY_CLASS

FIG_FILES = {
    "version_timeline": "fig23_version_timeline.png",
    "gate_decision": "fig23_gate_decision.png",
    "retrain_cost": "fig23_retrain_cost.png",
}

C_TEAL = "#2e7d6e"
C_BLUE = "#2e6e8e"
C_AMBER = "#b5894a"
C_RED = "#b00020"
C_GREY = "#5b6b73"
C_LIGHT = "#9aa5ab"


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #

def now_iso() -> str:
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


@contextmanager
def env_override(name: str, value: str | None):
    """临时设置/清除环境变量，退出时恢复原状（哪怕中途抛错）。"""
    old = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def resolve_env_version() -> str:
    """与 ``api.create_app`` 同一条解析：CFPB_MODEL_VERSION 未设置时用默认 nb_v1。"""
    return api_mod._env_default("CFPB_MODEL_VERSION", service_mod.DEFAULT_VERSION)


# --------------------------------------------------------------------------- #
# 门禁（纯函数，测试可直接调用）
# --------------------------------------------------------------------------- #

def summarize_metrics(metrics: dict) -> dict:
    """把 ``model_full.metrics_from_codes`` 的结果压成门禁/报告要用的摘要。"""
    per_class = metrics["per_class"]
    monetary = per_class[MONETARY_CLASS]
    accuracy = float(metrics["accuracy"])
    return {
        "n_rows": int(metrics["n_rows"]),
        "accuracy": round(accuracy, 6),
        "error_rate": round(1.0 - accuracy, 6),
        "macro_f1": round(float(metrics["macro_f1"]), 6),
        "macro_f1_ci95": {
            "lo": metrics.get("ci_lo"),
            "hi": metrics.get("ci_hi"),
            "width": metrics.get("ci_width"),
            "boot_std": (metrics.get("bootstrap") or {}).get("std"),
            "n_boot": (metrics.get("bootstrap") or {}).get("n_boot"),
            "seed": (metrics.get("bootstrap") or {}).get("seed"),
        },
        "per_class": per_class,
        "confusion_matrix": metrics["confusion_matrix"],
        "monetary_precision": round(float(monetary["precision"]), 6),
        "monetary_recall": round(float(monetary["recall"]), 6),
        "monetary_f1": round(float(monetary["f1"]), 6),
    }


def evaluate_gate(incumbent_metrics: dict, candidate_metrics: dict, *,
                  macro_tol: float = MACRO_F1_TOL,
                  monetary_tol: float = MONETARY_PRECISION_TOL) -> dict:
    """门禁判定：macro F1 与 monetary precision 双指标 AND。

    ``incumbent_metrics`` / ``candidate_metrics`` 只需含 ``macro_f1`` 与
    ``per_class[monetary]["precision"]``（或摘要里的 ``monetary_precision``）。
    ``delta = candidate - incumbent``；``passed = delta >= -tolerance``（含等号）。
    """
    def _monetary_p(m: dict) -> float:
        if "monetary_precision" in m:
            return float(m["monetary_precision"])
        return float(m["per_class"][MONETARY_CLASS]["precision"])

    specs = [
        ("macro_f1", "macro_f1", float(incumbent_metrics["macro_f1"]),
         float(candidate_metrics["macro_f1"]), float(macro_tol)),
        ("monetary_precision", "monetary_precision", _monetary_p(incumbent_metrics),
         _monetary_p(candidate_metrics), float(monetary_tol)),
    ]
    checks = []
    for metric, short, inc_v, cand_v, tol in specs:
        delta = round(cand_v - inc_v, 6)
        floor = round(inc_v - tol, 6)
        passed = delta >= -tol - 1e-9
        checks.append({
            "metric": metric,
            "short": short,
            "incumbent": round(inc_v, 6),
            "candidate": round(cand_v, 6),
            "delta": delta,
            "tolerance": tol,
            "allowed_floor": floor,
            "margin_vs_floor": round(delta + tol, 6),
            "passed": bool(passed),
        })
    failed = [c["metric"] for c in checks if not c["passed"]]
    deltas = {c["metric"]: c["delta"] for c in checks}
    return {
        "rule": GATE_RULE_TEXT,
        "tolerances": {"macro_f1": float(macro_tol),
                       "monetary_precision": float(monetary_tol)},
        "checks": checks,
        "deltas": deltas,
        "failed_metrics": failed,
        "decision": "allow" if not failed else "reject",
    }


# --------------------------------------------------------------------------- #
# 打分：分块 transform + predict_proba，避免 129 万行一次性占满内存
# --------------------------------------------------------------------------- #

def score_bundle(bundle: dict, val_df: pd.DataFrame, y_true_codes: np.ndarray, *,
                 chunk_rows: int = SCORE_CHUNK_ROWS) -> tuple[dict, float]:
    encoder = bundle["encoder"]
    model = bundle["model"]
    features = list(bundle["features"])
    n = len(val_df)
    preds = np.empty(n, dtype=np.int8)
    t0 = time.perf_counter()
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        frame = val_df.iloc[start:stop][features]
        matrix = encoder.transform(frame)
        proba = model.predict_proba(matrix)
        preds[start:stop] = np.asarray(proba.argmax(axis=1), dtype=np.int8)
        del matrix, proba, frame
    seconds = time.perf_counter() - t0
    metrics = MF.metrics_from_codes(y_true_codes, preds)
    return metrics, seconds


def precision_se(metrics: dict) -> float | None:
    """monetary precision 的二项近似标准误（分母 = 预测为 monetary 的条数）。"""
    cm = np.asarray(metrics["confusion_matrix"], dtype=float)
    k = len(TARGET_CLASSES)
    col = int(np.argmax([1 if c == MONETARY_CLASS else 0 for c in TARGET_CLASSES]))
    denom = float(cm[:, col].sum())
    p = float(metrics["per_class"][MONETARY_CLASS]["precision"])
    if denom <= 0:
        return None
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / denom))


# --------------------------------------------------------------------------- #
# 候选版本训练与产物
# --------------------------------------------------------------------------- #

def train_and_save_candidate(train_df: pd.DataFrame, *, models_dir: Path,
                             version: str, train_path_label: str) -> tuple[dict, dict, dict]:
    """复用 train_nb.train_bundle 训练并落盘 joblib（卡片留待门禁后写）。"""
    probe = MP.ResourceProbe()
    t0 = time.perf_counter()
    with probe:
        bundle, card = train_nb.train_bundle(
            train_df, alpha=NB_ALPHA, version=version,
            train_path=train_path_label, verbose=False,
        )
    train_bundle_seconds = time.perf_counter() - t0
    peak_mb = probe.peak_mb

    t0 = time.perf_counter()
    bundle_path = train_nb.save_bundle(bundle, models_dir, version)
    serialize_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    train_nb._self_check(bundle_path, verbose=False)
    self_check_seconds = time.perf_counter() - t0

    card["measurements"]["serialize_seconds"] = round(serialize_seconds, 2)
    card["measurements"]["peak_rss_mb"] = round(peak_mb, 1) if peak_mb else None
    card["measurements"]["total_seconds"] = round(
        train_bundle_seconds + serialize_seconds + self_check_seconds, 2)

    timing = {
        "train_bundle_seconds": round(train_bundle_seconds, 3),
        "serialize_seconds": round(serialize_seconds, 3),
        "self_check_seconds": round(self_check_seconds, 3),
        "total_seconds": round(
            train_bundle_seconds + serialize_seconds + self_check_seconds, 3),
        "peak_rss_mb": round(peak_mb, 1) if peak_mb else None,
        "bundle_bytes": int(bundle_path.stat().st_size),
        "bundle_sha256": sha256_file(bundle_path),
    }
    return bundle, card, timing


def make_bad_training_slice(sub_df: pd.DataFrame, *, n_rows: int = BAD_SAMPLE_ROWS,
                            seed: int = BAD_SEED) -> pd.DataFrame:
    """构造故意损坏的训练切片：≤2022 抽样 + 标签循环错位 +1。"""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(sub_df), size=min(n_rows, len(sub_df)), replace=False))
    bad = sub_df.iloc[idx].reset_index(drop=True).copy()
    shift = {TARGET_CLASSES[i]: TARGET_CLASSES[(i + 1) % len(TARGET_CLASSES)]
             for i in range(len(TARGET_CLASSES))}
    mapped = bad[TARGET].astype(object).map(shift)
    if mapped.isna().any():
        raise ValueError("标签循环错位映射出现未覆盖类别")
    bad[TARGET] = pd.Categorical(mapped, categories=TARGET_CLASSES)
    return bad


# --------------------------------------------------------------------------- #
# 服务探针（不启真实 uvicorn：直连服务层 + API 纯函数）
# --------------------------------------------------------------------------- #

def probe_service(version: str, probe_records: list[dict], *,
                  models_dir: Path = DEFAULT_MODELS_DIR) -> dict:
    """构造 PredictionService（启动校验）→ health/version → 3 条探针预测。"""
    t0 = time.perf_counter()
    svc = service_mod.PredictionService(version, models_dir=models_dir)
    construct_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    health_http, health_body = api_mod.health_report(svc)
    version_payload = api_mod.version_payload(svc)
    predictions = []
    for record in probe_records:
        out = svc.predict(record)
        confidence = out.get("confidence") or {}
        probabilities = out.get("probabilities") or {}
        predictions.append({
            "status": out["status"],
            "model_version": out["model_version"],
            "prediction": out["prediction"],
            "max_probability": (round(float(confidence["max_probability"]), 6)
                                if confidence else None),
            "probabilities": {k: round(float(v), 6)
                              for k, v in probabilities.items()},
            "needs_review": bool(out["needs_review"]),
            "warning_count": len(out.get("warnings") or []),
            "http_status": (200 if out["status"] in ("ok", "warning") else 422),
        })
    probe_seconds = time.perf_counter() - t0
    return {
        "requested_version": version,
        "resolved_model_version": svc.model_version,
        "bundle_path": str(svc.bundle_path),
        "card_path": str(svc.card_path),
        "construct_ms": round(construct_seconds * 1000, 2),
        "probe_seconds_ms": round(probe_seconds * 1000, 2),
        "startup_to_ready_ms": round((construct_seconds + probe_seconds) * 1000, 2),
        "health_http": int(health_http),
        "health_ok": bool(health_http == 200),
        "health_status": health_body.get("status"),
        "health_checks": health_body.get("checks"),
        "version_payload": version_payload,
        "predictions": predictions,
    }


def signature(service_probe: dict) -> list:
    return [
        (p["status"], p["model_version"], p["prediction"], p["max_probability"],
         tuple(sorted(p["probabilities"].items())))
        for p in service_probe["predictions"]
    ]


def pick_probe_records(val_df: pd.DataFrame, y_codes: np.ndarray, *,
                       scan_rows: int = 30_000) -> list[dict]:
    """从 2023 验证切片里按真实类别各挑一条合法记录（3 条探针）。"""
    records = []
    seen = set()
    limit = min(scan_rows, len(val_df))
    for i in range(limit):
        code = int(y_codes[i])
        if code in seen:
            continue
        row = val_df.iloc[i]
        record = {field: str(row[field]) for field in FEATURES}
        if any((not value.strip()) or value.lower() == "nan" for value in record.values()):
            continue
        records.append(record)
        seen.add(code)
        if len(seen) == len(TARGET_CLASSES):
            break
    if len(records) < len(TARGET_CLASSES):
        raise RuntimeError(f"只从验证切片挑到 {len(records)} 条合法探针记录")
    return records


def cli_version_subprocess(version: str) -> dict:
    """真实子进程：按 ``--model-version`` 切换服务版本，测进程级切换墙钟。"""
    cmd = [sys.executable, "src/cli.py", "version",
           "--model-version", version, "--json"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", timeout=120)
    elapsed = time.perf_counter() - t0
    parsed = None
    if proc.returncode == 0:
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        parsed = json.loads(lines[-1]) if lines else None
    return {
        "command": f'"{Path(sys.executable).name}" src/cli.py version '
                   f'--model-version {version} --json',
        "returncode": int(proc.returncode),
        "wall_seconds": round(elapsed, 3),
        "model_version": parsed.get("model_version") if parsed else None,
        "bundle_path": parsed.get("bundle_path") if parsed else None,
        "fingerprint_sha256": ((parsed or {}).get("fingerprint") or {}).get("sha256"),
    }


# --------------------------------------------------------------------------- #
# 图表（matplotlib → figures/fig23_*.png）
# --------------------------------------------------------------------------- #

def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def render_figures(payload: dict, fig_dir: Path) -> dict:
    import matplotlib.dates as mdates
    from matplotlib.patches import FancyBboxPatch
    plt = _setup_matplotlib()
    fig_dir.mkdir(parents=True, exist_ok=True)
    gate = payload["gate"]
    bad = payload["rejection_drill"]
    rb = payload["rollback_drill"]
    timing = payload["timing"]
    cost = payload["cost_claim"]
    versions = payload["versions"]
    rendered = {}

    # ---------------- 图 23a：版本时间线 + 指针轨迹 ---------------- #
    fig = plt.figure(figsize=(12.6, 4.9), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])
    x_start = pd.Timestamp("2011-12-01")
    x_end = pd.Timestamp("2024-02-01")
    ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01"),
               color=C_AMBER, alpha=0.16, zorder=0)
    rows = [
        (0, "nb_v1\n（当前线上）", "2011-12-01", "2023-12-31",
         versions["incumbent"]["train_rows"], C_TEAL, "nb_v1（当前线上）"),
        (1, "nb_v0\n（≤2022 候选）", "2011-12-01", "2022-12-31",
         versions["candidate"]["train_rows"], C_BLUE, "nb_v0（≤2022 重训候选）"),
    ]
    for y, ylabel, dmin, dmax, nrows, color, legend_name in rows:
        start = pd.Timestamp(dmin)
        end = pd.Timestamp(dmax)
        ax.barh(y, (end - start).days, left=start, height=0.44,
                color=color, alpha=0.88, edgecolor="white", linewidth=1.0, zorder=2)
        mid = start + (end - start) / 2
        ax.text(mid, y, f"训练窗口 {dmin} ~ {dmax} · {nrows:,} 行",
                ha="center", va="center", color="white", fontsize=8.3,
                fontweight="bold", zorder=4)
    ax.axvline(pd.Timestamp("2023-01-01"), color=C_AMBER, linestyle="--",
               linewidth=1.1, zorder=3)
    ax.text(pd.Timestamp("2022-05-01"), 1.73,
            "门禁验证切片：2023 全年\n1,291,331 行（时间外、全量）",
            ha="center", va="center", fontsize=8.2, color="#8a6320",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#fbf4e6",
                  "edgecolor": C_AMBER, "linewidth": 0.8})
    ax.annotate("", xy=(pd.Timestamp("2023-07-01"), 1.30),
                xytext=(pd.Timestamp("2022-11-15"), 1.60),
                arrowprops={"arrowstyle": "->", "color": C_AMBER, "lw": 1.0,
                            "connectionstyle": "arc3,rad=-0.15"})
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r[1] for r in rows], fontsize=8.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(x_start, x_end)
    ax.set_ylim(-0.55, 2.02)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", labelsize=8.4)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("训练数据窗口 vs 2023 验证切片（nb_v0 严格时间外；nb_v1 含 2023，口径偏乐观）",
                 fontsize=9.6)
    ax.text(0.005, -0.245,
            "切分：model_full.split_train_internal → model_pilot.time_split；"
            "sub-train 行数 3,164,780，validation 行数 1,291,331，两段无日期交叉",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color=C_GREY)

    axr = fig.add_subplot(gs[0, 1])
    axr.set_xlim(0, 1)
    axr.set_ylim(0, 1)
    axr.axis("off")
    axr.set_title("部署指针（CFPB_MODEL_VERSION）演练轨迹", fontsize=9.6)

    gate_decision_cn = gate["decision"].upper()
    gate_box_color = "#e6f2ee" if gate["decision"] == "allow" else "#fde8e8"
    gate_box_edge = C_TEAL if gate["decision"] == "allow" else C_RED
    post_gate_pointer = payload["service_after_rejection"]["resolved_model_version"]
    restored_identical = rb["verification"]["restored_identical_to_baseline"]
    boxes = [
        (0.86, "#e6f2ee", C_TEAL,
         "基线：指针 = nb_v1（当前线上）",
         f"启动就绪 {rb['baseline']['startup_to_ready_ms']:.1f} ms；3 条探针记录"),
        (0.61, gate_box_color, gate_box_edge,
         f"① nb_v0 门禁：{gate_decision_cn}",
         f"macro F1 Δ={gate['deltas']['macro_f1']:+.4f}；指针 → {post_gate_pointer}"),
        (0.36, "#fde8e8", C_RED,
         f"② nb_drill_bad 门禁：{bad['gate']['decision'].upper()}",
         "结构校验通过仍被拦 → 指针保持 nb_v1；nb_v1 字节未变"),
        (0.11, "#eef2f5", C_BLUE,
         "③ 回滚演练：nb_v1 → nb_v0 → nb_v1",
         f"探针 3/3 版本切换；恢复与基线逐位一致={restored_identical}"),
    ]
    heights = 0.16
    for y, face, edge, title, sub in boxes:
        patch = FancyBboxPatch((0.04, y - heights / 2), 0.92, heights,
                               boxstyle="round,pad=0.012,rounding_size=0.035",
                               facecolor=face, edgecolor=edge, linewidth=1.1)
        axr.add_patch(patch)
        axr.text(0.5, y + 0.030, title, ha="center", va="center",
                 fontsize=8.2, fontweight="bold", color="#1f2a2e")
        axr.text(0.5, y - 0.032, sub, ha="center", va="center",
                 fontsize=7.2, color=C_GREY)
    for y_top, y_bottom in ((0.78, 0.69), (0.53, 0.44), (0.28, 0.19)):
        axr.annotate("", xy=(0.5, y_bottom), xytext=(0.5, y_top),
                     arrowprops={"arrowstyle": "->", "color": C_LIGHT, "lw": 1.2})

    fig.suptitle("图 23a  版本时间线（训练窗口 / 验证切片）与演练中的部署指针轨迹",
                 fontsize=11.6, y=0.985)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.86, bottom=0.12)
    out = fig_dir / FIG_FILES["version_timeline"]
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    rendered["version_timeline"] = out.name

    # ---------------- 图 23b：门禁判定（指标差 + 两候选裁决矩阵） ---------------- #
    metrics_labels = [
        ("macro_f1", "macro F1\n(主指标，容差 0.005)"),
        ("monetary_precision", "monetary precision\n(容差 0.010)"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=150,
                                   gridspec_kw={"width_ratios": [1.0, 1.2],
                                                "wspace": 0.20})
    xs = np.arange(2)
    deltas = [gate["checks"][0]["delta"], gate["checks"][1]["delta"]]
    colors = [C_TEAL if c["passed"] else C_RED for c in gate["checks"]]
    bars = ax1.bar(xs, deltas, width=0.44, color=colors, alpha=0.85, zorder=3)
    ax1.axhline(0, color=C_GREY, linewidth=0.9, zorder=1)
    for i, check in enumerate(gate["checks"]):
        tol = check["tolerance"]
        ax1.hlines(-tol, i - 0.36, i + 0.36, colors=C_AMBER, linestyles="--",
                   linewidth=1.8, zorder=4)
        ax1.text(i + 0.38, -tol, f"容差下限 -{tol:.3f}", ha="left", va="center",
                 fontsize=7.4, color="#8a6320")
        delta = check["delta"]
        status = "PASS" if check["passed"] else "FAIL"
        if delta < 0:
            ax1.text(i, delta - 0.0006, f"Δ={delta:+.4f}\n{status}",
                     ha="center", va="top", fontsize=8.2, color=colors[i],
                     fontweight="bold", zorder=5)
        else:
            ax1.text(i, delta + 0.0006, f"Δ={delta:+.4f}  {status}",
                     ha="center", va="bottom", fontsize=8.2, color=colors[i],
                     fontweight="bold", zorder=5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([m[1] for m in metrics_labels], fontsize=8.0)
    lo = min(min(deltas), -max(c["tolerance"] for c in gate["checks"]))
    hi = max(max(deltas), 0.0)
    ax1.set_ylim(lo - 0.0040, hi + 0.0115)
    ax1.set_xlim(-0.62, 1.72)
    ax1.set_ylabel("nb_v0 指标 − nb_v1 指标（负值=变差）", fontsize=8.8)
    ax1.set_title("候选 nb_v0（≤2022 重训）相对 nb_v1 的指标差（放大坐标）",
                  fontsize=9.3)
    ax1.grid(axis="y", alpha=0.25, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8)
    inc_box = (
        f"nb_v1 基准：macro F1={gate['incumbent']['macro_f1']:.4f}，"
        f"monetary P={gate['incumbent']['monetary_precision']:.4f}\n"
        f"nb_v0 候选：macro F1={gate['candidate']['macro_f1']:.4f}，"
        f"monetary P={gate['candidate']['monetary_precision']:.4f}\n"
        f"裁决：{gate['decision'].upper()}．"
        f"其他指标（非门禁项）：nb_v0 accuracy={gate['candidate']['accuracy']:.4f}，"
        f"error_rate={gate['candidate']['error_rate']:.4f}"
    )
    ax1.text(0.015, 0.985, inc_box, transform=ax1.transAxes, ha="left", va="top",
             fontsize=7.3, color="#1f2a2e",
             bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f7f8f9",
                   "edgecolor": C_LIGHT, "linewidth": 0.7})

    # 两候选 × 两指标 × 裁决 的矩阵
    rows = [
        (CANDIDATE_VERSION + "\n(≤2022 重训)", gate),
        (BAD_VERSION + "\n(标签错位)", bad["gate"]),
    ]
    ax2.set_xlim(0, 3.0)
    ax2.set_ylim(0, 2.55)
    ax2.axis("off")
    col_centers = [0.5, 1.5, 2.5]
    headers = ["macro F1\nΔ / 容差", "monetary P\nΔ / 容差", "门禁裁决"]
    for cx, head in zip(col_centers, headers):
        ax2.text(cx, 2.34, head, ha="center", va="center", fontsize=8.4,
                 fontweight="bold", color="#1f2a2e")
    row_ys = [1.62, 0.70]
    for r_idx, (row_label, g) in enumerate(rows):
        y = row_ys[r_idx]
        ax2.text(-0.04, y, row_label, ha="right", va="center", fontsize=8.3,
                 color="#1f2a2e", fontweight="bold")
        for c_idx in range(2):
            check = g["checks"][c_idx]
            passed = check["passed"]
            face = "#e6f2ee" if passed else "#fde8e8"
            edge = C_TEAL if passed else C_RED
            tcolor = C_TEAL if passed else C_RED
            ax2.add_patch(FancyBboxPatch(
                (c_idx + 0.06, y - 0.32), 0.88, 0.64,
                boxstyle="round,pad=0.015,rounding_size=0.05",
                facecolor=face, edgecolor=edge, linewidth=0.9))
            ax2.text(c_idx + 0.5, y + 0.13,
                     "PASS" if passed else "FAIL", ha="center", va="center",
                     fontsize=8.8, fontweight="bold", color=tcolor)
            ax2.text(c_idx + 0.5, y - 0.11,
                     f"Δ={check['delta']:+.4f}\n±{check['tolerance']:.3f}",
                     ha="center", va="center", fontsize=7.0, color=C_GREY)
        dec = g["decision"]
        dec_face = "#e6f2ee" if dec == "allow" else "#fde8e8"
        dec_edge = C_TEAL if dec == "allow" else C_RED
        ax2.add_patch(FancyBboxPatch(
            (2.06, y - 0.32), 0.88, 0.64,
            boxstyle="round,pad=0.015,rounding_size=0.05",
            facecolor=dec_face, edgecolor=dec_edge, linewidth=1.3))
        ax2.text(2.5, y, "ALLOW" if dec == "allow" else "REJECT",
                 ha="center", va="center", fontsize=9.2,
                 fontweight="bold", color=dec_edge)
    footer = (
        f"nb_drill_bad 绝对值：macro F1={bad['metrics']['macro_f1']:.4f}，"
        f"monetary P={bad['metrics']['monetary_precision']:.4f}\n"
        f"（结构/启动校验通过：{bad['structural_startup_check'].get('started')}；"
        f"门禁 {bad['gate']['decision'].upper()}）"
    )
    ax2.text(0.0, 0.08, footer, ha="left", va="center", fontsize=7.4,
             color=C_GREY,
             bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7f8f9",
                   "edgecolor": C_LIGHT, "linewidth": 0.7})
    ax2.set_title("两候选门禁对照：两次模拟都被拦住，服务保持 nb_v1",
                  fontsize=9.3)
    fig.suptitle("图 23b  门禁判定：指标差是否越过容差，是否拦住不合格切换",
                 fontsize=11.6, y=1.01)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.14, wspace=0.20)
    out = fig_dir / FIG_FILES["gate_decision"]
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    rendered["gate_decision"] = out.name

    # ---------------- 图 23c：分阶段耗时 ---------------- #
    stages = [
        ("读取 train + 时间切分\n(4.46M → 3.16M / 1.29M)", timing["load_split_seconds"], C_BLUE),
        ("nb_v0 重训\n(train_bundle + 落盘 + 回读自检)", timing["nb_v0_train_total_seconds"], C_TEAL),
        ("门禁评估\n(nb_v1 + nb_v0 × 129 万行全量打分)", timing["gate_eval_seconds"], C_TEAL),
        ("拒绝演练\n(坏候选训练 + 结构校验 + 全量打分)", timing["rejection_drill_seconds"], C_AMBER),
        ("回滚演练\n(3 次服务构造 + 3 条探针 + 2 次 CLI 子进程)", timing["rollback_drill_seconds"], C_GREY),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 4.7), dpi=150)
    labels = [s[0] for s in stages]
    values = [float(s[1]) for s in stages]
    colors = [s[2] for s in stages]
    ys = np.arange(len(stages))
    ax.barh(ys, values, height=0.54, color=colors, alpha=0.86, zorder=3)
    for y, value in zip(ys, values):
        ax.text(value + max(values) * 0.015, y, f"{value:.2f} s",
                va="center", ha="left", fontsize=8.6, fontweight="bold",
                color="#1f2a2e", zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("墙钟耗时（秒，CPU 单进程）", fontsize=8.8)
    ax.set_xlim(0, max(values) * 1.22)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.set_title("图 23c  一次重训演练的分阶段墙钟耗时与内存余量", fontsize=11.2, pad=10)
    peak_mb = payload["resources"]["peak_rss_mb"]
    share = (peak_mb / MEMORY_BUDGET_MB) if peak_mb is not None else None
    note = (
        f"NB 自身拟合仅 {cost['nb_v0_fit_seconds']:.2f} s，"
        f"one-hot 编码 {cost['nb_v0_encode_seconds']:.2f} s\n"
        f"管线合计（不含绘图）{timing['pipeline_total_seconds']:.1f} s；"
        f"峰值 RSS {peak_mb:.1f} MB / {MEMORY_BUDGET_MB:,.0f} MB 预算（{share:.1%}）\n"
        f"对照 T9：真实 uvicorn 冷启动中位 "
        f"{payload['references']['system_eval_cold_start_api_median_seconds']:.2f} s"
    )
    ax.text(0.995, -0.23, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.8, color="#1f2a2e",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f8f9",
                  "edgecolor": C_LIGHT, "linewidth": 0.8})
    fig.subplots_adjust(left=0.34, right=0.965, top=0.90, bottom=0.31)
    out = fig_dir / FIG_FILES["retrain_cost"]
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    rendered["retrain_cost"] = out.name

    return rendered


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def run_drill(*, train_path: Path = DEFAULT_TRAIN,
              models_dir: Path = DEFAULT_MODELS_DIR,
              fig_dir: Path = DEFAULT_FIG_DIR,
              out_path: Path = DEFAULT_OUT,
              skip_figures: bool = False,
              verbose: bool = True) -> dict:
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    outer_probe = MP.ResourceProbe()
    t_script = time.perf_counter()
    outer_probe.__enter__()
    try:
        log("== T10 重训演练开始 ==")

        # ---- 0. 基线快照：nb_v1 哈希 + T9/T7 引用 ---- #
        nb_v1_joblib = models_dir / f"{INCUMBENT_VERSION}.joblib"
        nb_v1_card = models_dir / f"{INCUMBENT_VERSION}.model_card.json"
        hashes_before = {
            "joblib_sha256": sha256_file(nb_v1_joblib),
            "card_sha256": sha256_file(nb_v1_card),
            "joblib_bytes": int(nb_v1_joblib.stat().st_size),
            "card_bytes": int(nb_v1_card.stat().st_size),
        }
        system_eval = load_json(SYSTEM_EVAL_JSON)
        tau_cal = load_json(TAU_CALIBRATION_JSON)
        nb_v1_existing_card = load_json(nb_v1_card)
        api_cold = system_eval["latency"]["cold_start"]["api"]
        cli_cold = system_eval["latency"]["cold_start"]["cli"]

        # ---- 1. 读 train + 时间切分 ---- #
        log(f"[1] 读取 {train_path.name} 并切分 ≤2022 / 2023 ...")
        t0 = time.perf_counter()
        train_df = MF.load_parquet(train_path, train_nb.COLUMNS, "训练集")
        sub_df, val_df = MF.split_train_internal(train_df)
        y_val_codes = MF.encode_labels_fast(val_df[TARGET])
        probe_records = pick_probe_records(val_df, y_val_codes)
        del train_df
        gc.collect()
        load_split_seconds = time.perf_counter() - t0
        split_info = {
            "sub_train_rows": int(len(sub_df)),
            "sub_train_date_min": sub_df["Date received"].min().strftime("%Y-%m-%d"),
            "sub_train_date_max": sub_df["Date received"].max().strftime("%Y-%m-%d"),
            "validation_rows": int(len(val_df)),
            "validation_date_min": val_df["Date received"].min().strftime("%Y-%m-%d"),
            "validation_date_max": val_df["Date received"].max().strftime("%Y-%m-%d"),
            "disjoint": bool(sub_df["Date received"].max() < val_df["Date received"].min()),
        }
        log(f"    sub-train {len(sub_df):,} 行 / validation {len(val_df):,} 行 "
            f"（{load_split_seconds:.2f}s）")

        # ---- 2. 重训候选 nb_v0（≤2022） ---- #
        log("[2] 用 ≤2022 切片重训 nb_v0 并落盘 ...")
        bundle_v0, card_v0, train_timing = train_and_save_candidate(
            sub_df, models_dir=models_dir, version=CANDIDATE_VERSION,
            train_path_label="data/train.parquet[Date received<=2022-12-31]",
        )
        log(f"    nb_v0 落盘 {train_timing['total_seconds']:.2f}s，"
            f"拟合 {card_v0['measurements']['fit_seconds']}s，"
            f"编码 {card_v0['measurements']['encode_seconds']}s")

        # ---- 3. 基线服务探针（默认配置 → nb_v1） ---- #
        log("[3] 服务基线探针（默认配置 → nb_v1）...")
        baseline = probe_service(resolve_env_version(), probe_records, models_dir=models_dir)
        baseline_api_app_version = api_mod.create_app(
            models_dir=models_dir).state.model_version
        if baseline["resolved_model_version"] != INCUMBENT_VERSION:
            raise RuntimeError(f"基线指针不是 nb_v1：{baseline['resolved_model_version']}")
        log(f"    baseline={baseline['resolved_model_version']}, "
            f"启动就绪 {baseline['startup_to_ready_ms']:.1f} ms")

        # ---- 4. 门禁评估 nb_v0 vs nb_v1（2023 全量切片） ---- #
        log("[4] 2023 验证切片全量门禁评估（nb_v1 基准 + nb_v0 候选）...")
        t0 = time.perf_counter()
        bundle_v1 = train_nb.load_bundle(nb_v1_joblib)
        m_v1_raw, sec_v1 = score_bundle(bundle_v1, val_df, y_val_codes)
        m_v0_raw, sec_v0 = score_bundle(bundle_v0, val_df, y_val_codes)
        incumbent_metrics = summarize_metrics(m_v1_raw)
        candidate_metrics = summarize_metrics(m_v0_raw)
        gate = evaluate_gate(incumbent_metrics, candidate_metrics)
        gate_eval_seconds = time.perf_counter() - t0
        gate["incumbent"] = incumbent_metrics
        gate["candidate"] = candidate_metrics
        gate["scoring_seconds"] = {"nb_v1": round(sec_v1, 3),
                                   "nb_v0": round(sec_v0, 3),
                                   "total_wall": round(gate_eval_seconds, 3)}
        gate["validation_slice"] = {
            "path": "data/train.parquet",
            "date_min": split_info["validation_date_min"],
            "date_max": split_info["validation_date_max"],
            "rows": split_info["validation_rows"],
            "note": ("nb_v0 未见过 2023（严格时间外）；nb_v1 训练含 2023，"
                     "其指标为拟合内口径（偏乐观），门禁比较对候选更保守"),
        }
        gate["precision_se"] = precision_se(m_v1_raw)
        log(f"    nb_v1 macro F1={incumbent_metrics['macro_f1']:.4f} / "
            f"monetary P={incumbent_metrics['monetary_precision']:.4f}")
        log(f"    nb_v0 macro F1={candidate_metrics['macro_f1']:.4f} / "
            f"monetary P={candidate_metrics['monetary_precision']:.4f}")
        log(f"    门禁裁决：{gate['decision'].upper()}（失败项 {gate['failed_metrics']}）")

        # 门禁结果写入 nb_v0 卡片（成对留痕）
        card_v0["retraining_audit"] = {
            "task": "阶段四 T10 重训演练",
            "role": "模拟旧版本/候选（用 ≤2022 切片重训）",
            "trigger": {
                "kind": "drill_simulated_periodic",
                "script": "scripts_dev/retrain_drill.py",
                "note": "演练模拟定期重训；生产触发条件见 docs/retraining_ops.md",
            },
            "training_slice": {
                "source": "data/train.parquet",
                "date_min": split_info["sub_train_date_min"],
                "date_max": split_info["sub_train_date_max"],
                "rows": split_info["sub_train_rows"],
            },
            "gate": {
                "validation_slice": "2023-01-01 ~ 2023-12-31（1,291,331 行）",
                "rule": gate["rule"],
                "tolerances": gate["tolerances"],
                "checks": gate["checks"],
                "deltas": gate["deltas"],
                "decision": gate["decision"],
                "failed_metrics": gate["failed_metrics"],
                "incumbent_version": INCUMBENT_VERSION,
                "evaluated_at": now_iso(),
                "evidence_file": "data/retrain_drill.json",
            },
            "deployment_outcome": (
                "门禁拒绝：未切换为线上版本，产物保留供审计与复现"
                if gate["decision"] == "reject" else
                "门禁允许：演练中可将配置指针切到该版本"
            ),
        }
        t0 = time.perf_counter()
        card_path_v0 = train_nb.write_card(card_v0, models_dir, CANDIDATE_VERSION)
        card_write_seconds = time.perf_counter() - t0
        train_timing["card_write_seconds"] = round(card_write_seconds, 3)
        reloaded_v0 = train_nb.load_bundle(models_dir / f"{CANDIDATE_VERSION}.joblib")

        # ---- 5. 拒绝后服务仍指向 nb_v1 ---- #
        probe_records_after_gate = probe_service(resolve_env_version(), probe_records,
                                                 models_dir=models_dir)
        gate_rejected_kept_nb_v1 = (
            gate["decision"] != "reject"
            or (probe_records_after_gate["resolved_model_version"] == INCUMBENT_VERSION
                and signature(probe_records_after_gate) == signature(baseline))
        )
        log(f"[5] 门禁后服务指针：{probe_records_after_gate['resolved_model_version']}，"
            f"与基线一致={signature(probe_records_after_gate) == signature(baseline)}")

        # ---- 6. 坏候选拒绝演练（临时目录，不污染 models/） ---- #
        log("[6] 构造并尝试切换损坏候选 nb_drill_bad（临时目录）...")
        with tempfile.TemporaryDirectory(prefix="cfpb_bad_candidate_") as tmp:
            tmp_dir = Path(tmp)
            t0 = time.perf_counter()
            bad_slice = make_bad_training_slice(sub_df)
            bad_bundle, bad_card, bad_train_timing = train_and_save_candidate(
                bad_slice, models_dir=tmp_dir, version=BAD_VERSION,
                train_path_label=(
                    f"data/train.parquet[<=2022-12-31 抽样 {len(bad_slice):,} 行，"
                    "标签循环错位 +1（演练故意损坏）]"),
            )
            bad_train_seconds = time.perf_counter() - t0

            # 先落卡，服务才能启动（成对产物：joblib + 模型卡缺一不可）
            train_nb.write_card(bad_card, tmp_dir, BAD_VERSION)

            # 结构/启动校验：全部通过才算"门禁是唯一拦截线"
            structural = {"started": False}
            try:
                bad_svc = service_mod.PredictionService(BAD_VERSION, models_dir=tmp_dir)
                health_http, health_body = api_mod.health_report(bad_svc)
                bad_version_payload = api_mod.version_payload(bad_svc)
                structural = {
                    "started": True,
                    "model_version": bad_svc.model_version,
                    "health_http": int(health_http),
                    "health_status": health_body.get("status"),
                    "health_checks": health_body.get("checks"),
                    "bundle_format": bad_version_payload["bundle_format"],
                    "sklearn_version": bad_version_payload["sklearn_version"],
                    "card_sklearn_version": bad_version_payload["card_sklearn_version"],
                    "features_match": list(bad_svc.features) == list(FEATURES),
                    "note": "格式号/版本号/特征顺序/sklearn 版本全部通过，服务可正常启动",
                }
            except Exception as exc:  # pragma: no cover - 正常路径不会走到
                structural = {"started": False,
                              "error": f"{type(exc).__name__}: {exc}"}

            t0 = time.perf_counter()
            m_bad_raw, sec_bad = score_bundle(bad_bundle, val_df, y_val_codes)
            bad_metrics = summarize_metrics(m_bad_raw)
            bad_gate = evaluate_gate(incumbent_metrics, bad_metrics)
            bad_eval_seconds = time.perf_counter() - t0
            bad_gate["incumbent"] = incumbent_metrics
            bad_gate["candidate"] = bad_metrics
            bad_gate["scoring_seconds"] = {"nb_drill_bad": round(sec_bad, 3)}
            if bad_gate["decision"] != "reject":
                raise RuntimeError(
                    f"拒绝演练失败：损坏候选未被门禁拦住（deltas={bad_gate['deltas']}）")

            # 重新写 bad 卡片（附门禁结果，留在临时目录，随 tempdir 清理）
            bad_card["retraining_audit"] = {
                "task": "阶段四 T10 拒绝演练（故意损坏候选）",
                "role": "不合格候选：标签循环错位 +1，用于验证门禁拦截",
                "gate": {"rule": bad_gate["rule"],
                         "checks": bad_gate["checks"],
                         "decision": bad_gate["decision"]},
            }
            train_nb.write_card(bad_card, tmp_dir, BAD_VERSION)

            bad_gate_artifact_tmp = str(tmp_dir)
        # 临时目录已清理，确认 models/ 没被污染
        models_files = sorted(p.name for p in models_dir.iterdir())
        bad_artifact_absent = not any(BAD_VERSION in name for name in models_files)
        bad_drill_seconds = round(bad_train_seconds + bad_eval_seconds, 3)

        # ---- 7. 回滚演练：指针 nb_v1 → nb_v0 → nb_v1 ---- #
        log("[7] 回滚演练：配置指针切换 nb_v1 → nb_v0 → nb_v1 ...")
        t_rb0 = time.perf_counter()
        # 7a. 回滚到旧版本：设置 CFPB_MODEL_VERSION=nb_v0
        with env_override("CFPB_MODEL_VERSION", CANDIDATE_VERSION):
            rollback_app_version = api_mod.create_app(
                models_dir=models_dir).state.model_version
            rollback_service = probe_service(
                resolve_env_version(), probe_records, models_dir=models_dir)
            rollback_cli = cli_version_subprocess(CANDIDATE_VERSION)
        # 7b. 恢复：清除环境变量（回到默认 nb_v1）
        with env_override("CFPB_MODEL_VERSION", None):
            restored_app_version = api_mod.create_app(
                models_dir=models_dir).state.model_version
            restored_service = probe_service(
                resolve_env_version(), probe_records, models_dir=models_dir)
            restored_cli = cli_version_subprocess(INCUMBENT_VERSION)
        rollback_drill_seconds = time.perf_counter() - t_rb0

        pred_changed = status_changed = version_changed = 0
        max_proba_delta = 0.0
        for base_item, rb_item in zip(baseline["predictions"],
                                      rollback_service["predictions"]):
            if base_item["prediction"] != rb_item["prediction"]:
                pred_changed += 1
            if base_item["status"] != rb_item["status"]:
                status_changed += 1
            if base_item["model_version"] != rb_item["model_version"]:
                version_changed += 1
            pa = base_item.get("probabilities") or {}
            pb = rb_item.get("probabilities") or {}
            for key in set(pa) | set(pb):
                max_proba_delta = max(max_proba_delta,
                                      abs(float(pa.get(key, 0.0)) - float(pb.get(key, 0.0))))
        restored_identical = signature(restored_service) == signature(baseline)
        rollback_verification = {
            "config_pointer_env": "CFPB_MODEL_VERSION",
            "baseline_env_pointer": "未设置 → 默认 nb_v1",
            "rollback_env_pointer": "CFPB_MODEL_VERSION=nb_v0",
            "restored_env_pointer": "清除 → 默认 nb_v1",
            "app_default_version_baseline": baseline_api_app_version,
            "app_default_version_rollback": rollback_app_version,
            "app_default_version_restored": restored_app_version,
            "model_version_changed_probes": version_changed,
            "prediction_label_changed_probes": pred_changed,
            "status_changed_probes": status_changed,
            "max_abs_probability_delta": round(max_proba_delta, 6),
            "probe_count": len(probe_records),
            "restored_identical_to_baseline": bool(restored_identical),
            "in_process_rollback_construct_ms": rollback_service["construct_ms"],
            "in_process_rollback_startup_to_ready_ms":
                rollback_service["startup_to_ready_ms"],
            "in_process_restore_startup_to_ready_ms":
                restored_service["startup_to_ready_ms"],
            "cli_rollback_to_nb_v0": rollback_cli,
            "cli_restored_nb_v1": restored_cli,
            "equivalence_note": (
                "不启真实 uvicorn：直接调用同一 PredictionService 构造（lifespan 里创建的"
                "就是它）、api.version_payload（/version 的同一函数）与 health_report；"
                "配置解析同样走 api._env_default('CFPB_MODEL_VERSION', 'nb_v1')。"
                "真实进程级切换另以 CLI 子进程按 --model-version 实测，"
                "uvicorn 冷启动耗时引用 T9 system_eval.json。"
            ),
        }
        if rollback_service["resolved_model_version"] != CANDIDATE_VERSION:
            raise RuntimeError("回滚指针未生效：服务未解析到 nb_v0")
        if restored_service["resolved_model_version"] != INCUMBENT_VERSION:
            raise RuntimeError("恢复失败：服务未回到 nb_v1")
        if not restored_identical:
            raise RuntimeError("恢复后探针预测与基线不一致")
        if rollback_cli["returncode"] != 0 or restored_cli["returncode"] != 0:
            raise RuntimeError("CLI 子进程按版本切换失败")

        # ---- 8. nb_v1 未被覆盖 + 交叉核对 ---- #
        hashes_after = {
            "joblib_sha256": sha256_file(nb_v1_joblib),
            "card_sha256": sha256_file(nb_v1_card),
            "joblib_bytes": int(nb_v1_joblib.stat().st_size),
            "card_bytes": int(nb_v1_card.stat().st_size),
        }
        nb_v1_unchanged = hashes_before == hashes_after
        if not nb_v1_unchanged:
            raise RuntimeError("nb_v1 产物在演练中被改动")

        t7_a = float(tau_cal["scenarios"]["A_in_sample"]["base_error_rate"])
        t7_b = float(tau_cal["scenarios"]["B_refit_2022"]["base_error_rate"])
        cross_checks = {
            "nb_v1_error_rate_vs_T7_A_in_sample": {
                "ours": incumbent_metrics["error_rate"],
                "t7": round(t7_a, 6),
                "t7_exact": t7_a,
                "abs_diff": round(abs(incumbent_metrics["error_rate"] - t7_a), 9),
                "match_within_1e-6": bool(abs(incumbent_metrics["error_rate"] - t7_a) <= 1e-6),
            },
            "nb_v0_error_rate_vs_T7_B_refit_2022": {
                "ours": candidate_metrics["error_rate"],
                "t7": round(t7_b, 6),
                "t7_exact": t7_b,
                "abs_diff": round(abs(candidate_metrics["error_rate"] - t7_b), 9),
                "match_within_1e-6": bool(abs(candidate_metrics["error_rate"] - t7_b) <= 1e-6),
            },
            "note": (
                "nb_v0 与 T7 口径 B（≤2022 重拟合，alpha=0.1，3,164,780 行）训练协议相同；"
                "误差率逐位核对一致说明演练重训路径与阶段四既有口径同源"
            ),
        }
        if not all(v["match_within_1e-6"] for k, v in cross_checks.items()
                   if isinstance(v, dict)):
            raise RuntimeError(f"与 T7 误差率交叉核对失败：{cross_checks}")

        # 释放大对象再进入服务/绘图阶段
        del sub_df, val_df, bundle_v1, bundle_v0, reloaded_v0
        gc.collect()

        # ---- 9. 表格步骤：预期 × 实际 × 结论 ---- #
        gate_actual = (
            f"nb_v0 macro F1 {candidate_metrics['macro_f1']:.4f} vs nb_v1 "
            f"{incumbent_metrics['macro_f1']:.4f}（Δ={gate['deltas']['macro_f1']:+.4f}，"
            f"容差 -{MACRO_F1_TOL:.3f} → {'PASS' if gate['checks'][0]['passed'] else 'FAIL'}）；"
            f"monetary P {candidate_metrics['monetary_precision']:.4f} vs "
            f"{incumbent_metrics['monetary_precision']:.4f}"
            f"（Δ={gate['deltas']['monetary_precision']:+.4f} → "
            f"{'PASS' if gate['checks'][1]['passed'] else 'FAIL'}）；"
            f"裁决 {gate['decision'].upper()}"
        )
        drill_steps = [
            {
                "id": 1,
                "step": "读取 train.parquet（8 列）并按时间切成 ≤2022 训练 / 2023 验证",
                "expected": "sub-train 3,164,780 行、validation 1,291,331 行，日期不交叉",
                "actual": (
                    f"sub-train {split_info['sub_train_rows']:,} 行"
                    f"（{split_info['sub_train_date_min']} ~ {split_info['sub_train_date_max']}）；"
                    f"validation {split_info['validation_rows']:,} 行"
                    f"（{split_info['validation_date_min']} ~ {split_info['validation_date_max']}）；"
                    f"disjoint={split_info['disjoint']}"
                ),
                "conclusion": "PASS" if (
                    split_info["disjoint"]
                    and split_info["sub_train_rows"] == 3164780
                    and split_info["validation_rows"] == 1291331) else "CHECK",
                "evidence": "data/retrain_drill.json → split",
            },
            {
                "id": 2,
                "step": "用 ≤2022 切片重训 nb_v0，成对落盘 joblib + 卡片并回读自检",
                "expected": "models/nb_v0.* 成对生成、可加载、单条预测概率行和为 1",
                "actual": (
                    f"nb_v0 落盘 {train_timing['total_seconds']:.2f} s"
                    f"（拟合 {card_v0['measurements']['fit_seconds']} s，"
                    f"编码 {card_v0['measurements']['encode_seconds']} s，"
                    f"峰值 {train_timing['peak_rss_mb']:.1f} MB）；"
                    f"self-check 通过；卡片含 retraining_audit.gate"
                ),
                "conclusion": "PASS",
                "evidence": "models/nb_v0.joblib、models/nb_v0.model_card.json",
            },
            {
                "id": 3,
                "step": "在 2023 全量验证切片上跑门禁：nb_v0 vs nb_v1",
                "expected": "按双指标 AND 规则判定 allow/reject；给出逐项 Δ 与容差",
                "actual": gate_actual,
                "conclusion": "PASS（门禁按规则裁决）" if gate["decision"] == "reject"
                              else "ALLOW（门禁允许切换）",
                "evidence": "data/retrain_drill.json → gate",
            },
            {
                "id": 4,
                "step": "确认门禁后服务仍指向 nb_v1（默认配置，未人工改指针）",
                "expected": f"CFPB_MODEL_VERSION 未设置 → 解析为 nb_v1；探针与基线逐位一致",
                "actual": (
                    f"resolved={probe_records_after_gate['resolved_model_version']}；"
                    f"探针逐位一致="
                    f"{signature(probe_records_after_gate) == signature(baseline)}；"
                    f"same_checks={gate_rejected_kept_nb_v1}"
                ),
                "conclusion": "PASS" if gate_rejected_kept_nb_v1 else "FAIL",
                "evidence": "data/retrain_drill.json → service_after_rejection",
            },
            {
                "id": 5,
                "step": "构造故意损坏候选 nb_drill_bad（2 万行、标签循环错位 +1）并做结构/启动校验",
                "expected": "结构与 sklearn 校验全部通过（证明结构校验拦不住语义损坏）",
                "actual": (
                    f"PredictionService 启动={structural.get('started')}，"
                    f"health={structural.get('health_status')}，"
                    f"format={structural.get('bundle_format')}"
                ),
                "conclusion": "PASS" if structural.get("started") else "FAIL",
                "evidence": "data/retrain_drill.json → rejection_drill.structural_startup_check",
            },
            {
                "id": 6,
                "step": "对损坏候选跑门禁，并确认 nb_v1 未被覆盖、models/ 未被污染",
                "expected": "门禁 REJECT；服务仍 nb_v1；nb_v1 sha256 前后一致；坏候选只在临时目录",
                "actual": (
                    f"macro F1 Δ={bad_gate['deltas']['macro_f1']:+.4f}、"
                    f"monetary P Δ={bad_gate['deltas']['monetary_precision']:+.4f} → "
                    f"{bad_gate['decision'].upper()}；nb_v1 哈希不变={nb_v1_unchanged}；"
                    f"models/ 无坏候选产物={bad_artifact_absent}；models/ 文件："
                    f"{', '.join(models_files)}"
                ),
                "conclusion": "PASS" if (bad_gate["decision"] == "reject"
                                         and nb_v1_unchanged
                                         and bad_artifact_absent) else "FAIL",
                "evidence": "data/retrain_drill.json → rejection_drill、nb_v1_hashes_after",
            },
            {
                "id": 7,
                "step": "回滚演练：配置指针 nb_v1 → nb_v0（回滚）→ nb_v1（恢复）",
                "expected": "版本解析随配置切换；恢复后预测与基线逐位一致；秒级完成",
                "actual": (
                    f"回滚服务解析 {rollback_service['resolved_model_version']}，"
                    f"构造 {rollback_service['construct_ms']:.1f} ms / 就绪 "
                    f"{rollback_service['startup_to_ready_ms']:.1f} ms；"
                    f"{version_changed}/{len(probe_records)} 条探针版本切换、"
                    f"标签变化 {pred_changed}/{len(probe_records)}、"
                    f"概率最大绝对差 {max_proba_delta:.4f}；"
                    f"恢复与基线逐位一致={restored_identical}；"
                    f"CLI 子进程回滚 {rollback_cli['wall_seconds']:.2f} s、"
                    f"恢复 {restored_cli['wall_seconds']:.2f} s"
                ),
                "conclusion": "PASS",
                "evidence": "data/retrain_drill.json → rollback_drill",
            },
            {
                "id": 8,
                "step": "核算一次完整重训+门禁的墙钟与峰值内存，并核对与 T7 口径同源",
                "expected": "全程单进程、峰值 RSS ≤ 4,096 MB；nb_v0/nb_v1 误差率与 T7 A/B 一致",
                "actual": (
                    f"管线合计（不含绘图）{time.perf_counter() - t_script:.2f} s；"
                    f"峰值 RSS {outer_probe.peak_mb:.1f} MB；"
                    f"T7 A/B 误差率核对均一致="
                    f"{all(v['match_within_1e-6'] for k, v in cross_checks.items() if isinstance(v, dict))}"
                ),
                "conclusion": "PASS" if outer_probe.peak_mb <= MEMORY_BUDGET_MB else "FAIL",
                "evidence": "data/retrain_drill.json → timing、cross_checks",
            },
        ]

        # ---- 10. 组装 payload ---- #
        pipeline_total_seconds = time.perf_counter() - t_script
        timing = {
            "load_split_seconds": round(load_split_seconds, 3),
            "nb_v0_train_total_seconds": round(train_timing["total_seconds"], 3),
            "nb_v0_train_bundle_seconds": round(train_timing["train_bundle_seconds"], 3),
            "nb_v0_serialize_seconds": round(train_timing["serialize_seconds"], 3),
            "gate_eval_seconds": round(gate_eval_seconds, 3),
            "rejection_drill_seconds": round(bad_drill_seconds, 3),
            "rollback_drill_seconds": round(rollback_drill_seconds, 3),
            "pipeline_total_seconds": round(pipeline_total_seconds, 2),
            "fig_render_seconds": None,
            "end_to_end_with_figures_seconds": None,
        }
        cost_claim = {
            "question": "“定期重训是 NB 低成本带来的运维能力”在本次演练里兑现了多少？",
            "nb_v0_fit_seconds": float(card_v0["measurements"]["fit_seconds"]),
            "nb_v0_encode_seconds": float(card_v0["measurements"]["encode_seconds"]),
            "nb_v0_fingerprint_seconds": float(card_v0["measurements"]["fingerprint_seconds"]),
            "nb_v0_train_total_seconds": round(train_timing["total_seconds"], 2),
            "gate_eval_seconds": round(gate_eval_seconds, 2),
            "retrain_plus_gate_seconds": round(
                train_timing["total_seconds"] + gate_eval_seconds, 2),
            "validation_rows": split_info["validation_rows"],
            "gate_seconds_per_1000_rows": round(
                gate_eval_seconds / split_info["validation_rows"] * 1000, 4),
            "pipeline_total_seconds": round(pipeline_total_seconds, 2),
            "peak_rss_mb": round(outer_probe.peak_mb, 1),
            "memory_share_of_budget": round(outer_probe.peak_mb / MEMORY_BUDGET_MB, 4),
            "reference_api_cold_start_median_seconds": round(api_cold["median_seconds"], 3),
            "reference_cli_cold_start_median_seconds": round(cli_cold["median_seconds"], 3),
            "reference_source": "data/system_eval.json → latency.cold_start",
        }
        payload = {
            "meta": {
                "task": "阶段四 T10 重训运维设计与一次模拟演练",
                "generated_at": now_iso(),
                "script": "scripts_dev/retrain_drill.py",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sklearn": api_mod.service_layer.current_sklearn_version(),
                "train_path": "data/train.parquet",
                "test_used": False,
                "test_read_count": 0,
                "read_files": [
                    "data/train.parquet",
                    "models/nb_v1.joblib",
                    "models/nb_v1.model_card.json",
                    "data/system_eval.json",
                    "data/tau_calibration.json",
                ],
                "tolerances": {
                    "macro_f1": MACRO_F1_TOL,
                    "monetary_precision": MONETARY_PRECISION_TOL,
                    "rationale": (
                        "预注册常量（先于演练结果写死）：macro F1 容差 0.005 ≈ 1% 相对降幅，"
                        "远大于 2023 全量切片上 bootstrap 95% CI 半宽；monetary precision "
                        "容差 0.010 ≈ 5% 相对降幅，约为稀有类 precision 二项标准误的 7 倍。"
                        "两者是业务等价带而非抽样噪声：允许轻微波动，不接受实质变差。"
                    ),
                    "incumbent_macro_f1_bootstrap_ci_width":
                        incumbent_metrics["macro_f1_ci95"]["width"],
                    "incumbent_monetary_precision_se": round(gate["precision_se"], 6),
                },
                "figure_files": [FIG_FILES[k] for k in
                                 ("version_timeline", "gate_decision", "retrain_cost")],
                "output_file": "data/retrain_drill.json",
                "figures_generated": False,
            },
            "protocol": {
                "split_function": "model_full.split_train_internal → model_pilot.time_split",
                "sub_train_end": "2022-12-31",
                "validation_start": "2023-01-01",
                "validation_end": "2023-12-31",
                "seed": BAD_SEED,
                "nb_alpha": NB_ALPHA,
                "score_chunk_rows": SCORE_CHUNK_ROWS,
            },
            "split": split_info,
            "probe_records": probe_records,
            "versions": {
                "incumbent": {
                    "version": INCUMBENT_VERSION,
                    "role": "当前线上版本（基准）",
                    "train_rows": int(nb_v1_existing_card["training"]["rows"]),
                    "train_date_min": nb_v1_existing_card["training"]["guard"]["fit_date_min"],
                    "train_date_max": nb_v1_existing_card["training"]["guard"]["fit_date_max"],
                    "model": nb_v1_existing_card["model"],
                    "alpha": nb_v1_existing_card["training"]["alpha"],
                    "trained_at": nb_v1_existing_card["trained_at"],
                    "joblib": "models/nb_v1.joblib",
                    "card": "models/nb_v1.model_card.json",
                    "sha256_before": hashes_before,
                    "sha256_after": hashes_after,
                    "unchanged": bool(nb_v1_unchanged),
                },
                "candidate": {
                    "version": CANDIDATE_VERSION,
                    "role": "模拟旧版本/候选：用 ≤2022 切片重训，时间更早、数据更少",
                    "train_rows": int(card_v0["training"]["rows"]),
                    "train_date_min": card_v0["training"]["guard"]["fit_date_min"],
                    "train_date_max": card_v0["training"]["guard"]["fit_date_max"],
                    "model": card_v0["model"],
                    "alpha": card_v0["training"]["alpha"],
                    "trained_at": card_v0["trained_at"],
                    "joblib": "models/nb_v0.joblib",
                    "card": "models/nb_v0.model_card.json",
                    "joblib_bytes": train_timing["bundle_bytes"],
                    "joblib_sha256": train_timing["bundle_sha256"],
                    "card_path": str(card_path_v0.relative_to(ROOT)).replace("\\", "/"),
                    "measurements": card_v0["measurements"],
                    "gate_decision": gate["decision"],
                },
                "rejection_candidate": {
                    "version": BAD_VERSION,
                    "role": "故意损坏候选（标签循环错位 +1），只写临时目录后清理",
                    "train_rows": int(len(bad_slice)),
                    "bad_seed": BAD_SEED,
                    "artifact_dir": bad_gate_artifact_tmp,
                    "artifact_persisted": False,
                    "artifact_in_models_dir": not bad_artifact_absent,
                    "measurements": bad_card["measurements"],
                },
            },
            "gate": gate,
            "service_after_rejection": {
                "resolved_model_version": probe_records_after_gate["resolved_model_version"],
                "startup_to_ready_ms": probe_records_after_gate["startup_to_ready_ms"],
                "version_payload_model_version":
                    probe_records_after_gate["version_payload"]["model_version"],
                "signature_equals_baseline":
                    signature(probe_records_after_gate) == signature(baseline),
                "predictions": probe_records_after_gate["predictions"],
                "nb_v1_unchanged": bool(nb_v1_unchanged),
            },
            "rejection_drill": {
                "version": BAD_VERSION,
                "construction": "≤2022 切片抽样 20,000 行（seed=42）+ 标签循环错位 +1",
                "training_slice": {
                    "rows": int(len(bad_slice)),
                    "date_min": bad_slice["Date received"].min().strftime("%Y-%m-%d"),
                    "date_max": bad_slice["Date received"].max().strftime("%Y-%m-%d"),
                    "label_shift": {TARGET_CLASSES[i]: TARGET_CLASSES[(i + 1) % 3]
                                    for i in range(3)},
                },
                "train_wall_seconds": round(bad_train_seconds, 3),
                "train": bad_train_timing,
                "structural_startup_check": structural,
                "metrics": bad_metrics,
                "gate": bad_gate,
                "decision": bad_gate["decision"],
                "failed_metrics": bad_gate["failed_metrics"],
                "service_after_rejection": {
                    "resolved_model_version":
                        probe_records_after_gate["resolved_model_version"],
                    "pointer_kept_nb_v1": bool(
                        probe_records_after_gate["resolved_model_version"]
                        == INCUMBENT_VERSION),
                },
                "nb_v1_hashes_after": hashes_after,
                "nb_v1_unchanged": bool(nb_v1_unchanged),
                "artifact": {
                    "temporary_dir": bad_gate_artifact_tmp,
                    "cleaned_up": True,
                    "in_models_dir": not bad_artifact_absent,
                },
                "models_dir_files_after": models_files,
                "eval_seconds": round(bad_eval_seconds, 3),
            },
            "rollback_drill": {
                "baseline": baseline,
                "rollback_to": rollback_service,
                "restored": restored_service,
                "verification": rollback_verification,
                "real_uvicorn_cold_start_median_s_from_t9": round(
                    api_cold["median_seconds"], 3),
                "nb_v0_artifact_present": (
                    (models_dir / f"{CANDIDATE_VERSION}.joblib").is_file()
                    and (models_dir / f"{CANDIDATE_VERSION}.model_card.json").is_file()),
            },
            "cross_checks": cross_checks,
            "timing": timing,
            "resources": {
                "budget_mb": MEMORY_BUDGET_MB,
                "peak_rss_mb": round(outer_probe.peak_mb, 1),
                "share_of_budget": round(outer_probe.peak_mb / MEMORY_BUDGET_MB, 4),
                "within_budget": bool(outer_probe.peak_mb <= MEMORY_BUDGET_MB),
                "probe_sampling_interval_ms": 50.0,
                "note": "峰值 RSS 由 ResourceProbe 后台线程每 50 ms 采样整段脚本进程 RSS 取最大",
            },
            "cost_claim": cost_claim,
            "references": {
                "system_eval_generated_at": system_eval["meta"]["generated_at"],
                "system_eval_cold_start_api_median_seconds":
                    round(api_cold["median_seconds"], 3),
                "system_eval_cold_start_cli_median_seconds":
                    round(cli_cold["median_seconds"], 3),
                "tau_calibration_generated_at": tau_cal["meta"]["generated_at"],
                "yearly_degradation_evidence": (
                    "data/error_analysis_results.json → attribution.data[1]："
                    "2024 年 0.5310（2,732,753 行）、2025 年 0.4831（5,432,735 行）、"
                    "2026 年 0.4158（2,995,470 行），逐年单调下降，极差 0.1152"
                ),
            },
            "drill_steps": drill_steps,
            "figures": {
                "generated": False,
                "files": [FIG_FILES[k] for k in
                          ("version_timeline", "gate_decision", "retrain_cost")],
            },
            "implementation_choices": [
                "nb_v0 复用 train_nb.train_bundle / save_bundle / write_card（与 nb_v1 同一训练路径），未新写训练代码",
                "门禁容忍度 0.005 / 0.010 为预注册设计常量，脚本顶部写死，未按演练结果回调",
                "验证切片取 2023 全年 1,291,331 行不抽样；分块 200,000 行 transform+预测以控制内存",
                "nb_v1 在 2023 上属拟合内口径（训练含 2023），门禁比较对候选更保守；文档显式披露",
                "坏候选仅写 tempfile 临时目录并在结束时清理，models/ 只新增 nb_v0.*",
                "回滚不启真实 uvicorn：直连 PredictionService + api.version_payload/health_report 等价验证，另以 CLI 子进程 --model-version 实测进程级切换",
                "图 23a/b/c 与 JSON 同脚本生成，数字全部来自本次真实运行；图 23c 不含绘图自身耗时",
            ],
        }

        # ---- 11. 图表 + 最终写盘 ---- #
        if not skip_figures:
            t0 = time.perf_counter()
            rendered = render_figures(payload, fig_dir)
            fig_render_seconds = time.perf_counter() - t0
            timing["fig_render_seconds"] = round(fig_render_seconds, 3)
            timing["end_to_end_with_figures_seconds"] = round(
                pipeline_total_seconds + fig_render_seconds, 2)
            payload["meta"]["figures_generated"] = True
            payload["figures"] = {
                "generated": True,
                "dir": "figures",
                "files": [rendered["version_timeline"],
                          rendered["gate_decision"],
                          rendered["retrain_cost"]],
                "render_seconds": round(fig_render_seconds, 3),
                "note": "三张图均由 scripts_dev/retrain_drill.py 的 render_figures 生成",
            }
            log(f"[8] 已生成图 23a/b/c（{fig_render_seconds:.2f}s）")
        else:
            payload["timing"]["fig_render_seconds"] = 0.0
            payload["timing"]["end_to_end_with_figures_seconds"] = round(
                pipeline_total_seconds, 2)
    finally:
        outer_probe.__exit__(None, None, None)

    # 资源字段以最终 probe 为准（outer_probe 已在上面退出）
    payload["resources"]["peak_rss_mb"] = round(outer_probe.peak_mb, 1)
    payload["resources"]["share_of_budget"] = round(
        outer_probe.peak_mb / MEMORY_BUDGET_MB, 4)
    payload["resources"]["within_budget"] = bool(outer_probe.peak_mb <= MEMORY_BUDGET_MB)
    payload["cost_claim"]["peak_rss_mb"] = round(outer_probe.peak_mb, 1)
    payload["cost_claim"]["memory_share_of_budget"] = round(
        outer_probe.peak_mb / MEMORY_BUDGET_MB, 4)
    payload["timing"]["pipeline_total_seconds"] = round(
        time.perf_counter() - t_script - (payload["timing"]["fig_render_seconds"] or 0), 2)
    payload["timing"]["end_to_end_with_figures_seconds"] = round(
        time.perf_counter() - t_script, 2)
    if payload.get("drill_steps"):
        last = payload["drill_steps"][-1]
        last["actual"] = last["actual"].replace(
            f"管线合计（不含绘图）{pipeline_total_seconds:.2f} s",
            f"管线合计（不含绘图）{payload['timing']['pipeline_total_seconds']:.2f} s")
    payload["cost_claim"]["pipeline_total_seconds"] = payload["timing"][
        "pipeline_total_seconds"]

    write_json(out_path, payload)
    log(f"[done] 写入 {out_path}；管线 {payload['timing']['pipeline_total_seconds']:.2f}s，"
        f"峰值 RSS {payload['resources']['peak_rss_mb']:.1f} MB，"
        f"nb_v1 未变={payload['versions']['incumbent']['unchanged']}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T10 重训运维模拟演练：重训 nb_v0、2023 门禁、拒绝演练、回滚演练")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--fig-dir", default=str(DEFAULT_FIG_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--skip-figures", action="store_true",
                        help="只跑演练与 JSON，不渲染 fig23 图")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_drill(
        train_path=Path(args.train),
        models_dir=Path(args.models_dir),
        fig_dir=Path(args.fig_dir),
        out_path=Path(args.out),
        skip_figures=args.skip_figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
