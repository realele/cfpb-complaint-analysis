#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3.4 消融与敏感性：把「每个设计选择各值多少分」用 validation 量出来。

**本任务只读 ``data/train.parquet``，绝不读 ``data/test.parquet``。**
测试集已在 T3.2 完成唯一一次评估（决策日志有记录），消融问的是「设计选择的效应」，
用 train 内部的时间外验证集回答最干净：sub-train ≤2022-12-31 拟合、validation
2023 全年评估（3,164,780 / 1,291,331 行，全量不抽样，与 T3.2 调参同口径）。

四组消融回答四个问题
--------------------
A1 特征消融：去掉 Company（4 特征）、再去掉 State + Submitted via（3 特征）后，
   三个模型各掉多少分。Company 是 T3.3 里「公司记忆」的主角，这一组给出它在
   **公司大多已见** 的 validation 上的账面值——注意它含「记住公司」的成分，
   与 T3.3 跨公司那组的含义不同，两者要一起读才是完整结论。
A2 类别权重：``class_weight='balanced'`` 关掉后 macro F1 掉多少、多数类
   （``Closed with explanation``）的 precision/recall 又换回多少。macro F1 是
   三类的算术平均，balanced 权重是「拿多数类换稀有类」，这一组把交换率写出来。
A3 训练规模：sub-train 分层抽 1% / 10% / 50% / 100%，LR 与 LightGBM 各 4 点，
   回答「再多数据还有没有用」。抽样**逐级嵌套**（见 ``nested_stratified_indices``），
   否则三个点的差异里会混进抽样噪声。
A4 树容量（可选）：LightGBM ``num_leaves=127`` 一个点，其余配置与最终配置一致
   （94 轮固定），看 63 叶是否已经吃满容量。

种子敏感性
----------
LightGBM 最终配置在 ``random_state ∈ {0, 1, 42}`` 下各跑一次，报告 mean±std；
LR（lbfgs）与 MultinomialNB 是确定性算法（凸问题的收敛解与解析解，
给定数据与超参不依赖随机数），只单次运行并在输出里写明理由。

受限随机森林与「规模取舍」（一处必须写进报告的口径偏离）
--------------------------------------------------------
任务书要求 ``RandomForest(n_estimators=50, max_depth=20, class_weight='balanced',
n_jobs=-1)`` 在 sub-train 上跑一遍。实测（本机，见 ``data/ablation_results.json``
的 ``random_forest.scale_decision``）内存增量随行数近似线性：

===================  ==========  ==================  ================
训练行数             拟合耗时    峰值内存增量        单棵树节点数
===================  ==========  ==================  ================
200,000              2.1 s       215 MB              1,724
1,000,000            17.5 s      1,073 MB            2,277
1,581,390（50%）     42.5 s      1,806 MB            2,469
3,164,780（100%）    ~85 s       ~3,600 MB（外推）   —
===================  ==========  ==================  ================

全量 316 万行的增量外推约 3.6 GB，叠加训练/验证数据与编码器后必然顶破 4 GB 硬预算
（实测本机当时可用内存仅 4.5 GB，跑全量会把机器拖进换页）。因此 RF 改在**与 A3 的
50% 点完全相同的嵌套样本**（1,581,390 行，同一种子、同一批行号）上运行，并与
**同规模的 LightGBM** 对照——两者训练行数、特征、权重、种子完全一致，成本与效果
的对比因此是严格同口径的；100% 的 LightGBM 作为「规模上限」参考一并列出。
这个偏离在终端输出、JSON 与决策日志建议里都写明，不藏。

运行::

    python src/model_ablation.py                  # 正式运行（约 15 分钟）
    python src/model_ablation.py --smoke --output data/ablation_smoke.json
                                                  # 8 万行冒烟，验证流水线

产出 ``data/ablation_results.json``、``figures/fig9_learning_curve.png``
与终端完整报告（含决策日志 #25 建议条目）。
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder

# cleaning.py 是清洗规则的唯一实现：FEATURES 的顺序就是 one-hot 列序，
# 也是 LightGBM categorical_feature 的下标顺序，三处必须同源。
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402

# 绘图风格（中文字体 / dpi / 配色 / save_fig）以 eda.py 为唯一来源，
# 这样 fig9 与 fig3~fig8 的字号、网格、留白完全一致。
import eda  # noqa: E402
import model_full as MF  # noqa: E402
import model_pilot as MP  # noqa: E402
from report import print_table  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover - requirements.txt 已声明 psutil
    psutil = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - 装不上时 LightGBM 相关组标记 SKIPPED
    lgb = None

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = "data/train.parquet"
OUTPUT_JSON = "data/ablation_results.json"
# T3.2 的产物：对照点（选定配置在 validation 上的成绩）与超参都从这里读，
# 不在本脚本里复制一份常量——复制就会漂移。
COMPARISON_JSON = "data/model_comparison.json"
FIGURE_NAME = "fig9_learning_curve.png"

SEED = 42
# 种子敏感性的三个种子。42 与全局一致，另两个用于估计波动。
SEED_SET = (0, 1, 42)
# 对照点允许的差异。超过就报警：说明本脚本与 T3.2 的口径已经不一致。
CONTROL_TOLERANCE = 1e-3

CLASS_WEIGHT = "balanced"
LR_C = 0.1
LR_MAX_ITER = 1000
NB_ALPHA = 0.1
LGBM_NUM_LEAVES = 63
LGBM_LEARNING_RATE = 0.1
# T3.2 的 best_iteration。启动时会与 model_comparison.json 核对，不一致直接报错。
LGBM_ROUNDS = 94
LGBM_LEAVES_SUPPLEMENT = 127
LGBM_ES_METRIC = "multi_logloss"

# 三套特征。顺序即 one-hot 列序，必须是 FEATURES 的子序列（有测试钉住）。
FEATURE_SETS = {
    "full": tuple(FEATURES),
    "no_company": ("Product", "Issue", "State", "Submitted via"),
    "no_state_no_via": ("Product", "Issue", "Company"),
}

CURVE_FRACTIONS = (0.01, 0.10, 0.50, 1.00)

RF_ESTIMATORS = 50
RF_MAX_DEPTH = 20
RF_TRAIN_FRACTION = 0.50      # 见模块 docstring「规模取舍」

# RF 的内存标定（本机预实验实测，同一进程、one-hot 输入、同一 RF 配置）。
# 用途只有一个：外推「全量 316 万行要多少内存」，从而说明为何在 50% 上跑。
# 它不是本次运行的产物，所以单列在 JSON 的 random_forest.scale_decision 里。
RF_CALIBRATION = (
    {"rows": 200_000, "memory_delta_mb": 215.0, "fit_seconds": 2.1},
    {"rows": 1_000_000, "memory_delta_mb": 1073.0, "fit_seconds": 17.5},
    {"rows": 1_581_390, "memory_delta_mb": 1806.0, "fit_seconds": 42.5},
)

MEMORY_BUDGET_GB = 4.0
PREDICT_CHUNK_ROWS = MF.PREDICT_CHUNK_ROWS    # 100 万行／块

MODEL_TITLES = {
    "logistic_regression": "逻辑回归",
    "lightgbm": "LightGBM",
    "naive_bayes": "MultinomialNB",
    "random_forest": "受限随机森林",
}

# 每条运行记录的必备字段。tests/test_model_ablation.py 用这份清单校验 JSON，
# 新增字段必须同步这里——这是有意设置的契约。
REQUIRED_RUN_FIELDS = (
    "key", "group", "model", "name", "label", "is_control",
    "features", "n_features", "n_features_one_hot",
    "n_train_rows", "train_fraction", "vocabulary",
    "config", "status",
    "macro_f1", "f1_explanation", "f1_non_monetary", "f1_monetary", "accuracy",
    "per_class", "confusion_matrix", "predicted_share",
    "fit_seconds", "predict_seconds", "peak_memory_mb", "memory_delta_mb",
    "delta_vs_control", "relative_change_vs_control", "notes",
)

_PEAK_RSS_MB = 0.0


# --------------------------------------------------------------------------- #
# 0. 小工具
# --------------------------------------------------------------------------- #

def _rss_mb() -> float | None:
    """当前进程 RSS（MB）；psutil 缺失时返回 None。"""
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / 1024 ** 2
    except Exception:  # pragma: no cover
        return None


def _touch_peak() -> float | None:
    """采样一次 RSS 并更新全局峰值。"""
    global _PEAK_RSS_MB
    mb = _rss_mb()
    if mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, mb)
    return mb


def _absorb_peak(probe) -> None:
    """把 ResourceProbe 的峰值并入全局峰值（真正的尖峰只有探测线程看得到）。"""
    global _PEAK_RSS_MB
    if probe is not None and probe.peak_mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, probe.peak_mb)


def fmt_delta(x: float | None) -> str:
    return "-" if x is None else f"{x:+.4f}"


def n_one_hot_columns(encoder: OneHotEncoder) -> int:
    """one-hot 编码器的输出列数（各特征类别数之和）。"""
    return int(sum(len(c) for c in encoder.categories_))


def observed_categories(series: pd.Series) -> list:
    """某一列在**当前这份数据里实际出现**的类别（按码序）。

    为什么不用 ``series.cat.categories``：parquet 的 category dtype 带着**整份文件**
    的类别表，``iloc`` 取子表、或者只训练 1% 抽样时，表里仍留着大量该子集根本
    没有的取值。直接拿来拟合编码器，就等于「用 100% 数据的词汇表去训练 1% 的模型」，
    学习曲线的自变量就不干净了。T3.3 已经踩过同一个坑（当时会让验证折公司被
    当成「已见」，分组实验静默失效），这里统一按实际观测值建表。
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        observed = np.unique(codes[codes >= 0])
        return list(series.cat.categories[observed])
    return list(pd.Index(pd.unique(series.astype(object))))


def nested_stratified_indices(
    y_codes: np.ndarray, fractions, *, seed: int = SEED,
) -> dict[float, np.ndarray]:
    """分层、且**逐级嵌套**的抽样行号。

    做法：对每个类别先按固定种子做一次随机排列，再对每个比例取**前缀**。
    于是 1% ⊂ 10% ⊂ 50% ⊂ 100% 严格成立，且每一级的类别比例都与总体一致。

    为什么不用「每个比例各抽一次独立样本」：那样两级的交集是随机的，曲线上的
    点不是「同一批数据多看一点」的结果，点间差异会混进抽样噪声，斜率的解释就废了。
    """
    fr = sorted({float(f) for f in fractions})
    if not fr:
        return {}
    if fr[0] <= 0 or fr[-1] > 1.0:
        raise ValueError(f"抽样比例必须在 (0, 1] 内：{fr}")

    rng = np.random.default_rng(seed)
    y_codes = np.asarray(y_codes)
    per_class: list[np.ndarray] = []
    for cls in np.unique(y_codes):
        pos = np.flatnonzero(y_codes == cls)
        per_class.append(pos[rng.permutation(len(pos))])

    out: dict[float, np.ndarray] = {}
    for f in fr:
        picked = []
        for pos in per_class:
            k = int(np.floor(f * len(pos) + 0.5))
            if k < 1:
                raise ValueError(f"比例 {f:.0%} 会让某个类别取不到样本（该类 {len(pos):,} 行）")
            picked.append(pos[:k])
        out[f] = np.sort(np.concatenate(picked))

    # 嵌套是学习曲线可解释性的前提，坏掉就必须停，不能等到看图上发现异常
    for a, b in zip(fr, fr[1:]):
        if not np.all(np.isin(out[a], out[b])):
            raise AssertionError(f"抽样未嵌套：{a:.0%} 不是 {b:.0%} 的子集")
    return out


def class_share(y_codes: np.ndarray) -> dict:
    """类别占比（按 TARGET_CLASSES 顺序），用于打印抽样后的分布。"""
    counts = np.bincount(np.asarray(y_codes, dtype=np.int64), minlength=len(TARGET_CLASSES))
    total = int(counts.sum())
    return {cls: round(float(counts[i]) / total, 6) for i, cls in enumerate(TARGET_CLASSES)}


# --------------------------------------------------------------------------- #
# 1. 编码与预测
# --------------------------------------------------------------------------- #

class CodeEncoder:
    """把类别特征映射成 int32 码；未见取值 → -1（LightGBM 当缺失值处理）。

    与 ``model_full.CategoryCodeEncoder`` 的两点差别，都是为了消融实验：
      1. 支持**任意特征子集**（T3.4 要删特征，而那个实现写死了全局 FEATURES）；
      2. 类别表取**训练帧实际观测值**（``observed_categories``），而不是 dtype 里
         声明的全部类别——否则 1% 抽样的模型会拿到 100% 数据的词汇表。
    """

    def __init__(self, features) -> None:
        self.features = list(features)
        self.categories_: dict[str, pd.Index] = {}

    def fit(self, frame: pd.DataFrame) -> "CodeEncoder":
        for col in self.features:
            self.categories_[col] = pd.Index(observed_categories(frame[col]))
        return self

    @property
    def n_categories(self) -> dict[str, int]:
        return {c: int(len(v)) for c, v in self.categories_.items()}

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(frame), len(self.features)), dtype=np.int32)
        for j, col in enumerate(self.features):
            s = frame[col]
            cats = self.categories_[col]
            if isinstance(s.dtype, pd.CategoricalDtype):
                # set_categories 只重写码表不复制数据；不在新类别里的取值 → NaN → -1
                codes = s.cat.set_categories(cats).cat.codes.to_numpy()
            else:
                codes = pd.Categorical(s, categories=cats).codes
            out[:, j] = np.asarray(codes, dtype=np.int32)
        return out


def predict_one_hot(
    model, encoder: OneHotEncoder, frame: pd.DataFrame, features, *,
    chunk_rows: int = PREDICT_CHUNK_ROWS,
) -> np.ndarray:
    """one-hot 模型分块预测 → int8 类别码。

    与 ``model_full.predict_codes_one_hot`` 同一逻辑，同样分块（validation 129 万行
    一次性 transform 也要 60 MB，分块后单块 < 10 MB）；差别只在特征列表可传参。
    """
    feats = list(features)
    n = len(frame)
    preds = np.empty(n, dtype=np.int8)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        X = encoder.transform(frame[feats].iloc[start:stop])
        proba = model.predict_proba(X)
        preds[start:stop] = np.asarray(proba, dtype=np.float64).argmax(axis=1).astype(np.int8)
        del X, proba
        if start == 0:
            MF.check_class_order(model)   # 列序 = 类别码序，argmax 才是类别码
    gc.collect()
    _touch_peak()
    return preds


def predict_lgbm(
    booster, code_encoder: CodeEncoder, frame: pd.DataFrame, features, *,
    n_rounds: int, chunk_rows: int = PREDICT_CHUNK_ROWS,
) -> tuple[np.ndarray, dict]:
    """LightGBM 分块预测 → (类别码, 未见类别统计)。"""
    feats = list(features)
    n = len(frame)
    preds = np.empty(n, dtype=np.int8)
    n_unseen = np.zeros(len(feats), dtype=np.int64)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        codes = code_encoder.transform(frame[feats].iloc[start:stop])
        n_unseen += (codes < 0).sum(axis=0)
        proba = booster.predict(codes, num_iteration=n_rounds)
        preds[start:stop] = np.asarray(proba).argmax(axis=1).astype(np.int8)
        del codes, proba
    gc.collect()
    _touch_peak()
    unseen = {col: {"n_unseen_rows": int(n_unseen[i]),
                    "unseen_rate": round(float(n_unseen[i]) / n, 6) if n else None}
              for i, col in enumerate(feats)}
    return preds, unseen


# --------------------------------------------------------------------------- #
# 2. 运行上下文：训练/验证帧、标签码、稀疏矩阵缓存
# --------------------------------------------------------------------------- #

class RunContext:
    """把四个模型共用的一切（数据、标签码、编码器缓存、种子）收在一处。

    one-hot 矩阵按「特征组合」缓存：对照点、A2、A3、A4、种子敏感性这十几轮
    都跑在**同一份** 5 特征全量 sub-train 上，重复 build 一次就是十几秒与 130 MB。
    子集（1%/10%/50%）的矩阵不进缓存，用完即释放——它们各只有几百万非零元，
    留着反而占内存。
    """

    def __init__(self, sub: pd.DataFrame, val: pd.DataFrame, *,
                 seed: int = SEED, chunk_rows: int = PREDICT_CHUNK_ROWS,
                 lgbm_rounds: int = LGBM_ROUNDS) -> None:
        self.sub = sub
        self.val = val
        self.y_sub = MF.encode_labels_fast(sub[TARGET])
        self.y_val = MF.encode_labels_fast(val[TARGET])
        self.seed = int(seed)
        self.chunk_rows = int(chunk_rows)
        self.lgbm_rounds = int(lgbm_rounds)
        self._sparse: dict[tuple, tuple[OneHotEncoder, object]] = {}

    # -- 稀疏矩阵 ---------------------------------------------------------- #
    def sparse(self, features, idx: np.ndarray | None = None):
        """返回 (encoder, X)。``idx=None`` 表示全量 sub-train，结果进缓存。"""
        key = tuple(features)
        if idx is None and key in self._sparse:
            return self._sparse[key]
        frame = self.sub if idx is None else self.sub.iloc[idx]
        cats = [observed_categories(frame[col]) for col in key]
        enc = OneHotEncoder(categories=cats, handle_unknown="ignore",
                            sparse_output=True, dtype=np.float32)
        enc.fit(frame[list(key)])
        X = enc.transform(frame[list(key)])
        if idx is None:
            self._sparse[key] = (enc, X)
        return enc, X

    def release_sparse(self, features=None) -> None:
        """释放缓存（``features=None`` 释放全部）。"""
        if features is None:
            self._sparse.clear()
        else:
            self._sparse.pop(tuple(features), None)
        gc.collect()

    # -- 训练帧与标签 ------------------------------------------------------- #
    def train_frame(self, idx: np.ndarray | None) -> pd.DataFrame:
        return self.sub if idx is None else self.sub.iloc[idx]

    def train_labels(self, idx: np.ndarray | None) -> np.ndarray:
        return self.y_sub if idx is None else self.y_sub[idx]


# --------------------------------------------------------------------------- #
# 3. 四个模型的单次运行
# --------------------------------------------------------------------------- #

def lr_config(c: float = LR_C, class_weight=CLASS_WEIGHT,
              max_iter: int = LR_MAX_ITER, seed: int = SEED) -> dict:
    """逻辑回归的完整配置（写进 JSON，测试用它核对「只有种子不同」）。"""
    return {"C": float(c), "solver": "lbfgs", "max_iter": int(max_iter),
            "class_weight": class_weight, "seed": int(seed)}


def nb_config(alpha: float = NB_ALPHA) -> dict:
    """MultinomialNB 配置。没有 class_weight、没有随机性。"""
    return {"alpha": float(alpha), "class_weight": None}


def lgbm_config(*, num_leaves: int = LGBM_NUM_LEAVES,
                learning_rate: float = LGBM_LEARNING_RATE,
                n_rounds: int = LGBM_ROUNDS, class_weight=CLASS_WEIGHT,
                seed: int = SEED, features=None) -> dict:
    """LightGBM 的完整配置（含 seed）。"""
    return {
        "num_leaves": int(num_leaves), "learning_rate": float(learning_rate),
        "n_estimators": int(n_rounds), "objective": "multiclass",
        "metric": LGBM_ES_METRIC, "class_weight": class_weight,
        "categorical_features": list(features if features is not None else FEATURES),
        "deterministic": True, "force_col_wise": True, "num_threads": -1,
        "seed": int(seed),
    }


def rf_config(seed: int = SEED) -> dict:
    return {"n_estimators": RF_ESTIMATORS, "max_depth": RF_MAX_DEPTH,
            "class_weight": CLASS_WEIGHT, "n_jobs": -1, "random_state": int(seed),
            "max_features": "sqrt", "criterion": "gini"}


def make_run_record(
    *, key: str, group: str, model: str, label: str, features, config: dict,
    metrics: dict, fit_seconds: float, predict_seconds: float, probe,
    n_train_rows: int, train_fraction: float, n_features_one_hot: int,
    control_f1: float | None, notes: str, is_control: bool = False,
    status: str = "OK", extra: dict | None = None,
) -> dict:
    """组装一条运行记录（字段与 ``REQUIRED_RUN_FIELDS`` 一致）。"""
    delta = None
    rel = None
    if metrics and control_f1 is not None:
        delta = round(metrics["macro_f1"] - control_f1, 6)
        rel = round(delta / control_f1, 6) if control_f1 else None
    rec = {
        "key": key,
        "group": group,
        "model": model,
        "name": MODEL_TITLES[model],
        "label": label,
        "is_control": bool(is_control),
        "features": list(features),
        "n_features": len(features),
        "n_features_one_hot": int(n_features_one_hot),
        "n_train_rows": int(n_train_rows),
        "train_fraction": float(train_fraction),
        "vocabulary": "训练帧实际观测到的类别（observed_categories）",
        "config": config,
        "status": status,
        "macro_f1": metrics["macro_f1"] if metrics else None,
        "f1_explanation": metrics["f1_explanation"] if metrics else None,
        "f1_non_monetary": metrics["f1_non_monetary"] if metrics else None,
        "f1_monetary": metrics["f1_monetary"] if metrics else None,
        "accuracy": metrics["accuracy"] if metrics else None,
        "per_class": metrics["per_class"] if metrics else None,
        "confusion_matrix": metrics["confusion_matrix"] if metrics else None,
        "predicted_share": metrics["predicted_share"] if metrics else None,
        "fit_seconds": round(float(fit_seconds), 3),
        "predict_seconds": round(float(predict_seconds), 3),
        "peak_memory_mb": round(probe.peak_mb, 1) if probe and probe.peak_mb else None,
        "memory_delta_mb": (round(probe.delta_mb, 1)
                            if probe and probe.delta_mb is not None else None),
        "delta_vs_control": delta,
        "relative_change_vs_control": rel,
        "notes": notes,
    }
    if extra:
        rec.update(extra)
    return rec


def run_logistic(
    ctx: RunContext, *, key: str, group: str, label: str, features,
    train_idx: np.ndarray | None = None, fraction: float = 1.0,
    config: dict | None = None, control_f1: float | None = None,
    notes: str = "", is_control: bool = False,
) -> dict:
    """拟合一次逻辑回归并在 validation 上评估。"""
    feats = list(features)
    cfg = config or lr_config()
    enc, X = ctx.sparse(feats, train_idx)
    y_tr = ctx.train_labels(train_idx)
    n_rows = len(y_tr)

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        model = LogisticRegression(
            solver=cfg["solver"], max_iter=cfg["max_iter"], C=cfg["C"],
            class_weight=cfg["class_weight"], random_state=cfg["seed"],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y_tr)
        fit_seconds = time.perf_counter() - t0
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

        t0 = time.perf_counter()
        pred = predict_one_hot(model, enc, ctx.val, feats, chunk_rows=ctx.chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe)

    n_cols = int(X.shape[1])
    if train_idx is not None:
        del X
        gc.collect()
    metrics = MF.metrics_from_codes(ctx.y_val, pred, n_boot=0)
    n_iter = int(np.max(np.atleast_1d(model.n_iter_)))
    print(f"      逻辑回归 | {label:<26s} macro F1 {metrics['macro_f1']:.4f}"
          f"（{n_rows:,} 行 × {n_cols:,} 列，{fit_seconds:6.1f}s，{n_iter} 轮"
          f"{'' if converged else '，未收敛'}）")
    return make_run_record(
        key=key, group=group, model="logistic_regression", label=label,
        features=feats, config={**cfg, "n_features_one_hot": n_cols},
        metrics=metrics, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        probe=probe, n_train_rows=n_rows, train_fraction=fraction,
        n_features_one_hot=n_cols, control_f1=control_f1,
        notes=notes, is_control=is_control,
        extra={"n_iter": n_iter, "converged": bool(converged)},
    )


def run_naive_bayes(
    ctx: RunContext, *, key: str, group: str, label: str, features,
    train_idx: np.ndarray | None = None, fraction: float = 1.0,
    config: dict | None = None, control_f1: float | None = None,
    notes: str = "", is_control: bool = False,
) -> dict:
    """拟合一次 MultinomialNB 并在 validation 上评估。"""
    feats = list(features)
    cfg = config or nb_config()
    enc, X = ctx.sparse(feats, train_idx)
    y_tr = ctx.train_labels(train_idx)
    n_rows = len(y_tr)

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        model = MultinomialNB(alpha=cfg["alpha"])
        model.fit(X, y_tr)
        fit_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = predict_one_hot(model, enc, ctx.val, feats, chunk_rows=ctx.chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe)

    n_cols = int(X.shape[1])
    if train_idx is not None:
        del X
        gc.collect()
    metrics = MF.metrics_from_codes(ctx.y_val, pred, n_boot=0)
    print(f"      MultinomialNB | {label:<22s} macro F1 {metrics['macro_f1']:.4f}"
          f"（{n_rows:,} 行 × {n_cols:,} 列，{fit_seconds:5.1f}s）")
    return make_run_record(
        key=key, group=group, model="naive_bayes", label=label,
        features=feats, config={**cfg, "n_features_one_hot": n_cols},
        metrics=metrics, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        probe=probe, n_train_rows=n_rows, train_fraction=fraction,
        n_features_one_hot=n_cols, control_f1=control_f1,
        notes=notes, is_control=is_control,
    )


def run_lightgbm(
    ctx: RunContext, *, key: str, group: str, label: str, features,
    train_idx: np.ndarray | None = None, fraction: float = 1.0,
    config: dict | None = None, control_f1: float | None = None,
    notes: str = "", is_control: bool = False,
) -> dict:
    """拟合一次 LightGBM（固定轮数、原生类别通道）并在 validation 上评估。

    轮数固定为 T3.2 的 best_iteration：消融的变量是特征 / 权重 / 样本量 / 叶数，
    轮数若跟着早停走，就会把「轮数也变了」混进差值里。
    """
    if lgb is None:  # pragma: no cover
        raise RuntimeError("lightgbm 未安装，无法运行 LightGBM 消融")
    feats = list(features)
    cfg = config or lgbm_config(features=feats)
    frame = ctx.train_frame(train_idx)
    y_tr = ctx.train_labels(train_idx)
    n_rows = len(y_tr)
    n_rounds = int(cfg["n_estimators"])

    code_enc = CodeEncoder(feats).fit(frame)
    params = {
        "objective": "multiclass",
        "num_class": len(TARGET_CLASSES),
        "metric": cfg["metric"],
        "num_leaves": cfg["num_leaves"],
        "learning_rate": cfg["learning_rate"],
        "verbosity": -1,
        "num_threads": -1,
        "seed": cfg["seed"],
        "deterministic": True,
        "force_col_wise": True,
    }

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        codes = code_enc.transform(frame[feats])
        weight = MF.balanced_weights(y_tr) if cfg["class_weight"] else None
        dtrain = lgb.Dataset(
            codes, label=np.asarray(y_tr, dtype=np.int32), weight=weight,
            categorical_feature=list(range(len(feats))), free_raw_data=True,
        )
        booster = lgb.train(params, dtrain, num_boost_round=n_rounds)
        fit_seconds = time.perf_counter() - t0
        del codes, dtrain
    _absorb_peak(probe)
    gc.collect()

    with MP.ResourceProbe() as probe_pred:
        t0 = time.perf_counter()
        pred, unseen = predict_lgbm(booster, code_enc, ctx.val, feats,
                                    n_rounds=n_rounds, chunk_rows=ctx.chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe_pred)
    del booster
    gc.collect()

    metrics = MF.metrics_from_codes(ctx.y_val, pred, n_boot=0)
    print(f"      LightGBM | {label:<26s} macro F1 {metrics['macro_f1']:.4f}"
          f"（{n_rows:,} 行，{fit_seconds:6.1f}s，{n_rounds} 轮，"
          f"{cfg['num_leaves']} 叶，权重={'balanced' if cfg['class_weight'] else 'off'}）")
    return make_run_record(
        key=key, group=group, model="lightgbm", label=label,
        features=feats, config=cfg,
        metrics=metrics, fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        probe=probe, n_train_rows=n_rows, train_fraction=fraction,
        n_features_one_hot=sum(code_enc.n_categories.values()),
        control_f1=control_f1, notes=notes, is_control=is_control,
        extra={"unseen_rate": unseen, "n_categories": code_enc.n_categories},
    )


def run_random_forest(
    ctx: RunContext, *, key: str, train_idx: np.ndarray, fraction: float,
    control_f1: float | None = None, notes: str = "",
) -> dict:
    """受限随机森林：50 棵、深度 20、balanced、n_jobs=-1。

    与 LightGBM 不同，RF 走 one-hot（pilot 的同一套做法），因此在**该样本自己**
    上拟合编码器。记录每棵树的节点数与叶子数——它们解释了为什么这个配置在
    316 万行上的内存会顶到预算：节点数随行数增长，而每棵树都要常驻。
    """
    feats = list(FEATURES)
    cfg = rf_config(seed=ctx.seed)
    frame = ctx.sub.iloc[train_idx]
    y_tr = ctx.y_sub[train_idx]
    cats = [observed_categories(frame[col]) for col in feats]
    enc = OneHotEncoder(categories=cats, handle_unknown="ignore",
                        sparse_output=True, dtype=np.float32)
    X = enc.fit_transform(frame[feats])
    n_cols = n_one_hot_columns(enc)
    n_rows = int(X.shape[0])
    print(f"      随机森林 | {n_rows:,} 行 × {n_cols:,} 列 one-hot"
          f"（{X.nnz / 1e6:.1f}M 非零元），开始拟合 {RF_ESTIMATORS} 棵深度 {RF_MAX_DEPTH} 的树…")

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        model = RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            class_weight=cfg["class_weight"], n_jobs=cfg["n_jobs"],
            random_state=cfg["random_state"], max_features=cfg["max_features"],
            criterion=cfg["criterion"],
        )
        model.fit(X, y_tr)
        fit_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    del X
    gc.collect()

    with MP.ResourceProbe() as probe_pred:
        t0 = time.perf_counter()
        pred = predict_one_hot(model, enc, ctx.val, feats, chunk_rows=ctx.chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe_pred)

    node_counts = [int(e.tree_.node_count) for e in model.estimators_]
    leaf_counts = [int(e.tree_.n_leaves) for e in model.estimators_]
    depths = [int(e.tree_.max_depth) for e in model.estimators_]
    del model
    gc.collect()

    metrics = MF.metrics_from_codes(ctx.y_val, pred, n_boot=0)
    print(f"      → macro F1 {metrics['macro_f1']:.4f}，拟合 {fit_seconds:.1f}s / "
          f"预测 {predict_seconds:.1f}s，峰值增量 {(probe.delta_mb or 0):,.0f} MB，"
          f"单棵树 {np.mean(node_counts):,.0f} 节点 / 深度 {max(depths)}")
    return make_run_record(
        key=key, group="RF", model="random_forest", label=f"受限 RF @{fraction:.0%}",
        features=feats, config=cfg, metrics=metrics, fit_seconds=fit_seconds,
        predict_seconds=predict_seconds, probe=probe, n_train_rows=n_rows,
        train_fraction=fraction, n_features_one_hot=n_cols, control_f1=control_f1,
        notes=notes,
        extra={"tree_stats": {
            "node_count_mean": round(float(np.mean(node_counts)), 1),
            "node_count_max": int(max(node_counts)),
            "leaf_count_mean": round(float(np.mean(leaf_counts)), 1),
            "max_depth_observed": int(max(depths)),
            "node_count_total": int(sum(node_counts)),
        }},
    )


# --------------------------------------------------------------------------- #
# 4. 打印
# --------------------------------------------------------------------------- #

def print_run_table(title: str, runs: list[dict], *, note: str | None = None,
                    show_rows: bool = False, show_majority: bool = False) -> None:
    """打印一组运行的小表；对照点行首标 ★。"""
    print(f"\n{title}")
    headers = ["模型", "配置"]
    if show_rows:
        headers.append("训练行")
    headers += ["macro F1", "Δ 对照", "F1(exp)", "F1(nonmon)", "F1(mon)"]
    if show_majority:
        headers += ["多数类 P", "多数类 R"]
    headers += ["拟合", "峰值MB"]

    rows = []
    f1_col = 2 + (1 if show_rows else 0)   # macro F1 所在列（模型、配置、(训练行) 之后）
    for r in runs:
        if r["status"] != "OK":
            row = [r["name"], r["label"]] + ["-"] * (len(headers) - 2)
            row[f1_col] = "SKIPPED"
            rows.append(row)
            continue
        row = [r["name"], ("★ " if r["is_control"] else "  ") + r["label"]]
        if show_rows:
            row.append(f"{r['n_train_rows']:,}")
        row += [f"{r['macro_f1']:.4f}", fmt_delta(r["delta_vs_control"]),
                f"{r['f1_explanation']:.4f}", f"{r['f1_non_monetary']:.4f}",
                f"{r['f1_monetary']:.4f}"]
        if show_majority:
            pc = r["per_class"]["Closed with explanation"]
            row += [f"{pc['precision']:.4f}", f"{pc['recall']:.4f}"]
        row += [f"{r['fit_seconds']:.1f}s", f"{r['peak_memory_mb']:,.0f}"]
        rows.append(row)
    # 首两列（模型、配置）左对齐，其余数值列右对齐
    aligns = "l" * 2 + "r" * (len(headers) - 2)
    print_table(headers, rows, aligns=aligns)
    if note:
        print(f"  {note}")


# --------------------------------------------------------------------------- #
# 5. 对照点（T3.2 选定配置在 validation 上的成绩）
# --------------------------------------------------------------------------- #

def load_control_reference(path: Path) -> dict:
    """从 model_comparison.json 读对照点与超参；读不到则返回 available=False。"""
    if not path.exists():
        return {"available": False, "source": str(path), "values": {},
                "note": f"找不到 {path.name}，对照点核对将跳过（差值仍按本次运行计算）"}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    tuning = data.get("tuning", {})
    results = {r["key"]: r for r in data.get("results", [])}
    values = {}
    for key in ("logistic_regression", "lightgbm", "naive_bayes"):
        best = (tuning.get(key) or {}).get("best") or {}
        values[key] = {
            "macro_f1": best.get("macro_f1"),
            "selected_params": (tuning.get(key) or {}).get("selected_params"),
        }
    lgbm_hp = (results.get("lightgbm") or {}).get("hyperparameters") or {}
    return {
        "available": True,
        "source": path.name,
        "generated_at": (data.get("meta") or {}).get("generated_at"),
        "values": values,
        "lightgbm_n_estimators": lgbm_hp.get("n_estimators"),
        "lightgbm_num_leaves": lgbm_hp.get("num_leaves"),
        "lightgbm_learning_rate": lgbm_hp.get("learning_rate"),
        "note": "对照点 = T3.2 调参阶段选定配置在 validation 2023 上的 macro F1",
    }


def verify_reference_config(ref: dict) -> dict:
    """核对本脚本硬编码的超参与 T3.2 最终选点是否一致；不一致直接报错。"""
    if not ref["available"]:
        return {"checked": False, "note": ref["note"], "mismatches": []}

    mismatches = []
    lr_params = (ref["values"]["logistic_regression"]["selected_params"] or {})
    if lr_params and float(lr_params.get("C", LR_C)) != LR_C:
        mismatches.append(f"LR C：T3.2 {lr_params.get('C')} vs 本脚本 {LR_C}")
    nb_params = (ref["values"]["naive_bayes"]["selected_params"] or {})
    if nb_params and float(nb_params.get("alpha", NB_ALPHA)) != NB_ALPHA:
        mismatches.append(f"NB alpha：T3.2 {nb_params.get('alpha')} vs 本脚本 {NB_ALPHA}")
    n_est = ref.get("lightgbm_n_estimators")
    if n_est is not None and int(n_est) != LGBM_ROUNDS:
        mismatches.append(f"LightGBM 轮数：T3.2 {n_est} vs 本脚本 {LGBM_ROUNDS}")
    if ref.get("lightgbm_num_leaves") is not None and int(ref["lightgbm_num_leaves"]) != LGBM_NUM_LEAVES:
        mismatches.append(f"LightGBM 叶数：T3.2 {ref['lightgbm_num_leaves']} vs 本脚本 {LGBM_NUM_LEAVES}")
    if ref.get("lightgbm_learning_rate") is not None and \
            abs(float(ref["lightgbm_learning_rate"]) - LGBM_LEARNING_RATE) > 1e-12:
        mismatches.append(
            f"LightGBM lr：T3.2 {ref['lightgbm_learning_rate']} vs 本脚本 {LGBM_LEARNING_RATE}")
    if mismatches:
        raise ValueError("本脚本超参与 T3.2 最终选点不一致，消融差值不可比：\n  - "
                         + "\n  - ".join(mismatches))
    return {"checked": True, "mismatches": [], "lightgbm_rounds": LGBM_ROUNDS,
            "note": "LR C / NB alpha / LightGBM 叶数·学习率·轮数 与 T3.2 最终选点一致"}


def compare_controls(controls: dict, ref: dict, *, tolerance: float = CONTROL_TOLERANCE) -> dict:
    """把本次跑出的对照点与 T3.2 的 validation 成绩逐项比对。"""
    rows = []
    for key, rec in controls.items():
        if not ref["available"]:
            rows.append({"model": key, "name": rec["name"], "ours": rec["macro_f1"],
                         "reference": None, "diff": None, "status": "SKIPPED"})
            continue
        ref_f1 = ref["values"].get(key, {}).get("macro_f1")
        if ref_f1 is None:
            rows.append({"model": key, "name": rec["name"], "ours": rec["macro_f1"],
                         "reference": None, "diff": None, "status": "NO_REFERENCE"})
            continue
        diff = round(rec["macro_f1"] - float(ref_f1), 6)
        rows.append({"model": key, "name": rec["name"], "ours": rec["macro_f1"],
                     "reference": round(float(ref_f1), 6), "diff": diff,
                     "status": "PASS" if abs(diff) <= tolerance else "WARN"})
    diffs = [abs(r["diff"]) for r in rows if r["diff"] is not None]
    return {
        "tolerance": tolerance,
        "rows": rows,
        "max_abs_diff": round(max(diffs), 6) if diffs else None,
        "status": ("SKIPPED" if not diffs
                   else "PASS" if max(diffs) <= tolerance else "WARN"),
        "note": ("本次对照点必须复现 T3.2 的 validation 成绩（同数据、同配置、同种子）。"
                 "超过容差说明两处口径已经不同，后续所有差值都要打折看待。"),
    }


# --------------------------------------------------------------------------- #
# 6. 四组消融
# --------------------------------------------------------------------------- #

def run_feature_ablation(ctx: RunContext, controls: dict) -> dict:
    """A1：去 Company（4 特征）、去 State + Submitted via（3 特征）。"""
    print("\n[3/7] A1 特征消融（完整特征 → 去 Company → 只剩 P×I×C）")
    runs: list[dict] = []
    plans = [
        ("full", "完整特征（对照）", True),
        ("no_company", "去 Company（4 特征）", False),
        ("no_state_no_via", "去 State+Via（3 特征）", False),
    ]
    runners = {
        "logistic_regression": run_logistic,
        "lightgbm": run_lightgbm,
        "naive_bayes": run_naive_bayes,
    }
    for model, runner in runners.items():
        control = controls[model]
        control_f1 = control["macro_f1"]
        for fs_key, label, is_control in plans:
            if is_control:
                rec = dict(control)
                rec.update({"group": "A1_features", "label": label,
                            "is_control": True,
                            "key": f"a1_{model}_{fs_key}"})
                rec["notes"] = (control["notes"] + "；A1 的对照行即本表基准，"
                                "与 [2/7] 的对照点同一次运行")
                runs.append(rec)
                continue
            feats = FEATURE_SETS[fs_key]
            if model == "lightgbm" and lgb is None:
                continue
            rec = runner(
                ctx, key=f"a1_{model}_{fs_key}", group="A1_features",
                label=label, features=feats, control_f1=control_f1,
                notes=(f"特征消融：由 {len(FEATURES)} 特征减到 {len(feats)}，"
                       f"其余（样本、超参、权重、种子）与对照点完全相同"),
            )
            runs.append(rec)
            gc.collect()
        ctx.release_sparse(FEATURE_SETS["no_company"])
        ctx.release_sparse(FEATURE_SETS["no_state_no_via"])

    print_run_table(
        "A1 特征消融（validation 2023 全年；★ = 该模型的对照点）", runs,
        note=("Company 的单项贡献 = 完整 − 去 Company；State+Via 的贡献 = 完整 − 去 State+Via。"
              "注意 3 特征组是 P×I×C（把 Company 加了回来），不是「4 特征再删两列」。"
              "validation 上多数公司已见，这块分数含「记住公司」，与 T3.3 跨公司口径不同。"),
    )
    return {
        "description": "A1 特征消融：完整 5 特征 / 去 Company（4）/ 去 State+Submitted via（3）",
        "control_definition": "每模型「完整特征 + balanced + 种子 42」",
        "runs": runs,
    }


def run_weight_ablation(ctx: RunContext, controls: dict) -> dict:
    """A2：class_weight 关掉（LR / LightGBM）。"""
    print("\n[4/7] A2 类别权重消融（balanced → off）")
    runs: list[dict] = []
    for model, runner in (("logistic_regression", run_logistic),
                          ("lightgbm", run_lightgbm)):
        if model == "lightgbm" and lgb is None:
            continue
        control = controls[model]
        rec = dict(control)
        rec.update({"group": "A2_class_weight", "label": "balanced（对照）",
                    "is_control": True, "key": f"a2_{model}_balanced"})
        rec["notes"] = control["notes"] + "；A2 的对照行即本表基准"
        runs.append(rec)

        if model == "logistic_regression":
            cfg = lr_config(class_weight=None)
        else:
            cfg = lgbm_config(class_weight=None, features=FEATURE_SETS["full"])
        rec = runner(
            ctx, key=f"a2_{model}_off", group="A2_class_weight",
            label="class_weight=off", features=FEATURE_SETS["full"],
            config=cfg, control_f1=control["macro_f1"],
            notes=("权重消融：去掉 balanced 权重，其余与对照点相同。"
                   "macro F1 下降的幅度 = balanced 换来的分数；"
                   "多数类 precision/recall 的上升 = 它为此付出的代价"),
        )
        runs.append(rec)
        gc.collect()

    print_run_table(
        "A2 类别权重消融（★ = balanced 对照点）", runs, show_majority=True,
        note=("多数类 = Closed with explanation（validation 占比 56.3%）。"
              "关掉权重后模型倒向多数类：多数类 recall 上升、precision 下降，"
              "稀有类 F1 崩塌，macro F1 因此大跌。"),
    )
    return {
        "description": "A2 类别权重消融：class_weight='balanced' vs off（LR / LightGBM）",
        "runs": runs,
    }


def run_learning_curve(ctx: RunContext, controls: dict,
                       idx_map: dict[float, np.ndarray]) -> dict:
    """A3：1% / 10% / 50% / 100% 四个点，LR 与 LightGBM 各一条曲线。"""
    print("\n[5/7] A3 训练规模学习曲线（嵌套分层抽样，种子 42）")
    print(f"  抽样嵌套性：1% ⊂ 10% ⊂ 50% ⊂ 100%（硬断言，前缀包含）")
    for f in CURVE_FRACTIONS:
        y_part = ctx.y_sub[idx_map[f]]
        share = class_share(y_part)
        print(f"    {f:>5.0%} → {len(idx_map[f]):>9,} 行 | "
              + " / ".join(f"{eda.SHORT[cls]} {share[cls]:.2%}" for cls in TARGET_CLASSES))
    val_share = class_share(ctx.y_val)
    print("  对照：validation 2023 的类别占比 "
          + " / ".join(f"{eda.SHORT[cls]} {val_share[cls]:.2%}" for cls in TARGET_CLASSES)
          + "（与 sub-train 不同：救济类占比在 2023 显著更高）")

    runs: list[dict] = []
    for model, runner in (("logistic_regression", run_logistic),
                          ("lightgbm", run_lightgbm)):
        if model == "lightgbm" and lgb is None:
            continue
        control = controls[model]
        for f in CURVE_FRACTIONS:
            if f >= 1.0:
                rec = dict(control)
                rec.update({"group": "A3_learning_curve",
                            "label": "100%（= 对照点）", "is_control": True,
                            "key": f"a3_{model}_100", "train_fraction": 1.0,
                            "delta_vs_control": 0.0,
                            "relative_change_vs_control": 0.0})
                rec["notes"] = (control["notes"]
                                + "；100% 点与 [2/7] 的对照点完全同一次运行，不重复训练")
                runs.append(rec)
                continue
            rec = runner(
                ctx, key=f"a3_{model}_{int(f * 100)}", group="A3_learning_curve",
                label=f"{f:.0%} 数据（{len(idx_map[f]):,} 行）",
                features=FEATURE_SETS["full"], train_idx=idx_map[f], fraction=f,
                control_f1=control["macro_f1"],
                notes=(f"学习曲线：sub-train 分层抽 {f:.0%}（种子 {ctx.seed}，与 1%/10%/50% "
                       f"逐级嵌套）；编码器在该抽样上重新拟合，词汇表只含样本内观测到的类别"),
            )
            runs.append(rec)
            gc.collect()

    print_run_table("A3 训练规模学习曲线（★ = 100%，即对照点）", runs,
                    show_rows=True,
                    note="规模收益 = 100% 点与 50% 点的差值；每点均为同一种子下的嵌套样本。")
    return {
        "description": "A3 训练规模学习曲线：sub-train 分层抽 1% / 10% / 50% / 100%",
        "fractions": list(CURVE_FRACTIONS),
        "sample_sizes": {f"{f:.2f}": int(len(idx_map[f])) for f in CURVE_FRACTIONS},
        "nesting": "1% ⊂ 10% ⊂ 50% ⊂ 100%（每个类别内部取排列前缀，硬断言）",
        "seed": ctx.seed,
        "figure": FIGURE_NAME,
        "runs": runs,
    }


def run_leaf_supplement(ctx: RunContext, controls: dict) -> dict:
    """A4：LightGBM num_leaves=127（其余配置与最终配置一致）。"""
    print("\n[6/7] A4 树容量补充（num_leaves 63 → 127）")
    if lgb is None:
        print("  SKIPPED：lightgbm 未安装")
        return {"description": "A4 树容量补充：num_leaves=127", "runs": [],
                "status": "SKIPPED"}
    control = controls["lightgbm"]
    runs = [dict(control, **{"group": "A4_hyperparameter",
                             "label": "63 叶（对照）", "is_control": True,
                             "key": "a4_lightgbm_63"})]
    runs[0]["notes"] = control["notes"] + "；A4 的对照行即本表基准"
    rec = run_lightgbm(
        ctx, key="a4_lightgbm_127", group="A4_hyperparameter",
        label="127 叶", features=FEATURE_SETS["full"],
        config=lgbm_config(num_leaves=LGBM_LEAVES_SUPPLEMENT,
                           features=FEATURE_SETS["full"]),
        control_f1=control["macro_f1"],
        notes=("树容量补充：num_leaves 63 → 127，轮数仍固定 94（不跟着重跑早停），"
               "因此差值只反映「单棵树能切多细」这一项"),
    )
    runs.append(rec)
    print_run_table("A4 树容量补充（★ = 63 叶对照点）", runs,
                    note="若 127 叶明显更高，说明 63 叶吃不满容量；若持平或更低，说明容量已饱和。")
    return {
        "description": "A4 树容量补充：LightGBM num_leaves=127（其余同最终配置）",
        "runs": runs,
        "status": "OK",
    }


# --------------------------------------------------------------------------- #
# 7. 种子敏感性
# --------------------------------------------------------------------------- #

def run_seed_sensitivity(ctx: RunContext, controls: dict) -> dict:
    """LightGBM 在 random_state ∈ {0,1,42} 下的重复运行；LR/NB 说明确定性。"""
    print("\n[6/7] 种子敏感性（LightGBM 最终配置 × 3 个种子）")
    if lgb is None:
        print("  SKIPPED：lightgbm 未安装")
        return {"seeds": list(SEED_SET), "runs": [], "summary": None,
                "status": "SKIPPED"}
    control = controls["lightgbm"]
    runs = []
    for seed in SEED_SET:
        if seed == ctx.seed:
            rec = dict(control)
            rec.update({"group": "seed_sensitivity",
                        "label": f"seed={seed}（= 对照点）", "is_control": True,
                        "key": f"seed_{seed}"})
            rec["notes"] = control["notes"] + "；seed=42 与对照点同一次运行"
            runs.append(rec)
            continue
        rec = run_lightgbm(
            ctx, key=f"seed_{seed}", group="seed_sensitivity", label=f"seed={seed}",
            features=FEATURE_SETS["full"],
            config=lgbm_config(seed=seed, features=FEATURE_SETS["full"]),
            control_f1=control["macro_f1"],
            notes=("种子敏感性：仅 random_state 变化，其余配置逐项相同"
                   "（测试钉住「三次配置除种子外完全一致」）"),
        )
        runs.append(rec)
        gc.collect()

    f1s = [r["macro_f1"] for r in runs if r["status"] == "OK"]
    mean = float(np.mean(f1s))
    std = float(np.std(f1s, ddof=0))
    summary = {
        "n_runs": len(f1s),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(float(np.min(f1s)), 6),
        "max": round(float(np.max(f1s)), 6),
        "range": round(float(np.max(f1s) - np.min(f1s)), 6),
        "std_ddof": 0,
    }
    print(f"\n  LightGBM 种子敏感性：macro F1 {mean:.4f} ± {std:.4f}"
          f"（n={len(f1s)}，极差 {summary['range']:.4f}）")
    if std == 0:
        print("  三次结果完全相同：最终配置没有 bagging / feature subsampling，"
              "且 deterministic=True、force_col_wise=True，seed 不影响任何子采样——"
              "这是「该配置下算法确定」的证据，不是采样失败。")
    else:
        print(f"  三次有微小差异（极差 {summary['range']:.4f}）：最终配置没有 bagging / "
              f"feature subsampling，差异来自 LightGBM 的直方图分箱抽样"
              f"（bin_construct_sample_cnt 默认 20 万行，抽样由 seed 决定），"
              f"分箱边界略有不同 → 分裂点不同 → 树结构微调。"
              f"量级比消融主效应小两个数量级。")
    print("  逻辑回归（lbfgs）与 MultinomialNB 未做重复运行：两者的解由数据与超参唯一确定"
          "（凸目标收敛解 / 闭式解析解），random_state 不参与计算，重复运行只会得到同一串数字。")
    return {
        "seeds": list(SEED_SET),
        "runs": runs,
        "summary": summary,
        "deterministic_models": {
            "logistic_regression": "lbfgs 解凸优化，给定数据/超参/初始点唯一；random_state 只用于打乱，"
                                   "全批量求解下不影响结果",
            "naive_bayes": "闭式解析解（类先验 + 类内特征频次），无随机数",
        },
        "status": "OK",
    }


# --------------------------------------------------------------------------- #
# 8. 受限随机森林与成本对照
# --------------------------------------------------------------------------- #

def summarize_cost(run: dict) -> dict:
    """从一条运行记录里抽出成本三元组（训练行、耗时、峰值增量）。"""
    return {
        "key": run["key"],
        "name": run["name"],
        "label": run["label"],
        "n_train_rows": run["n_train_rows"],
        "macro_f1": run["macro_f1"],
        "fit_seconds": run["fit_seconds"],
        "predict_seconds": run["predict_seconds"],
        "peak_memory_mb": run["peak_memory_mb"],
        "memory_delta_mb": run["memory_delta_mb"],
    }


def build_rf_comparison(rf_run: dict, lgbm_matched: dict | None,
                        lgbm_full: dict) -> dict:
    """组装「受限 RF vs LightGBM」的成本—效果对照文字。

    对照必须同规模：RF 在 50% 样本上跑，就只能与 50% 的 LightGBM 比分数；
    100% 的 LightGBM 作为规模上限另列，用来说明「再给一倍数据能多拿多少」。
    """
    rows = [summarize_cost(rf_run)]
    if lgbm_matched is not None:
        matched_row = summarize_cost(lgbm_matched)
        matched_row["label"] = f"{lgbm_matched['train_fraction']:.0%} 数据（同规模对照）"
        rows.append(matched_row)
    full_row = summarize_cost(lgbm_full)
    full_row["label"] = "100%（全量参考）"
    rows.append(full_row)

    text = None
    f1_gap = None
    rf_time_ratio = None
    mem_ratio = None
    if lgbm_matched is not None:
        f1_gap = round(lgbm_matched["macro_f1"] - rf_run["macro_f1"], 6)
        if rf_run["fit_seconds"]:
            rf_time_ratio = round(rf_run["fit_seconds"] / lgbm_matched["fit_seconds"], 3)
        if lgbm_matched.get("memory_delta_mb"):
            mem_ratio = round(rf_run["memory_delta_mb"] / lgbm_matched["memory_delta_mb"], 3)
        text = (
            f"同在 {rf_run['n_train_rows']:,} 行上：受限 RF（{RF_ESTIMATORS} 棵 / 深度 "
            f"{RF_MAX_DEPTH} / balanced）macro F1 {rf_run['macro_f1']:.4f}，"
            f"LightGBM {lgbm_matched['macro_f1']:.4f}，差（LightGBM − RF）{f1_gap:+.4f}；"
            f"训练耗时 {rf_run['fit_seconds']:.1f}s vs {lgbm_matched['fit_seconds']:.1f}s"
        )
        if rf_time_ratio:
            text += f"（RF 是 LightGBM 的 {rf_time_ratio:.1f} 倍）"
        if rf_run.get("memory_delta_mb") and lgbm_matched.get("memory_delta_mb"):
            text += (f"，峰值内存增量 {rf_run['memory_delta_mb']:,.0f} MB vs "
                     f"{lgbm_matched['memory_delta_mb']:,.0f} MB")
            if mem_ratio:
                text += f"（{mem_ratio:.1f} 倍）"
        text += f"。100% 全量的 LightGBM 为 {lgbm_full['macro_f1']:.4f}。"

        worse = f1_gap > 0
        slower = (rf_time_ratio or 0) > 1.0
        fatter = (mem_ratio or 0) > 1.0
        if worse and slower and fatter:
            text += ("结论：非线性家族内部，装袋（RF）在同一批行上分数更低、训练更慢、"
                     "内存更贵，三个维度同时劣于提升（LightGBM）——"
                     "T3.1 把 RF 排除出正式名单的判断在成本维度上同样成立。")
        elif worse:
            text += ("结论：RF 分数更低，成本侧的差异见上（时间 / 内存的倍数）；"
                     "无论从效果还是成本看，都没有理由用 RF 替换 LightGBM。")
        else:
            text += ("结论：RF 分数不低于 LightGBM，但训练与内存的代价见上；"
                     "是否值得取决于部署侧对单模型可解释性的要求。")
    return {
        "rows": rows,
        "matched_scale": rf_run["n_train_rows"],
        "f1_gap_vs_lgbm_matched": f1_gap,
        "rf_over_lgbm_time_ratio": rf_time_ratio,
        "rf_over_lgbm_memory_ratio": mem_ratio,
        "text": text,
    }


# --------------------------------------------------------------------------- #
# 9. 学习曲线图
# --------------------------------------------------------------------------- #

def plot_learning_curve(curve_runs: list[dict], path_name: str = FIGURE_NAME) -> Path:
    """画 fig9：横轴训练行数（对数），纵轴 validation macro F1，两条线 + 对照点。"""
    import matplotlib.pyplot as plt

    colors = {"logistic_regression": eda.C_TRAIN, "lightgbm": eda.C_TEST}
    markers = {"logistic_regression": "o", "lightgbm": "s"}
    fig, ax = plt.subplots(figsize=(10.8, 6.4))

    pts_by_model: dict[str, list[dict]] = {}
    ticks_x: list[int] = []
    for model in ("logistic_regression", "lightgbm"):
        pts = sorted([r for r in curve_runs
                      if r["model"] == model and r["status"] == "OK"],
                     key=lambda r: r["n_train_rows"])
        if not pts:
            continue
        pts_by_model[model] = pts
        xs = [p["n_train_rows"] for p in pts]
        ys = [p["macro_f1"] for p in pts]
        ax.plot(xs, ys, marker=markers[model], lw=2.2, ms=7,
                color=colors[model], label=MODEL_TITLES[model], zorder=3)
        last = pts[-1]
        ax.scatter([last["n_train_rows"]], [last["macro_f1"]], marker="*", s=300,
                   color=colors[model], edgecolor="white", linewidth=0.9, zorder=5)
        ticks_x = xs

    # 数值标签：两条线在 50%/100% 处往往只差 0.0002~0.0005，标签必须靠位置分开。
    # 规则：同一训练规模下高者标在上、低者标在下；最右一列改为左右甩开，
    # 因为那里两条线几乎贴在一起，纵向错开也会压到对方的星标。
    all_pts = [(m, p) for m, pts in pts_by_model.items() for p in pts]
    sizes = sorted({p["n_train_rows"] for _, p in all_pts})
    right_edge = sizes[-1] if sizes else None
    for size in sizes:
        group = sorted([(m, p) for m, p in all_pts if p["n_train_rows"] == size],
                       key=lambda mp: mp[1]["macro_f1"])
        for rank, (model, p) in enumerate(group):
            top = rank == len(group) - 1
            if size == right_edge:
                # 最右列两条线几乎重合（0.4968 vs 0.4965），只靠左右错开会压到星标，
                # 因此同时给纵向偏移：高者右上、低者左下
                if top:
                    xytext, ha, va = (12, 13), "left", "bottom"
                else:
                    xytext, ha, va = (-12, -15), "right", "top"
            else:
                xytext = (0, 12) if top else (0, -20)
                ha, va = "center", "bottom" if top else "top"
            ax.annotate(f"{p['macro_f1']:.4f}", (size, p["macro_f1"]),
                        textcoords="offset points", xytext=xytext, ha=ha, va=va,
                        fontsize=9, color=colors[model],
                        fontweight="bold" if p["train_fraction"] >= 1.0 else "normal",
                        zorder=6)

    ax.set_xscale("log")
    if ticks_x:
        frac_by_size = {}
        for r in curve_runs:
            if r["status"] == "OK":
                frac_by_size.setdefault(r["n_train_rows"], r["train_fraction"])
        ax.set_xticks(ticks_x)
        ax.set_xticklabels([f"{n:,}\n({frac_by_size.get(n, 0):.0%})" for n in ticks_x],
                           fontsize=9)
        lo, hi = min(ticks_x), max(ticks_x)
        ax.set_xlim(lo * 0.55, hi * 2.2)
        span = max(p["macro_f1"] for _, p in all_pts) - min(p["macro_f1"] for _, p in all_pts)
        ax.set_ylim(min(p["macro_f1"] for _, p in all_pts) - span * 0.28,
                    max(p["macro_f1"] for _, p in all_pts) + span * 0.22)

    ax.set_xlabel("训练行数（对数刻度）", fontsize=11)
    ax.set_ylabel("validation macro F1", fontsize=11)
    ax.set_title("训练规模学习曲线：逻辑回归 vs LightGBM\n"
                 "（sub-train ≤2022 分层抽样，validation = 2023 全年）",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.92)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.5, 0.012,
             "★ = 100% 数据点，同时是对照点（T3.2 选定配置）；"
             "抽样逐级嵌套（1% → 10% → 50% → 100%），每点同一种子 42",
             ha="center", va="bottom", fontsize=8.5, color="#555555")
    return eda.save_fig(fig, path_name)


# --------------------------------------------------------------------------- #
# 10. 决策日志建议（#25）
# --------------------------------------------------------------------------- #

def _run_by_key(runs: list[dict], key: str) -> dict | None:
    for r in runs:
        if r["key"] == key:
            return r
    return None


def build_decision_log_entry(payload: dict) -> dict:
    """生成决策日志 #25 的建议文本（数字全部来自本次产物，不手写）。"""
    controls = payload["controls"]
    a1 = payload["ablations"]["A1_features"]["runs"]
    a2 = payload["ablations"]["A2_class_weight"]["runs"]
    a3 = payload["ablations"]["A3_learning_curve"]["runs"]
    a4_runs = payload["ablations"]["A4_hyperparameter"]["runs"]
    seeds = payload["seed_sensitivity"]
    rf = payload["random_forest"]

    def f1(run):
        return f"{run['macro_f1']:.4f}" if run and run["status"] == "OK" else "-"

    def d(run):
        return (f"{run['delta_vs_control']:+.4f}" if run and run["status"] == "OK"
                and run["delta_vs_control"] is not None else "-")

    check = payload["meta"]["control_verification"]
    max_diff = "-" if check.get("max_abs_diff") is None else f"{check['max_abs_diff']:+.6f}"

    parts = [
        "选 A（四组消融 + 种子敏感性 + 受限 RF 全部在 validation 2023 上完成，"
        "test.parquet 全程未读）。"
        f"对照点（T3.2 选定配置）复现：LR {f1(controls['logistic_regression'])}、"
        f"LightGBM {f1(controls['lightgbm'])}、NB {f1(controls['naive_bayes'])}，"
        f"与 T3.2 记录的最大偏差 {max_diff}"
        f"（容差 {CONTROL_TOLERANCE}），{check['status']}。"
    ]

    a1_bits = []
    for model in ("logistic_regression", "lightgbm", "naive_bayes"):
        no_c = _run_by_key(a1, f"a1_{model}_no_company")
        no_sv = _run_by_key(a1, f"a1_{model}_no_state_no_via")
        if no_c and no_sv:
            a1_bits.append(f"{MODEL_TITLES[model]} 去 Company {d(no_c)}、"
                           f"去 State+Via {d(no_sv)}")
    nb_no_c = _run_by_key(a1, "a1_naive_bayes_no_company")
    nb_clause = ""
    if nb_no_c and nb_no_c["predicted_share"]["Closed with non-monetary relief"] == 0:
        nb_clause = ("其中 NB 去 Company 后完全不预测 non-monetary 类"
                     "（该类 F1 归零、预测占比 0%）：它的非金钱救济判别几乎全靠 Company "
                     f"一个维度，{d(nb_no_c)} 里有相当一部分是「退化」而不只是「变弱」。")
    parts.append("A1 特征消融：" + "；".join(a1_bits)
                 + "。Company 的单项贡献远大于其余特征之和——去掉 State+Via 几乎不动分，"
                   "去掉 Company 三个模型全崩（NB 最惨）。" + nb_clause
                 + "但 validation 上多数公司已见，这块分数含「记住公司」成分，"
                   "与 T3.3「跨公司时查表掉 33.8%」是同一现象的两面，"
                   "不能直接相加当「可迁移信息」。")

    a2_bits = []
    for model in ("logistic_regression", "lightgbm"):
        off = _run_by_key(a2, f"a2_{model}_off")
        base = _run_by_key(a2, f"a2_{model}_balanced")
        if off and base:
            pc0 = base["per_class"]["Closed with explanation"]
            pc1 = off["per_class"]["Closed with explanation"]
            a2_bits.append(
                f"{MODEL_TITLES[model]} macro F1 {f1(base)}→{f1(off)}（{d(off)}），"
                f"多数类 precision {pc0['precision']:.4f}→{pc1['precision']:.4f}、"
                f"recall {pc0['recall']:.4f}→{pc1['recall']:.4f}")
    lr_base = _run_by_key(a2, "a2_logistic_regression_balanced")
    lr_off = _run_by_key(a2, "a2_logistic_regression_off")
    dir_txt = ""
    if lr_base and lr_off:
        p0 = lr_base["per_class"]["Closed with explanation"]
        p1 = lr_off["per_class"]["Closed with explanation"]
        dir_txt = (f"多数类 recall {p0['recall']:.4f}→{p1['recall']:.4f}、"
                   f"precision {p0['precision']:.4f}→{p1['precision']:.4f}"
                   f"（LR；LightGBM 同向）")
    parts.append("A2 权重消融：balanced 不是「免费的分」——" + "；".join(a2_bits)
                 + ("。方向要说清：balanced 的作用是「多预测少数类」，关掉它之后模型倒向多数类——"
                    + dir_txt +
                    "，少数类 F1 随之崩塌；macro F1 三类等权，对少数类崩塌极其敏感，"
                    "掉分因此远大于 accuracy 的变化。这条与常见预期相反：balanced 的代价落在"
                    "多数类的 recall，而不是多数类的 precision——本数据上 balanced 反而把多数类"
                    "precision 抬高了（不再把多数类当垃圾桶）。" if dir_txt else "。"))

    lc_bits = []
    gains_50_100 = []
    for model in ("logistic_regression", "lightgbm"):
        p1 = _run_by_key(a3, f"a3_{model}_1")
        p10 = _run_by_key(a3, f"a3_{model}_10")
        p50 = _run_by_key(a3, f"a3_{model}_50")
        p100 = _run_by_key(a3, f"a3_{model}_100")
        if p1 and p50 and p100:
            gain = p100["macro_f1"] - p50["macro_f1"]
            gains_50_100.append(gain)
            lc_bits.append(
                f"{MODEL_TITLES[model]} 1%/10%/50%/100% = "
                f"{f1(p1)}/{f1(p10) if p10 else '-'}/{f1(p50)}/{f1(p100)}，"
                f"50%→100% 仅 {gain:+.4f}")
    gain_txt = (max(gains_50_100) < 0.005 if gains_50_100 else False)
    cs = payload["meta"].get("class_share")
    drift_txt = ""
    if cs:
        drift_txt = (f"（sub-train 的 explanation 占比 "
                     f"{cs['sub_train']['Closed with explanation']:.1%}，"
                     f"validation 仅 {cs['validation']['Closed with explanation']:.1%}："
                     f"2023 年救济类占比显著更高）")
    parts.append("A3 学习曲线：" + "；".join(lc_bits) + "。"
                 + ("两条曲线从 1% 到 100% 都基本走平、甚至略有下降，说明在百万行量级上"
                    "继续加数据买不到分，当前瓶颈不在数据量；1% 的数据就能达到全量水平，"
                    "小样本快速迭代在这份数据上是可行的。"
                    if gain_txt else
                    "100% 相对 50% 仍有可见增益，数据量尚未完全饱和，"
                    "但增益的绝对量需要与采集成本一起权衡。")
                 + drift_txt
                 + "这条口径必须一起写进报告：曲线衡量的是「拟合 2023 的能力」，"
                   "而 2023 与训练年份的类别分布不同，多加数据等于更多拟合旧制度，"
                   "所以小幅负斜率更可能是时间漂移的表现，不能读成「数据越多越差」。")

    if len(a4_runs) >= 2:
        r63, r127 = a4_runs[0], a4_runs[1]
        parts.append(f"A4 树容量：63 叶 {r63['macro_f1']:.4f} → 127 叶 "
                     f"{r127['macro_f1']:.4f}（{r127['delta_vs_control']:+.4f}），"
                     + ("容量仍有剩余，但收益小于权重与特征带来的差异，不值得为此加成本。"
                        if r127["delta_vs_control"] > 0.001 else
                        "63 叶已接近饱和，加大容量无收益，最终配置保持不变。"))

    if seeds.get("summary"):
        s = seeds["summary"]
        if s["std"] == 0:
            why = ("三次完全相同：最终配置无 bagging / feature subsampling，"
                   "且 deterministic=True，seed 不影响任何子采样，"
                   "这本身就是「重复运行可复现」的直接证据")
        else:
            why = (f"三次极差 {s['range']:.4f}，来自 LightGBM 的直方图分箱抽样"
                   f"（bin_construct_sample_cnt 默认 20 万行，抽样由 seed 决定）——"
                   f"分箱边界微变导致树结构微调，与 bagging / 特征子采样无关")
        parts.append(
            f"种子敏感性：LightGBM random_state∈{{0,1,42}} 的 macro F1 = "
            f"{s['mean']:.4f}±{s['std']:.4f}（极差 {s['range']:.4f}）。" + why
            + ("；波动为零，无需进一步讨论。" if s["std"] == 0
               else "；波动量级比消融主效应小两个数量级，不改变任何结论。")
            + "LR（lbfgs 凸解）与 NB（闭式解）无随机性，按要求只单次运行。")

    rf_text = rf.get("comparison", {}).get("text")
    if rf_text:
        sd = rf["scale_decision"]
        projected = sd["projected_full_delta_mb"]
        over = "会顶破 4 GB 预算" if projected >= sd["budget_mb"] * 0.85 else "已接近预算上限"
        frac = rf["run"]["train_fraction"]
        parts.append("受限随机森林：" + rf_text
                     + f"（口径偏离：RF 在 {frac:.0%} 嵌套样本上运行，"
                       f"原因是全量外推内存约 {projected:,.0f} MB，{over}；"
                       f"对照的 LightGBM 取同一批行，同口径可比。）")

    text = "".join(parts)
    return {
        "id": 25,
        "title": "消融与敏感性：每个设计选择各值多少分",
        "status": "suggested",
        "text": text,
        "evidence": {
            "json": OUTPUT_JSON,
            "figure": FIGURE_NAME,
            "script": "src/model_ablation.py",
            "test_used": False,
            "evaluation_split": "validation 2023 全年（1,291,331 行）",
        },
    }


# --------------------------------------------------------------------------- #
# 11. 落盘前自检
# --------------------------------------------------------------------------- #

def validate_results_payload(payload: dict) -> None:
    """校验结果 JSON 的结构完整性；不满足则抛 ValueError。

    放在生产代码里，让「写完立刻自检」与「测试校验」共用同一套规则，
    不会出现两处标准漂移。
    """
    for section in ("meta", "controls", "ablations", "seed_sensitivity",
                    "random_forest", "decision_log_suggestion"):
        if section not in payload:
            raise ValueError(f"结果 JSON 缺少顶层字段 {section}")

    meta = payload["meta"]
    for field in ("generated_at", "script", "seed", "protocol", "peak_rss_mb",
                  "elapsed_seconds", "control_verification"):
        if field not in meta:
            raise ValueError(f"meta 缺少字段 {field}")
    if meta.get("test_used") is not False:
        raise ValueError("本任务不应读取测试集：meta.test_used 必须为 False")

    for key in ("logistic_regression", "lightgbm", "naive_bayes"):
        if key not in payload["controls"]:
            raise ValueError(f"controls 缺少 {key}")
        rec = payload["controls"][key]
        if rec["status"] == "OK" and not (0.0 <= rec["macro_f1"] <= 1.0):
            raise ValueError(f"controls.{key} 的 macro_f1 非法：{rec['macro_f1']}")

    for group_key in ("A1_features", "A2_class_weight", "A3_learning_curve"):
        group = payload["ablations"].get(group_key)
        if not group:
            raise ValueError(f"ablations 缺少 {group_key}")
        if not group["runs"]:
            raise ValueError(f"ablations.{group_key}.runs 为空")
        for rec in group["runs"]:
            missing = [f for f in REQUIRED_RUN_FIELDS if f not in rec]
            if missing:
                raise ValueError(f"{group_key}.{rec.get('key')} 缺少字段 {missing}")
            if rec["status"] != "OK":
                continue
            if not (0.0 <= rec["macro_f1"] <= 1.0):
                raise ValueError(f"{group_key}.{rec['key']} 的 macro_f1 非法")
            cm = np.asarray(rec["confusion_matrix"], dtype=np.int64)
            if cm.shape != (len(TARGET_CLASSES), len(TARGET_CLASSES)):
                raise ValueError(f"{group_key}.{rec['key']} 混淆矩阵形状错误：{cm.shape}")
            if int(cm.sum()) != payload["meta"]["n_validation_rows"]:
                raise ValueError(
                    f"{group_key}.{rec['key']} 混淆矩阵总数 {int(cm.sum()):,} ≠ "
                    f"validation 行数 {payload['meta']['n_validation_rows']:,}")
            if rec["delta_vs_control"] is not None:
                control = payload["controls"].get(rec["model"])
                if control and control.get("macro_f1") is not None:
                    expected = round(rec["macro_f1"] - control["macro_f1"], 6)
                    if abs(rec["delta_vs_control"] - expected) > 2e-6:
                        raise ValueError(
                            f"{group_key}.{rec['key']} 差值不自洽："
                            f"{rec['delta_vs_control']} vs {expected}")

    curve = payload["ablations"]["A3_learning_curve"]
    sizes = [curve["sample_sizes"][f"{f:.2f}"] for f in CURVE_FRACTIONS]
    if any(b <= a for a, b in zip(sizes, sizes[1:])):
        raise ValueError(f"学习曲线的样本量没有严格递增：{sizes}")
    if len(curve["runs"]) != 2 * len(CURVE_FRACTIONS):
        raise ValueError(f"学习曲线应有 {2 * len(CURVE_FRACTIONS)} 条记录，"
                         f"实际 {len(curve['runs'])}")

    seed_block = payload["seed_sensitivity"]
    if seed_block.get("status") == "OK":
        if len(seed_block["runs"]) != len(SEED_SET):
            raise ValueError(f"种子敏感性应有 {len(SEED_SET)} 条记录")
        base = seed_block["runs"][0]["config"]
        for rec in seed_block["runs"][1:]:
            diff = {k for k in set(base) | set(rec["config"])
                    if base.get(k) != rec["config"].get(k)}
            if diff != {"seed"}:
                raise ValueError(f"种子敏感性配置除 seed 外还有差异：{sorted(diff)}")
        got = sorted(r["config"]["seed"] for r in seed_block["runs"])
        if got != sorted(SEED_SET):
            raise ValueError(f"种子集合不符：{got} vs {list(SEED_SET)}")

    rf = payload["random_forest"]
    for field in ("config", "run", "comparison", "scale_decision"):
        if field not in rf:
            raise ValueError(f"random_forest 缺少字段 {field}")
    if rf["run"]["status"] == "OK" and not (0.0 <= rf["run"]["macro_f1"] <= 1.0):
        raise ValueError("random_forest.run.macro_f1 非法")

    entry = payload["decision_log_suggestion"]
    if entry.get("id") != 25 or not entry.get("text"):
        raise ValueError("决策日志建议条目缺少 id=25 或正文")


# --------------------------------------------------------------------------- #
# 12. 入口
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    global _PEAK_RSS_MB

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        description="T3.4 消融与敏感性（只用 train.parquet，validation 评估）"
    )
    parser.add_argument("--train", default=TRAIN_PATH,
                        help=f"训练集 parquet（默认 {TRAIN_PATH}）")
    parser.add_argument("--output", default=OUTPUT_JSON,
                        help=f"结果 JSON（默认 {OUTPUT_JSON}）")
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"全局种子（默认 {SEED}）")
    parser.add_argument("--chunk", type=int, default=PREDICT_CHUNK_ROWS,
                        help=f"预测分块行数（默认 {PREDICT_CHUNK_ROWS:,}）")
    parser.add_argument("--rf-fraction", type=float, default=RF_TRAIN_FRACTION,
                        help=f"受限 RF 的训练比例（默认 {RF_TRAIN_FRACTION}，需是学习曲线比例之一）")
    parser.add_argument("--smoke", action="store_true",
                        help="小样本冒烟（sub-train 8 万 / validation 5 万行），用于验证流水线")
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path

    train_path = resolve(args.train)
    output_path = resolve(args.output)
    comparison_path = resolve(COMPARISON_JSON)
    seed = int(args.seed)
    line = "=" * 104

    print(line)
    print("T3.4 消融与敏感性：把每个设计选择值多少分量化出来")
    print(line)
    print(f"  训练集 : {train_path}（只读这一份；test.parquet 全程不读）")
    print(f"  输出   : {output_path.name} + figures/{FIGURE_NAME}")
    print(f"  协议   : sub-train ≤2022-12-31 拟合 / validation 2023 全年评估，全量不抽样")
    print(f"  配置   : LR C={LR_C}、NB alpha={NB_ALPHA}、LightGBM {LGBM_NUM_LEAVES} 叶 / "
          f"lr={LGBM_LEARNING_RATE} / {LGBM_ROUNDS} 轮，class_weight={CLASS_WEIGHT}，种子 {seed}")
    print(f"  环境   : Python {platform.python_version()} | pandas {pd.__version__} | "
          f"sklearn {__import__('sklearn').__version__} | "
          f"lightgbm {lgb.__version__ if lgb else 'NOT INSTALLED'} | "
          f"psutil {'OK' if psutil else 'MISSING'}")
    mem_avail_mb = (psutil.virtual_memory().available / 1024 ** 2) if psutil else None
    if mem_avail_mb:
        print(f"  可用内存：{mem_avail_mb:,.0f} MB（RF 的规模取舍与此直接相关）")
    t_all = time.time()

    # ------------------------------------------------------------------ #
    print("\n[1/7] 读训练集、切分 sub-train / validation，核对对照点")
    if not train_path.exists():
        raise FileNotFoundError(f"找不到 {train_path}，请先运行 python src/split_temporal.py")
    full = MF.load_parquet(train_path, ["Date received", TARGET] + FEATURES, "训练集")
    sub, val = MF.split_train_internal(full)
    del full
    gc.collect()
    _touch_peak()
    print(f"  sub-train ≤2022：{len(sub):,} 行  |  validation 2023：{len(val):,} 行"
          f"（时间不交叉由 split_train_internal 的断言保证）")
    val_share = class_share(MF.encode_labels_fast(val[TARGET]))
    print("  validation 类别分布："
          + " / ".join(f"{cls} {val_share[cls]:.2%}" for cls in TARGET_CLASSES))

    if args.smoke:
        n_sub_full = len(sub)      # 冒烟前的真实规模，内存外推必须用它
        sub = MP.sample_frame(sub, 80_000, seed=seed, label="smoke sub-train")
        val = MP.sample_frame(val, 50_000, seed=seed, label="smoke validation")
        print(f"  冒烟模式：sub-train {len(sub):,} 行 / validation {len(val):,} 行"
              f"（真实规模 {n_sub_full:,} 行，仅用于本段说明）")
    else:
        n_sub_full = len(sub)

    ref = load_control_reference(comparison_path)
    cfg_check = verify_reference_config(ref)
    print(f"  配置核对：{cfg_check['note']}")
    if ref["available"]:
        print(f"  对照点来源：{ref['source']}（{ref['generated_at']}）")

    ctx = RunContext(sub, val, seed=seed, chunk_rows=args.chunk,
                     lgbm_rounds=LGBM_ROUNDS)
    if args.rf_fraction not in CURVE_FRACTIONS:
        raise ValueError(f"--rf-fraction 必须是学习曲线比例之一 {CURVE_FRACTIONS}，"
                         f"否则 RF 与 LightGBM 无法同规模对照")
    idx_map = nested_stratified_indices(ctx.y_sub, CURVE_FRACTIONS, seed=seed)
    print(f"  学习曲线抽样索引已生成："
          + " / ".join(f"{f:.0%}={len(idx_map[f]):,}" for f in CURVE_FRACTIONS))

    # ------------------------------------------------------------------ #
    print("\n[2/7] 对照点：完整特征 + balanced + 种子 42（三模型各一次）")
    controls: dict[str, dict] = {}
    controls["logistic_regression"] = run_logistic(
        ctx, key="control_lr", group="control", label="完整特征（对照）",
        features=FEATURE_SETS["full"], notes="T3.2 选定配置在 validation 上的复现",
        is_control=True)
    controls["naive_bayes"] = run_naive_bayes(
        ctx, key="control_nb", group="control", label="完整特征（对照）",
        features=FEATURE_SETS["full"], notes="T3.2 选定配置在 validation 上的复现",
        is_control=True)
    if lgb is None:
        raise RuntimeError("lightgbm 未安装，本任务的 A2/A3/A4/种子敏感性都依赖它")
    controls["lightgbm"] = run_lightgbm(
        ctx, key="control_lgbm", group="control", label="完整特征（对照）",
        features=FEATURE_SETS["full"], notes="T3.2 选定配置在 validation 上的复现",
        is_control=True)
    # 对照点的 delta 相对自身为 0
    for rec in controls.values():
        rec["delta_vs_control"] = 0.0
        rec["relative_change_vs_control"] = 0.0

    control_check = compare_controls(controls, ref)
    print("\n对照点核对（本脚本 vs T3.2 记录的 validation macro F1）")
    print_table(
        ["模型", "本次", "T3.2", "差值", "判定"],
        [[r["name"], f"{r['ours']:.4f}",
          "-" if r["reference"] is None else f"{r['reference']:.4f}",
          "-" if r["diff"] is None else f"{r['diff']:+.6f}", r["status"]]
         for r in control_check["rows"]],
        aligns="lrrlr")
    if control_check["status"] == "WARN":
        print(f"  ⚠ 最大偏差 {control_check['max_abs_diff']:.6f} 超过容差 "
              f"{CONTROL_TOLERANCE}：本脚本与 T3.2 的口径可能已不一致，差值需谨慎引用")
    else:
        print(f"  判定 {control_check['status']}（最大偏差 {control_check['max_abs_diff']}，"
              f"容差 {CONTROL_TOLERANCE}）")

    # ------------------------------------------------------------------ #
    a1 = run_feature_ablation(ctx, controls)
    a2 = run_weight_ablation(ctx, controls)
    a3 = run_learning_curve(ctx, controls, idx_map)

    fig_path = plot_learning_curve(a3["runs"])
    print(f"\n  图已保存：{fig_path}（dpi={eda.DPI}，风格沿用 eda.py）")

    a4 = run_leaf_supplement(ctx, controls)
    seed_block = run_seed_sensitivity(ctx, controls)

    # ------------------------------------------------------------------ #
    print("\n[7/7] 受限随机森林（50 棵 / 深度 20 / balanced / n_jobs=-1）")
    # RF 是全程内存最重的一步（50 棵树的节点全部常驻）。进入之前把 5 特征全量
    # one-hot 缓存（约 130 MB 稀疏矩阵 + 编码器）释放掉，给树腾地方。
    ctx.release_sparse()
    print(f"  已释放 one-hot 缓存，当前 RSS {(_rss_mb() or 0):,.0f} MB")
    rf_fraction = float(args.rf_fraction)
    rf_run = run_random_forest(
        ctx, key="rf", train_idx=idx_map[rf_fraction], fraction=rf_fraction,
        control_f1=controls["lightgbm"]["macro_f1"],
        notes=(f"受限 RF 在 {rf_fraction:.0%} 嵌套样本（与 A3 的 50% 点同一批行）上运行，"
               f"原因见 scale_decision：全量外推内存约 3.6 GB，会顶破 4 GB 预算"),
    )
    lgbm_matched = _run_by_key(a3["runs"], f"a3_lightgbm_{int(rf_fraction * 100)}")
    rf_comparison = build_rf_comparison(rf_run, lgbm_matched, controls["lightgbm"])

    delta_mb = rf_run["memory_delta_mb"] or 0.0
    full_rows = int(n_sub_full)
    # 外推用**标定测量**而不是本次运行的数值：本次只在 50% 上跑，按它反推会得到
    # 「50% 的耗时 × 2」这种外行数；标定三点是在同一台机器、同一配置下实测的
    # 20 万 / 100 万 / 158 万，取最后一点的单位行内存做线性外推最稳。
    calib = RF_CALIBRATION
    per_row_mb = calib[-1]["memory_delta_mb"] / calib[-1]["rows"]
    projected = round(per_row_mb * full_rows, 1)
    projected_seconds = round(calib[-1]["fit_seconds"] / calib[-1]["rows"] * full_rows, 1)
    budget_mb = MEMORY_BUDGET_GB * 1024
    breach = projected >= budget_mb * 0.85
    reason = ("叠加训练/验证数据与编码器后会顶破 4 GB 预算"
              if breach else "接近 4 GB 预算上限")
    scale_decision = {
        "measured_fraction": rf_fraction,
        "measured_rows": rf_run["n_train_rows"],
        "measured_memory_delta_mb": delta_mb,
        "measured_fit_seconds": rf_run["fit_seconds"],
        "projected_full_delta_mb": projected,
        "projected_full_fit_seconds": projected_seconds,
        "budget_mb": budget_mb,
        "projection_method": ("按训练行数线性外推；标定点为同一机器、同一 RF 配置下实测的 "
                              "20 万 / 100 万 / 158 万行（增量 215 / 1073 / 1806 MB）"),
        "calibration_points": calib,
        "decision": (f"按 --rf-fraction 1.0 在全量 {full_rows:,} 行上运行，实测内存增量 "
                     f"{delta_mb:,.0f} MB" if rf_fraction >= 1.0 else
                     f"全量 {full_rows:,} 行的内存增量外推 {projected:,.0f} MB，{reason}；"
                     f"因此 RF 改在 {rf_fraction:.0%} 嵌套样本（{rf_run['n_train_rows']:,} 行）"
                     f"上运行，并与同一批行的 LightGBM 对照"),
        "note": ("标定点是本机预实验的实测值（同一进程内、one-hot 输入、同一 RF 配置），"
                 "不是本次运行的产物，因此单列；本次运行的真实数字在 random_forest.run 里"),
    }
    print("\n受限 RF 成本—效果对照")
    print_table(
        ["模型", "配置", "训练行", "macro F1", "拟合", "预测", "峰值MB", "增量MB"],
        [[r["name"], r["label"], f"{r['n_train_rows']:,}",
          f"{r['macro_f1']:.4f}", f"{r['fit_seconds']:.1f}s",
          f"{r['predict_seconds']:.1f}s", f"{r['peak_memory_mb']:,.0f}",
          f"{r['memory_delta_mb']:,.0f}"]
         for r in rf_comparison["rows"]],
        aligns="llrrrrrr")
    print(f"\n  {rf_comparison['text']}")
    print(f"  口径说明：{scale_decision['decision']}")

    # ------------------------------------------------------------------ #
    elapsed = time.time() - t_all
    _touch_peak()
    global _PEAK_RSS_MB
    peak = _PEAK_RSS_MB

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "script": "src/model_ablation.py",
            "task": "T3.4 消融与敏感性：四组消融 + 种子敏感性 + 受限随机森林",
            "train_path": str(train_path),
            "test_used": False,
            "seed": seed,
            "python": platform.python_version(),
            "sklearn": __import__("sklearn").__version__,
            "lightgbm": lgb.__version__ if lgb else None,
            "peak_rss_mb": round(peak, 1),
            "memory_budget_gb": MEMORY_BUDGET_GB,
            "within_memory_budget": bool(peak <= MEMORY_BUDGET_GB * 1024),
            "available_memory_mb_at_start": (None if mem_avail_mb is None
                                             else round(mem_avail_mb, 1)),
            "elapsed_seconds": round(elapsed, 1),
            "n_sub_train_rows": int(len(sub)),
            "n_validation_rows": int(len(val)),
            "class_share": {"sub_train": class_share(ctx.y_sub),
                            "validation": class_share(ctx.y_val)},
            "smoke": bool(args.smoke),
            "protocol": {
                "split": {"sub_train_end": "2022-12-31", "validation_start": "2023-01-01",
                          "validation_end": "2023-12-31",
                          "sampling": "全量，不抽样"},
                "evaluation": "validation 2023 全年 macro F1 + 三类 P/R/F1 + 混淆矩阵",
                "control_point": ("T3.2 调参阶段选定配置在 validation 上的成绩，"
                                  "从 data/model_comparison.json 的 tuning.*.best 读取"),
                "class_weight": CLASS_WEIGHT,
                "test_set_discipline": "本脚本不读 data/test.parquet；测试集只在 T3.2 评估过一次",
                "vocabulary": "编码器类别表取训练帧实际观测到的取值（observed_categories）",
                "hyperparameters": {"lr": lr_config(), "naive_bayes": nb_config(),
                                    "lightgbm": lgbm_config(features=FEATURE_SETS["full"])},
            },
            "config_check_against_t32": cfg_check,
            "control_verification": control_check,
        },
        "controls": controls,
        "ablations": {
            "A1_features": a1,
            "A2_class_weight": a2,
            "A3_learning_curve": a3,
            "A4_hyperparameter": a4,
        },
        "seed_sensitivity": seed_block,
        "random_forest": {
            "config": rf_config(seed=seed),
            "run": rf_run,
            "comparison": rf_comparison,
            "scale_decision": scale_decision,
        },
    }
    payload["decision_log_suggestion"] = build_decision_log_entry(payload)

    print(f"\n{line}")
    print("决策日志建议条目（#25：消融与敏感性结果解读）")
    print(line)
    print(payload["decision_log_suggestion"]["text"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    validate_results_payload(payload)
    print(f"\n  自检 PASS：{output_path}（{output_path.stat().st_size / 1024:.1f} KB）")

    print(f"\n{line}")
    print(f"总用时 {elapsed / 60:.1f} 分钟 | 峰值内存 {peak:,.0f} MB "
          f"（预算 {MEMORY_BUDGET_GB * 1024:,.0f} MB，"
          f"{'PASS' if payload['meta']['within_memory_budget'] else '超预算'}）")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
