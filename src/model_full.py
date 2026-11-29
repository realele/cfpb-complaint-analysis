#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段三正式对照：全量训练 + 测试集一次性最终评估（T3.2）。

T3.1 的 pilot 用 30 万/10 万行的小样本筛出了"进入正式对照"的名单（决策日志 #21）。
本脚本在该名单上做**全量**训练与**一次性**测试集评估：

  1. P×I×C 查表（基线代表）——复用 ``baseline_temporal.build_lookup/apply_lookup``
  2. 逻辑回归（可解释代表）——one-hot 稀疏 + ``class_weight='balanced'``
  3. LightGBM（非线性主代表）——5 个特征全部走原生类别通道
  4. MultinomialNB（零成本对照）——one-hot 输入

多数类与 P×I 查表两条基线不重跑，直接引用阶段二在**同一个测试集**上的数字
（``data/baseline_temporal_stats.json``），并在比较表里注明来源——它们与本脚本
的四条结果口径一致（同一 test.parquet、同一 B×I 实现、同一种子），可以并排比较。

★ 测试集纪律（本脚本的结构性承诺）
--------------------------------
``data/test.parquet`` 只在最后的"最终评估"环节读一次，且读取代码集中在
``evaluate_on_test()`` 里；调参阶段连"读进来"这个动作都不存在。为了让这条纪律
可被机械检查而不是靠自觉，设置了两个硬门禁：

  - ``split_train_internal`` 只吃 ``train.parquet``，切 sub-train / validation；
  - ``guard_final_fit`` 在每次最终拟合前断言"训练侧最晚日期 ≤ 2023-12-31 且严格早于
    测试侧最早日期"，并记录拟合行数。违反即抛错，不写任何结果。

调参协议（报告的"实验严谨性"一节直接引用这里的数字）
--------------------------------------------------
- 划分：sub-train = ``Date received ≤ 2022-12-31``（3,164,780 行）、validation =
  2023 全年（1,291,331 行）。**全量、不抽样**——与 pilot 同口径但用全部行，因为
  调参结论要迁移到 445 万行的最终拟合上，抽样会让"最优超参数"在小样本上偏移。
- 网格：逻辑回归 C∈{0.1, 1.0, 10.0}；LightGBM num_leaves∈{31, 63} ×
  learning_rate∈{0.05, 0.1}（4 点，n_estimators 上限 2000 + validation
  early stopping 50 轮）；MultinomialNB alpha∈{0.1, 1.0}。每个点都记录成绩并打印。
- 选点：validation macro F1 最高；平局取网格先后顺序（``select_best`` 是纯函数，
  同输入必然同输出，这条由 ``tests/test_model_full.py`` 覆盖）。
- 最终模型：选定超参数后在**全量 train（4,456,111 行，含 2023）**上重新拟合一次，
  再评估测试集。LightGBM 最终重拟合时没有 validation 可用，``num_boost_round``
  固定为调参阶段 early stopping 选出的最佳轮数——这是唯一自洽的做法（若沿用 2000
  轮上限，模型会比调参阶段"训练得更久"，等于偷偷换了配置）。

两处必须写清口径的妥协
--------------------
1. **LightGBM 的 early stopping 指标是 multi_logloss，不是 macro F1。**
   若用 macro F1 做 early stopping，每一轮都要在 129 万行上做一次三分类预测并算
   混淆矩阵，上千轮下来不可行。所以"轮数"由 logloss 定，而**网格点之间与最终选点
   一律用 macro F1**。两个口径不一致是已知的妥协，结果 JSON 里以
   ``early_stopping_metric`` 字段显式标注。
2. **未见类别（测试集出现、训练集没见过的取值）如何编码**：
   - one-hot（逻辑回归 / 朴素贝叶斯）：``handle_unknown='ignore'`` → 该特征整行
     全 0，等于"不给信号"；
   - LightGBM：类别编码为 -1，LightGBM 把负值当缺失值处理，即走缺失分支。
   两者语义不同但都合法，不能混着解释；测试集每个特征的未见比例会被实测并写进
   结果（``unseen_rate``），供报告说明"公司记忆"到底覆盖了多少行。

内存与耗时预算
------------
峰值 ≤ 4 GB：one-hot 全量训练矩阵是 445 万行 × 5 个非零元 = 2,230 万非零元，
float32 数据 + int32 索引约 180 MB（若是稠密矩阵则 4.45M × 7030 × 4B = 125 GB，
所以必须稀疏）；测试集预测按 100 万行分块做，任何时刻只有一个分块在内存里。
LightGBM 的 Dataset 是 445 万 × 5 字节级分箱，可忽略。总时长目标 < 60 分钟，
实测值打印在末尾。

运行::

    python src/model_full.py                  # 完整正式对照
    python src/model_full.py --help

输出：``data/model_comparison.json``（协议说明 + 调参轨迹 + 4 个模型最终指标 +
引用的 2 条基线 + 决策日志建议条目）。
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder

# 清洗规则的唯一实现：特征列、目标列、类别顺序都从这里取。
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402
# 阶段二的查表与评估工具，全部复用，不重写：
#   build_lookup / apply_lookup       —— 内存高效的 P×I×C 查表（决策日志 #14 的坑在里面）
#   _per_class_metrics / macro_f1_from_cm —— 从混淆矩阵推指标，与阶段二同口径
#   bootstrap_macro_f1                —— 多项分布版的 Bootstrap，1000 次 < 0.1 秒
import baseline_temporal as BT  # noqa: E402
# pilot 的 ResourceProbe（后台线程采样 RSS）与时间切分实现直接复用：
# 内存探测的口径必须与 pilot 一致，否则两张表的"峰值 MB"没法对比。
import model_pilot as MP  # noqa: E402
from prototype import _majority_class  # noqa: E402
from report import print_table  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover - requirements.txt 已声明 psutil
    psutil = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - 装不上时 LightGBM 标记 SKIPPED
    lgb = None

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = "data/train.parquet"
TEST_PATH = "data/test.parquet"
OUTPUT_JSON = "data/model_comparison.json"

SEED = 42

# 阶段二的时间划分边界（决策日志 #11）。训练侧与测试侧的时间不交叉靠这里守。
TRAIN_CUTOFF = pd.Timestamp("2023-12-31 23:59:59")
TEST_START = pd.Timestamp("2024-01-01 00:00:00")
# train 内部再切一刀：sub-train ≤2022-12-31，validation = 2023 全年（与 pilot 同口径）。
SUB_TRAIN_END = pd.Timestamp("2022-12-31 23:59:59")
VAL_START = pd.Timestamp("2023-01-01 00:00:00")
VAL_END = pd.Timestamp("2023-12-31 23:59:59")

# 类别不平衡：所有支持 class_weight 的模型统一 'balanced'（与 pilot 一致）。
CLASS_WEIGHT = "balanced"

# 网格。每个网格的规模控制在 2~4 点：调参只是"选一个合理配置"，不是刷分。
LR_CS = (0.1, 1.0, 10.0)
LGBM_LEAVES = (31, 63)
LGBM_LRS = (0.05, 0.1)
LGBM_MAX_ROUNDS = 2000
LGBM_EARLY_STOP = 50
# early stopping 用 logloss：每轮算 macro F1 的代价不可接受（见模块 docstring 妥协 1）。
LGBM_ES_METRIC = "multi_logloss"
NB_ALPHAS = (0.1, 1.0)

# 逻辑回归的迭代上限。pilot 的 500 轮是在 30 万行上标定的；全量 316 万行的
# 目标函数尺度不同，500 轮可能不够，这里放到 1000 并实测记录 n_iter_/是否收敛。
LR_MAX_ITER = 1000

# Bootstrap：与阶段二同一实现、同一次数、同一种子 —— 三张表的 CI 才能并排看。
N_BOOTSTRAP = BT.N_BOOTSTRAP          # 1000
BOOTSTRAP_SEED = BT.BOOTSTRAP_SEED    # 42

MEMORY_BUDGET_GB = 4.0

# 测试集行数（阶段二已确认，见 docs/decision_log.md #11）。
N_TEST_ROWS_REFERENCE = 11_160_958

# 预测分块行数：11M 行 × 5 非零元一次性 one-hot 要 460 MB，分块后单块 < 50 MB。
PREDICT_CHUNK_ROWS = 1_000_000

# 阶段二在同一个测试集上的结果，作为引用基线（不重跑）。
# 多数类与 P×I 查表与本脚本的四个模型共用同一份 test.parquet、同一套评估函数、
# 同一个 Bootstrap 种子，因此可以直接并排比较。
PHASE2_REFERENCE = {
    "majority": {
        "name": "多数类",
        "macro_f1": 0.249632,
        "ci_lo": 0.249556,
        "ci_hi": 0.249708,
        "source": "data/baseline_temporal_stats.json",
    },
    "lookup_pi": {
        "name": "P×I 查表",
        "macro_f1": 0.336056,
        "ci_lo": 0.335245,
        "ci_hi": 0.336882,
        "source": "data/baseline_temporal_stats.json",
    },
}

# 结果记录的必备字段。tests/test_model_full.py 用这份清单校验 JSON 完整性，
# 新增字段时必须同步这里，否则测试失败——这是有意设置的契约。
REQUIRED_RESULT_FIELDS = (
    "key", "name", "family", "status",
    "macro_f1", "ci_lo", "ci_hi", "ci_width",
    "f1_explanation", "f1_non_monetary", "f1_monetary", "accuracy",
    "per_class", "confusion_matrix", "predicted_share",
    "train_seconds", "predict_seconds", "peak_memory_mb", "memory_delta_mb",
    "fit_rows", "hyperparameters", "notes",
    "delta_vs_majority", "delta_vs_lookup_pic",
)

# 调参轨迹的必备字段（每个网格点一条）。
REQUIRED_TUNING_FIELDS = (
    "point", "params", "macro_f1", "f1_explanation", "f1_non_monetary",
    "f1_monetary", "accuracy", "fit_seconds", "predict_seconds",
    "peak_memory_mb", "memory_delta_mb",
)

F1_KEYS = ("f1_explanation", "f1_non_monetary", "f1_monetary")

# 可解释性说明（与 pilot 同一套族级判断，报告里两处引用要一致）。
INTERPRETABILITY = {
    "查表": "完全透明：可逐条核对 (Product, Issue, Company) → 多数类，人能直接读懂规则",
    "线性": "系数可读：每个 one-hot 列的权重方向与量级可解释，可按特征组聚合",
    "提升集成": "单条预测不可读，需 SHAP/PDP 事后归因；能做特征重要性排序",
    "概率": "特征条件概率可读，但独立性假设强，组合效应表达不出来",
}

_PEAK_RSS_MB = 0.0


# --------------------------------------------------------------------------- #
# 0. 小工具：内存、类顺序、分块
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
    """采样一次 RSS 并更新全局峰值（粗粒度监控用）。"""
    global _PEAK_RSS_MB
    mb = _rss_mb()
    if mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, mb)
    return mb


def _absorb_peak(probe) -> None:
    """把 ResourceProbe 的峰值并入全局峰值。

    ResourceProbe 内部只记录自己那段块的峰值；模型真正的内存尖峰发生在 fit 中途，
    主流程的粗粒度采样采不到，只有探测线程看得到，所以全局峰值必须靠这里汇总。
    """
    global _PEAK_RSS_MB
    if probe is not None and probe.peak_mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, probe.peak_mb)


def check_class_order(model) -> np.ndarray:
    """断言模型的 ``classes_`` 就是 0..k-1，并返回它。

    为什么需要这道检查：本脚本**一律用整数编码**（0/1/2）拟合，正是为了绕开
    sklearn 的一个陷阱——喂字符串标签时 ``LabelEncoder`` 按**字典序**排序，
    得到的是 ``[explanation, monetary, non-monetary]``，与 ``TARGET_CLASSES``
    的顺序（explanation / non-monetary / monetary）不一致。此时若直接把
    ``predict_proba`` 的第 i 列当成第 i 类，non-monetary 与 monetary 会被整体
    互换，macro F1 会以"看起来还算合理"的方式错掉（两者的 support 都很小）。

    用整数拟合 + 这道断言，把"列序错位"变成不可能发生的错误：一旦哪天有人把
    字符串标签传进来，这里当场抛错而不是静默出错。
    """
    classes = np.asarray(getattr(model, "classes_", []))
    expected = np.arange(len(TARGET_CLASSES))
    if classes.shape != expected.shape or not np.array_equal(classes, expected):
        raise ValueError(
            f"模型 classes_ = {classes.tolist()}，期望 {expected.tolist()}；"
            f"请用整数编码的标签拟合（见 check_class_order 的说明）"
        )
    return classes


def encode_labels_fast(series: pd.Series, classes: list[str] | None = None) -> np.ndarray:
    """把目标列编码成 int8 类别码，走 category dtype 的整数通道，不生成字符串。

    11,160,958 行的目标列若 ``astype(str)`` 会造出 1100 万个 Python 字符串
    （约 700 MB）；parquet 里这一列本来就是 category，直接拿 ``cat.codes`` 再过
    一张"文件内类别 → TARGET_CLASSES 下标"的映射表，只花 11 MB。

    非 category 输入退回 ``baseline_temporal._encode_labels``，行为与阶段二一致。
    """
    classes = list(classes or TARGET_CLASSES)
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = list(series.cat.categories)
        table = np.array(
            [classes.index(c) if c in classes else -1 for c in cats], dtype=np.int8
        )
        codes = series.cat.codes.to_numpy()
        out = np.where(codes >= 0, table[np.maximum(codes, 0)], np.int8(-1)).astype(np.int8)
        if (out < 0).any():
            unknown = [c for c, v in zip(cats, table) if v < 0]
            raise ValueError(f"目标列出现未知类别 {unknown}，合法类别为 {classes}")
        return out
    return BT._encode_labels(series, classes)


def metrics_from_codes(
    y_true_codes: np.ndarray,
    y_pred_codes: np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """从整数类别码算全套指标（含 Bootstrap CI）。

    混淆矩阵用 ``bincount(y_true * k + y_pred)`` 得到，与
    ``confusion_matrix(labels=TARGET_CLASSES)`` 完全等价（码序即类别序），
    但在 1116 万行上只遍历一次、不生成字符串，是阶段二 evaluate_efficient
    那条"只算一次"的思路在整数码上的延续。

    每类的 precision/recall/F1、macro F1 全部由 ``baseline_temporal`` 的
    ``_per_class_metrics`` / ``macro_f1_from_cm`` 推出——**不另写一套公式**，
    否则和阶段二的基线数字就没法并排比较了。
    """
    n_classes = len(TARGET_CLASSES)
    y_true_codes = np.asarray(y_true_codes, dtype=np.int64)
    y_pred_codes = np.asarray(y_pred_codes, dtype=np.int64)
    if y_true_codes.shape != y_pred_codes.shape:
        raise ValueError(f"y_true/y_pred 长度不一致：{y_true_codes.shape} vs {y_pred_codes.shape}")

    pair = y_true_codes * n_classes + y_pred_codes
    cm = np.bincount(pair, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    total = int(cm.sum())

    per_class = BT._per_class_metrics(cm, n_classes)
    macro_f1 = BT.macro_f1_from_cm(cm, n_classes)

    out = {
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(float(cm.diagonal().sum()) / total, 6) if total else None,
        "confusion_matrix": cm.astype(int).tolist(),
        "n_rows": total,
        "per_class": {},
        "predicted_share": {},
    }
    for i, cls in enumerate(TARGET_CLASSES):
        precision, recall, f1, support = per_class[i]
        out["per_class"][cls] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": int(support),
        }
        out[F1_KEYS[i]] = round(f1, 6)
    pred_counts = np.bincount(y_pred_codes, minlength=n_classes)
    for i, cls in enumerate(TARGET_CLASSES):
        out["predicted_share"][cls] = round(float(pred_counts[i]) / total, 6) if total else None

    if n_boot and n_boot > 0:
        boot = BT.bootstrap_macro_f1(
            y_true_codes.astype(np.int8), y_pred_codes.astype(np.int8),
            n_boot=n_boot, seed=seed, n_classes=n_classes,
        )
        boot_f1s, lo, hi = boot
        out.update({
            "ci_lo": round(lo, 6),
            "ci_hi": round(hi, 6),
            "ci_width": round(hi - lo, 6),
            "bootstrap": {
                "n_boot": int(n_boot),
                "seed": int(seed),
                "mean": round(float(boot_f1s.mean()), 6),
                "std": round(float(boot_f1s.std()), 6),
                "ci_percentiles": [BT.CI_LOW_PCT, BT.CI_HIGH_PCT],
            },
        })
    else:
        out.update({"ci_lo": None, "ci_hi": None, "ci_width": None, "bootstrap": None})
    return out


def predict_codes_one_hot(
    model, encoder: OneHotEncoder, frame: pd.DataFrame, *,
    chunk_rows: int = PREDICT_CHUNK_ROWS,
) -> np.ndarray:
    """对 one-hot 模型分块预测，返回 int8 类别码。

    为什么必须分块：测试集 1116 万行 × 5 非零元 = 5580 万非零元，一次性
    ``transform`` 出来的稀疏矩阵是 460 MB，加上 ``predict_proba`` 的 1116 万 × 3
    float64（268 MB）会把 4 GB 预算吃掉一大块。按 100 万行切，单块稀疏矩阵
    < 50 MB，峰值内存与测试集行数解耦。
    """
    n = len(frame)
    preds = np.empty(n, dtype=np.int8)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        X = encoder.transform(frame[FEATURES].iloc[start:stop])
        proba = model.predict_proba(X)
        preds[start:stop] = np.asarray(proba, dtype=np.float64).argmax(axis=1).astype(np.int8)
        del X, proba
        if start == 0:
            check_class_order(model)  # 列序 = 类别码序，argmax 的结果才是类别码
    gc.collect()
    _touch_peak()
    return preds


def predict_codes_lightgbm(
    booster, code_encoder: "CategoryCodeEncoder", frame: pd.DataFrame, *,
    n_rounds: int, chunk_rows: int = PREDICT_CHUNK_ROWS,
) -> tuple[np.ndarray, dict]:
    """对 LightGBM booster 分块预测，同时统计每个特征的"未见类别"行占比。

    返回 ``(类别码, unseen_stats)``。unseen_stats 是这份实验里"公司记忆"到底
    覆盖了多少行的直接证据：Company 列的未见比例越高，说明模型越依赖训练期见过
    的公司，跨公司泛化的结论就越要谨慎。

    ``n_rounds`` 显式传入而不是依赖 ``booster.best_iteration``：最终重拟合的
    booster 没有 validation，``best_iteration`` 是无效值（0/-1），交给
    ``predict`` 自己判断会退化成"用全部树"，而我们要的正是调参阶段定下的轮数。
    """
    n = len(frame)
    preds = np.empty(n, dtype=np.int8)
    n_unseen = np.zeros(len(FEATURES), dtype=np.int64)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        codes = code_encoder.transform(frame[FEATURES].iloc[start:stop])
        n_unseen += (codes < 0).sum(axis=0)
        proba = booster.predict(codes, num_iteration=n_rounds)
        preds[start:stop] = np.asarray(proba).argmax(axis=1).astype(np.int8)
        del codes, proba
    gc.collect()
    _touch_peak()
    unseen = {
        col: {
            "n_unseen_rows": int(n_unseen[i]),
            "unseen_rate": round(float(n_unseen[i]) / n, 6) if n else None,
        }
        for i, col in enumerate(FEATURES)
    }
    return preds, unseen


# --------------------------------------------------------------------------- #
# 1. 数据读取与协议门禁
# --------------------------------------------------------------------------- #

def load_parquet(path: Path, columns: list[str] | None, label: str) -> pd.DataFrame:
    """读 parquet 并打印行数/耗时/内存，作为"读了几次、什么时候读的"的痕迹。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 python src/split_temporal.py")
    t0 = time.time()
    df = pd.read_parquet(path, columns=columns)
    print(f"  读入 {label}：{path.name}，{len(df):,} 行 × {df.shape[1]} 列，"
          f"{time.time() - t0:.1f}s，内存 {_touch_peak():,.0f} MB")
    return df


def split_train_internal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """train 内部时间切分：sub-train ≤2022-12-31 / validation = 2023 全年（全量、不抽样）。

    直接复用 ``model_pilot.time_split``：边界断言（不交叉、两侧非空）在那边写死了，
    两套实现各自漂移是最容易出问题的地方——pilot 与正式对照的划分必须逐行相同，
    否则 pilot 的选型结论就不能迁移过来。
    """
    return MP.time_split(df)


def guard_test_window(test_df: pd.DataFrame, train_max: pd.Timestamp) -> dict:
    """测试侧时间边界检查：最早日期必须 ≥ 2024-01-01 且严格晚于训练侧最晚日期。

    最终评估阶段训练集已经释放（445 万行没必要为了一个日期常驻内存），所以这里
    只收"训练侧最晚日期"这一个标量，而不是重新拿整个 DataFrame。
    """
    if "Date received" not in test_df.columns:
        raise ValueError("guard_test_window 需要 Date received 列")
    test_min = test_df["Date received"].min()
    if pd.isna(test_min):
        raise ValueError("测试集为空")
    if test_min < TEST_START:
        raise ValueError(
            f"测试侧出现 {test_min:%Y-%m-%d} 的行（应 ≥ {TEST_START:%Y-%m-%d}）"
        )
    if test_min <= train_max:
        raise ValueError(
            f"训练侧最晚 {train_max:%Y-%m-%d} 不早于测试侧最早 {test_min:%Y-%m-%d}：时间交叉"
        )
    return {"test_date_min": test_min.strftime("%Y-%m-%d"),
            "test_date_max": test_df["Date received"].max().strftime("%Y-%m-%d"),
            "train_date_max": train_max.strftime("%Y-%m-%d"),
            "leakage_check": "PASS"}


def guard_final_fit(train_df: pd.DataFrame, test_df: pd.DataFrame | None = None) -> dict:
    """最终拟合前的协议硬门禁。

    检查三件事并返回可落盘的证据：
      1. 训练侧最晚日期 ≤ ``TRAIN_CUTOFF``（2023-12-31 23:59:59）；
      2. 若给了测试集，测试侧最早日期 ≥ ``TEST_START`` 且严格晚于训练侧最晚日期；
      3. 记录拟合行数 ``n_fit_rows``（供"最终模型只在 train 上拟合"的测试核对）。

    为什么要抛错而不是打印警告：一旦训练侧混进 2024 的消息，整个测试集评估就作废，
    而 macro F1 只会"稍微好看一点"，不会被眼睛发现。这里必须让流程停下来。
    """
    if "Date received" not in train_df.columns:
        raise ValueError("guard_final_fit 需要 Date received 列来判断时间边界")

    train_max = train_df["Date received"].max()
    train_min = train_df["Date received"].min()
    if pd.isna(train_max):
        raise ValueError("训练集为空，无法拟合")

    info = {
        "n_fit_rows": int(len(train_df)),
        "fit_date_min": train_min.strftime("%Y-%m-%d"),
        "fit_date_max": train_max.strftime("%Y-%m-%d"),
        "train_cutoff": TRAIN_CUTOFF.strftime("%Y-%m-%d"),
        "leakage_check": "PASS",
    }
    if train_max > TRAIN_CUTOFF:
        raise ValueError(
            f"训练侧出现 {train_max:%Y-%m-%d} 的行（cutoff {TRAIN_CUTOFF:%Y-%m-%d}）："
            f"最终模型必须只用 train 拟合，测试期数据不得进入训练"
        )

    if test_df is not None:
        info.update(guard_test_window(test_df, train_max))
    return info


# --------------------------------------------------------------------------- #
# 2. 编码
# --------------------------------------------------------------------------- #

def fit_one_hot(train_df: pd.DataFrame) -> OneHotEncoder:
    """在训练数据上拟合 one-hot 编码器（稀疏、float32、忽略未见类别）。

    只输出编码器不输出矩阵：调参阶段与最终阶段用的是不同的训练数据（316 万 vs 445
    万），两处各拟合一次，但都只在该阶段的训练侧拟合——这是"编码器绝不见测试集"
    的具体落点。``handle_unknown='ignore'`` 让测试集里没见过的公司编码成全 0 行，
    与"未知类别自成一类"相比信息量更低，但不会把未见公司伪装成已见公司。
    """
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    encoder.fit(train_df[FEATURES])
    n_features = sum(len(c) for c in encoder.categories_)
    print(f"  one-hot 编码器：{len(FEATURES)} 个特征 → {n_features:,} 列"
          f"（{' / '.join(f'{c}:{len(cats)}' for c, cats in zip(FEATURES, encoder.categories_))}）")
    return encoder


class CategoryCodeEncoder:
    """把 5 个类别特征映射成 int32 整数码；未见类别 → -1。

    为什么不用 pandas 的 category dtype 直接喂 LightGBM：pandas 的"第 0 号类别"
    取决于该 DataFrame 自己观测到的取值集合，训练集和测试集各算一份，同一个字符串
    在两个表里的码很可能不同——LightGBM 会把测试集的"EQUIFAX"当成别的公司，指标
    会以极隐蔽的方式崩掉。这里把类别表**冻结在训练侧**，测试集只做查表，
    未见取值统一给 -1（LightGBM 把负值当缺失值，走缺失分支）。
    """

    def __init__(self) -> None:
        self.categories_: dict[str, pd.Index] = {}

    def fit(self, df: pd.DataFrame) -> "CategoryCodeEncoder":
        for col in FEATURES:
            series = df[col]
            if isinstance(series.dtype, pd.CategoricalDtype):
                # category 列直接取已声明的类别，不做 astype(str)（445 万行会造
                # 出 445 万个 Python 字符串，约 350 MB 的瞬时峰值）
                self.categories_[col] = pd.Index(series.cat.categories)
            else:
                self.categories_[col] = pd.Index(np.unique(series.astype(str)))
        return self

    @property
    def n_categories(self) -> dict[str, int]:
        return {col: int(len(cats)) for col, cats in self.categories_.items()}

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """返回 ``len(df) × len(FEATURES)`` 的 int32 码矩阵；未见类别为 -1。"""
        out = np.empty((len(df), len(FEATURES)), dtype=np.int32)
        for j, col in enumerate(FEATURES):
            series = df[col]
            if isinstance(series.dtype, pd.CategoricalDtype):
                # set_categories 只重写码表，不复制数据；不在新类别里的取值变 NaN → -1
                codes = series.cat.set_categories(self.categories_[col]).cat.codes
            else:
                codes = pd.Categorical(series, categories=self.categories_[col]).codes
            out[:, j] = np.asarray(codes, dtype=np.int32)
        return out


def balanced_weights(y_codes: np.ndarray, n_classes: int = len(TARGET_CLASSES)) -> np.ndarray:
    """类别权重 n / (k × n_c)，即 sklearn 的 ``class_weight='balanced'``。

    LightGBM 的 ``train`` 接口没有 class_weight 参数，用 sample weight 表达同样的
    东西；写成显式公式是为了让"两个模型的加权口径一致"这件事可核对。
    """
    counts = np.bincount(np.asarray(y_codes, dtype=np.int64), minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"有类别在训练数据里没有样本：counts = {counts.tolist()}")
    per_class = len(y_codes) / (n_classes * counts)
    return per_class[np.asarray(y_codes, dtype=np.int64)].astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. 调参（只用 train 内部：sub-train 拟合，validation 选点）
# --------------------------------------------------------------------------- #

def select_best(grid: list[dict], *, metric: str = "macro_f1") -> dict:
    """从调参轨迹里选点：``metric`` 最高者；平局取网格中**先出现**的点。

    纯函数、无随机性、不看全局状态 ⇒ 同输入必然同输出（测试直接验这条）。
    平局取先后顺序而不是"随手取最后一个"，是为了让"网格写法的顺序"成为唯一
    的仲裁者——可复现比"更聪明的平局规则"重要。
    """
    if not grid:
        raise ValueError("调参轨迹为空，无法选点")
    best = grid[0]
    for rec in grid[1:]:
        if rec[metric] > best[metric]:
            best = rec
    return best


def build_lr_grid(cs=LR_CS) -> list[dict]:
    return [{"C": float(c)} for c in cs]


def build_lgbm_grid(leaves=LGBM_LEAVES, lrs=LGBM_LRS) -> list[dict]:
    """LightGBM 网格：num_leaves 外层、learning_rate 内层，顺序固定。"""
    return [{"num_leaves": int(nl), "learning_rate": float(lr)}
            for nl in leaves for lr in lrs]


def build_nb_grid(alphas=NB_ALPHAS) -> list[dict]:
    return [{"alpha": float(a)} for a in alphas]


def _tuning_record(point: dict, metrics: dict, fit_seconds: float, predict_seconds: float,
                   probe, extra: dict | None = None) -> dict:
    """组装一条调参轨迹（字段与 REQUIRED_TUNING_FIELDS 一致）。"""
    rec = {
        "point": point,
        "params": dict(point),
        "macro_f1": metrics["macro_f1"],
        "f1_explanation": metrics["f1_explanation"],
        "f1_non_monetary": metrics["f1_non_monetary"],
        "f1_monetary": metrics["f1_monetary"],
        "accuracy": metrics["accuracy"],
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "peak_memory_mb": round(probe.peak_mb, 1) if probe and probe.peak_mb else None,
        "memory_delta_mb": round(probe.delta_mb, 1) if probe and probe.delta_mb is not None else None,
    }
    if extra:
        rec.update(extra)
    return rec


def tune_logistic_regression(
    X_sub, y_sub_codes: np.ndarray, X_val, y_val_codes: np.ndarray, *,
    cs=LR_CS, seed: int = SEED, max_iter: int = LR_MAX_ITER,
) -> dict:
    """逻辑回归：C 三档，validation macro F1 选点。

    solver 沿用 pilot 的 ``lbfgs``：它是 sklearn 里原生做多项损失（softmax）的求解器，
    稀疏输入下每步只做 ``X @ w`` / ``X.T @ g``（O(nnz)），30 万行到 445 万行都跑得动；
    ``liblinear`` 只能 OvR，三个超平面彼此不竞争，pilot 里已实测吃亏。
    """
    grid: list[dict] = []
    for point in build_lr_grid(cs):
        model = LogisticRegression(
            solver="lbfgs", max_iter=max_iter, C=point["C"],
            class_weight=CLASS_WEIGHT, random_state=seed,
        )
        converged = True
        with MP.ResourceProbe() as probe:
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X_sub, y_sub_codes)
            fit_seconds = time.perf_counter() - t0
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

            t0 = time.perf_counter()
            pred = model.predict(X_val)
            predict_seconds = time.perf_counter() - t0
        _absorb_peak(probe)

        check_class_order(model)
        metrics = metrics_from_codes(y_val_codes, np.asarray(pred, dtype=np.int8), n_boot=0)
        n_iter = int(np.max(np.atleast_1d(model.n_iter_)))
        rec = _tuning_record(point, metrics, fit_seconds, predict_seconds, probe,
                             extra={"n_iter": n_iter, "converged": bool(converged),
                                    "max_iter": int(max_iter)})
        grid.append(rec)
        print(f"      C={point['C']:<5g} → macro F1 {metrics['macro_f1']:.4f}"
              f"（F1(mon) {metrics['f1_monetary']:.4f}，{fit_seconds:6.1f}s，"
              f"{n_iter} 轮{'，未收敛' if not converged else ''}）")
        del model, pred
        gc.collect()

    best = select_best(grid)
    return {
        "grid": grid,
        "best": best,
        "selected_params": dict(best["params"]),
        "selection_rule": "validation macro F1 最高；平局取网格先后顺序",
        "notes": f"{len(grid)} 个网格点，最优 C={best['params']['C']:g}"
                 f"（validation macro F1 {best['macro_f1']:.4f}）",
    }


def tune_naive_bayes(
    X_sub, y_sub_codes: np.ndarray, X_val, y_val_codes: np.ndarray, *,
    alphas=NB_ALPHAS, seed: int = SEED,
) -> dict:
    """MultinomialNB：alpha 两档。

    朴素贝叶斯没有 class_weight：先验直接由数据估计（explanation 约占 73%），
    稀有类先验被压缩。这是它与其余模型不完全对等的地方，也是它"零成本"的代价；
    但 one-hot 下的"类内特征频次"恰好能捕捉 rare 类的信号，pilot 里它是第一名，
    所以正式对照必须带上它。``seed`` 参数仅为签名一致（NB 本身无随机性）。
    """
    grid: list[dict] = []
    for point in build_nb_grid(alphas):
        model = MultinomialNB(alpha=point["alpha"])
        with MP.ResourceProbe() as probe:
            t0 = time.perf_counter()
            model.fit(X_sub, y_sub_codes)
            fit_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = model.predict(X_val)
            predict_seconds = time.perf_counter() - t0
        _absorb_peak(probe)

        check_class_order(model)
        metrics = metrics_from_codes(y_val_codes, np.asarray(pred, dtype=np.int8), n_boot=0)
        rec = _tuning_record(point, metrics, fit_seconds, predict_seconds, probe)
        grid.append(rec)
        print(f"      alpha={point['alpha']:<4g} → macro F1 {metrics['macro_f1']:.4f}"
              f"（F1(mon) {metrics['f1_monetary']:.4f}，{fit_seconds:5.1f}s）")
        del model, pred
        gc.collect()

    best = select_best(grid)
    return {
        "grid": grid,
        "best": best,
        "selected_params": dict(best["params"]),
        "selection_rule": "validation macro F1 最高；平局取网格先后顺序",
        "notes": f"{len(grid)} 个网格点，最优 alpha={best['params']['alpha']:g}"
                 f"（validation macro F1 {best['macro_f1']:.4f}）",
    }


def tune_lightgbm(
    X_sub_codes: np.ndarray, y_sub_codes: np.ndarray,
    X_val_codes: np.ndarray, y_val_codes: np.ndarray,
    *, grid: list[dict] | None = None, seed: int = SEED,
    max_rounds: int = LGBM_MAX_ROUNDS, early_stopping: int = LGBM_EARLY_STOP,
) -> dict:
    """LightGBM：num_leaves × learning_rate 四点，验证集 early stopping 定轮数。

    三个工程决定：
      1. **Dataset 只构建一次**，四个网格点共用。分箱与超参数无关（num_leaves 与
         learning_rate 都不影响 bin），重建四次纯属浪费——316 万行的 Dataset 构建
         就要几十秒。
      2. **5 个特征全部走原生类别通道**（``categorical_feature=[0..4]``）。Company
         有 6,767 个取值，pilot 里 HistGradientBoosting 因为 ``max_bins=255`` 只能把
         公司降级成序数数值，那正是它落后的原因；LightGBM 有专门的高基数类别分裂
         （按梯度统计排序切分），不需要这个妥协——这也是"非线性代表"选它的理由。
      3. **early stopping 看 multi_logloss，选点看 macro F1**（见模块 docstring
         妥协 1）。两者不一致，所以每个网格点都记录 ``best_iteration`` 与
         ``best_logloss``，让"轮数是按什么定的"可追溯。
    """
    if lgb is None:  # pragma: no cover
        raise RuntimeError("lightgbm 未安装，无法调参")

    grid = grid or build_lgbm_grid()
    dtrain = lgb.Dataset(
        X_sub_codes, label=np.asarray(y_sub_codes, dtype=np.int32),
        weight=balanced_weights(y_sub_codes),
        categorical_feature=list(range(len(FEATURES))), free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_val_codes, label=np.asarray(y_val_codes, dtype=np.int32), reference=dtrain,
        categorical_feature=list(range(len(FEATURES))), free_raw_data=False,
    )
    # 显式触发一次构建，把构建耗时排除在"单点训练秒数"之外，四个点才可比。
    t0 = time.perf_counter()
    dtrain.construct()
    dvalid.construct()
    print(f"      Dataset 已构建（sub-train {X_sub_codes.shape[0]:,} 行 × "
          f"{X_sub_codes.shape[1]} 个类别特征，{time.perf_counter() - t0:.1f}s），四个网格点共用")
    print("      说明：Company 的类别数远超 max_bin=255，LightGBM 对**类别**特征会忽略 "
          "max_bin（只对数值特征分箱），构建时会打一条 Warning——这是设计行为而不是降级，"
          "与 HGB「把 Company 变成序数数值」的妥协性质完全不同")

    grid_out: list[dict] = []
    for point in grid:
        params = {
            "objective": "multiclass",
            "num_class": len(TARGET_CLASSES),
            "metric": LGBM_ES_METRIC,
            "num_leaves": point["num_leaves"],
            "learning_rate": point["learning_rate"],
            "verbosity": -1,
            "num_threads": -1,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
        }
        with MP.ResourceProbe() as probe:
            t0 = time.perf_counter()
            booster = lgb.train(
                params, dtrain, num_boost_round=max_rounds,
                valid_sets=[dvalid], valid_names=["valid"],
                callbacks=[lgb.early_stopping(early_stopping, verbose=False),
                           lgb.log_evaluation(0)],
            )
            fit_seconds = time.perf_counter() - t0

            best_iter = int(booster.best_iteration or max_rounds)
            t0 = time.perf_counter()
            proba = booster.predict(X_val_codes, num_iteration=best_iter)
            predict_seconds = time.perf_counter() - t0
        _absorb_peak(probe)

        metrics = metrics_from_codes(
            y_val_codes, np.asarray(proba).argmax(axis=1).astype(np.int8), n_boot=0)
        rec = _tuning_record(point, metrics, fit_seconds, predict_seconds, probe, extra={
            "best_iteration": best_iter,
            "best_logloss": round(float(booster.best_score["valid"][LGBM_ES_METRIC]), 6),
            "max_rounds": int(max_rounds),
            "early_stopping_rounds": int(early_stopping),
            "early_stopping_metric": LGBM_ES_METRIC,
            "stopped_early": bool(best_iter < max_rounds),
        })
        grid_out.append(rec)
        print(f"      num_leaves={point['num_leaves']:<3d} lr={point['learning_rate']:<4g} "
              f"→ macro F1 {metrics['macro_f1']:.4f}（F1(mon) {metrics['f1_monetary']:.4f}，"
              f"best_iter {best_iter}，{fit_seconds:6.1f}s）")
        del booster, proba
        gc.collect()

    best = select_best(grid_out)
    return {
        "grid": grid_out,
        "best": best,
        "selected_params": dict(best["params"]),
        "selection_rule": "validation macro F1 最高；平局取网格先后顺序",
        "early_stopping_metric": LGBM_ES_METRIC,
        "notes": f"{len(grid_out)} 个网格点，最优 num_leaves={best['params']['num_leaves']}、"
                 f"learning_rate={best['params']['learning_rate']:g}"
                 f"（validation macro F1 {best['macro_f1']:.4f}，"
                 f"最佳迭代 {best['best_iteration']} 轮）",
    }


def print_tuning_trail(key: str, title: str, tuning: dict) -> None:
    """打印单个模型的调参轨迹（每行一个网格点，最优标 ★）。"""
    line = "=" * 104
    print(f"\n{line}")
    print(f"调参轨迹：{title}（selection = validation 2023 全年；"
          f"选点规则：{tuning['selection_rule']}）")
    print(line)
    best = tuning["best"]

    headers = ["网格点", "macroF1", "F1(exp)", "F1(non-mon)", "F1(mon)", "拟合(s)", "预测(s)", "备注"]
    rows = []
    for rec in tuning["grid"]:
        mark = "★" if rec is best else " "
        note = ""
        if "best_iteration" in rec:
            note = f"best_iter={rec['best_iteration']} logloss={rec['best_logloss']:.4f}"
        elif "n_iter" in rec:
            note = f"n_iter={rec['n_iter']}" + ("" if rec["converged"] else " 未收敛")
        rows.append([
            mark + str(rec["point"]),
            f"{rec['macro_f1']:.4f}",
            f"{rec['f1_explanation']:.4f}",
            f"{rec['f1_non_monetary']:.4f}",
            f"{rec['f1_monetary']:.4f}",
            f"{rec['fit_seconds']:.1f}",
            f"{rec['predict_seconds']:.1f}",
            note,
        ])
    print_table(headers, rows, "llrrrrrl")
    print(f"  选定：{tuning['selected_params']}（★ 行为最优）")
    if key == "lightgbm":
        print(f"  说明：early stopping 指标是 {LGBM_ES_METRIC}（每轮算 macro F1 不现实），"
              f"网格点之间与最终选点仍用 validation macro F1。")


# --------------------------------------------------------------------------- #
# 4. 最终拟合（全量 train，2023 年数据也进来）
# --------------------------------------------------------------------------- #

def _lookup_input(train_df: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    """给 ``BT.build_lookup`` 准备一份"键列与目标列已经是 object 字符串"的窄表。

    **这一步纯属内存适配，不改变任何语义**（用 ``tests/test_model_full.py`` 的
    等价性测试钉住）。原因是实测出来的：``build_lookup`` 内部第一行是
    ``train_df[keys].astype(str)``，在 445 万行的 **category** 列上，pandas 这一步的
    瞬时 RSS 会冲到 4,060 MB（delta 3,858 MB），跑完又回落到 1,353 MB——它先把每列
    转成 object 数组、再逐元素 ``str()``，中间态是"整表 object 副本 + 新字符串对象"
    的叠加，正是全流程唯一突破 4 GB 预算的地方。

    而 ``category → object`` 本身只复制类别值的指针（4.45M × 8 B ≈ 36 MB/列，
    不像 ``astype(str)`` 那样新建 445 万个字符串），随后 ``astype(str)`` 在 object 列
    上退化成一次指针拷贝。先转这一步后，同一份查表（61,100 个组合、内容逐行相同）的
    峰值从 4,060 MB 降到 699 MB，耗时还从 11.3s 降到 3.7s。

    注意这里**没有**重写查表逻辑：多数类的判定、平局按类别名字母序打破，全部仍然
    只在 ``baseline_temporal.build_lookup`` 里实现一份。
    """
    cols = list(keys) + [TARGET]
    out = train_df[cols].copy()
    for col in cols:
        out[col] = out[col].astype(object)
    return out


def fit_final_lookup(train_df: pd.DataFrame) -> dict:
    """基线：在全量 train 上重建 P×I×C 查表。

    为什么要重建而不是复用阶段二的表：阶段二的表是在同一份 train.parquet 上建的，
    数字应当完全一致——重建一次正好当成"实现没漂移"的交叉验证；若对不上，说明
    查表逻辑被改过，必须当场查清。
    """
    keys = ("Product", "Issue", "Company")
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        lookup = BT.build_lookup(_lookup_input(train_df, keys), keys)
        build_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    peak = round(probe.peak_mb, 1) if probe.peak_mb else None
    print(f"  P×I×C 查表：{len(lookup):,} 个组合，建表 {build_seconds:.1f}s，"
          f"峰值 {peak:,.0f} MB（键列已预转 object，避开 category astype(str) 的 3.9 GB 尖峰）")
    return {"lookup": lookup, "build_seconds": build_seconds, "n_combos": int(len(lookup)),
            "probe": probe, "peak_mb": peak}


def fit_final_one_hot(train_df: pd.DataFrame, *, c_lr: float, alpha_nb: float,
                      seed: int = SEED, max_iter: int = LR_MAX_ITER) -> dict:
    """在**全量 train** 上重拟合 one-hot 编码器 + 逻辑回归 + 多项式 NB。

    逻辑回归与 NB 共用一份 one-hot 矩阵（2,230 万非零元，约 180 MB）：两者都是
    对同一份稀疏输入的线性模型，各建一份纯属浪费内存，而内存是本任务的硬约束。

    返回的 ``info`` 里带 ``n_fit_rows`` / ``fit_date_max``，测试用它核对"最终模型
    只在 train 上拟合"这条协议没有被破坏。
    """
    guard = guard_final_fit(train_df)  # 再守一次：任何调用方都绕不过时间边界
    y = encode_labels_fast(train_df[TARGET])

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        encoder = fit_one_hot(train_df)
        X = encoder.transform(train_df[FEATURES])
        encode_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        lr_model = LogisticRegression(
            solver="lbfgs", max_iter=max_iter, C=c_lr,
            class_weight=CLASS_WEIGHT, random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            lr_model.fit(X, y)
        lr_seconds = time.perf_counter() - t0
        lr_converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

        t0 = time.perf_counter()
        nb_model = MultinomialNB(alpha=alpha_nb)
        nb_model.fit(X, y)
        nb_seconds = time.perf_counter() - t0
    _absorb_peak(probe)

    check_class_order(lr_model)
    check_class_order(nb_model)
    info = {
        "guard": guard,
        "n_fit_rows": guard["n_fit_rows"],
        "n_features_one_hot": int(X.shape[1]),
        "nnz_millions": round(X.nnz / 1e6, 2),
        "encode_seconds": round(encode_seconds, 2),
        "lr_fit_seconds": round(lr_seconds, 2),
        "lr_n_iter": int(np.max(np.atleast_1d(lr_model.n_iter_))),
        "lr_converged": bool(lr_converged),
        "nb_fit_seconds": round(nb_seconds, 2),
        "peak_memory_mb": round(probe.peak_mb, 1) if probe.peak_mb else None,
        "memory_delta_mb": round(probe.delta_mb, 1) if probe.delta_mb is not None else None,
    }
    print(f"  逻辑回归：{X.shape[1]:,} 列稀疏（{X.nnz / 1e6:.1f}M 非零元），"
          f"{lr_seconds:.1f}s，{info['lr_n_iter']} 轮"
          f"{'（未收敛）' if not lr_converged else ''}")
    print(f"  多项式 NB：alpha={alpha_nb:g}，{nb_seconds:.1f}s")
    del X
    gc.collect()
    _touch_peak()
    return {"encoder": encoder, "lr": lr_model, "nb": nb_model, "info": info}


def fit_final_lightgbm(train_df: pd.DataFrame, *, params: dict, n_rounds: int,
                       seed: int = SEED) -> dict:
    """在**全量 train** 上重拟合 LightGBM，轮数固定为调参阶段 early stopping 的结果。

    协议要点（报告里必须写）：最终重拟合没有 validation 可用，因此不能 early
    stopping；轮数取调参阶段选定网格点的 ``best_iteration``。若这里仍用 2000 轮上限，
    最终模型会比调参时"训练得更久"，等于用一个没被验证过的配置去评估测试集。
    """
    if lgb is None:  # pragma: no cover
        raise RuntimeError("lightgbm 未安装")
    guard = guard_final_fit(train_df)
    y = encode_labels_fast(train_df[TARGET])
    code_encoder = CategoryCodeEncoder().fit(train_df)

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        X = code_encoder.transform(train_df[FEATURES])
        dtrain = lgb.Dataset(
            X, label=np.asarray(y, dtype=np.int32), weight=balanced_weights(y),
            categorical_feature=list(range(len(FEATURES))), free_raw_data=True,
        )
        lgb_params = {
            "objective": "multiclass",
            "num_class": len(TARGET_CLASSES),
            "metric": LGBM_ES_METRIC,
            "num_leaves": params["num_leaves"],
            "learning_rate": params["learning_rate"],
            "verbosity": -1,
            "num_threads": -1,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
        }
        booster = lgb.train(lgb_params, dtrain, num_boost_round=n_rounds)
        fit_seconds = time.perf_counter() - t0
    _absorb_peak(probe)

    info = {
        "guard": guard,
        "n_fit_rows": guard["n_fit_rows"],
        "n_rounds": int(n_rounds),
        "fit_seconds": round(fit_seconds, 2),
        "n_categories": code_encoder.n_categories,
        "peak_memory_mb": round(probe.peak_mb, 1) if probe.peak_mb else None,
        "memory_delta_mb": round(probe.delta_mb, 1) if probe.delta_mb is not None else None,
        "params": lgb_params,
    }
    print(f"  LightGBM：num_leaves={params['num_leaves']}、lr={params['learning_rate']:g}，"
          f"固定 {n_rounds} 轮（调参阶段 best_iteration），{fit_seconds:.1f}s")
    del X, dtrain
    gc.collect()
    _touch_peak()
    return {"booster": booster, "code_encoder": code_encoder, "info": info}


# --------------------------------------------------------------------------- #
# 5. 测试集最终评估（本任务唯一一次读 test.parquet）
# --------------------------------------------------------------------------- #

def _final_record(
    key: str, name: str, family: str, metrics: dict, *,
    train_seconds: float, predict_seconds: float, probe, fit_rows: int,
    hyperparameters: dict, notes: str, baselines: dict,
    extra: dict | None = None, status: str = "OK",
) -> dict:
    """组装一条最终结果记录（字段与 REQUIRED_RESULT_FIELDS 一致）。"""
    majority = baselines["majority"]["macro_f1"]
    pic = baselines.get("lookup_pic", {}).get("macro_f1")
    rec = {
        "key": key,
        "name": name,
        "family": family,
        "status": status,
        "macro_f1": metrics["macro_f1"] if metrics else None,
        "ci_lo": metrics["ci_lo"] if metrics else None,
        "ci_hi": metrics["ci_hi"] if metrics else None,
        "ci_width": metrics["ci_width"] if metrics else None,
        "f1_explanation": metrics["f1_explanation"] if metrics else None,
        "f1_non_monetary": metrics["f1_non_monetary"] if metrics else None,
        "f1_monetary": metrics["f1_monetary"] if metrics else None,
        "accuracy": metrics["accuracy"] if metrics else None,
        "per_class": metrics["per_class"] if metrics else None,
        "confusion_matrix": metrics["confusion_matrix"] if metrics else None,
        "predicted_share": metrics["predicted_share"] if metrics else None,
        "bootstrap": metrics.get("bootstrap") if metrics else None,
        "train_seconds": round(train_seconds, 3) if train_seconds is not None else None,
        "predict_seconds": round(predict_seconds, 3) if predict_seconds is not None else None,
        "peak_memory_mb": round(probe.peak_mb, 1) if probe and probe.peak_mb else None,
        "memory_delta_mb": round(probe.delta_mb, 1) if probe and probe.delta_mb is not None else None,
        "fit_rows": int(fit_rows),
        "hyperparameters": hyperparameters,
        "interpretability": INTERPRETABILITY[family],
        "notes": notes,
        "delta_vs_majority": round(metrics["macro_f1"] - majority, 6) if metrics else None,
        "delta_vs_lookup_pic": (
            round(metrics["macro_f1"] - pic, 6) if (metrics and pic is not None) else None
        ),
    }
    if extra:
        rec.update(extra)
    return rec


def evaluate_on_test(
    test_path: Path, *, lookup, lr_model, nb_model, encoder, booster, code_encoder,
    tune_lgbm: dict, baselines: dict, train_cost: dict, seed: int,
    train_max_date: pd.Timestamp,
    chunk_rows: int = PREDICT_CHUNK_ROWS, skip_lgbm: bool = False,
) -> tuple[list[dict], dict]:
    """在测试集上一次性评估四个模型。

    **本函数是全脚本唯一读 test.parquet 的地方**，且四个模型共用这一次读取——
    每个模型各读一遍既浪费内存（1116 万行 × 4 次），也没有任何额外信息。

    流程：读入 → 时间边界门禁 → 目标列编码（int8，11 MB）→ 逐个模型预测 →
    每个模型的预测码立即算指标与 CI → 释放预测数组。测试集特征列全程驻留（约
    60 MB 的 category 码），因为四个模型都要用。

    ``train_max_date``：训练侧最晚日期，由主流程在释放 train 之前带过来，用于
    与测试侧最早日期做交叉校验（而不是在这里重新读一遍训练集）。
    """
    line = "=" * 104
    print(f"\n{line}")
    print("最终评估：读取测试集（本任务唯一一次使用 test.parquet）")
    print(line)

    df = load_parquet(test_path, ["Date received", TARGET] + FEATURES, "测试集")
    n_test = len(df)
    if n_test != N_TEST_ROWS_REFERENCE:
        print(f"  注意：测试集 {n_test:,} 行，与阶段二记录的 {N_TEST_ROWS_REFERENCE:,} 不一致")

    guard = guard_test_window(df, train_max_date)
    print(f"  时间边界：训练侧最晚 {guard['train_date_max']} < 测试侧最早 "
          f"{guard['test_date_min']} → {guard['leakage_check']}")

    y_codes = encode_labels_fast(df[TARGET])
    dist = {cls: int((y_codes == i).sum()) for i, cls in enumerate(TARGET_CLASSES)}
    print("  测试集类别分布：" + "，".join(
        f"{cls} {n:,}（{n / n_test:.2%}）" for cls, n in dist.items()))
    del df[TARGET]
    gc.collect()
    _touch_peak()

    results: list[dict] = []

    # ---- 1. P×I×C 查表 ----
    print("\n  [1/4] P×I×C 查表")
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        pred_obj, stats = BT.apply_lookup(
            df[FEATURES], ("Product", "Issue", "Company"), lookup,
            baselines["_majority_label"],
        )
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    pred_codes = BT._encode_labels(pred_obj, list(TARGET_CLASSES))
    metrics = metrics_from_codes(y_codes, pred_codes, n_boot=N_BOOTSTRAP, seed=seed)
    notes = (f"组合键 Product × Issue × Company，{stats['n_combos']:,} 个组合；"
             f"测试集命中 {stats['hit_rate']:.2%}（回退 {stats['n_fallback']:,} 行）；"
             f"作为基线代表参与对照，全量重建后与阶段二同口径")
    results.append(_final_record(
        "lookup_pic", "P×I×C 查表", "查表", metrics,
        train_seconds=train_cost["lookup"]["build_seconds"],
        predict_seconds=predict_seconds, probe=probe,
        fit_rows=train_cost["lookup"]["fit_rows"],
        hyperparameters={"key_columns": list(("Product", "Issue", "Company")),
                         "n_combos": stats["n_combos"]},
        notes=notes, baselines=baselines,
        extra={"lookup_stats": stats},
    ))
    print(f"        → macro F1 {metrics['macro_f1']:.4f}"
          f" [{metrics['ci_lo']:.4f}, {metrics['ci_hi']:.4f}]（命中 {stats['hit_rate']:.2%}）")
    del pred_obj, pred_codes
    gc.collect()

    # ---- 2. 逻辑回归 ----
    print(f"\n  [2/4] 逻辑回归（C={lr_model.C:g}）")
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        pred_codes = predict_codes_one_hot(lr_model, encoder, df, chunk_rows=chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    metrics = metrics_from_codes(y_codes, pred_codes, n_boot=N_BOOTSTRAP, seed=seed)
    lr_info = train_cost["one_hot"]["info"]
    notes = (f"C={lr_model.C:g}、lbfgs、max_iter={LR_MAX_ITER}（实跑 {lr_info['lr_n_iter']} 轮"
             f"{'，未收敛' if not lr_info['lr_converged'] else '，已收敛'}）；"
             f"one-hot {lr_info['n_features_one_hot']:,} 列、{lr_info['nnz_millions']:.1f}M 非零元；"
             f"未见类别编码为全 0 行（handle_unknown='ignore'）")
    results.append(_final_record(
        "logistic_regression", f"逻辑回归(C={lr_model.C:g})", "线性", metrics,
        train_seconds=lr_info["lr_fit_seconds"], predict_seconds=predict_seconds, probe=probe,
        fit_rows=lr_info["n_fit_rows"],
        hyperparameters={"C": float(lr_model.C), "solver": "lbfgs",
                         "max_iter": LR_MAX_ITER, "class_weight": CLASS_WEIGHT,
                         "n_iter": lr_info["lr_n_iter"]},
        notes=notes, baselines=baselines,
    ))
    print(f"        → macro F1 {metrics['macro_f1']:.4f}"
          f" [{metrics['ci_lo']:.4f}, {metrics['ci_hi']:.4f}]")
    del pred_codes
    gc.collect()

    # ---- 3. LightGBM ----
    print(f"\n  [3/4] LightGBM（num_leaves={tune_lgbm['selected_params']['num_leaves']}、"
          f"lr={tune_lgbm['selected_params']['learning_rate']:g}）")
    if skip_lgbm or booster is None:
        results.append(_final_record(
            "lightgbm", "LightGBM", "提升集成", None,
            train_seconds=None, predict_seconds=None, probe=None, fit_rows=0,
            hyperparameters={}, notes="lightgbm 未安装或被跳过", baselines=baselines,
            status="SKIPPED",
        ))
        print("        → SKIPPED")
    else:
        with MP.ResourceProbe() as probe:
            t0 = time.perf_counter()
            pred_codes, unseen = predict_codes_lightgbm(
                booster, code_encoder, df,
                n_rounds=int(tune_lgbm["best"]["best_iteration"]), chunk_rows=chunk_rows)
            predict_seconds = time.perf_counter() - t0
        _absorb_peak(probe)
        metrics = metrics_from_codes(y_codes, pred_codes, n_boot=N_BOOTSTRAP, seed=seed)
        lgb_info = train_cost["lightgbm"]["info"]
        notes = (f"num_leaves={lgb_info['params']['num_leaves']}、"
                 f"learning_rate={lgb_info['params']['learning_rate']:g}、"
                 f"固定 {lgb_info['n_rounds']} 轮（调参阶段 early stopping 的 best_iteration，"
                 f"最终重拟合无 validation 可用）；5 个特征全走原生类别通道，"
                 f"未见类别编码为 -1（LightGBM 按缺失处理）；"
                 f"测试集 Company 未见比例 {unseen['Company']['unseen_rate']:.2%}")
        results.append(_final_record(
            "lightgbm", "LightGBM", "提升集成", metrics,
            train_seconds=lgb_info["fit_seconds"], predict_seconds=predict_seconds,
            probe=probe, fit_rows=lgb_info["n_fit_rows"],
            hyperparameters={"num_leaves": lgb_info["params"]["num_leaves"],
                             "learning_rate": lgb_info["params"]["learning_rate"],
                             "n_estimators": lgb_info["n_rounds"],
                             "categorical_features": list(FEATURES)},
            notes=notes, baselines=baselines,
            extra={"unseen_rate": unseen},
        ))
        print(f"        → macro F1 {metrics['macro_f1']:.4f}"
              f" [{metrics['ci_lo']:.4f}, {metrics['ci_hi']:.4f}]")
        del pred_codes
        gc.collect()

    # ---- 4. MultinomialNB ----
    print(f"\n  [4/4] MultinomialNB（alpha={nb_model.alpha:g}）")
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        pred_codes = predict_codes_one_hot(nb_model, encoder, df, chunk_rows=chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    metrics = metrics_from_codes(y_codes, pred_codes, n_boot=N_BOOTSTRAP, seed=seed)
    nb_info = train_cost["one_hot"]["info"]
    notes = (f"alpha={nb_model.alpha:g}、one-hot 输入；无 class_weight（先验由数据估计，"
             f"explanation 先验约 {dist[TARGET_CLASSES[0]] / n_test:.0%}），"
             f"是四个模型里唯一不做类别平衡的，成本近乎为零")
    results.append(_final_record(
        "naive_bayes", f"MultinomialNB(alpha={nb_model.alpha:g})", "概率", metrics,
        train_seconds=nb_info["nb_fit_seconds"], predict_seconds=predict_seconds, probe=probe,
        fit_rows=nb_info["n_fit_rows"],
        hyperparameters={"alpha": float(nb_model.alpha), "class_weight": None},
        notes=notes, baselines=baselines,
    ))
    print(f"        → macro F1 {metrics['macro_f1']:.4f}"
          f" [{metrics['ci_lo']:.4f}, {metrics['ci_hi']:.4f}]")
    del pred_codes, df, y_codes
    gc.collect()
    _touch_peak()

    return results, {"n_test": n_test, "class_distribution": dist,
                     "date_min": guard["test_date_min"], "guard": guard}


# --------------------------------------------------------------------------- #
# 6. 输出：比较表、资源表、决策日志建议
# --------------------------------------------------------------------------- #

def build_comparison_rows(results: list[dict], baselines: dict) -> list[list[str]]:
    """比较表的行：四个自测模型 + 两条引用基线（引用行标明来源）。"""
    rows: list[list[str]] = []
    for r in results:
        if r["status"] != "OK":
            rows.append([r["name"], "SKIPPED", "-", "-", "-", "-", "-", "-", "-"])
            continue
        rows.append([
            r["name"],
            "本任务",
            f"{r['macro_f1']:.4f}",
            f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]",
            f"{r['f1_explanation']:.4f}",
            f"{r['f1_non_monetary']:.4f}",
            f"{r['f1_monetary']:.4f}",
            f"{r['delta_vs_majority']:+.4f}",
            f"{r['delta_vs_lookup_pic']:+.4f}" if r["delta_vs_lookup_pic"] is not None else "-",
        ])
    for key in ("majority", "lookup_pi"):
        b = baselines[key]
        rows.append([
            b["name"],
            "引用阶段二",
            f"{b['macro_f1']:.4f}",
            f"[{b['ci_lo']:.4f}, {b['ci_hi']:.4f}]",
            "-", "-", "-",
            f"{b['macro_f1'] - baselines['majority']['macro_f1']:+.4f}",
            f"{b['macro_f1'] - baselines['lookup_pic']['macro_f1']:+.4f}"
            if baselines.get("lookup_pic") else "-",
        ])
    return rows


def print_comparison_table(results: list[dict], baselines: dict, n_test: int) -> None:
    line = "=" * 120
    print(f"\n{line}")
    print(f"T3.2 正式对照：测试集最终指标（test = {n_test:,} 行，2024-01-01 起，"
          f"Bootstrap 1000 次 / 种子 {BOOTSTRAP_SEED}）")
    print(line)
    headers = ["模型", "来源", "macroF1", "95% CI", "F1(exp)", "F1(non-mon)",
               "F1(mon)", "Δ多数类", "ΔP×I×C"]
    print_table(headers, build_comparison_rows(results, baselines),
                "llrrrrrrr")
    print("  说明：Δ 列均已换算到同一分母（多数类 / P×I×C 查表两条基线的数字都来自")
    print("        data/baseline_temporal_stats.json，同一测试集、同一评估函数、同一种子）。")
    print("        P×I×C 查表在本任务中全量重建，若与阶段二数字不同即说明查表实现漂移。")


def print_resource_summary(results: list[dict], peak_rss_mb: float | None,
                           elapsed_seconds: float) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print("资源汇总（测试集评估阶段，含各自的全量拟合耗时）")
    print(line)
    headers = ["模型", "拟合行数", "训练(s)", "预测(s)", "峰值RSS(MB)", "增量(MB)"]
    rows = []
    for r in results:
        if r["status"] != "OK":
            rows.append([r["name"], "-", "-", "-", "-", "-"])
            continue
        rows.append([
            r["name"],
            f"{r['fit_rows']:,}",
            f"{r['train_seconds']:.1f}" if r["train_seconds"] is not None else "-",
            f"{r['predict_seconds']:.1f}" if r["predict_seconds"] is not None else "-",
            f"{r['peak_memory_mb']:.0f}" if r["peak_memory_mb"] is not None else "-",
            f"{r['memory_delta_mb']:.0f}" if r["memory_delta_mb"] is not None else "-",
        ])
    print_table(headers, rows, "llrrrr")
    if peak_rss_mb:
        print(f"  进程内存峰值 {peak_rss_mb:,.0f} MB / 预算 {MEMORY_BUDGET_GB * 1024:.0f} MB"
              f" → {'达标' if peak_rss_mb < MEMORY_BUDGET_GB * 1024 else '超限'}")
    print(f"  总用时 {elapsed_seconds / 60:.1f} 分钟（目标 < 60 分钟）")
    print("  说明：峰值 RSS 与增量由 model_pilot.ResourceProbe 的后台线程按 50 ms 采样，")
    print("        与 T3.1 pilot 同一套实现，两张表可直接对比。")


def print_confusion_matrices(results: list[dict]) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print("混淆矩阵（行 = 真实，列 = 预测；顺序 Explanation / non-monetary / monetary）")
    print(line)
    for r in results:
        if r["status"] != "OK" or not r["confusion_matrix"]:
            continue
        print(f"\n  {r['name']}（macro F1 {r['macro_f1']:.4f}，"
              f"accuracy {r['accuracy']:.4f}）")
        cm = np.asarray(r["confusion_matrix"])
        header = "            " + "".join(f"{i:>12d}" for i in range(cm.shape[1]))
        print(header)
        for i in range(cm.shape[0]):
            print(f"    真实{i}  " + "".join(f"{v:>12,}" for v in cm[i]))


def build_decision_log_entries(results: list[dict], tuning: dict, baselines: dict,
                               data_info: dict, peak_rss_mb: float | None,
                               elapsed_seconds: float) -> dict:
    """生成决策日志 #22 / #23 的建议条目（供人工审阅后写入 docs/decision_log.md）。

    文本里的每个数字都来自本次运行（划分行数、网格点数、各模型 F1 与 CI、资源），
    这样"终端结论性文字被原样引用进决策日志"时不会出现对不上的数。
    """
    ok = {r["key"]: r for r in results if r["status"] == "OK"}
    best = max(ok.values(), key=lambda r: r["macro_f1"]) if ok else None
    majority = baselines["majority"]["macro_f1"]
    pic = baselines["lookup_pic"]["macro_f1"]

    lr = ok.get("logistic_regression")
    nb = ok.get("naive_bayes")
    lgbm = ok.get("lightgbm")
    lr_tune, nb_tune, lgbm_tune = (
        tuning["logistic_regression"], tuning["naive_bayes"], tuning["lightgbm"])

    n_points = len(lr_tune["grid"]) + len(nb_tune["grid"]) + len(lgbm_tune["grid"])
    grid_txt = (
        f"逻辑回归 C∈{list(LR_CS)}（{len(lr_tune['grid'])} 点）、"
        f"LightGBM num_leaves×learning_rate 共 {len(lgbm_tune['grid'])} 点"
        f"（{list(LGBM_LEAVES)} × {list(LGBM_LRS)}）、"
        f"MultinomialNB alpha∈{list(NB_ALPHAS)}（{len(nb_tune['grid'])} 点），"
        f"合计 {n_points} 次拟合，全部在 train 内部完成"
    )
    result_line = "；".join(
        f"{r['name']} {r['macro_f1']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]"
        for r in sorted(ok.values(), key=lambda x: -x["macro_f1"])
    )

    entry_22 = (
        "选 B（全量正式对照）。调参只在 train 内部做：sub-train ≤2022-12-31 共 "
        f"{data_info['n_sub_train']:,} 行、validation = 2023 全年 {data_info['n_validation']:,} 行，"
        f"全量不抽样；{grid_txt}；选点标准统一为 validation macro F1 最高"
        f"（平局取网格先后顺序）。选定配置在**全量 train（{data_info['n_full_train']:,} 行，含 2023）**"
        f"上重拟合一次，再对测试集（{data_info['n_test']:,} 行）做**唯一一次**评估。"
        f"结果：{result_line}；引用基线 多数类 {majority:.4f}、P×I 查表 "
        f"{baselines['lookup_pi']['macro_f1']:.4f}（来源 data/baseline_temporal_stats.json，"
        f"同一测试集、同一评估函数、同一 Bootstrap 种子）。"
    )
    if best is not None:
        entry_22 += (
            f"相对多数类基线，最强模型（{best['name']}）提升 "
            f"{best['macro_f1'] - majority:+.4f}；相对 P×I×C 查表提升 "
            f"{best['macro_f1'] - pic:+.4f}。"
        )
    entry_22 += "测试集只读一次，调参全程未触碰测试集（guard_final_fit 硬门禁 + pytest 覆盖）。"
    if peak_rss_mb:
        entry_22 += (f"全程峰值 RSS {peak_rss_mb:,.0f} MB（预算 4 GB），"
                     f"总用时 {elapsed_seconds / 60:.1f} 分钟。")
    if lr and nb:
        entry_22 += (
            f" 值得写进报告的一点：MultinomialNB（{nb['macro_f1']:.4f}）"
            f"{'高于' if nb['macro_f1'] > lr['macro_f1'] else '低于'}逻辑回归"
            f"（{lr['macro_f1']:.4f}），而它的全量拟合只需 {nb['train_seconds']:.1f}s，"
            f"是后者的 {nb['train_seconds'] / max(lr['train_seconds'], 1e-6):.3f} 倍——"
            f"one-hot 类别特征恰好落在朴素贝叶斯的舒适区，这个对照本身就是结论。"
        )

    entry_23 = ""
    if lgbm and lgbm_tune["grid"]:
        entry_23 = (
            "选 B（LightGBM 走原生类别通道 + early stopping 定轮数）。最终配置："
            f"num_leaves={lgbm_tune['selected_params']['num_leaves']}、"
            f"learning_rate={lgbm_tune['selected_params']['learning_rate']:g}、"
            f"num_boost_round={lgbm_tune['best']['best_iteration']}（由 validation "
            f"early stopping 在 {LGBM_ES_METRIC} 上选出）、class_weight='balanced' 以 "
            f"sample weight 表达（n/(k·n_c)，与 sklearn 同口径）、"
            f"5 个特征全部走 categorical_feature——Company 有 6,767 个取值，"
            f"LightGBM 的高基数类别分裂不需要 HGB 那种「降级成序数数值」的妥协，"
            f"这是它作为非线性代表的核心理由。"
            f"两处必须写清的取舍：① early stopping 的指标是 {LGBM_ES_METRIC} 而不是 "
            f"macro F1（每轮在 129 万行上做三分类预测不可行），而网格点之间与最终选点"
            f"仍一律用 macro F1，两个口径不一致已在结果 JSON 的 "
            f"early_stopping_metric 字段标注；② 最终重拟合没有 validation 可用，"
            f"轮数固定为 {lgbm_tune['best']['best_iteration']}，不再 early stopping——"
            f"若沿用 2000 轮上限，最终模型会比调参时训练得更久，等于用一个没被验证过"
            f"的配置去评估测试集。测试集未见类别编码为 -1 走缺失分支，"
            f"Company 未见比例 {lgbm['unseen_rate']['Company']['unseen_rate']:.2%}，"
            f"该列未见行数 {lgbm['unseen_rate']['Company']['n_unseen_rows']:,} 行——"
            f"这是「公司记忆」在测试集上的直接度量。"
        )
    return {
        "22": {"id": 22, "title": "T3.2 调参协议与正式对照结果", "text": entry_22},
        "23": {"id": 23, "title": "LightGBM 最终配置与两处协议取舍", "text": entry_23},
    }


def print_decision_log_entries(entries: dict) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print("决策日志建议条目（供人工审阅后写入 docs/decision_log.md）")
    print(line)
    for key in ("22", "23"):
        e = entries[key]
        print(f"\n#{e['id']} {e['title']}")
        print(f"  {e['text']}")
    print(line)


# --------------------------------------------------------------------------- #
# 7. 入口
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        description="阶段三正式对照：全量训练 + 测试集一次性评估（T3.2）"
    )
    parser.add_argument("--train", default=TRAIN_PATH, help=f"训练集 parquet（默认 {TRAIN_PATH}）")
    parser.add_argument("--test", default=TEST_PATH, help=f"测试集 parquet（默认 {TEST_PATH}）")
    parser.add_argument("--output", default=OUTPUT_JSON, help=f"结果 JSON（默认 {OUTPUT_JSON}）")
    parser.add_argument("--seed", type=int, default=SEED, help=f"随机种子（默认 {SEED}）")
    parser.add_argument("--chunk", type=int, default=PREDICT_CHUNK_ROWS,
                        help=f"测试集预测的分块行数（默认 {PREDICT_CHUNK_ROWS:,}）")
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path

    train_path, test_path, output_path = resolve(args.train), resolve(args.test), resolve(args.output)
    seed = args.seed

    line = "=" * 104
    print(line)
    print("阶段三正式对照：全量训练 + 测试集一次性最终评估（T3.2）")
    print(line)
    print(f"  训练集 : {train_path}")
    print(f"  测试集 : {test_path}（中途不读，只在最终评估阶段读一次）")
    print(f"  输出   : {output_path.name}")
    print(f"  划分   : train | sub-train ≤ {SUB_TRAIN_END:%Y-%m-%d} / validation "
          f"{VAL_START:%Y-%m-%d}~{VAL_END:%Y-%m-%d}（全量不抽样）")
    print(f"  环境   : Python {platform.python_version()} | pandas {pd.__version__} | "
          f"sklearn {__import__('sklearn').__version__} | "
          f"lightgbm {lgb.__version__ if lgb else 'NOT INSTALLED'} | "
          f"psutil {'OK' if psutil else 'MISSING'}")
    print(f"  种子   : {seed}（网格、模型、Bootstrap 全部固定）")
    t_all = time.time()

    # ------------------------------------------------------------------ #
    # 步骤 1：读训练集 + 内部时间切分
    # ------------------------------------------------------------------ #
    print("\n[1/8] 读取训练集并做内部时间切分")
    train_df = load_parquet(train_path, ["Date received", TARGET] + FEATURES, "训练集")
    n_full_train = len(train_df)
    sub_df, val_df = split_train_internal(train_df)
    print(f"  sub-train {len(sub_df):,} 行（≤ {SUB_TRAIN_END:%Y-%m-%d}）| "
          f"validation {len(val_df):,} 行（2023 全年）")

    y_sub = encode_labels_fast(sub_df[TARGET])
    y_val = encode_labels_fast(val_df[TARGET])
    dist_sub = {cls: int((y_sub == i).sum()) for i, cls in enumerate(TARGET_CLASSES)}
    dist_val = {cls: int((y_val == i).sum()) for i, cls in enumerate(TARGET_CLASSES)}
    print("  sub-train 类别分布：" + "，".join(
        f"{cls.split(' with ')[-1]} {n:,}（{n / len(y_sub):.2%}）" for cls, n in dist_sub.items()))

    # ------------------------------------------------------------------ #
    # 步骤 2：调参（只在 train 内部）
    # ------------------------------------------------------------------ #
    print("\n[2/8] 调参编码（编码器只在 sub-train 上拟合）")
    tun_encoder = fit_one_hot(sub_df)
    X_sub_oh = tun_encoder.transform(sub_df[FEATURES])
    X_val_oh = tun_encoder.transform(val_df[FEATURES])
    print(f"  sub-train one-hot：{X_sub_oh.shape[0]:,} × {X_sub_oh.shape[1]:,}，"
          f"{X_sub_oh.nnz / 1e6:.1f}M 非零元，{X_sub_oh.dtype}；"
          f"validation {X_val_oh.nnz / 1e6:.1f}M 非零元")
    _touch_peak()

    print(f"\n[3/8] 调参：逻辑回归（C ∈ {list(LR_CS)}）")
    tuning_lr = tune_logistic_regression(X_sub_oh, y_sub, X_val_oh, y_val,
                                         cs=LR_CS, seed=seed)

    print(f"\n[4/8] 调参：MultinomialNB（alpha ∈ {list(NB_ALPHAS)}）")
    tuning_nb = tune_naive_bayes(X_sub_oh, y_sub, X_val_oh, y_val, alphas=NB_ALPHAS, seed=seed)

    print(f"\n[5/8] 调参：LightGBM（num_leaves × learning_rate = "
          f"{len(LGBM_LEAVES) * len(LGBM_LRS)} 点）")
    tuning_lgbm: dict
    if lgb is None:  # pragma: no cover
        print("      lightgbm 未安装 → 跳过 LightGBM 的调参与最终拟合")
        tuning_lgbm = {"grid": [], "best": {"params": {"num_leaves": None,
                                                       "learning_rate": None},
                                            "best_iteration": None,
                                            "macro_f1": None},
                       "selected_params": {}, "selection_rule": "-", "notes": "SKIPPED"}
    else:
        cat_encoder_tuning = CategoryCodeEncoder().fit(sub_df)
        X_sub_codes = cat_encoder_tuning.transform(sub_df[FEATURES])
        X_val_codes = cat_encoder_tuning.transform(val_df[FEATURES])
        print("  类别编码（训练侧冻结）：" +
              "，".join(f"{k}:{v}" for k, v in cat_encoder_tuning.n_categories.items()))
        tuning_lgbm = tune_lightgbm(X_sub_codes, y_sub, X_val_codes, y_val,
                                    grid=build_lgbm_grid(), seed=seed)
        del X_sub_codes, X_val_codes, cat_encoder_tuning
        gc.collect()

    del X_sub_oh, X_val_oh, tun_encoder, sub_df, val_df
    gc.collect()
    _touch_peak()
    print(f"\n  调参结束，已释放调参矩阵（当前 RSS {_rss_mb():,.0f} MB，"
          f"全局峰值 {_PEAK_RSS_MB:,.0f} MB）")

    # ------------------------------------------------------------------ #
    # 步骤 3：最终拟合（全量 train）
    # ------------------------------------------------------------------ #
    print(f"\n[6/8] 最终拟合：全量 train（{n_full_train:,} 行，含 2023）")
    final_guard = guard_final_fit(train_df)
    print(f"  协议门禁：拟合 {final_guard['n_fit_rows']:,} 行，"
          f"日期 {final_guard['fit_date_min']} ~ {final_guard['fit_date_max']}"
          f"（cutoff {final_guard['train_cutoff']}）→ {final_guard['leakage_check']}")

    print("\n  [1/3] P×I×C 查表")
    lookup_fit = fit_final_lookup(train_df)
    train_cost = {"lookup": {"build_seconds": lookup_fit["build_seconds"],
                             "n_combos": lookup_fit["n_combos"],
                             "fit_rows": int(n_full_train),
                             "peak_mb": lookup_fit["peak_mb"],
                             "probe": lookup_fit["probe"]}}

    print("\n  [2/3] 逻辑回归 + MultinomialNB（共用一份全量 one-hot）")
    one_hot_fit = fit_final_one_hot(
        train_df,
        c_lr=tuning_lr["selected_params"]["C"],
        alpha_nb=tuning_nb["selected_params"]["alpha"],
        seed=seed,
    )
    train_cost["one_hot"] = {"info": one_hot_fit["info"]}

    if lgb is not None:
        print(f"\n  [3/3] LightGBM（固定 {tuning_lgbm['best']['best_iteration']} 轮）")
        lgbm_fit = fit_final_lightgbm(
            train_df, params=tuning_lgbm["selected_params"],
            n_rounds=int(tuning_lgbm["best"]["best_iteration"]), seed=seed,
        )
        train_cost["lightgbm"] = {"info": lgbm_fit["info"]}
    else:  # pragma: no cover
        lgbm_fit = None
        train_cost["lightgbm"] = {"info": {"n_fit_rows": 0, "n_rounds": 0,
                                           "fit_seconds": None, "params": {}}}

    # 引用基线：多数类与 P×I 查表不重跑，直接引用阶段二（同一测试集、同一口径）
    baselines = {k: dict(v) for k, v in PHASE2_REFERENCE.items()}
    baselines["_majority_label"] = _majority_class(train_df[TARGET])
    train_max_date = train_df["Date received"].max()
    print(f"\n  训练集多数类：{baselines['_majority_label']}（查表回退时使用）")
    del train_df
    gc.collect()
    _touch_peak()

    # ------------------------------------------------------------------ #
    # 步骤 4：测试集最终评估（唯一一次）
    # ------------------------------------------------------------------ #
    print("\n[7/8] 最终评估")
    results, test_info = evaluate_on_test(
        test_path,
        lookup=lookup_fit["lookup"],
        lr_model=one_hot_fit["lr"], nb_model=one_hot_fit["nb"],
        encoder=one_hot_fit["encoder"],
        booster=lgbm_fit["booster"] if lgbm_fit else None,
        code_encoder=lgbm_fit["code_encoder"] if lgbm_fit else None,
        tune_lgbm=tuning_lgbm, baselines=baselines, train_cost=train_cost,
        seed=seed, train_max_date=train_max_date,
        chunk_rows=args.chunk, skip_lgbm=lgbm_fit is None,
    )

    # 把 P×I×C 的结果补进 baselines，供比较表算 Δ 与决策日志引用
    pic_rec = next((r for r in results if r["key"] == "lookup_pic"), None)
    if pic_rec and pic_rec["status"] == "OK":
        baselines["lookup_pic"] = {
            "name": "P×I×C 查表", "macro_f1": pic_rec["macro_f1"],
            "ci_lo": pic_rec["ci_lo"], "ci_hi": pic_rec["ci_hi"],
            "source": "本任务全量重建（src/model_full.py）",
        }
    # Δ 列是按"引用基线"算的，补上 P×I×C 后重算一遍，保证同一分母
    for r in results:
        if r["status"] == "OK":
            r["delta_vs_lookup_pic"] = round(r["macro_f1"] - baselines["lookup_pic"]["macro_f1"], 6)
    baselines.pop("_majority_label", None)

    # ------------------------------------------------------------------ #
    # 步骤 5：输出
    # ------------------------------------------------------------------ #
    print("\n[8/8] 汇总输出")
    tuning_all = {"logistic_regression": tuning_lr, "naive_bayes": tuning_nb,
                  "lightgbm": tuning_lgbm}
    for key, title in (("logistic_regression", "逻辑回归"),
                       ("naive_bayes", "MultinomialNB"),
                       ("lightgbm", "LightGBM")):
        if tuning_all[key]["grid"]:
            print_tuning_trail(key, title, tuning_all[key])

    print_comparison_table(results, baselines, test_info["n_test"])
    print_resource_summary(results, _PEAK_RSS_MB or None, time.time() - t_all)
    print_confusion_matrices(results)

    elapsed = time.time() - t_all
    data_info = {
        "n_full_train": n_full_train,
        "n_sub_train": int(sum(dist_sub.values())),
        "n_validation": int(sum(dist_val.values())),
        "n_test": test_info["n_test"],
    }
    entries = build_decision_log_entries(
        results, tuning_all, baselines, data_info, _PEAK_RSS_MB or None, elapsed,
    )
    print_decision_log_entries(entries)

    generated_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    payload = {
        "meta": {
            "generated_at": generated_at,
            "script": "src/model_full.py",
            "task": "T3.2 阶段三正式对照：全量训练 + 测试集一次性最终评估",
            "train_path": str(train_path),
            "test_path": str(test_path),
            "test_used": True,
            "test_read_count": 1,
            "seed": seed,
            "protocol": {
                "tuning_split": {
                    "sub_train_end": SUB_TRAIN_END.strftime("%Y-%m-%d"),
                    "validation_start": VAL_START.strftime("%Y-%m-%d"),
                    "validation_end": VAL_END.strftime("%Y-%m-%d"),
                    "n_sub_train": int(sum(dist_sub.values())),
                    "n_validation": int(sum(dist_val.values())),
                    "sampling": "全量，不抽样（与 pilot 同口径但用全部行）",
                },
                "tuning_grids": {
                    "logistic_regression": {"C": list(LR_CS), "n_points": len(LR_CS)},
                    "lightgbm": {"num_leaves": list(LGBM_LEAVES),
                                 "learning_rate": list(LGBM_LRS),
                                 "n_estimators_max": LGBM_MAX_ROUNDS,
                                 "early_stopping_rounds": LGBM_EARLY_STOP,
                                 "early_stopping_metric": LGBM_ES_METRIC,
                                 "n_points": len(LGBM_LEAVES) * len(LGBM_LRS)},
                    "naive_bayes": {"alpha": list(NB_ALPHAS), "n_points": len(NB_ALPHAS)},
                },
                "selection_rule": "validation macro F1 最高；平局取网格先后顺序",
                "final_refit": "选定超参数在【全量 train（含 2023）】上重拟合一次，再评估测试集",
                "lightgbm_final_rounds": (
                    "n_estimators 固定为调参阶段 early stopping 选出的 best_iteration；"
                    "最终重拟合无 validation 可用，不再 early stopping"
                ),
                "class_weight": CLASS_WEIGHT,
                "unseen_category_handling": {
                    "one_hot": "handle_unknown='ignore' → 该特征全 0 行",
                    "lightgbm": "类别编码为 -1 → LightGBM 按缺失值处理（走缺失分支）",
                },
                "evaluation": {
                    "metric": "macro F1（+ 三类 P/R/F1、混淆矩阵、accuracy）",
                    "bootstrap": {"n_boot": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED,
                                  "ci_percentiles": [BT.CI_LOW_PCT, BT.CI_HIGH_PCT],
                                  "implementation": "baseline_temporal.bootstrap_macro_f1（多项分布）"},
                    "test_rows": N_TEST_ROWS_REFERENCE,
                    "predict_chunk_rows": int(args.chunk),
                },
                "test_discipline": (
                    "test.parquet 仅在最终评估阶段读取一次；调参全程只用 train 内部；"
                    "guard_final_fit 断言训练侧最晚日期 ≤ cutoff 且早于测试侧最早日期"
                ),
            },
            "features": list(FEATURES),
            "target": TARGET,
            "target_classes": list(TARGET_CLASSES),
            "environment": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "sklearn": __import__("sklearn").__version__,
                "lightgbm": lgb.__version__ if lgb else None,
                "psutil": psutil.__version__ if psutil else None,
            },
            "peak_rss_mb": round(_PEAK_RSS_MB, 1) if _PEAK_RSS_MB else None,
            "memory_budget_gb": MEMORY_BUDGET_GB,
            "memory_notes": {
                "lookup_build_peak_mb": train_cost["lookup"].get("peak_mb"),
                "note": (
                    "查表建表已把键列预转 object：直接对 445 万行 category 列调用 "
                    "build_lookup 时，内部 astype(str) 的瞬时 RSS 达 4,060 MB（delta 3,858 MB），"
                    "是全流程唯一突破 4 GB 预算的一步；预转后同一份查表的峰值为 699 MB，"
                    "组合数与内容完全一致（由 pytest 的等价性测试钉住）。"
                ),
                "peak_occurred_in": "最终评估阶段的 P×I×C 查表预测（apply_lookup 的 merge）",
            },
            "elapsed_seconds": round(elapsed, 2),
        },
        "data": {
            "n_full_train": int(n_full_train),
            "n_test": int(test_info["n_test"]),
            "test_date_min": test_info["date_min"],
            "class_distribution": {
                "sub_train": dist_sub,
                "validation": dist_val,
                "test": test_info["class_distribution"],
            },
            "final_fit_guard": final_guard,
        },
        "tuning": {
            "logistic_regression": tuning_lr,
            "naive_bayes": tuning_nb,
            "lightgbm": tuning_lgbm,
        },
        "results": results,
        "referenced_baselines": {
            "majority": PHASE2_REFERENCE["majority"],
            "lookup_pi": PHASE2_REFERENCE["lookup_pi"],
            "lookup_pic": baselines.get("lookup_pic"),
            "note": "多数类与 P×I 查表引用阶段二结果（同一 test.parquet、同一评估函数、"
                    "同一 Bootstrap 种子），不重跑；P×I×C 查表在本任务中全量重建。",
        },
        "decision_log_suggestions": entries,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    peak = _PEAK_RSS_MB or None
    print(f"\n结果已保存：{output_path}")
    if peak:
        print(f"进程内存峰值 {peak:,.0f} MB（预算 {MEMORY_BUDGET_GB:.0f} GB → "
              f"{'达标' if peak < MEMORY_BUDGET_GB * 1024 else '超限'}）")
    print(f"总用时 {elapsed:.1f}s（{elapsed / 60:.1f} 分钟，目标 < 60 分钟）")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
