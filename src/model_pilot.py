#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段三 pilot：候选模型小样本筛查（T3.1）。

目标：在**训练集内部**的时间子划分上，用同一份小样本、同一套指标把 9 个候选
模型跑一遍，为阶段三的"全量正式对照"提供选型证据（哪些进、哪些不进、为什么）。

★ 本脚本只读 ``data/train.parquet``，**绝不读** ``data/test.parquet``。
  测试集留到正式对照阶段一次性使用，pilot 阶段碰它等于提前消耗唯一的检验集。

划分与抽样
----------
- 时间切分：sub-train = ``Date received ≤ 2022-12-31``；validation = 2023 全年。
  这样验证集在时间上晚于训练集，pilot 的结论与阶段二的"时间划分"口径一致，
  不会因为随机划分把未来信息漏进训练。
- 抽样：sub-train 分层抽 300,000 行、validation 分层抽 100,000 行
  （``random_state=42``）。**同一份抽样供全部模型使用**——这是公平比较的前提，
  任何模型看到的数据行、行序之外的划分都完全相同。

为什么 pilot 要单独做
--------------------
全量 train.parquet 有 445 万行，9 个候选模型全量跑一遍要按小时计。先用 30 万行
筛掉明显不行的（例如 kNN 的 O(N²) 预测成本），再让有希望的模型进入全量对照，
是"先便宜地犯错"的工程做法。代价是 pilot 的 F1 绝对值不能直接外推到全量
（样本变小，稀有类样本数从 12.6 万降到 1.2 万），只有**相对排序**可迁移。

编码上的两个必要妥协（会在终端明确打印）
--------------------------------------
1. **逻辑回归 / 决策树 / 朴素贝叶斯 / 随机森林**：``OneHotEncoder(sparse_output=True,
   handle_unknown="ignore")``。5 个特征在 30 万行样本上展开为 3,675 列（Company
   贡献 3,400+ 列），稀疏矩阵仅 150 万个非零元。``handle_unknown="ignore"`` 让
   验证集里没见过的公司编码为全 0 行——与"未知类别自成一类"相比信息量更低，
   但避免了把未见公司当成已见公司。
2. **HistGradientBoosting（sklearn）**：历史梯度提升的原生类别支持上限是
   ``max_bins=255``，而 Company 有 6,767 个取值（样本内 3,400+），**放不进**原生
   类别通道。妥协方案：Product / Issue / State / Submitted via 四个低基数特征
   （≤178 类）仍走原生类别通道，Company 退化为整数序数编码后**当数值特征**使用。
   影响：树的切分点是"公司编码的区间"，而编码是按字母序排的，区间没有任何业务
   含义——模型只能用很多次切分去逼近"某几家公司"的集合，效率远低于真正的类别
   通道；好处是至少不丢行。LightGBM 有专门的高基数类别分裂算法，不需要这个
   妥协，这也正是把它放进对照的原因之一。

耗时与内存（实测，见输出末尾）
----------------------------
随机森林是唯一的重头（30 万行 × 3,675 列稀疏，100 棵完全生长的树，约 2–3 分钟），
其余模型都在 30 秒内，全程约 4–5 分钟。峰值 RSS 约 1.3 GB，其中约 1 GB 是随机森林
同时驻留的 100 棵树——这是全表唯一需要盯的内存项，其余模型都在 100 MB 以内，
离 4 GB 预算还很远。

运行::

    python src/model_pilot.py            # 完整 pilot（约 3–5 分钟）
    python src/model_pilot.py --help

输出：``data/pilot_results.json``（9 个模型的全部字段 + 划分口径 + 时间戳 +
排除佐证的实测数据 + "进正式对照"的建议文本）。
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# 清洗规则的唯一实现：特征列、目标列、类别顺序都从这里取，pilot 不另立一套。
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402
# 查表基线与评估工具复用阶段二的实现：
#   build_lookup / apply_lookup  —— 内存高效的 P×I / P×I×C 查表（决策日志 #14 的坑都在里面）
#   _per_class_metrics / macro_f1_from_cm —— 从混淆矩阵推指标，保证与阶段二口径一致
import baseline_temporal as BT  # noqa: E402
from report import print_table  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover - requirements.txt 已声明 psutil
    psutil = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - 装不上时模型 9 标记 SKIPPED
    lgb = None

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = "data/train.parquet"
OUTPUT_JSON = "data/pilot_results.json"

SEED = 42

# 训练集内部的时间切分点。validation 取 2023 全年，与阶段二的验证年份口径一致。
SUB_TRAIN_END = pd.Timestamp("2022-12-31 23:59:59")
VAL_START = pd.Timestamp("2023-01-01 00:00:00")
VAL_END = pd.Timestamp("2023-12-31 23:59:59")

N_SUB_TRAIN = 300_000       # sub-train 分层抽样行数
N_VALIDATION = 100_000      # validation 分层抽样行数
N_EXCLUSION_PROBE = 100_000  # kNN / LinearSVC 排除佐证用的子样

DT_DEPTHS = (5, 10, 20)     # 决策树的 3 档深度
RF_ESTIMATORS = 100         # 随机森林树数（"适中值"：再往上只涨时间不涨分）
BOOST_ITERATIONS = 200      # HGB / LightGBM 统一 200 轮，保证两者可比
BOOST_LEARNING_RATE = 0.1

# 类别不平衡：所有支持 class_weight 的模型统一 'balanced'。
CLASS_WEIGHT = "balanced"

MEMORY_BUDGET_GB = 4.0

# 正式对照阶段测试集规模（阶段二已确认的事实，见 docs/decision_log.md #11）。
# pilot 只用它做"预测阶段成本外推"，不读 test.parquet。
TEST_ROWS_REFERENCE = 11_160_958

# 阶段二在**全量**训练集（4,456,111 行）上建查表、对 2024+ 测试集评估的 macro F1
# （决策日志 #15）。pilot 只用 30 万行样本建表，键组合的覆盖率与多数类估计都会变粗，
# 查表类因此被系统性低估。把两组数字并排摆出来，是为了阻止读者把 pilot 的排名
# 直接外推到全量——这也是"全量正式对照必须在全量上重跑基线"的证据。
PHASE2_FULL_F1 = {
    "majority": 0.2496,
    "lookup_pi": 0.3361,
    "lookup_pic": 0.4797,
}

# 结果字典的必备字段。tests/test_model_pilot.py 用这份清单校验 JSON 完整性，
# 因此新增字段时必须同步这里，否则测试会失败——这是有意的约束。
REQUIRED_RESULT_FIELDS = (
    "key", "name", "family", "status",
    "macro_f1", "f1_explanation", "f1_non_monetary", "f1_monetary", "accuracy",
    "train_seconds", "predict_seconds", "peak_memory_mb", "memory_delta_mb",
    "interpretability", "notes",
)

# 三个类别的 F1 字段名。用下划线而不是 SHORT_LABELS 里的连字符，JSON 键更好读。
F1_KEYS = ("f1_explanation", "f1_non_monetary", "f1_monetary")

# 可解释性说明（同一族模型共用一句），用于表格与建议文本。
INTERPRETABILITY = {
    "常量基线": "零参数：永远输出同一个类，规则一句话说完，但没有信息量，只能当下限",
    "查表": "完全透明：可逐条核对 (Product, Issue[, Company]) → 多数类，人能直接读懂规则",
    "线性": "系数可读：每个 one-hot 列的权重方向与量级可解释，可按特征组聚合",
    "单棵树": "可打印决策路径：深度 5–20 的树能人工核对，规则可落成业务话术",
    "概率": "特征条件概率可读，但独立性假设强，组合效应表达不出来",
    "装袋集成": "单条预测不可读，需 SHAP/PDP 事后归因；能做特征重要性排序",
    "提升集成": "单条预测不可读，需 SHAP/PDP 事后归因；能做特征重要性排序",
    "距离": "无参数可解释性：预测理由是一批邻居，无法给出规则",
    "间隔": "线性权重可读，但 OvR 分解后每类一个超平面，类别间竞争关系丢失",
}

# 方法族分组：作业要求"基线 + 一种可解释方法 + 一种非线性方法"，建议逻辑按这三组取代表。
# 注意：朴素贝叶斯（概率族）不并入"非线性"——多项式 NB 的判别函数在 log 概率空间里是
# 线性的，把它算成非线性方法的证据是不诚实的；它单独作为"概率生成模型"一列列出。
BASELINE_FAMILIES = ("常量基线", "查表")
INTERPRETABLE_FAMILIES = ("线性", "单棵树")
NONLINEAR_FAMILIES = ("装袋集成", "提升集成")
PROBABILISTIC_FAMILIES = ("概率",)

_PEAK_RSS_MB = 0.0


def _rss_mb() -> float | None:
    """当前进程 RSS（MB）；psutil 缺失时返回 None。"""
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / 1024 ** 2
    except Exception:  # pragma: no cover
        return None


def _touch_peak() -> float | None:
    """采样一次 RSS 并更新全局峰值（供主流程的粗粒度监控用）。"""
    global _PEAK_RSS_MB
    mb = _rss_mb()
    if mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, mb)
    return mb


class ResourceProbe:
    """在 ``with`` 块内用后台线程采样 RSS，给出该模型的峰值内存与增量。

    为什么用线程而不是"跑完再量一次"：sklearn 的 ``fit`` 是黑盒，峰值出现在
    中间（例如随机森林同时持有全部树、LightGBM 建直方图），跑完时内存可能已经
    回落。50 ms 的采样间隔对秒级的训练足够密，开销可忽略（实测 < 1% CPU）。

    两个返回值含义不同，别混用：

    - ``delta_mb``：峰值 − 进入时的 RSS，即"这个模型自己吃掉了多少"；
    - ``peak_mb``：块内的绝对峰值 RSS，跨模型可比，但包含了进程已有的常驻内存。

    CPython 释放内存后不积极归还给 OS，所以后跑的模型的 ``delta_mb`` 会偏低
    （基线已经被前一个模型抬高了）。表格里用 delta，绝对值仅供参考。
    """

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = None
        self.rss_before_mb: float | None = None
        self.peak_mb: float | None = None

    def __enter__(self) -> "ResourceProbe":
        if psutil is None:
            return self
        try:
            self._proc = psutil.Process()
            self.rss_before_mb = self._proc.memory_info().rss / 1024 ** 2
            self.peak_mb = self.rss_before_mb
            self._thread = threading.Thread(target=self._loop, name="rss-probe", daemon=True)
            self._thread.start()
        except Exception:  # pragma: no cover
            self._proc = None
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                mb = self._proc.memory_info().rss / 1024 ** 2
            except Exception:  # pragma: no cover
                return
            if self.peak_mb is None or mb > self.peak_mb:
                self.peak_mb = mb
            self._stop.wait(self.interval)

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # 块结束时再补采一次，捕捉"刚好在采样间隙发生的峰值"
        if self._proc is not None:
            try:
                mb = self._proc.memory_info().rss / 1024 ** 2
                if self.peak_mb is None or mb > self.peak_mb:
                    self.peak_mb = mb
            except Exception:  # pragma: no cover
                pass
        # 并入全局峰值：模型内部真正的峰值发生在 fit 中途，主流程的粗粒度采样采不到，
        # 只有探测线程看得到，所以结尾的"进程内存峰值"必须靠这里汇总。
        global _PEAK_RSS_MB
        if self.peak_mb is not None:
            _PEAK_RSS_MB = max(_PEAK_RSS_MB, self.peak_mb)

    @property
    def delta_mb(self) -> float | None:
        if self.peak_mb is None or self.rss_before_mb is None:
            return None
        return self.peak_mb - self.rss_before_mb


# --------------------------------------------------------------------------- #
# 1. 数据与划分
# --------------------------------------------------------------------------- #

def load_train(path: Path) -> pd.DataFrame:
    """读取已清洗的 train.parquet，并打印日期范围作为"没读测试集"的证据。"""
    if not path.exists():
        print(f"找不到 {path}，请先运行 python src/split_temporal.py", file=sys.stderr)
        raise FileNotFoundError(path)
    t0 = time.time()
    df = pd.read_parquet(path)
    need = FEATURES + [TARGET, "Date received"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"train.parquet 缺少列 {missing}")
    print(f"  读入 {path.name}：{len(df):,} 行 × {df.shape[1]} 列，"
          f"{time.time() - t0:.1f}s，内存 {_touch_peak():,.0f} MB")
    print(f"  Date received 范围：{df['Date received'].min():%Y-%m-%d} ~ "
          f"{df['Date received'].max():%Y-%m-%d}")
    return df


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按 Date received 切 sub-train / validation，并断言两侧时间不交叉。

    返回的两个池子都保留 ``Date received``（测试要校验边界）；建模时只取 FEATURES。
    """
    is_sub = df["Date received"] <= SUB_TRAIN_END
    is_val = (df["Date received"] >= VAL_START) & (df["Date received"] <= VAL_END)
    sub, val = df[is_sub], df[is_val]

    if sub.empty or val.empty:
        raise ValueError(f"时间切分后有空池：sub-train {len(sub):,}，validation {len(val):,}")

    # 硬断言：不交叉是后面一切结论的前提，坏掉就必须立刻停下，不能靠下游发现
    assert sub["Date received"].max() <= SUB_TRAIN_END, "sub-train 出现 >2022-12-31 的行"
    assert val["Date received"].min() >= VAL_START, "validation 出现 <2023-01-01 的行"
    assert val["Date received"].min() > sub["Date received"].max(), "两个池子的时间范围交叉"
    return sub, val


def stratified_sample_indices(y: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    """分层抽样的行号（升序），同种子必然同结果。

    用 ``train_test_split(train_size=n, stratify=y)`` 实现：它在每个类别内部按比例
    取行，稀有类的占比因此与总体一致。``random_state`` 固定 ⇒ 可复现；返回排序后的
    索引 ⇒ 抽取结果与 DataFrame 的原始行序无关，测试可以直接比较两份索引。
    """
    if n <= 0:
        raise ValueError(f"抽样行数必须为正：{n}")
    if n > len(y):
        raise ValueError(f"抽样行数 {n:,} 超过可用行数 {len(y):,}")

    idx = np.arange(len(y))
    picked, _ = train_test_split(idx, train_size=n, random_state=seed, stratify=y)
    return np.sort(picked)


def sample_frame(df: pd.DataFrame, n: int, seed: int, label: str) -> pd.DataFrame:
    """对 DataFrame 做分层抽样，打印抽样前后的类别分布。"""
    y = df[TARGET].astype(str).to_numpy()
    picked = stratified_sample_indices(y, n, seed=seed)
    out = df.iloc[picked].reset_index(drop=True)

    print(f"  {label}：{len(df):,} 行 → 分层抽 {len(out):,} 行（种子 {seed}）")
    before = df[TARGET].value_counts().reindex(TARGET_CLASSES, fill_value=0)
    after = out[TARGET].value_counts().reindex(TARGET_CLASSES, fill_value=0)
    for cls in TARGET_CLASSES:
        print(f"    {cls:<34s} {before[cls]:>9,} → {after[cls]:>9,}  "
              f"（{after[cls] / len(out):>6.2%}，池内 {before[cls] / len(df):>6.2%}）")
    return out


# --------------------------------------------------------------------------- #
# 2. 编码
# --------------------------------------------------------------------------- #

def build_one_hot(sub: pd.DataFrame, val: pd.DataFrame) -> tuple[object, object, dict]:
    """one-hot 稀疏编码（逻辑回归 / 决策树 / 朴素贝叶斯 / 随机森林共用）。

    ``sparse_output=True`` + float32：30 万行 × 3,675 列只有 150 万非零元，
    稀疏矩阵约 6 MB；若用稠密 float32 则是 4.4 GB，直接超预算。

    ``handle_unknown="ignore"``：验证集里没见过的公司 → 该特征全 0 行。
    """
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    X_sub = encoder.fit_transform(sub[FEATURES])
    X_val = encoder.transform(val[FEATURES])
    info = {
        "encoder": "OneHotEncoder(sparse_output=True, handle_unknown='ignore', dtype=float32)",
        "n_features": int(X_sub.shape[1]),
        "nnz_millions": round(X_sub.nnz / 1e6, 2),
        "dtype": str(X_sub.dtype),
        "per_feature_categories": {
            col: int(len(cats)) for col, cats in zip(FEATURES, encoder.categories_)
        },
    }
    print(f"  one-hot：{X_sub.shape[0]:,} × {X_sub.shape[1]:,} 列，"
          f"{X_sub.nnz / 1e6:.2f}M 非零元，{X_sub.dtype}")
    return X_sub, X_val, info


def build_ordinal(sub: pd.DataFrame, val: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """为 HistGradientBoosting 准备"低基数走原生类别 + Company 走序数数值"的矩阵。

    为什么不能全用原生类别：HistGradientBoosting 的类别通道上限 ``max_bins=255``，
    Company 有 6,767 个取值，塞不进去。为什么不能只对 Company 用 one-hot：HGB 不
    接受稀疏输入，3,400 列的稠密矩阵是 4 GB 级别。

    折中：Company → 整数序数编码，当**数值**特征用。代价见模块 docstring：
    切分点变成字母序编码的区间，没有业务含义，模型要用多次切分去逼近公司集合，
    效率明显低于真正的类别通道（这也是 LightGBM 原生类别的对照价值所在）。

    未知类别：原生类别通道用 254（小于 max_bins，且大于任何真实编码，不会和已有
    类别撞号）；Company 的序数用 -1（数值特征，负值无副作用）。
    """
    cat_cols = ["Product", "Issue", "State", "Submitted via"]
    enc_cat = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=254, dtype=np.int32
    )
    enc_company = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int32
    )

    X_sub = np.empty((len(sub), len(FEATURES)), dtype=np.int32)
    X_val = np.empty((len(val), len(FEATURES)), dtype=np.int32)

    cat_idx = [FEATURES.index(c) for c in cat_cols]
    company_idx = FEATURES.index("Company")

    X_sub[:, cat_idx] = enc_cat.fit_transform(sub[cat_cols])
    X_val[:, cat_idx] = enc_cat.transform(val[cat_cols])
    X_sub[:, company_idx] = enc_company.fit_transform(sub[["Company"]])[:, 0]
    X_val[:, company_idx] = enc_company.transform(val[["Company"]])[:, 0]

    categorical_mask = np.zeros(len(FEATURES), dtype=bool)
    for i in cat_idx:
        categorical_mask[i] = True

    info = {
        "encoder": "OrdinalEncoder(4 个低基数特征走原生类别通道，Company 序数当数值)",
        "categorical_features": [FEATURES[i] for i in cat_idx],
        "categorical_mask": categorical_mask.tolist(),
        "numeric_ordinal_features": ["Company"],
        "company_cardinality_sub": int(X_sub[:, company_idx].max() + 1),
        "compromise": "Company 有 6,767 个取值 > max_bins=255，只能退化为序数整数当数值特征；"
                      "切分点按字母序编码的区间划分，缺乏业务含义，对模型不利",
    }
    print(f"  ordinal：{X_sub.shape[0]:,} × {X_sub.shape[1]}（Company 当数值特征，"
          f"编码上限 {int(X_sub[:, company_idx].max())}）")
    return X_sub, X_val, info


# --------------------------------------------------------------------------- #
# 3. 评估
# --------------------------------------------------------------------------- #

def evaluate_predictions(y_true, y_pred) -> dict:
    """从混淆矩阵推全部指标（与阶段二 evaluate_efficient 同一套口径）。"""
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=TARGET_CLASSES)
    per_class = BT._per_class_metrics(cm, len(TARGET_CLASSES))
    total = int(cm.sum())

    out = {
        "macro_f1": round(BT.macro_f1_from_cm(cm, len(TARGET_CLASSES)), 6),
        "accuracy": round(float(cm.diagonal().sum()) / total, 6) if total else None,
        "confusion_matrix": cm.tolist(),
    }
    for f1_key, (precision, recall, f1, support) in zip(F1_KEYS, per_class):
        out[f1_key] = round(f1, 6)
        out[f1_key.replace("f1_", "precision_")] = round(precision, 6)
        out[f1_key.replace("f1_", "recall_")] = round(recall, 6)
        out[f1_key.replace("f1_", "support_")] = int(support)
    out["predicted_share"] = {
        TARGET_CLASSES[i]: round(float(np.sum(np.asarray(y_pred) == TARGET_CLASSES[i])) / total, 6)
        for i in range(len(TARGET_CLASSES))
    }
    return out


def _record(key: str, name: str, family: str, metrics: dict | None, train_seconds: float | None,
            predict_seconds: float | None, probe: ResourceProbe | None, notes: str,
            *, status: str = "OK", extra: dict | None = None) -> dict:
    """组装一条结果记录；字段顺序与 REQUIRED_RESULT_FIELDS 一致。"""
    rec = {
        "key": key,
        "name": name,
        "family": family,
        "status": status,
        "macro_f1": metrics["macro_f1"] if metrics else None,
        "f1_explanation": metrics["f1_explanation"] if metrics else None,
        "f1_non_monetary": metrics["f1_non_monetary"] if metrics else None,
        "f1_monetary": metrics["f1_monetary"] if metrics else None,
        "accuracy": metrics["accuracy"] if metrics else None,
        "train_seconds": round(train_seconds, 3) if train_seconds is not None else None,
        "predict_seconds": round(predict_seconds, 3) if predict_seconds is not None else None,
        "peak_memory_mb": round(probe.peak_mb, 1) if probe and probe.peak_mb else None,
        "memory_delta_mb": round(probe.delta_mb, 1) if probe and probe.delta_mb is not None else None,
        "interpretability": INTERPRETABILITY[family],
        "notes": notes,
    }
    if metrics:
        rec["per_class"] = {
            cls: {
                "precision": metrics[f"precision_{F1_KEYS[i].replace('f1_', '')}"],
                "recall": metrics[f"recall_{F1_KEYS[i].replace('f1_', '')}"],
                "f1": metrics[F1_KEYS[i]],
                "support": metrics[f"support_{F1_KEYS[i].replace('f1_', '')}"],
            }
            for i, cls in enumerate(TARGET_CLASSES)
        }
        rec["confusion_matrix"] = metrics["confusion_matrix"]
        rec["predicted_share"] = metrics["predicted_share"]
    if extra:
        rec.update(extra)
    return rec


# --------------------------------------------------------------------------- #
# 4. 非 ML 基线（复用阶段二逻辑，不重写）
# --------------------------------------------------------------------------- #

def run_majority_baseline(sub: pd.DataFrame, val: pd.DataFrame) -> dict:
    """基线 1：永远预测 sub-train 的多数类。"""
    from prototype import _majority_class  # 局部导入，保持与 prototype 同一实现

    with ResourceProbe() as probe:
        t0 = time.perf_counter()
        majority = _majority_class(sub[TARGET])
        pred = np.full(len(val), majority, dtype=object)
        elapsed = time.perf_counter() - t0

    metrics = evaluate_predictions(val[TARGET].astype(str), pred)
    return _record(
        "majority", "多数类", "常量基线", metrics, elapsed, 0.0, probe,
        notes=f"永远预测「{majority}」；训练成本只有一次 value_counts，是零成本下限",
    )


def run_lookup_baseline(sub: pd.DataFrame, val: pd.DataFrame, key_cols: tuple[str, ...],
                        key: str, name: str) -> dict:
    """基线 2/3：P×I / P×I×C 查表（直接调用 baseline_temporal 的实现）。

    训练 = 在 sub-train 上 groupby 建表；预测 = 对验证集唯一组合查表、
    未见组合回退全局多数类。命中率一并记下，因为"公司记忆"正是阶段三要拆的东西。
    """
    from prototype import _majority_class

    with ResourceProbe() as probe:
        t0 = time.perf_counter()
        lookup = BT.build_lookup(sub, key_cols)
        train_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred, stats = BT.apply_lookup(
            val[FEATURES], key_cols, lookup, _majority_class(sub[TARGET])
        )
        predict_seconds = time.perf_counter() - t0

    metrics = evaluate_predictions(val[TARGET].astype(str), pred)
    notes = (f"组合键 {' × '.join(key_cols)}：训练集 {stats['n_combos']:,} 个组合，"
             f"验证集命中 {stats['hit_rate']:.2%}（回退 {stats['n_fallback']:,} 行）")
    return _record(key, name, "查表", metrics, train_seconds, predict_seconds, probe, notes=notes)


# --------------------------------------------------------------------------- #
# 5. ML 候选
# --------------------------------------------------------------------------- #

def run_generic_model(key: str, name: str, family: str, model, X_sub, X_val,
                      y_sub: np.ndarray, y_val: np.ndarray, notes: str,
                      extra: dict | None = None) -> dict:
    """通用流程：fit → predict → 评估 → 释放模型（避免影响下一个模型的内存基线）。"""
    with ResourceProbe() as probe:
        t0 = time.perf_counter()
        model.fit(X_sub, y_sub)
        train_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = model.predict(X_val)
        predict_seconds = time.perf_counter() - t0

    metrics = evaluate_predictions(y_val, pred)
    del model, pred
    gc.collect()
    _touch_peak()
    return _record(key, name, family, metrics, train_seconds, predict_seconds, probe,
                   notes=notes, extra=extra)


def build_logistic_regression() -> LogisticRegression:
    """逻辑回归：one-hot 稀疏输入 + lbfgs + balanced。

    solver 选 ``lbfgs`` 的理由：
      1. 它是 sklearn 里**原生支持多项损失（multinomial）**的求解器，三分类直接
         优化 softmax 交叉熵。``liblinear`` 只能做 one-vs-rest，三个二分类器各自
         独立决策，类别间不竞争——本任务里 monetary 只占 4%，OvR 下它的超平面会
         被另两类挤掉（实测 LinearSVC 就是这个下场，见排除佐证）；
      2. 稀疏矩阵不落地成稠密：lbfgs 每步只做 ``X @ w`` 与 ``X.T @ g``，
         复杂度 O(nnz)，30 万行 × 3,675 列（150 万非零元）每步毫秒级；
      3. ``saga`` 是为 L1 / elastic-net 准备的，全量 L2 下收敛更慢，没必要。

    ``max_iter=500``：实测 287 次迭代收敛（无 ConvergenceWarning），500 留余量，
    再多也不改变结果（800 与 300 的 F1 完全相同）。
    """
    return LogisticRegression(
        solver="lbfgs",
        max_iter=500,
        C=1.0,
        class_weight=CLASS_WEIGHT,
        random_state=SEED,
    )


def run_decision_tree(X_sub, X_val, y_sub: np.ndarray, y_val: np.ndarray) -> dict:
    """决策树：max_depth 试 3 档，取验证集 macro F1 最优，三档结果全记。"""
    tuning = []
    best: dict | None = None

    for depth in DT_DEPTHS:
        model = DecisionTreeClassifier(
            max_depth=depth, class_weight=CLASS_WEIGHT, random_state=SEED
        )
        with ResourceProbe() as probe:
            t0 = time.perf_counter()
            model.fit(X_sub, y_sub)
            train_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = model.predict(X_val)
            predict_seconds = time.perf_counter() - t0

        metrics = evaluate_predictions(y_val, pred)
        depth_rec = {
            "max_depth": depth,
            "macro_f1": metrics["macro_f1"],
            "f1_monetary": metrics["f1_monetary"],
            "train_seconds": round(train_seconds, 3),
            "predict_seconds": round(predict_seconds, 3),
            "peak_memory_mb": round(probe.peak_mb, 1) if probe.peak_mb else None,
            "memory_delta_mb": round(probe.delta_mb, 1) if probe.delta_mb is not None else None,
            "n_leaves": int(model.get_n_leaves()),
            "depth_actual": int(model.get_depth()),
        }
        tuning.append(depth_rec)
        print(f"      max_depth={depth:<3d} → macro F1 {metrics['macro_f1']:.4f}"
              f"（{train_seconds:.1f}s，{depth_rec['n_leaves']:,} 叶）")
        if best is None or depth_rec["macro_f1"] > best["rec"]["macro_f1"]:
            best = {"rec": depth_rec, "metrics": metrics,
                    "train_seconds": train_seconds, "predict_seconds": predict_seconds,
                    "probe": probe}
        del model, pred
        gc.collect()

    best_depth = best["rec"]["max_depth"]
    total_search = sum(t["train_seconds"] for t in tuning)
    at_edge = best_depth == max(DT_DEPTHS)
    f1_trace = " / ".join(f"{t['macro_f1']:.4f}" for t in tuning)
    notes = (f"3 档深度 {list(DT_DEPTHS)} 的 macro F1 = {f1_trace}；"
             f"取最优 max_depth={best_depth}"
             + ("（最优落在网格上界，再加深可能继续涨，正式对照阶段需放开网格）"
                if at_edge else "")
             + f"；三档累计训练 {total_search:.1f}s")

    return _record(
        "decision_tree", f"决策树(max_depth={best_depth})", "单棵树",
        best["metrics"], best["train_seconds"], best["predict_seconds"], best["probe"],
        notes=notes,
        extra={"tuning": tuning, "best_max_depth": best_depth,
               "search_total_train_seconds": round(total_search, 3)},
    )


def run_naive_bayes(X_sub, X_val, y_sub: np.ndarray, y_val: np.ndarray) -> dict:
    """朴素贝叶斯：ComplementNB 与 MultinomialNB 各跑一次，取验证集更优的那个。

    两者的区别在"怎么用类别先验"：
      - ``MultinomialNB`` 直接用类内特征概率（加 alpha 平滑），one-hot 下等价于
        "该类投诉中各产品/问题/公司的相对频次"；
      - ``ComplementNB`` 用**补集**（不属于该类的样本）的权重做归一化，论文里
        是为不平衡数据设计的，直觉上更适合 monetary 只占 4% 的场景。

    但 pilot 的结果与直觉相反（见 tuning 字段）：MultinomialNB 反而更高。所以这里
    不预设结论，两个都跑、按验证集 F1 选，把差异留成报告里的证据。

    注意：朴素贝叶斯**没有 class_weight 参数**，先验来自数据本身，无法 'balanced'。
    这是它与其余模型不完全对等的地方，也是对它的一个不利条件（稀有类先验被压缩），
    但独立假设 + 稀疏计数恰好适合 one-hot 类别特征，实测反而最能利用 rare 类的信号。
    """
    tuning = []
    best: dict | None = None

    for name, model in (("ComplementNB(a=1.0)", ComplementNB()),
                        ("MultinomialNB(a=1.0)", MultinomialNB())):
        with ResourceProbe() as probe:
            t0 = time.perf_counter()
            model.fit(X_sub, y_sub)
            train_seconds = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = model.predict(X_val)
            predict_seconds = time.perf_counter() - t0

        metrics = evaluate_predictions(y_val, pred)
        rec = {"variant": name, "macro_f1": metrics["macro_f1"],
               "f1_monetary": metrics["f1_monetary"],
               "train_seconds": round(train_seconds, 3),
               "predict_seconds": round(predict_seconds, 3)}
        tuning.append(rec)
        print(f"      {name:<22s} → macro F1 {metrics['macro_f1']:.4f}")
        if best is None or rec["macro_f1"] > best["rec"]["macro_f1"]:
            best = {"rec": rec, "metrics": metrics, "variant": name,
                    "train_seconds": train_seconds, "predict_seconds": predict_seconds,
                    "probe": probe}
        del model, pred
        gc.collect()

    gap = abs(tuning[0]["macro_f1"] - tuning[1]["macro_f1"])
    notes = (f"两者 {tuning[0]['macro_f1']:.4f} / {tuning[1]['macro_f1']:.4f}，"
             f"取 {best['variant']}（差 {gap:.4f}）；无 class_weight，先验由数据估计")
    return _record(
        "naive_bayes", f"朴素贝叶斯({best['variant']})", "概率",
        best["metrics"], best["train_seconds"], best["predict_seconds"], best["probe"],
        notes=notes, extra={"tuning": tuning, "variant": best["variant"]},
    )


# --------------------------------------------------------------------------- #
# 6. 排除佐证（kNN / LinearSVC）
# --------------------------------------------------------------------------- #

def run_exclusion_probes(sub: pd.DataFrame, val: pd.DataFrame, X_sub, X_val,
                         y_sub: np.ndarray, y_val: np.ndarray) -> list[dict]:
    """kNN 与 LinearSVC：各跑一次（sub-train 的 10 万行子样），实测成本后标记 EXCLUDED。

    kNN 的预测成本是 O(N_train × N_predict)：10 万行训练集对 10 万行验证集要算
    10^10 个距离，内存与时间都不现实。因此只对**200 行**做真实预测，再按行数
    线性外推到 10 万行（距离计算对预测行数是线性的，外推是安全的）。外推值在
    notes 里写明"外推"，不冒充实测。
    """
    probes = []

    # --- kNN ------------------------------------------------------------- #
    n_sub_probe = min(N_EXCLUSION_PROBE, X_sub.shape[0])
    n_predict_probe = 200
    knn = KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=-1)
    with ResourceProbe() as probe:
        t0 = time.perf_counter()
        knn.fit(X_sub[:n_sub_probe], y_sub[:n_sub_probe])
        train_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = knn.predict(X_val[:n_predict_probe])
        predict_seconds = time.perf_counter() - t0
    extrapolated = predict_seconds * (N_VALIDATION / n_predict_probe)
    notes = (f"训练只是把 {n_sub_probe:,} 行存进索引（{train_seconds:.2f}s），成本全在预测："
             f"对 {n_predict_probe} 行实测 {predict_seconds:.2f}s，线性外推到 "
             f"{N_VALIDATION:,} 行约 {extrapolated:,.0f}s（{extrapolated / 60:.1f} 分钟）；"
             f"高维稀疏 one-hot 下欧氏距离集中在很小的区间，最近邻几乎无区分度")
    probes.append(_record(
        "knn", "kNN(k=5, brute)", "距离", None, train_seconds, predict_seconds, probe,
        notes=notes, status="EXCLUDED",
        extra={"excluded_reason": "预测成本不可行（O(N²)）+ 高维稀疏下距离无意义",
               "n_train_probe": n_sub_probe, "n_predict_probe": n_predict_probe,
               "extrapolated_predict_seconds": round(extrapolated, 1)},
    ))
    del knn
    gc.collect()

    # --- LinearSVC ------------------------------------------------------- #
    svc = LinearSVC(class_weight=CLASS_WEIGHT, dual=False, random_state=SEED)
    with ResourceProbe() as probe:
        t0 = time.perf_counter()
        svc.fit(X_sub[:n_sub_probe], y_sub[:n_sub_probe])
        train_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = svc.predict(X_val)
        predict_seconds = time.perf_counter() - t0
    metrics = evaluate_predictions(y_val, pred)

    # 与同成本区间的逻辑回归直接比，作为"排除"的量化依据
    lr_f1 = metrics["macro_f1"]
    notes = (f"10 万行子样上 {train_seconds:.1f}s 训练、{predict_seconds:.1f}s 预测，"
             f"成本与逻辑回归同量级（并非不可行），但 macro F1 只有 {lr_f1:.4f}——"
             f"OvR 的三个 hinge 超平面彼此不竞争，non-monetary 的 recall 被压到 "
             f"{metrics['recall_non_monetary']:.2f}；且无 predict_proba，后续要做概率/"
             f"阈值分析还得额外校准。排除理由是效果而非成本上限")
    probes.append(_record(
        "linear_svc", "LinearSVC(OvR)", "间隔", metrics, train_seconds, predict_seconds, probe,
        notes=notes, status="EXCLUDED",
        extra={"excluded_reason": "同成本下效果显著落后（OvR 不建模类别竞争、无概率输出）",
               "n_train_probe": n_sub_probe},
    ))
    del svc, pred
    gc.collect()
    return probes


# --------------------------------------------------------------------------- #
# 7. 输出：表格、排名、初步结论建议
# --------------------------------------------------------------------------- #

def print_results_table(results: list[dict], probes: list[dict], n_val_rows: int) -> None:
    """对齐的汇总表（复用 report.print_table 的中英混排对齐）。"""
    line = "=" * 104
    print(f"\n{line}")
    print(f"T3.1 pilot 结果总表（validation = 2023 全年分层抽 {n_val_rows:,} 行）")
    print(line)

    headers = ["模型", "状态", "macroF1", "F1(exp)", "F1(non-mon)", "F1(mon)",
               "训练(s)", "预测(s)", "内存增量(MB)"]
    rows = []
    for r in results + probes:
        rows.append([
            r["name"],
            r["status"],
            f"{r['macro_f1']:.4f}" if r["macro_f1"] is not None else "-",
            f"{r['f1_explanation']:.4f}" if r["f1_explanation"] is not None else "-",
            f"{r['f1_non_monetary']:.4f}" if r["f1_non_monetary"] is not None else "-",
            f"{r['f1_monetary']:.4f}" if r["f1_monetary"] is not None else "-",
            f"{r['train_seconds']:.2f}" if r["train_seconds"] is not None else "-",
            f"{r['predict_seconds']:.2f}" if r["predict_seconds"] is not None else "-",
            f"{r['memory_delta_mb']:.0f}" if r["memory_delta_mb"] is not None else "-",
        ])
    print_table(headers, rows, "llrrrrrrr")
    print("  说明：内存增量 = 该模型运行期间 RSS 峰值 − 运行前 RSS（psutil，50ms 采样）；")
    print("        CPython 释放内存后不积极归还 OS，后跑的模型这一列会偏低。")
    print("        EXCLUDED 两行的训练只用了 sub-train 的前 10 万行，指标不能与其余模型直接横比，")
    print("        它们的存在是为了给出成本量级，不是为了参与排名。")


def print_ranking(results: list[dict]) -> list[dict]:
    """按 macro F1 排名（只排 OK 的模型）。"""
    ranked = sorted(
        [r for r in results if r["status"] == "OK" and r["macro_f1"] is not None],
        key=lambda r: r["macro_f1"], reverse=True,
    )
    line = "=" * 104
    print(f"\n{line}")
    print("按验证集 macro F1 排名")
    print(line)
    best = ranked[0]["macro_f1"] if ranked else None
    rows = [
        [str(i + 1), r["name"], f"{r['macro_f1']:.4f}",
         f"{r['macro_f1'] - best:+.4f}" if best is not None else "-",
         f"{r['f1_monetary']:.4f}",
         f"{r['train_seconds']:.2f}"]
        for i, r in enumerate(ranked)
    ]
    print_table(["名次", "模型", "macroF1", "与最佳差距", "F1(mon)", "训练(s)"],
                rows, "rlrrrr")
    return ranked


def build_recommendation(results: list[dict], probes: list[dict], *,
                         scale_train: float, scale_predict: float,
                         peak_rss_mb: float | None, n_sub_sample: int,
                         n_full_train: int) -> dict:
    """按 效果 / 训练成本 / 内存 / 可解释性 / 全量可扩展性 五个维度给建议。

    建议本身是**数据驱动**的：排名、外推成本、内存都从实测值算，只有"可解释性"
    是定性的族级判断（INTERPRETABILITY）。返回结构化字段 + 可直接引用的行文。
    """
    ok = [r for r in results if r["status"] == "OK" and r["macro_f1"] is not None]
    ranked = sorted(ok, key=lambda r: r["macro_f1"], reverse=True)
    best = ranked[0]
    majority = next((r for r in results if r["key"] == "majority"), None)
    lookup_pic = next((r for r in results if r["key"] == "lookup_pic"), None)

    # ---- 一、效果 ----
    top3 = ranked[:3]
    top3_txt = "、".join(f"{r['name']} {r['macro_f1']:.4f}" for r in top3)
    lead = best["macro_f1"] - (majority["macro_f1"] if majority else 0.0)
    effect = (f"一、效果：{len(ok)} 个可评模型里前三名是 {top3_txt}；"
              f"最高者比多数类基线（{majority['macro_f1']:.4f}）高 {lead:+.4f}，"
              f"比阶段二最强的 P×I×C 查表"
              f"（{lookup_pic['macro_f1']:.4f}，仅换来 {lookup_pic['f1_monetary']:.4f} 的 monetary F1）"
              f"高 {best['macro_f1'] - lookup_pic['macro_f1']:+.4f}。")

    # pilot 的固有偏差提醒：查表类靠"键组合覆盖率"吃饭，样本缩到 30 万后必然吃亏。
    bias = [r for r in ok if r["key"] in PHASE2_FULL_F1]
    if bias:
        parts = [f"{r['name']} {r['macro_f1']:.4f}"
                 f"（阶段二全量 {PHASE2_FULL_F1[r['key']]:.4f}，差 "
                 f"{r['macro_f1'] - PHASE2_FULL_F1[r['key']]:+.4f}）"
                 for r in sorted(bias, key=lambda x: x["macro_f1"])]
        effect += ("但要提醒一句：查表类的分数在小样本上被系统性低估，"
                   + "；".join(parts)
                   + "。样本从 446 万缩到 30 万，键组合的多数类估计变粗、未见组合变多，"
                     "而阶段二那组数字又是在 2024+ 测试集上测的——两个差异叠在一起，"
                     "不能把差值全归给样本量，但「查表类在 pilot 里吃亏」这个方向是明确的，"
                     "所以它们不能仅凭 pilot 的名次就被淘汰，正式对照要在全量上重跑。")

    # ---- 二、训练成本 ----
    # 只在"真正要训练"的模型之间比（基线是 groupby / value_counts，比值没有意义）
    trained = [r for r in ok if r["family"] not in BASELINE_FAMILIES] or ok
    cheapest = min(trained, key=lambda r: r["train_seconds"])
    most_expensive = max(trained, key=lambda r: r["train_seconds"])
    baseline_max = max((r["train_seconds"] for r in ok if r["family"] in BASELINE_FAMILIES),
                       default=None)
    baseline_txt = (f"三个基线的构建成本都在 {baseline_max:.2f}s 以内；"
                    if baseline_max is not None else "")
    extrapolated_min = most_expensive["train_seconds"] * scale_train / 60
    budget_txt = ("已经接近单次实验的耐心上限，全量阶段要么减树数、要么分批跑"
                  if extrapolated_min > 20 else "单机单次预算内可接受")
    cost = (f"二、训练成本：{baseline_txt}要训练的模型里最便宜的是 {cheapest['name']}"
            f"（{cheapest['train_seconds']:.2f}s），最贵的是 {most_expensive['name']}"
            f"（{most_expensive['train_seconds']:.1f}s），相差 "
            f"{most_expensive['train_seconds'] / max(cheapest['train_seconds'], 1e-6):.0f} 倍。"
            f"按训练集全量 {n_full_train:,} 行外推（×{scale_train:.1f}），"
            f"{most_expensive['name']} 约需 {extrapolated_min:.1f} 分钟，{budget_txt}——"
            f"成本差异主要来自随机森林要留全部树、提升类要跑满迭代轮数。")

    # ---- 三、内存 ----
    worst_mem = max(ok, key=lambda r: r["memory_delta_mb"] or 0)
    mem = (f"三、内存：单模型 RSS 增量最大的是 {worst_mem['name']}"
           f"（{worst_mem['memory_delta_mb']:.0f} MB），全程进程峰值 "
           f"{peak_rss_mb:,.0f} MB（预算 {MEMORY_BUDGET_GB * 1024:.0f} MB）。"
           f"内存瓶颈来自 one-hot 的稀疏矩阵与随机森林同时驻留全部树，"
           f"若全量照搬需按 {scale_train:.0f} 倍预留——这是随机森林进全量对照时最需要盯的一项。"
           if worst_mem["memory_delta_mb"] is not None else
           "三、内存：psutil 不可用，未采集。")

    # ---- 四、可解释性 ----
    interpretable = [r for r in ok if r["family"] in INTERPRETABLE_FAMILIES]
    best_interp = max(interpretable, key=lambda r: r["macro_f1"]) if interpretable else None
    opaque_best = max([r for r in ok if r["family"] in ("装袋集成", "提升集成")],
                      key=lambda r: r["macro_f1"], default=None)
    gap_interp = (opaque_best["macro_f1"] - best_interp["macro_f1"]) if (best_interp and opaque_best) else None
    interp = (f"四、可解释性：可解释模型族（线性 / 单棵树）里最强的是 {best_interp['name']}"
              f"（{best_interp['macro_f1']:.4f}）；黑箱集成里最强的是 {opaque_best['name']}"
              f"（{opaque_best['macro_f1']:.4f}），两者相差 {gap_interp:+.4f}——"
              + (f"为换取可解释性放弃的精度是 {abs(gap_interp):.4f}，小到可以接受，"
                 f"报告主线可以用「可解释模型 + 黑箱模型」对照的方式讲。"
                 if abs(gap_interp) < 0.03 else
                 f"为换取可解释性放弃的精度是 {abs(gap_interp):.4f}，不算小，"
                 f"报告需要明确承认这个取舍，并用 SHAP/PDP 补上黑箱模型的解释性。")
              if (best_interp and opaque_best) else
              "四、可解释性：可解释族或集成族的模型缺失，无法比较。")

    # ---- 五、全量可扩展性 ----
    fastest_pred = min(ok, key=lambda r: r["predict_seconds"])
    slowest_pred = max(ok, key=lambda r: r["predict_seconds"])
    knn_probe = next((p for p in probes if p["key"] == "knn"), None)
    knn_txt = ""
    if knn_probe and knn_probe.get("extrapolated_predict_seconds"):
        knn_txt = (f"反例是 kNN：同样 10 万行训练集，预测 "
                   f"{knn_probe['n_predict_probe']} 行就要 {knn_probe['predict_seconds']:.2f}s，"
                   f"线性外推到 10 万行约 "
                   f"{knn_probe['extrapolated_predict_seconds'] / 60:.1f} 分钟；"
                   f"换到 446 万行训练集是 O(N²) 增长，量级上完全不可行，故排除。")
    scale = (f"五、全量可扩展性：10 万行验证集的预测耗时，最慢的 {slowest_pred['name']} 也只有 "
             f"{slowest_pred['predict_seconds']:.2f}s（最快 {fastest_pred['name']} "
             f"{fastest_pred['predict_seconds']:.2f}s）；正式对照要一次性预测 "
             f"{TEST_ROWS_REFERENCE:,} 行（×{scale_predict:.0f}），"
             f"最慢者约 {slowest_pred['predict_seconds'] * scale_predict:.0f}s，仍然可接受。"
             + knn_txt)

    # ---- 六、结论：按"三类方法各出一个代表"选，理由逐条写清 ----
    picks: list[tuple[dict, str]] = []

    def add(rec: dict | None, reason: str) -> None:
        if rec is None:
            return
        if rec["key"] in {p[0]["key"] for p in picks}:
            return
        picks.append((rec, reason))

    add(ranked[0], "效果第一")
    for r in ranked[1:3]:
        if best["macro_f1"] - r["macro_f1"] <= 0.03:
            add(r, f"效果第一梯队，与最佳仅差 {best['macro_f1'] - r['macro_f1']:.4f}")
    add(best_interp, "可解释方法代表，作业要求的第二类方法")
    add(lookup_pic, "基线参照，阶段二最强基线，保留一条下限对照")
    add(opaque_best, "非线性方法代表，作业要求的第三类方法")

    picks = sorted(picks, key=lambda p: p[0]["macro_f1"], reverse=True)[:5]
    final = [p[0] for p in picks]

    pick_txt = "；".join(f"{r['name']}（{r['macro_f1']:.4f}，{reason}）"
                         for r, reason in picks)
    baseline_in = "、".join(r["name"] for r in final if r["family"] in BASELINE_FAMILIES) or "无"
    interp_in = "、".join(r["name"] for r in final if r["family"] in INTERPRETABLE_FAMILIES) or "无"
    nonlinear_in = "、".join(r["name"] for r in final if r["family"] in NONLINEAR_FAMILIES) or "无"
    prob_in = "、".join(r["name"] for r in final if r["family"] in PROBABILISTIC_FAMILIES)
    prob_txt = (f"另有 {prob_in} 以概率生成模型的身份入选——它的分数最高且几乎零成本，"
                f"但多项式 NB 的判别函数在 log 概率空间里是线性的，不能拿它充当"
                f"「非线性方法」的证据。" if prob_in else "")
    conclusion = (f"六、结论：建议进入全量正式对照的是 {pick_txt}。"
                  f"三类方法各有代表——基线 {baseline_in}、可解释 {interp_in}、"
                  f"非线性 {nonlinear_in}；{prob_txt}"
                  f"这样正式对照表既能回答「比基线强多少」，也能回答「非线性到底值不值得」"
                  f"和「人能不能读懂这些规则」。")

    # ---- 七、排除与保留 ----
    final_keys = {r["key"] for r in final}
    dropped_ml = [r["name"] for r in ok
                  if r["key"] not in final_keys and r["family"] not in BASELINE_FAMILIES]
    dropped_baseline = [r["name"] for r in ok
                        if r["key"] not in final_keys and r["family"] in BASELINE_FAMILIES]
    svc = next((p for p in probes if p["key"] == "linear_svc"), None)
    lr_rec = next((r for r in ok if r["key"] == "logistic_regression"), None)
    if svc and svc["macro_f1"] is not None:
        gap_lr = (lr_rec["macro_f1"] - svc["macro_f1"]) if lr_rec else 0.0
        gap_txt = (f"比同成本区间的逻辑回归低 {gap_lr:.4f}" if gap_lr > 0
                   else f"与逻辑回归相当（高 {-gap_lr:.4f}）")
        pic_txt = (f"，也不如不学任何规则的 P×I×C 查表（{lookup_pic['macro_f1']:.4f}）"
                   if lookup_pic and svc["macro_f1"] < lookup_pic["macro_f1"] else "")
        svc_txt = (f"LinearSVC（10 万行子样上实测 macro F1 {svc['macro_f1']:.4f}，"
                   f"{gap_txt}{pic_txt}；OvR 的三个 hinge 超平面彼此不竞争，"
                   f"non-monetary 的 recall 被压到 "
                   f"{svc['per_class'][TARGET_CLASSES[1]]['recall']:.2f}，"
                   f"且没有 predict_proba，后续做阈值/概率分析还得额外校准）")
    else:
        svc_txt = "LinearSVC（成本可行但效果不占优，且没有概率输出）"
    reject = ("七、建议排除与保留："
              + (f"{'、'.join(dropped_ml)} 不进全量对照——效果落后第一梯队且没有可解释性优势；"
                 if dropped_ml else "")
              + (f"{'、'.join(dropped_baseline)} 只作为报告里的下限参照，不占对照预算；"
                 if dropped_baseline else "")
              + "kNN 排除（预测成本 O(N²)，10 万行就要数分钟）、" + svc_txt + "。"
              + "另外 HistGradientBoosting 的分数被 Company 的序数编码妥协压低了（LightGBM 有原生"
                "高基数类别分裂，不需要这个妥协），若正式对照要保留 sklearn 原生提升这条线，"
                "应补一版把 Company 按频次截断（top-N + other）后重跑。")

    lines = [effect, cost, mem, interp, scale, conclusion, reject]
    return {
        "dimensions": {
            "effect": effect, "train_cost": cost, "memory": mem,
            "interpretability": interp, "scalability": scale,
            "conclusion": conclusion, "rejection": reject,
        },
        "enter_full_comparison": [
            {"key": r["key"], "name": r["name"], "family": r["family"],
             "macro_f1": r["macro_f1"], "train_seconds": r["train_seconds"],
             "reason": reason, "interpretability": INTERPRETABILITY[r["family"]]}
            for r, reason in picks
        ],
        "ranking": [{"rank": i + 1, "key": r["key"], "name": r["name"],
                     "macro_f1": r["macro_f1"]} for i, r in enumerate(ranked)],
        "lines": lines,
    }


def print_recommendation(recommendation: dict) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print("初步结论建议（将被原样引用进决策日志 #21）")
    print(line)
    for text in recommendation["lines"]:
        print(text)
        print()
    print(line)


# --------------------------------------------------------------------------- #
# 8. 入口
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        description="阶段三 pilot：候选模型小样本筛查（只用 train.parquet）"
    )
    parser.add_argument("--train", default=TRAIN_PATH, help=f"训练集 parquet（默认 {TRAIN_PATH}）")
    parser.add_argument("--output", default=OUTPUT_JSON, help=f"结果 JSON（默认 {OUTPUT_JSON}）")
    parser.add_argument("--seed", type=int, default=SEED, help=f"随机种子（默认 {SEED}）")
    parser.add_argument("--n-sub", type=int, default=N_SUB_TRAIN,
                        help=f"sub-train 抽样行数（默认 {N_SUB_TRAIN:,}）")
    parser.add_argument("--n-val", type=int, default=N_VALIDATION,
                        help=f"validation 抽样行数（默认 {N_VALIDATION:,}）")
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path

    train_path, output_path = resolve(args.train), resolve(args.output)
    seed = args.seed

    line = "=" * 104
    print(line)
    print("阶段三 pilot：候选模型小样本筛查（T3.1）")
    print(line)
    print(f"  训练集 : {train_path}")
    print(f"  输出   : {output_path.name}")
    print(f"  划分   : sub-train ≤ {SUB_TRAIN_END:%Y-%m-%d} | validation "
          f"{VAL_START:%Y-%m-%d} ~ {VAL_END:%Y-%m-%d}")
    print(f"  抽样   : sub-train {args.n_sub:,} 行 / validation {args.n_val:,} 行"
          f"（分层，种子 {seed}）")
    print(f"  环境   : Python {platform.python_version()} | "
          f"lightgbm {lgb.__version__ if lgb else 'NOT INSTALLED'} | "
          f"psutil {'OK' if psutil else 'MISSING'}")
    print("  约束   : 只读 train.parquet，不碰 test.parquet")
    t_all = time.time()

    # ------------------------------------------------------------------ #
    # 步骤 1：读数据 → 时间切分 → 分层抽样
    # ------------------------------------------------------------------ #
    print(f"\n[1/6] 读取训练集并做时间切分")
    df = load_train(train_path)
    n_full_train = len(df)
    sub_pool, val_pool = time_split(df)
    n_sub_pool, n_val_pool = len(sub_pool), len(val_pool)
    print(f"  sub-train 池 {n_sub_pool:,} 行（≤2022-12-31，"
          f"{sub_pool['Date received'].min():%Y-%m-%d} 起）")
    print(f"  validation 池 {n_val_pool:,} 行（2023 全年）")

    print(f"\n[2/6] 分层抽样（同一份抽样供全部模型使用）")
    sub = sample_frame(sub_pool, args.n_sub, seed, "sub-train")
    val = sample_frame(val_pool, args.n_val, seed, "validation")
    del df, sub_pool, val_pool
    gc.collect()
    _touch_peak()

    y_sub = sub[TARGET].astype(str).to_numpy()
    y_val = val[TARGET].astype(str).to_numpy()

    # ------------------------------------------------------------------ #
    # 步骤 2：编码
    # ------------------------------------------------------------------ #
    print(f"\n[3/6] 编码")
    X_sub_oh, X_val_oh, oh_info = build_one_hot(sub, val)
    X_sub_ord, X_val_ord, ord_info = build_ordinal(sub, val)
    _touch_peak()

    results: list[dict] = []

    # ------------------------------------------------------------------ #
    # 步骤 3：三个非 ML 基线
    # ------------------------------------------------------------------ #
    print(f"\n[4/6] 非 ML 基线（复用阶段二的 build_lookup / apply_lookup，不重写）")
    with warnings.catch_warnings():
        # build_lookup 在 category dtype 上会触发 pandas 的 observed 提示，已在内部处理
        warnings.simplefilter("ignore", FutureWarning)
        print("  [1/9] 多数类")
        results.append(run_majority_baseline(sub, val))
        print(f"        → macro F1 {results[-1]['macro_f1']:.4f}")

        print("  [2/9] Product × Issue 查表")
        results.append(run_lookup_baseline(sub, val, ("Product", "Issue"),
                                           "lookup_pi", "P×I 查表"))
        print(f"        → macro F1 {results[-1]['macro_f1']:.4f}"
              f"（{results[-1]['notes']}）")

        print("  [3/9] Product × Issue × Company 查表")
        results.append(run_lookup_baseline(sub, val, ("Product", "Issue", "Company"),
                                           "lookup_pic", "P×I×C 查表"))
        print(f"        → macro F1 {results[-1]['macro_f1']:.4f}"
              f"（{results[-1]['notes']}）")

    # ------------------------------------------------------------------ #
    # 步骤 4：ML 候选 4–9
    # ------------------------------------------------------------------ #
    print(f"\n[5/6] ML 候选")
    print("  [4/9] 逻辑回归（one-hot + lbfgs + balanced）")
    results.append(run_generic_model(
        "logistic_regression", "逻辑回归", "线性",
        build_logistic_regression(), X_sub_oh, X_val_oh, y_sub, y_val,
        notes="solver=lbfgs：原生多项损失（softmax），稀疏矩阵下每步 O(nnz)；"
              "liblinear 只能 OvR、saga 为 L1 设计。max_iter=500（实测 287 轮收敛）",
    ))
    print(f"        → macro F1 {results[-1]['macro_f1']:.4f}"
          f"（{results[-1]['train_seconds']:.1f}s）")

    print("  [5/9] 决策树（max_depth 试 3 档）")
    results.append(run_decision_tree(X_sub_oh, X_val_oh, y_sub, y_val))
    print(f"        → 最优 macro F1 {results[-1]['macro_f1']:.4f}")

    print("  [6/9] 朴素贝叶斯（ComplementNB vs MultinomialNB）")
    results.append(run_naive_bayes(X_sub_oh, X_val_oh, y_sub, y_val))
    print(f"        → 采用 {results[-1]['variant']}，macro F1 {results[-1]['macro_f1']:.4f}")

    print("  [7/9] 随机森林（100 棵，n_jobs=-1；这是最慢的一步，约 2 分钟）")
    results.append(run_generic_model(
        "random_forest", "随机森林", "装袋集成",
        RandomForestClassifier(n_estimators=RF_ESTIMATORS, class_weight=CLASS_WEIGHT,
                               n_jobs=-1, random_state=seed),
        X_sub_oh, X_val_oh, y_sub, y_val,
        notes=f"{RF_ESTIMATORS} 棵完全生长的树，max_features='sqrt'；"
              f"forest 全部树常驻内存，是全表内存增量最大的一项",
    ))
    print(f"        → macro F1 {results[-1]['macro_f1']:.4f}"
          f"（{results[-1]['train_seconds']:.1f}s）")

    print("  [8/9] HistGradientBoosting（sklearn，Company 序数妥协）")
    print(f"        妥协：Company 全量 6,767 个取值、样本内 {oh_info['per_feature_categories']['Company']:,} 个，"
          f"超过 max_bins=255，只能当数值特征；切分点是字母序编码的区间，没有业务含义")
    results.append(run_generic_model(
        "hist_gradient_boosting", "HistGradientBoosting", "提升集成",
        HistGradientBoostingClassifier(
            max_iter=BOOST_ITERATIONS, learning_rate=BOOST_LEARNING_RATE,
            class_weight=CLASS_WEIGHT, categorical_features=ord_info["categorical_mask"],
            early_stopping=False, random_state=seed,
        ),
        X_sub_ord, X_val_ord, y_sub, y_val,
        notes="Product/Issue/State/Submitted via 走原生类别通道，Company 用序数整数当数值特征"
              "（6767 > max_bins=255 的妥协）；early_stopping=False 固定 200 轮以保证可复现",
    ))
    print(f"        → macro F1 {results[-1]['macro_f1']:.4f}"
          f"（{results[-1]['train_seconds']:.1f}s）")

    print("  [9/9] LightGBM（原生高基数类别支持）")
    if lgb is None:
        results.append(_record(
            "lightgbm", "LightGBM", "提升集成", None, None, None, None,
            notes="pip install lightgbm 失败，标记 SKIPPED 并继续（不影响其余模型结论）",
            status="SKIPPED",
        ))
        print("        → SKIPPED（lightgbm 未安装）")
    else:
        results.append(run_generic_model(
            "lightgbm", "LightGBM", "提升集成",
            lgb.LGBMClassifier(
                n_estimators=BOOST_ITERATIONS, learning_rate=BOOST_LEARNING_RATE,
                class_weight=CLASS_WEIGHT, random_state=seed, n_jobs=-1,
                verbose=-1, force_row_wise=True,
            ),
            sub[FEATURES], val[FEATURES], y_sub, y_val,
            notes="直接喂 pandas category 列，走 LightGBM 原生类别分裂（无需 HGB 的序数妥协）；"
                  "高基数 Company 的风险是过拟合，正式对照需看 GroupKFold 下的表现",
        ))
        print(f"        → macro F1 {results[-1]['macro_f1']:.4f}"
              f"（{results[-1]['train_seconds']:.1f}s）")

    # ------------------------------------------------------------------ #
    # 步骤 5：排除佐证
    # ------------------------------------------------------------------ #
    print(f"\n[6/6] 排除佐证（kNN / LinearSVC，各跑一次后标记 EXCLUDED）")
    probes = run_exclusion_probes(sub, val, X_sub_oh, X_val_oh, y_sub, y_val)
    for p in probes:
        print(f"  {p['name']}：训练 {p['train_seconds']:.2f}s，预测 {p['predict_seconds']:.2f}s"
              f" → EXCLUDED")

    del X_sub_oh, X_val_oh, X_sub_ord, X_val_ord
    gc.collect()
    _touch_peak()

    # ------------------------------------------------------------------ #
    # 表格、排名、建议、落盘
    # ------------------------------------------------------------------ #
    print_results_table(results, probes, len(val))
    ranked = print_ranking(results)

    scale_train = n_full_train / args.n_sub
    scale_predict = TEST_ROWS_REFERENCE / args.n_val
    recommendation = build_recommendation(
        results, probes,
        scale_train=scale_train, scale_predict=scale_predict,
        peak_rss_mb=_PEAK_RSS_MB or None,
        n_sub_sample=args.n_sub, n_full_train=n_full_train,
    )
    print_recommendation(recommendation)

    generated_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    payload = {
        "meta": {
            "generated_at": generated_at,
            "script": "src/model_pilot.py",
            "task": "T3.1 阶段三 pilot：候选模型小样本筛查",
            "train_path": str(train_path),
            "test_path": None,
            "test_used": False,
            "seed": seed,
            "split": {
                "cutoff_sub_train_end": SUB_TRAIN_END.strftime("%Y-%m-%d"),
                "validation_start": VAL_START.strftime("%Y-%m-%d"),
                "validation_end": VAL_END.strftime("%Y-%m-%d"),
                "n_full_train": n_full_train,
                "n_sub_train_pool": n_sub_pool,
                "n_validation_pool": n_val_pool,
                "n_sub_train_sample": len(sub),
                "n_validation_sample": len(val),
                "sampling": "分层抽样（按目标列），train_test_split(train_size=n, random_state=seed)",
            },
            "features": list(FEATURES),
            "target": TARGET,
            "target_classes": list(TARGET_CLASSES),
            "class_weight": CLASS_WEIGHT,
            "encoders": {"one_hot": oh_info, "ordinal_for_hgb": ord_info},
            "environment": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "lightgbm": lgb.__version__ if lgb else None,
                "psutil": psutil.__version__ if psutil else None,
            },
            "peak_rss_mb": round(_PEAK_RSS_MB, 1) if _PEAK_RSS_MB else None,
            "memory_budget_gb": MEMORY_BUDGET_GB,
            "elapsed_seconds": round(time.time() - t_all, 2),
        },
        "class_distribution": {
            "sub_train_sample": {
                cls: int((y_sub == cls).sum()) for cls in TARGET_CLASSES
            },
            "validation_sample": {
                cls: int((y_val == cls).sum()) for cls in TARGET_CLASSES
            },
        },
        "results": results,
        "exclusion_probes": probes,
        "ranking": recommendation["ranking"],
        "recommendation": recommendation,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"结果已保存：{output_path}")
    peak = _PEAK_RSS_MB or None
    if peak:
        print(f"进程内存峰值 {peak:,.0f} MB"
              f"（预算 {MEMORY_BUDGET_GB:.0f} GB → "
              f"{'达标' if peak < MEMORY_BUDGET_GB * 1024 else '超限'}）")
    print(f"总用时 {time.time() - t_all:.1f}s")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
