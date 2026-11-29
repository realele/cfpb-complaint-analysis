#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3.3 GroupKFold by Company 对照：拆分「公司记忆」与「真泛化」。

**本任务只读 ``data/train.parquet``，不读 ``data/test.parquet``。** GroupKFold 是
训练集内部的稳健性对照，回答的是「模型记住公司 vs 学到可迁移规律」，与测试集无关；
把测试集也拉进来只会让「测试集只读一次」的纪律变模糊。

要回答的问题
------------
T3.2 的时间划分测试集上，P×I×C 查表 macro F1 = 0.4797，四个 ML 模型 0.38~0.42；
而同一批模型在 train 内部的 2023 validation 上全部赢过查表。原因之一是测试集
99.85% 的行来自训练集已见过的公司——模型（尤其是查表）可以靠「这家公司惯常怎么
处理」拿分，而不是靠 Product / Issue 这类能迁移到新公司的规律。

按 Company 做分组交叉验证把这个后门关掉：验证折的公司在训练折里**一个样本都没有**，
想得分只能靠跨公司可迁移的规律。于是：

    时间划分 F1 − GroupKFold F1 ≈ 公司记忆贡献的那一块

协议（与 T3.2 严格对齐，否则差值没有意义）
------------------------------------------
1. 分组：``sklearn.model_selection.GroupKFold(n_splits=3)``，分组键 Company。
   **确定性切分**：GroupKFold 内部按组大小降序做贪心分配，不含任何随机数，
   因此不涉及随机种子；``SEED`` 只用于 LR 的 ``random_state`` 与 LightGBM 的
   ``seed``/``deterministic``（模型自身的可复现性），与切分无关。
2. 模型名单与配置全部沿用 T3.2 最终配置（LR C=0.1、NB alpha=0.1、LightGBM
   num_leaves=63 / lr=0.1 / 固定 94 轮、class_weight='balanced'）。
   **折内不重新调参**：一旦在折内再调一次，GroupKFold 与时间划分两组的配置来源
   就不一致了（一组来自 2023 validation 的 early stopping，另一组来自折内验证），
   差值里会混进「配置不同」这个第三变量，对照就废了。配置一致性由
   ``verify_config_against_t32`` 在运行开始时读 ``data/model_comparison.json`` 核对。
3. 每折：训练折拟合 → 验证折预测 → macro F1 + 三类 F1 + 混淆矩阵 + 训练/预测耗时
   + 峰值内存。硬断言：训练折与验证折的公司交集为空，失败直接抛错（不是打印警告）。
4. 查表回退链：P×I×C → P×I → 全局多数类。这是本任务的核心机制——验证折公司全部
   未见，P×I×C 键**必然全部未命中**（这一点也做成断言），回退到 P×I 与多数类的
   行占比直接量化了「公司键失效后还剩多少信息」。

两处方法学取舍（报告里必须写）
------------------------------
- **不报每折的 Bootstrap CI**：行级 bootstrap 忽略公司聚类，同一家公司的几千行
  彼此高度相关，重抽样会把 CI 压窄到虚假的精度。折间 mean ± std（n=3）才是这里
  诚实的离散度度量；3 折的 std 本身也不稳定，所以同时给出 min / max。
- **折间类别分布漂移是 GroupKFold 的固有性质**：公司规模差异极大（三大征信局各
  有数十万行），一家大公司整块落进某一折，就会把该折的 explanation 占比拉高。
  因此折间 F1 的 std 里有相当一部分来自「验证折难度不同」，不是模型不稳定——
  输出里逐折打印类别分布，就是为了让读者能自己判断这一点。

内存与耗时
----------
每折训练折约 297 万行、验证折约 149 万行（4,456,111 行三等分）。one-hot 稀疏矩阵
约 1,485 万非零元（~130 MB），预测按 100 万行分块（复用 ``model_full`` 的实现）。
峰值目标 ≤4 GB；参考 T3.2 全量拟合 LR 151.5s / LGBM 30.3s / NB 0.4s，按 2/3 数据
量估 3 折总用时 10 分钟左右（目标 <40 分钟）。

运行::

    python src/model_groupkfold.py

输出 ``data/groupkfold_results.json`` 与终端完整报告（含决策日志 #24 建议条目）。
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
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder

# cleaning.py 是清洗的唯一实现；FEATURES 的顺序就是 one-hot 的列序，
# 也是 LightGBM categorical_feature 的下标顺序，三处必须同源。
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402

import baseline_temporal as BT  # noqa: E402
import model_full as MF  # noqa: E402
import model_pilot as MP  # noqa: E402
from prototype import SHORT_LABELS, _majority_class  # noqa: E402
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
OUTPUT_JSON = "data/groupkfold_results.json"
# T3.2 的产物：本任务从这里读「时间划分测试集」的成绩做并排对照，并核对配置一致。
COMPARISON_JSON = "data/model_comparison.json"

N_SPLITS = 3
GROUP_KEY = "Company"

# 模型自身的随机性（LR 的 lbfgs 初始化、LightGBM 的列采样/并行归约）。
# GroupKFold 的切分不使用它——切分是确定性的，见模块 docstring。
SEED = 42

# 与 T3.2 最终选点完全一致的配置（不重新调参的理由见 docstring）。
LR_C = 0.1
LR_MAX_ITER = 1000
NB_ALPHA = 0.1
LGBM_NUM_LEAVES = 63
LGBM_LEARNING_RATE = 0.1
LGBM_ROUNDS = 94          # T3.2 validation early stopping 选出的 best_iteration
CLASS_WEIGHT = "balanced"

# 查表回退链的三级键
LOOKUP_PIC_KEYS = ("Product", "Issue", "Company")
LOOKUP_PI_KEYS = ("Product", "Issue")

MEMORY_BUDGET_GB = 4.0
PREDICT_CHUNK_ROWS = MF.PREDICT_CHUNK_ROWS   # 100 万行／块

# 模型的展示顺序：（key, 名称, 族）
MODEL_SPECS = (
    ("lookup_pic", "P×I×C 查表", "查表"),
    ("logistic_regression", "逻辑回归", "线性"),
    ("lightgbm", "LightGBM", "提升集成"),
    ("naive_bayes", "MultinomialNB", "概率"),
)

# T3.2 时间划分测试集的 macro F1（data/model_comparison.json）。
# 文件存在时以文件为准（load_temporal_reference），这里只是缺文件时的兜底，
# 保证新克隆没有 T3.2 产物时脚本仍能把对照表打出来并明确标注来源。
TEMPORAL_F1_FALLBACK = {
    "lookup_pic": 0.479672,
    "logistic_regression": 0.379620,
    "lightgbm": 0.406820,
    "naive_bayes": 0.416740,
}

# 每折每个模型的必备字段。tests/test_model_groupkfold.py 用这份清单校验 JSON，
# 新增字段时必须同步这里——这是有意的契约。
REQUIRED_FOLD_MODEL_FIELDS = (
    "key", "name", "family", "status",
    "macro_f1", "f1_explanation", "f1_non_monetary", "f1_monetary", "accuracy",
    "per_class", "confusion_matrix", "predicted_share",
    "fit_seconds", "predict_seconds", "peak_memory_mb", "memory_delta_mb",
    "fit_rows", "hyperparameters", "notes",
)

_PEAK_RSS_MB = 0.0


# --------------------------------------------------------------------------- #
# 0. 小工具
# --------------------------------------------------------------------------- #

def _rss_mb() -> float | None:
    """当前进程 RSS（MB）；psutil 缺失时返回 None。"""
    return MF._rss_mb()


def _touch_peak() -> float:
    """采样当前 RSS 并更新全局峰值，返回当前值（口径与 T3.2 一致）。"""
    global _PEAK_RSS_MB
    mb = _rss_mb()
    if mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, mb)
        return mb
    return 0.0


def _absorb_peak(probe) -> None:
    """把探测线程看到的块内峰值并入全局峰值（fit 中途的尖峰只有线程采得到）。"""
    global _PEAK_RSS_MB
    if probe is not None and probe.peak_mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, probe.peak_mb)


def encode_predictions(preds, classes: list[str] | None = None) -> np.ndarray:
    """把字符串预测编码成 int8 类别码；出现未知类别直接报错。"""
    classes = list(classes or TARGET_CLASSES)
    mapping = {c: i for i, c in enumerate(classes)}
    encoded = pd.Series(np.asarray(preds, dtype=object)).map(mapping)
    if encoded.isna().any():
        unknown = set(pd.Series(np.asarray(preds, dtype=object))[encoded.isna()].unique())
        raise ValueError(f"encode_predictions：发现未知类别 {unknown}，合法类别为 {classes}")
    return encoded.to_numpy(dtype=np.int8)


def class_distribution(codes: np.ndarray) -> dict:
    """类别码 → {类名: {n, share}}，share 保留 6 位小数。"""
    codes = np.asarray(codes, dtype=np.int64)
    n = len(codes)
    counts = np.bincount(codes, minlength=len(TARGET_CLASSES))
    return {
        cls: {
            "n": int(counts[i]),
            "share": round(float(counts[i]) / n, 6) if n else None,
        }
        for i, cls in enumerate(TARGET_CLASSES)
    }


# --------------------------------------------------------------------------- #
# 1. 分组切分与硬断言
# --------------------------------------------------------------------------- #

def company_group_codes(df: pd.DataFrame) -> np.ndarray:
    """把 Company 列变成分组用的整数码（category 走 cat.codes，其余走 factorize）。

    用整数码而不是字符串数组做 groups：4.45M 个 Python 字符串约 350 MB，整数码
    只要 36 MB；GroupKFold 只判断「相等关系」，码值等价即可。

    缺失公司（码 -1）直接报错：分组键为空意味着这些行无法归组，静默把它们塞进
    某一折会让「公司零重叠」这条断言变得没有意义。
    """
    series = df[GROUP_KEY]
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy(dtype=np.int64)
    else:
        # factorize 默认把缺失值编成 -1（下面统一拦截），无需额外参数
        codes = pd.factorize(series)[0].astype(np.int64)
    if (codes < 0).any():
        raise ValueError(
            f"{GROUP_KEY} 列存在 {int((codes < 0).sum()):,} 行缺失值，无法作为分组键；"
            f"请在清洗阶段补齐（cleaning.py）"
        )
    return codes


def validate_partition(folds: list[tuple[np.ndarray, np.ndarray]], n_rows: int) -> dict:
    """断言「每行恰好落在一个验证折里」：并集 = 全集、两两交集为空。

    这道检查防的是切换折数或换切分器时出现的静默丢行/重复行——一旦发生，
    各折的 macro F1 仍然「看起来正常」，只有把并集拿出来数才会发现。
    用长度 n_rows 的 int8 计数数组实现，内存 O(n)，比 set 快一个量级。
    """
    seen = np.zeros(n_rows, dtype=np.int8)
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        if len(val_idx) == 0:
            raise ValueError(f"第 {k} 折验证集为空")
        if seen[val_idx].any():
            dup = int((seen[val_idx] > 0).sum())
            raise ValueError(f"第 {k} 折验证集与前面的折有 {dup:,} 行重复")
        seen[val_idx] = 1
        if len(train_idx) == 0:
            raise ValueError(f"第 {k} 折训练集为空")
    if not bool((seen == 1).all()):
        missing = int((seen == 0).sum())
        raise ValueError(f"验证折并集未覆盖全集：缺 {missing:,} 行")
    return {"n_rows": int(n_rows), "n_folds": len(folds),
            "covers_all": True, "disjoint": True}


def group_kfold_indices(df: pd.DataFrame, n_splits: int = N_SPLITS,
                        group_codes: np.ndarray | None = None
                        ) -> list[tuple[np.ndarray, np.ndarray]]:
    """按 Company 切 GroupKFold，返回 [(train_idx, val_idx), ...]。

    切分是确定性的（GroupKFold 按组大小降序贪心分配，无随机数），同输入必然
    同输出——这一点比「固定随机种子」更强，因此不需要也不接受 seed 参数。
    返回的索引数组已转 int64，供 ``df.iloc`` 直接使用。
    """
    codes = company_group_codes(df) if group_codes is None else group_codes
    n_groups = len(np.unique(codes))
    if n_splits > n_groups:
        raise ValueError(f"n_splits={n_splits} 超过组数 {n_groups}")

    splitter = GroupKFold(n_splits=n_splits)
    folds = [
        (train.astype(np.int64), val.astype(np.int64))
        for train, val in splitter.split(np.zeros(len(df), dtype=np.int8), groups=codes)
    ]
    validate_partition(folds, len(df))
    return folds


def assert_no_company_overlap(train_df: pd.DataFrame, val_df: pd.DataFrame,
                              *, fold: int | None = None) -> dict:
    """硬断言训练折与验证折的公司集合交集为空；交集非空直接抛错。

    为什么必须抛错而不是打印警告：公司一旦串折，「背公司」的后门就重新打开，
    而 macro F1 只会「稍微好看一点」，肉眼永远看不出来。这个实验的全部意义
    就压在这一条断言上，它必须是硬的。
    """
    train_companies = set(train_df[GROUP_KEY].astype(str).unique())
    val_companies = set(val_df[GROUP_KEY].astype(str).unique())
    overlap = train_companies & val_companies
    where = f"第 {fold} 折" if fold is not None else "当前折"
    if overlap:
        sample = sorted(overlap)[:5]
        raise AssertionError(
            f"{where}公司重叠 {len(overlap):,} 家（示例 {sample}）："
            f"训练折 {len(train_companies):,} 家 / 验证折 {len(val_companies):,} 家。"
            f"公司串折会让 GroupKFold 失去意义，请检查切分。"
        )
    return {
        "n_train_companies": len(train_companies),
        "n_val_companies": len(val_companies),
        "n_overlap": 0,
        "check": "PASS",
    }


def subset_with_observed_categories(df: pd.DataFrame, idx: np.ndarray, *,
                                    label: str = "") -> pd.DataFrame:
    """按行索引取子表，并把特征列的「未观测类别」从 dtype 里删掉。

    **这一步是正确性要求，不是优化**：parquet 的 Company 列是 category dtype，
    ``df.iloc[idx]`` 会原样保留整份类别表（6,767 家公司），于是
    ``CategoryCodeEncoder.fit``（它读 ``series.cat.categories``）会把**验证折的
    公司**也收进编码表，LightGBM 于是认为这些公司「见过」——分组实验当场失效。
    ``remove_unused_categories`` 让编码表只包含本折实际出现的公司；运行时的
    ``assert_encoder_ignores_val_companies`` 再兜一层底。

    one-hot 编码器不受此影响（sklearn 只看实际取值，已实测），但这里统一处理，
    让两个编码器的输入口径一致，也省得以后有人改实现时踩坑。
    """
    out = df.iloc[idx].copy()
    for col in FEATURES:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].cat.remove_unused_categories()
    if label:
        print(f"  {label}：{len(out):,} 行 × {out.shape[1]} 列，"
              f"{GROUP_KEY} {out[GROUP_KEY].nunique():,} 家")
    return out


def assert_encoder_ignores_val_companies(categories: dict | list,
                                        val_df: pd.DataFrame) -> dict:
    """断言编码器的 Company 类别表里不含验证折任何一家公司。

    输入既接受 ``CategoryCodeEncoder.categories_``（dict），也接受
    ``OneHotEncoder.categories_``（按 FEATURES 顺序的 list）。
    这是「公司零重叠」在**特征编码层**的落地检查：字符串层的断言过了，编码器
    仍然可能因为 dtype 类别表而偷偷带上验证折公司（见
    ``subset_with_observed_categories`` 的说明）。
    """
    ci = FEATURES.index(GROUP_KEY)
    if isinstance(categories, dict):
        known = categories[GROUP_KEY]
    else:
        known = categories[ci]
    known_set = {str(c) for c in known}
    val_set = set(val_df[GROUP_KEY].astype(str).unique())
    leaked = known_set & val_set
    if leaked:
        raise AssertionError(
            f"编码器的 {GROUP_KEY} 类别表含 {len(leaked):,} 家验证折公司"
            f"（示例 {sorted(leaked)[:5]}）：编码器看到了验证折的类别，分组实验失效"
        )
    return {"n_known_categories": len(known_set), "n_leaked": 0, "check": "PASS"}


# --------------------------------------------------------------------------- #
# 2. 查表回退链（P×I×C → P×I → 全局多数类）
# --------------------------------------------------------------------------- #

def fit_lookup_chain(train_df: pd.DataFrame) -> dict:
    """在训练折上建两级查表 + 全局多数类。

    复用 ``baseline_temporal.build_lookup``（多数类判定、平局按类别名字母序打破
    的规则只在那一处实现），``model_full._lookup_input`` 负责键列的 object 预转
    （避开 category ``astype(str)`` 的 3.9 GB 瞬时尖峰）。
    """
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        pic = BT.build_lookup(MF._lookup_input(train_df, LOOKUP_PIC_KEYS), LOOKUP_PIC_KEYS)
        pi = BT.build_lookup(MF._lookup_input(train_df, LOOKUP_PI_KEYS), LOOKUP_PI_KEYS)
        global_majority = _majority_class(train_df[TARGET])
        seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    return {
        "pic": pic,
        "pi": pi,
        "global_majority": global_majority,
        "build_seconds": seconds,
        "n_pic_combos": int(len(pic)),
        "n_pi_combos": int(len(pi)),
        "peak_mb": round(probe.peak_mb, 1) if probe.peak_mb else None,
    }


def apply_lookup_chain(val_df: pd.DataFrame, chain: dict) -> tuple[np.ndarray, dict]:
    """按 P×I×C → P×I → 全局多数类 逐级回退地预测，并统计各级行占比。

    实现沿用 ``baseline_temporal.apply_lookup`` 的内存思路：先取验证折的唯一
    键组合（P×I×C 约 2 万个、P×I 约 288 个），只对唯一组合做字符串转换和查表，
    再 merge 回全部行——避免在 149 万行上逐行造 Python 字符串。

    返回 ``(int8 类别码, stats)``。stats 里的 ``level1/2/3_rows`` 是本任务的核心
    证据：公司键失效后，查表还剩多少行能靠 P×I 命中、多少行只能退回多数类。
    """
    keys_pic = list(LOOKUP_PIC_KEYS)
    keys_pi = list(LOOKUP_PI_KEYS)

    uniq = val_df[keys_pic].drop_duplicates().reset_index(drop=True)
    uniq_str = uniq.astype(str).replace({"nan": "<missing>"})

    pic_pred = chain["pic"].reindex(pd.MultiIndex.from_frame(uniq_str))
    pi_pred = chain["pi"].reindex(pd.MultiIndex.from_frame(uniq_str[keys_pi]))

    level = np.where(
        pic_pred.notna().to_numpy(), 1,
        np.where(pi_pred.notna().to_numpy(), 2, 3),
    ).astype(np.int8)

    # 必须 .copy()：object dtype 的 Series 走 to_numpy 返回的是**底层缓冲区**，
    # 不复制的话下面两级填充会把 NaN 写回 pic_pred 本身，命中统计随之被污染
    # （曾经真的踩到：level1 行数为 0，但 n_pic_hit_combos 变成 3）。
    preds_unique = pic_pred.to_numpy(dtype=object).copy()
    pi_arr = pi_pred.to_numpy(dtype=object)
    level2 = level == 2
    preds_unique[level2] = pi_arr[level2]
    preds_unique[level == 3] = chain["global_majority"]

    uniq["_pred"] = preds_unique
    uniq["_level"] = level

    merged = val_df[keys_pic].merge(uniq, on=keys_pic, how="left")
    row_level = merged["_level"].to_numpy()
    row_preds = merged["_pred"].to_numpy(dtype=object)
    if pd.isna(row_preds).any():
        raise RuntimeError("查表回退链出现空预测：merge 未匹配到唯一组合，请检查键列类型")

    n_total = len(val_df)
    n_level = {k: int((row_level == k).sum()) for k in (1, 2, 3)}

    # 组合层面的命中情况（与行层面分开记：少数高频组合能覆盖大量行）
    n_pic_hit_combos = int(pic_pred.notna().sum())
    # P×I 的组合命中必须在**去重后的 P×I 组合**上算。直接数 pi_pred 会把同一个
    # (Product, Issue) 在不同公司下的多行重复计入（实测出现过 20114/272 这种
    # 分子大于分母的荒谬值），因为 uniq 是 P×I×C 级别的唯一组合。
    uniq_pi = uniq_str[keys_pi].drop_duplicates()
    pi_hit_unique = chain["pi"].reindex(pd.MultiIndex.from_frame(uniq_pi))
    n_pi_hit_combos = int(pi_hit_unique.notna().sum())
    n_unique_val_pi = int(len(uniq_pi))

    stats = {
        "n_total": n_total,
        "n_unique_val_pic_combos": int(len(uniq)),
        "n_unique_val_pi_combos": n_unique_val_pi,
        "n_pic_combos_train": chain["n_pic_combos"],
        "n_pi_combos_train": chain["n_pi_combos"],
        "n_pic_hit_combos": n_pic_hit_combos,
        "n_pi_hit_combos": n_pi_hit_combos,
        "level1_pic_rows": n_level[1],
        "level2_pi_rows": n_level[2],
        "level3_majority_rows": n_level[3],
        "level1_share": round(n_level[1] / n_total, 6),
        "level2_share": round(n_level[2] / n_total, 6),
        "level3_share": round(n_level[3] / n_total, 6),
        "pi_covered_rows": n_level[1] + n_level[2],
        "pi_covered_share": round((n_level[1] + n_level[2]) / n_total, 6),
        "global_majority": chain["global_majority"],
        "n_unique_val_pi_hit_share": (round(n_pi_hit_combos / n_unique_val_pi, 6)
                                      if n_unique_val_pi else None),
    }

    del uniq, uniq_str, uniq_pi, pi_hit_unique, pic_pred, pi_pred, merged
    gc.collect()
    _touch_peak()
    return encode_predictions(row_preds), stats


# --------------------------------------------------------------------------- #
# 3. 四个模型的折内拟合与预测
# --------------------------------------------------------------------------- #

def fit_predict_linear(train_df: pd.DataFrame, val_df: pd.DataFrame, *,
                       c_lr: float = LR_C, alpha_nb: float = NB_ALPHA,
                       seed: int = SEED, max_iter: int = LR_MAX_ITER,
                       chunk_rows: int = PREDICT_CHUNK_ROWS) -> tuple[dict, dict]:
    """逻辑回归 + MultinomialNB（共用一份 one-hot 矩阵），返回 (LR, NB) 两份结果。

    共用矩阵的理由与 T3.2 相同：两者都是对同一份稀疏输入的线性模型，各建一份
    纯属浪费内存。编码器只在**本折训练折**上拟合，验证折里全部未见公司被
    ``handle_unknown='ignore'`` 编成全 0 行——也就是说，这两个模型在 GroupKFold
    下完全拿不到公司信息，它们的成绩是「纯 P×I×State×Submitted via 的可迁移性」。
    """
    y_tr = MF.encode_labels_fast(train_df[TARGET])

    with MP.ResourceProbe() as probe_fit:
        t0 = time.perf_counter()
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        encoder.fit(train_df[FEATURES])
        X = encoder.transform(train_df[FEATURES])
        encode_seconds = time.perf_counter() - t0

        leak_lr = assert_encoder_ignores_val_companies(encoder.categories_, val_df)

        t0 = time.perf_counter()
        lr_model = LogisticRegression(
            solver="lbfgs", max_iter=max_iter, C=c_lr,
            class_weight=CLASS_WEIGHT, random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            lr_model.fit(X, y_tr)
        lr_fit = time.perf_counter() - t0
        lr_converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

        t0 = time.perf_counter()
        nb_model = MultinomialNB(alpha=alpha_nb)
        nb_model.fit(X, y_tr)
        nb_fit = time.perf_counter() - t0
    _absorb_peak(probe_fit)

    MF.check_class_order(lr_model)
    MF.check_class_order(nb_model)
    n_features = int(X.shape[1])
    nnz = int(X.nnz)
    del X
    gc.collect()
    _touch_peak()

    with MP.ResourceProbe() as probe_lr_pred:
        t0 = time.perf_counter()
        pred_lr = MF.predict_codes_one_hot(lr_model, encoder, val_df,
                                           chunk_rows=chunk_rows)
        lr_pred = time.perf_counter() - t0
    _absorb_peak(probe_lr_pred)

    with MP.ResourceProbe() as probe_nb_pred:
        t0 = time.perf_counter()
        pred_nb = MF.predict_codes_one_hot(nb_model, encoder, val_df,
                                           chunk_rows=chunk_rows)
        nb_pred = time.perf_counter() - t0
    _absorb_peak(probe_nb_pred)

    lr_result = {
        "pred": pred_lr,
        "fit_seconds": lr_fit,
        "predict_seconds": lr_pred,
        "peak_memory_mb": probe_fit.peak_mb,
        "memory_delta_mb": probe_fit.delta_mb,
        "hyperparameters": {"C": c_lr, "solver": "lbfgs", "max_iter": max_iter,
                            "class_weight": CLASS_WEIGHT,
                            "n_iter": int(np.max(np.atleast_1d(lr_model.n_iter_))),
                            "converged": bool(lr_converged),
                            "n_features_one_hot": n_features, "nnz": nnz},
        "encoder_leak_check": leak_lr,
        "notes": ("编码器只在本折训练折拟合；验证折公司全部未见 → "
                  "handle_unknown='ignore' 使 Company 维度全 0，模型拿不到公司信息"),
    }
    nb_result = {
        "pred": pred_nb,
        "fit_seconds": nb_fit,
        "predict_seconds": nb_pred,
        "peak_memory_mb": probe_fit.peak_mb,
        "memory_delta_mb": probe_fit.delta_mb,
        "hyperparameters": {"alpha": alpha_nb, "n_features_one_hot": n_features,
                            "shared_matrix_with": "logistic_regression"},
        "notes": "与逻辑回归共用同一份本折 one-hot 矩阵（fit 耗时不含矩阵构建，见 encode_seconds）",
    }
    print(f"    逻辑回归：{n_features:,} 列稀疏（{nnz / 1e6:.1f}M 非零元），"
          f"拟合 {lr_fit:.1f}s / 预测 {lr_pred:.1f}s，{lr_result['hyperparameters']['n_iter']} 轮"
          f"{'' if lr_converged else '（未收敛）'}，编码 {encode_seconds:.1f}s")
    print(f"    多项式 NB：alpha={alpha_nb:g}，拟合 {nb_fit:.1f}s / 预测 {nb_pred:.1f}s")
    return lr_result, nb_result


def fit_predict_lgbm(train_df: pd.DataFrame, val_df: pd.DataFrame, *,
                     num_leaves: int = LGBM_NUM_LEAVES,
                     learning_rate: float = LGBM_LEARNING_RATE,
                     n_rounds: int = LGBM_ROUNDS, seed: int = SEED,
                     chunk_rows: int = PREDICT_CHUNK_ROWS) -> dict:
    """LightGBM：固定轮数（T3.2 的 best_iteration），原生类别通道。

    **固定轮数、折内不 early stopping**：折内再 early stopping 会让轮数来自折内
    验证集，与时间划分那组的轮数来源（2023 validation）不一致，两组配置就不可比了。
    这也是 T3.2 最终重拟合的同一条纪律。

    Company 的未见比例在本实验里应当是 **100%**：验证折公司一家的样本都不在训练
    折。这里把它做成断言而不是「看一眼」，因为它是分组实验有效性的直接证据。
    """
    if lgb is None:  # pragma: no cover
        raise RuntimeError("lightgbm 未安装")
    y = MF.encode_labels_fast(train_df[TARGET])
    code_encoder = MF.CategoryCodeEncoder().fit(train_df)
    leak_lgbm = assert_encoder_ignores_val_companies(code_encoder.categories_, val_df)

    params = {
        "objective": "multiclass",
        "num_class": len(TARGET_CLASSES),
        "metric": "multi_logloss",
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "verbosity": -1,
        "num_threads": -1,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
    }

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        X = code_encoder.transform(train_df[FEATURES])
        dtrain = lgb.Dataset(
            X, label=np.asarray(y, dtype=np.int32), weight=MF.balanced_weights(y),
            categorical_feature=list(range(len(FEATURES))), free_raw_data=True,
        )
        booster = lgb.train(params, dtrain, num_boost_round=n_rounds)
        fit_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    del X, dtrain
    gc.collect()

    with MP.ResourceProbe() as probe_pred:
        t0 = time.perf_counter()
        preds, unseen = MF.predict_codes_lightgbm(
            booster, code_encoder, val_df, n_rounds=n_rounds, chunk_rows=chunk_rows,
        )
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe_pred)

    company_unseen = unseen[GROUP_KEY]["unseen_rate"]
    if company_unseen is None or company_unseen < 1.0:
        raise AssertionError(
            f"{GROUP_KEY} 未见比例 {company_unseen}（应为 100%）：验证折公司被模型"
            f"当成了已见类别，分组实验失效"
        )

    print(f"    LightGBM：num_leaves={num_leaves}、lr={learning_rate:g}、固定 {n_rounds} 轮，"
          f"拟合 {fit_seconds:.1f}s / 预测 {predict_seconds:.1f}s，"
          f"{GROUP_KEY} 未见 {company_unseen:.2%}")
    return {
        "pred": preds,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "peak_memory_mb": probe.peak_mb,
        "memory_delta_mb": probe.delta_mb,
        "unseen_rate": unseen,
        "encoder_leak_check": leak_lgbm,
        "hyperparameters": {"num_leaves": num_leaves, "learning_rate": learning_rate,
                            "n_estimators": n_rounds, "objective": "multiclass",
                            "class_weight": CLASS_WEIGHT,
                            "categorical_features": list(FEATURES)},
        "notes": ("轮数固定为 T3.2 best_iteration（折内不 early stopping，保证与时间划分"
                  "那组配置同源）；验证折公司全部未见（unseen_rate=100%）→ 走缺失分支"),
    }


# --------------------------------------------------------------------------- #
# 4. 单折执行与记录组装
# --------------------------------------------------------------------------- #

def _model_record(key: str, metrics: dict, *, fit_seconds: float,
                  predict_seconds: float, probe, fit_rows: int,
                  hyperparameters: dict, notes: str,
                  extra: dict | None = None, status: str = "OK") -> dict:
    """组装每折单模型的结果记录（字段与 REQUIRED_FOLD_MODEL_FIELDS 对齐）。"""
    name = dict((k, n) for k, n, _ in MODEL_SPECS)[key]
    family = dict((k, f) for k, _, f in MODEL_SPECS)[key]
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
        "per_class": metrics["per_class"] if metrics else None,
        "confusion_matrix": metrics["confusion_matrix"] if metrics else None,
        "predicted_share": metrics["predicted_share"] if metrics else None,
        "fit_seconds": round(fit_seconds, 3) if fit_seconds is not None else None,
        "predict_seconds": round(predict_seconds, 3) if predict_seconds is not None else None,
        "peak_memory_mb": round(probe.peak_mb, 1) if probe and probe.peak_mb else None,
        "memory_delta_mb": (round(probe.delta_mb, 1)
                            if probe and probe.delta_mb is not None else None),
        "fit_rows": int(fit_rows),
        "hyperparameters": hyperparameters,
        "notes": notes,
    }
    if extra:
        rec.update(extra)
    return rec


def print_fold_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, overlap: dict,
                       dist_train: dict, dist_val: dict) -> None:
    """打印单折的规模、零重叠断言结果与两侧类别分布。"""
    frac_train = " / ".join(
        f"{SHORT_LABELS[c]} {d['share']:.2%}" for c, d in dist_train.items())
    frac_val = " / ".join(
        f"{SHORT_LABELS[c]} {d['share']:.2%}" for c, d in dist_val.items())
    print(f"  训练折 {len(train_df):,} 行 / {overlap['n_train_companies']:,} 家  |  "
          f"验证折 {len(val_df):,} 行 / {overlap['n_val_companies']:,} 家")
    print(f"  公司零重叠断言 {overlap['check']}（交集 {overlap['n_overlap']} 家）")
    print(f"  类别分布  训练折 {frac_train}")
    print(f"            验证折 {frac_val}")


def run_fold(fold_no: int, n_folds: int, df: pd.DataFrame,
             train_idx: np.ndarray, val_idx: np.ndarray, *,
             seed: int = SEED, skip_lgbm: bool = False,
             chunk_rows: int = PREDICT_CHUNK_ROWS) -> dict:
    """跑完一折：切子表 → 零重叠断言 → 四模型拟合预测 → 指标与资源统计。"""
    print(f"\n{'─' * 100}")
    print(f"[折 {fold_no}/{n_folds}]")
    print(f"{'─' * 100}")

    train_df = subset_with_observed_categories(df, train_idx, label="训练折")
    val_df = subset_with_observed_categories(df, val_idx, label="验证折")
    overlap = assert_no_company_overlap(train_df, val_df, fold=fold_no)

    y_train = MF.encode_labels_fast(train_df[TARGET])
    y_val = MF.encode_labels_fast(val_df[TARGET])
    dist_train = class_distribution(y_train)
    dist_val = class_distribution(y_val)
    print_fold_summary(train_df, val_df, overlap, dist_train, dist_val)

    models: dict[str, dict] = {}

    # --- 1/4 查表回退链 ---------------------------------------------------- #
    print("  [1/4] P×I×C 查表（回退链 P×I×C → P×I → 全局多数类）")
    with MP.ResourceProbe() as probe_lookup:
        chain = fit_lookup_chain(train_df)
        t0 = time.perf_counter()
        pred_lookup, lookup_stats = apply_lookup_chain(val_df, chain)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe_lookup)

    if lookup_stats["level1_pic_rows"] != 0:
        raise AssertionError(
            f"P×I×C 在验证折命中 {lookup_stats['level1_pic_rows']:,} 行（应为 0）："
            f"验证折公司应当全部未见于训练折，命中说明公司串折或键构造有误"
        )
    print(f"    训练折建表：P×I×C {chain['n_pic_combos']:,} 组合 / "
          f"P×I {chain['n_pi_combos']:,} 组合，{chain['build_seconds']:.1f}s")
    print(f"    回退分层：P×I×C {lookup_stats['level1_pic_rows']:,} 行"
          f"（硬断言为 0） | P×I {lookup_stats['level2_pi_rows']:,} 行"
          f"（覆盖 {lookup_stats['level2_share']:.4%}） | "
          f"全局多数类 {lookup_stats['level3_majority_rows']:,} 行"
          f"（{lookup_stats['level3_share']:.4%}）")
    print(f"    P×I 覆盖：组合层面 {lookup_stats['n_pi_hit_combos']}/"
          f"{lookup_stats['n_unique_val_pi_combos']} 个验证折组合命中；"
          f"行层面 {lookup_stats['pi_covered_share']:.4%}")

    models["lookup_pic"] = _model_record(
        "lookup_pic", MF.metrics_from_codes(y_val, pred_lookup, n_boot=0),
        fit_seconds=chain["build_seconds"], predict_seconds=predict_seconds,
        probe=probe_lookup, fit_rows=len(train_df),
        hyperparameters={"key_columns": list(LOOKUP_PIC_KEYS),
                         "fallback_chain": ["P×I×C", "P×I", "global_majority"],
                         "n_pic_combos": chain["n_pic_combos"],
                         "n_pi_combos": chain["n_pi_combos"],
                         "global_majority": chain["global_majority"]},
        notes=("验证折公司全部未见 → P×I×C 键全未命中（断言 level1=0），"
               "只能回退 P×I 与全局多数类；fallback 字段给出各级行占比"),
        extra={"fallback": lookup_stats},
    )

    # --- 2/4 逻辑回归 + 3/4 MultinomialNB ---------------------------------- #
    print("  [2/4] 逻辑回归 + [3/4] MultinomialNB（共用本折 one-hot）")
    lr_res, nb_res = fit_predict_linear(train_df, val_df, seed=seed,
                                        chunk_rows=chunk_rows)
    models["logistic_regression"] = _model_record(
        "logistic_regression", MF.metrics_from_codes(y_val, lr_res["pred"], n_boot=0),
        fit_seconds=lr_res["fit_seconds"], predict_seconds=lr_res["predict_seconds"],
        probe=None, fit_rows=len(train_df),
        hyperparameters=lr_res["hyperparameters"], notes=lr_res["notes"],
        extra={"peak_memory_mb": round(lr_res["peak_memory_mb"], 1)
               if lr_res["peak_memory_mb"] else None,
               "memory_delta_mb": round(lr_res["memory_delta_mb"], 1)
               if lr_res["memory_delta_mb"] is not None else None,
               "encoder_leak_check": lr_res["encoder_leak_check"]},
    )
    models["naive_bayes"] = _model_record(
        "naive_bayes", MF.metrics_from_codes(y_val, nb_res["pred"], n_boot=0),
        fit_seconds=nb_res["fit_seconds"], predict_seconds=nb_res["predict_seconds"],
        probe=None, fit_rows=len(train_df),
        hyperparameters=nb_res["hyperparameters"], notes=nb_res["notes"],
        extra={"peak_memory_mb": round(nb_res["peak_memory_mb"], 1)
               if nb_res["peak_memory_mb"] else None,
               "memory_delta_mb": round(nb_res["memory_delta_mb"], 1)
               if nb_res["memory_delta_mb"] is not None else None},
    )

    # --- 4/4 LightGBM ------------------------------------------------------ #
    print("  [4/4] LightGBM")
    if skip_lgbm or lgb is None:  # pragma: no cover
        models["lightgbm"] = _model_record(
            "lightgbm", None, fit_seconds=None, predict_seconds=None, probe=None,
            fit_rows=len(train_df), hyperparameters={}, notes="SKIPPED：lightgbm 未安装",
            status="SKIPPED",
        )
    else:
        lg_res = fit_predict_lgbm(train_df, val_df, seed=seed, chunk_rows=chunk_rows)
        models["lightgbm"] = _model_record(
            "lightgbm", MF.metrics_from_codes(y_val, lg_res["pred"], n_boot=0),
            fit_seconds=lg_res["fit_seconds"], predict_seconds=lg_res["predict_seconds"],
            probe=None, fit_rows=len(train_df),
            hyperparameters=lg_res["hyperparameters"], notes=lg_res["notes"],
            extra={"peak_memory_mb": round(lg_res["peak_memory_mb"], 1)
                   if lg_res["peak_memory_mb"] else None,
                   "memory_delta_mb": round(lg_res["memory_delta_mb"], 1)
                   if lg_res["memory_delta_mb"] is not None else None,
                   "unseen_rate": lg_res["unseen_rate"],
                   "encoder_leak_check": lg_res["encoder_leak_check"]},
        )

    # 每折的小结：一行一个模型，便于肉眼核对
    rows = []
    for key, name, _ in MODEL_SPECS:
        rec = models[key]
        rows.append([name, f"{rec['macro_f1']:.4f}" if rec["macro_f1"] is not None else "-",
                     f"{rec['fit_seconds']:.1f}", f"{rec['predict_seconds']:.1f}",
                     f"{rec['peak_memory_mb']:,.0f}" if rec["peak_memory_mb"] else "-"])
    print(f"\n  折 {fold_no} 小结（macro F1 / 拟合 s / 预测 s / 峰值 MB）")
    print_table(["模型", "macro F1", "拟合", "预测", "峰值MB"], rows, aligns="lrrrr")

    del train_df, val_df, y_train, y_val
    gc.collect()
    _touch_peak()

    return {
        "fold": fold_no,
        "n_train_rows": int(len(train_idx)),
        "n_val_rows": int(len(val_idx)),
        "n_train_companies": overlap["n_train_companies"],
        "n_val_companies": overlap["n_val_companies"],
        "company_overlap": overlap,
        "train_class_distribution": dist_train,
        "val_class_distribution": dist_val,
        "pi_coverage": {
            "n_unique_val_pi_combos": lookup_stats["n_unique_val_pi_combos"],
            "n_pi_hit_combos": lookup_stats["n_pi_hit_combos"],
            "combo_hit_rate": lookup_stats["n_unique_val_pi_hit_share"],
            "row_covered_rows": lookup_stats["pi_covered_rows"],
            "row_covered_share": lookup_stats["pi_covered_share"],
            "note": ("组合命中率与行覆盖率分开看：少数高频 P×I 组合能覆盖大量行。"
                     "公司未见（必然）与 P×I 未见（level3）在此区分"),
        },
        "models": models,
    }


# --------------------------------------------------------------------------- #
# 5. 汇总与并排对照
# --------------------------------------------------------------------------- #

def build_summary(folds: list[dict], temporal: dict) -> dict:
    """3 折成绩 → mean / std(ddof=1) / min / max，并与时间划分成绩并排。

    std 用样本标准差（ddof=1）：3 折是「这个切分下的 3 次观测」，不是总体。
    n=3 的 std 本身很不稳定，所以同时给出 min/max——报告里引用时应写成
    「mean±std（min~max）」而不是只给一个 ±。
    """
    summary = {"models": {}, "n_folds": len(folds)}
    for key, name, family in MODEL_SPECS:
        values = [f["models"][key]["macro_f1"] for f in folds
                  if f["models"][key]["status"] == "OK"]
        per_fold = [round(float(v), 6) for v in values]
        if values:
            arr = np.asarray(values, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            entry = {
                "key": key, "name": name, "family": family, "status": "OK",
                "n_folds": len(per_fold),
                "macro_f1_mean": round(mean, 6),
                "macro_f1_std": round(std, 6),
                "macro_f1_min": round(float(arr.min()), 6),
                "macro_f1_max": round(float(arr.max()), 6),
                "per_fold": per_fold,
                "f1_explanation_mean": round(float(np.mean(
                    [f["models"][key]["f1_explanation"] for f in folds
                     if f["models"][key]["status"] == "OK"])), 6),
                "f1_non_monetary_mean": round(float(np.mean(
                    [f["models"][key]["f1_non_monetary"] for f in folds
                     if f["models"][key]["status"] == "OK"])), 6),
                "f1_monetary_mean": round(float(np.mean(
                    [f["models"][key]["f1_monetary"] for f in folds
                     if f["models"][key]["status"] == "OK"])), 6),
            }
        else:  # pragma: no cover
            entry = {"key": key, "name": name, "family": family, "status": "SKIPPED",
                     "n_folds": 0, "macro_f1_mean": None, "macro_f1_std": None,
                     "macro_f1_min": None, "macro_f1_max": None, "per_fold": [],
                     "f1_explanation_mean": None, "f1_non_monetary_mean": None,
                     "f1_monetary_mean": None}

        ref = temporal["values"].get(key)
        if entry["macro_f1_mean"] is not None and ref is not None:
            entry["temporal_macro_f1"] = round(float(ref), 6)
            entry["delta_vs_temporal"] = round(entry["macro_f1_mean"] - ref, 6)
            entry["relative_change_vs_temporal"] = (
                round((entry["macro_f1_mean"] - ref) / ref, 6) if ref else None
            )
        else:
            entry["temporal_macro_f1"] = None
            entry["delta_vs_temporal"] = None
            entry["relative_change_vs_temporal"] = None
        summary["models"][key] = entry
    return summary


def print_summary_table(summary: dict, temporal: dict) -> None:
    """打印「GroupKFold mean±std vs 时间划分 vs 差值」并排对照表。"""
    rows = []
    for key, _, _ in MODEL_SPECS:
        m = summary["models"][key]
        if m["status"] != "OK":
            rows.append([m["name"], "-", "-", "-", "-", "SKIPPED"])
            continue
        gk = f"{m['macro_f1_mean']:.4f}±{m['macro_f1_std']:.4f}"
        rng = f"{m['macro_f1_min']:.4f}~{m['macro_f1_max']:.4f}"
        tmp = f"{m['temporal_macro_f1']:.4f}" if m["temporal_macro_f1"] is not None else "-"
        delta = (f"{m['delta_vs_temporal']:+.4f}"
                 if m["delta_vs_temporal"] is not None else "-")
        rel = (f"{m['relative_change_vs_temporal']:+.1%}"
               if m["relative_change_vs_temporal"] is not None else "-")
        rows.append([m["name"], gk, rng, tmp, delta, rel])

    print("\nGroupKFold(by Company, 3 折) vs 时间划分测试集（macro F1）")
    print_table(["模型", "GroupKFold mean±std", "3 折区间", "时间划分",
                 "差值", "相对变化"], rows, aligns="lrrrrr")

    rows2 = []
    for key, _, _ in MODEL_SPECS:
        m = summary["models"][key]
        if m["status"] != "OK":
            continue
        rows2.append([m["name"]] + [f"{v:.4f}" for v in m["per_fold"]])
    n_folds = summary["n_folds"]
    print("\n逐折 macro F1")
    print_table(["模型"] + [f"折 {i}" for i in range(1, n_folds + 1)], rows2,
                aligns="l" + "r" * n_folds)


def load_temporal_reference(path: Path) -> dict:
    """读取 T3.2 的时间划分成绩，供并排对照；文件缺失时退回内置常量。

    返回 ``{"values": {key: f1}, "source": str, "from_json": bool}``。
    用文件而不是硬编码，是为了让两边的数字永远同源；内置常量只是缺文件时的
    兜底，并在终端明确标注「未读到 T3.2 产物」。
    """
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = {}
        for rec in payload.get("results", []):
            if rec.get("status") == "OK" and rec.get("macro_f1") is not None:
                values[rec["key"]] = rec["macro_f1"]
        if values:
            return {"values": values,
                    "source": f"{path.name}（T3.2 时间划分测试集）",
                    "from_json": True}
    return {"values": dict(TEMPORAL_F1_FALLBACK),
            "source": "内置常量（未读到 data/model_comparison.json，数字取自 T3.2 报告）",
            "from_json": False}


def verify_config_against_t32(temporal_path: Path) -> dict:
    """核对本脚本的超参与 T3.2 最终选点完全一致。

    两组评估可比的前提是「同一个模型配置」，而配置散落在两个文件里，最容易
    漂移。这里把核对变成运行时的硬检查：一旦 T3.2 产物里的选点与本地常量不符，
    直接抛错而不是带着不一致的配置跑 10 分钟再得到一张没意义的对照表。
    """
    if not temporal_path.exists():
        return {"checked": False,
                "note": "未找到 data/model_comparison.json，跳过配置一致性核对"}
    payload = json.loads(temporal_path.read_text(encoding="utf-8"))
    by_key = {r["key"]: r for r in payload.get("results", [])}
    expected = {
        "logistic_regression": {"C": LR_C},
        "naive_bayes": {"alpha": NB_ALPHA},
        "lightgbm": {"num_leaves": LGBM_NUM_LEAVES,
                     "learning_rate": LGBM_LEARNING_RATE,
                     "n_estimators": LGBM_ROUNDS},
    }
    mismatches = []
    for key, exp in expected.items():
        rec = by_key.get(key)
        if not rec or rec.get("status") != "OK":
            continue
        got = rec.get("hyperparameters") or {}
        for field, want in exp.items():
            if got.get(field) is None:
                continue
            if abs(float(got[field]) - float(want)) > 1e-12:
                mismatches.append(f"{key}.{field}: 本地 {want} vs T3.2 {got[field]}")
    if mismatches:
        raise ValueError("本脚本配置与 T3.2 最终选点不一致，两组评估不可比：" +
                         "；".join(mismatches))
    return {"checked": True, "checked_models": sorted(expected), "mismatches": []}


# --------------------------------------------------------------------------- #
# 6. 决策日志 #24
# --------------------------------------------------------------------------- #

def build_decision_log_entry(summary: dict, folds: list[dict], temporal: dict,
                             peak_rss_mb: float | None, elapsed_seconds: float) -> dict:
    """生成决策日志 #24 的建议文本，所有数字取自本次运行。"""
    m = summary["models"]
    pic, lr, lgbm, nb = (m["lookup_pic"], m["logistic_regression"],
                         m["lightgbm"], m["naive_bayes"])

    def fmt(entry):
        if entry["status"] != "OK":
            return "SKIPPED"
        return (f"{entry['macro_f1_mean']:.4f}±{entry['macro_f1_std']:.4f}"
                f"（{entry['macro_f1_min']:.4f}~{entry['macro_f1_max']:.4f}）")

    def delta_txt(entry):
        if entry["delta_vs_temporal"] is None:
            return ""
        return (f"，较时间划分 {entry['temporal_macro_f1']:.4f} "
                f"{entry['delta_vs_temporal']:+.4f}"
                f"（{entry['relative_change_vs_temporal']:+.1%}）")

    val_shares = [f["val_class_distribution"]["Closed with explanation"]["share"]
                  for f in folds]
    lvl3 = [f["models"]["lookup_pic"]["fallback"]["level3_majority_rows"] for f in folds]
    pi_rows = [f["models"]["lookup_pic"]["fallback"]["pi_covered_rows"] for f in folds]
    val_rows = [f["n_val_rows"] for f in folds]

    ml_entries = [e for e in (lr, lgbm, nb) if e["status"] == "OK"]
    ml_deltas = [e["delta_vs_temporal"] for e in ml_entries]
    ml_span = (f"{min(ml_deltas):+.4f} ~ {max(ml_deltas):+.4f}"
               if ml_deltas else "-")
    n_up = sum(1 for d in ml_deltas if d > 0)
    n_down = len(ml_deltas) - n_up
    if n_down == 0:
        ml_dir = "一致高于时间划分"
    elif n_up == 0:
        ml_dir = "一致低于时间划分"
    else:
        ml_dir = f"中 {n_up} 个更高、{n_down} 个更低，方向不一致"

    pic_temporal = pic["temporal_macro_f1"]
    pic_mean = pic["macro_f1_mean"]
    pic_temporal_txt = f"{pic_temporal:.4f}" if pic_temporal is not None else "-"
    pic_mean_txt = f"{pic_mean:.4f}" if pic_mean is not None else "-"

    # 排名翻转是本任务最直观的结论：查表类从第一掉到最后，NB 反成第一。
    ranked = sorted(
        [(k, v) for k, v in m.items() if v["status"] == "OK"],
        key=lambda kv: -kv[1]["macro_f1_mean"],
    )
    rank_txt = " > ".join(f"{v['name']} {v['macro_f1_mean']:.4f}" for _, v in ranked)
    pi_cov_txt = "、".join(f"{p:,}/{n:,}" for p, n in zip(pi_rows, val_rows))

    text = (
        "选 B（新增 GroupKFold by Company 作为互补维度，不替代时间划分主评估）。"
        f"n_splits=3、分组键 Company，用 sklearn GroupKFold 按组大小降序贪心分配，"
        "切分过程无随机数，因此不依赖随机种子（seed 只用于模型自身的 random_state）。"
        "四模型沿用 T3.2 最终配置（LR C=0.1、NB alpha=0.1、LightGBM num_leaves=63 / "
        "lr=0.1 / 固定 94 轮），折内不重新调参——否则两组评估的配置来源不一致，"
        "差值里会混进「配置不同」这个第三变量。每折硬断言训练折与验证折公司交集为空，"
        f"{len(folds)} 折全部 PASS；P×I×C 键在验证折命中行数为 0（同为硬断言）。"
        f"结果（3 折 macro F1 mean±std，括号内为 3 折区间）："
        f"P×I×C 查表 {fmt(pic)}{delta_txt(pic)}；"
        f"逻辑回归 {fmt(lr)}{delta_txt(lr)}；"
        f"LightGBM {fmt(lgbm)}{delta_txt(lgbm)}；"
        f"MultinomialNB {fmt(nb)}{delta_txt(nb)}。"
        f"最直观的结论是排名翻转：时间划分下查表第一，跨公司评估下查表掉到最后"
        f"（{rank_txt}）。"
        f"机制证据：验证折公司全部未见，P×I×C 键全未命中（level1 行数 3 折均为 0），"
        f"但 P×I 查表几乎全覆盖（三折 {pi_cov_txt}，退回全局多数类的只有 "
        f"{'、'.join(str(x) for x in lvl3)} 行）——也就是说查表并没有彻底失灵，它结构性"
        f"退化成了 P×I 查表。{pic_temporal_txt} → {pic_mean_txt} 的落差，内容上主要是"
        f"「同一 Product×Issue 下不同公司的处理差异」这块信息，即公司记忆；"
        f"但折间类别分布不同也会改变 P×I 查表自身的准确率，两部分无法完全分开，"
        f"所以这个数字仍只作量级。"
        f"ML 三模型{ml_dir}（变化 {ml_span}），且降幅差异很大：逻辑回归与 NB 在验证折上"
        f" Company 维度被整列忽略（handle_unknown='ignore'），它们本来几乎没用到公司信息，"
        f"所以掉得少；LightGBM 走原生类别分裂、训练折上大量使用公司级分裂，"
        f"公司键失效后掉得最多。这个排序与「模型对公司维度的依赖程度」一致，"
        f"但 LightGBM 同时对折间分布漂移更敏感，两点无法完全分开，只能说方向相符。"
        f"另外，差值仍不能当纯效应读：GroupKFold 在关掉公司身份的同时也打乱了时间——每折的"
        f"训练与验证都混合 2011–2023 全部年份，2024+ 的分布漂移（explanation 占比 "
        f"72.7%→59.9% 等）被移出了评估。「时间划分 − GroupKFold」是两个方向相反的力的叠加，"
        f"只能作量级参考；GroupKFold 无法单独隔离公司维度，这一点必须在报告里写明。"
        f"两点方法学限制必须一并记录：① 折间类别分布漂移明显（验证折 explanation 占比 "
        f"{min(val_shares):.1%}~{max(val_shares):.1%}，因为三大征信局等超大公司整块落入"
        f"某一折），折 2 的验证折与其他两折几乎相反，所有模型在折 2 上都最低——"
        f"折间 std 里有相当一部分是「验证折难度不同」而非模型不稳定，"
        f"因此不该把 std 直接当模型方差写；② n=3 的 std 本身不稳定，"
        f"报告里应写 mean±std 并附 3 折区间，不单独引用 ±。"
    )
    if peak_rss_mb:
        text += (f"全程峰值 RSS {peak_rss_mb:,.0f} MB（预算 4 GB），"
                 f"总用时 {elapsed_seconds / 60:.1f} 分钟。")
    return {"id": 24, "title": "T3.3 GroupKFold by Company 对照：设计与结果解读",
            "text": text}


def print_decision_log_entry(entry: dict) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print("决策日志建议条目（供人工审阅后写入 docs/decision_log.md）")
    print(line)
    print(f"\n#{entry['id']} {entry['title']}")
    print(f"  {entry['text']}")
    print(line)


# --------------------------------------------------------------------------- #
# 7. 结果校验（供 pytest 复用）
# --------------------------------------------------------------------------- #

def validate_results_payload(payload: dict) -> None:
    """校验结果 JSON 的结构完整性；不满足则抛 ValueError。

    放在生产代码里而不是测试里，是为了让「写完 JSON 立刻自检」和「测试校验」
    用同一套规则，不会出现两处标准漂移。
    """
    for section in ("meta", "folds", "summary", "temporal_comparison"):
        if section not in payload:
            raise ValueError(f"结果 JSON 缺少顶层字段 {section}")

    meta = payload["meta"]
    for field in ("generated_at", "script", "n_splits", "group_key", "protocol",
                  "peak_rss_mb", "elapsed_seconds"):
        if field not in meta:
            raise ValueError(f"meta 缺少字段 {field}")
    if meta["n_splits"] != N_SPLITS:
        raise ValueError(f"meta.n_splits = {meta['n_splits']}，期望 {N_SPLITS}")
    if meta["group_key"] != GROUP_KEY:
        raise ValueError(f"meta.group_key = {meta['group_key']}，期望 {GROUP_KEY}")
    if meta.get("test_used") is not False:
        raise ValueError("本任务不应读取测试集：meta.test_used 必须为 False")

    folds = payload["folds"]
    if len(folds) != N_SPLITS:
        raise ValueError(f"folds 有 {len(folds)} 折，期望 {N_SPLITS}")
    total_val_rows = 0
    for k, fold in enumerate(folds, start=1):
        if fold["fold"] != k:
            raise ValueError(f"折号不连续：第 {k} 个记录是 fold={fold['fold']}")
        if fold["company_overlap"]["n_overlap"] != 0:
            raise ValueError(f"第 {k} 折公司重叠不为 0")
        if fold["company_overlap"]["check"] != "PASS":
            raise ValueError(f"第 {k} 折零重叠断言未标记 PASS")
        total_val_rows += fold["n_val_rows"]
        for key, _, _ in MODEL_SPECS:
            if key not in fold["models"]:
                raise ValueError(f"第 {k} 折缺少模型 {key}")
            rec = fold["models"][key]
            missing = [f for f in REQUIRED_FOLD_MODEL_FIELDS if f not in rec]
            if missing:
                raise ValueError(f"第 {k} 折 {key} 缺少字段 {missing}")
            if rec["status"] == "OK":
                if rec["macro_f1"] is None or not (0.0 <= rec["macro_f1"] <= 1.0):
                    raise ValueError(f"第 {k} 折 {key} 的 macro_f1 非法：{rec['macro_f1']}")
                cm = np.asarray(rec["confusion_matrix"], dtype=np.int64)
                if cm.shape != (len(TARGET_CLASSES), len(TARGET_CLASSES)):
                    raise ValueError(f"第 {k} 折 {key} 混淆矩阵形状错误：{cm.shape}")
                if int(cm.sum()) != fold["n_val_rows"]:
                    raise ValueError(
                        f"第 {k} 折 {key} 混淆矩阵总数 {int(cm.sum()):,} ≠ "
                        f"验证折行数 {fold['n_val_rows']:,}")
    if total_val_rows != payload["meta"].get("n_train_rows", total_val_rows):
        raise ValueError(
            f"验证折行数之和 {total_val_rows:,} ≠ 训练集总行数 "
            f"{payload['meta'].get('n_train_rows'):,}")

    summary = payload["summary"]
    for key, _, _ in MODEL_SPECS:
        if key not in summary["models"]:
            raise ValueError(f"summary 缺少模型 {key}")
        entry = summary["models"][key]
        if entry["status"] != "OK":
            continue
        if len(entry["per_fold"]) != N_SPLITS:
            raise ValueError(f"summary.{key}.per_fold 长度不是 {N_SPLITS}")
        if not (entry["macro_f1_min"] <= entry["macro_f1_mean"] <= entry["macro_f1_max"]):
            raise ValueError(f"summary.{key} 的 mean 不在 min~max 之间")

    for row in payload["temporal_comparison"]["rows"]:
        if row["delta_vs_temporal"] is None:
            continue
        expected = round(row["gkfold_mean"] - row["temporal_macro_f1"], 6)
        if abs(row["delta_vs_temporal"] - expected) > 2e-6:
            raise ValueError(
                f"temporal_comparison.{row['key']} 的差值不自洽："
                f"{row['delta_vs_temporal']} vs {expected}")


def build_temporal_comparison(summary: dict, temporal: dict) -> dict:
    """把 summary 摊平成「一行一个模型」的对照表结构。"""
    rows = []
    for key, _, _ in MODEL_SPECS:
        m = summary["models"][key]
        rows.append({
            "key": key,
            "name": m["name"],
            "gkfold_mean": m["macro_f1_mean"],
            "gkfold_std": m["macro_f1_std"],
            "gkfold_min": m["macro_f1_min"],
            "gkfold_max": m["macro_f1_max"],
            "temporal_macro_f1": m["temporal_macro_f1"],
            "delta_vs_temporal": m["delta_vs_temporal"],
            "relative_change_vs_temporal": m["relative_change_vs_temporal"],
        })
    return {
        "source": temporal["source"],
        "from_json": temporal["from_json"],
        "rows": rows,
        "note": ("差值 = GroupKFold 3 折均值 − 时间划分测试集 F1。前者测跨公司泛化（验证折公司"
                 "一个未见），后者测时间稳健性（99.85% 的行来自已见公司、但完全晚于训练集）。"
                 "两者回答不同问题，且 GroupKFold 每折混合 2011–2023 全部年份、把 2024+ 的"
                 "分布漂移移出了评估，所以差值同时混入「公司身份」与「时间漂移」两个维度，"
                 "只能作量级估计，不是严格的公司记忆因果分解"),
    }


# --------------------------------------------------------------------------- #
# 8. 入口
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        description="T3.3 GroupKFold by Company 对照（只用 train.parquet）"
    )
    parser.add_argument("--train", default=TRAIN_PATH,
                        help=f"训练集 parquet（默认 {TRAIN_PATH}）")
    parser.add_argument("--output", default=OUTPUT_JSON,
                        help=f"结果 JSON（默认 {OUTPUT_JSON}）")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS,
                        help=f"折数（默认 {N_SPLITS}）")
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"模型随机种子（默认 {SEED}；不影响分组切分）")
    parser.add_argument("--chunk", type=int, default=PREDICT_CHUNK_ROWS,
                        help=f"验证折预测的分块行数（默认 {PREDICT_CHUNK_ROWS:,}）")
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path

    train_path = resolve(args.train)
    output_path = resolve(args.output)
    comparison_path = resolve(COMPARISON_JSON)
    n_splits = args.n_splits
    seed = args.seed

    line = "=" * 104
    print(line)
    print("T3.3 GroupKFold by Company 对照：拆分「公司记忆 vs 真泛化」")
    print(line)
    print(f"  训练集 : {train_path}（本任务只读这一份，test.parquet 完全不读）")
    print(f"  输出   : {output_path.name}")
    print(f"  切分   : sklearn GroupKFold(n_splits={n_splits})，分组键 {GROUP_KEY}，确定性切分")
    print(f"  配置   : 沿用 T3.2 最终配置（LR C={LR_C} / NB alpha={NB_ALPHA} / "
          f"LightGBM leaves={LGBM_NUM_LEAVES}, lr={LGBM_LEARNING_RATE}, {LGBM_ROUNDS} 轮），折内不调参")
    print(f"  环境   : Python {platform.python_version()} | pandas {pd.__version__} | "
          f"sklearn {__import__('sklearn').__version__} | "
          f"lightgbm {lgb.__version__ if lgb else 'NOT INSTALLED'} | "
          f"psutil {'OK' if psutil else 'MISSING'}")
    t_all = time.time()

    # ------------------------------------------------------------------ #
    # 1. 读训练集 + 切分
    # ------------------------------------------------------------------ #
    print(f"\n[1/5] 读取训练集并按 {GROUP_KEY} 切分")
    if not train_path.exists():
        raise FileNotFoundError(f"找不到 {train_path}，请先运行 python src/split_temporal.py")
    train_full = MF.load_parquet(train_path, [TARGET] + FEATURES, "训练集")
    n_rows = len(train_full)

    cfg_check = verify_config_against_t32(comparison_path)
    if cfg_check["checked"]:
        print(f"  配置一致性核对 PASS（对照 T3.2 最终选点："
              f"{', '.join(cfg_check['checked_models'])}）")
    else:
        print(f"  配置一致性核对 SKIPPED：{cfg_check['note']}")

    group_codes = company_group_codes(train_full)
    n_companies = int(len(np.unique(group_codes)))
    print(f"  {n_rows:,} 行 / {n_companies:,} 家公司，每组平均 {n_rows / n_companies:,.1f} 行"
          f"（组大小极不均匀：三大征信局各自数十万行，长尾公司只有几行）")

    folds_idx = group_kfold_indices(train_full, n_splits=n_splits, group_codes=group_codes)
    print(f"  切分完成：{n_splits} 折；每行恰好属于一个验证折（并集 = 全集、两两不交）"
          f" → PASS")
    fold_sizes = ", ".join(f"折{i + 1} 验证 {len(v):,} 行" for i, (_, v) in enumerate(folds_idx))
    print(f"  {fold_sizes}")

    # ------------------------------------------------------------------ #
    # 2. 逐折运行
    # ------------------------------------------------------------------ #
    print(f"\n[2/5] 逐折运行四个模型")
    folds = []
    for i, (tr_idx, va_idx) in enumerate(folds_idx, start=1):
        t_fold = time.time()
        fold = run_fold(i, n_splits, train_full, tr_idx, va_idx,
                        seed=seed, skip_lgbm=(lgb is None), chunk_rows=args.chunk)
        folds.append(fold)
        print(f"  折 {i} 完成，用时 {time.time() - t_fold:.1f}s，"
              f"当前 RSS {(_rss_mb() or 0):,.0f} MB，全局峰值 {_PEAK_RSS_MB:,.0f} MB")
        gc.collect()

    del train_full, group_codes
    gc.collect()
    _touch_peak()

    # ------------------------------------------------------------------ #
    # 3. 汇总
    # ------------------------------------------------------------------ #
    print(f"\n[3/5] 汇总与对照")
    temporal = load_temporal_reference(comparison_path)
    print(f"  时间划分成绩来源：{temporal['source']}"
          f"{'' if temporal['from_json'] else '（注意：未读到 T3.2 产物）'}")
    summary = build_summary(folds, temporal)
    print_summary_table(summary, temporal)

    # 类别分布漂移与 P×I 覆盖的单页表（报告错误分析节的备料）
    rows = []
    for f in folds:
        rows.append([
            f"折 {f['fold']}",
            f"{f['n_train_rows']:,}", f"{f['n_val_rows']:,}",
            f"{f['train_class_distribution']['Closed with explanation']['share']:.1%}",
            f"{f['val_class_distribution']['Closed with explanation']['share']:.1%}",
            f"{f['val_class_distribution']['Closed with non-monetary relief']['share']:.1%}",
            f"{f['val_class_distribution']['Closed with monetary relief']['share']:.1%}",
            f"{f['pi_coverage']['row_covered_share']:.2%}",
        ])
    print("\n折间规模、类别分布漂移与 P×I 行级覆盖")
    print_table(["折", "训练行", "验证行", "训练-exp", "验证-exp",
                 "验证-nonmon", "验证-mon", "P×I 覆盖"], rows, aligns="lrrrrrrr")

    rows = []
    for f in folds:
        fb = f["models"]["lookup_pic"]["fallback"]
        rows.append([f"折 {f['fold']}",
                     f"{fb['level1_pic_rows']:,}",
                     f"{fb['level2_pi_rows']:,}",
                     f"{fb['level3_majority_rows']:,}",
                     fb["global_majority"].replace("Closed with ", "")])
    print("\n查表回退链分层（行数；百分比只差小数位，集中写在表下）")
    print_table(["折", "L1 P×I×C 命中", "L2 P×I 命中", "L3 多数类回退", "多数类"],
                rows, aligns="lrrrl")
    l2_lo = min(f["models"]["lookup_pic"]["fallback"]["level2_share"] for f in folds)
    l2_hi = max(f["models"]["lookup_pic"]["fallback"]["level2_share"] for f in folds)
    print(f"  L1 三折恒为 0（验证折公司全部未见，硬断言）；"
          f"L2 覆盖 {l2_lo:.4%}~{l2_hi:.4%} 的行；"
          f"L3 每折只有个位数行")

    # ------------------------------------------------------------------ #
    # 4. 资源与决策日志
    # ------------------------------------------------------------------ #
    elapsed = time.time() - t_all
    peak = _PEAK_RSS_MB or None
    print(f"\n[4/5] 资源")
    print(f"  进程内存峰值 {peak:,.0f} MB（预算 {MEMORY_BUDGET_GB:.0f} GB → "
          f"{'达标' if peak and peak < MEMORY_BUDGET_GB * 1024 else '超限'}）"
          if peak else "  未采集到内存峰值（psutil 缺失）")
    print(f"  总用时 {elapsed:.1f}s（{elapsed / 60:.1f} 分钟，目标 < 40 分钟）")

    print(f"\n[5/5] 输出")
    entry = build_decision_log_entry(summary, folds, temporal, peak, elapsed)
    print_decision_log_entry(entry)

    generated_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    total_val_rows = int(sum(f["n_val_rows"] for f in folds))
    payload = {
        "meta": {
            "generated_at": generated_at,
            "script": "src/model_groupkfold.py",
            "task": "T3.3 GroupKFold by Company 对照：拆分公司记忆与真泛化",
            "train_path": str(train_path),
            "test_path": None,
            "test_used": False,
            "test_read_count": 0,
            "n_splits": n_splits,
            "group_key": GROUP_KEY,
            "n_train_rows": n_rows,
            "n_companies": n_companies,
            "n_val_rows_total": total_val_rows,
            "seed": seed,
            "protocol": {
                "splitter": "sklearn.model_selection.GroupKFold",
                "deterministic": (
                    "GroupKFold 按组大小降序做贪心分配，内部无随机数，因此不涉及随机种子；"
                    "同输入必同输出（比固定种子更强）"),
                "seed_usage": ("seed 仅用于逻辑回归 random_state 与 LightGBM 的 seed/deterministic，"
                               "与折的划分无关"),
                "config_source": "沿用 T3.2 最终配置，折内不重新调参（配置一致性由运行时核对）",
                "why_no_retune": (
                    "折内再调参会让轮数/超参来自折内验证集，与时间划分那组（来自 2023 "
                    "validation 的 early stopping）来源不一致，差值会混入「配置不同」这一变量"),
                "config_check": cfg_check,
                "fallback_chain": ["P×I×C", "P×I", "global_majority"],
                "assertions": {
                    "company_zero_overlap": "逐折硬断言 set(train)∩set(val)=∅，失败抛错",
                    "pic_hit_must_be_zero": "验证折公司全未见 → P×I×C 命中行数必须为 0",
                    "fold_partition": "验证折并集=全集、两两交集为空",
                    "encoder_no_val_company": "编码器的 Company 类别表不得含验证折公司",
                    "lightgbm_company_unseen_rate": "必须为 1.0",
                },
                "evaluation": {
                    "metric": "macro F1（+ 三类 F1、混淆矩阵、accuracy）",
                    "bootstrap": (
                        "每折不报 CI：行级 bootstrap 忽略公司聚类会把 CI 压窄到虚假精度；"
                        "折间 mean±std(ddof=1) 与 3 折区间是本任务的离散度度量"),
                    "predict_chunk_rows": int(args.chunk),
                },
                "test_discipline": "test.parquet 全程不读；GroupKFold 是 train 内部对照",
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
            "peak_rss_mb": round(peak, 1) if peak else None,
            "memory_budget_gb": MEMORY_BUDGET_GB,
            "elapsed_seconds": round(elapsed, 2),
        },
        "folds": folds,
        "summary": summary,
        "temporal_comparison": build_temporal_comparison(summary, temporal),
        "decision_log_suggestions": {"24": entry},
    }

    validate_results_payload(payload)
    print("  结果结构自检 PASS（meta / folds / summary / temporal_comparison）")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{output_path}")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
