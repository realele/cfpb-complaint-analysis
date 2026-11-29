#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3.5 阶段 A：混合方案（查表 + MultinomialNB 路由）验证。

**本脚本只读 ``data/train.parquet``，绝不读 ``data/test.parquet``。**
测试集留给阶段 B（``src/model_error_analysis.py``）做一次最终确认 + 错误分析，
用途仅限"确认阶段 A 选定的方案"与"分析既有预测"，不据此改任何配置。

被验证的设想
------------
决策日志 #24 里赵伟翔提出：「查表 + ML」混合——已见组合走查表、未见组合回退 ML，
各干擅长的部分。阶段 A 把它拆成两个变体，两个都评估：

V1 组合级
    训练集里见过的 ``Product × Issue × Company`` 组合 → 查表；未见组合 → NB。
    路由键就是查表的键，"见过"的定义与查表命中完全一致（``level == 1``）。
V2 公司级
    训练集里见过的 **公司** → 走查表回退链（P×I×C → P×I → 全局多数类）；
    未见 **公司** 的行 → NB。

两个变体的差别只落在"已见公司 + 未见组合"这一块行上：V1 判给 NB，V2 判给
P×I 查表（或多数类）。这一块有多大、判给谁更准，是两个变体唯一的实质分歧。

两个评估口径
------------
口径一 validation 2023
    sub-train ≤2022 拟合、2023 全年评估。**大多数公司与组合都已见过**，因此
    这个口径天然偏查表——它回答的是"在数据分布稳定、主要公司都在样本里时，
    混合有没有用"。
口径二 GroupKFold by Company（3 折，复用 T3.3 的折结构）
    每折验证集的公司全部未见过。**两个变体在这里都会结构性退化为纯 NB**：
    P×I×C 键里含公司，公司未见 ⇒ 组合必然未见 ⇒ V1 全部路由到 NB；V2 的路由键
    就是公司本身，同样全部路由到 NB。这不是实现缺陷，而是路由规则的定义使然，
    因此这一栏的数字与纯 NB 逐位相同（脚本内用 ``np.array_equal`` 硬断言）。

    写清楚这一点的目的，是防止两种误读：① 把"混合 = NB"读成"混合在跨公司
    场景同样有效"；② 把"混合 = NB"读成"混合没有增益"。它只说明一件事——
    这个设计在跨公司口径下**不可能低于**纯 NB（因为全部回退到它），也**不可能
    高于**它（因为查表一次都没被用到）。口径二对"选哪个变体"没有区分力。

选型规则（任务书原文，逐字实现）
--------------------------------
若混合在 validation 上 ≥ 纯查表，**且**在 GroupKFold 上 ≥ 纯 NB（容差 0.002），
建议混合进阶段四；否则建议纯方案。变体之间取 validation macro F1 更高者，
打平时取 V1（它的路由键就是查表键，不需要额外维护 P×I 表）。

运行::

    python src/model_hybrid.py
    python src/model_hybrid.py --smoke        # 各协议抽样，验证流水线

产出 ``data/hybrid_results.json`` 与终端报告（含决策日志 #26 建议条目）。
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder

# cleaning.py 是清洗规则的唯一实现：FEATURES 的顺序即 one-hot 列序。
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402
import model_full as MF  # noqa: E402
import model_groupkfold as GK  # noqa: E402
import model_pilot as MP  # noqa: E402
from prototype import SHORT_LABELS  # noqa: E402  类别短名与原型/EDA 同源
from report import print_table  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover - requirements.txt 已声明 psutil
    psutil = None

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = "data/train.parquet"
OUTPUT_JSON = "data/hybrid_results.json"


def smoke_path(path: str) -> str:
    """``data/x.json`` → ``data/x_smoke.json``：冒烟产物与正式产物分开放。

    抽样运行的分数按定义就不该被当成结论，一旦覆盖正式产物，下游脚本（阶段 B 读
    ``selected``）会拿冒烟选型去做测试集确认——那是无法接受的污染。
    """
    p = Path(path)
    return str(p.with_name(f"{p.stem}_smoke{p.suffix}"))

# T3.2 的产物：用来核对 NB 在 validation 上的对照点（0.5354），确认本脚本的
# NB 路径与 T3.4 逐位一致。不一致说明口径漂移，必须当场停下。
COMPARISON_JSON = "data/model_comparison.json"

SEED = 42
N_SPLITS = GK.N_SPLITS                 # 3
GROUP_KEY = GK.GROUP_KEY               # Company
NB_ALPHA = GK.NB_ALPHA                 # 0.1
LOOKUP_PIC_KEYS = GK.LOOKUP_PIC_KEYS   # (Product, Issue, Company)
LOOKUP_PI_KEYS = GK.LOOKUP_PI_KEYS     # (Product, Issue)

# 选型规则里的容差（任务书给定）。只用于 GroupKFold 那条"不劣于纯 NB"的判断。
SELECTION_TOLERANCE = 0.002
# 判定"≥"时容忍浮点噪声，不改变规则语义（0.4968 vs 0.49680000001 不该算作更高）。
EPS = 1e-9

# validation 上"公司已见"的行占比的合理性下界。存在的唯一目的是抓 dtype 不匹配：
# 若训练侧与验证侧的公司标签因为 dtype 不同而对不上，mask 会**静默全 False**
# （实测：int 类别 vs 字符串集合的 isin 返回全 False，且不报错）。
# validation 的真实占比远高于这个下界（见运行输出），设 0.5 足够宽松。
MIN_SEEN_COMPANY_SHARE = 0.5

# NB 在 validation 2023 上的对照点（T3.4 A1 的 control：0.53540）。
NB_VALIDATION_REFERENCE = 0.53540
NB_VALIDATION_TOLERANCE = 1e-3

MEMORY_BUDGET_GB = 4.0

SCHEME_KEYS = ("hybrid_v1", "hybrid_v2", "lookup_pic", "naive_bayes")
SCHEME_TITLES = {
    "hybrid_v1": "V1 组合级混合",
    "hybrid_v2": "V2 公司级混合",
    "lookup_pic": "纯 P×I×C 查表",
    "naive_bayes": "纯 MultinomialNB",
}

# 每条方案记录必备的字段。tests/test_model_hybrid.py 用这份清单校验 JSON。
REQUIRED_SCHEME_FIELDS = (
    "key", "name", "n_rows",
    "macro_f1", "accuracy",
    "f1_explanation", "f1_non_monetary", "f1_monetary",
    "per_class", "confusion_matrix", "predicted_share",
    "delta_vs_lookup", "delta_vs_nb",
)

REQUIRED_TOP_KEYS = (
    "meta", "routing_rules", "protocols", "selection", "decision_log_suggestions",
)

_PEAK_RSS_MB = 0.0


# --------------------------------------------------------------------------- #
# 0. 小工具
# --------------------------------------------------------------------------- #

def _rss_mb() -> float | None:
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / 1024 ** 2
    except Exception:  # pragma: no cover
        return None


def _touch_peak() -> float | None:
    global _PEAK_RSS_MB
    mb = _rss_mb()
    if mb is not None:
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, mb)
    return mb


def _absorb_peak(probe) -> None:
    global _PEAK_RSS_MB
    if probe is not None and getattr(probe, "peak_mb", None):
        _PEAK_RSS_MB = max(_PEAK_RSS_MB, probe.peak_mb)


def observed_values(series: pd.Series) -> list:
    """某一列在实际数据里出现过的取值（按码序），不看 dtype 里声明但未出现的类别。

    与 ``model_ablation.observed_categories`` 同一口径：parquet 的 category 表带
    整份文件的类别，``iloc`` 取子表后仍保留；直接拿来当"训练集见过的公司"会让
    路由判定错位（T3.3 踩过同一个坑）。
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        observed = np.unique(codes[codes >= 0])
        return list(series.cat.categories[observed])
    return list(pd.Index(pd.unique(series.dropna())))


# --------------------------------------------------------------------------- #
# 1. 路由规则（纯函数，测试直接钉住）
# --------------------------------------------------------------------------- #

def _unique_key_frame(frame: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    """取 key 列的唯一组合（category dtype 保留，供 merge 回原表）。

    ``drop_duplicates`` 只返回实际出现过的行，不会展开 category 全交叉积
    （P×I×C 的交叉积是 5400 万行，展开必爆内存）。
    """
    return frame[list(keys)].drop_duplicates().reset_index(drop=True)


def lookup_hit_mask(frame: pd.DataFrame, lookup: pd.Series,
                    keys: tuple[str, ...]) -> tuple[np.ndarray, dict]:
    """行级布尔掩码：该行的 key 组合是否出现在查表里。

    实现沿用 ``baseline_temporal.apply_lookup`` 的内存思路——只对唯一组合做
    ``astype(str)`` 与查表，再 merge 回全部行。1100 万行逐行 ``astype(str)``
    会造出 1.1 亿个字符位置的 Python 字符串对象，是这条链上最大的内存陷阱。

    返回 ``(mask, stats)``；stats 里同时给组合层面与行层面的命中率——两者不是
    一回事（少数高频组合能覆盖大量行）。
    """
    uniq = _unique_key_frame(frame, keys)
    uniq_str = uniq.astype(str).replace({"nan": "<missing>"})
    hit = lookup.reindex(pd.MultiIndex.from_frame(uniq_str)).notna().to_numpy(dtype=bool)
    uniq["_hit"] = hit

    merged = frame[list(keys)].merge(uniq, on=list(keys), how="left")
    mask = merged["_hit"].to_numpy()
    if pd.isna(mask).any():
        raise RuntimeError(
            "路由键 merge 后出现空值：唯一组合表未覆盖全部行，请检查键列 dtype"
        )
    mask = mask.astype(bool)

    n_rows = len(frame)
    stats = {
        "keys": list(keys),
        "n_rows": int(n_rows),
        "n_unique_combos": int(len(uniq)),
        "n_hit_combos": int(hit.sum()),
        "combo_hit_share": round(float(hit.mean()), 6) if len(uniq) else None,
        "n_hit_rows": int(mask.sum()),
        "row_hit_share": round(float(mask.sum()) / n_rows, 6) if n_rows else None,
    }
    del uniq, uniq_str, merged
    gc.collect()
    return mask, stats


def lookup_levels(frame: pd.DataFrame, chain: dict, *,
                  expect: dict | None = None) -> tuple[np.ndarray, dict]:
    """查表回退链的逐行层级：1 = P×I×C 命中、2 = P×I 命中、3 = 全局多数类。

    ``chain`` 由 ``model_groupkfold.fit_lookup_chain`` 产出（含 pic / pi 两级表）。
    传入 ``expect``（``apply_lookup_chain`` 的 stats）时做**交叉校验**：两条独立
    实现算出的三级行数必须逐项相等。查表链一旦被谁改过，这里会立刻炸掉，而不是
    让下游拿到一份"看起来正常"的层级统计。
    """
    n = len(frame)
    level = np.full(n, 3, dtype=np.int8)

    pic_mask, pic_stats = lookup_hit_mask(frame, chain["pic"], LOOKUP_PIC_KEYS)
    level[pic_mask] = 1
    del pic_mask
    gc.collect()

    pi_mask, pi_stats = lookup_hit_mask(frame, chain["pi"], LOOKUP_PI_KEYS)
    # 只有 P×I×C 没命中的行才谈得上 P×I 命中（否则层级应停在 1）
    level[(level == 3) & pi_mask] = 2
    del pi_mask
    gc.collect()

    counts = {k: int((level == k).sum()) for k in (1, 2, 3)}
    stats = {
        "n_rows": int(n),
        "level1_pic_rows": counts[1],
        "level2_pi_rows": counts[2],
        "level3_majority_rows": counts[3],
        "level1_share": round(counts[1] / n, 6) if n else None,
        "level2_share": round(counts[2] / n, 6) if n else None,
        "level3_share": round(counts[3] / n, 6) if n else None,
        "pic": pic_stats,
        "pi": pi_stats,
    }
    if expect is not None:
        mismatch = {
            k: (stats[k], expect.get(k))
            for k in ("level1_pic_rows", "level2_pi_rows", "level3_majority_rows")
            if k in expect and int(expect[k]) != int(stats[k])
        }
        if mismatch:
            raise AssertionError(
                f"查表层级与 apply_lookup_chain 的统计不一致：{mismatch}；"
                f"两条实现已经漂移，先查清再继续"
            )
        stats["cross_check_vs_apply_lookup_chain"] = "PASS"
    return level, stats


def seen_company_mask(frame: pd.DataFrame, companies, *,
                      column: str = GROUP_KEY) -> tuple[np.ndarray, dict]:
    """行级掩码：该行公司的取值是否属于 ``companies``（训练集见过的公司）。

    **不直接用 ``Series.isin`` 的原因**：它按 dtype 匹配。实测 int 类别的列配上
    字符串集合会**静默返回全 False**，不报错——路由于是全部倒向 ML 分支，
    "混合"退化成"纯 NB"，而一切指标看起来都正常。这正是 T3.3 那类"静默失效"
    的同族问题，所以这里改成显式比对类别标签 + 码数组索引：

      1. 只对**类别表**（数千项）做 Python 集合比对，O(类别数)；
      2. 再用 ``cat.codes`` 索引回 1100 万行，O(行数) 且没有字符串对象。

    非 category 输入退回 ``astype(str)`` 的常规路径（此时列本身已是 object，
    ``astype(str)`` 只是指针拷贝的代价）。
    """
    known = {str(c) for c in companies}
    series = frame[column]

    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = list(series.cat.categories)
        allowed = np.array([str(c) in known for c in cats], dtype=bool)
        codes = series.cat.codes.to_numpy()
        mask = np.zeros(len(series), dtype=bool)
        valid = codes >= 0
        mask[valid] = allowed[codes[valid]]
    else:
        mask = series.astype(str).isin(known).to_numpy(dtype=bool)

    stats = {
        "column": column,
        "n_known_values": len(known),
        "n_rows": int(len(mask)),
        "n_seen_rows": int(mask.sum()),
        "seen_row_share": round(float(mask.mean()), 6) if len(mask) else None,
    }
    return mask, stats


def route(lookup_pred: np.ndarray, ml_pred: np.ndarray,
          mask: np.ndarray) -> np.ndarray:
    """按掩码取两路预测：mask 为 True 取查表，否则取 ML。

    两个入参都是 int8 类别码，输出同为 int8（``np.where`` 在这里不升位）。
    只做取值不做任何后处理——路由规则本身就是要被单独验证的那一小段逻辑。
    """
    if lookup_pred.shape != ml_pred.shape or lookup_pred.shape != mask.shape:
        raise ValueError(
            f"路由输入形状不一致：lookup {lookup_pred.shape} / ml {ml_pred.shape} "
            f"/ mask {mask.shape}"
        )
    return np.where(mask, lookup_pred, ml_pred).astype(np.int8)


def routing_stats(mask: np.ndarray, level: np.ndarray | None = None,
                  name: str = "") -> dict:
    """路由占比统计，以及"走查表的那些行里，查表自己是怎么回退的"。

    后一半是 V2 的关键证据：公司已见但组合未见时，查表会落到 P×I 或多数类，
    这部分行的质量决定了 V2 与 V1 的差距。
    """
    n = int(len(mask))
    n_lookup = int(mask.sum())
    out = {
        "rule": name,
        "n_rows": n,
        "n_lookup_rows": n_lookup,
        "n_ml_rows": n - n_lookup,
        "lookup_share": round(n_lookup / n, 6) if n else None,
        "ml_share": round((n - n_lookup) / n, 6) if n else None,
        "ml_model": "MultinomialNB",
    }
    if level is not None:
        sub = level[mask]
        counts = np.bincount(sub, minlength=4) if sub.size else np.zeros(4, dtype=int)
        out["lookup_side_levels"] = {
            "level1_pic_rows": int(counts[1]),
            "level2_pi_rows": int(counts[2]),
            "level3_majority_rows": int(counts[3]),
            "level1_share_of_lookup": round(counts[1] / n_lookup, 6) if n_lookup else None,
            "level2_share_of_lookup": round(counts[2] / n_lookup, 6) if n_lookup else None,
            "level3_share_of_lookup": round(counts[3] / n_lookup, 6) if n_lookup else None,
        }
    return out


# --------------------------------------------------------------------------- #
# 2. NB 的折内拟合与预测（只拟合 NB，不拟合 LR）
# --------------------------------------------------------------------------- #

def fit_predict_nb(train_df: pd.DataFrame, val_df: pd.DataFrame, *,
                   alpha: float = NB_ALPHA,
                   chunk_rows: int = MF.PREDICT_CHUNK_ROWS,
                   check_company_leak: bool = False) -> dict:
    """在训练折上拟合 one-hot + MultinomialNB，并在验证折上分块预测。

    为什么不直接用 ``model_groupkfold.fit_predict_linear``：那个函数会顺带拟合
    逻辑回归（本任务不需要），在 3 折 × 2 口径上要多花几分钟纯属浪费。这里只保留
    NB 一路，但**编码器与泄漏断言复用同一套实现**（``GK.assert_encoder_ignores_val_companies``），
    NB 的超参也直接取 ``GK.NB_ALPHA``——与 T3.2/T3.3 的 NB 是同一个模型。

    ``check_company_leak`` 只在 GroupKFold 口径下为 True。时间划分口径下 2023 年
    本来就会出现 ≤2022 没见过的新公司（这正是"公司记忆"能被检验的前提），此时
    公司交集非空是**正常现象**，不能当成泄漏；那里只统计重合家数作为背景信息。
    两个口径的差别写进返回值，避免下游把"交集为 0"误当成普遍要求。
    """
    y_tr = MF.encode_labels_fast(train_df[TARGET])

    with MP.ResourceProbe() as probe_fit:
        t0 = time.perf_counter()
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        encoder.fit(train_df[FEATURES])
        X = encoder.transform(train_df[FEATURES])
        encode_seconds = time.perf_counter() - t0

        if check_company_leak:
            leak = GK.assert_encoder_ignores_val_companies(encoder.categories_, val_df)
            leak["policy"] = "GroupKFold：公司交集必须为 0（硬断言）"
        else:
            train_set = {str(c) for c in observed_values(train_df[GROUP_KEY])}
            val_set = {str(c) for c in observed_values(val_df[GROUP_KEY])}
            overlap = train_set & val_set
            leak = {
                "n_train_companies": len(train_set),
                "n_val_companies": len(val_set),
                "n_overlap": len(overlap),
                "val_company_seen_share": (round(len(overlap) / len(val_set), 6)
                                           if val_set else None),
                "check": "SKIPPED",
                "policy": "时间划分：2023 出现新公司属正常，不作泄漏断言",
            }

        t0 = time.perf_counter()
        model = MultinomialNB(alpha=alpha)
        model.fit(X, y_tr)
        fit_seconds = time.perf_counter() - t0
    _absorb_peak(probe_fit)

    MF.check_class_order(model)
    n_features = int(X.shape[1])
    nnz = int(X.nnz)
    del X
    gc.collect()

    with MP.ResourceProbe() as probe_pred:
        t0 = time.perf_counter()
        pred = MF.predict_codes_one_hot(model, encoder, val_df, chunk_rows=chunk_rows)
        predict_seconds = time.perf_counter() - t0
    _absorb_peak(probe_pred)
    _touch_peak()

    return {
        "pred": pred,
        "fit_seconds": fit_seconds,
        "encode_seconds": encode_seconds,
        "predict_seconds": predict_seconds,
        "peak_memory_mb": round(probe_fit.peak_mb, 1) if probe_fit.peak_mb else None,
        "memory_delta_mb": (round(probe_fit.delta_mb, 1)
                            if probe_fit.delta_mb is not None else None),
        "hyperparameters": {"alpha": alpha, "n_features_one_hot": n_features,
                            "nnz": nnz, "class_weight": None},
        "encoder_leak_check": leak,
    }


# --------------------------------------------------------------------------- #
# 3. 单次评估：四行对比
# --------------------------------------------------------------------------- #

def scheme_record(key: str, pred: np.ndarray, y_true: np.ndarray,
                  refs: dict) -> dict:
    """算一条方案的全套指标，并给出相对两个纯方案的差值。

    ``refs`` 传已算好的 ``{"lookup_pic": f1, "naive_bayes": f1}``——先算纯方案再
    算混合，这样"改进多少"有统一基准，不用二次遍历。
    """
    m = MF.metrics_from_codes(y_true, pred, n_boot=0)
    rec = {
        "key": key,
        "name": SCHEME_TITLES[key],
        "n_rows": int(m["n_rows"]),
        "macro_f1": m["macro_f1"],
        "accuracy": m["accuracy"],
        "f1_explanation": m["f1_explanation"],
        "f1_non_monetary": m["f1_non_monetary"],
        "f1_monetary": m["f1_monetary"],
        "per_class": m["per_class"],
        "confusion_matrix": m["confusion_matrix"],
        "predicted_share": m["predicted_share"],
        "delta_vs_lookup": (round(m["macro_f1"] - refs["lookup_pic"], 6)
                            if refs.get("lookup_pic") is not None else None),
        "delta_vs_nb": (round(m["macro_f1"] - refs["naive_bayes"], 6)
                        if refs.get("naive_bayes") is not None else None),
    }
    return rec


def evaluate_block(train_df: pd.DataFrame, eval_df: pd.DataFrame,
                   y_eval: np.ndarray, *, chain: dict | None = None,
                   nb: dict | None = None, label: str = "",
                   assert_degenerate: bool = False,
                   check_company_leak: bool = False) -> dict:
    """在一个（训练集, 评估集）上跑完四行对比，返回可直接落盘的结果块。

    步骤固定为：建查表链（可选，外部已建则传入）→ 查表链预测 → 逐行层级 →
    NB 拟合预测（可选）→ 两套掩码 → 两个变体 → 四条指标。

    ``assert_degenerate=True`` 时额外硬断言"两个变体都与纯 NB 逐位相同"——这是
    GroupKFold 口径的结构性事实（公司未见 ⇒ 组合必然未见），必须由断言守住而不是
    靠观察；哪天有人改了路由键，这里会立刻失败。
    """
    n_eval = len(eval_df)
    if n_eval != len(y_eval):
        raise ValueError(f"评估集 {n_eval:,} 行与标签 {len(y_eval):,} 个不一致")

    if chain is None:
        chain = GK.fit_lookup_chain(train_df)
    lookup_pred, lookup_stats = GK.apply_lookup_chain(eval_df, chain)

    level, level_stats = lookup_levels(eval_df, chain, expect=lookup_stats)

    if nb is None:
        nb = fit_predict_nb(train_df, eval_df, check_company_leak=check_company_leak)
    nb_pred = nb["pred"]

    pic_mask = level == 1
    companies = observed_values(train_df[GROUP_KEY])
    company_mask, company_stats = seen_company_mask(eval_df, companies)

    v1_pred = route(lookup_pred, nb_pred, pic_mask)
    v2_pred = route(lookup_pred, nb_pred, company_mask)

    routing = {
        "hybrid_v1": routing_stats(pic_mask, level, "P×I×C 已见 → 查表，未见 → NB"),
        "hybrid_v2": routing_stats(company_mask, level, "公司已见 → 查表链，未见 → NB"),
    }
    routing["hybrid_v1"]["mask_source"] = "lookup_levels: level == 1"
    routing["hybrid_v2"]["mask_source"] = f"{GROUP_KEY} ∈ 训练集公司集合"

    if assert_degenerate:
        if int(company_mask.sum()) != 0:
            raise AssertionError(
                f"{label}：验证集出现 {int(company_mask.sum()):,} 行已见公司，"
                f"GroupKFold 的公司零重叠断言失效"
            )
        if int(pic_mask.sum()) != 0:
            raise AssertionError(
                f"{label}：验证集出现 {int(pic_mask.sum()):,} 行 P×I×C 命中，"
                f"公司未见却命中了含公司键的组合，键列逻辑有误"
            )
        if not np.array_equal(v1_pred, nb_pred) or not np.array_equal(v2_pred, nb_pred):
            raise AssertionError(
                f"{label}：路由本应全部落到 NB（掩码全 False），实际预测与纯 NB 不同"
            )
        degenerate = {
            "is_degenerate": True,
            "reason": "验证集公司全部未见 ⇒ P×I×C 键与公司键都不可能命中 ⇒ 两变体全路由到 NB",
            "checks": {"company_mask_all_false": True, "pic_mask_all_false": True,
                       "v1_equals_nb": True, "v2_equals_nb": True},
        }
    else:
        degenerate = {"is_degenerate": False}

    # 先算两个纯方案，混合的 delta 以它们为基准
    metrics_lookup = MF.metrics_from_codes(y_eval, lookup_pred, n_boot=0)
    metrics_nb = MF.metrics_from_codes(y_eval, nb_pred, n_boot=0)
    refs = {"lookup_pic": metrics_lookup["macro_f1"],
            "naive_bayes": metrics_nb["macro_f1"]}

    schemes = [
        scheme_record("hybrid_v1", v1_pred, y_eval, refs),
        scheme_record("hybrid_v2", v2_pred, y_eval, refs),
        scheme_record("lookup_pic", lookup_pred, y_eval,
                      {"lookup_pic": refs["lookup_pic"],
                       "naive_bayes": refs["naive_bayes"]}),
        scheme_record("naive_bayes", nb_pred, y_eval,
                      {"lookup_pic": refs["lookup_pic"],
                       "naive_bayes": refs["naive_bayes"]}),
    ]

    block = {
        "label": label,
        "n_train_rows": int(len(train_df)),
        "n_eval_rows": int(n_eval),
        "class_distribution": class_distribution(y_eval),
        "chain": {
            "n_pic_combos_train": chain["n_pic_combos"],
            "n_pi_combos_train": chain["n_pi_combos"],
            "global_majority": chain["global_majority"],
            "build_seconds": round(chain.get("build_seconds", 0.0), 3),
        },
        "lookup_levels": level_stats,
        "companies": {
            "n_train_companies": len(companies),
            **company_stats,
        },
        "routing": routing,
        "schemes": schemes,
        "degenerate_routing": degenerate,
        "nb_fit": {
            "fit_seconds": round(nb["fit_seconds"], 2),
            "predict_seconds": round(nb["predict_seconds"], 2),
            "hyperparameters": nb["hyperparameters"],
            "encoder_leak_check": nb.get("encoder_leak_check"),
        },
    }
    del lookup_pred, nb_pred, v1_pred, v2_pred, level, pic_mask, company_mask
    gc.collect()
    _touch_peak()
    return block


def class_distribution(y_codes: np.ndarray) -> dict:
    """类别分布（行数与占比），字段名与 T3.3/T3.4 保持一致。"""
    n = len(y_codes)
    out = {}
    for i, cls in enumerate(TARGET_CLASSES):
        k = int((y_codes == i).sum())
        out[cls] = {"n": k, "share": round(k / n, 6) if n else None}
    return out


def summarize_schemes(blocks: list[dict]) -> dict:
    """多折结果的 mean±std（每折一个 block，取其中四条方案）。"""
    out = {}
    for key in SCHEME_KEYS:
        f1s = []
        for b in blocks:
            rec = next(s for s in b["schemes"] if s["key"] == key)
            f1s.append(rec["macro_f1"])
        arr = np.asarray(f1s, dtype=float)
        out[key] = {
            "name": SCHEME_TITLES[key],
            "macro_f1_mean": round(float(arr.mean()), 6),
            "macro_f1_std": round(float(arr.std(ddof=0)), 6),
            "per_fold": [round(float(x), 6) for x in arr],
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
        }
    return out


# --------------------------------------------------------------------------- #
# 4. 两个口径
# --------------------------------------------------------------------------- #

def run_validation(df: pd.DataFrame, *, smoke: bool = False) -> dict:
    """口径一：sub-train ≤2022 拟合，validation 2023 全年评估。"""
    line = "=" * 104
    print(f"\n{line}")
    print("口径一：validation 2023（sub-train ≤2022 拟合；本口径下公司与组合大多已见）")
    print(line)

    sub, val = MF.split_train_internal(df)
    if smoke:
        sub = MP.sample_frame(sub, 120_000, seed=SEED, label="smoke sub-train")
        val = MP.sample_frame(val, 80_000, seed=SEED, label="smoke validation")
        print(f"  冒烟模式：sub-train {len(sub):,} 行 / validation {len(val):,} 行")

    print(f"  sub-train {len(sub):,} 行（≤2022）｜validation {len(val):,} 行（2023 全年）")
    y_val = MF.encode_labels_fast(val[TARGET])
    print("  validation 类别分布：" + "，".join(
        f"{SHORT_LABELS[cls]} {d['share']:.2%}"
        for cls, d in class_distribution(y_val).items()))

    t0 = time.perf_counter()
    block = evaluate_block(sub, val, y_val, label="validation_2023")
    block["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    block["date_range"] = {
        "train_max": str(sub["Date received"].max().date()),
        "eval_min": str(val["Date received"].min().date()),
        "eval_max": str(val["Date received"].max().date()),
    }
    # 训练侧类别分布：#26 要拿它和 validation 对比来解释"为什么多数类猜测在 2023 吃亏"。
    # 不在文字里硬编码 79%，避免数据一变结论还停在旧数字上。
    block["train_class_distribution"] = class_distribution(
        MF.encode_labels_fast(sub[TARGET]))
    return block


def run_group_kfold(df: pd.DataFrame, *, smoke: bool = False) -> dict:
    """口径二：GroupKFold by Company 3 折，折结构与 T3.3 完全一致。"""
    line = "=" * 104
    print(f"\n{line}")
    print(f"口径二：GroupKFold by {GROUP_KEY}（{N_SPLITS} 折；每折验证集公司全部未见）")
    print(line)

    folds = GK.group_kfold_indices(df, n_splits=N_SPLITS)
    blocks = []
    for i, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n  第 {i}/{len(folds)} 折")
        train_df = GK.subset_with_observed_categories(df, train_idx)
        val_df = GK.subset_with_observed_categories(df, val_idx)
        overlap = GK.assert_no_company_overlap(train_df, val_df, fold=i)
        print(f"    训练 {len(train_df):,} 行 / 验证 {len(val_df):,} 行｜"
              f"公司 {overlap['n_train_companies']:,} vs {overlap['n_val_companies']:,}，"
              f"交集 {overlap['n_overlap']} → {overlap['check']}")

        if smoke:
            train_df = MP.sample_frame(train_df, 120_000, seed=SEED, label="smoke train")
            val_df = MP.sample_frame(val_df, 60_000, seed=SEED, label="smoke val")

        y_val = MF.encode_labels_fast(val_df[TARGET])
        t0 = time.perf_counter()
        block = evaluate_block(train_df, val_df, y_val, label=f"groupkfold_fold{i}",
                               assert_degenerate=True, check_company_leak=True)
        block["fold"] = i
        block["company_overlap"] = overlap
        block["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
        blocks.append(block)
        print(f"    → V1 {fmt(block['schemes'][0]['macro_f1'])}｜"
              f"V2 {fmt(block['schemes'][1]['macro_f1'])}｜"
              f"查表 {fmt(block['schemes'][2]['macro_f1'])}｜"
              f"NB {fmt(block['schemes'][3]['macro_f1'])}"
              f"（路由：查表 {block['routing']['hybrid_v2']['lookup_share']:.2%}）")
        del train_df, val_df, y_val
        gc.collect()

    return {
        "n_splits": N_SPLITS,
        "group_key": GROUP_KEY,
        "splitter": "sklearn GroupKFold（按组大小降序贪心分配，无随机数）",
        "folds": blocks,
        "summary": summarize_schemes(blocks),
    }


# --------------------------------------------------------------------------- #
# 5. 选型
# --------------------------------------------------------------------------- #

def select_scheme(validation: dict, group_kfold: dict,
                  tolerance: float = SELECTION_TOLERANCE) -> dict:
    """按任务书规则判定"进阶段四的是混合还是纯方案"，并指定用哪个变体。

    规则：混合在 validation 上 ≥ 纯查表，且 GroupKFold 上 ≥ 纯 NB（容差 tolerance）。
    变体选择：validation macro F1 更高者；打平取 V1。

    注意 GroupKFold 那一条在本设计下是**退化的**（两变体与 NB 逐位相同，差值恒为 0），
    所以它对"选哪个变体"没有区分力，只能证明"不会低于 NB"。这一点在返回值里用
    ``note`` 明说，避免被当成"混合在跨公司场景同样有效"的证据。
    """
    val = {s["key"]: s for s in validation["schemes"]}
    gk = group_kfold["summary"]

    v1_val = val["hybrid_v1"]["macro_f1"]
    v2_val = val["hybrid_v2"]["macro_f1"]
    best_key = "hybrid_v1" if v1_val >= v2_val else "hybrid_v2"
    best_val = max(v1_val, v2_val)

    lookup_val = val["lookup_pic"]["macro_f1"]
    nb_val = val["naive_bayes"]["macro_f1"]
    nb_gk = gk["naive_bayes"]["macro_f1_mean"]
    best_gk = gk[best_key]["macro_f1_mean"]

    checks = {
        "validation_hybrid_ge_lookup": {
            "hybrid": best_val, "lookup": lookup_val,
            "margin": round(best_val - lookup_val, 6),
            "threshold": 0.0,
            "pass": bool(best_val >= lookup_val - EPS),
        },
        "groupkfold_hybrid_ge_nb": {
            "hybrid": best_gk, "nb": nb_gk,
            "margin": round(best_gk - nb_gk, 6),
            "threshold": -tolerance,
            "pass": bool(best_gk >= nb_gk - tolerance),
        },
    }
    accept = all(c["pass"] for c in checks.values())

    # 「纯方案是否在两个口径上都不劣于混合」——这条不在任务书的规则里，但必须算：
    # 规则只要求混合不劣于各口径**对应的**那个纯方案（validation 比查表、GroupKFold
    # 比 NB），并不要求它不劣于**最强的**纯方案。若某个纯方案在两个口径上都 ≥ 混合，
    # 那么按规则仍会选混合，但它其实被一个更简单的方案支配——这种情况不写出来，
    # #26 的结论就会显得比证据支持的要强。
    val_scores = {k: val[k]["macro_f1"] for k in SCHEME_KEYS}
    gk_scores = {k: gk[k]["macro_f1_mean"] for k in SCHEME_KEYS}
    dominators = [
        {"key": k, "validation": val_scores[k], "group_kfold": gk_scores[k],
         "validation_margin": round(val_scores[k] - best_val, 6),
         "groupkfold_margin": round(gk_scores[k] - best_gk, 6)}
        for k in ("lookup_pic", "naive_bayes")
        if val_scores[k] >= best_val - EPS and gk_scores[k] >= best_gk - EPS
    ]

    return {
        "rule": ("混合在 validation 上 ≥ 纯查表，且在 GroupKFold 上 ≥ 纯 NB"
                 f"（容差 {tolerance}）→ 建议混合；否则建议纯方案"),
        "selected": best_key if accept else (
            "naive_bayes" if nb_gk > gk["lookup_pic"]["macro_f1_mean"] else "lookup_pic"
        ),
        "selected_variant": best_key if accept else None,
        "decision": "hybrid" if accept else "pure",
        "variant_comparison_validation": {
            "hybrid_v1": v1_val, "hybrid_v2": v2_val,
            "winner": best_key, "margin": round(abs(v1_val - v2_val), 6),
        },
        "checks": checks,
        "validation_ranking": sorted(val_scores, key=val_scores.get, reverse=True),
        "groupkfold_ranking": sorted(gk_scores, key=gk_scores.get, reverse=True),
        "dominated_by_pure_scheme": dominators,
        "groupkfold_check_is_degenerate": True,
        "note": ("GroupKFold 一栏中两个变体与纯 NB 逐位相同（掩码全 False，路由规则决定），"
                 "差值恒为 0，因此这条检查只能证明「混合不会低于 NB」，不能证明"
                 "「混合在跨公司场景同样有效」；变体之间的真实区分力只来自 validation，"
                 "而 validation 天然偏查表。混合方案的外部效度由阶段 B 的测试集确认。"),
    }


# --------------------------------------------------------------------------- #
# 6. 输出
# --------------------------------------------------------------------------- #

def fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.4f}"


def print_scheme_table(block: dict, title: str, note: str | None = None) -> None:
    """四行对比表：macro F1、三类 F1、相对两个纯方案的差值。"""
    rows = []
    for s in block["schemes"]:
        rows.append([
            s["name"],
            f"{s['macro_f1']:.4f}",
            f"{s['f1_explanation']:.4f}",
            f"{s['f1_non_monetary']:.4f}",
            f"{s['f1_monetary']:.4f}",
            f"{s['delta_vs_lookup']:+.4f}" if s["key"].startswith("hybrid") else "—",
            f"{s['delta_vs_nb']:+.4f}" if s["key"].startswith("hybrid") else "—",
        ])
    print(f"\n{title}")
    print_table(["方案", "macro F1", "exp F1", "non-mon F1", "mon F1",
                 "Δ vs 查表", "Δ vs NB"], rows, aligns="lrrrrrr")
    if note:
        print(f"  {note}")


def print_routing(block: dict) -> None:
    """路由统计表：这是"系统行为"的一手数据。"""
    rows = []
    for key in ("hybrid_v1", "hybrid_v2"):
        r = block["routing"][key]
        lv = r.get("lookup_side_levels") or {}
        rows.append([
            SCHEME_TITLES[key],
            f"{r['n_lookup_rows']:,}（{r['lookup_share']:.2%}）",
            f"{r['n_ml_rows']:,}（{r['ml_share']:.2%}）",
            f"{lv.get('level1_share_of_lookup', 0):.2%}" if lv else "-",
            f"{lv.get('level2_share_of_lookup', 0):.2%}" if lv else "-",
            f"{lv.get('level3_share_of_lookup', 0):.2%}" if lv else "-",
        ])
    print(f"\n路由统计（共 {block['n_eval_rows']:,} 行）")
    print_table(["方案", "走查表", "走 NB", "查表侧 L1 P×I×C", "查表侧 L2 P×I",
                 "查表侧 L3 多数类"], rows, aligns="lrrrrr")


def build_decision_log_entry(payload: dict) -> dict:
    """决策日志 #26 的建议文本（由结果动态生成，不写死任何数字）。"""
    val = payload["protocols"]["validation"]
    gk = payload["protocols"]["group_kfold"]
    sel = payload["selection"]

    val_by = {s["key"]: s for s in val["schemes"]}
    gk_s = gk["summary"]

    def v(k):
        return fmt(val_by[k]["macro_f1"])

    def g(k):
        s = gk_s[k]
        return f"{s['macro_f1_mean']:.4f}±{s['macro_f1_std']:.4f}"

    chosen = SCHEME_TITLES[sel["selected"]] if sel["selected"] in SCHEME_TITLES else sel["selected"]
    margin_txt = sel["checks"]["validation_hybrid_ge_lookup"]["margin"]
    route_v1 = val["routing"]["hybrid_v1"]
    route_v2 = val["routing"]["hybrid_v2"]

    expl_key = TARGET_CLASSES[0]
    val_expl = val["class_distribution"][expl_key]["share"]
    train_expl = ((val.get("train_class_distribution") or {})
                  .get(expl_key, {}).get("share"))
    train_expl = 0.0 if train_expl is None else train_expl
    v2_gain = val_by["hybrid_v2"]["macro_f1"] - val_by["lookup_pic"]["macro_f1"]

    decision_txt = (
        f"选 {chosen}进阶段四。" if sel["decision"] == "hybrid"
        else f"选纯方案（{chosen}）进阶段四，混合方案不入选。"
    )

    rank_txt = "、".join(
        f"{SCHEME_TITLES[k]} {val_by[k]['macro_f1']:.4f}" for k in sel["validation_ranking"]
    )
    dominance_txt = ""
    if sel["dominated_by_pure_scheme"]:
        dom = sel["dominated_by_pure_scheme"][0]
        dominance_txt = (
            f"但必须同时指出一件对结论强度不利的事实：validation 排行榜是 {rank_txt}，"
            f"混合并没有排在第一位。{SCHEME_TITLES[dom['key']]} 在两个口径上都不劣于混合"
            f"（validation 差 {dom['validation_margin']:+.4f}，GroupKFold 差 "
            f"{dom['groupkfold_margin']:+.4f}），也就是说混合被一个更简单的纯方案支配。"
            f"规则之所以仍判定为混合，是因为它比的是「各口径对应的那个纯方案」"
            f"（validation 比查表、GroupKFold 比 NB），而不是「最强的纯方案」——"
            f"这个差别必须写明，否则结论会比证据支持的更强。"
        )

    text = (
        f"{decision_txt}"
        f"判定按下述规则逐条执行：混合在 validation 上 ≥ 纯查表、且在 GroupKFold 上 ≥ "
        f"纯 NB（容差 {SELECTION_TOLERANCE}）；变体取 validation 更高者（打平取 V1）。"
        f"阶段 A 全程只读 train.parquet（sub-train/validation 时间切分 + GroupKFold "
        f"by Company {gk['n_splits']} 折），test.parquet 未读。"
        f"口径一（validation 2023，{val['n_eval_rows']:,} 行，公司与组合大多已见）："
        f"V1 {v('hybrid_v1')}、V2 {v('hybrid_v2')}、纯查表 {v('lookup_pic')}、"
        f"纯 NB {v('naive_bayes')}。"
        f"混合相对查表的差值 {margin_txt:+.4f}；V1 与 V2 相差 "
        f"{sel['variant_comparison_validation']['margin']:.4f}，"
        f"原因是两者的回退对象不同：V1 把 {route_v1['ml_share']:.2%} 的行交给 NB，"
        f"V2 只交 {route_v2['ml_share']:.2%}、其余 {route_v2['lookup_share']:.2%} 仍走查表链；"
        f"而查表链在「公司已见、组合未见」时只能落到 P×I 或全局多数类，"
        f"V2 的查表侧有 "
        f"{(route_v2.get('lookup_side_levels') or {}).get('level3_share_of_lookup', 0):.2%}"
        f" 的行最终是多数类猜测。"
        f"validation 的 explanation 占比 {val_expl:.1%}、训练期 {train_expl:.1%}，"
        f"多数类猜测在这一年格外吃亏——这正是 V2 相对纯查表几乎没改善"
        f"（{v2_gain:+.4f}）、而 V1 有 {margin_txt:+.4f} 的原因。"
        + dominance_txt +
        f"口径二（GroupKFold {gk['n_splits']} 折）：V1 {g('hybrid_v1')}、"
        f"V2 {g('hybrid_v2')}、查表 {g('lookup_pic')}、NB {g('naive_bayes')}。"
        f"这里的两个 0.0000 差值不是巧合：每折验证集公司全部未见，P×I×C 键含公司键、"
        f"公司级路由键就是公司本身，两套掩码必然全 False，混合结构性退化为纯 NB"
        f"（脚本内用 np.array_equal 逐位断言）。所以这一栏只能证明「混合不会低于 NB」，"
        f"不能证明「混合在跨公司场景有效」，也不能用来区分 V1/V2。"
        f"必须同时记录三点：① validation 天然偏查表（绝大多数公司已在训练集里），"
        f"它的优势不能外推到 2024+ 的新公司；② V2 比 V1 多维护一张 P×I 表，"
        f"若两者分数差距小于 0.002，工程上应选 V1；③ 混合的复杂度成本是"
        f"「两套模型 + 一套路由键表」，最终是否值得由阶段 B 的测试集确认结果决定。"
    )
    return {
        "id": 26,
        "title": "混合方案（查表 + NB 路由）选型结论",
        "options": ("A. 纯查表（测试集分数最高）；B. 纯 NB（GroupKFold 最强）；"
                    "C. 混合，两个变体：V1 组合级 / V2 公司级"),
        "decision": decision_txt,
        "text": text,
        "selected": sel["selected"],
        "rule": sel["rule"],
        "checks": sel["checks"],
    }


def print_decision_log_entry(entry: dict) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print(f"决策日志建议条目 #{entry['id']}：{entry['title']}")
    print(line)
    print(f"  选项：{entry['options']}")
    print(f"  结论：{entry['decision']}")
    print()
    for para in wrap_cn(entry["text"], 100):
        print("  " + para)


def wrap_cn(text: str, width: int) -> list[str]:
    """按显示宽度粗分段落（中文按 2 列），只为终端可读，不影响 JSON 内容。"""
    from report import disp_width

    lines, cur, cur_w = [], "", 0
    for ch in text:
        w = disp_width(ch)
        if cur_w + w > width and cur:
            lines.append(cur)
            cur, cur_w = "", 0
        cur += ch
        cur_w += w
    if cur:
        lines.append(cur)
    return lines


# --------------------------------------------------------------------------- #
# 7. 自检
# --------------------------------------------------------------------------- #

def validate_results_payload(payload: dict) -> None:
    """结构自检：写盘前把契约钉死，避免下游读到半成品 JSON。"""
    if not isinstance(payload, dict):
        raise ValueError("结果负载必须是 dict")
    missing = [k for k in REQUIRED_TOP_KEYS if k not in payload]
    if missing:
        raise ValueError(f"缺少顶层字段：{missing}")

    meta = payload["meta"]
    if meta.get("test_used") is not False:
        raise ValueError(f"阶段 A 不得使用测试集，meta.test_used={meta.get('test_used')}")
    if int(meta.get("test_read_count", -1)) != 0:
        raise ValueError("阶段 A 的 test_read_count 必须为 0")

    for name in ("validation", "group_kfold"):
        block = payload["protocols"].get(name)
        if not block:
            raise ValueError(f"protocols.{name} 缺失")

    val = payload["protocols"]["validation"]
    if len(val["schemes"]) != len(SCHEME_KEYS):
        raise ValueError(f"validation 应有 {len(SCHEME_KEYS)} 条方案，"
                         f"实际 {len(val['schemes'])}")
    if [s["key"] for s in val["schemes"]] != list(SCHEME_KEYS):
        raise ValueError("validation 方案顺序/键名不符合预期")
    for s in val["schemes"]:
        miss = [k for k in REQUIRED_SCHEME_FIELDS if k not in s]
        if miss:
            raise ValueError(f"方案 {s.get('key')} 缺字段 {miss}")
        if s["n_rows"] != val["n_eval_rows"]:
            raise ValueError(f"方案 {s['key']} 行数 {s['n_rows']:,} 与协议行数 "
                             f"{val['n_eval_rows']:,} 不一致")

    gk = payload["protocols"]["group_kfold"]
    if len(gk["folds"]) != N_SPLITS:
        raise ValueError(f"GroupKFold 应为 {N_SPLITS} 折，实际 {len(gk['folds'])}")
    for b in gk["folds"]:
        if not b["degenerate_routing"]["is_degenerate"]:
            raise ValueError(f"{b['label']}：混合未按预期退化，路由键或折结构有问题")
        if len(b["schemes"]) != len(SCHEME_KEYS):
            raise ValueError(f"{b['label']}：方案数不足")
    for key in SCHEME_KEYS:
        if key not in gk["summary"]:
            raise ValueError(f"GroupKFold summary 缺 {key}")
        if len(gk["summary"][key]["per_fold"]) != N_SPLITS:
            raise ValueError(f"{key} 的逐折结果数与折数不一致")

    sel = payload["selection"]
    for k in ("selected", "decision", "checks", "rule"):
        if k not in sel:
            raise ValueError(f"selection 缺 {k}")
    if sel["decision"] == "hybrid" and sel["selected"] not in ("hybrid_v1", "hybrid_v2"):
        raise ValueError("选混合时 selected 必须是某个混合变体")
    if sel["decision"] == "pure" and sel["selected"] not in ("lookup_pic", "naive_bayes"):
        raise ValueError("选纯方案时 selected 必须是 lookup_pic 或 naive_bayes")


# --------------------------------------------------------------------------- #
# 8. 主流程
# --------------------------------------------------------------------------- #

def build_meta(*, smoke: bool, elapsed: float, n_train: int) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "script": "src/model_hybrid.py",
        "task": "T3.5 阶段 A：混合方案验证",
        "protocol": ("只读 train.parquet；口径一 = sub-train ≤2022 / validation 2023；"
                     "口径二 = GroupKFold by Company 3 折（复用 T3.3 折结构）"),
        "test_used": False,
        "test_read_count": 0,
        "test_note": "阶段 B（src/model_error_analysis.py）才读 test.parquet，本脚本不读",
        "smoke": bool(smoke),
        "seed": SEED,
        "features": list(FEATURES),
        "target": TARGET,
        "target_classes": list(TARGET_CLASSES),
        "n_train_rows": int(n_train),
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "peak_rss_mb": round(_PEAK_RSS_MB, 1) if _PEAK_RSS_MB else None,
        "memory_budget_gb": MEMORY_BUDGET_GB,
        "elapsed_seconds": round(elapsed, 1),
    }


def build_routing_rules_block() -> dict:
    return {
        "hybrid_v1": {
            "name": "组合级混合",
            "lookup_when": f"训练集见过 {' × '.join(LOOKUP_PIC_KEYS)} 组合（查表 level == 1）",
            "ml_when": "否则",
            "ml_model": "MultinomialNB(alpha=0.1)",
            "keys_maintained": ["Product", "Issue", "Company"],
        },
        "hybrid_v2": {
            "name": "公司级混合",
            "lookup_when": f"训练集见过 {GROUP_KEY}（走 P×I×C → P×I → 全局多数类 回退链）",
            "ml_when": f"否则（{GROUP_KEY} 未见）",
            "ml_model": "MultinomialNB(alpha=0.1)",
            "keys_maintained": ["Product", "Issue", "Company (公司集合)"],
        },
        "note": ("两个变体只在「已见公司 + 未见组合」这一块行上分歧：V1 判给 NB，"
                 "V2 判给 P×I 查表或多数类"),
    }


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:  # pragma: no cover
        pass

    parser = argparse.ArgumentParser(description="T3.5 阶段 A：混合方案验证")
    parser.add_argument("--smoke", action="store_true", help="抽样冒烟，验证流水线")
    parser.add_argument("--output", default=None,
                        help=f"结果 JSON 路径（默认正式运行 {OUTPUT_JSON}，"
                             f"冒烟运行 {smoke_path(OUTPUT_JSON)}）")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = smoke_path(OUTPUT_JSON) if args.smoke else OUTPUT_JSON

    t_all = time.perf_counter()
    line = "=" * 104
    print(line)
    print("T3.5 阶段 A：混合方案（查表 + NB 路由）验证")
    print(line)
    print(f"  协议   : 只读 train.parquet，test.parquet 全程不读（阶段 B 才读）")
    print(f"  变体   : V1 组合级（已见 P×I×C → 查表）/ V2 公司级（已见公司 → 查表链）")
    print(f"  口径   : 一 = validation 2023；二 = GroupKFold by Company {N_SPLITS} 折")
    print(f"  环境   : Python {platform.python_version()} | pandas {pd.__version__} | "
          f"sklearn {__import__('sklearn').__version__} | "
          f"psutil {'OK' if psutil else 'MISSING'}")

    path = PROJECT_ROOT / TRAIN_PATH
    df = MF.load_parquet(path, ["Date received", TARGET] + FEATURES, "训练集")
    n_train = len(df)

    validation = run_validation(df, smoke=args.smoke)

    # 口径一致性硬核对：NB 的 validation 成绩必须与 T3.4 记录一致，否则说明
    # 编码器或超参漂移，后面所有比较都失去意义。冒烟模式抽样后必然对不上，
    # 因此只在正式运行时当作硬门禁。
    nb_val = next(s for s in validation["schemes"] if s["key"] == "naive_bayes")["macro_f1"]
    diff = abs(nb_val - NB_VALIDATION_REFERENCE)
    status = "SKIPPED" if args.smoke else ("PASS" if diff <= NB_VALIDATION_TOLERANCE else "FAIL")
    print(f"\n  对照点核对：NB validation macro F1 {nb_val:.5f} vs T3.4 记录 "
          f"{NB_VALIDATION_REFERENCE:.5f}（差 {diff:.6f}，容差 {NB_VALIDATION_TOLERANCE}）"
          f" → {status}")
    if status == "FAIL":
        raise RuntimeError(
            f"NB 在 validation 上的成绩与 T3.4 记录相差 {diff:.6f}，超过容差 "
            f"{NB_VALIDATION_TOLERANCE}：本脚本的 NB 路径与既有口径已经不一致"
        )
    control_check = {"nb_validation": nb_val,
                     "reference": NB_VALIDATION_REFERENCE,
                     "abs_diff": round(diff, 6),
                     "tolerance": NB_VALIDATION_TOLERANCE,
                     "status": status,
                     "note": "冒烟模式抽样运行，不作门禁" if args.smoke else "正式运行硬门禁"}

    seen_share = validation["companies"]["seen_row_share"]
    print(f"  validation 公司已见行占比：{seen_share:.2%}"
          f"（下界 {MIN_SEEN_COMPANY_SHARE:.0%}，用于捕捉路由键 dtype 失配）")
    if seen_share is None or seen_share < MIN_SEEN_COMPANY_SHARE:
        raise RuntimeError(
            f"validation 公司已见行占比仅 {seen_share}：极可能是路由键的 dtype 失配"
            f"使掩码静默全 False（见 seen_company_mask 的说明）"
        )

    print_scheme_table(
        validation, "口径一结果（validation 2023 全年）",
        note=("Δ 列只对混合方案有意义；纯方案以自身为基准。"
              "本口径下绝大多数公司与组合都已见，因此天然偏查表。"))
    print_routing(validation)

    group_kfold = run_group_kfold(df, smoke=args.smoke)

    print(f"\n口径二结果（GroupKFold by Company {N_SPLITS} 折，macro F1 mean±std）")
    rows = []
    for key in SCHEME_KEYS:
        s = group_kfold["summary"][key]
        rows.append([s["name"], f"{s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f}",
                     f"{s['min']:.4f} ~ {s['max']:.4f}",
                     " / ".join(f"{x:.4f}" for x in s["per_fold"])])
    print_table(["方案", "mean ± std", "区间", "逐折"], rows, aligns="lrrl")
    print("  注：V1/V2 的数值与纯 NB 逐位相同——验证集公司全部未见，两套路由掩码必然全 False，"
          "混合结构性退化为纯 NB（已用 np.array_equal 断言）。")

    selection = select_scheme(validation, group_kfold)

    print(f"\n{'-' * 104}")
    print("选型判定")
    c1 = selection["checks"]["validation_hybrid_ge_lookup"]
    c2 = selection["checks"]["groupkfold_hybrid_ge_nb"]
    print(f"  ① validation 混合 ≥ 纯查表：{c1['hybrid']:.4f} vs {c1['lookup']:.4f}"
          f"（差 {c1['margin']:+.4f}，阈值 ≥ 0）→ {'PASS' if c1['pass'] else 'FAIL'}")
    print(f"  ② GroupKFold 混合 ≥ 纯 NB：{c2['hybrid']:.4f} vs {c2['nb']:.4f}"
          f"（差 {c2['margin']:+.4f}，阈值 ≥ -{SELECTION_TOLERANCE}）"
          f"→ {'PASS' if c2['pass'] else 'FAIL'}（该检查退化，仅证明不劣于 NB）")
    print(f"  变体选择：V1 {selection['variant_comparison_validation']['hybrid_v1']:.4f} vs "
          f"V2 {selection['variant_comparison_validation']['hybrid_v2']:.4f}"
          f" → {SCHEME_TITLES[selection['selected_variant']] if selection['selected_variant'] else '—'}")
    print("  validation 排行：" + " ＞ ".join(
        f"{SCHEME_TITLES[k]} {next(s['macro_f1'] for s in validation['schemes'] if s['key'] == k):.4f}"
        for k in selection["validation_ranking"]))
    for dom in selection["dominated_by_pure_scheme"]:
        print(f"  注意：{SCHEME_TITLES[dom['key']]} 在两个口径上都不劣于混合"
              f"（validation {dom['validation_margin']:+.4f}，"
              f"GroupKFold {dom['groupkfold_margin']:+.4f}）→ 混合被纯方案支配")
    print(f"  结论：{'建议混合进阶段四' if selection['decision'] == 'hybrid' else '建议纯方案进阶段四'}"
          f"（{SCHEME_TITLES.get(selection['selected'], selection['selected'])}）")

    elapsed = time.perf_counter() - t_all
    payload = {
        "meta": {**build_meta(smoke=args.smoke, elapsed=elapsed, n_train=n_train),
                 "control_verification": control_check,
                 "seen_company_share_check": {
                     "validation_seen_row_share": seen_share,
                     "lower_bound": MIN_SEEN_COMPANY_SHARE,
                     "status": "PASS",
                 }},
        "routing_rules": build_routing_rules_block(),
        "protocols": {"validation": validation, "group_kfold": group_kfold},
        "selection": selection,
        "decision_log_suggestions": {},
    }
    payload["decision_log_suggestions"]["26"] = build_decision_log_entry(payload)
    validate_results_payload(payload)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    size_kb = out.stat().st_size / 1024
    print(f"\n结果已写出：{out}（{size_kb:,.1f} KB）")
    print(f"峰值内存 {_PEAK_RSS_MB:,.0f} MB（预算 {MEMORY_BUDGET_GB:.0f} GB）｜"
          f"总用时 {elapsed / 60:.1f} 分钟")

    print_decision_log_entry(payload["decision_log_suggestions"]["26"])
    print(f"\n{line}")
    print("阶段 A 完成。阶段 B（测试集最终确认 + 错误分析）见 src/model_error_analysis.py")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
