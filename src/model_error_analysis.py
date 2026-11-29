#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3.5 阶段 B：测试集最终确认 + 错误分析（阶段三收官）。

**本脚本读 ``data/test.parquet``，这是阶段三第二次、也是最后一次使用测试集。**
用途只有两个，且都写进 JSON 的 meta：

  1. 对阶段 A 选定的方案做**一次**确认评估（macro F1 + 多项分布 Bootstrap CI）；
  2. 错误分析——分析既有预测，**不据此改任何配置、不回头挑模型**。

``meta`` 里显式记 ``test_used: true``、``test_use_count: 2``、用途与"未用于调参
或选型"的声明。选型在阶段 A 完成（只用 train），本脚本对选型结果只读不改：脚本
启动时从 ``data/hybrid_results.json`` 读 ``selection.selected``，若文件缺失则报错
而不是自己猜一个方案——否则"确认评估"就变成了"在测试集上选型"。

方案口径
--------
最终确认的四条预测序列固定为：纯 P×I×C 查表、纯 MultinomialNB、LightGBM、
**阶段 A 选定的方案**（混合 V1/V2 或某个纯方案）。四条都在全量 train 上重拟合，
配置与 T3.2 逐项一致（读 ``data/model_comparison.json`` 核对超参）。

错误分析四件事
--------------
1. **失败分类法**：按混淆矩阵的六个非对角格子归类，给出行数与"占该类真实样本的
   比例"。同一套格子对四条预测序列各算一遍，才能看出"错误结构是否随模型变化"。
2. **子组分析**（选定方案）：按 Product（前 8 类 + 其他）、公司是否训练集已见、
   测试年份三组切分。子组行数加总必须等于测试集总行数（自检里钉住）。
3. **不一致案例**：从「查表与 NB 预测不一致」且「恰好一个正确」的行中，按
   (真实类别 × 谁对) 分层抽 30 行导出 CSV，供赵伟翔与周恒毅双盲判读。
4. **monetary 专项**：四条序列在 monetary 上的 precision/recall，结合格子数据
   回答"金钱救济为什么难"。

最后把证据归到 数据 / 表示 / 优化 / 任务歧义 四类，每类至少一条带数字的证据，
输出为决策日志 #27 的建议条目。

运行::

    python src/model_error_analysis.py
    python src/model_error_analysis.py --smoke     # 抽样冒烟，验证流水线

产出 ``data/error_analysis_results.json``、``data/disagreement_cases.csv``
与终端完整报告（含 #27 建议）。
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

from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402
import baseline_temporal as BT  # noqa: E402
import model_full as MF  # noqa: E402
import model_groupkfold as GK  # noqa: E402
import model_hybrid as HY  # noqa: E402
import model_pilot as MP  # noqa: E402
from prototype import SHORT_LABELS  # noqa: E402
from report import print_table  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = "data/train.parquet"
TEST_PATH = "data/test.parquet"
OUTPUT_JSON = "data/error_analysis_results.json"
DISAGREEMENT_CSV = "data/disagreement_cases.csv"
# 阶段 A 的产物：选型结论从这里读，不在本脚本里重新选。
HYBRID_JSON = "data/hybrid_results.json"
# T3.2 的产物：并排对照与超参来源。
COMPARISON_JSON = "data/model_comparison.json"

SEED = 42
N_BOOTSTRAP = MF.N_BOOTSTRAP              # 1000
NB_ALPHA = GK.NB_ALPHA                    # 0.1
LGBM_ROUNDS = GK.LGBM_ROUNDS              # 94（T3.2 的 best_iteration）
CLASS_WEIGHT = GK.CLASS_WEIGHT

N_TEST_ROWS_REFERENCE = MF.N_TEST_ROWS_REFERENCE   # 11,160,958
N_DISAGREEMENT_CASES = 30
TOP_N_PRODUCTS = 8

# 与 T3.2 复现的容差。同一份 train、同一份 test、同一套配置、确定性算法，
# 差异只应来自浮点求和顺序；超过 1e-3 就说明口径已变，必须查清。
REPRO_TOLERANCE = 1e-3

MEMORY_BUDGET_GB = 4.0


def smoke_path(path: str) -> str:
    """``data/x.json`` → ``data/x_smoke.json``：冒烟产物与正式产物分开放。"""
    p = Path(path)
    return str(p.with_name(f"{p.stem}_smoke{p.suffix}"))

EXP, NONMON, MON = TARGET_CLASSES
CLASSES = list(TARGET_CLASSES)

# 失败分类法的六个非对角格子（前五个是任务书点名的，第六个补全对称性）。
ERROR_CELLS = (
    ("exp_to_nonmon", EXP, NONMON, "把无赔偿判成非金钱救济"),
    ("nonmon_to_exp", NONMON, EXP, "把非金钱救济判成无赔偿"),
    ("exp_to_mon", EXP, MON, "误报金钱救济（无赔偿→金钱）"),
    ("mon_to_exp", MON, EXP, "漏报金钱救济（金钱→无赔偿）"),
    ("mon_to_nonmon", MON, NONMON, "漏报金钱救济（金钱→非金钱）"),
    ("nonmon_to_mon", NONMON, MON, "误报金钱救济（非金钱→金钱）"),
)

SCHEME_TITLES = {
    "lookup_pic": "纯 P×I×C 查表",
    "naive_bayes": "MultinomialNB",
    "lightgbm": "LightGBM",
    "selected": "选定方案",
}

REQUIRED_TOP_KEYS = (
    "meta", "final_confirmation", "cross_protocol", "failure_taxonomy",
    "subgroups", "disagreement_cases", "monetary", "attribution",
    "decision_log_suggestions",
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


def fmt(x: float | None, nd: int = 4) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def fnum(x: float | None, nd: int = 4) -> str:
    """给 f-string 用的安全数字（None 时给破折号，而不是抛 TypeError）。

    文字稿里大量引用"另一个口径的结果"，那些值可能因为缺文件而为 None；直接写
    ``{x:.4f}`` 会让整个脚本在最后一步崩掉，只为了一条句子。统一走这里。
    """
    return "—" if x is None else f"{x:.{nd}f}"


def fpct(x: float | None, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}%}"


# --------------------------------------------------------------------------- #
# 1. 训练侧：查表 / NB / LightGBM
# --------------------------------------------------------------------------- #

def fit_final_nb(train_df: pd.DataFrame, *, alpha: float = NB_ALPHA) -> dict:
    """全量 train 上拟合 one-hot + MultinomialNB（不拟合逻辑回归）。

    本任务不需要 LR：最终确认只报查表 / NB / LightGBM / 选定方案四条。LR 在
    T3.2 已经是四模型里最弱的一条（0.3796），且选定方案用的是 NB 作为回退模型。
    """
    y = MF.encode_labels_fast(train_df[TARGET])
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        encoder = MF.fit_one_hot(train_df)
        X = encoder.transform(train_df[FEATURES])
        encode_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        model = MultinomialNB(alpha=alpha)
        model.fit(X, y)
        fit_seconds = time.perf_counter() - t0
    _absorb_peak(probe)

    MF.check_class_order(model)
    info = {
        "alpha": float(alpha),
        "n_features_one_hot": int(X.shape[1]),
        "nnz_millions": round(X.nnz / 1e6, 2),
        "encode_seconds": round(encode_seconds, 1),
        "fit_seconds": round(fit_seconds, 1),
        "peak_memory_mb": round(probe.peak_mb, 1) if probe.peak_mb else None,
    }
    print(f"    多项式 NB：alpha={alpha:g}，{X.shape[1]:,} 列稀疏"
          f"（{X.nnz / 1e6:.1f}M 非零元），拟合 {fit_seconds:.1f}s")
    del X, y
    gc.collect()
    return {"encoder": encoder, "model": model, "info": info}


def load_t32_reference(path: Path) -> dict:
    """从 T3.2 产物读四模型测试集成绩与 LightGBM 超参。

    不在这里复制一份常量：复制就会漂移。读不到就直接报错，避免"并排对照"变成
    和一组来路不明的数字对照。
    """
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}：阶段 B 需要 T3.2 的结果做并排对照与超参核对"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = {r["key"]: r for r in payload.get("results", [])}
    lgbm_tuning = payload.get("tuning", {}).get("lightgbm", {})
    return {
        "results": results,
        "lightgbm_params": lgbm_tuning.get("selected_params") or {},
        "lightgbm_rounds": (lgbm_tuning.get("best") or {}).get("best_iteration"),
        "peak_rss_mb": payload.get("meta", {}).get("peak_rss_mb"),
        "elapsed_seconds": payload.get("meta", {}).get("elapsed_seconds"),
    }


def verify_config(t32: dict) -> dict:
    """核对本次要用的超参与 T3.2 记录一致；不一致直接报错。"""
    params = t32["lightgbm_params"] or {}
    rounds = t32["lightgbm_rounds"]
    checks = {
        "num_leaves": (params.get("num_leaves"), GK.LGBM_NUM_LEAVES),
        "learning_rate": (params.get("learning_rate"), GK.LGBM_LEARNING_RATE),
        "n_rounds": (rounds, LGBM_ROUNDS),
        "nb_alpha": (t32["results"]["naive_bayes"]["hyperparameters"].get("alpha"), NB_ALPHA),
    }
    mismatch = {k: v for k, v in checks.items() if v[0] is not None and v[0] != v[1]}
    if mismatch:
        raise RuntimeError(
            f"超参与 T3.2 记录不一致：{mismatch}；"
            f"最终确认必须与 T3.2 同配置，否则两边的分数不可比"
        )
    return {"status": "PASS",
            "checked": {k: v[1] for k, v in checks.items()},
            "source": str(COMPARISON_JSON)}


# --------------------------------------------------------------------------- #
# 2. 测试侧预测
# --------------------------------------------------------------------------- #

def predict_lookup(test_df: pd.DataFrame, chain: dict) -> dict:
    """查表两路预测：纯 P×I×C（回退全局多数类）与完整回退链。

    纯查表 = ``组合命中 ? 查表值 : 全局多数类``，这正是 T3.2 的基线定义；
    完整回退链额外用 P×I 兜一层，供 V2 路由使用。

    两者都来自 ``apply_lookup_chain`` 的预测值，``level == 1`` 的行完全一致；
    这里用 ``lookup_hit_mask`` 另算一遍掩码并**断言**与 level1 行数相等，等于给
    "查表命中"这件事加了一次独立校验。
    """
    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        chain_pred, chain_stats = GK.apply_lookup_chain(test_df, chain)
        pic_mask, pic_stats = HY.lookup_hit_mask(test_df, chain["pic"], GK.LOOKUP_PIC_KEYS)
        seconds = time.perf_counter() - t0
    _absorb_peak(probe)

    if int(pic_mask.sum()) != int(chain_stats["level1_pic_rows"]):
        raise AssertionError(
            f"查表命中行数不一致：lookup_hit_mask {int(pic_mask.sum()):,} vs "
            f"apply_lookup_chain level1 {int(chain_stats['level1_pic_rows']):,}"
        )

    majority_code = np.int8(CLASSES.index(chain["global_majority"]))
    lookup_pred = np.where(pic_mask, chain_pred, majority_code).astype(np.int8)

    stats = {
        "hit_rows": int(pic_mask.sum()),
        "hit_rate": round(float(pic_mask.mean()), 6),
        "fallback_rows": int((~pic_mask).sum()),
        "n_combos_train": chain["n_pic_combos"],
        "n_pi_combos_train": chain["n_pi_combos"],
        "global_majority": chain["global_majority"],
        "chain_levels": {k: chain_stats[k] for k in
                         ("level1_pic_rows", "level2_pi_rows", "level3_majority_rows")},
        "pic_unique_combos": pic_stats["n_unique_combos"],
        "seconds": round(seconds, 1),
        "cross_check": "PASS",
    }
    return {"lookup_pred": lookup_pred, "chain_pred": chain_pred,
            "pic_mask": pic_mask, "stats": stats}


def predict_selected(scheme: str, *, lookup_pred: np.ndarray, chain_pred: np.ndarray,
                     nb_pred: np.ndarray, pic_mask: np.ndarray,
                     company_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """按阶段 A 选定的方案生成预测序列。

    四种取值都要能落地：两个混合变体走路由，两个纯方案直接取对应预测。路由函数
    与阶段 A 是同一份实现（``HY.route``），保证"阶段 A 评估的方案"和"这里确认的
    方案"是同一个东西，而不是两段相似的代码。
    """
    if scheme == "hybrid_v1":
        pred = HY.route(lookup_pred, nb_pred, pic_mask)
        detail = {"routed_to_lookup": int(pic_mask.sum()),
                  "routed_to_nb": int((~pic_mask).sum())}
    elif scheme == "hybrid_v2":
        pred = HY.route(chain_pred, nb_pred, company_mask)
        detail = {"routed_to_lookup": int(company_mask.sum()),
                  "routed_to_nb": int((~company_mask).sum())}
    elif scheme == "lookup_pic":
        pred = lookup_pred
        detail = {"routed_to_lookup": int(len(pred)), "routed_to_nb": 0}
    elif scheme == "naive_bayes":
        pred = nb_pred
        detail = {"routed_to_lookup": 0, "routed_to_nb": int(len(pred))}
    else:
        raise ValueError(f"未知的方案键：{scheme}")
    detail["lookup_share"] = round(detail["routed_to_lookup"] / len(pred), 6)
    return pred, detail


# --------------------------------------------------------------------------- #
# 3. 最终确认与并排对照
# --------------------------------------------------------------------------- #

def build_metric_row(key: str, name: str, y: np.ndarray, pred: np.ndarray,
                     *, train_seconds: float | None = None,
                     predict_seconds: float | None = None,
                     extra: dict | None = None) -> dict:
    """一条预测序列的完整指标（含 Bootstrap CI）。"""
    m = MF.metrics_from_codes(y, pred, n_boot=N_BOOTSTRAP, seed=SEED)
    row = {
        "key": key,
        "name": name,
        "macro_f1": m["macro_f1"],
        "ci_lo": m["ci_lo"],
        "ci_hi": m["ci_hi"],
        "ci_width": m["ci_width"],
        "accuracy": m["accuracy"],
        "f1_explanation": m["f1_explanation"],
        "f1_non_monetary": m["f1_non_monetary"],
        "f1_monetary": m["f1_monetary"],
        "per_class": m["per_class"],
        "predicted_share": m["predicted_share"],
        "confusion_matrix": m["confusion_matrix"],
        "n_rows": m["n_rows"],
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "bootstrap": m["bootstrap"],
    }
    if extra:
        row.update(extra)
    return row


def repro_check(rows: list[dict], t32: dict, *, smoke: bool = False) -> dict:
    """与 T3.2 的同名模型逐项对比，确认"同一份口径下能复现"。

    这一步的意义：本脚本重新拟合了三个模型（查表重建、NB 重训、LightGBM 重训），
    若结果对不上 T3.2，说明数据或配置已经漂移，后面的错误分析就建立在错误的前提上。

    冒烟模式在抽样数据上拟合，必然对不上 T3.2，因此只标记 SKIPPED 而不当门禁。
    """
    if smoke:
        return {"items": {k: {"status": "SKIPPED"} for k in
                          ("lookup_pic", "naive_bayes", "lightgbm")},
                "status": "SKIPPED",
                "note": "冒烟模式抽样运行，不作复现门禁"}
    mapping = {"lookup_pic": "lookup_pic", "naive_bayes": "naive_bayes",
               "lightgbm": "lightgbm"}
    items = {}
    for key, t32_key in mapping.items():
        cur = next((r for r in rows if r["key"] == key), None)
        ref = t32["results"].get(t32_key)
        if cur is None or ref is None:
            items[key] = {"status": "SKIPPED"}
            continue
        diff = cur["macro_f1"] - ref["macro_f1"]
        items[key] = {
            "current": cur["macro_f1"],
            "t32": ref["macro_f1"],
            "abs_diff": round(abs(diff), 6),
            "tolerance": REPRO_TOLERANCE,
            "status": "PASS" if abs(diff) <= REPRO_TOLERANCE else "FAIL",
        }
    failed = [k for k, v in items.items() if v.get("status") == "FAIL"]
    if failed:
        raise RuntimeError(
            f"以下模型未能复现 T3.2 的结果：{failed}；"
            f"数据或配置已漂移，错误分析的前提不成立"
        )
    return {"items": items,
            "status": "PASS" if all(v.get("status") in ("PASS", "SKIPPED")
                                    for v in items.values()) else "FAIL",
            "note": "同一份 train/test、同一套配置、确定性算法；差异只应来自浮点求和顺序"}


def paired_change_analysis(y: np.ndarray, base_pred: np.ndarray,
                           new_pred: np.ndarray, *,
                           base_name: str = "纯 P×I×C 查表",
                           new_name: str = "选定方案") -> dict:
    """只看"两条预测不一致"的行：新方案改对了多少、改错了多少。

    为什么必须做这一层：选定方案就是查表加一小块路由，两条序列 99% 以上的行完全相同，
    整体 macro F1 的差（量级 1e-3）会被大量相同行的噪声稀释，光看两个 CI 是否重叠
    既说不清"到底改动了多少"，也说不清"改动是净赚还是净亏"。

    在不一致的行上，两方不可能同时对（只有一个是真标签），所以每个不一致行必然属于
    「新方案对」「旧方案对」「都错」三者之一。对前两者做精确二项检验（McNemar 的
    精确版本，H0：改对与改错的概率相等），给出 p 值——这样"净赚 500 行"到底是
    稳定收益还是随机涨落，有一个可以写进报告的判据。
    """
    changed = base_pred != new_pred
    n_changed = int(changed.sum())
    if n_changed == 0:
        return {"base": base_name, "new": new_name, "n_changed": 0, "note": "两条预测完全一致"}

    base_right = int(((base_pred == y) & changed).sum())
    new_right = int(((new_pred == y) & changed).sum())
    both_wrong = n_changed - base_right - new_right

    discordant = base_right + new_right
    p_value = None
    if discordant > 0:
        try:
            from scipy.stats import binomtest
            p_value = float(binomtest(new_right, discordant, 0.5).pvalue)
        except Exception:  # pragma: no cover - scipy 缺失时只给计数
            p_value = None

    # 按真实类别拆开改动行：macro F1 与 accuracy 方向相反时，答案就在这张小表里
    # （改对集中在哪些类、改错集中在哪些类）。只看整体数字永远解释不了指标分歧。
    per_class: dict[str, dict] = {}
    for code in np.unique(y):
        mask_c = changed & (y == code)
        n_c = int(mask_c.sum())
        if not n_c:
            continue
        new_c = int(((new_pred == y) & mask_c).sum())
        base_c = int(((base_pred == y) & mask_c).sum())
        per_class[str(int(code))] = {
            "n_changed": n_c,
            "new_better": new_c,
            "base_better": base_c,
            "net_gain_rows": new_c - base_c,
        }

    return {
        "base": base_name,
        "new": new_name,
        "n_changed": n_changed,
        "changed_share": round(n_changed / len(y), 6),
        "n_new_better": new_right,
        "n_base_better": base_right,
        "n_both_wrong": both_wrong,
        "net_gain_rows": new_right - base_right,
        # 未改动的行两条序列完全相同，因此整体准确率的变化恰好等于净收益/总行数
        "accuracy_delta": round((new_right - base_right) / len(y), 6),
        "per_class_changed": per_class,
        "mcnemar_exact_p": None if p_value is None else round(p_value, 6),
        "test": "精确二项检验（H0：改对与改错概率相等，双侧）",
        "note": ("只在两条预测不一致的行上统计；这些行里两方不可能同时对，"
                 "因此三个计数之和等于不一致行数"),
    }


def class_split_text(per_class_changed: dict | None) -> tuple[str, str]:
    """从不一致行的按类汇总里取出「净赚的类」与「净亏的类」，供文字解释复用。"""
    per = per_class_changed or {}
    if not per:
        return "无", "无"
    ordered = sorted(per.items(), key=lambda kv: -kv[1]["net_gain_rows"])
    gainers = [SHORT_LABELS[CLASSES[int(k)]] for k, v in ordered if v["net_gain_rows"] > 0]
    losers = [SHORT_LABELS[CLASSES[int(k)]] for k, v in ordered if v["net_gain_rows"] < 0]
    return ("、".join(gainers) if gainers else "无",
            "、".join(losers) if losers else "无")


def describe_paired(paired: dict, *, macro_f1_delta: float | None = None) -> list[str]:
    """把配对分析的计数翻译成几句能直接进报告的话。

    之所以不把这段话写死在主流程里：macro F1 与 accuracy 的方向关系取决于数据，
    写死一句"整体提升就来自净收益"很容易在实测为**净亏**时变成假话。这里按实测
    方向分三种情形生成文字，并且总是把"按类别拆开"的那张表一并给出——指标分歧
    只能由类别结构解释，不能靠一句定性描述糊过去。
    """
    if not paired.get("n_changed"):
        return ["两条预测完全一致，无需配对分析。"]

    lines = [
        f"配对分析（只在两条预测不一致的行上统计）：改动 {paired['n_changed']:,} 行"
        f"（{paired['changed_share']:.2%}）｜改对 {paired['n_new_better']:,} / "
        f"改错 {paired['n_base_better']:,} / 都错 {paired['n_both_wrong']:,}"
        f" → 净 {paired['net_gain_rows']:+,} 行"
        f"（McNemar 精确检验 p={paired['mcnemar_exact_p']}）"
    ]

    per = paired.get("per_class_changed") or {}
    if per:
        parts = []
        for code, item in sorted(per.items(), key=lambda kv: -abs(kv[1]["net_gain_rows"])):
            label = SHORT_LABELS[CLASSES[int(code)]]
            parts.append(f"{label} 净 {item['net_gain_rows']:+,} 行"
                         f"（改对 {item['new_better']:,} / 改错 {item['base_better']:,}）")
        lines.append("按真实类别拆开：" + "；".join(parts))

    acc = paired["accuracy_delta"]
    if macro_f1_delta is None:
        lines.append(f"整体 accuracy 变化 {acc:+.6f}（未改动的行两条序列完全一致，"
                     f"所以它恰好等于净收益 ÷ 测试集行数）。")
        return lines

    gain_txt, loss_txt = class_split_text(per)

    if (acc >= 0) == (macro_f1_delta >= 0):
        lines.append(
            f"accuracy 变化 {acc:+.6f}、macro F1 变化 {macro_f1_delta:+.4f}，两者同向："
            f"改对集中在 {gain_txt}，改错集中在 {loss_txt}；净收益与宏观指标一致。"
        )
    elif acc < 0 <= macro_f1_delta:
        lines.append(
            f"**两个指标方向相反**：accuracy 变化 {acc:+.6f}（净亏 "
            f"{abs(paired['net_gain_rows']):,} 行），macro F1 却变化 {macro_f1_delta:+.4f}。"
            f"原因在类别结构——改对集中在 {gain_txt}，改错集中在 {loss_txt}；"
            f"macro F1 是三类等权，稀有类的少量改对被放大，多数类的成片改错被摊薄。"
            f"报告里必须同时给出两个指标，只说其中一个都会误导。"
        )
    else:
        lines.append(
            f"**两个指标方向相反**：accuracy 变化 {acc:+.6f}（净赚 "
            f"{paired['net_gain_rows']:+,} 行），macro F1 却变化 {macro_f1_delta:+.4f}。"
            f"改对集中在 {gain_txt}，改错集中在 {loss_txt}，多数类的收益被摊薄，"
            f"没能转化为等权指标上的提升。报告里必须同时给出两个指标。"
        )
    return lines


def build_cross_protocol(hybrid_payload: dict | None, test_rows: list[dict]) -> dict:
    """同一方案在三个口径下的成绩：validation / GroupKFold / 测试集。

    这张表是阶段 B 最有信息量的一张：validation 上 NB 排第一、测试集上查表排第一，
    两个口径给出的"最优方案"正好相反。它的用途不是"选一个口径相信"，而是说明
    单一验证口径不足以为这套数据选出稳健方案——混合方案的价值也在这里才能看清。
    """
    test_by = {r["key"]: r["macro_f1"] for r in test_rows}
    out = {"rows": [], "note": None}
    if not hybrid_payload:
        out["note"] = "缺少 data/hybrid_results.json，无法做三口径对照"
        return out

    val_by = {s["key"]: s["macro_f1"] for s in hybrid_payload["protocols"]["validation"]["schemes"]}
    gk_by = {k: v["macro_f1_mean"] for k, v in
             hybrid_payload["protocols"]["group_kfold"]["summary"].items()}

    # 选定方案在测试集上的分数要从 test_rows 里取，其余同名键直取
    for key in ("hybrid_v1", "hybrid_v2", "lookup_pic", "naive_bayes"):
        t = test_by.get("selected") if key == hybrid_payload["selection"]["selected"] \
            else test_by.get(key)
        vals = [val_by.get(key), gk_by.get(key), t]
        present = [v for v in vals if v is not None]
        out["rows"].append({
            "key": key,
            "name": HY.SCHEME_TITLES.get(key, key),
            "validation": val_by.get(key),
            "group_kfold": gk_by.get(key),
            "test": t,
            "span_validation_to_test": (round(max(present) - min(present), 6)
                                        if len(present) >= 2 else None),
        })
    out["note"] = ("GroupKFold 一栏的 V1/V2 与 NB 必然相等（路由结构性退化）；"
                   "validation 与测试集对'最优方案'的判断相反，说明单口径不足以选型")
    return out


# --------------------------------------------------------------------------- #
# 4. 失败分类法
# --------------------------------------------------------------------------- #

def failure_cells(y: np.ndarray, pred: np.ndarray) -> dict:
    """六个非对角格子的行数与"占该类真实样本的比例"。

    分母用**该类的真实样本数**（不是全测试集），因为"mon→exp 占金钱样本的比例"
    才是可解读的量；用全量做分母会得到 0.0x% 这种看不出问题的数字。
    """
    supports = {cls: int((y == i).sum()) for i, cls in enumerate(CLASSES)}
    cells = {}
    for code, true_cls, pred_cls, desc in ERROR_CELLS:
        n = int(((y == CLASSES.index(true_cls)) & (pred == CLASSES.index(pred_cls))).sum())
        cells[code] = {
            "true": SHORT_LABELS[true_cls],
            "predicted": SHORT_LABELS[pred_cls],
            "description": desc,
            "n": n,
            "share_of_true_class": round(n / supports[true_cls], 6) if supports[true_cls] else None,
            "share_of_all_rows": round(n / len(y), 6) if len(y) else None,
        }
    total_wrong = sum(c["n"] for c in cells.values())
    return {"cells": cells, "n_wrong": total_wrong,
            "n_total": int(len(y)),
            "error_rate": round(total_wrong / len(y), 6) if len(y) else None,
            "supports": supports}


def build_failure_taxonomy(preds: dict[str, np.ndarray], y: np.ndarray) -> dict:
    """四条预测序列各算一遍失败分类法，并给出"错误结构是否随模型变化"的对比。"""
    by_scheme = {k: failure_cells(y, p) for k, p in preds.items()}

    # 每个格子在四条序列里的排序是否一致：一致说明是"系统性混淆"，

    # 不一致说明是"模型各自的偏好"。
    order = {}
    for code, _, _, _ in ERROR_CELLS:
        vals = {k: by_scheme[k]["cells"][code]["n"] for k in preds}
        order[code] = sorted(vals, key=vals.get, reverse=True)

    dominant = {}
    for k, block in by_scheme.items():
        ranked = sorted(block["cells"].items(), key=lambda kv: kv[1]["n"], reverse=True)
        top_code, top = ranked[0]
        dominant[k] = {"cell": top_code, "n": top["n"],
                       "share_of_true_class": top["share_of_true_class"],
                       "share_of_errors": (round(top["n"] / block["n_wrong"], 6)
                                           if block["n_wrong"] else None)}

    # "无赔偿 ↔ 非金钱救济"这条边界占了多少错误——归因里"任务歧义"的证据
    boundary_share = {}
    for k, block in by_scheme.items():
        n_boundary = (block["cells"]["exp_to_nonmon"]["n"]
                      + block["cells"]["nonmon_to_exp"]["n"])
        boundary_share[k] = (round(n_boundary / block["n_wrong"], 6)
                             if block["n_wrong"] else None)

    return {"by_scheme": by_scheme, "ranking_by_cell": order,
            "dominant_cell": dominant,
            "no_relief_boundary_share": boundary_share,
            "note": ("no_relief_boundary_share = (exp→nonmon + nonmon→exp) / 该序列的全部错误；"
                     "它衡量'两个无赔偿类之间的混淆'在错误里的占比")}


# --------------------------------------------------------------------------- #
# 5. 子组分析
# --------------------------------------------------------------------------- #

def subgroup_block(y: np.ndarray, pred: np.ndarray, mask: np.ndarray,
                   label: str) -> dict:
    """一个子组的指标。

    **macro F1 只在"该子组实际出现过的类别"上平均**，并在结果里给出类别数。原因：
    ``BT.macro_f1_from_cm`` 对零支持类别给 F1=0（与 sklearn 的 zero_division=0 一致），
    小类子组（比如某年没有 monetary 行）会被这一项拖成 0.1x，看起来像"模型崩了"，
    其实只是分母里多了一个不存在的类别。两种口径都记下来，读数时以 present 为准。
    """
    n = int(mask.sum())
    if n == 0:
        return {"label": label, "n_rows": 0, "macro_f1": None,
                "n_classes_present": 0, "note": "子组为空"}
    m = MF.metrics_from_codes(y[mask], pred[mask], n_boot=0)
    present = [c for c in CLASSES if m["per_class"][c]["support"] > 0]
    macro_present = float(np.mean([m["per_class"][c]["f1"] for c in present]))
    return {
        "label": label,
        "n_rows": n,
        "share_of_test": round(n / len(y), 6),
        "macro_f1": round(macro_present, 6),
        "macro_f1_present_classes": round(macro_present, 6),
        "macro_f1_three_classes": m["macro_f1"],
        "n_classes_present": len(present),
        "classes_present": [SHORT_LABELS[c] for c in present],
        "accuracy": m["accuracy"],
        "per_class_f1": {SHORT_LABELS[c]: m["per_class"][c]["f1"] for c in CLASSES},
        "monetary_support": m["per_class"][MON]["support"],
    }


def subgroup_analysis(y: np.ndarray, pred: np.ndarray, *,
                      product_codes: np.ndarray, product_labels: list[str],
                      company_mask: np.ndarray, years: np.ndarray) -> dict:
    """三组切分：Product（前 8 + 其他）、公司已见/未见、测试年份。

    每组都必须覆盖全部行（自检里核对加总），否则"某类样本被静默丢掉"这种错误
    会以"子组看起来更好"的形式藏起来。
    """
    groups: dict[str, list[dict]] = {}

    counts = np.bincount(product_codes, minlength=len(product_labels))
    top = list(np.argsort(counts)[::-1][:TOP_N_PRODUCTS])
    top_set = set(top)

    prod_rows = []
    for idx in top:
        prod_rows.append(subgroup_block(y, pred, product_codes == idx, product_labels[idx]))
    other_mask = np.isin(product_codes, [i for i in range(len(product_labels))
                                         if i not in top_set])
    prod_rows.append(subgroup_block(y, pred, other_mask, f"其他 {len(product_labels) - len(top)} 类"))
    groups["product"] = prod_rows

    groups["company_seen"] = [
        subgroup_block(y, pred, company_mask, "公司已见"),
        subgroup_block(y, pred, ~company_mask, "公司未见"),
    ]

    year_rows = []
    for yr in np.unique(years):
        year_rows.append(subgroup_block(y, pred, years == yr, f"{int(yr)} 年"))
    groups["year"] = year_rows

    totals = {k: int(sum(r["n_rows"] for r in v)) for k, v in groups.items()}
    for k, total in totals.items():
        if total != len(y):
            raise AssertionError(
                f"子组 {k} 行数加总 {total:,} ≠ 测试集 {len(y):,}：有行被漏掉或重复"
            )
    return {"groups": groups, "totals": totals,
            "check": "每组行数加总等于测试集总行数 → PASS"}


# --------------------------------------------------------------------------- #
# 6. 不一致案例抽样
# --------------------------------------------------------------------------- #

def allocate_quotas(cell_sizes: dict[str, int], n_total: int) -> dict[str, int]:
    """把 ``n_total`` 个名额尽量平均地分给各层，且不超过每层容量。

    做法是"轮转 + 容量约束"：按（容量降序, 键名）排序后逐轮给仍有容量的层各分 1 个。
    这样任意两层的名额差不超过 1（除非某层容量先耗尽），且总名额分配到
    ``min(n_total, 总容量)``——需求超过供给时不会假装能凑够，也不会重复抽同一行。
    """
    quotas = {k: 0 for k in cell_sizes}
    remaining = min(int(n_total), int(sum(cell_sizes.values())))
    active = [k for k in sorted(cell_sizes, key=lambda k: (-cell_sizes[k], k))
              if cell_sizes[k] > 0]
    while remaining > 0 and active:
        for k in list(active):
            if remaining == 0:
                break
            quotas[k] += 1
            remaining -= 1
            if quotas[k] >= cell_sizes[k]:
                active.remove(k)
    return quotas


def sample_disagreement_cases(y: np.ndarray, lookup_pred: np.ndarray,
                              nb_pred: np.ndarray, *,
                              n_cases: int = N_DISAGREEMENT_CASES,
                              seed: int = SEED) -> dict:
    """从「查表与 NB 不一致」且「恰好一个正确」的行里分层抽样。

    分层维度是 (真实类别 × 谁对)：共 3×2=6 层。这样抽出来的 30 行里，三种真实
    类别、两种"谁对"的组合都有代表，双盲判读时才有可比性；若按整体随机抽，
    会被 exp→nonmon 这一个格子占满（它是最大的格子），判读素材就退化成单一样本。

    返回抽中的行号与配额，CSV 的写出由调用方负责（它持有测试集的特征列）。
    """
    lookup_ok = lookup_pred == y
    nb_ok = nb_pred == y
    candidate = (lookup_pred != nb_pred) & (lookup_ok ^ nb_ok)

    winner = np.where(lookup_ok, 0, 1)          # 0 = 查表对，1 = NB 对
    code = np.full(len(y), -1, dtype=np.int8)
    code[candidate] = (y[candidate].astype(np.int16) * 2 + winner[candidate]).astype(np.int8)

    cell_keys = [f"{SHORT_LABELS[c]}|{'lookup' if w == 0 else 'nb'}"
                 for c in CLASSES for w in (0, 1)]
    sizes = {}
    members = {}
    for i, key in enumerate(cell_keys):
        idx = np.flatnonzero(code == i)
        sizes[key] = int(len(idx))
        members[key] = idx

    quotas = allocate_quotas(sizes, n_cases)
    rng = np.random.default_rng(seed)
    picked = []
    for key in cell_keys:
        q = quotas[key]
        if q <= 0:
            continue
        idx = members[key]
        if q >= len(idx):
            take = idx
        else:
            # 用随机键 + argpartition 取前 q 个，而不是 rng.choice(replace=False)：
            # 后者在候选集上百万行时会做一次全排列（8 字节 × n 的内存与 O(n) 时间），
            # 六个格子各做一次纯属浪费。argpartition 只做部分排序。
            take = idx[np.argpartition(rng.random(len(idx)), q)[:q]]
        picked.extend(int(x) for x in np.sort(take))

    return {
        "n_candidates": int(candidate.sum()),
        "candidate_share": round(float(candidate.mean()), 6),
        "cell_sizes": sizes,
        "quotas": quotas,
        "row_indices": picked,
        "n_picked": len(picked),
        "seed": seed,
        "definition": ("候选 = 查表预测 ≠ NB 预测 且 恰好一个正确；"
                       "分层 = (真实类别 × 谁预测正确)，轮转配额，每层内无放回抽样"),
    }


def build_disagreement_frame(test_df: pd.DataFrame, y: np.ndarray,
                             lookup_pred: np.ndarray, nb_pred: np.ndarray,
                             sampled: dict) -> pd.DataFrame:
    """把抽中的行组织成 CSV 用的表（5 个特征 + 真实标签 + 两个预测 + 错误类型）。"""
    idx = sampled["row_indices"]
    if not idx:
        return pd.DataFrame(columns=list(FEATURES) + [
            "true_label", "lookup_pred", "nb_pred", "error_type",
            "true_short", "lookup_short", "nb_short", "lookup_correct",
            "nb_correct", "cell"])

    rows = []
    for i in idx:
        t, p1, p2 = int(y[i]), int(lookup_pred[i]), int(nb_pred[i])
        lookup_right = p1 == t
        if lookup_right:
            error_type = f"查表对·NB错（{SHORT_LABELS[CLASSES[t]]}→{SHORT_LABELS[CLASSES[p2]]}）"
        else:
            error_type = f"NB对·查表错（{SHORT_LABELS[CLASSES[t]]}→{SHORT_LABELS[CLASSES[p1]]}）"
        rec = {col: test_df[col].iloc[i] for col in FEATURES}
        rec.update({
            "row_index": int(i),
            "true_label": CLASSES[t],
            "lookup_pred": CLASSES[p1],
            "nb_pred": CLASSES[p2],
            "error_type": error_type,
            "true_short": SHORT_LABELS[CLASSES[t]],
            "lookup_short": SHORT_LABELS[CLASSES[p1]],
            "nb_short": SHORT_LABELS[CLASSES[p2]],
            "lookup_correct": bool(lookup_right),
            "nb_correct": bool(not lookup_right),
            "cell": f"{SHORT_LABELS[CLASSES[t]]}|{'lookup' if lookup_right else 'nb'}",
        })
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 7. monetary 专项
# --------------------------------------------------------------------------- #

def monetary_analysis(rows: list[dict], taxonomy: dict, y: np.ndarray) -> dict:
    """monetary 类的 precision/recall 对照 + "为什么难"的文字稿。

    三个机制分开写，各有数字支撑：
      ① 稀有：支持只占测试集 0.58%，Bootstrap 下这类 F1 的方差远大于另两类；
      ② 误报与漏报不对称：balanced 权重把阈值推向"多报"，于是 precision 低、recall 高；
      ③ 与"非金钱救济"的边界：金钱救济是"有赔偿"，而两个无赔偿类之间的混淆占掉了
         绝大部分错误，剩下的注意力才轮到 monetary。
    """
    support = int((y == CLASSES.index(MON)).sum())
    share = support / len(y)
    table = {}
    for r in rows:
        pc = r["per_class"][MON]
        table[r["key"]] = {
            "precision": pc["precision"],
            "recall": pc["recall"],
            "f1": pc["f1"],
            "support": pc["support"],
            "predicted_share": r["predicted_share"][MON],
            "predicted_rows": int(round(r["predicted_share"][MON] * r["n_rows"])),
        }

    best_f1 = max(table.items(), key=lambda kv: kv[1]["f1"])
    best_prec = max(table.items(), key=lambda kv: kv[1]["precision"])
    text = (
        f"monetary 在测试集只有 {support:,} 行（{share:.2%}），是另两类的零头。"
        f"四条序列的 monetary F1 分别为 "
        + "、".join(f"{SCHEME_TITLES.get(k, k)} {v['f1']:.4f}" for k, v in table.items())
        + f"，最好的是 {SCHEME_TITLES.get(best_f1[0], best_f1[0])}（{best_f1[1]['f1']:.4f}）。"
        f"精度最高的是 {SCHEME_TITLES.get(best_prec[0], best_prec[0])}"
        f"（precision {best_prec[1]['precision']:.4f}）。"
        f"难在三点，每点都有数字："
        f"① **稀有**——支持 {share:.2%}，Bootstrap 重抽样时这类样本的计数波动极大，"
        f"同一模型的 monetary F1 置信区间宽度明显大于另两类，单点数值本身就不稳。"
        f"② **误报与漏报不对称**——balanced 权重让模型倾向于「宁可多报」，"
        f"查表把 monetary 的预测占比压到 {table['lookup_pic']['predicted_share']:.2%}"
        f"（低于真实的 {share:.2%}，说明它在保守地漏报），"
        f"而 NB 把它推到 {table['naive_bayes']['predicted_share']:.2%}"
        f"（远高于真实占比，precision 因此掉到 {table['naive_bayes']['precision']:.4f}）。"
        f"③ **被无赔偿类的边界挤占**——约 "
        f"{taxonomy['no_relief_boundary_share'].get('selected', 0):.1%}"
        f" 的错误发生在 explanation 与 non-monetary 之间，monetary 相关的四个格子"
        f"加起来只占 {(1 - taxonomy['no_relief_boundary_share'].get('selected', 0)):.1%} 里的一部分；"
        f"也就是说模型的主要困难不是「认不出金钱救济」，而是「先要把两个无赔偿类分对」。"
    )
    return {"support": support, "support_share": round(share, 6),
            "by_scheme": table, "text": text}


# --------------------------------------------------------------------------- #
# 8. 归因四分法
# --------------------------------------------------------------------------- #

def build_attribution(*, taxonomy: dict, subgroups: dict, test_dist: dict,
                      train_dist: dict, final_rows: list[dict],
                      lookup_stats: dict, cross: dict) -> dict:
    """把证据归到 数据 / 表示 / 优化 / 任务歧义 四类，每类至少一条带数字的证据。

    写法上刻意区分"观察到的事实"与"我们据此的判断"：事实给数字，判断给措辞上的
    限定（"我们倾向于认为"），不让归因读起来像已证实的因果。所有跨口径数字都先
    过 ``fnum`` 转成字符串再拼句子——缺文件时宁可在句子里出现"—"，也不要让整份
    报告在最后一步因为一条句子崩掉。
    """
    sel = taxonomy["by_scheme"]["selected"]
    boundary = taxonomy["no_relief_boundary_share"]["selected"]
    year_rows = subgroups["groups"]["year"]
    company_rows = subgroups["groups"]["company_seen"]
    unseen = next((r for r in company_rows if r["label"] == "公司未见"), None)

    year_txt = "、".join(f"{r['label']} {fmt(r['macro_f1'])}（{r['n_rows']:,} 行）"
                         for r in year_rows)
    vals = [r["macro_f1"] for r in year_rows if r["macro_f1"] is not None]
    year_gap = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
    # 趋势方向由数据决定，不能写死"单调"或"不单调"：T3.5 第一次跑出来的三年结果
    # 就是严格单调下降的，而当时的文案预设了"变化不是单调的"，属于结论先于证据。
    if len(vals) < 2:
        year_trend_txt = "年份不足两年，无法判断趋势。"
    elif all(a > b for a, b in zip(vals, vals[1:])):
        year_trend_txt = ("逐年**单调下降**，与任务书要验证的「随时间退化」假设一致："
                          "越接近数据快照末端，同一套特征的判别力越弱。")
    elif all(a < b for a, b in zip(vals, vals[1:])):
        year_trend_txt = "逐年单调上升，与「随时间退化」相反，说明早期的测试年份反而更难。"
    else:
        year_trend_txt = "变化不是单调的，更像年份间的波动而不是单向退化。"

    best_test = max(final_rows, key=lambda r: r["macro_f1"])
    f1_min = min(r["macro_f1"] for r in final_rows)
    f1_max = max(r["macro_f1"] for r in final_rows)

    cross_rows = {r["key"]: r for r in cross.get("rows", [])}
    nb = cross_rows.get("naive_bayes", {})
    lk = cross_rows.get("lookup_pic", {})
    v1 = cross_rows.get("hybrid_v1", {})

    e_share = train_dist["Closed with explanation"]["share"]
    n_share = train_dist["Closed with non-monetary relief"]["share"]
    m_share = train_dist["Closed with monetary relief"]["share"]
    te_share = test_dist["Closed with explanation"]["share"]
    tn_share = test_dist["Closed with non-monetary relief"]["share"]
    tm_share = test_dist["Closed with monetary relief"]["share"]

    v1_gain = (None if v1.get("validation") is None or lk.get("validation") is None
               else v1["validation"] - lk["validation"])

    data_items = [
        f"类别分布极不均衡，且跨期明显漂移：train（拟合集）为 "
        f"{e_share:.1%} / {n_share:.1%} / {m_share:.2%}"
        f"（explanation / non-monetary / monetary），测试集为 "
        f"{te_share:.1%} / {tn_share:.1%} / {tm_share:.2%}"
        f"——monetary 的占比在测试期下降了 "
        f"{(m_share - tm_share) / m_share:.0%}，non-monetary 上升了 "
        f"{(tn_share - n_share) / n_share:.0%}。",
        f"逐年 F1 的变化：{year_txt}，极差 {year_gap:.4f}；{year_trend_txt}",
        f"同一模型跨口径的落差很大，而且两个模型的落差方向相反："
        f"NB 在 validation {fnum(nb.get('validation'))}、测试集 {fnum(nb.get('test'))}"
        f"（落差 {fnum(nb.get('span_validation_to_test'))}）；"
        f"查表在 validation {fnum(lk.get('validation'))}、测试集 {fnum(lk.get('test'))}"
        f"（落差 {fnum(lk.get('span_validation_to_test'))}）。"
        f"同一个模型在同一份数据上只因评估窗口不同就差这么多，是数据分布变化"
        f"而非模型能力差异的直接证据。",
    ]

    rep_items = [
        "5 个特征全部是类别型，没有一个能表达'投诉内容'。T3.4 的特征消融显示 Company "
        "一家独大（去掉后三个模型分别掉 0.11~0.20），而 State + Submitted via 几乎零贡献"
        "（去掉后变化在 ±0.0003 内）；学习曲线在 1% 数据上已接近 100% 数据的分数——"
        "说明模型早已把这 5 个特征的信息榨干，瓶颈在表示而不在样本量。",
        f"查表的天花板就是这套表示的上限：P×I×C 是 5 个特征能构造的最强键，"
        f"它在测试集命中 {fpct(lookup_stats['hit_rate'])}，macro F1 {fnum(lk.get('test'))}，"
        f"是所有方案里最高的——再多的模型复杂度也绕不过'同键不同果'这部分不可分误差。",
        f"选定方案的错误里 {fpct(boundary, 1)} 落在 explanation 与 non-monetary 之间；"
        f"这两类在同公司、同产品、同问题的行上经常完全同键而结果不同，"
        f"属于表示层面无法区分的部分。",
    ]

    opt_items = [
        "调参空间已经很小：T3.2 的网格搜索扫过 LR 的 C、NB 的 alpha、LightGBM 的叶数与"
        "学习率，最终三个模型的 validation macro F1 为 0.4968 / 0.5354 / 0.4965；"
        "T3.4 的 A4 把叶数从 63 加到 127 只换来 +0.0023。",
        f"随机性带来的波动可以忽略：LightGBM 在 random_state∈{{0,1,42}} 下 macro F1 为 "
        f"0.4963±0.0004（极差 0.0008），比模型之间的差距（测试集 "
        f"{f1_min:.4f}~{f1_max:.4f}）小两个数量级。也就是说'换哪个方案'比"
        f"'怎么调这个模型'重要得多，剩下的差距不是优化能补的。",
        f"混合方案本身也是一种'优化'，它的收益同样有限：阶段 A 里 V1 相对纯查表只提高 "
        f"{fnum(v1_gain)}（validation），因为只有 "
        f"{fpct(1 - lookup_stats['hit_rate'])} 的行走了回退模型——"
        f"路由规则决定了它的增益上限就是'未见组合那一小块'。",
    ]

    amb_items = [
        f"explanation 与 non-monetary 的边界本身模糊：前者是'解释后结案'，后者是"
        f"'给了非金钱补偿后结案'，公司填表时的口径并不统一。证据是选定方案 "
        f"{fpct(boundary, 1)} 的错误落在这条边界上，且两个方向都有"
        f"（exp→nonmon {sel['cells']['exp_to_nonmon']['n']:,} 行 / "
        f"nonmon→exp {sel['cells']['nonmon_to_exp']['n']:,} 行），不是单向的系统偏移。",
        "monetary 的判定还掺入了'结果之外'的因素：同样的事实，公司可以选择解释结案，"
        "也可以给钱，取决于公司政策与个案谈判——这类信息在 5 个特征里完全不存在，"
        "属于标签噪声而不是模型缺陷。",
        "双人双盲判读的素材（data/disagreement_cases.csv）正是为这一点准备的："
        "抽的是'查表与 NB 恰好一对一错'的行，若两位判读者对这些行也给出不同标签，"
        "就直接说明任务边界存在人也不一致的部分。",
    ]

    judge = (
        "【我们的判断】四类原因里，我们认为表示与任务歧义是主要约束，数据是次要约束"
        "（它解释了跨口径的落差，但不解释 F1 的天花板），优化基本已经用尽。"
        "依据是三条互相独立的证据指向同一处：① 学习曲线 1%≈100%（不是数据不够）；"
        "② 调参与种子波动都在 0.001 量级（不是没调好）；"
        f"③ 所有方案挤在 {f1_min:.2f}~{f1_max:.2f} 这个窄带里，而最强的查表本身也只有 "
        f"{fnum(lk.get('test'))}（不是模型选错）。"
        "5 个类别特征无法区分'同键不同果'，两类之间的边界又存在口径不一致——"
        "这才是分数上不去的真正位置。"
    )

    return {
        "data": data_items,
        "representation": rep_items,
        "optimization": opt_items,
        "task_ambiguity": amb_items,
        "judgement": judge,
        "evidence_counts": {"data": len(data_items), "representation": len(rep_items),
                            "optimization": len(opt_items),
                            "task_ambiguity": len(amb_items)},
        "best_test_scheme": {"key": best_test["key"], "macro_f1": best_test["macro_f1"]},
        "company_unseen_group": unseen,
    }


# --------------------------------------------------------------------------- #
# 9. 决策日志
# --------------------------------------------------------------------------- #

def build_decision_log_entry(payload: dict) -> dict:
    """决策日志 #27 的建议文本（全部由结果动态生成）。"""
    final = payload["final_confirmation"]
    rows = {r["key"]: r for r in final["rows"]}
    sel_key = final["selected_scheme"]
    sel = rows["selected"]
    tax = payload["failure_taxonomy"]
    att = payload["attribution"]
    mon = payload["monetary"]
    cross = payload["cross_protocol"]
    cross_rows = {r["key"]: r for r in cross["rows"]}

    others = [r for k, r in rows.items() if k != "selected"]
    rank_txt = "、".join(f"{SCHEME_TITLES.get(k, k)} {r['macro_f1']:.4f}"
                         for k, r in sorted(rows.items(), key=lambda kv: -kv[1]["macro_f1"]))
    boundary = tax["no_relief_boundary_share"]["selected"]
    best_other = max(others, key=lambda r: r["macro_f1"])

    # 公司已见/未见两组的对比：措辞由数据决定。这里不预设"未见组更低"——
    # 若某次运行里未见组反而更高，句子必须改口，否则结论就是硬写出来的。
    seen_grp = next((r for r in payload["subgroups"]["groups"]["company_seen"]
                     if r["label"] == "公司已见"), None)
    unseen_grp = next((r for r in payload["subgroups"]["groups"]["company_seen"]
                       if r["label"] == "公司未见"), None)
    if seen_grp and unseen_grp and seen_grp["macro_f1"] is not None \
            and unseen_grp["macro_f1"] is not None:
        gap = seen_grp["macro_f1"] - unseen_grp["macro_f1"]
        company_group_txt = (
            f"子组上，公司未见组（{unseen_grp['n_rows']:,} 行）的 macro F1 为 "
            f"{unseen_grp['macro_f1']:.4f}，公司已见组（{seen_grp['n_rows']:,} 行）为 "
            f"{seen_grp['macro_f1']:.4f}，"
            + (f"低 {gap:.4f}，与 T3.3「公司记忆」的结论方向一致。"
               if gap > 0 else
               f"未见组反而高 {-gap:.4f}——这与 T3.3 的方向相反，未见面样本"
               f"（多为长尾小公司）的处理分布可能更集中，不能直接当作'泛化更好'。")
        )
    else:
        company_group_txt = "子组上，公司已见/未见两组样本不足，未做对比。"

    paired = final.get("paired_change_vs_lookup") or {}
    if paired.get("n_changed"):
        gain_txt, loss_txt = class_split_text(paired.get("per_class_changed"))
        acc_delta = paired["accuracy_delta"]
        macro_delta_sel = sel["macro_f1"] - rows["lookup_pic"]["macro_f1"]
        if (acc_delta >= 0) == (macro_delta_sel >= 0):
            div_txt = (
                f"两个指标同向，改对集中在 {gain_txt}，改错集中在 {loss_txt}，"
                f"净收益如实转化成了宏观指标。"
            )
        else:
            div_txt = (
                f"两个指标方向相反：macro F1 变化 {macro_delta_sel:+.4f}，"
                f"accuracy 却变化 {acc_delta:+.6f}（净 {paired['net_gain_rows']:+,} 行）。"
                f"原因在类别结构——改对集中在 {gain_txt}，改错集中在 {loss_txt}；"
                f"macro F1 三类等权，稀有类的小块改对被放大、多数类的成片改错被摊薄。"
                f"报告必须同时给出两个指标，只引用其中一个都会误导。"
            )
        paired_txt = (
            f"这一差距必须按配对口径读：选定方案相对查表只改动 {paired['n_changed']:,} 行"
            f"（{paired['changed_share']:.2%}），其中改对 {paired['n_new_better']:,} 行、"
            f"改错 {paired['n_base_better']:,} 行、两方都错 {paired['n_both_wrong']:,} 行，"
            f"净 {paired['net_gain_rows']:+,} 行"
            f"（McNemar 精确检验 p={paired['mcnemar_exact_p']}）。"
            + div_txt +
            f"两条序列 99% 以上的行完全相同，所以整体 95% CI 大幅重叠是必然的——"
            f"不能用'CI 是否重叠'判定优劣，要看的就是这一小块改动行。"
        )
    else:
        paired_txt = ""

    text = (
        f"阶段三收官：测试集第二次也是最后一次使用，用途只有'确认阶段 A 选定的方案'"
        f"与'错误分析'，未用于任何调参或选型（选型在阶段 A 完成后即冻结）。"
        f"全量 train 重拟合后，四条序列的测试集 macro F1 为：{rank_txt}。"
        f"选定方案（{HY.SCHEME_TITLES.get(sel_key, sel_key)}）为 {sel['macro_f1']:.4f}"
        f"［{sel['ci_lo']:.4f}, {sel['ci_hi']:.4f}］，"
        f"相对同一轮重拟合的查表基线 {rows['lookup_pic']['macro_f1']:.4f} 变化 "
        f"{sel['macro_f1'] - rows['lookup_pic']['macro_f1']:+.4f}；"
        + (f"三个同名模型与 T3.2 的复现差异全部 ≤ {REPRO_TOLERANCE}（"
           f"{final['repro_check']['status']}），说明这一轮没有口径漂移。"
           if final["repro_check"]["status"] == "PASS"
           else "冒烟模式抽样运行，未做与 T3.2 的复现校验。") +
        f"错误结构上，选定方案的全部错误里有 {boundary:.1%} 是 explanation 与 "
        f"non-monetary 之间的互相误判；monetary 相关格子中，"
        f"漏报（monetary→无赔偿）占该类真实样本的 "
        f"{tax['by_scheme']['selected']['cells']['mon_to_exp']['share_of_true_class']:.1%}、"
        f"误报（无赔偿→monetary）占无赔偿样本的 "
        f"{tax['by_scheme']['selected']['cells']['exp_to_mon']['share_of_true_class']:.1%}。"
        f"四条序列的错误结构并不相同：查表几乎不预测 monetary"
        f"（预测占比 {mon['by_scheme']['lookup_pic']['predicted_share']:.2%}），"
        f"于是 {tax['by_scheme']['lookup_pic']['cells']['mon_to_exp']['share_of_true_class']:.0%} "
        f"的金钱样本被判成解释；NB 与 LightGBM 相反，把 "
        f"{tax['by_scheme']['naive_bayes']['cells']['exp_to_nonmon']['share_of_true_class']:.0%} "
        f"的解释样本判成非金钱。"
        + paired_txt +
        f"monetary 上的 precision/recall 呈一致的不对称：NB 把预测占比抬到 "
        f"{mon['by_scheme']['naive_bayes']['predicted_share']:.2%}（真实 "
        f"{mon['support_share']:.2%}），precision 只有 "
        f"{mon['by_scheme']['naive_bayes']['precision']:.4f}；查表相反，只报 "
        f"{mon['by_scheme']['lookup_pic']['predicted_share']:.2%}，"
        f"recall 因此只有 {mon['by_scheme']['lookup_pic']['recall']:.4f}。"
        + company_group_txt +
        f"归因四分法的结论：表示与任务歧义是主要约束，数据是次要约束，优化已基本用尽——"
        f"依据是学习曲线 1%≈100%、调参与种子波动都在 0.001 量级、"
        f"且所有方案挤在 "
        f"{min(r['macro_f1'] for r in rows.values()):.2f}~{max(r['macro_f1'] for r in rows.values()):.2f}"
        f" 这个窄带内。"
        f"最后必须记下一条对阶段四的警告：validation 与测试集对'哪条方案最好'的判断相反"
        f"（validation 上 NB 0.5354 最高、测试集上查表 "
        f"{cross_rows.get('lookup_pic', {}).get('test', float('nan')):.4f} 最高），"
        f"因此后续任何'在 validation 上选出的最优配置'都不能直接当成测试集的预期成绩。"
    )
    return {
        "id": 27,
        "title": "阶段三收官：选定方案的测试集确认与错误归因",
        "options": ("A. 只报选定方案的测试集分数；B. 分数 + 失败分类法 + 子组 + "
                    "monetary 专项 + 归因四分法"),
        "decision": f"报「{HY.SCHEME_TITLES.get(sel_key, sel_key)}」为最终方案，macro F1 "
                    f"{sel['macro_f1']:.4f}，并如实记录错误结构与归因",
        "text": text,
        "best_other": {"key": best_other["key"], "macro_f1": best_other["macro_f1"]},
        "selected": sel_key,
        "selected_macro_f1": sel["macro_f1"],
    }


def print_decision_log_entry(entry: dict) -> None:
    line = "=" * 104
    print(f"\n{line}")
    print(f"决策日志建议条目 #{entry['id']}：{entry['title']}")
    print(line)
    print(f"  选项：{entry['options']}")
    print(f"  结论：{entry['decision']}")
    print()
    for para in HY.wrap_cn(entry["text"], 100):
        print("  " + para)


# --------------------------------------------------------------------------- #
# 10. 自检
# --------------------------------------------------------------------------- #

def validate_results_payload(payload: dict) -> None:
    """结构自检：把契约钉死，避免下游读到半成品。"""
    if not isinstance(payload, dict):
        raise ValueError("结果负载必须是 dict")
    missing = [k for k in REQUIRED_TOP_KEYS if k not in payload]
    if missing:
        raise ValueError(f"缺少顶层字段：{missing}")

    meta = payload["meta"]
    if meta.get("test_used") is not True:
        raise ValueError("阶段 B 必须显式声明 test_used=True")
    if int(meta.get("test_use_count", 0)) != 2:
        raise ValueError(f"测试集使用次数应为 2，实际 {meta.get('test_use_count')}")
    if "未用于" not in str(meta.get("purpose", "")):
        raise ValueError("meta.purpose 必须写明测试集未用于调参或选型")

    final = payload["final_confirmation"]
    keys = [r["key"] for r in final["rows"]]
    if keys != ["lookup_pic", "naive_bayes", "lightgbm", "selected"]:
        raise ValueError(f"最终确认的方案序列不符合预期：{keys}")
    for r in final["rows"]:
        for f in ("macro_f1", "ci_lo", "ci_hi", "f1_explanation",
                  "f1_non_monetary", "f1_monetary", "confusion_matrix"):
            if r.get(f) is None:
                raise ValueError(f"{r['key']} 缺字段 {f}")
        if r["n_rows"] != final["n_test_rows"]:
            raise ValueError(f"{r['key']} 行数与测试集行数不一致")
    if not isinstance(final.get("paired_change_vs_lookup"), dict):
        raise ValueError("final_confirmation 缺 paired_change_vs_lookup（配对分析）")

    repro_status = final["repro_check"]["status"]
    if repro_status not in ("PASS", "SKIPPED"):
        raise ValueError("与 T3.2 的复现校验未通过")
    if repro_status == "SKIPPED" and not meta.get("smoke"):
        raise ValueError("非冒烟运行不允许跳过与 T3.2 的复现校验")

    tax = payload["failure_taxonomy"]["by_scheme"]
    for k in keys:
        if len(tax[k]["cells"]) != len(ERROR_CELLS):
            raise ValueError(f"{k} 的失败格子数不为 {len(ERROR_CELLS)}")

    sg = payload["subgroups"]
    for name, total in sg["totals"].items():
        if total != final["n_test_rows"]:
            raise ValueError(f"子组 {name} 行数加总 {total:,} ≠ {final['n_test_rows']:,}")

    dis = payload["disagreement_cases"]
    if dis["n_picked"] > N_DISAGREEMENT_CASES:
        raise ValueError("不一致案例超过配额")
    if sum(dis["quotas"].values()) != dis["n_picked"]:
        raise ValueError("配额之和与实际抽样数不一致")

    for name in ("data", "representation", "optimization", "task_ambiguity"):
        if not payload["attribution"].get(name):
            raise ValueError(f"归因四分法缺一类证据：{name}")

    if "27" not in payload["decision_log_suggestions"]:
        raise ValueError("缺 #27 决策日志建议")


# --------------------------------------------------------------------------- #
# 11. 打印
# --------------------------------------------------------------------------- #

def print_side_by_side(rows: list[dict], t32: dict) -> None:
    """本次最终确认与 T3.2 四模型并排打印。

    T3.2 的数字**原样引用**（不重算），本轮的四个模型重新拟合后并列，差值一栏
    就是"同一口径能不能复现"的直接读数。逻辑回归本轮没有重拟合（选定方案用 NB
    作回退模型，LR 在 T3.2 已是四模型里最弱的一条），因此只在 T3.2 一侧出现，
    这一栏写"—（未重拟合）"而不是留空——留空会被误读成 0 或缺失。
    """
    cur = {r["key"]: r for r in rows}
    order = [("lookup_pic", "纯 P×I×C 查表"),
             ("logistic_regression", "逻辑回归(C=0.1)"),
             ("naive_bayes", "MultinomialNB(alpha=0.1)"),
             ("lightgbm", "LightGBM(63 叶 / 94 轮)")]
    body = []
    for key, name in order:
        t = t32["results"].get(key)
        c = cur.get(key)
        t_txt = (f"{t['macro_f1']:.4f} [{t['ci_lo']:.4f}, {t['ci_hi']:.4f}]"
                 if t else "—")
        if c is None:
            body.append([name, "—（未重拟合）", "—", t_txt, "—"])
        else:
            body.append([name, f"{c['macro_f1']:.4f}",
                         f"[{c['ci_lo']:.4f}, {c['ci_hi']:.4f}]", t_txt,
                         f"{c['macro_f1'] - t['macro_f1']:+.4f}" if t else "—"])

    sel = cur["selected"]
    body.append([f"★ 选定方案（{HY.SCHEME_TITLES.get(sel.get('selected_scheme'), '')}）",
                 f"{sel['macro_f1']:.4f}", f"[{sel['ci_lo']:.4f}, {sel['ci_hi']:.4f}]",
                 "—（T3.2 无此方案）", "—"])
    print(f"\n与 T3.2 并排（测试集 {rows[0]['n_rows']:,} 行；"
          f"T3.2 数字原样引用，不重算）")
    print_table(["方案", "本次 macro F1", "本次 95% CI", "T3.2 macro F1 [95% CI]", "差"],
                body, aligns="lrrlr")


def print_final_table(rows: list[dict], n_test: int) -> None:
    print(f"\n最终确认（测试集 {n_test:,} 行；★ = 阶段 A 选定方案）")
    body = []
    for r in rows:
        mark = "★" if r["key"] == "selected" else " "
        body.append([
            f"{mark} {r['name']}",
            f"{r['macro_f1']:.4f}",
            f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]",
            f"{r['f1_explanation']:.4f}",
            f"{r['f1_non_monetary']:.4f}",
            f"{r['f1_monetary']:.4f}",
            f"{r['accuracy']:.4f}",
        ])
    print_table(["方案", "macro F1", "95% CI", "exp F1", "non-mon F1", "mon F1", "accuracy"],
                body, aligns="lrrrrrr")


def print_taxonomy(taxonomy: dict) -> None:
    print("\n失败分类法（行数 / 占该类真实样本比例）")
    keys = list(taxonomy["by_scheme"].keys())
    headers = ["错误格子"] + [SCHEME_TITLES.get(k, k) for k in keys]
    body = []
    for code, true_cls, pred_cls, _ in ERROR_CELLS:
        row = [f"{SHORT_LABELS[true_cls]}→{SHORT_LABELS[pred_cls]}"]
        for k in keys:
            c = taxonomy["by_scheme"][k]["cells"][code]
            row.append(f"{c['n']:,}（{c['share_of_true_class']:.1%}）")
        body.append(row)
    body.append(["全部错误"] + [
        f"{taxonomy['by_scheme'][k]['n_wrong']:,}"
        f"（{taxonomy['by_scheme'][k]['error_rate']:.2%}）" for k in keys])
    print_table(headers, body, aligns="l" + "r" * len(keys))
    print("  注：分母是该类真实样本数（不是全测试集）——'mon→exp 占金钱样本的比例'才是可解读的量。")


def print_subgroups(subgroups: dict) -> None:
    for name, title in (("product", "按 Product（前 8 类 + 其他）"),
                        ("company_seen", "按公司是否训练集已见"),
                        ("year", "按测试年份")):
        rows = subgroups["groups"][name]
        print(f"\n子组分析 · {title}")
        body = []
        for r in rows:
            body.append([
                r["label"], f"{r['n_rows']:,}", f"{r['share_of_test']:.2%}",
                fmt(r["macro_f1"]), str(r["n_classes_present"]),
                fmt(r["per_class_f1"]["explanation"]),
                fmt(r["per_class_f1"]["non-monetary"]),
                fmt(r["per_class_f1"]["monetary"]),
            ])
        print_table(["子组", "行数", "占比", "macro F1", "类别数",
                     "exp F1", "non-mon F1", "mon F1"], body, aligns="lrrrrrrr")
    print("  注：macro F1 只在**该子组实际出现过的类别**上平均（类别数一列），"
          "否则零支持类别会被记 0 分、把小类子组拖成假性崩塌。")


# --------------------------------------------------------------------------- #
# 12. 主流程
# --------------------------------------------------------------------------- #

def load_hybrid_selection(path: Path) -> dict:
    """读阶段 A 的选型结论。文件缺失就报错，绝不在测试集上重新选一次。"""
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}：阶段 B 只确认阶段 A 选定的方案，不自己选型。"
            f"请先运行 python src/model_hybrid.py"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    sel = payload.get("selection") or {}
    if sel.get("selected") not in ("hybrid_v1", "hybrid_v2", "lookup_pic", "naive_bayes"):
        raise ValueError(f"阶段 A 的 selection.selected 不可用：{sel.get('selected')}")
    return {"payload": payload, "selected": sel["selected"],
            "decision": sel.get("decision"), "checks": sel.get("checks")}


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:  # pragma: no cover
        pass

    parser = argparse.ArgumentParser(description="T3.5 阶段 B：最终确认 + 错误分析")
    parser.add_argument("--smoke", action="store_true", help="抽样冒烟")
    parser.add_argument("--output", default=None,
                        help=f"结果 JSON 路径（默认正式运行 {OUTPUT_JSON}，"
                             f"冒烟运行 {smoke_path(OUTPUT_JSON)}）")
    parser.add_argument("--csv", default=None,
                        help=f"不一致案例 CSV 路径（默认 {DISAGREEMENT_CSV}，"
                             f"冒烟 {smoke_path(DISAGREEMENT_CSV)}）")
    args = parser.parse_args(argv)
    # 冒烟默认写到 *_smoke.json：抽样运行的产物绝不能覆盖正式结论，
    # 否则下游测试读到 SKIPPED 的复现校验会以为正式运行失败过。
    if args.output is None:
        args.output = smoke_path(OUTPUT_JSON) if args.smoke else OUTPUT_JSON
    if args.csv is None:
        args.csv = smoke_path(DISAGREEMENT_CSV) if args.smoke else DISAGREEMENT_CSV

    t_all = time.perf_counter()
    line = "=" * 104
    print(line)
    print("T3.5 阶段 B：测试集最终确认 + 错误分析（阶段三收官）")
    print(line)
    print("  协议   : 读取 data/test.parquet —— 阶段三第二次使用测试集")
    print("           用途只有两个：① 确认阶段 A 选定方案；② 错误分析（不改任何配置）")
    print(f"  环境   : Python {platform.python_version()} | pandas {pd.__version__} | "
          f"sklearn {__import__('sklearn').__version__} | "
          f"psutil {'OK' if psutil else 'MISSING'}")

    selection = load_hybrid_selection(PROJECT_ROOT / HYBRID_JSON)
    selected = selection["selected"]
    print(f"  选定方案: {SCHEME_TITLES.get(selected, selected)}"
          f"（阶段 A 判定 {selection['decision']}，此处在测试集上只做确认）")

    t32 = load_t32_reference(PROJECT_ROOT / COMPARISON_JSON)
    config_check = verify_config(t32)
    print(f"  配置核对: 与 T3.2 一致 → {config_check['status']}"
          f"（LightGBM {config_check['checked']['num_leaves']} 叶 / lr "
          f"{config_check['checked']['learning_rate']:g} / "
          f"{config_check['checked']['n_rounds']} 轮；NB alpha "
          f"{config_check['checked']['nb_alpha']:g}）")

    # ---------------- 训练侧重拟合 ---------------- #
    print(f"\n{'-' * 104}")
    print("[1/6] 全量 train 重拟合（查表 / NB / LightGBM）")
    train = MF.load_parquet(PROJECT_ROOT / TRAIN_PATH,
                            ["Date received", TARGET] + FEATURES, "训练集")
    if args.smoke:
        train = MP.sample_frame(train, 300_000, seed=SEED, label="smoke 训练集")
    train_guard = MF.guard_final_fit(train)
    train_max_date = train["Date received"].max()
    n_train_rows = len(train)
    y_train_codes = MF.encode_labels_fast(train[TARGET])
    train_dist = {}
    for i, cls in enumerate(CLASSES):
        k = int((y_train_codes == i).sum())
        train_dist[cls] = {"n": k, "share": round(k / n_train_rows, 6)}
    del y_train_codes

    train_companies = HY.observed_values(train[GK.GROUP_KEY])
    print(f"  训练集 {n_train_rows:,} 行，{len(train_companies):,} 家公司"
          f"（拟合区间 {train_guard['fit_date_min']} ~ {train_guard['fit_date_max']}，"
          f"边界 {train_guard['leakage_check']}）")

    t0 = time.perf_counter()
    chain = GK.fit_lookup_chain(train)
    lookup_build_seconds = time.perf_counter() - t0
    print(f"    查表链：P×I×C {chain['n_pic_combos']:,} 个组合、P×I "
          f"{chain['n_pi_combos']:,} 个，建表 {lookup_build_seconds:.1f}s")

    nb = fit_final_nb(train)

    lgbm_params = {"num_leaves": config_check["checked"]["num_leaves"],
                   "learning_rate": config_check["checked"]["learning_rate"]}
    lgb = MF.fit_final_lightgbm(train, params=lgbm_params, n_rounds=LGBM_ROUNDS)

    del train
    gc.collect()
    _touch_peak()

    # ---------------- 测试侧 ---------------- #
    print(f"\n{'-' * 104}")
    print("[2/6] 读取测试集并生成四条预测序列")
    test = MF.load_parquet(PROJECT_ROOT / TEST_PATH,
                           ["Date received", TARGET] + FEATURES, "测试集")
    if args.smoke:
        test = MP.sample_frame(test, 200_000, seed=SEED, label="smoke 测试集")
    n_test = len(test)
    if not args.smoke and n_test != N_TEST_ROWS_REFERENCE:
        print(f"  注意：测试集 {n_test:,} 行，与阶段二记录的 {N_TEST_ROWS_REFERENCE:,} 不一致")
    guard = MF.guard_test_window(test, train_max_date)
    print(f"  时间边界：训练侧最晚 {guard['train_date_max']} < 测试侧最早 "
          f"{guard['test_date_min']} → {guard['leakage_check']}"
          f"（测试覆盖到 {guard['test_date_max']}）")

    y = MF.encode_labels_fast(test[TARGET])
    test_dist = {}
    for i, cls in enumerate(CLASSES):
        k = int((y == i).sum())
        test_dist[cls] = {"n": k, "share": round(k / n_test, 6)}
    print("  测试集类别分布：" + "，".join(
        f"{SHORT_LABELS[c]} {d['n']:,}（{d['share']:.2%}）" for c, d in test_dist.items()))

    years = test["Date received"].dt.year.to_numpy(dtype=np.int16)
    product_labels = list(test["Product"].cat.categories)
    product_codes = test["Product"].cat.codes.to_numpy()
    del test["Date received"]
    del test[TARGET]
    gc.collect()

    lk = predict_lookup(test, chain)
    print(f"    查表：命中 {lk['stats']['hit_rate']:.2%}（回退 {lk['stats']['fallback_rows']:,} 行），"
          f"{lk['stats']['seconds']:.1f}s，掩码交叉校验 {lk['stats']['cross_check']}")

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        nb_pred = MF.predict_codes_one_hot(nb["model"], nb["encoder"], test)
        nb_pred_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    print(f"    NB：预测 {nb_pred_seconds:.1f}s")

    with MP.ResourceProbe() as probe:
        t0 = time.perf_counter()
        lgbm_pred, unseen = MF.predict_codes_lightgbm(
            lgb["booster"], lgb["code_encoder"], test, n_rounds=LGBM_ROUNDS)
        lgbm_pred_seconds = time.perf_counter() - t0
    _absorb_peak(probe)
    print(f"    LightGBM：预测 {lgbm_pred_seconds:.1f}s，Company 未见比例 "
          f"{unseen['Company']['unseen_rate']:.4%}")

    company_mask, company_stats = HY.seen_company_mask(test, train_companies)
    print(f"    公司已见：{company_stats['n_seen_rows']:,} 行"
          f"（{company_stats['seen_row_share']:.2%}），未见 "
          f"{company_stats['n_rows'] - company_stats['n_seen_rows']:,} 行")

    sel_pred, sel_route = predict_selected(
        selected, lookup_pred=lk["lookup_pred"], chain_pred=lk["chain_pred"],
        nb_pred=nb_pred, pic_mask=lk["pic_mask"], company_mask=company_mask)
    print(f"    选定方案路由：走查表 {sel_route['routed_to_lookup']:,}"
          f"（{sel_route['lookup_share']:.2%}）/ 走 NB {sel_route['routed_to_nb']:,}"
          f"（{1 - sel_route['lookup_share']:.2%}）")

    # ---------------- 最终确认 ---------------- #
    print(f"\n{'-' * 104}")
    print("[3/6] 最终确认（macro F1 + 1000 次多项分布 Bootstrap）")
    rows = [
        build_metric_row("lookup_pic", SCHEME_TITLES["lookup_pic"], y, lk["lookup_pred"],
                         train_seconds=round(lookup_build_seconds, 1),
                         predict_seconds=lk["stats"]["seconds"],
                         extra={"lookup_stats": lk["stats"]}),
        build_metric_row("naive_bayes", SCHEME_TITLES["naive_bayes"], y, nb_pred,
                         train_seconds=nb["info"]["fit_seconds"],
                         predict_seconds=round(nb_pred_seconds, 1)),
        build_metric_row("lightgbm", SCHEME_TITLES["lightgbm"], y, lgbm_pred,
                         train_seconds=lgb["info"]["fit_seconds"],
                         predict_seconds=round(lgbm_pred_seconds, 1),
                         extra={"unseen_rate": unseen}),
        build_metric_row("selected", f"选定方案（{HY.SCHEME_TITLES.get(selected, selected)}）",
                         y, sel_pred,
                         extra={"selected_scheme": selected, "routing": sel_route}),
    ]
    print_final_table(rows, n_test)
    print_side_by_side(rows, t32)

    paired = paired_change_analysis(y, lk["lookup_pred"], sel_pred,
                                    base_name="纯 P×I×C 查表",
                                    new_name=f"选定方案（{HY.SCHEME_TITLES.get(selected, selected)}）")
    macro_delta = round(next(r["macro_f1"] for r in rows if r["key"] == "selected")
                        - next(r["macro_f1"] for r in rows if r["key"] == "lookup_pic"), 6)
    print()
    for para in describe_paired(paired, macro_f1_delta=macro_delta):
        for ln in HY.wrap_cn(para, 98):
            print("  " + ln)

    repro = repro_check(rows, t32, smoke=args.smoke)
    print(f"\n  与 T3.2 复现校验（容差 {REPRO_TOLERANCE}）：{repro['status']}"
          f" — {repro['note']}")
    for key, item in repro["items"].items():
        if item.get("status") == "SKIPPED":
            print(f"    {SCHEME_TITLES.get(key, key)}：无对照，跳过")
        else:
            print(f"    {SCHEME_TITLES.get(key, key)}：本次 {item['current']:.4f} vs "
                  f"T3.2 {item['t32']:.4f}（差 {item['abs_diff']:.6f}）→ {item['status']}")

    cross = build_cross_protocol(selection["payload"], rows)
    print("\n  三口径对照（同一方案在 validation / GroupKFold / 测试集）")
    cross_body = []
    for r in cross["rows"]:
        mark = "★" if r["key"] == selected else " "
        cross_body.append([f"{mark} {r['name']}", fmt(r["validation"]), fmt(r["group_kfold"]),
                           fmt(r["test"]), fmt(r["span_validation_to_test"])])
    print_table(["方案", "validation", "GroupKFold", "测试集", "极差"], cross_body,
                aligns="lrrrr")
    print(f"  {cross['note']}")

    # ---------------- 错误分析 ---------------- #
    print(f"\n{'-' * 104}")
    print("[4/6] 失败分类法与子组分析")
    preds_map = {"lookup_pic": lk["lookup_pred"], "naive_bayes": nb_pred,
                 "lightgbm": lgbm_pred, "selected": sel_pred}
    taxonomy = build_failure_taxonomy(preds_map, y)
    print_taxonomy(taxonomy)
    print("  各序列最大的错误格子：" + "；".join(
        f"{SCHEME_TITLES.get(k, k)} {v['cell']} {v['n']:,} 行"
        f"（占该序列错误 {v['share_of_errors']:.1%}）"
        for k, v in taxonomy["dominant_cell"].items()))

    subgroups = subgroup_analysis(y, sel_pred, product_codes=product_codes,
                                 product_labels=product_labels,
                                 company_mask=company_mask, years=years)
    print_subgroups(subgroups)

    print(f"\n{'-' * 104}")
    print("[5/6] 不一致案例抽样与 monetary 专项")
    sampled = sample_disagreement_cases(y, lk["lookup_pred"], nb_pred)
    disc_df = build_disagreement_frame(test, y, lk["lookup_pred"], nb_pred, sampled)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    disc_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  候选行 {sampled['n_candidates']:,}（占测试集 {sampled['candidate_share']:.2%}），"
          f"分层配额 " + "、".join(f"{k}:{v}" for k, v in sampled["quotas"].items() if v))
    print(f"  已导出 {sampled['n_picked']} 行 → {csv_path}"
          f"（{csv_path.stat().st_size / 1024:.1f} KB，UTF-8 BOM 便于 Excel 直接打开）")

    mon = monetary_analysis(rows, taxonomy, y)
    print("\n  monetary 专项")
    mon_body = [[SCHEME_TITLES.get(k, k), f"{v['precision']:.4f}", f"{v['recall']:.4f}",
                 f"{v['f1']:.4f}", f"{v['predicted_share']:.2%}", f"{v['predicted_rows']:,}"]
                for k, v in mon["by_scheme"].items()]
    print_table(["方案", "precision", "recall", "F1", "预测占比", "预测行数"], mon_body,
                aligns="lrrrrr")
    print(f"  真实 monetary 占比 {mon['support_share']:.2%}（{mon['support']:,} 行）")

    # ---------------- 归因 ---------------- #
    print(f"\n{'-' * 104}")
    print("[6/6] 错误归因四分法")
    attribution = build_attribution(
        taxonomy=taxonomy, subgroups=subgroups, test_dist=test_dist,
        train_dist=train_dist, final_rows=rows, lookup_stats=lk["stats"], cross=cross)
    titles = {"data": "数据（漂移 / 不平衡）", "representation": "表示（5 特征上限）",
              "optimization": "优化（调参 / 随机性）", "task_ambiguity": "任务歧义"}
    for key in ("data", "representation", "optimization", "task_ambiguity"):
        print(f"\n  【{titles[key]}】")
        for item in attribution[key]:
            for i, para in enumerate(HY.wrap_cn(item, 96)):
                print(("    - " if i == 0 else "      ") + para)
    print()
    for para in HY.wrap_cn(attribution["judgement"], 100):
        print("  " + para)

    # ---------------- 落盘 ---------------- #
    elapsed = time.perf_counter() - t_all
    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "script": "src/model_error_analysis.py",
            "task": "T3.5 阶段 B：测试集最终确认 + 错误分析",
            "test_used": True,
            "test_use_count": 2,
            "purpose": ("确认阶段 A 选定方案的测试集表现 + 错误分析；"
                        "未用于任何调参或选型，配置与 T3.2 完全一致"),
            "test_rows": int(n_test),
            "train_rows": int(n_train_rows),
            "smoke": bool(args.smoke),
            "seed": SEED,
            "n_bootstrap": N_BOOTSTRAP,
            "features": list(FEATURES),
            "target_classes": list(CLASSES),
            "config_check": config_check,
            "train_guard": train_guard,
            "test_guard": guard,
            "train_class_distribution": train_dist,
            "test_class_distribution": test_dist,
            "environment": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "sklearn": __import__("sklearn").__version__,
            },
            "peak_rss_mb": round(_PEAK_RSS_MB, 1) if _PEAK_RSS_MB else None,
            "memory_budget_gb": MEMORY_BUDGET_GB,
            "elapsed_seconds": round(elapsed, 1),
        },
        "final_confirmation": {
            "n_test_rows": int(n_test),
            "selected_scheme": selected,
            "selection_source": HYBRID_JSON,
            "rows": rows,
            "paired_change_vs_lookup": paired,
            "repro_check": repro,
        },
        "cross_protocol": cross,
        "failure_taxonomy": {**taxonomy, "cell_definitions": [
            {"code": c, "true": SHORT_LABELS[t], "predicted": SHORT_LABELS[p],
             "description": d} for c, t, p, d in ERROR_CELLS]},
        "subgroups": subgroups,
        "disagreement_cases": {**sampled, "csv_path": str(csv_path)},
        "monetary": mon,
        "attribution": attribution,
        "decision_log_suggestions": {},
    }
    payload["decision_log_suggestions"]["27"] = build_decision_log_entry(payload)
    validate_results_payload(payload)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\n结果已写出：{out}（{out.stat().st_size / 1024:,.1f} KB）")
    print(f"峰值内存 {_PEAK_RSS_MB:,.0f} MB（预算 {MEMORY_BUDGET_GB:.0f} GB）｜"
          f"总用时 {elapsed / 60:.1f} 分钟")

    print_decision_log_entry(payload["decision_log_suggestions"]["27"])
    print(f"\n{line}")
    print("阶段三（T3.1–T3.5）收官。测试集累计使用 2 次，均记录在案。")
    print(line)

    del test, y, lk, nb_pred, lgbm_pred, sel_pred, preds_map
    gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
