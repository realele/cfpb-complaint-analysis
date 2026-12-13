#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T3：MultinomialNB 训练与持久化（不读测试集）。

本脚本只做一件事：把阶段三选定的 **MultinomialNB(alpha=0.1) + one-hot 编码器 +
标签编码映射** 作为一个整体训练出来并落盘，供后续在线/离线推理直接加载。

为什么要"整体"序列化
------------------
阶段三的 NB 是"5 个类别特征 → one-hot（7,030 列，其中 Company 6,767 类）→ 多项式
NB"这条流水线。单独存一个 ``.joblib`` 模型是没用的：**编码器一旦丢失，``Company``
的类别码就会在新的数据上重排**，同一个字符串落到别的列号，模型的
``feature_log_prob_`` 会以极隐蔽的方式错配（指标掉得"像噪声"，而不是像 bug）。
所以产物里同时带 ``encoder`` / ``model`` / 类别映射 / 特征顺序，加载方拿到的是一份
自描述的整体，不需要 import ``model_full`` 也能做"5 个原始特征值 → 三分类概率"。

训练路径与阶段三逐行相同
----------------------
复用 ``model_full`` 的既有函数，不另写一套：``load_parquet``（读盘与行数痕迹）→
``guard_final_fit``（时间边界硬门禁）→ ``encode_labels_fast``（category 整数通道）→
``fit_one_hot``（稀疏 float32、``handle_unknown='ignore'``）→
``MultinomialNB(alpha=0.1).fit`` → ``check_class_order``（断言 ``classes_`` 就是
0/1/2，防止列序错位）。任何一处换实现，"与阶段三同一模型"就不再成立。

``model_full`` 采用**函数内延迟导入**：训练时当然需要它，但加载侧
（``load_bundle`` / ``predict_proba``）不碰它——这是"加载方不需要 import
model_full"这条要求的落点，``tests/test_train_nb.py`` 用子进程验了这一点。

只读训练侧
---------
本脚本的数据入口只有 ``--train`` 一个：代码里没有任何读取测试侧文件的路径，也不调用
``model_full.evaluate_on_test``（那是全脚本唯一读测试集的地方）。测试集纪律在阶段三
已经付过一次账（审计 §4.4 记录了第 3 次读取），阶段四不再增加。

内存门禁（补审计 §7 风险 8）
--------------------------
``model_full`` 打印"峰值 1,418 MB / 预算 4096 MB → 达标"但没有断言，超限只会在
日志里出现一行字。本脚本在**写产物之前**和**写模型卡之前**各查一次峰值 RSS，超过
4 GB 就抛 ``MemoryBudgetError``，``main`` 转成非零退出码（2）。门禁只在本脚本内生效，
不改变 ``model_full`` 的行为。

运行::

    python src/train_nb.py                                   # data/train.parquet → models/
    python src/train_nb.py --train data/train.parquet --out-dir /tmp/x --version nb_v1
    python src/train_nb.py --help

产物::

    models/nb_v1.joblib           # dict：encoder + model + 类别映射 + 元信息
    models/nb_v1.model_card.json  # 版本、时间戳、环境、数据指纹、alpha、耗时、指标指针

加载（不需要 import model_full）::

    from train_nb import load_bundle, predict_proba
    bundle = load_bundle("models/nb_v1.joblib")
    proba = predict_proba(bundle, {"Product": "...", "Issue": "...", "Company": "...",
                                   "State": "...", "Submitted via": "..."})
    # proba.shape == (1, 3)，列序 = bundle["classes"] = TARGET_CLASSES
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# 让 ``python -c "import train_nb"`` 与 ``python src/train_nb.py`` 都能找到同目录模块。
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# 特征列 / 目标列 / 类别顺序的唯一来源，与阶段三同一份常量。
from cleaning import FEATURES, TARGET, TARGET_CLASSES  # noqa: E402

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TRAIN = "data/train.parquet"
DEFAULT_OUT_DIR = "models"
DEFAULT_VERSION = "nb_v1"

# 训练侧只读这 8 列：ID 与日期服务指纹和 guard，其余是 5 个特征 + 目标。
COLUMNS = ["Complaint ID", "Date received"] + list(FEATURES) + [TARGET]

# 阶段三调参的胜出点（data/model_comparison.json → tuning.naive_bayes）。写死而不用
# 参数扫描：本脚本是"按既定配置导出"，不是重新调参；重新调参属于阶段三的职责。
NB_ALPHA = 0.1

MEMORY_BUDGET_GB = 4.0

# 序列化结构的格式号：以后改 bundle 字段时，加载侧可以按这个号拒绝旧/新格式。
BUNDLE_FORMAT = "cfpb-nb-bundle/1"

# 卡片里指向阶段三指标的相对路径（不复制数值，避免二次维护后漂移）。
COMPARISON_JSON = "data/model_comparison.json"
COMPARISON_KEY = "naive_bayes"

# 训练集指纹算法标识，与卡片里 fingerprint.algorithm 字段一致。
FINGERPRINT_ALGORITHM = "sha256-sorted-complaint-id-v1"
_FP_DOMAIN = b"cfpb-train-fingerprint/v1\0"
_FP_CHUNK = 1_000_000


class MemoryBudgetError(RuntimeError):
    """峰值 RSS 超过预算。``main`` 会把它转成非零退出码。"""


# --------------------------------------------------------------------------- #
# 内存：采样与门禁
# --------------------------------------------------------------------------- #

def peaks_from(model_full_module, probe) -> float | None:
    """取"本脚本探查线程峰值"与"model_full 全局峰值"的较大者，单位 MB。

    ``model_full`` 在 ``fit_one_hot`` / ``_absorb_peak`` 里维护一份全局峰值，NB 真正
    的内存尖峰发生在 ``fit`` 中途（稀疏矩阵 + 类别表），只靠本脚本的采样线程也能看到，
    但两边都取最大值最保险——宁可高估，不可漏拦。
    """
    candidates = []
    if probe is not None and probe.peak_mb is not None:
        candidates.append(float(probe.peak_mb))
    global_peak = getattr(model_full_module, "_PEAK_RSS_MB", None)
    if global_peak:
        candidates.append(float(global_peak))
    return max(candidates) if candidates else None


def enforce_memory_budget(peak_mb: float | None, *, stage: str,
                          budget_gb: float | None = None) -> float | None:
    """峰值 RSS 超预算就抛 ``MemoryBudgetError``（严格大于，等于算达标）。

    ``budget_gb=None`` 时读模块级 ``MEMORY_BUDGET_GB``，而不是把它做成默认参数值：
    默认参数在 ``def`` 时求值，测试里 monkeypatch 模块常量就改不动门禁了。

    ``peak_mb is None``（psutil 缺失或采样失败）不拦，但由调用方打印告警：把"量不到"
    当成"没超"是静默失效，必须留痕。
    """
    if peak_mb is None:
        return None
    if budget_gb is None:
        budget_gb = MEMORY_BUDGET_GB
    limit_mb = budget_gb * 1024
    if peak_mb > limit_mb:
        raise MemoryBudgetError(
            f"峰值 RSS {peak_mb:,.0f} MB 超过预算 {limit_mb:,.0f} MB"
            f"（{budget_gb:g} GB），在{stage}处中止"
        )
    return peak_mb


# --------------------------------------------------------------------------- #
# 训练集指纹
# --------------------------------------------------------------------------- #

def fingerprint_complaint_ids(series: pd.Series) -> dict:
    """对 Complaint ID 列做"排序后聚合哈希"，返回可直接写进卡片的字典。

    算法（``sha256-sorted-complaint-id-v1``）：
      1. Complaint ID 转 int64（``pd.NA`` 记 -1），缺失个数单独计数；
      2. **升序排序**——审计 §7 风险 6 指出 ``drop_duplicates(keep='first')`` 依赖行序，
         行序一变"训练集内容"就可能变。排序让指纹只对"ID 的集合"敏感、对行序免疫，
         这样才能区分"数据变了"和"只是重新导出时行序变了"；
      3. 哈希输入 = 域前缀 ``b"cfpb-train-fingerprint/v1\\0"`` + 行数（8 字节小端 uint64）
         + 排序后数组按 100 万行分块的 int64 小端 C 序字节流；
      4. 输出 ``sha256`` 十六进制摘要。

    只按 ID 哈希、不按全部列：7 列全量哈希在 445 万行上要多花几秒且收益很低——这里要
    的是"这份 parquet 是不是上次那份"的一个廉价指纹，特征与标签的分布另由行数与阶段三
    的 ``split_stats.json`` 约束。
    """
    codes = series.to_numpy(dtype="int64", na_value=-1)
    n_missing = int((codes < 0).sum())
    ordered = np.sort(codes)

    digest = hashlib.sha256()
    digest.update(_FP_DOMAIN)
    digest.update(struct.pack("<Q", int(ordered.size)))
    for start in range(0, ordered.size, _FP_CHUNK):
        chunk = ordered[start:start + _FP_CHUNK]
        digest.update(np.ascontiguousarray(chunk).tobytes(order="C"))

    return {
        "algorithm": FINGERPRINT_ALGORITHM,
        "n_rows": int(ordered.size),
        "n_missing_ids": n_missing,
        "sha256": digest.hexdigest(),
        "description": (
            "域前缀 'cfpb-train-fingerprint/v1\\0' + 行数(8 字节小端 uint64) + "
            "排序后 Complaint ID 按 100 万行分块的 int64 小端 C 序字节流，"
            "依次追加进 sha256；排序使指纹与行序无关，缺失 ID 记 -1"
        ),
    }


# --------------------------------------------------------------------------- #
# 序列化结构：一个自描述的 dict（加载侧零依赖）
# --------------------------------------------------------------------------- #

def _version(dist_name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(dist_name)
    except Exception:  # pragma: no cover - 只在包元数据缺失时触发
        return None


def build_bundle(*, encoder, model, version: str, alpha: float,
                 train_path: str, n_rows: int, fingerprint: dict) -> dict:
    """把编码器 / 标签映射 / 模型 / 元信息装进一个 dict。

    为什么是 dict 而不是自定义小类：pickle 一个自定义类要求加载方**能 import 定义它的
    模块**（否则 ``AttributeError: Can't get attribute``）。dict 只用内置类型 +
    sklearn 对象，加载方 ``joblib.load`` 之后拿着 ``encoder`` / ``model`` 就能预测，
    连本脚本都不必 import；要便利就用本模块的 ``predict_proba`` 薄封装。
    """
    classes = list(TARGET_CLASSES)
    cardinalities = {
        col: int(len(cats)) for col, cats in zip(FEATURES, encoder.categories_)
    }
    return {
        "format": BUNDLE_FORMAT,
        "version": version,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "features": list(FEATURES),
        "target": TARGET,
        "classes": classes,
        "label_to_code": {name: i for i, name in enumerate(classes)},
        "code_to_label": {i: name for i, name in enumerate(classes)},
        "alpha": float(alpha),
        "encoder": encoder,
        "model": model,
        "n_features_one_hot": int(sum(cardinalities.values())),
        "feature_cardinalities": cardinalities,
        "train": {
            "path": train_path,
            "rows": int(n_rows),
            "fingerprint": fingerprint,
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": _version("scikit-learn"),
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "joblib": _version("joblib"),
        },
        "inference_contract": (
            "encoder.transform(df[features]) → model.predict_proba(X) → 列序 = classes；"
            "未见类别由 handle_unknown='ignore' 落成全 0 行（该特征不提供信号）"
        ),
    }


def load_bundle(path) -> dict:
    """加载产物并做最小结构校验（不 import model_full）。"""
    import joblib

    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict):
        raise TypeError(f"{path} 不是 dict 形式的产物（拿到 {type(bundle).__name__}）")
    missing = [k for k in ("format", "features", "classes", "encoder", "model")
               if k not in bundle]
    if missing:
        raise KeyError(f"{path} 缺少必需字段 {missing}")
    if bundle["format"] != BUNDLE_FORMAT:
        raise ValueError(
            f"产物格式 {bundle['format']!r} 与本代码期望的 {BUNDLE_FORMAT!r} 不一致"
        )
    return bundle


def _records_to_frame(bundle: dict, records) -> pd.DataFrame:
    """把"一行 dict / dict 列表 / DataFrame"统一成按 ``features`` 顺序排好的 DataFrame。"""
    features = list(bundle["features"])
    if isinstance(records, pd.DataFrame):
        frame = records
    elif isinstance(records, dict):
        frame = pd.DataFrame([records])
    else:
        frame = pd.DataFrame(list(records))
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise KeyError(f"输入缺少特征列 {missing}；需要 {features}")
    out = frame.loc[:, features].copy()
    for col in features:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            # category → object：避免"输入的类别表与训练期不同"时 sklearn 直接报错，
            # 取值比较仍按字符串做，未见值照旧走 ignore 分支。
            out[col] = out[col].astype(object)
    return out


def predict_proba(bundle: dict | str | Path, records) -> np.ndarray:
    """``records`` → ``(n, 3)`` 概率矩阵，列序 = ``bundle["classes"]``。

    单条记录直接传 dict；批量传 list[dict] 或 DataFrame。未见类别值不报错——one-hot
    的 ``handle_unknown='ignore'`` 把它编成全 0 行，概率仍按先验 × 其余特征给出。
    """
    if not isinstance(bundle, dict):
        bundle = load_bundle(bundle)
    frame = _records_to_frame(bundle, records)
    matrix = bundle["encoder"].transform(frame)
    return np.asarray(bundle["model"].predict_proba(matrix), dtype=np.float64)


def predict_labels(bundle: dict | str | Path, records) -> np.ndarray:
    """``records`` → 类别名数组（``argmax`` 后按 ``classes`` 反查）。"""
    if not isinstance(bundle, dict):
        bundle = load_bundle(bundle)
    classes = np.asarray(bundle["classes"], dtype=object)
    return classes[predict_proba(bundle, records).argmax(axis=1)]


# --------------------------------------------------------------------------- #
# 训练（与阶段三同一路径）
# --------------------------------------------------------------------------- #

def _import_model_full():
    """延迟导入：只有训练路径需要它，加载路径不引入。"""
    import model_full

    return model_full


def train_bundle(train_df: pd.DataFrame, *, alpha: float = NB_ALPHA,
                 version: str = DEFAULT_VERSION, train_path: str = DEFAULT_TRAIN,
                 verbose: bool = True) -> tuple[dict, dict]:
    """在 ``train_df`` 上拟合并返回 ``(bundle, card)``；不写盘，便于测试。

    步骤与 ``model_full.fit_final_one_hot`` 的 NB 分支逐行对齐：同一个
    ``guard_final_fit``、同一个 ``encode_labels_fast``、同一个 ``fit_one_hot``、
    同一个 ``MultinomialNB(alpha)``。唯一区别是本函数只拟合 NB，不拟合逻辑回归
    （那 150 秒的拟合与 NB 的产物无关）。
    """
    MF = _import_model_full()
    from sklearn.naive_bayes import MultinomialNB

    guard = MF.guard_final_fit(train_df)  # 时间边界硬门禁，超界直接抛错
    if verbose:
        print(f"[1/4] guard_final_fit: 拟合行数 {guard['n_fit_rows']:,}，"
              f"日期 {guard['fit_date_min']} ~ {guard['fit_date_max']}，"
              f"cutoff {guard['train_cutoff']} → {guard['leakage_check']}")

    t0 = time.perf_counter()
    fingerprint = fingerprint_complaint_ids(train_df["Complaint ID"])
    fingerprint_seconds = time.perf_counter() - t0
    if verbose:
        print(f"[2/4] 训练集指纹（{fingerprint['algorithm']}）："
              f"{fingerprint['sha256'][:16]}…（{fingerprint['n_rows']:,} 行，"
              f"{fingerprint_seconds:.2f}s）")

    y = MF.encode_labels_fast(train_df[TARGET])
    if verbose:
        counts = np.bincount(y, minlength=len(TARGET_CLASSES))
        print("      标签编码：" + " / ".join(
            f"{name}={count:,}" for name, count in zip(TARGET_CLASSES, counts)))

    probe = MF.MP.ResourceProbe()
    with probe:
        t0 = time.perf_counter()
        encoder = MF.fit_one_hot(train_df)                     # 稀疏 float32 + ignore
        X = encoder.transform(train_df[FEATURES])              # 与阶段三同一份矩阵口径
        encode_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        model = MultinomialNB(alpha=alpha)
        model.fit(X, y)
        fit_seconds = time.perf_counter() - t0
    MF._absorb_peak(probe)

    MF.check_class_order(model)  # classes_ 必须是 0..k-1，否则概率列序会错位
    n_features = int(X.shape[1])
    nnz = int(X.nnz)
    del X
    gc.collect()
    MF._touch_peak()

    if verbose:
        peak_text = f"，峰值 RSS {probe.peak_mb:,.0f} MB" if probe.peak_mb else ""
        print(f"[3/4] MultinomialNB(alpha={alpha:g}) 拟合完成："
              f"{n_features:,} 列 / {nnz / 1e6:.2f}M 非零元，"
              f"编码 {encode_seconds:.2f}s，拟合 {fit_seconds:.2f}s{peak_text}")

    bundle = build_bundle(
        encoder=encoder, model=model, version=version, alpha=alpha,
        train_path=train_path, n_rows=len(train_df), fingerprint=fingerprint,
    )
    # ``measurements`` 里只放本函数测得到的段耗时；``serialize_seconds`` /
    # ``total_seconds`` 由 main 在真正做那两件事时补上（写盘与全过程时长不属于训练）。
    card = build_card(
        bundle=bundle, guard=guard, version=version, alpha=alpha,
        train_path=train_path, n_rows=len(train_df),
        timing={
            "fingerprint_seconds": round(fingerprint_seconds, 2),
            "encode_seconds": round(encode_seconds, 2),
            "fit_seconds": round(fit_seconds, 2),
        },
        nnz=nnz,
    )
    return bundle, card


# --------------------------------------------------------------------------- #
# 模型卡
# --------------------------------------------------------------------------- #

def _pointer(field: str) -> str:
    """指向 ``data/model_comparison.json`` 中 NB 那一行的字段路径（只写指针）。"""
    return f"results[key={COMPARISON_KEY}].{field}"


def build_card(*, bundle: dict, guard: dict, version: str, alpha: float,
               train_path: str, n_rows: int, timing: dict, nnz: int) -> dict:
    """组装 model_card.json 的内容。

    字段分两类，混在一起会让"卡片是否可复现"没法验收：

    - **内容类**（确定性）：版本、环境版本、数据指纹、alpha、类别顺序、编码器形状、
      指标指针。两次同输入训练必须逐键相同。
    - **测量类**：``trained_at``（时间戳）与 ``measurements`` 里的耗时/峰值内存。它们
      天然每次不同，验收时按"时间戳字段"同等对待（见 docs/train_nb_verification.md）。

    测量值全部收在 ``measurements`` 一个顶层键里，正好让"除时间戳外完全一致"这句话
    可以被机械核对：不同键集合恒为 ``{trained_at, measurements}``。
    """
    return {
        "version": version,
        "model": "MultinomialNB",
        "trained_at": bundle["created_at"],
        "artifact": {
            "file": f"{version}.joblib",
            "format": BUNDLE_FORMAT,
            "contents": ["encoder(OneHotEncoder)", "model(MultinomialNB)",
                         "label_to_code", "code_to_label", "features", "classes"],
        },
        "environment": {**bundle["environment"],
                        "python_implementation": platform.python_implementation()},
        "training": {
            "train_path": train_path,
            "rows": int(n_rows),
            "columns_used": list(COLUMNS),
            "alpha": float(alpha),
            "fingerprint": bundle["train"]["fingerprint"],
            "guard": guard,
            "class_counts": _class_counts(bundle),
        },
        "encoder": {
            "n_features": bundle["n_features_one_hot"],
            "feature_cardinalities": bundle["feature_cardinalities"],
            "handle_unknown": "ignore",
            "sparse_output": True,
            "dtype": "float32",
            "nnz_millions": round(nnz / 1e6, 2),
        },
        "labels": {
            "classes": list(bundle["classes"]),
            "label_to_code": dict(bundle["label_to_code"]),
            "note": "概率列序 = classes 顺序 = 训练时的整数类别码 0/1/2",
        },
        "validation_metrics": {
            "source": COMPARISON_JSON,
            "model_key": COMPARISON_KEY,
            "selection_protocol": "meta.protocol.tuning_split / meta.protocol.selection_rule",
            "pointers": {
                "macro_f1": _pointer("macro_f1"),
                "accuracy": _pointer("accuracy"),
                "f1_explanation": _pointer("f1_explanation"),
                "f1_non_monetary": _pointer("f1_non_monetary"),
                "f1_monetary": _pointer("f1_monetary"),
                "ci_lo": _pointer("ci_lo"),
                "ci_hi": _pointer("ci_hi"),
                "per_class": _pointer("per_class"),
                "confusion_matrix": _pointer("confusion_matrix"),
                "tuning_trail": f"tuning.{COMPARISON_KEY}",
            },
            "note": "只记指针不复制数值：指标的唯一事实源是阶段三产物，卡片复述会二次漂移",
        },
        "seed": "MultinomialNB 为确定性算法，无随机状态",
        "constraints": {
            "memory_budget_gb": MEMORY_BUDGET_GB,
            "feature_columns": list(FEATURES),
        },
        "measurements": {
            **timing,
            "serialize_seconds": None,
            "total_seconds": None,
            "peak_rss_mb": None,
        },
    }


def _class_counts(bundle: dict) -> dict:
    """从 NB 的 ``class_count_`` 取训练期类别分布（拟合后即可得，不必再扫一遍标签）。"""
    counts = getattr(bundle["model"], "class_count_", None)
    if counts is None:
        return {}
    return {name: int(c) for name, c in zip(bundle["classes"], counts)}


# --------------------------------------------------------------------------- #
# 落盘
# --------------------------------------------------------------------------- #

def _resolve(path_like: str | Path) -> Path:
    """相对路径按仓库根目录解析（这样从任何 cwd 运行都指向同一份数据）。"""
    path = Path(path_like)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def save_bundle(bundle: dict, out_dir: Path, version: str) -> Path:
    """``joblib.dump`` 到 ``out_dir/version.joblib``；compress=3 只是为了仓库体积。"""
    import joblib

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{version}.joblib"
    joblib.dump(bundle, path, compress=3)
    return path


def write_card(card: dict, out_dir: Path, version: str) -> Path:
    """写卡：``sort_keys`` + 固定缩进 + 末尾换行 ⇒ 同一内容必得同一字节流。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{version}.model_card.json"
    payload = json.dumps(card, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8", newline="\n")
    return path


def _self_check(bundle_path: Path, verbose: bool = True) -> None:
    """落盘后立刻回读一次，用一条"含未见公司"的输入验概率行和为 1。

    不是仪式：joblib 写出的是二进制，压缩/对象图出问题只会在**别人加载时**才炸。
    这里花 0.1 秒把"产物能被本解释器加载并给出合法概率"钉住。
    """
    reloaded = load_bundle(bundle_path)
    frame = pd.DataFrame([{col: cats[0] for col, cats in
                           zip(reloaded["features"], reloaded["encoder"].categories_)}])
    frame.loc[0, "Company"] = "__SELF_CHECK_UNSEEN_COMPANY__"
    proba = predict_proba(reloaded, frame)
    row_sum = float(proba.sum())
    if proba.shape != (1, len(reloaded["classes"])) or abs(row_sum - 1.0) > 1e-6:
        raise AssertionError(f"回读自检失败：proba={proba!r}，行和={row_sum}")
    if verbose:
        print(f"[4/4] 回读自检通过：{bundle_path.name} 可加载，"
              f"单条未见公司输入 → 概率行和 {row_sum:.12f}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"训练 MultinomialNB(alpha={NB_ALPHA:g}) 并导出 "
                    f"<out-dir>/<version>.joblib + 模型卡",
    )
    parser.add_argument("--train", default=DEFAULT_TRAIN,
                        help=f"训练集 parquet（默认 {DEFAULT_TRAIN}）")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help=f"产物目录（默认 {DEFAULT_OUT_DIR}）")
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help=f"产物版本号（默认 {DEFAULT_VERSION}）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    MF = _import_model_full()  # 只有训练需要 model_full；加载侧不碰

    train_path = _resolve(args.train)
    out_dir = _resolve(args.out_dir)
    version = args.version

    print(f"训练 MultinomialNB(alpha={NB_ALPHA:g}) → {out_dir / (version + '.joblib')}")
    print(f"  训练集：{train_path}")

    probe = MF.MP.ResourceProbe()
    t_all = time.perf_counter()
    try:
        with probe:
            train_df = MF.load_parquet(train_path, COLUMNS, "训练集")
            bundle, card = train_bundle(
                train_df, alpha=NB_ALPHA, version=version,
                train_path=_display_path(train_path),
            )
            del train_df
            gc.collect()

            # 门禁一：写产物之前查一次。超限就什么都不落盘。
            peak = peaks_from(MF, probe)
            enforce_memory_budget(peak, stage="写产物之前")
            if peak is None:  # pragma: no cover
                print("  [warn] 采集不到 RSS，本次内存门禁失效（psutil 不可用）")

            t0 = time.perf_counter()
            bundle_path = save_bundle(bundle, out_dir, version)
            card["measurements"]["serialize_seconds"] = round(
                time.perf_counter() - t0, 2)
            _self_check(bundle_path)

            # 门禁二：序列化也吃内存，收尾再查一次。
            peak = peaks_from(MF, probe)
            enforce_memory_budget(peak, stage="写模型卡之前")
            card["measurements"]["peak_rss_mb"] = (
                round(peak, 1) if peak is not None else None)
            card["measurements"]["total_seconds"] = round(
                time.perf_counter() - t_all, 2)
            card_path = write_card(card, out_dir, version)
    except MemoryBudgetError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    peak_mb = card["measurements"]["peak_rss_mb"]
    print(f"  产物：{bundle_path}（{bundle_path.stat().st_size / 1e6:.2f} MB）")
    print(f"  模型卡：{card_path}")
    print(f"  训练行数 {card['training']['rows']:,}，"
          f"one-hot {card['encoder']['n_features']:,} 列，"
          f"峰值 RSS {peak_mb:,.0f} MB / 预算 {MEMORY_BUDGET_GB * 1024:,.0f} MB → 达标")
    print(f"  总用时 {card['measurements']['total_seconds']:.1f}s")
    return 0


def _display_path(path: Path) -> str:
    """卡片里尽量写相对于仓库根的路径（换机器可读），仓库外的写绝对路径。"""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
