#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T4：在线预测服务层（单条记录 → 三分类结果 + 校验 / 弃权 / 披露）。

这个模块要解决的问题只有一个：**把"5 个字段的一条投诉"变成"可以被系统消费的一段结构化
判断"，并且把"不该给答案的时候不给答案"写进代码里。**

为什么不能直接调 ``cleaning.clean_data``
--------------------------------------
``docs/phase4_audit.md`` §5 已经证明它不可用：硬依赖目标列 ``Company response to
consumer``（线上投诉还没有结果）与 ``Complaint ID``；去重 / 映射表统计 / 整列字符串处理
都是批量语义；内部还直接 ``print()``。所以本模块实现独立的**单条 preprocess**，但
**规则不复制**：``PRODUCT_NORMALIZATION`` 的归并一律走 ``cleaning.normalize_product``，
``FEATURES`` / ``FILL_UNKNOWN_COLUMNS`` 直接 import，``"Unknown"`` 的填充条件与
``cleaning.clean_data`` 逐字一致。改规则只改 ``cleaning.py``，这里跟着变。

与批量清洗的三处**有意差异**（都在测试里钉住）
--------------------------------------------
1. 空字符串直接拒绝（批量会把空白的 State / Submitted via 填成 ``"Unknown"``）。
   线上必须能区分"调用方没给这个字段"（→ 填 ``"Unknown"``，正常预测）和"给了一个空值"
   （→ 上游字段错位的信号，拒绝）；
2. 不做去重、不打日志、不统计映射表行数；
3. 追加**格式**校验（见下）。

State 的两条边界（本任务要求写清楚的那条）
--------------------------------------
- **格式非法 → 拒绝**：strip 后必须匹配 ``STATE_FORMAT_PATTERN``（ASCII 字母开头，仅含
  字母 / 空格 / ``.`` / ``'`` / ``-``）。纯数字（``"12345"``）、邮编（``"94103"``）、
  符号汤（``"!!@#"``）、mojibake 与任何非 ASCII 取值（含中文州名）都落在这条线上。
  理由：该字段在训练期 64 个取值里**全部**是 USPS 两字母代码 + ``"Unknown"`` + 一个
  全大写长名；字段里出现数字或非 ASCII 通常意味着列错位 / 编码损坏，静默把它当"未见值"
  会把上游 bug 埋进预测结果里。
- **格式合法但训练期没出现过 → 打标记、照常预测**：``"ZZ"``、``"California"`` 走
  ``unseen_value["State"]=True``，one-hot 落成全 0 行（``handle_unknown="ignore"``），
  概率仍由其余特征与先验给出。这是"新州名/新写法"的正常通道，不能拒绝。
- 其余 4 个字段不做格式校验：``Company`` 是 6,767 个自由文本取值，``Issue`` 是长句，
  对它们套格式白名单只会误杀合法输入（决策记录见 ``docs/decision_log.md`` 阶段四草稿）。

三档输出（决策 #30）
------------------
``status`` 只表达**置信度档**，不混装"有没有附加信息"：

===========  =========================================================
``"ok"``     正常预测
``"warning"`` ``最大类别概率 < τ``（``LOW_CONFIDENCE_TAU``=0.55，T7 标定值，
             见 ``data/tau_calibration.json``）
``"rejected"`` 输入不合法，``prediction`` / ``probabilities`` 为 ``None``，``errors`` 有内容
===========  =========================================================

未见取值与 monetary 披露只写进 ``warnings`` 并置 ``needs_review``，**不改** ``status``：
把"提醒"和"置信度不足"拆成两个信号，报告里才能分开统计（决策草稿 T4-②）。

启动期硬校验（防静默错配）
------------------------
- ``bundle["format"] != "cfpb-nb-bundle/1"`` → ``BundleIntegrityError``；
- 卡片 ``environment.scikit_learn`` ≠ 当前 ``sklearn.__version__`` → ``SklearnVersionMismatch``
  （审计实测过 sklearn 1.9.0 加载 1.7.2 产物只抛 ``InconsistentVersionWarning`` 就照常
  预测，指标以"像噪声"的方式崩掉——这类错配必须在启动时炸，不能进请求路径）。

用法::

    from service import PredictionService

    svc = PredictionService(version="nb_v1")          # 默认 models/
    out = svc.predict({"Product": "Credit card", "Issue": "Getting a credit card",
                       "Company": "SYNCHRONY FINANCIAL", "State": "IL",
                       "Submitted via": "Web"})
    out["status"], out["prediction"], out["confidence"]["max_probability"]

    # 校验不过时不会抛异常，而是：
    # {"status": "rejected", "errors": [{"code": "missing_field", "field": "Company", ...}], ...}
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import sklearn

# 让 ``python -c "import service"`` 与 ``python src/service.py`` 都能找到同目录模块。
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# 规则与结构的唯一来源：清洗常量 / Product 归并函数来自 cleaning，
# bundle 结构与"5 特征 → 概率"的编码预测来自 train_nb。这里不复制任何一份。
from cleaning import FILL_UNKNOWN_COLUMNS, FEATURES, normalize_product  # noqa: E402
import train_nb  # noqa: E402

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_VERSION = "nb_v1"

# 产物格式号：与 train_nb 共用同一个常量，避免两处各写一份字符串后漂移。
BUNDLE_FORMAT = train_nb.BUNDLE_FORMAT

# 清洗规则里"空值 → Unknown"的填值，与 cleaning.FILL_UNKNOWN_COLUMNS 配套使用。
UNKNOWN_VALUE = "Unknown"

# --- 状态与错误码 --------------------------------------------------------- #
STATUS_OK = "ok"
STATUS_WARNING = "warning"
STATUS_REJECTED = "rejected"

ERROR_INVALID_RECORD = "invalid_record"   # 整个入参不是 dict / Mapping
ERROR_MISSING_FIELD = "missing_field"     # 5 个特征里缺了某个键
ERROR_MISSING_VALUE = "missing_value"     # 键在、值是 None/NaN（仅 Product 拒绝）
ERROR_INVALID_TYPE = "invalid_type"       # 值不是 str（int / list / bool ...）
ERROR_EMPTY_STRING = "empty_string"       # strip 后为空串
ERROR_TOO_LONG = "too_long"               # 超过 FIELD_MAX_LEN
ERROR_INVALID_FORMAT = "invalid_format"   # 仅 State：形态不像州名

# --- 输入校验阈值 --------------------------------------------------------- #
# 训练期实测最长取值（data/train.parquet 全表扫描，2026-12-13）：
# Product 55 / Issue 80 / Company 88 / State 36 / Submitted via 11。
# 阈值取 200：约为最长合法值的 2.3 倍，合法长公司名不会被误拒，而"粘进来一整段投诉正文"
# 或"塞了 10 KB 垃圾"这类畸形输入会被挡在编码之前（one-hot 前的那一步不值得处理它们）。
FIELD_MAX_LEN = 200

# State 形态白名单：ASCII 字母开头，其余只允许字母 / 空格 / '.' / "'" / '-'。
# 覆盖训练期全部 64 个取值（两字母代码、"Unknown"、"UNITED STATES MINOR OUTLYING ISLANDS"），
# 同时排除纯数字、带数字的邮编、符号汤与非 ASCII 串。边界论证见模块 docstring。
STATE_FORMAT_PATTERN = re.compile(r"^[A-Za-z][A-Za-z .'\-]*$")

# --- 置信度与披露 --------------------------------------------------------- #
# τ = 0.55：由 T7 标定（``scripts_dev/calibrate_tau.py``，只用 train 内部的 2023 年行
# 1,291,331 行，未读 test.parquet）。规则是"在 15% 复核产能内、触发组错误率 ≥ 50% 的最大
# τ"；两个口径（nb_v1 拟合内 / 只用 ≤2022 重拟合）给出几乎相同的触发率（14.44% / 14.09%）
# 与复核命中率（53.1% / 55.2%）。完整网格、代价曲线、产能阶梯与已知限制见
# ``data/tau_calibration.json``（数字的唯一事实源）；报告素材见 ``docs/tau_calibration.md``。
#
# 为什么不是 0.5：NB 的最大类概率被压在 0.42~1.0，0.50~0.55 这一带挤着 14% 的行，占位 0.5
# 卡在悬崖左边一格，实测只触发 0.098%（口径 A）/ 0.178%（口径 B）——等于没有弃权档。
LOW_CONFIDENCE_TAU = 0.55

LOW_CONFIDENCE_WARNING = (
    "最大类别概率 {p:.3f} < τ={tau:g}（τ 由 train 内部 2023 年验证集标定，"
    "见 data/tau_calibration.json）：置信度不足，建议人工复核"
)

# monetary 类的定量披露。写成常量是为了报告能整句引用、测试能逐字比对；
# 数字来源：阶段三测试集 NB 的 per-class precision/recall（data/model_comparison.json，
# 审计 §7 风险 9 复述为 precision 0.18 / recall 82.3%）。指标的唯一事实源仍是那个 JSON，
# 这里只是把"必须随预测一起出现的那句话"固定下来。
MONETARY_PRECISION_DISCLOSURE = (
    "定量披露：monetary relief 类历史 precision≈0.18（阶段三测试集，recall≈0.82），"
    "即该类预测中约八成是误报——请把本结果当作「需要人工核实是否已获赔」的线索，"
    "不得直接作为赔付结论。"
)

# monetary 类的名称（= cleaning.TARGET_CLASSES[2]）。构造时校验它确实在产物 classes 里，
# 这样"哪个类要带强制披露"不依赖写死的下标，也不会在类别顺序调整后静默失效。
MONETARY_CLASS = "Closed with monetary relief"

UNSEEN_WARNING = (
    "字段取值训练期未出现：{fields}（对应 one-hot 全 0 行，这几列不参与本行判断）"
)

PROBABILITY_SUM_TOLERANCE = 1e-6


# --------------------------------------------------------------------------- #
# 启动期异常
# --------------------------------------------------------------------------- #

class ServiceStartupError(RuntimeError):
    """服务无法安全启动的基类。构造阶段抛出，绝不进请求路径。"""


class BundleIntegrityError(ServiceStartupError):
    """产物本身不可信：格式号不符、版本号对不上、缺字段、特征顺序不同。"""


class SklearnVersionMismatch(ServiceStartupError):
    """卡片记录的 sklearn 版本与当前环境不一致。"""

    def __init__(self, expected: str, actual: str, version: str = ""):
        self.expected = expected
        self.actual = actual
        self.model_version = version
        super().__init__(
            f"sklearn 版本不一致，拒绝启动：模型卡 environment.scikit_learn={expected}，"
            f"当前环境 sklearn={actual}（产物 {version or '未知版本'}）。"
            f"版本错配不会报错，只会让指标以难以察觉的方式崩掉，故在此硬拦。"
        )


def current_sklearn_version() -> str:
    """当前环境的 sklearn 版本（单点读取，测试可 monkeypatch 它模拟错配）。"""
    return sklearn.__version__


# --------------------------------------------------------------------------- #
# 缺失值判定
# --------------------------------------------------------------------------- #

def is_missing(value: Any) -> bool:
    """"没有值"的三种形态：``None``、浮点 NaN、``pd.NA`` / ``pd.NaT``。

    刻意不用 ``pd.isna``：它对 list / ndarray 返回数组，会让"是不是缺失"这个问题
    在非法类型上抛错——而非法类型必须走 ``invalid_type`` 分支，不是这里。
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return value is pd.NA or value is pd.NaT


# --------------------------------------------------------------------------- #
# 服务主体
# --------------------------------------------------------------------------- #

class PredictionService:
    """加载一份版本化 NB 产物，对单条记录给出三分类结果。

    构造即校验（格式 / 版本 / sklearn 环境），任何一项不过就抛 ``ServiceStartupError``
    子类；之后 ``predict`` 对任何输入都不抛未捕获异常。
    """

    def __init__(self, version: str = DEFAULT_VERSION, *,
                 models_dir: str | Path = DEFAULT_MODELS_DIR):
        self.model_version = version
        models_dir = Path(models_dir)
        self.models_dir = models_dir
        self.bundle_path = models_dir / f"{version}.joblib"
        self.card_path = models_dir / f"{version}.model_card.json"

        for path in (self.bundle_path, self.card_path):
            if not path.exists():
                raise ServiceStartupError(
                    f"找不到产物文件 {path}；先用 `python src/train_nb.py --version "
                    f"{version}` 导出，或检查 models_dir"
                )

        self.card = json.loads(self.card_path.read_text(encoding="utf-8"))

        try:
            bundle = train_nb.load_bundle(self.bundle_path)
        except (ValueError, KeyError, TypeError) as exc:
            # load_bundle 的校验失败一律换成本模块的自定义异常：调用方只需要认一种异常。
            raise BundleIntegrityError(
                f"{self.bundle_path} 不是本服务能读的产物：{exc}"
            ) from exc

        # load_bundle 已经查过一次格式号；这里显式再查，服务层不假设"上游校验一定够严"。
        if bundle.get("format") != BUNDLE_FORMAT:
            raise BundleIntegrityError(
                f"产物格式 {bundle.get('format')!r} ≠ 期望 {BUNDLE_FORMAT!r}"
                f"（{self.bundle_path}）"
            )
        if bundle.get("version") != version:
            raise BundleIntegrityError(
                f"产物内部版本号 {bundle.get('version')!r} 与请求的 {version!r} 不一致"
            )
        if list(bundle.get("features", [])) != list(FEATURES):
            raise BundleIntegrityError(
                f"产物特征顺序 {bundle.get('features')!r} ≠ cleaning.FEATURES {FEATURES!r}；"
                f"编码列序会错位，拒绝启动"
            )
        if self.card.get("version") != version:
            raise BundleIntegrityError(
                f"模型卡版本 {self.card.get('version')!r} 与请求的 {version!r} 不一致"
            )

        expected = (self.card.get("environment") or {}).get("scikit_learn")
        if not expected:
            raise BundleIntegrityError(
                f"模型卡 {self.card_path} 缺 environment.scikit_learn，无法做版本校验"
            )
        actual = current_sklearn_version()
        if expected != actual:
            raise SklearnVersionMismatch(expected, actual, version)

        self.bundle = bundle
        self.classes = list(bundle["classes"])
        self.features = list(bundle["features"])
        self.tau = LOW_CONFIDENCE_TAU
        if MONETARY_CLASS not in self.classes:
            raise BundleIntegrityError(
                f"产物 classes {self.classes!r} 里没有 {MONETARY_CLASS!r}；"
                f"强制披露将失效，拒绝启动"
            )
        # 训练期类别集合：一个特征一个 frozenset，用于"未见取值"判定。
        self._categories = {
            col: frozenset(cats)
            for col, cats in zip(self.features, bundle["encoder"].categories_)
        }

    # ----------------------------------------------------------------- #
    # 1. 输入校验（预测之前完成，只收集错误、不抛异常）
    # ----------------------------------------------------------------- #

    def validate(self, record: Any) -> list[dict]:
        """返回错误列表（空列表 = 通过）。每项含 ``code`` / ``field`` / ``detail``。"""
        if not isinstance(record, Mapping):
            return [{
                "code": ERROR_INVALID_RECORD,
                "field": None,
                "detail": f"需要 dict/Mapping，实际收到 {type(record).__name__}",
            }]

        errors: list[dict] = []
        for field in self.features:
            if field not in record:
                errors.append({
                    "code": ERROR_MISSING_FIELD,
                    "field": field,
                    "detail": f"缺少字段 {field!r}（5 个特征都必须出现）",
                })
                continue
            errors.extend(self._validate_value(field, record[field]))
        return errors

    def _validate_value(self, field: str, value: Any) -> list[dict]:
        if is_missing(value):
            if field == "Product":
                # cleaning 对 Product 缺失是"不处理，由上游 SQL 过滤"；单条服务无法补这个值，
                # 也不能假装它不存在（那等于把主特征静默丢掉），故拒绝。
                return [{
                    "code": ERROR_MISSING_VALUE,
                    "field": field,
                    "detail": "Product 不接受缺失（清洗契约要求上游非空）；其余字段缺失按各自的填充/透传规则处理",
                }]
            return []

        if not isinstance(value, str):
            return [{
                "code": ERROR_INVALID_TYPE,
                "field": field,
                "detail": f"需要 str 或缺失，实际收到 {type(value).__name__}",
            }]

        stripped = value.strip()
        if not stripped:
            return [{
                "code": ERROR_EMPTY_STRING,
                "field": field,
                "detail": "空字符串：调用方要么不给这个键（按缺失处理），要么给一个真值",
            }]

        if len(value) > FIELD_MAX_LEN:
            return [{
                "code": ERROR_TOO_LONG,
                "field": field,
                "detail": f"长度 {len(value)} 超过上限 {FIELD_MAX_LEN}",
            }]

        if field == "State" and not STATE_FORMAT_PATTERN.match(stripped):
            return [{
                "code": ERROR_INVALID_FORMAT,
                "field": field,
                "detail": (
                    f"State={value!r} 形态非法：要求 ASCII 字母开头，仅含字母/空格/.'-；"
                    f"训练期未出现但形态合法的取值（如 'ZZ'）不会被拒，只会打未见值标记"
                ),
            }]
        return []

    # ----------------------------------------------------------------- #
    # 2. 单条预处理（规则与 cleaning 同源）
    # ----------------------------------------------------------------- #

    def preprocess(self, record: Mapping[str, Any]) -> pd.DataFrame:
        """5 个字段的一条记录 → ``1 × 5`` 的 DataFrame（列序 = ``FEATURES``）。

        只应用清洗规则，**不做校验**（校验在 ``predict`` 里先跑）；因此本方法在测试里被
        直接调用来做"批量-在线逐行比对"。
        """
        return self._prepare(record)[0]

    def _prepare(self, record: Mapping[str, Any]) -> tuple[pd.DataFrame, list[str]]:
        """preprocess 的实现 + "哪些字段是服务替调用方补的 Unknown"清单。

        清单与填充在同一个循环里产出，避免两处各写一份"什么算缺失"的判定后悄悄漂移
        （``_unseen_markers`` 直接吃这份清单，不再重复判断）。

        规则与 ``cleaning.clean_data`` 的对应关系：

        - ``State`` / ``Submitted via``：缺失或纯空白 → ``"Unknown"``，非缺失值 strip
          （与 ``FILL_UNKNOWN_COLUMNS`` 那段逐字一致，含"先 strip 再判空"的顺序）；
        - ``Product``：交给 ``cleaning.normalize_product``（小写 + strip 后查表，命中才改写，
          未命中**原样保留**——所以本方法对已清洗输入是幂等的）；
        - ``Issue`` / ``Company``：透传（不填充、不 strip），与清洗契约一致。
        """
        values: dict[str, Any] = {}
        imputed: list[str] = []
        for field in self.features:
            value = record[field] if field in record else None
            if field in FILL_UNKNOWN_COLUMNS:
                if is_missing(value) or (isinstance(value, str) and not value.strip()):
                    values[field] = UNKNOWN_VALUE
                    imputed.append(field)
                else:
                    values[field] = value.strip()
            else:
                # Issue / Company / Product：不 strip、不填充，原样透传；
                # Product 的归并在下面由 normalize_product 完成。
                values[field] = None if is_missing(value) else value

        frame = pd.DataFrame([values], columns=list(self.features)).astype(object)
        normalized, _mapping = normalize_product(frame["Product"])
        frame["Product"] = normalized.astype(object)
        return frame, imputed

    # ----------------------------------------------------------------- #
    # 3. 预测
    # ----------------------------------------------------------------- #

    def predict(self, record: Mapping[str, Any]) -> dict:
        """单条记录 → 结构化结果。任何输入都不抛未捕获异常。"""
        errors = self.validate(record)
        if errors:
            return self._result(STATUS_REJECTED, errors=errors)

        frame, imputed = self._prepare(record)
        probabilities = np.asarray(self._predict_proba(frame), dtype=float)[0]

        order = int(np.argmax(probabilities))
        prediction = self.classes[order]
        max_p = float(probabilities[order])

        unseen_value = self._unseen_markers(frame, imputed)
        unseen_fields = [f for f in self.features if unseen_value[f]]
        low_confidence = max_p < self.tau

        warnings: list[str] = []
        if unseen_fields:
            warnings.append(UNSEEN_WARNING.format(fields="、".join(unseen_fields)))
        if low_confidence:
            warnings.append(LOW_CONFIDENCE_WARNING.format(p=max_p, tau=self.tau))
        if prediction == MONETARY_CLASS:
            # 硬性要求：monetary 预测必须带这条定量披露，与置信度无关。
            warnings.append(MONETARY_PRECISION_DISCLOSURE)

        confidence = {
            "max_probability": max_p,
            "tau": self.tau,
            "tier": "low" if low_confidence else "high",
            "note": (
                LOW_CONFIDENCE_WARNING.format(p=max_p, tau=self.tau)
                if low_confidence else
                f"最大类别概率 {max_p:.3f} ≥ τ={self.tau:g}"
            ),
        }

        # 概率行和异常 = 编码器 / 模型列序错配的典型征兆；不吞掉，写进 warnings。
        row_sum = float(probabilities.sum())
        if abs(row_sum - 1.0) > PROBABILITY_SUM_TOLERANCE:
            warnings.append(
                f"概率行和 {row_sum:.6f} 偏离 1 超过 {PROBABILITY_SUM_TOLERANCE:g}，"
                f"疑似编码器与模型错配，结果不可信"
            )

        return self._result(
            STATUS_WARNING if low_confidence else STATUS_OK,
            probabilities={name: float(p)
                           for name, p in zip(self.classes, probabilities)},
            prediction=prediction,
            confidence=confidence,
            unseen_value=unseen_value,
            imputed_fields=imputed,
            warnings=warnings,
            # "需要人介入"的两个来源分开记：低置信度（会改 status）与 monetary 强制披露
            # （只加 warnings）。合成一个布尔量方便下游排队，但不影响 status 的三档语义。
            needs_review=bool(low_confidence or prediction == MONETARY_CLASS),
        )

    def _unseen_markers(self, frame: pd.DataFrame,
                        imputed: list[str]) -> dict[str, bool]:
        """逐字段判"训练期未出现"。

        只看**调用方真的给了值**的字段：缺失后被填成 ``"Unknown"`` 的 State / Submitted via
        不算"未见取值"（它压根没有取值），改记在 ``imputed_fields``。所以本方法依赖
        ``_prepare`` 产出的 ``imputed`` 清单，而不是自己再判一次缺失。
        """
        unseen_value: dict[str, bool] = {}
        for field in self.features:
            if field in imputed:
                unseen_value[field] = False
                continue
            value = frame.at[0, field]
            unseen_value[field] = bool(
                isinstance(value, str) and value not in self._categories[field]
            )
        return unseen_value

    def _predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """编码 + 概率。单独一层是为了让测试能定点替换（monkeypatch）概率。

        真实实现直接复用 ``train_nb.predict_proba``：它内部做
        ``encoder.transform(df[features]) → model.predict_proba``，列序 = ``classes``。
        """
        return train_nb.predict_proba(self.bundle, frame)

    # ----------------------------------------------------------------- #
    # 4. 结果形状（无论哪一档，键集合恒定）
    # ----------------------------------------------------------------- #

    def _result(self, status: str, *, probabilities: dict | None = None,
                prediction: str | None = None, confidence: dict | None = None,
                unseen_value: dict[str, bool] | None = None,
                imputed_fields: list[str] | None = None,
                warnings: list[str] | None = None,
                needs_review: bool = False,
                errors: list[dict] | None = None) -> dict:
        unseen_value = unseen_value or {f: False for f in self.features}
        return {
            "status": status,
            "model_version": self.model_version,
            "prediction": prediction,
            "probabilities": probabilities,
            "classes": list(self.classes),
            "confidence": confidence,
            "unseen_company": bool(unseen_value.get("Company", False)),
            "unseen_value": unseen_value,
            "unseen_fields": [f for f in self.features if unseen_value.get(f)],
            "imputed_fields": list(imputed_fields or []),
            "warnings": list(warnings or []),
            "needs_review": bool(needs_review),
            "errors": list(errors or []),
        }


# --------------------------------------------------------------------------- #
# 自检入口：python src/service.py
# --------------------------------------------------------------------------- #

def _demo() -> int:
    """一条正常输入 + 一条拒绝输入的真实调用（输出即 T4 证据里的实录）。"""
    svc = PredictionService(DEFAULT_VERSION)
    record = {
        "Product": "Credit reporting or other personal consumer reports",
        "Issue": "Incorrect information on your report",
        "Company": "EQUIFAX, INC.",
        "State": "GA",
        "Submitted via": "Web",
    }
    for label, item in (("正常输入", record),
                        ("缺字段 + 非法 State", {"Product": "Credit card",
                                                 "Issue": "Getting a credit card",
                                                 "State": "12345"})):
        print(f"[{label}] {svc.predict(item)}")
    return 0


if __name__ == "__main__":
    print(f"sklearn {sklearn.__version__} / τ={LOW_CONFIDENCE_TAU}（T7 标定值）")
    raise SystemExit(_demo())
