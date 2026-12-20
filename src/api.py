#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T6：HTTP API 薄封装（FastAPI）——服务层之上的第二个 Provider。

本模块只解决一个问题：**把 ``PredictionService.predict`` 的结论翻译成 HTTP 语义**，
除此之外什么都不做。

它不做的事（决策日志 #28：CLI 是主接口，HTTP 是薄封装，两层共用服务层）
--------------------------------------------------------------------
- 不校验业务规则：State 形态、字段长度、τ 弃权、monetary 披露全部在 ``service.py``；
  本模块里没有第二个 ``STATE_FORMAT_PATTERN`` / ``FIELD_MAX_LEN`` / ``LOW_CONFIDENCE_TAU``
  （``tests/test_api.py`` 有一条架构断言，把这件事钉成测试）。
- 不加工响应：``predict`` 的返回值**原样**作为 JSON body，一个键都不增删，
  连 ``probabilities`` 的键序都保持（那是编码器与模型的列序契约）。
- 不改造产物：服务层实例在 lifespan 里创建**一次**，请求路径只读 ``app.state.service``。

它做的事（只有三件）
------------------
1. **body → record**：``PredictRequest``（5 个可选字符串字段）→ ``{特征名: 值}``，
   并且**只把调用方真的给了的键放进 record**（``model_fields_set``）。这一步是 HTTP 层
   唯一"有语义"的逻辑，语义恰好是"不替调用方编造"：``"State": null`` 与"没有 State 这个键"
   是两件不同的事，服务层要靠这个区别分别给出 ``missing_value``(Product) 与 ``missing_field``。
2. **status → HTTP 码**：``ok`` / ``warning`` → 200，``rejected`` → 422。仅此一条映射。
3. **异常 → 响应**：启动失败不降级（进程直接拒绝启动）；body 校验失败折成与服务层**同形状**
   的 rejected 结果（13 键），而不是 FastAPI 默认的 ``{"detail": [...]}`` —— 两套错误形状会让
   调用方写两套解析。请求体含非法 UTF-8 字节时，FastAPI 的 body 解析会兜底抛
   ``HTTPException(400)``（T8b F2）；请求体嵌套过深让 ``json`` 解析抛 ``RecursionError`` 时
   同样落入该 400 兜底（T15，Z4-F2）。本层只拦这两种（以 ``__cause__`` 是
   ``UnicodeDecodeError`` / ``RecursionError`` 判据），都折成 422 + 13 键 + ``invalid_body``，
   其余 HTTP 异常原样委托给 FastAPI 默认处理器，不打乱 404/405 等既有行为。

端点
----
=========================  ==============================================================
``POST /predict``          单条预测。200 = 给出了答案（含 ``warning`` 档）；422 = 输入不合法
``GET /health``            就绪检查。200 = 就绪；503 = 未就绪，``reasons`` 说明原因
``GET /version``           模型版本 / sklearn 版本 / 训练数据指纹，与 ``cli.py version --json``
                           同源（同样读模型卡，不重算指纹）
=========================  ==============================================================

请求体（``PredictRequest``）
---------------------------
5 个字段全部**可选**（``str | None``）：少给一个键 = 该字段缺失（服务层判拒绝或填
``"Unknown"``）；给 ``null`` = 该字段没有值（Product 会被拒，其余按缺失处理）。未知的额外
字段**明确拒绝**（``extra="forbid"``，422 + ``invalid_body``）——静默忽略会把"字段名拼错"
变成"字段缺失"，而缺哪个字段、为什么缺，是本项目最需要能被看见的信息（与"空字符串 = 上游
字段错位"同一条判断，见 ``service.py`` 模块文档）。

响应编码
--------
JSON body 由 Starlette ``JSONResponse`` 渲染：``json.dumps(..., ensure_ascii=False)`` 后
``.encode("utf-8")``。因此：

- 中文警告文案以**原字符**输出（UTF-8 字节），不是 ``\\uXXXX`` 转义 —— 与 CLI 的 ``--json``
  同一选择，人眼可读、``json.loads`` 照样能读，字节可 diff；
- 响应头是 ``Content-Type: application/json``（**不带 charset**）：JSON 的字符编码由
  RFC 8259 规定为 UTF-8，不再用 header 协商；
- 本模块**不写第二份编码配置**：不给 ``sys.stdout`` 做 ``reconfigure``，也不改 uvicorn 的
  log config。HTTP 是"容器自己按 UTF-8 出字节"，与 CLI 的 entry-point reconfigure 是同一条
  约定（决策草稿 T5-①）在两个出口上的两种实现。

已知限制（如实写，``docs/interface.md`` §10.8 有完整版）
------------------------------------------------------
- **单进程、无并发保证**：端点写成 ``def``（同步），Starlette 会把它们丢进线程池执行，所以
  一次慢预测不会卡死 ``/health``；代价是同一个服务层实例可能被并发调用，而项目**没有**为
  并发做过验证（与 CLI §7.2 同一条限制）。要并发请起多个进程（每个进程自己加载产物）。
- **不做鉴权、不做速率限制**：本服务是本地工具定位（127.0.0.1 + 单用户 + 只读产物），
  没有任何身份概念；把它暴露到网络上需要另做网关。
- **不重载产物**：换版本 = 换进程（``CFPB_MODEL_VERSION`` 环境变量 + 重启）。

启动
----
::

    # 仓库根目录执行；--app-dir src 让 ``api:app`` 可导入
    python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000

    # 换产物版本 / 目录（默认 nb_v1 + 仓库内 models/）
    CFPB_MODEL_VERSION=nb_v2 python -m uvicorn api:app --app-dir src --port 8000

启动失败（产物缺失 / 格式不符 / sklearn 版本错配）时 lifespan 直接抛异常，uvicorn 打印
``Application startup failed`` 并以退出码 3 退出——**不存在"降级运行"的分支**。
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

# 与 service.py / cli.py 同一套 sys.path 约定：``uvicorn api:app --app-dir src`` 时本目录在
# sys.path 里，但 ``pytest`` 从仓库根跑时不一定，显式补一次更稳。
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import service as service_layer  # noqa: E402
from service import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_VERSION,
    STATUS_REJECTED,
    PredictionService,
    ServiceStartupError,
)

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

API_VERSION = "1.0"

# 服务层 status → HTTP 状态码。**这是本模块唯一的业务到协议的映射表**，只认三种取值，
# 出现第四种（服务层加档）时 KeyError 会在开发期立刻炸，而不是悄悄返回 200。
STATUS_TO_HTTP: dict[str, int] = {
    service_layer.STATUS_OK: 200,
    service_layer.STATUS_WARNING: 200,   # 低置信度仍然"给出了答案"，不是失败（与 CLI 退出码 0 同理）
    STATUS_REJECTED: 422,                # 语法合法、语义不可处理 → 422（不是 400：JSON 本身没问题）
}

# 端点返回值里 health 的两档取值。
HEALTH_READY = "ok"
HEALTH_UNAVAILABLE = "unavailable"

# API 层专属错误码：与 CLI 的 ``invalid_json`` 同性质——"服务层根本收不到这件事"的那类错误
# 只能由本层产生，故在本层定义。服务层的 ERROR_* 一律不在这里重复定义。
ERROR_INVALID_BODY = "invalid_body"

# 请求体字段名 ↔ 服务层特征名。``Submitted via`` 含空格，不能作 Python 标识符，故模型里用
# ``Submitted_via`` + alias，映射表是唯一换算处。顺序必须与 ``service.FEATURES`` 一致，
# import 期由 ``_check_field_mapping()`` 硬校验（与 cli.py 的同类校验同构）。
MODEL_FIELDS: tuple[tuple[str, str], ...] = (
    ("Product", "Product"),
    ("Issue", "Issue"),
    ("Company", "Company"),
    ("State", "State"),
    ("Submitted via", "Submitted_via"),
)

# 未就绪 / 服务未初始化时 /predict 的响应体。形状**不是** 13 键结果（那时确实没有结果），
# 只有两个键，文档 §10.3 写明：调用方按 HTTP 码分支，503 时不该去读 ``status``。
UNREADY_BODY = {
    "status": HEALTH_UNAVAILABLE,
    "detail": "服务层未就绪（应用未完成 lifespan 启动）：请查看 GET /health 的 reasons",
}

# --------------------------------------------------------------------------- #
# OpenAPI 里的响应 schema 与示例（**只描述形状**，不参与任何序列化）
# --------------------------------------------------------------------------- #
# 为什么不给 /predict 声明 response_model：那会让 FastAPI 按模型重新序列化（补默认值、
# 丢未知键、改字段名），而 13 键形状的事实源在 service._result()。
#
# 但完全不声明也不行：OpenAPI 里会变成 `"schema": {}`，`/docs` 什么都看不到。折中是**手写一份
# JSON Schema 字面量**（`RESULT_SCHEMA`）——它只进文档，不进请求/响应路径，因此不会改变任何行为；
# 键集与键序由 tests/test_api.py::test_result_schema_matches_service_shape 断言与服务层一致，
# 服务层加键而这里忘了改，测试就红。逐键语义仍以 docs/interface.md §5 为准。
#
# 另有一个 `example`（取自真实运行的一次 ok 响应）。**422 不给示例**：FastAPI 生成 OpenAPI 时会
# 把示例里值为 null 的键整条丢掉（实测：`{"b": null}` → 键消失，只有数组里的 null 保留），
# 于是 rejected 示例会显示成"没有 prediction 键"——那正好教错本接口最重要的一条（13 键恒定）。
# 所以 422 用 description 说明，形状用 nullable 的 schema 表达。
RESULT_SCHEMA: dict[str, Any] = {
    "title": "PredictResult",
    "type": "object",
    "description": "服务层 13 键结果，原样透传；逐键语义见 docs/interface.md §5。"
                   "status=rejected 时 prediction / probabilities / confidence 为 null，errors 有内容。"
                   "请求体非法 UTF-8（T8b F2）也走此形状，code=invalid_body。",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "warning", "rejected"],
                   "description": "三档结论：只表达置信度档（#30）"},
        "model_version": {"type": "string", "description": "产出这条结果的产物版本号"},
        "prediction": {"anyOf": [{"type": "string"}, {"type": "null"}],
                       "description": "预测类别；rejected 时为 null"},
        "probabilities": {"anyOf": [
            {"type": "object", "additionalProperties": {"type": "number"}},
            {"type": "null"}],
            "description": "三类概率，键序 = classes 顺序，行和 ≈ 1；rejected 时为 null"},
        "classes": {"type": "array", "items": {"type": "string"},
                    "description": "固定 3 个、顺序固定"},
        "confidence": {"anyOf": [
            {"type": "object", "additionalProperties": True,
             "description": "max_probability / tau / tier / note"},
            {"type": "null"}],
            "description": "置信度块；rejected 时为 null"},
        "unseen_company": {"type": "boolean",
                           "description": "unseen_value.Company 的便捷别名"},
        "unseen_value": {"type": "object", "additionalProperties": {"type": "boolean"},
                         "description": "逐字段（5 个）训练期未出现标记"},
        "unseen_fields": {"type": "array", "items": {"type": "string"}},
        "imputed_fields": {"type": "array", "items": {"type": "string"},
                           "description": "服务层替调用方填了 Unknown 的字段"},
        "warnings": {"type": "array", "items": {"type": "string"},
                     "description": "0–4 条面向人的提示，文案原文见 §6；不改 status"},
        "needs_review": {"type": "boolean", "description": "low tier 或判为 monetary"},
        "errors": {"type": "array", "items": {
            "type": "object",
            "properties": {"code": {"type": "string"},
                           "field": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                           "detail": {"type": "string"}},
            "required": ["code", "field", "detail"]}},
    },
    "required": ["status", "model_version", "prediction", "probabilities", "classes",
                 "confidence", "unseen_company", "unseen_value", "unseen_fields",
                 "imputed_fields", "warnings", "needs_review", "errors"],
}

PREDICT_OK_EXAMPLE: dict[str, Any] = {
    "status": "ok",
    "model_version": "nb_v1",
    "prediction": "Closed with explanation",
    "probabilities": {
        "Closed with explanation": 0.6138,
        "Closed with non-monetary relief": 0.3862,
        "Closed with monetary relief": 5.3e-08,
    },
    "classes": ["Closed with explanation",
                "Closed with non-monetary relief",
                "Closed with monetary relief"],
    "confidence": {"max_probability": 0.6138, "tau": 0.5, "tier": "high",
                   "note": "最大类别概率 0.614 ≥ τ=0.5"},
    "unseen_company": False,
    "unseen_value": {"Product": False, "Issue": False, "Company": False,
                     "State": False, "Submitted via": False},
    "unseen_fields": [],
    "imputed_fields": [],
    "warnings": [],
    "needs_review": False,
    "errors": [],
}

HEALTH_READY_EXAMPLE: dict[str, Any] = {
    "status": "ok",
    "model_version": "nb_v1",
    "sklearn_version": "1.7.2",
    "tau": 0.5,
    "checks": {"service": True, "bundle_present": True,
               "card_present": True, "sklearn_match": True},
    "reasons": [],
}


# --------------------------------------------------------------------------- #
# 输入模型（5 个可选字符串字段）
# --------------------------------------------------------------------------- #

class PredictRequest(BaseModel):
    """一条投诉的 5 个特征。

    - ``extra="forbid"``：未知字段直接 422（理由见模块文档）；
    - 每个字段都 ``str | None`` 且默认为 ``None``：模型层**不做**"必填"判断，"缺哪个字段"
      由服务层报 ``missing_field``（这样 CLI 与 API 的拒绝理由逐字相同）；
    - Pydantic 只做"类型对不对"（是不是字符串 / 是不是 JSON object），**不做**长度、格式、
      取值域判断——那些是服务层的活。
    """

    model_config = ConfigDict(extra="forbid")

    Product: str | None = Field(default=None, description="产品大类（服务层会做归并映射）")
    Issue: str | None = Field(default=None, description="问题类型（自由文本长句）")
    Company: str | None = Field(default=None, description="被投诉公司（自由文本）")
    State: str | None = Field(default=None, description="州两字母代码为主；格式非法会被服务层拒绝")
    Submitted_via: str | None = Field(
        default=None, alias="Submitted via", description="提交渠道（Web / Phone / Referral ...）"
    )


# --------------------------------------------------------------------------- #
# body → record（HTTP 层唯一"有语义"的一步）
# --------------------------------------------------------------------------- #

def to_record(payload: PredictRequest) -> dict[str, Any]:
    """只把**调用方真的给了**的键放进 record。

    ``model_fields_set`` 区分"键不存在"与"值是 null"，这正是服务层
    ``missing_field`` / ``missing_value`` 两条错误码的判据。用 ``model_dump()`` 会把 5 个键
    全部填成 ``None``，于是"少给一个字段"永远变成"给了 null"，拒绝理由就错了。
    """
    record: dict[str, Any] = {}
    for field_name, attr in MODEL_FIELDS:
        if attr in payload.model_fields_set:
            record[field_name] = getattr(payload, attr)
    return record


def _check_field_mapping() -> None:
    """请求体字段与服务层特征必须逐项对齐（顺序也一致）。import 期校验，防止悄悄少一个字段。"""
    mapped = tuple(field for field, _ in MODEL_FIELDS)
    if mapped != tuple(service_layer.FEATURES):
        raise RuntimeError(
            f"api.MODEL_FIELDS {mapped!r} 与 service.FEATURES "
            f"{tuple(service_layer.FEATURES)!r} 不一致：请求体字段必须逐项对齐"
        )


_check_field_mapping()

_FIELD_BY_ATTR = {attr: field for field, attr in MODEL_FIELDS}


# --------------------------------------------------------------------------- #
# 响应构造
# --------------------------------------------------------------------------- #

def result_response(result: Mapping[str, Any]) -> JSONResponse:
    """服务层 dict → JSON 响应。**原样透传**，只有 HTTP 码来自 ``status``。

    不用 ``response_model``：一旦给 FastAPI 一个响应模型，它就会按模型重新序列化
    （补默认值、丢未知键、改字段名），而 13 键形状的事实源在 ``service.py`` 里
    （``_result``），这里再声明一份就是第二个事实源。代价是 OpenAPI 里 /predict 的响应
    schema 只能是文字描述 + 示例（``docs/interface.md`` §10.3 给出逐键表）。
    """
    status = result.get("status")
    try:
        code = STATUS_TO_HTTP[status]
    except KeyError:  # pragma: no cover - 服务层加档时的开发期护栏
        raise RuntimeError(
            f"未知的 status={status!r}：STATUS_TO_HTTP 只认 {sorted(STATUS_TO_HTTP)}；"
            f"服务层新增档位时必须同步 HTTP 映射"
        ) from None
    return JSONResponse(content=dict(result), status_code=code)


def rejected_result(svc: PredictionService | None, errors: list[dict]) -> JSONResponse:
    """把 API 层自己发现的错误折成"与服务层同形"的 rejected 结果。

    借用 ``PredictionService._result`` 而不是手写 dict：13 键形状必须单一来源
    （同 ``cli._parse_error_result`` 的取舍，那里也有同样一条测试兜住）。
    ``svc`` 为 ``None``（lifespan 没跑）时无法借用，只能退回 503 + 两键体。
    """
    if svc is None:
        return JSONResponse(content=dict(UNREADY_BODY), status_code=503)
    return JSONResponse(
        content=svc._result(STATUS_REJECTED, errors=errors),  # noqa: SLF001 - 见 docstring
        status_code=STATUS_TO_HTTP[STATUS_REJECTED],
    )


# --------------------------------------------------------------------------- #
# 请求体校验失败 → 13 键 rejected（而不是 FastAPI 默认的 {"detail": [...]}）
# --------------------------------------------------------------------------- #

# Pydantic 的 error type → 一句人话。没列到的类型退回 Pydantic 原文（不猜、不吞）。
_BODY_ERROR_HINTS: dict[str, str] = {
    "json_invalid": "请求体不是合法 JSON（解析器原话见括号内；不回显原文，可能含敏感内容）",
    "model_type": "请求体必须是 JSON object（5 个特征组成的 dict），不接受数组 / 字符串 / 数字",
    "model_attributes_type": "请求体必须是 JSON object（5 个特征组成的 dict）",
    "extra_forbidden": "不允许的额外字段（本接口只接受 5 个特征，拼错的字段名请对照 docs/interface.md §10.3）",
    "string_type": "需要字符串或 null（数字 / 布尔 / 数组 / 嵌套对象都不是合法取值）",
}


def body_error_entries(exc: RequestValidationError) -> list[dict]:
    """Pydantic 的校验错误 → 服务层风格的 ``{code, field, detail}`` 列表。

    ``field`` 用**服务层的特征名**（``Submitted via`` 而不是 ``Submitted_via``）：调用方拿到的
    错误对象要和 ``/predict`` 正常路径上的错误对象能用同一套代码解析。
    """
    entries: list[dict] = []
    for error in exc.errors():
        loc = tuple(error.get("loc") or ())
        # loc 形如 ("body", "Product") / ("body", "Submitted via") / ("body",) / ("body", 0)
        raw = loc[1] if len(loc) > 1 else None
        field = _FIELD_BY_ATTR.get(raw, raw) if isinstance(raw, str) else None

        err_type = str(error.get("type") or "")
        hint = _BODY_ERROR_HINTS.get(err_type)
        pydantic_msg = str(error.get("msg") or "")
        context = error.get("ctx") or {}
        if err_type == "json_invalid":
            # pydantic 把解析器异常放在 ctx["error"] 里，里面带 "line 1 column 12"。
            detail = f"{hint}：{context.get('error', pydantic_msg)}"
        elif hint is not None:
            detail = hint if field is None else f"字段 {field}：{hint}"
        else:
            detail = pydantic_msg or f"请求体校验失败（type={err_type}）"

        entries.append({"code": ERROR_INVALID_BODY, "field": field, "detail": detail})

    if not entries:  # pragma: no cover - Pydantic 至少报一条
        entries.append({"code": ERROR_INVALID_BODY, "field": None,
                        "detail": "请求体校验失败（无详细信息）"})
    return entries


def body_encoding_error_entries(exc: UnicodeDecodeError) -> list[dict]:
    """请求体 UTF-8 解码失败（T8b F2）→ 与服务层同形的 ``{code, field, detail}``。

    FastAPI 在 ``request.json()`` 里遇到非法 UTF-8 时不会抛 ``RequestValidationError``，
    而是在 ``routing.get_request_handler`` 的兜底分支里包成 ``HTTPException(400)``，于是
    绕过本层的 ``RequestValidationError`` 处理器漏出 1 键 ``detail``。这里从异常链上
    认出原始 ``UnicodeDecodeError``，把它折回 422 的 13 键契约。

    ``detail`` 只带解码器原话（编码名 / 字节位置 / 字节值），不回显 body 原文——那可能含
    调用方的敏感内容，且与 CLI 的 ``invalid_json`` 同一条"不回显原文"约定。
    """
    return [{
        "code": ERROR_INVALID_BODY,
        "field": None,
        "detail": f"请求体不是合法 UTF-8（解析 body 时解码失败，原文不回显）：{exc}",
    }]


def is_body_encoding_http_error(exc: StarletteHTTPException) -> UnicodeDecodeError | None:
    """判断这个 HTTP 异常是不是"请求体解码失败"兜底出来的 400。

    双重判据：状态码 400 **且**异常链的直接原因是 ``UnicodeDecodeError``。只看 400 会把
    别的 400（例如表单解析失败）误折成编码错误；只看异常类型则漏掉 FastAPI 的包装层。
    返回原始解码异常（供 ``body_encoding_error_entries`` 取文案），不是则 ``None``。
    """
    if exc.status_code != 400:
        return None
    cause = exc.__cause__
    return cause if isinstance(cause, UnicodeDecodeError) else None


def body_depth_error_entries(exc: RecursionError) -> list[dict]:
    """请求体嵌套过深（解析器 ``RecursionError``，T15/Z4-F2）→ 与服务层同形错误对象。

    FastAPI 的 ``routing.get_request_handler`` 只把 ``json.JSONDecodeError`` 转成
    ``RequestValidationError``；其他异常（包括 CPython ``json`` 在深嵌套时抛的
    ``RecursionError``）统一包成 ``HTTPException(400, "There was an error parsing the
    body")`` 并 ``raise ... from e``。T15 在既有 ``StarletteHTTPException`` 处理器里识别
    ``__cause__`` 为 ``RecursionError`` 的 400，折成 422 + 13 键 + ``invalid_body``，不再漏
    1 键 400。``detail`` 只带解析器原话，不回显 body 原文（与编码错误同一条约定）。
    """
    return [{
        "code": ERROR_INVALID_BODY,
        "field": None,
        "detail": f"请求体嵌套过深（JSON 解析器递归深度超限，原文不回显）：{exc}",
    }]


def is_body_depth_http_error(exc: StarletteHTTPException) -> RecursionError | None:
    """判断这个 HTTP 异常是不是"JSON 解析递归超限"兜底出来的 400（T15/Z4-F2）。

    与 ``is_body_encoding_http_error`` 同一判据：状态码 400 **且**异常链的直接原因是
    ``RecursionError``；其余 400/404/405 原样交回 FastAPI 默认处理器。
    """
    if exc.status_code != 400:
        return None
    cause = exc.__cause__
    return cause if isinstance(cause, RecursionError) else None


# --------------------------------------------------------------------------- #
# 就绪检查（GET /health）
# --------------------------------------------------------------------------- #

def health_report(svc: PredictionService | None) -> tuple[int, dict]:
    """服务与产物就绪检查 → ``(HTTP 码, body)``。

    三项检查，全部**只读**、不做推理：

    - ``service``：服务层实例存在（= lifespan 跑完且没抛异常）；
    - ``bundle_present`` / ``card_present``：产物文件仍在磁盘上。进程内的产物是启动时读进
      内存的，所以这两项回答的是"**重启/复制**还能不能起来"，不是"当前进程还能不能预测"；
    - ``sklearn_match``：运行环境 sklearn 与模型卡记录一致（进程内比较，抓的是"环境被换掉"）。

    只要有一项不满足就 503 + ``reasons``：本接口存在的意义是给编排层一个"别把流量打过来"
    的信号，宁可误报不可漏报。
    """
    checks = {
        "service": svc is not None,
        "bundle_present": False,
        "card_present": False,
        "sklearn_match": False,
    }
    reasons: list[dict] = []

    runtime_sklearn = service_layer.current_sklearn_version()

    if svc is None:
        reasons.append({
            "code": "service_not_initialized",
            "detail": "服务层实例未创建：应用没走 lifespan 启动，或启动已失败（此时进程本应已退出）",
        })
    else:
        checks["bundle_present"] = svc.bundle_path.is_file()
        checks["card_present"] = svc.card_path.is_file()
        card_sklearn = (svc.card.get("environment") or {}).get("scikit_learn")
        checks["sklearn_match"] = bool(card_sklearn) and card_sklearn == runtime_sklearn

        if not checks["bundle_present"]:
            reasons.append({"code": "artifact_missing",
                            "detail": f"产物文件不存在：{svc.bundle_path}"})
        if not checks["card_present"]:
            reasons.append({"code": "artifact_missing",
                            "detail": f"模型卡不存在：{svc.card_path}"})
        if not checks["sklearn_match"]:
            reasons.append({"code": "sklearn_mismatch",
                            "detail": f"模型卡 {card_sklearn} ≠ 当前环境 {runtime_sklearn}："
                                      f"重启会拒绝启动，预测结果也不可信"})

    ready = all(checks.values())
    body = {
        "status": HEALTH_READY if ready else HEALTH_UNAVAILABLE,
        "model_version": svc.model_version if svc is not None else None,
        "sklearn_version": runtime_sklearn,
        "tau": svc.tau if svc is not None else None,
        "checks": checks,
        "reasons": reasons,
    }
    return (200 if ready else 503), body


# --------------------------------------------------------------------------- #
# 版本信息（GET /version）——与 cli.py version --json 同源：同样读模型卡，不重算
# --------------------------------------------------------------------------- #

def version_payload(svc: PredictionService) -> dict:
    """与 ``cli.py`` 的 ``version --json`` **逐键相同**的 9 个字段。

    为什么不从 ``cli`` import：``cli.py`` 的该段逻辑内嵌在 ``cmd_version`` 里（打印副作用），
    而本任务禁止改动 ``cli.py``。所以两处各自从 ``svc.card`` / ``svc.bundle`` 读数，
    由 ``tests/test_api.py::test_version_matches_cli_version_json`` 断言两份输出**完全相等**
    来保证"同源"——一致性由测试守住，而不是靠共享代码。
    """
    card = svc.card
    fingerprint = (card.get("training") or {}).get("fingerprint") or {}
    return {
        "model_version": svc.model_version,
        "bundle_format": svc.bundle.get("format"),
        "bundle_path": str(svc.bundle_path),
        "sklearn_version": service_layer.current_sklearn_version(),
        "card_sklearn_version": (card.get("environment") or {}).get("scikit_learn"),
        "features": list(svc.features),
        "classes": list(svc.classes),
        "tau": svc.tau,
        "fingerprint": fingerprint,
    }


# --------------------------------------------------------------------------- #
# 应用工厂
# --------------------------------------------------------------------------- #

def _env_default(name: str, fallback: str) -> str:
    value = os.environ.get(name)
    return value if value else fallback


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """启动时创建**唯一**的服务层实例；失败即抛，进程拒绝启动（不降级）。

    服务层构造即校验（格式号 / 版本号 / 特征顺序 / sklearn 版本），所以"能进请求路径"这件事
    在生命周期起点就已经完成。这里不把 ``ServiceStartupError`` 吞成"降级为 /health 503"：
    那等于让一个算不出正确结果的进程继续对外服务。只额外打一行**人能读**的原因
    （uvicorn 随后还会打完整 traceback 并以退出码 3 退出），因为"产物缺失 / 版本错配"属于
    预期内的运维错误，不该只有 traceback 可看。
    """
    try:
        app.state.service = PredictionService(
            app.state.model_version, models_dir=app.state.models_dir
        )
    except ServiceStartupError as exc:
        logging.getLogger("uvicorn.error").error(
            "启动失败，进程拒绝启动（不降级）：%s: %s", type(exc).__name__, exc
        )
        raise
    try:
        yield
    finally:
        app.state.service = None


def create_app(version: str | None = None,
               models_dir: str | Path | None = None) -> FastAPI:
    """构造 FastAPI 应用。服务层实例**不在**这里创建（在 lifespan 里），所以本函数很轻。"""
    app = FastAPI(
        title="CFPB 投诉处理结果三分类 API",
        version=API_VERSION,
        summary="服务层 PredictionService 的 HTTP 薄封装（不做第二份预测逻辑）",
        description=(
            "三个端点：`POST /predict`（单条预测）、`GET /health`（就绪检查）、"
            "`GET /version`（产物自述）。\n\n"
            "**响应体就是服务层的 13 键结果 dict**，逐键说明见 `docs/interface.md` §5 与 §10.3。"
            "`status=rejected` 用 HTTP 422，`ok`/`warning` 用 200。\n\n"
            "单进程、无并发保证、无鉴权、无速率限制（本地工具定位）。"
        ),
        lifespan=_lifespan,
    )
    app.state.model_version = version or _env_default("CFPB_MODEL_VERSION", DEFAULT_VERSION)
    app.state.models_dir = Path(models_dir
                               or _env_default("CFPB_MODELS_DIR", str(DEFAULT_MODELS_DIR)))
    app.state.service = None

    # ----------------------------------------------------------------- #
    # 请求体校验失败：统一折成 13 键 rejected（422）
    # ----------------------------------------------------------------- #
    @app.exception_handler(RequestValidationError)
    async def _on_validation_error(request: Request, exc: RequestValidationError):
        svc = getattr(request.app.state, "service", None)
        return rejected_result(svc, body_error_entries(exc))

    # ----------------------------------------------------------------- #
    # 请求体 UTF-8 解码失败（T8b F2）：FastAPI 把它包成 HTTPException(400)，
    # 绕开上面的 RequestValidationError 处理器。只接管"cause 是 UnicodeDecodeError"
    # 的那一种；其余 HTTPException（404 / 405 / 其它 400）原样委托默认处理器。
    # ----------------------------------------------------------------- #
    _default_http_handler = app.exception_handlers.get(StarletteHTTPException)

    @app.exception_handler(StarletteHTTPException)
    async def _on_http_error(request: Request, exc: StarletteHTTPException):
        decode_exc = is_body_encoding_http_error(exc)
        if decode_exc is not None:
            svc = getattr(request.app.state, "service", None)
            return rejected_result(svc, body_encoding_error_entries(decode_exc))
        depth_exc = is_body_depth_http_error(exc)
        if depth_exc is not None:
            # T15（Z4-F2）：与 T8b F2 同一条 400 → 422 + 13 键路径。
            svc = getattr(request.app.state, "service", None)
            return rejected_result(svc, body_depth_error_entries(depth_exc))
        if _default_http_handler is not None:
            return await _default_http_handler(request, exc)  # type: ignore[operator]
        return JSONResponse(  # pragma: no cover - FastAPI 总是注册了默认处理器
            content={"detail": exc.detail}, status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    # ----------------------------------------------------------------- #
    # POST /predict
    # ----------------------------------------------------------------- #
    @app.post(
        "/predict",
        response_model=None,
        status_code=200,
        summary="单条预测（body = 一条投诉的 5 个特征）",
        responses={
            200: {"description": "status ∈ {ok, warning}：服务层 13 键结果，原样返回",
                  "content": {"application/json": {
                      "schema": RESULT_SCHEMA, "example": PREDICT_OK_EXAMPLE}}},
            422: {"description": "status = rejected：同一 13 键结构，prediction / probabilities / "
                                 "confidence 为 null，errors[] 说明原因（含请求体非法 UTF-8，"
                                 "错误码表见 §5.1）",
                  "content": {"application/json": {"schema": RESULT_SCHEMA}}},
            503: {"description": "服务层未就绪（应用未完成启动）：2 键 body，不含结果字段"},
        },
    )
    def predict(payload: PredictRequest, request: Request):
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            return JSONResponse(content=dict(UNREADY_BODY), status_code=503)
        # 校验 / 弃权 / 披露 / 未见值标记全部发生在这一行以内，本层不看这些字段。
        return result_response(svc.predict(to_record(payload)))

    # ----------------------------------------------------------------- #
    # GET /health
    # ----------------------------------------------------------------- #
    @app.get(
        "/health",
        response_model=None,
        summary="就绪检查（服务与产物）",
        responses={
            200: {"description": "就绪：checks 全为 true",
                  "content": {"application/json": {"example": HEALTH_READY_EXAMPLE}}},
            503: {"description": "未就绪：reasons[] 给出逐项原因"},
        },
    )
    def health(request: Request):
        code, body = health_report(getattr(request.app.state, "service", None))
        return JSONResponse(content=body, status_code=code)

    # ----------------------------------------------------------------- #
    # GET /version
    # ----------------------------------------------------------------- #
    @app.get(
        "/version",
        response_model=None,
        summary="模型版本 / sklearn 版本 / 训练数据指纹",
        responses={200: {"description": "与 `python src/cli.py version --json` 逐键相同"}},
    )
    def version(request: Request):
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            return JSONResponse(content=dict(UNREADY_BODY), status_code=503)
        return JSONResponse(content=version_payload(svc), status_code=200)

    return app


# 模块级 app：``uvicorn api:app --app-dir src`` 用。产物版本 / 目录可用环境变量覆盖，
# 等价于 CLI 的 ``--model-version`` / ``--models-dir``。服务层实例在启动时才创建，
# 因此 import 本模块不会因为产物损坏而失败——那件事发生在 lifespan。
app = create_app()


# --------------------------------------------------------------------------- #
# 自检入口：python src/api.py（不起服务，只跑一遍就绪检查与服务层直连的对照）
# --------------------------------------------------------------------------- #

def _demo() -> int:
    svc = PredictionService(app.state.model_version, models_dir=app.state.models_dir)
    record = to_record(PredictRequest(**{
        "Product": "Credit reporting or other personal consumer reports",
        "Issue": "Incorrect information on your report",
        "Company": "EQUIFAX, INC.",
        "State": "GA",
        "Submitted via": "Web",
    }))
    print(f"record = {record}")
    print(f"status_to_http = {STATUS_TO_HTTP}")
    print(f"health = {health_report(svc)}")
    print(f"version.model_version = {version_payload(svc)['model_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
