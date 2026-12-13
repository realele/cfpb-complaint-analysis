#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/api.py 的自动化测试（阶段四 T6：HTTP API 薄封装）。

本文件要钉住四件事（与 ``tests/test_cli.py`` 的四条一一对应，因为两个 Provider 共享同一份
服务层，契约也必须共享）：

  1. **HTTP 语义**——``ok``/``warning`` → 200、``rejected`` → 422；非法 JSON / 非 object body /
     未知字段 / 类型错都在 422 这一档里被拦下，且 body 仍是**服务层 13 键形状**（不是 FastAPI
     默认的 ``{"detail": [...]}``），调用方只需要一套解析代码；
  2. **响应就是服务层的 dict**——逐键相等（不是"包含"），``probabilities`` 的键序保持；
  3. **"API 不做判断"这条架构约束**——源码里没有第二份校验规则（没有 State 正则、没有长度上限、
     没有 τ、没有披露文案），全部判断来自 ``PredictionService``；
  4. **就绪与启动**——``/health`` 三态检查、``/version`` 与 ``cli.py version --json`` 逐键相同、
     启动失败时进程拒绝启动（lifespan 抛异常，而非"降级成 503 继续服务"）。

测试策略：``TestClient`` + **session 级** fixture。服务层实例只在 lifespan 里创建一次，
所以整个文件只加载一次产物（实测本文件 27 个用例共 3.6 s，全量预算 < 60 s 很宽松）。
"启动失败"用 ``monkeypatch`` 替换 ``api.PredictionService``，不必真的把 sklearn 环境搞坏。

编码：``ensure_ascii=False`` 是 ``JSONResponse`` 的行为，本文件用**字节**断言它
（``resp.content`` 里有 UTF-8 中文、没有 ``\\uXXXX`` 转义），而不是靠读文本猜。

纪律：不读 ``data/test.parquet``；不重训；不调 τ；不复制业务规则；总耗时 < 60 s。

运行::

    pytest tests/test_api.py -v
    pytest -q                     # 全量
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import api  # noqa: E402
import cleaning as C  # noqa: E402
import cli  # noqa: E402
import service as S  # noqa: E402

MODELS = ROOT / "models"
REAL_BUNDLE = MODELS / "nb_v1.joblib"
REAL_CARD = MODELS / "nb_v1.model_card.json"
API_PATH = SRC / "api.py"

CLASSES = list(C.TARGET_CLASSES)
EXP, NONMON, MON = CLASSES

# 与 tests/test_service.py、tests/test_cli.py 同一批真实输入：ok 档 0.614、低置信度 0.442（判 monetary）。
OK_RECORD = {
    "Product": "Credit reporting or other personal consumer reports",
    "Issue": "Incorrect information on your report",
    "Company": "EQUIFAX, INC.",
    "State": "GA",
    "Submitted via": "Web",
}
LOW_CONF_RECORD = {
    "Product": "Credit card",
    "Issue": "Getting a credit card",
    "Company": "Bread Financial Holdings, Inc.",
    "State": "PA",
    "Submitted via": "Web",
}
# 只在 State 上非法的记录：用来证明"格式校验在服务层，API 不预判"。
BAD_STATE_RECORD = {**OK_RECORD, "State": "12345"}


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="session")
def artifacts_present() -> None:
    if not (REAL_BUNDLE.exists() and REAL_CARD.exists()):
        pytest.skip("models/nb_v1.joblib / .model_card.json 不存在（未导出产物）")


@pytest.fixture(scope="session")
def svc(artifacts_present) -> S.PredictionService:
    """独立于 API 的服务层实例：只作为"响应应该等于什么"的基线。"""
    return S.PredictionService("nb_v1", models_dir=MODELS)


@pytest.fixture(scope="session")
def client(artifacts_present):
    """session 级 TestClient：``with`` 进入时才跑 lifespan（= 加载产物一次）。"""
    with TestClient(api.create_app()) as test_client:
        yield test_client


def rejected_codes(resp) -> list[tuple[str | None, str | None]]:
    return [(e["code"], e["field"]) for e in resp.json()["errors"]]


# --------------------------------------------------------------------------- #
# 1. POST /predict：ok / warning → 200，响应 == 服务层 dict
# --------------------------------------------------------------------------- #

def test_predict_ok_returns_200_and_service_dict_verbatim(client, svc):
    resp = client.post("/predict", json=OK_RECORD)

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["prediction"] == EXP

    # 逐键相等（不是"包含"）：API 层不许加工、裁剪、改名
    assert payload == svc.predict(OK_RECORD)
    assert len(payload) == 13
    # 列序 = classes 顺序（编码器/模型的契约，HTTP 序列化不许打乱）
    assert list(payload["probabilities"]) == CLASSES
    assert abs(sum(payload["probabilities"].values()) - 1.0) <= 1e-6


def test_predict_warning_tier_is_200_not_4xx(client, svc):
    """低置信度是"给了答案但不确定"，不是客户端错误——必须是 200（对应 CLI 退出码 0）。"""
    resp = client.post("/predict", json=LOW_CONF_RECORD)

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "warning"
    assert payload["prediction"] == MON
    assert payload["needs_review"] is True
    # monetary 强制披露必须随响应到达（不是只在 CLI 里存在）
    assert any("precision≈0.18" in w for w in payload["warnings"])
    assert payload == svc.predict(LOW_CONF_RECORD)


# --------------------------------------------------------------------------- #
# 2. POST /predict：rejected → 422，且错误结构与服务层同形
# --------------------------------------------------------------------------- #

def test_predict_missing_fields_422_same_key_set_as_service(client, svc):
    resp = client.post("/predict", json={"Product": "Credit card"})
    payload = resp.json()

    assert resp.status_code == 422
    assert payload["status"] == "rejected"
    assert payload["prediction"] is None and payload["probabilities"] is None
    assert set(payload) == set(svc.predict({})), "422 的 body 也必须是 13 键服务层形状"
    assert payload == svc.predict({"Product": "Credit card"}), "拒绝理由必须逐字来自服务层"
    assert {e["field"] for e in payload["errors"]} == set(C.FEATURES) - {"Product"}


def test_predict_null_product_is_missing_value_not_missing_field(client):
    """``{"Product": null}``（键在、值空）与"没有 Product 键"是两件事，服务层给不同错误码。
    这条钉的是 ``to_record`` 用 ``model_fields_set`` 而不是 ``model_dump()``。"""
    explicit_null = client.post("/predict", json={**OK_RECORD, "Product": None})
    absent = client.post("/predict", json={k: v for k, v in OK_RECORD.items() if k != "Product"})

    assert explicit_null.status_code == absent.status_code == 422
    assert rejected_codes(explicit_null) == [(S.ERROR_MISSING_VALUE, "Product")]
    assert rejected_codes(absent) == [(S.ERROR_MISSING_FIELD, "Product")]


def test_predict_state_format_rejection_comes_from_service(client):
    """State 形态校验是服务层的规则；API 只负责把 422 和那条 detail 原样送出去。"""
    resp = client.post("/predict", json=BAD_STATE_RECORD)

    assert resp.status_code == 422
    assert rejected_codes(resp) == [(S.ERROR_INVALID_FORMAT, "State")]
    assert "形态非法" in resp.json()["errors"][0]["detail"]


def test_predict_empty_string_is_passed_through_as_empty_string(client):
    """``"State": ""`` 是"给了空值"（上游错位信号），API 不许把它改写成"缺字段"或填 Unknown。"""
    resp = client.post("/predict", json={**OK_RECORD, "State": "  "})

    assert resp.status_code == 422
    assert rejected_codes(resp) == [(S.ERROR_EMPTY_STRING, "State")]


def test_predict_unseen_value_still_predicts_200(client):
    """训练期没见过的公司 / 州不是错误：200 + unseen_fields（与 CLI §3.2 第 4 行一致）。"""
    resp = client.post("/predict", json={**OK_RECORD, "Company": "__NOT_A_REAL_COMPANY__",
                                         "State": "ZZ"})
    payload = resp.json()

    assert resp.status_code == 200
    assert payload["status"] == "ok"
    assert payload["unseen_fields"] == ["Company", "State"]
    assert payload["unseen_company"] is True


# --------------------------------------------------------------------------- #
# 3. 请求体本身不合法：非法 JSON / 非 object / 未知字段 / 类型错 → 422 + invalid_body
# --------------------------------------------------------------------------- #

def test_malformed_json_422_with_service_shaped_body(client, svc):
    resp = client.post("/predict", content=b'{"Product": "Credit card"',
                       headers={"content-type": "application/json"})

    assert resp.status_code == 422
    payload = resp.json()
    assert set(payload) == set(svc.predict({})), "非法 JSON 也要回到 13 键形状"
    assert rejected_codes(resp) == [(api.ERROR_INVALID_BODY, None)]
    assert "不是合法 JSON" in payload["errors"][0]["detail"]


@pytest.mark.parametrize("body", [[1, 2, 3], "just a string", 42, True])
def test_non_object_body_422(client, body):
    resp = client.post("/predict", json=body)

    assert resp.status_code == 422
    assert rejected_codes(resp) == [(api.ERROR_INVALID_BODY, None)]
    assert "JSON object" in resp.json()["errors"][0]["detail"]


def test_unknown_extra_field_is_rejected_not_ignored(client):
    """``extra="forbid"``：未知字段明确拒绝（静默忽略会把"字段名拼错"变成"字段缺失"）。"""
    resp = client.post("/predict", json={**OK_RECORD, "Bogus": "x"})

    assert resp.status_code == 422
    assert rejected_codes(resp) == [(api.ERROR_INVALID_BODY, "Bogus")]
    assert "额外字段" in resp.json()["errors"][0]["detail"]


def test_wrong_value_type_422_and_field_name_uses_service_spelling(client):
    """值是数字 → Pydantic 拦下；但 ``field`` 用服务层的写法（``Submitted via`` 带空格），
    这样正常路径与请求体错误路径的错误对象可以用同一套代码解析。"""
    bad_product = client.post("/predict", json={**OK_RECORD, "Product": 42})
    bad_via = client.post("/predict", json={**OK_RECORD, "Submitted via": ["Web"]})

    assert bad_product.status_code == bad_via.status_code == 422
    assert rejected_codes(bad_product) == [(api.ERROR_INVALID_BODY, "Product")]
    assert rejected_codes(bad_via) == [(api.ERROR_INVALID_BODY, "Submitted via")]


# --------------------------------------------------------------------------- #
# 4. GET /health
# --------------------------------------------------------------------------- #

def test_health_ready_200(client):
    resp = client.get("/health")
    payload = resp.json()

    assert resp.status_code == 200
    assert payload["status"] == api.HEALTH_READY
    assert payload["checks"] == {"service": True, "bundle_present": True,
                                 "card_present": True, "sklearn_match": True}
    assert payload["reasons"] == []
    assert payload["model_version"] == "nb_v1"
    assert payload["sklearn_version"] == S.current_sklearn_version()


def test_health_503_when_bundle_disappears(client, monkeypatch, tmp_path):
    """产物被删 / 被挪走 → 503 + 结构化原因（不是 500、不是抛异常）。"""
    monkeypatch.setattr(client.app.state.service, "bundle_path", tmp_path / "gone.joblib")

    resp = client.get("/health")
    payload = resp.json()

    assert resp.status_code == 503
    assert payload["status"] == api.HEALTH_UNAVAILABLE
    assert payload["checks"]["bundle_present"] is False
    assert [r["code"] for r in payload["reasons"]] == ["artifact_missing"]
    assert "gone.joblib" in payload["reasons"][0]["detail"]


def test_health_503_when_sklearn_drifts_from_card(client, monkeypatch):
    """进程内 sklearn 与模型卡不一致 → 503：这类错配不会让预测抛异常，只会让结果静静变错。"""
    monkeypatch.setattr(api.service_layer, "current_sklearn_version", lambda: "1.9.0")

    resp = client.get("/health")

    assert resp.status_code == 503
    assert resp.json()["checks"]["sklearn_match"] is False
    assert [r["code"] for r in resp.json()["reasons"]] == ["sklearn_mismatch"]


def test_services_absent_gives_503_on_all_endpoints(client, monkeypatch):
    """lifespan 没跑（服务层实例为 None）时三个端点都必须是 503，不许 500、不许猜结果。"""
    monkeypatch.setattr(client.app.state, "service", None)

    for method, path in (("post", "/predict"), ("get", "/health"), ("get", "/version")):
        resp = getattr(client, method)(path, **({"json": OK_RECORD} if method == "post" else {}))
        assert resp.status_code == 503, path
        assert resp.json()["status"] == api.HEALTH_UNAVAILABLE
        assert resp.json()["reasons" if path == "/health" else "detail"]


# --------------------------------------------------------------------------- #
# 5. GET /version：与 CLI 同源
# --------------------------------------------------------------------------- #

def test_version_matches_cli_version_json(client, capsys):
    """``GET /version`` 与 ``python src/cli.py version --json`` 必须逐键相同。

    两处各自读模型卡（``cli.py`` 本任务不许改，无法共享一个函数），"同源"由这条断言守住：
    字段名、bundle 格式、sklearn 版本、指纹、τ 任一漂移都会红。
    """
    assert cli.main(["version", "--json"]) == cli.EXIT_OK
    cli_payload = json.loads(capsys.readouterr().out)

    resp = client.get("/version")

    assert resp.status_code == 200
    assert resp.json() == cli_payload


def test_version_fingerprint_is_read_from_card_not_recomputed(client):
    card = json.loads(REAL_CARD.read_text(encoding="utf-8"))
    payload = client.get("/version").json()

    assert payload["fingerprint"] == card["training"]["fingerprint"]
    assert payload["card_sklearn_version"] == payload["sklearn_version"]
    assert payload["classes"] == CLASSES
    assert payload["tau"] == S.LOW_CONFIDENCE_TAU


# --------------------------------------------------------------------------- #
# 6. 启动失败：进程拒绝启动（不降级）
# --------------------------------------------------------------------------- #

def test_startup_failure_aborts_app_instead_of_degrading(monkeypatch):
    """monkeypatch 一个"版本错配就炸"的服务层：进入 lifespan 必须抛，而不是起来一个
    /health 503、/predict 503 的空壳（那等于静默降级）。"""
    calls = {"n": 0}

    def boom(*args, **kwargs):
        calls["n"] += 1
        raise S.SklearnVersionMismatch("1.7.2", "1.9.0", "nb_v1")

    monkeypatch.setattr(api, "PredictionService", boom)
    app = api.create_app()

    with pytest.raises(S.SklearnVersionMismatch) as excinfo:
        with TestClient(app):
            pass

    assert calls["n"] == 1, "构造只该尝试一次，不许重试 / 不许降级"
    assert "1.9.0" in str(excinfo.value) and "1.7.2" in str(excinfo.value)
    assert app.state.service is None, "启动失败后不得留下半个服务实例"


# --------------------------------------------------------------------------- #
# 7. OpenAPI / 文档端点
# --------------------------------------------------------------------------- #

def test_openapi_json_and_docs_are_served(client):
    schema = client.get("/openapi.json")
    docs = client.get("/docs")

    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert set(paths) == {"/predict", "/health", "/version"}
    # 请求体 schema 必须来自 Pydantic 模型（5 个可选字符串字段，extra 禁止）
    body_schema = schema.json()["components"]["schemas"]["PredictRequest"]
    assert set(body_schema["properties"]) == {"Product", "Issue", "Company", "State", "Submitted via"}
    assert body_schema["additionalProperties"] is False
    assert docs.status_code == 200 and "text/html" in docs.headers["content-type"]


def test_result_schema_matches_service_shape(svc):
    """OpenAPI 里的响应 schema 与示例只是文档，但**键集与键序**必须等于服务层。

    服务层加/删一个键而 ``RESULT_SCHEMA`` 忘了改，`/docs` 就会教错形状——这条断言让它红。
    """
    baseline = svc.predict(OK_RECORD)
    properties = api.RESULT_SCHEMA["properties"]

    assert set(properties) == set(baseline)
    assert list(properties) == list(baseline), "schema 的属性顺序应与服务层键序一致"
    assert api.RESULT_SCHEMA["required"] == list(baseline), "13 个键在 rejected 时也存在，故全部 required"
    # 可空的三个键（rejected 时确实为 null）必须是 nullable，其余不许写成 nullable
    for key in ("prediction", "probabilities", "confidence"):
        assert any(option.get("type") == "null" for option in properties[key]["anyOf"]), key
    for key in ("status", "classes", "warnings", "errors", "needs_review"):
        assert "anyOf" not in properties[key], key

    # 示例：键集与键序都对齐，且值类型与 schema 相符
    assert list(api.PREDICT_OK_EXAMPLE) == list(baseline)
    assert api.PREDICT_OK_EXAMPLE["status"] == S.STATUS_OK
    assert list(api.PREDICT_OK_EXAMPLE["probabilities"]) == CLASSES


def test_openapi_rejected_response_has_schema_but_no_example(client):
    """422 只给 schema、不给示例：FastAPI 生成 OpenAPI 时会把示例里值为 null 的键整条丢掉，
    于是 rejected 示例会显示成"没有 prediction 键"，正好教错"13 键恒定"这条。"""
    responses = client.get("/openapi.json").json()["paths"]["/predict"]["post"]["responses"]

    assert set(responses["422"]["content"]["application/json"]["schema"]["properties"]) == \
        set(api.RESULT_SCHEMA["properties"])
    assert "example" not in responses["422"]["content"]["application/json"]
    assert "null" in responses["422"]["description"]


# --------------------------------------------------------------------------- #
# 8. 响应编码：UTF-8 原字符（ensure_ascii=False）
# --------------------------------------------------------------------------- #

def test_response_body_is_raw_utf8_not_escaped(client):
    """中文警告以 UTF-8 字节直接出现在 body 里（不是 ``\\uXXXX``）。

    这条把 §10.6 写进文档的编码约定变成可执行的断言：``JSONResponse`` 用
    ``ensure_ascii=False`` + ``.encode("utf-8")``，REST 客户端 ``json.loads`` 两种都能读，
    但只有前者能让人用 ``curl | grep`` 直接看到中文、也让字节 diff 可读。
    """
    resp = client.post("/predict", json=LOW_CONF_RECORD)

    assert resp.status_code == 200
    assert "application/json" in resp.headers["content-type"]
    assert "定量披露".encode("utf-8") in resp.content
    assert b"\\u5b9a\\u91cf" not in resp.content, "不该出现 \\uXXXX 转义形态的中文"
    assert json.loads(resp.content.decode("utf-8"))["status"] == "warning"


# --------------------------------------------------------------------------- #
# 9. 架构约束：API 里没有第二套业务规则
# --------------------------------------------------------------------------- #

def test_api_does_not_reimplement_business_rules():
    """架构断言：``api.py`` **的代码里**没有第二份业务规则。

    检查的是 **AST**（Name / Attribute / import），不是原始文本：``api.py`` 的模块文档里
    会写出 ``STATE_FORMAT_PATTERN`` 这些名字来说明"它们不在这里"——按文本扫描会把
    "声明自己没有"误判成"真的有"，那种断言会逼着人把文档写坏。
    """
    tree = ast.parse(API_PATH.read_text(encoding="utf-8"))

    identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    identifiers |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    # 不复制规则常量：格式正则、长度上限、τ、披露文案、清洗规则函数都不能出现在代码里。
    # 例外：``service_layer.FEATURES`` 允许被**读**——``_check_field_mapping()`` 靠它做字段
    # 对齐校验，那是"防止漂移"的检查，不是"重写规则"。
    for name in ("STATE_FORMAT_PATTERN", "FIELD_MAX_LEN", "LOW_CONFIDENCE_TAU",
                 "MONETARY_PRECISION_DISCLOSURE", "normalize_product",
                 "FILL_UNKNOWN_COLUMNS", "is_missing"):
        assert name not in identifiers, f"api.py 的代码里不应出现 {name}（那是服务层的规则）"
    # 不 import 清洗模块（连"顺手用一下 normalize_product"的入口都不要留）
    assert "cleaning" not in imported, f"api.py 不应 import cleaning，实际 import：{sorted(imported)}"
    # 不定义本地校验函数（防止有人图省事在 API 层重写一遍）
    assert not hasattr(api, "validate")

    # 请求体字段必须与服务层特征逐项对齐（顺序也一致）——对齐检查本身允许 import 服务层
    assert tuple(field for field, _ in api.MODEL_FIELDS) == tuple(S.FEATURES)


def test_status_to_http_mapping_is_the_only_business_mapping():
    """三档 → HTTP 码的映射表必须与服务层的三档常量一一对应，且 warning 与 ok 同为 200。"""
    assert api.STATUS_TO_HTTP == {S.STATUS_OK: 200, S.STATUS_WARNING: 200, S.STATUS_REJECTED: 422}
    assert set(api.STATUS_TO_HTTP) == {S.STATUS_OK, S.STATUS_WARNING, S.STATUS_REJECTED}
