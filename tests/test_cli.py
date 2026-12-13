#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""src/cli.py 的自动化测试（阶段四 T5：命令行接口）。

本文件要钉住的是四件事：

  1. **退出码契约**——0（含 warning）/ 1（有 rejected）/ 2（服务启动失败）/ 3（输入或参数错误），
     每个码至少一条用例；
  2. **批量的逐行容错与顺序对应**——坏 JSON 行、被拒绝行、正常行混在一个文件里，输出仍与输入
     逐行对应，末尾汇总数正确；
  3. **"CLI 不做判断"这条架构约束**——输出键集与服务层完全一致、代码里没有第二份校验规则
     （没有 STATE 格式正则、没有 τ、没有字段长度上限），全部判断都来自 ``PredictionService``；
  4. **入口真的能用**——``python src/cli.py version`` 子进程跑得通（不是只能在测试里 import），
     且输出字节与进程代码页无关（``__main__`` 的 ``_configure_stdio`` 把 stdout 钉成 UTF-8）。

测试策略：除入口冒烟（第 7 节，用 ``subprocess``）外，其余全部同进程调 ``cli.main(argv)``，
靠它返回 ``int`` 而不直接退出来断言退出码；模拟"服务启动失败"用 ``monkeypatch`` 替换
``cli.PredictionService``（不必真的把 sklearn 版本搞坏）。

**子进程一律按 UTF-8 解码**（``run_cli`` 统一收口）：``subprocess.run(text=True)`` 的默认解码
用的是 **locale 编码**，与 CLI 实际的 stdout 编码可以不一致。本机（代码页 936）实测过
``UnicodeDecodeError: 'gbk' codec can't decode byte 0x8f``——CLI 现在把 stdout 钉成 UTF-8，
读的一方也必须钉成 UTF-8，否则测试会在 GBK 控制台上假红。

纪律：不读 ``data/test.parquet``；不重训；不调 τ；总耗时 < 60 s（实测约 8 s + 三次子进程启动）。

运行::

    pytest tests/test_cli.py -v
    pytest -q                     # 全量
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cleaning as C  # noqa: E402
import cli  # noqa: E402
import service as S  # noqa: E402

MODELS = ROOT / "models"
REAL_BUNDLE = MODELS / "nb_v1.joblib"
REAL_CARD = MODELS / "nb_v1.model_card.json"
CLI_PATH = SRC / "cli.py"

CLASSES = list(C.TARGET_CLASSES)
EXP, NONMON, MON = CLASSES

# 与 tests/test_service.py 同一批真实输入：ok 档 0.614、低置信度 0.442（判 monetary）。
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

# 混合批量的 6 行输入（顺序 = 断言里的顺序）。第 7 个"行"是尾随空行，用来验证空行被跳过。
MIXED_LINES = [
    OK_RECORD,                                              # 1 ok
    LOW_CONF_RECORD,                                        # 2 warning（且判 monetary）
    {"Product": "Credit card", "Issue": "Getting a credit card"},   # 3 rejected：缺 3 个字段
    {"Product": "Debt collection", "Issue": "Attempts to collect debt not owed",
     "Company": "__NOT_A_REAL_COMPANY__", "State": "ZZ",
     "Submitted via": "Web"},                               # 4 ok，但 2 个未见取值
    {"Product": 42, "Issue": None, "Company": "X", "State": "CA",
     "Submitted via": "Web"},                               # 5 rejected：invalid_type
    "this line is not json at all",                          # 6 rejected：invalid_json
]


# --------------------------------------------------------------------------- #
# Fixtures / 小工具
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="session")
def artifacts_present() -> None:
    """真实产物不存在时跳过（新克隆的仓库只有代码，没有 1 GB 级的 joblib）。"""
    if not (REAL_BUNDLE.exists() and REAL_CARD.exists()):
        pytest.skip("models/nb_v1.joblib / .model_card.json 不存在（未导出产物）")


@pytest.fixture(scope="session")
def svc(artifacts_present) -> S.PredictionService:
    """服务层实例，仅用于"键集基线"与"顺序"对照——不参与任何 CLI 断言的实现。"""
    return S.PredictionService("nb_v1", models_dir=MODELS)


def write_jsonl(path: Path, lines: list) -> Path:
    """把 dict 写成 JSONL；str 行原样写入（用于造坏 JSON 行）。"""
    body = []
    for line in lines:
        body.append(line if isinstance(line, str) else json.dumps(line, ensure_ascii=False))
    path.write_text("\n".join(body) + "\n\n", encoding="utf-8")  # 末尾多一个空行
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """起子进程跑一次 ``python src/cli.py ...``，**输出按 UTF-8 解码**。

    这是本文件里唯一的 ``subprocess`` 出口（"encoding 只写一遍"）。两个参数都不是随手加的：

    - ``encoding="utf-8"``：不给它，``subprocess.run(text=True)`` 会退回 ``locale`` 编码解码
      （本机代码页 936 → gbk），而 CLI 把 stdout 钉成 UTF-8，于是中文句子的首字节 0x8f 直接
      撞出 ``UnicodeDecodeError: 'gbk' codec can't decode byte 0x8f``——测试进程自己炸，
      被测代码却没错，属于最坏的假红。
    - ``errors="replace"``：真出现编码错位时，让断言看到"这一行是乱码"（U+FFFD），而不是让
      读取线程抛异常、``stdout`` 变成 ``None`` 再在下游 ``TypeError`` 里丢失线索。
    """
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *args],
        cwd=str(ROOT),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=env,
    )


# --------------------------------------------------------------------------- #
# 1. predict：ok 路径与缺字段
# --------------------------------------------------------------------------- #

def test_predict_ok_exit_code_zero(artifacts_present, capsys):
    code = cli.main(["predict",
                     "--product", OK_RECORD["Product"], "--issue", OK_RECORD["Issue"],
                     "--company", OK_RECORD["Company"], "--state", OK_RECORD["State"],
                     "--via", OK_RECORD["Submitted via"]])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK == 0
    assert "状态：ok" in out
    assert f"预测类别：{EXP}" in out
    assert "模型版本：nb_v1" in out
    # 人类可读版必须有概率表（三类各一行）与置信度说明
    for name in CLASSES:
        assert name in out
    assert "置信度：" in out and "tier=high" in out
    assert "警告：无" in out


def test_predict_warning_tier_still_exits_zero(artifacts_present, capsys):
    """低置信度是"给了答案但不确定"，不是失败——退出码必须是 0，否则管道会把正常的
    弃权信号当成崩溃来重试。"""
    code = cli.main(["predict", "--product", LOW_CONF_RECORD["Product"],
                     "--issue", LOW_CONF_RECORD["Issue"],
                     "--company", LOW_CONF_RECORD["Company"],
                     "--state", LOW_CONF_RECORD["State"],
                     "--via", LOW_CONF_RECORD["Submitted via"]])
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "状态：warning" in out
    assert "建议人工复核" in out
    assert "tier=low" in out


def test_predict_missing_field_exits_one_and_names_the_field(artifacts_present, capsys):
    """不给 --company：CLI 不填默认值，把"缺键"原样交给服务层 → rejected + 退出码 1。"""
    code = cli.main(["predict", "--product", "Credit card",
                     "--issue", "Getting a credit card", "--state", "IL", "--via", "Web"])
    out = capsys.readouterr().out

    assert code == cli.EXIT_REJECTED == 1
    assert "状态：rejected" in out
    assert "Company" in out and "[missing_field]" in out
    # 被拒绝时不该伪造概率
    assert "概率" not in out


def test_predict_empty_string_is_not_treated_as_missing(artifacts_present, capsys):
    """``--state ""`` 是"给了空值"，不是"没给"：服务层报 empty_string，而 CLI 不许改写成
    缺字段、也不许替它填 Unknown。"""
    code = cli.main(["predict", "--product", "Credit card", "--issue", "Getting a credit card",
                     "--company", "EQUIFAX, INC.", "--state", "", "--via", "Web"])
    out = capsys.readouterr().out

    assert code == cli.EXIT_REJECTED
    assert "[empty_string]" in out and "State" in out


# --------------------------------------------------------------------------- #
# 2. predict --json：单行、可解析、键集 = 服务层
# --------------------------------------------------------------------------- #

def test_predict_json_is_single_line_and_key_set_matches_service(artifacts_present, svc, capsys):
    code = cli.main(["predict", "--product", OK_RECORD["Product"],
                     "--issue", OK_RECORD["Issue"], "--company", OK_RECORD["Company"],
                     "--state", OK_RECORD["State"], "--via", OK_RECORD["Submitted via"],
                     "--json"])
    raw = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert raw.count("\n") == 1, "--json 必须是一行（管道按行解析）"
    payload = json.loads(raw)

    baseline = svc.predict(OK_RECORD)
    assert set(payload) == set(baseline), "JSON 键集必须与服务层逐键相同"
    assert len(payload) == 13
    assert payload == json.loads(json.dumps(baseline, ensure_ascii=False))
    # 列序 = classes 顺序（接口契约，不能因为 json 排序而改变）
    assert list(payload["probabilities"]) == CLASSES
    assert payload["status"] == "ok"


def test_predict_json_rejected_keeps_same_key_set(artifacts_present, svc, capsys):
    cli.main(["predict", "--product", "Credit card", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert payload["status"] == "rejected"
    assert payload["prediction"] is None and payload["probabilities"] is None
    assert set(payload) == set(svc.predict({}))
    assert {e["field"] for e in payload["errors"]} == set(C.FEATURES) - {"Product"}


# --------------------------------------------------------------------------- #
# 3. batch：混合输入、顺序对应、汇总数、退出码
# --------------------------------------------------------------------------- #

def test_batch_mixed_input_is_row_aligned_and_exits_one(artifacts_present, svc,
                                                        tmp_path, capsys):
    src_path = write_jsonl(tmp_path / "in.jsonl", MIXED_LINES)
    dst_path = tmp_path / "out.jsonl"

    code = cli.main(["batch", "--input", str(src_path), "--output", str(dst_path)])
    captured = capsys.readouterr()
    results = read_jsonl(dst_path)

    # 退出码：存在 rejected → 1
    assert code == cli.EXIT_REJECTED == 1
    # 一行进一行出（尾随空行被跳过，不算第 7 条）
    assert len(results) == len(MIXED_LINES) == 6
    assert [r["status"] for r in results] == [
        "ok", "warning", "rejected", "ok", "rejected", "rejected"]

    # 顺序对应：逐行核对"这一行是那一条输入的预测"
    assert results[0]["prediction"] == EXP
    assert results[1]["prediction"] == MON
    assert results[1]["needs_review"] is True
    assert [e["code"] for e in results[2]["errors"]] == [S.ERROR_MISSING_FIELD] * 3
    assert {e["field"] for e in results[2]["errors"]} == {"Company", "State", "Submitted via"}
    assert results[3]["status"] == "ok" and results[3]["unseen_fields"] == ["Company", "State"]
    assert results[3]["unseen_company"] is True
    assert [(e["code"], e["field"]) for e in results[4]["errors"]] == [
        (S.ERROR_INVALID_TYPE, "Product")]
    assert results[5]["errors"][0]["code"] == cli.ERROR_INVALID_JSON
    assert results[5]["prediction"] is None and results[5]["probabilities"] is None

    # 坏 JSON 行不能因为"服务层根本没收到它"而少键
    assert set(results[5]) == set(svc.predict(OK_RECORD))

    # 每行都是合法单行 JSON，且概率行和为 1（ok/warning 行）
    for result in results:
        if result["status"] != "rejected":
            assert abs(sum(result["probabilities"].values()) - 1.0) <= 1e-6

    # 汇总走 stderr，数得对，且不污染 stdout
    assert captured.out == ""
    assert "批处理汇总：总行数=6 ok=2 warning=1 rejected=3" in captured.err


def test_batch_all_ok_exits_zero(artifacts_present, tmp_path, capsys):
    src_path = write_jsonl(tmp_path / "in.jsonl", [OK_RECORD, OK_RECORD])
    dst_path = tmp_path / "out.jsonl"

    code = cli.main(["batch", "--input", str(src_path), "--output", str(dst_path)])
    err = capsys.readouterr().err

    assert code == cli.EXIT_OK == 0
    assert len(read_jsonl(dst_path)) == 2
    assert "总行数=2 ok=2 warning=0 rejected=0" in err


def test_batch_max_rows_truncates_without_failing(artifacts_present, tmp_path, capsys):
    src_path = write_jsonl(tmp_path / "in.jsonl", MIXED_LINES)
    dst_path = tmp_path / "out.jsonl"

    code = cli.main(["batch", "--input", str(src_path), "--output", str(dst_path),
                     "--max-rows", "2"])
    err = capsys.readouterr().err

    assert code == cli.EXIT_OK  # 前两行都不 rejected
    assert len(read_jsonl(dst_path)) == 2
    assert "[截断] 已达 --max-rows 2" in err
    assert "总行数=2 ok=1 warning=1 rejected=0" in err


def test_batch_empty_input_is_zero_rows(artifacts_present, tmp_path, capsys):
    src_path = tmp_path / "empty.jsonl"
    src_path.write_text("\n\n", encoding="utf-8")
    dst_path = tmp_path / "out.jsonl"

    code = cli.main(["batch", "--input", str(src_path), "--output", str(dst_path)])

    assert code == cli.EXIT_OK
    assert dst_path.read_text(encoding="utf-8") == ""
    assert "总行数=0" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# 4. version
# --------------------------------------------------------------------------- #

def test_version_prints_version_and_fingerprint(artifacts_present, capsys):
    code = cli.main(["version"])
    out = capsys.readouterr().out
    fingerprint = json.loads(REAL_CARD.read_text(encoding="utf-8"))["training"]["fingerprint"]

    assert code == cli.EXIT_OK
    assert "nb_v1" in out
    assert "sklearn 版本：1.7.2" in out
    # 指纹来自卡片（不重算）：整串 sha256 都打出来了
    assert fingerprint["sha256"] in out
    assert fingerprint["algorithm"] in out
    assert f"{fingerprint['n_rows']:,}" in out


def test_version_json_is_machine_readable(artifacts_present, capsys):
    assert cli.main(["version", "--json"]) == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)

    assert payload["model_version"] == "nb_v1"
    assert payload["bundle_format"] == S.BUNDLE_FORMAT
    assert payload["sklearn_version"] == payload["card_sklearn_version"]
    assert payload["fingerprint"]["sha256"] == json.loads(
        REAL_CARD.read_text(encoding="utf-8"))["training"]["fingerprint"]["sha256"]


# --------------------------------------------------------------------------- #
# 5. 退出码 2 / 3
# --------------------------------------------------------------------------- #

def test_startup_failure_exits_two(monkeypatch, capsys):
    """monkeypatch 一个"版本错配就炸"的服务：CLI 必须把它翻成 2，且不打印 traceback。"""

    def boom(*args, **kwargs):
        raise S.SklearnVersionMismatch("1.7.2", "1.9.0", "nb_v1")

    monkeypatch.setattr(cli, "PredictionService", boom)

    code = cli.main(["predict", "--product", "Credit card"])
    captured = capsys.readouterr()

    assert code == cli.EXIT_STARTUP == 2
    assert "启动失败" in captured.err and "SklearnVersionMismatch" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_startup_failure_beats_nothing_but_not_usage_errors(monkeypatch, tmp_path):
    """顺序约定：路径错误（3）先于服务启动（2）——命令敲错了，没必要先加载产物。"""
    def boom(*args, **kwargs):
        raise S.ServiceStartupError("不该走到这里")

    monkeypatch.setattr(cli, "PredictionService", boom)

    code = cli.main(["batch", "--input", str(tmp_path / "missing.jsonl"),
                     "--output", str(tmp_path / "out.jsonl")])
    assert code == cli.EXIT_USAGE == 3


def test_batch_missing_input_exits_three(artifacts_present, tmp_path, capsys):
    code = cli.main(["batch", "--input", str(tmp_path / "nope.jsonl"),
                     "--output", str(tmp_path / "out.jsonl")])
    err = capsys.readouterr().err

    assert code == cli.EXIT_USAGE == 3
    assert "--input" in err


def test_batch_same_input_and_output_exits_three(artifacts_present, tmp_path, capsys):
    path = write_jsonl(tmp_path / "same.jsonl", [OK_RECORD])
    before = path.read_text(encoding="utf-8")

    code = cli.main(["batch", "--input", str(path), "--output", str(path)])

    assert code == cli.EXIT_USAGE
    assert "同一个文件" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == before, "拒绝执行时不许动输入文件"


def test_argparse_error_exits_three_not_two(artifacts_present):
    """argparse 默认退出码 2 会与"服务启动失败"撞车，必须改成 3。"""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["predict", "--product"])  # 缺参数值

    assert excinfo.value.code == cli.EXIT_USAGE == 3


# --------------------------------------------------------------------------- #
# 6. 架构约束：CLI 里没有第二套业务规则
# --------------------------------------------------------------------------- #

def test_cli_does_not_reimplement_business_rules(svc):
    source = CLI_PATH.read_text(encoding="utf-8")

    # 选项映射必须与服务层特征逐项对齐（顺序也一致）
    assert tuple(field for _, field in cli.FEATURE_OPTIONS) == tuple(S.FEATURES)
    # 不复制规则常量：格式正则、长度上限、τ 都只能从 service 读，不能在 CLI 里出现
    for token in ("STATE_FORMAT_PATTERN", "FIELD_MAX_LEN", "LOW_CONFIDENCE_TAU",
                  "MONETARY_PRECISION_DISCLOSURE", "import cleaning"):
        assert token not in source, f"CLI 不应出现 {token}（那是服务层的规则）"
    # 不定义一个叫 validate/predict 的本地实现（防止有人图省事在 CLI 里写校验）
    assert not hasattr(cli, "validate")
    assert not hasattr(cli, "predict")


def test_cli_json_output_matches_service_on_all_statuses(svc, capsys, artifacts_present):
    """三档下 CLI 的 --json 输出都等于"直接调服务层"的结果——CLI 不加工、不裁剪。"""
    for argv, record in (
        (["--product", OK_RECORD["Product"], "--issue", OK_RECORD["Issue"],
          "--company", OK_RECORD["Company"], "--state", OK_RECORD["State"],
          "--via", OK_RECORD["Submitted via"]], OK_RECORD),
        (["--product", "Credit card"], {"Product": "Credit card"}),
        (["--product", LOW_CONF_RECORD["Product"], "--issue", LOW_CONF_RECORD["Issue"],
          "--company", LOW_CONF_RECORD["Company"], "--state", LOW_CONF_RECORD["State"],
          "--via", LOW_CONF_RECORD["Submitted via"]], LOW_CONF_RECORD),
    ):
        assert cli.main(["predict", *argv, "--json"]) in (cli.EXIT_OK, cli.EXIT_REJECTED)
        assert json.loads(capsys.readouterr().out) == svc.predict(record)


# --------------------------------------------------------------------------- #
# 7. 入口冒烟：python src/cli.py 真的能用
# --------------------------------------------------------------------------- #

def test_entry_point_runs_as_script(artifacts_present):
    out = run_cli("version")
    assert out.returncode == 0, out.stderr
    assert "nb_v1" in out.stdout
    assert out.stderr == ""


def test_entry_point_exit_code_propagates(artifacts_present):
    """子进程里退出码要真的传出去（argparse 的 SystemExit 不能被吞成 0）。"""
    out = run_cli("predict", "--product", "Credit card")
    assert out.returncode == cli.EXIT_REJECTED
    assert "Company" in out.stdout


def test_output_is_utf8_even_when_child_natively_encodes_in_codepage(artifacts_present):
    """代码页无关性：**把子进程的 UTF-8 好处全踹掉**，CLI 自己也得吐 UTF-8。

    这条钉的是 ``cli._configure_stdio()``（``__main__`` 里的 reconfigure）。构造：删掉
    ``PYTHONIOENCODING`` / ``PYTHONPATH`` / ``LANG`` / ``LC_ALL`` 并把 ``PYTHONUTF8`` 设成 0，
    子进程的 stdout 原生编码就退回系统代码页（本机 cp936）。此时若 CLI 不 reconfigure，
    中文是 GBK 字节，这里按 UTF-8 解码会得到 U+FFFD——断言就抓住"按代码页编码了"。

    为什么不直接断 bytes：``run_cli`` 统一带 ``errors="replace"``，U+FFFD 是"解码错位"的
    可断言痕迹，比让读取线程抛异常再在 ``stdout is None`` 上崩掉更好定位。

    局限（如实写进 ``docs/interface.md`` §7.5）：如果跑测试的机器 locale 本来就是 UTF-8
    （Linux/macOS、CI 常见），子进程原生就是 UTF-8，这条用例**没有区分度**——它只在非 UTF-8
    代码页的 Windows 上真正防回归。断言仍然成立，只是防不住"把 reconfigure 删掉"。
    """
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONIOENCODING", "PYTHONPATH", "LANG", "LC_ALL")}
    env["PYTHONUTF8"] = "0"

    out = run_cli("predict",
                  "--product", OK_RECORD["Product"], "--issue", OK_RECORD["Issue"],
                  "--company", OK_RECORD["Company"], "--state", OK_RECORD["State"],
                  "--via", OK_RECORD["Submitted via"],
                  env=env)

    assert out.returncode == cli.EXIT_OK, out.stderr
    assert "\ufffd" not in out.stdout, "输出不是合法 UTF-8：CLI 跟进程代码页走了"
    assert "状态：ok" in out.stdout
    assert "模型版本：nb_v1" in out.stdout
