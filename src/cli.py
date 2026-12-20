#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四 T5：命令行接口（CLI）——服务层之上唯一的命令行入口。

设计约束（与决策日志 #28 一致：CLI 是主接口，HTTP 是薄封装，两层共用服务层）
------------------------------------------------------------------
本模块**不做任何预测**，也**不重复任何校验规则**。它只做四件事：

1. 参数解析（``argparse``：三个子命令 + 统一的 ``--model-version`` / ``--models-dir``）；
2. IO（读 JSONL / 写 JSONL / 打印到 stdout/stderr）；
3. 格式化（人类可读版 vs ``--json`` 原样 dict）；
4. 退出码映射（把"结果里有没有 rejected""启动是否失败"翻译成 0/1/2/3）。

凡是"这条输入合不合法""该不该弃权""要不要带 monetary 披露"之类的问题，一律交给
``service.PredictionService``——CLI 里没有第二个 ``if`` 在判断业务规则。这样做的理由很直接：
服务层是唯一预测路径（T4 的立身之本），CLI 一旦自己判一遍，两套判断迟早不一致，而线上
不一致的后果是"命令行说能预测、API 说拒绝"这种最难查的分叉。

程序化接口
----------
``main(argv) -> int`` 是可调用入口（返回退出码，不直接 ``sys.exit``），因此测试可以在同一进程内
反复调用、可以用 ``monkeypatch`` 替换 ``PredictionService`` 来模拟启动失败；``python src/cli.py``
则是把返回值交给 ``sys.exit`` 的薄壳。

三个子命令
----------
``predict``  单条预测。5 个特征各一个选项；**没给的选项不进 record**（= 服务层的"字段缺失"语义，
             由服务层决定拒绝还是按 None 处理），CLI 不做任何默认值填充。
``batch``    JSONL 批量预测。逐行容错：坏 JSON 行 / 被拒绝行只标记、不中断；输出行与输入行一一对应；
             末尾往 stderr 打一行汇总（总行数 / ok / warning / rejected）。
             打开 ``--output`` 前先流式预检输入编码（T8b F1）：坏文件退 3 且不碰已有输出；
             5 个特征以外的键按 API 的 ``extra="forbid"`` 拒为 ``invalid_body``（T8b F3）；
             嵌套深度 > 100 层的行预检直接拒为 ``invalid_body``，解析器仍抛 ``RecursionError``
             的兜底拒为 ``invalid_json``（T15，Z4-F1）——都只记该行 rejected、不中断、不截断。
``version``  打印模型版本、sklearn 版本与训练数据指纹（指纹读自模型卡，不重算）。

退出码（文档 ``docs/interface.md`` §4 有真值表）
----------------------------------------------
====  ==========================================================
``0`` 全部成功（允许 ``warning`` 档：低置信度仍然是"给出了答案"）
``1`` 至少一条 ``rejected``
``2`` 服务启动失败（sklearn 版本错配、产物缺失/格式不符等）
``3`` 输入文件或参数错误（路径不存在、``--input``/``--output`` 同路径、输入编码非法、参数写错）
====  ==========================================================

优先级：先查路径与输入编码（``3``）再启动服务（``2``）。理由是路径错误属于"命令敲错了"，不必先花
一秒加载产物才能发现；两者同时出错时报 ``3``，修好后才会暴露 ``2``。

输出编码
--------
stdout / stderr 一律钉成 UTF-8（``__main__`` 里 ``_configure_stdio``），**不随控制台代码页漂移**。
理由是实测过的：同一条 ``version`` 在代码页 936 下输出 457 字节（GBK），在 UTF-8 模式下输出
526 字节——同一份文本两种字节，下游按哪个编码读都有一半概率读错。而 ``subprocess.run(text=True)``
的默认解码用的是 **locale 编码**，与子进程实际的 stdout 编码可以不一致，于是出现
``UnicodeDecodeError: 'gbk' codec can't decode byte 0x8f``。量测与决策见
``docs/decision_log.md`` 草稿 T5-①、``docs/interface.md`` §7.5。

用法::

    python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \\
        --company "SYNCHRONY FINANCIAL" --state IL --via Web
    python src/cli.py predict --product "Credit card" --json
    python src/cli.py batch --input in.jsonl --output out.jsonl --max-rows 1000
    python src/cli.py version
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# 与 service.py 同一套 sys.path 约定：``python src/cli.py`` 时本目录在 sys.path[0]，
# 但 ``python -c "import cli"`` / pytest 下不一定，显式补一次更稳。
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import service as service_layer  # noqa: E402
from service import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_VERSION,
    STATUS_OK,
    STATUS_REJECTED,
    STATUS_WARNING,
    PredictionService,
    ServiceStartupError,
)

# --------------------------------------------------------------------------- #
# 退出码（与 docs/interface.md §4 逐条对应）
# --------------------------------------------------------------------------- #

EXIT_OK = 0        # 全部成功（ok / warning 都算成功）
EXIT_REJECTED = 1  # 至少一条被拒绝
EXIT_STARTUP = 2   # 服务启动失败
EXIT_USAGE = 3     # 输入文件 / 参数错误

# --------------------------------------------------------------------------- #
# 选项 ↔ 服务层字段名 的唯一映射
# --------------------------------------------------------------------------- #
# 顺序必须与 service.FEATURES 一致（编码列序、报错顺序都依赖它），启动时由
# ``_check_field_mapping`` 硬校验。``--via`` 是 ``Submitted via`` 的短名：命令行里带空格
# 的选项名可写但难用，短名 + 帮助文本里的全名更实际。
FEATURE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("--product", "Product"),
    ("--issue", "Issue"),
    ("--company", "Company"),
    ("--state", "State"),
    ("--via", "Submitted via"),
)

# JSON 解析失败时的错误码。服务层的错误码全在 service.py 里（ERROR_*），这个码只可能由
# CLI 产生（服务层根本收不到"文本解析失败"这件事），故在此单独定义并写进文档。
ERROR_INVALID_JSON = "invalid_json"

# 未知字段错误码。与 ``api.ERROR_INVALID_BODY`` **同码**（T8b F3）：同一条 record 在两条
# Provider 上必须给出同一个 code，否则下游要按通路写两套解析。这里不 import api（避免
# CLI 依赖 FastAPI），两处各自定义但由 tests/test_t8b_fixes.py 的跨通路断言钉住一致。
ERROR_INVALID_BODY = "invalid_body"

# JSON 嵌套深度上限（T15，Z4-F1）。合法 record 是扁平的 5 字段对象（深度 1），这里给 100 层
# 余量；超过即在 ``json.loads`` 之前按行拒绝（invalid_body），不依赖解释器递归栈上限。
# 理由：Python C 版 json 扫描器在约 2000~3000 层会抛 RecursionError（实测 3000 层崩溃），
# 具体阈值随解释器/栈大小而变；预检阈值固定且远低于任何合法输入，同时把解析成本锁在
# O(行长) 的确定性路径上。兜底 catch RecursionError 仍保留（防御预检漏判/未来变化）。
MAX_JSON_NESTING_DEPTH = 100

# 人类可读输出里概率表的类名列宽。类名是纯 ASCII，``str.ljust`` 的宽度即显示宽度。
_PROB_NAME_WIDTH = 34


# --------------------------------------------------------------------------- #
# 结果形状：坏 JSON 行也要有 13 个键
# --------------------------------------------------------------------------- #

def _parse_error_result(svc: PredictionService, lineno: int, line: str,
                        exc: json.JSONDecodeError) -> dict:
    """把"这一行不是 JSON"包装成与服务层同形的 rejected 结果。

    为什么借用 ``PredictionService._result`` 而不是在这里手写 dict：结果键集必须恒定 13 个
    （下游脚本按固定键集取字段），手写一份就是第二个"形状的事实源"，一旦服务层加键就漂移。
    借用私有方法是有代价的（服务层重构可能改名），代价由 ``tests/test_cli.py`` 里
    "坏 JSON 行的键集 == 服务层键集" 这条断言兜住。

    ``detail`` 里不放整行原文：一行可能很长（甚至上万字符），而且可能含调用方的敏感数据；
    只给行号、列位置和解析器的原话，定位足够。
    """
    return svc._result(  # noqa: SLF001 - 见上：为保证键集单一来源而有意复用
        STATUS_REJECTED,
        errors=[{
            "code": ERROR_INVALID_JSON,
            "field": None,
            "detail": (f"第 {lineno} 行不是合法 JSON（col {exc.colno}）：{exc.msg}；"
                       f"该行长度 {len(line)} 字符，原文未回显"),
        }],
    )


def _recursion_error_result(svc: PredictionService, lineno: int, line: str,
                            exc: RecursionError) -> dict:
    """JSON 解析触发递归深度上限（T15，Z4-F1）→ 该行 rejected/invalid_json。

    与 ``_parse_error_result`` 同形（13 键），同样不回显整行原文；文案说明这是解析器递归上限，
    不是普通语法错误。预检（``MAX_JSON_NESTING_DEPTH``）正常会先拦下超深行，这里是兜底：
    即使未来解释器/环境变化让某行越过预检后仍在 ``json.loads`` 抛 ``RecursionError``，也只把
    该行记为 rejected，继续下一行，绝不让整批崩溃/截断。
    """
    return svc._result(  # noqa: SLF001 - 与 _parse_error_result 同一理由：键集单一来源
        STATUS_REJECTED,
        errors=[{
            "code": ERROR_INVALID_JSON,
            "field": None,
            "detail": (f"第 {lineno} 行 JSON 解析超过递归深度上限（RecursionError：{exc}）；"
                       f"该行长度 {len(line)} 字符，原文未回显"),
        }],
    )


def _depth_error_result(svc: PredictionService, lineno: int, line: str,
                        depth: int) -> dict:
    """嵌套深度超过 ``MAX_JSON_NESTING_DEPTH``（T15，Z4-F1）→ 该行 rejected/invalid_body。

    选 ``invalid_body`` 而非 ``invalid_json``：文本本身可能是合法 JSON，问题在结构（远超扁平
    record 的 5 字段形状）且被 Provider 层提前挡下，与 API 对深层/畸形 body 的 ``invalid_body``
    同码；真正由解析器抛 ``RecursionError`` 时才记 ``invalid_json``（见上）。
    """
    return svc._result(  # noqa: SLF001 - 与 _parse_error_result 同一理由：键集单一来源
        STATUS_REJECTED,
        errors=[{
            "code": ERROR_INVALID_BODY,
            "field": None,
            "detail": (f"第 {lineno} 行 JSON 嵌套深度 {depth} 超过上限 "
                       f"{MAX_JSON_NESTING_DEPTH} 层（在 json 解析前预检拒绝）；"
                       f"该行长度 {len(line)} 字符，原文未回显"),
        }],
    )


def _max_nesting_depth(line: str) -> int:
    """扫描一行 JSON 文本的最大 ``{``/``[`` 嵌套深度，忽略字符串字面量内的括号。

    纯迭代、O(行长)、不调用 json 解析器（解析超深文本本身就会 RecursionError）。处理 JSON
    字符串转义（``\\"``、``\\\\``）；对语法畸形行只求"上界足够大就拒"，精确语法错误留给
    ``json.loads`` 的 ``JSONDecodeError`` 分支。
    """
    depth = 0
    max_depth = 0
    in_string = False
    escaped = False
    for ch in line:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch in "]}":
            depth = max(depth - 1, 0)
    return max_depth


def _unknown_field_result(svc: PredictionService, unknown: list[str]) -> dict:
    """把"行里有 5 个特征以外的键"折成 13 键 rejected（T8b F3）。

    为什么在 CLI 拒而不是交给服务层：服务层只认 5 个特征，多出来的键对它不可见；
    API 用 Pydantic ``extra="forbid"`` 在进服务层之前就拒了。CLI 若静默忽略，就会出现
    "同一条 record：API 拒、CLI 给预测"的分叉——字段名拼错被伪装成字段缺失，最难查。
    错误码、``field`` 都与 API 对齐（逐字一致性由 tests/test_t8b_fixes.py 断言）。
    """
    return svc._result(  # noqa: SLF001 - 与 _parse_error_result 同一理由：键集单一来源
        STATUS_REJECTED,
        errors=[{
            "code": ERROR_INVALID_BODY,
            "field": name,
            "detail": (f"不允许的额外字段 {name!r}：batch 只接受 5 个特征键"
                       f"（与 API 的 extra='forbid' 对齐，拼错的字段名请对照 docs/interface.md §10.3）"),
        } for name in unknown],
    )


class InputEncodingError(Exception):
    """输入文件在将被处理的行里不是合法 UTF-8（T8b F1）。

    带物理行号与解码器原话，供 ``cmd_batch`` 拼一条可定位的 stderr 提示。
    """

    def __init__(self, lineno: int, exc: UnicodeDecodeError):
        self.lineno = lineno
        self.detail = str(exc)
        super().__init__(f"第 {lineno} 行不是合法 UTF-8：{exc}")


def preflight_input_encoding(path: Path) -> None:
    """打开 ``--output`` **之前**流式验证整个输入可解码；失败抛 ``InputEncodingError``。

    选"预检"而不是"逐行解码、坏行记 rejected"（T8b F1 二选一）的理由：
    1. 编码是**文件级 IO 属性**，不是一条 record 的业务结论。逐行把坏字节折成 rejected
       等于让 CLI 替服务层发明一种新的"业务拒绝"，还得再定义错误码；预检把它留在 IO 层，
       CLI 继续"不判断业务规则"。
    2. 退出码语义不撞车：输入编码错是"输入文件错误"→ ``3``（§4），与"存在 rejected"的
       ``1`` 彻底分开；逐行 rejected 会让一个坏字节的文件也退 ``1``，调用方无法区分
       "数据有坏行"和"文件根本读不了"。
    3. ``--output`` 在预检通过后才 ``open("w")``，因此坏输入绝不截断已有输出。

    **整文件都验，不受 ``--max-rows`` 影响**：文本模式读文件会按缓冲区预读，实测
    ``--max-rows 1`` 时第 2 行的坏字节也会在读取第 1 行时被解码器撞见（T8b 回归测试
    `test_max_rows_still_validates_whole_file_encoding` 钉住）。"只验前 N 行"给不出稳定
    语义，不如明确成"文件级编码检查"，也让"坏输入绝不碰 ``--output``"在任何输入下成立。

    流式逐行解码，不驻留全文，内存与文件大小无关（§3.2 规则 6）。

    BOM 只出现在文件开头：第一行用 ``utf-8-sig``（剥 BOM），其余行用严格 ``utf-8``。
    """
    with path.open("rb") as handle:
        for lineno, raw in enumerate(handle, start=1):
            codec = "utf-8-sig" if lineno == 1 else "utf-8"
            try:
                raw.decode(codec)
            except UnicodeDecodeError as exc:
                raise InputEncodingError(lineno, exc) from exc


# --------------------------------------------------------------------------- #
# 人类可读格式化（只读结果 dict，不判断任何业务规则）
# --------------------------------------------------------------------------- #

def _format_probabilities(probabilities: Mapping[str, float]) -> list[str]:
    lines = []
    for name, probability in probabilities.items():
        lines.append(f"    {name.ljust(_PROB_NAME_WIDTH)}{probability:8.4f}")
    return lines


def format_human(result: Mapping[str, Any]) -> str:
    """把服务层结果 dict 排版成给人看的多行文本。

    只做"哪个字段放哪一行"的决定；``status`` 的语义、``warnings`` 的内容都由服务层给定，
    这里既不增删也不改写措辞（哪怕读起来啰嗦，那也是服务层要负责的文案）。
    """
    status = result.get("status")
    lines = [f"状态：{status}"]

    if status == STATUS_REJECTED:
        lines.append("预测类别：（无，输入被拒绝，未产生预测）")
        lines.append("错误：")
        for error in result.get("errors") or []:
            field = error.get("field") or "—"
            lines.append(f"    - [{error.get('code')}] {field}：{error.get('detail')}")
    else:
        lines.append(f"预测类别：{result.get('prediction')}")
        lines.append("概率（按 classes 顺序，列和 = 1）：")
        lines.extend(_format_probabilities(result.get("probabilities") or {}))
        confidence = result.get("confidence") or {}
        if confidence.get("tier") == "low":
            # 低置信度档下 confidence["note"] 与 warnings 里的那条逐字相同，整句打两遍只会
            # 让人以为出了两个问题。这里只给判据（哪个数、跟谁比），整句留给"警告"段。
            lines.append(
                f"置信度：tier=low，max_probability={confidence.get('max_probability'):.4f} "
                f"< τ={confidence.get('tau'):g}（完整说明见下方警告）"
            )
        else:
            lines.append(f"置信度：{confidence.get('note')}（tier={confidence.get('tier')}）")
        unseen = result.get("unseen_fields") or []
        lines.append(f"未见取值：{'、'.join(unseen) if unseen else '无'}")
        imputed = result.get("imputed_fields") or []
        lines.append(f"服务填充：{'、'.join(imputed) if imputed else '无'}"
                     + ("（缺失值按清洗契约填 'Unknown'）" if imputed else ""))
        lines.append(f"需人工复核：{'是' if result.get('needs_review') else '否'}")
        warnings = result.get("warnings") or []
        if warnings:
            lines.append("警告：")
            lines.extend(f"    - {warning}" for warning in warnings)
        else:
            lines.append("警告：无")

    lines.append(f"模型版本：{result.get('model_version')}")
    return "\n".join(lines)


def dump_json(payload: Any) -> str:
    """单行 JSON。

    ``ensure_ascii=False``：中文警告文案以原字符输出，人眼可读、``json.loads`` 照样能读；
    ``sort_keys=False``：保持服务层 dict 的键序（``probabilities`` 的列序 = classes 顺序，
    这一点是接口契约，排序键会把它打乱）。
    """
    return json.dumps(payload, ensure_ascii=False, separators=(", ", ": "))


# --------------------------------------------------------------------------- #
# 服务启动：
# --------------------------------------------------------------------------- #

def open_service(args: argparse.Namespace) -> PredictionService:
    """按参数构造服务层。启动期的任何问题都以 ``ServiceStartupError`` 冒到 ``main``。

    这个函数只有一个语句，存在的意义是让测试有明确的替换点（monkeypatch 它即可模拟
    "版本错配 / 产物缺失"而不必真的把环境搞坏）。
    """
    return PredictionService(args.model_version, models_dir=args.models_dir)


# --------------------------------------------------------------------------- #
# 子命令实现
# --------------------------------------------------------------------------- #

def _build_record(args: argparse.Namespace) -> dict:
    """选项 → record。**没给的选项不放键**。

    这是本模块唯一"有语义"的一行逻辑，而它的语义恰恰是"不替调用方编造"：``--state`` 不给 →
    record 里没有 ``State`` 这个键 → 服务层按"字段缺失"处理（拒绝），与"调用方明确传了空串"
    （``empty_string``）区分开。CLI 若在这里填 ``"Unknown"``，就等于替调用方撒谎。
    """
    record: dict[str, Any] = {}
    for option, field in FEATURE_OPTIONS:
        value = getattr(args, option.lstrip("-").replace("-", "_"), None)
        if value is not None:
            record[field] = value
    return record


def cmd_predict(args: argparse.Namespace) -> int:
    record = _build_record(args)
    svc = open_service(args)
    result = svc.predict(record)

    if args.json:
        print(dump_json(result))
    else:
        print(format_human(result))
    return EXIT_OK if result["status"] != STATUS_REJECTED else EXIT_REJECTED


def _iter_input_lines(path: Path):
    """逐行产出 ``(行号, 原文)``，只跳过纯空白行。

    跳过空白行是有意的：JSONL 文件常见的尾随空行不该被算成"一行坏 JSON"，否则每次
    ``echo >>`` 追加都会让批处理多出一条 rejected，退出码从 0 变 1。行号仍按物理行号计
    （人对着编辑器里的行号排查才方便）。这个取舍写进了 ``docs/interface.md`` §3.2。
    """
    with path.open("r", encoding="utf-8-sig") as handle:
        for lineno, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            yield lineno, raw.rstrip("\n").rstrip("\r")


def cmd_batch(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)

    # --- 路径检查（退出码 3）--------------------------------------------- #
    if not input_path.is_file():
        print(f"[输入错误] --input 不是存在的文件：{input_path}", file=sys.stderr)
        return EXIT_USAGE
    if input_path.resolve() == output_path.resolve():
        # 输入输出同路径会边读边写把文件写坏；这类"一敲就毁数据"的参数必须在动手前拦住。
        print(f"[输入错误] --input 与 --output 不能是同一个文件：{input_path}",
              file=sys.stderr)
        return EXIT_USAGE
    if not output_path.parent.is_dir():
        print(f"[输入错误] --output 的父目录不存在：{output_path.parent}", file=sys.stderr)
        return EXIT_USAGE
    if args.max_rows is not None and args.max_rows < 1:
        print(f"[输入错误] --max-rows 必须是正整数，收到 {args.max_rows}", file=sys.stderr)
        return EXIT_USAGE

    # --- 输入编码预检（退出码 3，T8b F1）--------------------------------- #
    # 必须在 open("w") 之前：坏输入下 --output 连打开都不打开，已有内容不会被截断。
    # 也必须在 service 启动之前：与 §4"3 优先于 2"的既有约定一致。
    try:
        preflight_input_encoding(input_path)
    except InputEncodingError as exc:
        print(f"[输入错误] 输入文件编码非法（{exc}）：整批未处理，--output 未被打开或截断",
              file=sys.stderr)
        return EXIT_USAGE

    # --- 服务启动（退出码 2，由 main 统一接住）---------------------------- #
    svc = open_service(args)

    counts = {STATUS_OK: 0, STATUS_WARNING: 0, STATUS_REJECTED: 0}
    total = 0
    truncated = False

    with output_path.open("w", encoding="utf-8", newline="\n") as sink:
        for lineno, line in _iter_input_lines(input_path):
            if args.max_rows is not None and total >= args.max_rows:
                truncated = True
                break
            depth = _max_nesting_depth(line)
            if depth > MAX_JSON_NESTING_DEPTH:
                # 超深行不送进 json.loads：避免解析器 RecursionError 打断整批（Z4-F1）。
                result = _depth_error_result(svc, lineno, line, depth)
            else:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    # 坏行不中断：写一条 rejected 占位，保证输出与输入行一一对应。
                    result = _parse_error_result(svc, lineno, line, exc)
                except RecursionError as exc:
                    # 预检之后的兜底（Z4-F1）：同样只标记本行 invalid_json，不中断不截断。
                    result = _recursion_error_result(svc, lineno, line, exc)
                else:
                    # 未知字段在进服务层之前拦下（T8b F3）：与 API 的 extra="forbid" 对齐。
                    # 非 Mapping（数组 / 字符串 / 数字）没有"字段"可言，继续交给服务层出
                    # invalid_record——CLI 仍然不预判业务规则。
                    unknown = ([name for name in record if name not in svc.features]
                               if isinstance(record, Mapping) else [])
                    result = (_unknown_field_result(svc, unknown) if unknown
                              else svc.predict(record))

            sink.write(dump_json(result) + "\n")
            total += 1
            counts[result["status"]] = counts.get(result["status"], 0) + 1

    if truncated:
        print(f"[截断] 已达 --max-rows {args.max_rows}，剩余行未处理", file=sys.stderr)
    print(
        f"批处理汇总：总行数={total} ok={counts[STATUS_OK]} "
        f"warning={counts[STATUS_WARNING]} rejected={counts[STATUS_REJECTED]}",
        file=sys.stderr,
    )
    return EXIT_REJECTED if counts[STATUS_REJECTED] else EXIT_OK


def cmd_version(args: argparse.Namespace) -> int:
    svc = open_service(args)
    card = svc.card
    fingerprint = (card.get("training") or {}).get("fingerprint") or {}
    card_sklearn = (card.get("environment") or {}).get("scikit_learn")
    runtime_sklearn = service_layer.current_sklearn_version()

    if args.json:
        print(dump_json({
            "model_version": svc.model_version,
            "bundle_format": svc.bundle.get("format"),
            "bundle_path": str(svc.bundle_path),
            "sklearn_version": runtime_sklearn,
            "card_sklearn_version": card_sklearn,
            "features": list(svc.features),
            "classes": list(svc.classes),
            "tau": svc.tau,
            "fingerprint": fingerprint,
        }))
        return EXIT_OK

    print(f"模型版本：{svc.model_version}")
    print(f"产物文件：{svc.bundle_path}（格式 {svc.bundle.get('format')}）")
    print(f"sklearn 版本：{runtime_sklearn}（模型卡记录 {card_sklearn}，已校验一致）")
    print("训练数据指纹（读自模型卡，未重算）：")
    print(f"    算法：{fingerprint.get('algorithm')}")
    print(f"    sha256：{fingerprint.get('sha256')}")
    print(f"    行数：{fingerprint.get('n_rows'):,}"
          if isinstance(fingerprint.get("n_rows"), int) else "    行数：—")
    print(f"    缺失 ID 数：{fingerprint.get('n_missing_ids')}")
    print(f"    训练文件：{(card.get('training') or {}).get('train_path')}")
    print(f"    训练时间：{card.get('trained_at')}")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #

class _ArgumentParser(argparse.ArgumentParser):
    """把 argparse 的默认退出码 2 改成 3。

    默认行为与"退出码 2 = 服务启动失败"冲突：脚本无法区分"命令写错了"和"环境配错了"，
    而上游管道对这两件事的处置完全不同（前者重试无用、后者重试也没用，但告警对象不同）。
    因此参数错误一律走 ``EXIT_USAGE``。
    """

    def error(self, message: str):  # noqa: D401 - argparse 的钩子
        self.print_usage(sys.stderr)
        print(f"{self.prog}：参数错误：{message}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)


def _common_options() -> argparse.ArgumentParser:
    """三个子命令共用的产物选择项（放在子命令之后，符合"动词在前"的命令行习惯）。"""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-version", default=DEFAULT_VERSION,
                        help=f"模型产物版本号，对应 models/<version>.joblib（默认 {DEFAULT_VERSION}）")
    common.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR),
                        help="产物目录（默认仓库内 models/）")
    return common


def build_parser() -> _ArgumentParser:
    _check_field_mapping()
    common = _common_options()
    parser = _ArgumentParser(
        prog="cli.py",
        description="CFPB 投诉处理结果三分类——命令行接口（全部判断委托 service.PredictionService）",
        epilog="退出码：0 全部成功（含 warning）/ 1 存在 rejected / 2 服务启动失败 / 3 输入或参数错误",
    )
    subparsers = parser.add_subparsers(dest="command", required=True,
                                       parser_class=_ArgumentParser)

    predict = subparsers.add_parser(
        "predict", parents=[common], help="单条预测",
        description="预测一条投诉。5 个特征各一个选项；不给某选项 = 该字段缺失（由服务层处理）。")
    for option, field in FEATURE_OPTIONS:
        # metavar 用短名（``--via VIA`` 而不是 ``--via SUBMITTED_VIA``）：usage 行要能一屏读完。
        predict.add_argument(option, dest=option.lstrip("-").replace("-", "_"),
                             default=None,
                             metavar="VIA" if field == "Submitted via" else field.upper(),
                             help=f"特征 {field}")
    predict.add_argument("--json", action="store_true",
                         help="输出服务层原始 dict 的单行 JSON（供脚本管道使用）")
    predict.set_defaults(handler=cmd_predict)

    batch = subparsers.add_parser(
        "batch", parents=[common], help="批量预测（JSONL 进、JSONL 出）",
        description="逐行预测 JSONL 文件。坏行 / 被拒绝行只标记不中断，输出与输入逐行对应。")
    batch.add_argument("--input", required=True, metavar="PATH", help="输入 JSONL（每行一个 record dict）")
    batch.add_argument("--output", required=True, metavar="PATH", help="输出 JSONL（UTF-8，LF）")
    batch.add_argument("--max-rows", type=int, default=None, metavar="N",
                       help="最多处理 N 行（上限保护）；达到上限后剩余行不处理并在 stderr 提示")
    batch.set_defaults(handler=cmd_batch)

    version = subparsers.add_parser(
        "version", parents=[common], help="打印模型版本 / sklearn 版本 / 训练数据指纹",
        description="打印产物自述信息。指纹读自模型卡，不重算（重算要读 4.4M 行训练集）。")
    version.add_argument("--json", action="store_true", help="以单行 JSON 输出")
    version.set_defaults(handler=cmd_version)

    return parser


def _check_field_mapping() -> None:
    """选项映射与 ``service.FEATURES`` 必须逐项对齐（顺序也一致）。

    防的是"服务层加/改了一个特征，CLI 悄悄少一个选项"——那会让所有调用变成"缺字段"，
    而 CLI 自己看不出问题。这里让它 import 期就炸，测试第一行就红。
    """
    mapped = tuple(field for _, field in FEATURE_OPTIONS)
    if mapped != tuple(service_layer.FEATURES):
        raise RuntimeError(
            f"cli.FEATURE_OPTIONS {mapped!r} 与 service.FEATURES "
            f"{tuple(service_layer.FEATURES)!r} 不一致：选项必须逐项对齐"
        )


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #

def _configure_stdio() -> None:
    """把 stdout / stderr 钉成 UTF-8 + ``errors="replace"``，与代码页解耦。

    为什么需要（不是洁癖，是实测故障）：Windows 默认代码页 936 下，被重定向到管道/文件时
    ``print()`` 的中文按 cp936 编码；一旦环境里有人设了 ``PYTHONIOENCODING=utf-8``，子进程
    改写 UTF-8，而父进程 ``subprocess.run(text=True)`` 仍用 locale（cp936）解码——直接
    ``UnicodeDecodeError``。反过来（``PYTHONIOENCODING=gbk``）则是乱码。两种故障同一个根：
    **输出编码随环境漂移**。钉死 UTF-8 后，"同一份结果 → 同一串字节"，跨代码页、跨终端、
    跨 CI 都可复现；``docs/interface.md`` §7.5 与决策日志草稿 T5-① 记了量测。

    ``errors="replace"``：文本里可能夹着上游编码损坏留下的孤立代理字符（公司名、问题描述是
    自由文本）。严格模式会在"已经打印了半页结果"时抛 ``UnicodeEncodeError``，把一条本来可以
    正常给出的预测变成崩溃——宁可显示一个 ``?``，也不要丢结果。

    只在 ``__main__`` 里调用，**不放进** ``main()``：``main()`` 可能被宿主进程或 pytest 的
    ``capsys`` 在它们自己的 stdio 上调用，替宿主动 stdio 属于越权（也会干扰捕获）。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            # pythonw.exe 下 stdout 可能是 None；或被替换成非 TextIO 对象。
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            # 流已关闭 / 不支持改编码：保持原样，总比在入口就崩掉强。
            pass


def main(argv: Sequence[str] | None = None) -> int:
    """解析 → 分发 → 退出码。返回 int 而不直接退出，便于同进程测试。"""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        return args.handler(args)
    except ServiceStartupError as exc:
        # 启动期异常只在构造时抛；到这里的唯一解释是环境/产物不对，绝不能当成"输入错误"。
        print(f"[启动失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_STARTUP
    except OSError as exc:
        # 读写过程中的 IO 故障（权限、磁盘满、路径在检查后被删）：按输入/环境错误处理。
        print(f"[IO 错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    _configure_stdio()
    sys.exit(main())
