# Z4 异常输入攻击（第二轮 / 人脑 fuzzing 补充）

- 验证时间：2026-12-20（GMT+8）
- 仓库：`D:\project\2026python\cfpb-project\cfpb-complaint-analysis`（`git log -1` = `bcf6440 phase4: T13 docs finalization`）
- 解释器：`C:/Users/ASUS/anaconda3/python.exe`（Python 3.13.9，scikit-learn 1.7.2）
- 范围与纪律：**只读验证**，未修改 `src/`、`tests/`、`models/`、`data/`；未读取 `data/test.parquet`；
  所有输入/输出/脚本均在仓库外 `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\`。T8 已覆盖 89 条（本文件不重复其全量，
  仅在末尾引用其结论）；本轮是人脑构造的补充用例。
- 执行方法：
  1. **先写期望**：16:14 把 25 条用例的期望写入 `expectations.json`（`written_before_execution: true`），
     16:15–16:17 由 `run_z4.py` 调真实进程/真实 HTTP 服务执行并落盘 `results.json`；
  2. 追加的“超深嵌套 ≥3000”探针不在预写的 25 条里（预写只到深度 2000 对照），其期望由文档契约条文先给出
     （`interface.md` §10.3 读表第 1 条“`/predict` body 恒 13 键”；§3.2 规则 2“坏行不中断”），再执行；
     API 侧为防口说无凭，另用 `api_deep_recheck.py`（真实起 uvicorn 子进程、urllib 直连、跑完 terminate）
     重新测了一遍并落盘 `api_deep_recheck.json`，本文引用的 API 深度数据以该文件为准；
  3. 每条命令/请求都**显式剥离**宿主注入的 `PYTHONIOENCODING` / `PYTHONUTF8` / `PYTHONPATH`；HTTP 客户端
     禁用代理（urllib `ProxyHandler({})` 等价于 curl `--noproxy '*'`，宿主有 `HTTP_PROXY=127.0.0.1:49735`）。
- 证据文件：`expectations.json`、`results.json`、`api_deep_recheck.json`、`deep_cli/out3000.stderr`、
  `deep_cli/out_*.jsonl`、`uvicorn_deep_recheck.log`（均在仓库外临时目录）。

> **T15 修复状态（2026-12-20）**：Z4-F1 与 Z4-F2 **已修复，见 T15**（Z4-F4 的文档空白随 T15
> 补齐）：`src/cli.py` batch 增加字符串感知的 >100 层嵌套预检（拒为该行 `rejected`/
> `invalid_body`、不中断不截断）并捕获 `RecursionError`（拒为该行 `invalid_json`）；
> `src/api.py` 在同一条 `StarletteHTTPException` 处理器路径把 cause 为 `RecursionError` 的
> 400 折成 422 + 13 键 + `invalid_body`。回归测试 `tests/test_t15_fixes.py`（12 条，随全量
> `pytest tests/ -q` 通过：本机 426 passed；`core.autocrlf=true` 新克隆 422 passed, 4 skipped）。
> 下文全部实测结果保留为修复前快照，仅在对应条目追加状态。

> 记号：**一致** = 实际与“先写的期望”相符；**不一致** = 不符；期望里允许两个分支时，命中任一即一致并注明
> 命中哪一支。

---

## 0. 结论摘要

| 类别 | 用例数 | 一致 | 不一致 |
| --- | ---: | ---: | ---: |
| API 键名变体 / 键带空格 | 4 | 4 | 0 |
| API 全角键 / 全角 State / 全角 Product 值 | 3 | 3 | 0 |
| CLI batch 键名/编码变体 | 5 | 5 | 0 |
| Content-Type 缺失或非 JSON | 3 | 3（命中兜底分支） | 0 |
| Content-Type=application/json; charset=utf-8 | 1 | 1 | 0 |
| batch 输入为目录 / `--max-rows` 0 与负数 | 3 | 3 | 0 |
| API 超深嵌套（深度 100/500/2000 对照） | 4 | 4 | 0 |
| **API 超深嵌套（深度 3000 / 10000）** | 3 | 0 | **3（Z4-F2，同一个根因）** |
| CLI 超深嵌套（深度 100 / 2000 对照） | 2 | 2 | 0 |
| **CLI 超深嵌套（深度 3000 / 5000 / 10000 / 100000）** | 4 | 0 | **4（Z4-F1，同一个根因）** |
| 同一 batch 重复执行确定性 | 1 | 1 | 0 |

两个根因发现（Z4-F1、Z4-F2）都指向同一件事：**Python `json.loads` 的递归深度上限在约 2000–3000 层之间被
触发时抛 `RecursionError`，CLI 与 API 都没有接住它**。其余 26 条用例全部与期望一致（合计 33 条：26 一致 / 7 不一致，7 条由 Z4-F1/F2 两个根因解释）。

---

## 1. API：键名大小写 / 尾随空格 / 双空格

服务：`uvicorn api:app --app-dir src --host 127.0.0.1 --port 8010`（主测）与 8011（复测），`Content-Type:
application/json`，正常 4 字段固定为 `Issue="Getting a credit card"`、`Company="CAPITAL ONE FINANCIAL
CORPORATION"`、`State="TX"`、`Submitted via="Web"`。

| 用例 | 输入（请求体关键差异） | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| A1 `api_key_lower_product` | `{"product": "Credit card", …}`（小写键） | 422 + 13 键，`rejected`，`errors` 仅 `invalid_body`、`field="product"`（`extra="forbid"`，精确 ASCII 键名） | HTTP 422；13 键；`status="rejected"`，`prediction/probabilities/confidence=null`；`errors=[{"code":"invalid_body","field":"product","detail":"字段 product：不允许的额外字段（本接口只接受 5 个特征，拼错的字段名请对照 docs/interface.md §10.3）"}]` | 一致 |
| A2 `api_key_upper_PRODUCT` | `{"PRODUCT": "Credit card", …}` | 422 + 13 键，`invalid_body`、`field="PRODUCT"` | HTTP 422；13 键；`errors=[{"code":"invalid_body","field":"PRODUCT","detail":"字段 PRODUCT：不允许的额外字段（…）"}]` | 一致 |
| A3 `api_key_trailing_space_Product_` | `{"Product ": "Credit card", …}`（键尾随空格） | 422 + 13 键，`invalid_body`、`field="Product "` | HTTP 422；13 键；`errors=[{"code":"invalid_body","field":"Product ","detail":"字段 Product ：不允许的额外字段（…）"}]`（无去空格/纠错） | 一致 |
| A4 `api_key_double_space_Submitted__via` | `{"Submitted  via": "Web", …}`（两空格） | 422 + 13 键，`invalid_body`、`field="Submitted  via"` | HTTP 422；13 键；`errors=[{"code":"invalid_body","field":"Submitted  via","detail":"字段 Submitted  via：不允许的额外字段（…）"}]` | 一致 |

## 2. API：Unicode 规范化攻击（全角键 / 全角值）

| 用例 | 输入 | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| A5 `api_key_fullwidth_PCFP` | 键 `"Ｐｒｏｄｕｃｔ"`（U+FF30… 全角）代替 `Product` | 422 + 13 键，`rejected`，`invalid_body`、`field="Ｐｒｏｄｕｃｔ"`（键不做 Unicode 归一化） | HTTP 422；13 键；`errors=[{"code":"invalid_body","field":"Ｐｒｏｄｕｃｔ","detail":"字段 Ｐｒｏｄｕｃｔ：不允许的额外字段（…）"}]` | 一致 |
| A6 `api_state_fullwidth_GA` | `"State": "ＧＡ"`（全角 G/A，其余 5 字段正常） | 422 + 13 键，`rejected`，`invalid_format`、`field="State"`（校验正则 ASCII-only） | HTTP 422；13 键；`errors=[{"code":"invalid_format","field":"State","detail":"State='ＧＡ' 形态非法：要求 ASCII 字母开头，仅含字母/空格/.'-；训练期未出现但形态合法的取值（如 'ZZ'）不会被拒，只会打未见值标记"}]` | 一致 |
| A7 `api_product_fullwidth_value` | `"Product": "Ｃｒｅｄｉｔ ｃａｒｄ"`（全角值） | 200 + 13 键，`ok` 或 `warning`；`unseen_value.Product=true`、`unseen_fields` 含 `"Product"`、warnings 含“训练期未出现”（取值不归一化，走未见值通道） | HTTP 200；13 键；`status="ok"`，`prediction="Closed with explanation"`，概率 `0.7889567450800752 / 0.17267708162100656 / 0.038366173298918275`（和 −1 = 0.0e+00）；`unseen_fields=["Product"]`，`unseen_value.Product=true`，`warnings=["字段取值训练期未出现：Product（对应 one-hot 全 0 行，这几列不参与本行判断）"]`，`errors=[]` | 一致 |

## 3. CLI batch：同类键名/编码变体

命令模板（每条输入为单行 JSONL，输出到新文件；退出码与 stderr 来自 `results.json`）：

```bash
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH \
  C:/Users/ASUS/anaconda3/python.exe src/cli.py batch --input <in.jsonl> --output <out.jsonl>
```

| 用例 | 输入 | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| B1 `cli_key_lower_product` | 同一行换成 `"product"` 键 | 退出 1；输出 1 行 13 键 `rejected`，`invalid_body`、`field="product"` | exit 1；stderr `批处理汇总：总行数=1 ok=0 warning=0 rejected=1`；输出 1 行 13 键 `rejected`，`errors=[{"code":"invalid_body","field":"product","detail":"不允许的额外字段 'product'：batch 只接受 5 个特征键（与 API 的 extra='forbid' 对齐，拼错的字段名请对照 docs/interface.md §10.3）"}]` | 一致 |
| B2 `cli_key_trailing_space_Product_` | 键 `"Product "` | 退出 1；`rejected` 13 键 `invalid_body`、`field="Product "` | exit 1；stderr `批处理汇总：总行数=1 ok=0 warning=0 rejected=1`；`rejected` 13 键 `errors=[{"code":"invalid_body","field":"Product "}]` | 一致 |
| B3 `cli_key_fullwidth_PCFP` | 键 `"Ｐｒｏｄｕｃｔ"` | 退出 1；`rejected` 13 键 `invalid_body`、`field="Ｐｒｏｄｕｃｔ"` | exit 1；`批处理汇总：总行数=1 ok=0 warning=0 rejected=1`；`rejected` 13 键 `errors=[{"code":"invalid_body","field":"Ｐｒｏｄｕｃｔ"}]` | 一致 |
| B4 `cli_state_fullwidth_GA` | `"State": "ＧＡ"` | 退出 1；`rejected` 13 键 `invalid_format`、`field="State"` | exit 1；`批处理汇总：总行数=1 ok=0 warning=0 rejected=1`；`rejected` 13 键 `errors=[{"code":"invalid_format","field":"State","detail":"State='ＧＡ' 形态非法：要求 ASCII 字母开头…"}]`（与 API 同一段 `detail`） | 一致 |
| B5 `cli_product_fullwidth_value` | `"Product": "Ｃｒｅｄｉｔ ｃａｒｄ"` | 退出 0；1 行 13 键 `ok` 或 `warning`；`unseen_value.Product=true`、`unseen_fields` 含 `"Product"` | exit 0；stderr `批处理汇总：总行数=1 ok=1 warning=0 rejected=0`；输出 1 行 13 键 `status="ok"`，`prediction="Closed with explanation"`，`unseen_fields=["Product"]`，`unseen_value.Product=true`，`warnings=["字段取值训练期未出现：Product（对应 one-hot 全 0 行，这几列不参与本行判断）"]`；概率和差 0.0e+00 | 一致 |

> 交叉印证：B1–B4 的 `code`/`field` 与 A1–A6 完全同名同值（`invalid_body`/`invalid_format`，字段名原文
> 保留大小写/空格/全角），CLI 与 API 两条 Provider 的拒绝口径一致。

## 4. API：Content-Type 缺失 / 错误

请求体都是同一份合法 5 字段 JSON（与 A 组相同的正常样例），只改 `Content-Type` 头。

| 用例 | 输入（头） | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| C1 `api_content_type_missing` | 不发送 `Content-Type` | 200 + 13 键（与 `application/json` 同结果）；若强制校验 Content-Type，则至少 422 + 13 键 `invalid_body`，**不得**裸 400/500 | HTTP **422**（未进入 200 分支）；13 键；`status="rejected"`；`errors=[{"code":"invalid_body","field":null,"detail":"请求体必须是 JSON object（5 个特征组成的 dict）"}]` | 一致（命中兜底分支；见 Z4-F3） |
| C2 `api_content_type_text_plain` | `Content-Type: text/plain` | 同上（200 + 13 键同结果，或至少 422 + 13 键 `invalid_body`） | HTTP **422**；13 键；`invalid_body`、`field=null`、`detail="请求体必须是 JSON object（5 个特征组成的 dict）"` | 一致（命中兜底分支；Z4-F3） |
| C3 `api_content_type_form_urlencoded` | `Content-Type: application/x-www-form-urlencoded` | 同上 | HTTP **422**；13 键；`invalid_body`、`field=null`、同一 `detail` | 一致（命中兜底分支；Z4-F3） |
| C4 `api_content_type_json_charset` | `Content-Type: application/json; charset=utf-8` | 200 + 13 键，与正常 `application/json` 同结果 | HTTP 200；13 键；`status="ok"`，`prediction="Closed with explanation"`，概率 `0.7081620939387158 / 0.08755230887858743 / 0.20428559718269668`，`errors=[]` | 一致 |

## 5. CLI batch：输入路径异常与 `--max-rows` 边界

| 用例 | 输入 / 命令参数 | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| D1 `cli_batch_input_is_directory` | `--input …\cli_batch_input_is_directory\adir`（提前 `mkdir` 的目录），`--output` 指向已写入 `SENTINEL\n` 的哨兵文件 | exit 3；stderr `[输入错误] --input 不是存在的文件`；输出文件保持 `SENTINEL\n` 不被改写 | exit 3；stdout 空；stderr `[输入错误] --input 不是存在的文件：C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\cli_batch_input_is_directory\adir`；哨兵文件仍为 `SENTINEL\n` | 一致 |
| D2 `cli_max_rows_0` | `--max-rows 0`（其余参数合法，输出指向哨兵文件） | exit 3；stderr `[输入错误] --max-rows 必须是正整数，收到 0`；输出不动 | exit 3；stdout 空；stderr `[输入错误] --max-rows 必须是正整数，收到 0`；哨兵仍为 `SENTINEL\n` | 一致 |
| D3 `cli_max_rows_negative` | `--max-rows -5` | exit 3；stderr `[输入错误] --max-rows 必须是正整数，收到 -5`；输出不动 | exit 3；stdout 空；stderr `[输入错误] --max-rows 必须是正整数，收到 -5`；哨兵仍为 `SENTINEL\n` | 一致 |

## 6. 超深嵌套 JSON

输入构造：`arr(d) = "["×d + "0" + "]"×d`（正文是数组）；`prod(d) = {"Product": [[[… "x" …]]] , 其余 4 字段正常}`。
CLI 的 `deep_cli/in_*.jsonl` 均为 3 行（行 1 正常、行 2 超深、行 3 正常；`in_3000.jsonl` 行长度 147 / 6001 /
147 字节），用来同时验证“该行被拒绝”与“后续行仍处理”。

### 6.1 API

期望（按 §10.3 读表第 1 条“`/predict` 的 12 个场景里 body 恒 13 键”与 T8b F2 同类兜底已折成 422+13 键的
先例）：超深数组/超深字段属于“请求体不是合法 5 特征 object”或“字段类型错”，应为 **422 + 13 键**、
`rejected`、`invalid_body`；不得出现 500、不得返回非 13 键的裸错误体、服务不得宕机。

| 用例 | 输入 | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| E1 `api_array_depth100`（对照） | 数组嵌套 100 层（201 B） | 422 + 13 键 `rejected`、`invalid_body`（非 object） | HTTP 422；13 键；`errors=[{"code":"invalid_body","field":null,"detail":"请求体必须是 JSON object（5 个特征组成的 dict）"}]` | 一致 |
| E2 `api_array_depth2000` | 数组嵌套 2000 层（4,001 B） | 422 + 13 键 `rejected`、`invalid_body`；无 500/崩溃 | HTTP 422；13 键；同上 `invalid_body`、`field=null` | 一致 |
| E3 `api_nested_Product_depth500`（对照） | `Product` 为 500 层数组 | 422 + 13 键 `rejected`、`invalid_body`、`field="Product"` | HTTP 422；13 键；`errors=[{"code":"invalid_body","field":"Product","detail":"字段 Product：需要字符串或 null（数字 / 布尔 / 数组 / 嵌套对象都不是合法取值）"}]` | 一致 |
| E4 `api_nested_Product_depth2000` | `Product` 为 2000 层数组（4,137 B） | 422 + 13 键 `rejected`、`invalid_body`、`field="Product"`；无 500/崩溃 | HTTP 422；13 键；`invalid_body`、`field="Product"`，同一 `detail` | 一致 |
| **E5 `api_array_depth3000`** | 数组嵌套 3000 层（6,001 B） | 422 + 13 键 `rejected`、`invalid_body`；不得返回裸 400/500 | **HTTP 400**；body **仅 1 键** `{"detail":"There was an error parsing the body"}`（无 `status`/`errors`/`classes` 等）；服务仍存活 | **不一致**（Z4-F2） |
| **E6 `api_array_depth10000`** | 数组嵌套 10000 层（20,001 B） | 同上 | **HTTP 400**；1 键 `{"detail":"There was an error parsing the body"}` | **不一致**（Z4-F2） |
| **E7 `api_nested_Product_depth3000`** | `Product` 为 3000 层数组（6,137 B） | 同上 | **HTTP 400**；1 键 `{"detail":"There was an error parsing the body"}` | **不一致**（Z4-F2，同根因） |

**服务状态实录**（`api_deep_recheck.json`）：`server_ready_seconds=5.738`（冷启动到 `/health` 首次 200）；
E5/E6/E7 之后 `GET /health` 返回 **200**，body `{"status":"ok","model_version":"nb_v1","sklearn_version":"1.7.2",
"tau":0.55,"checks":{"service":true,"bundle_present":true,"card_present":true,"sklearn_match":true},
"reasons":[]}`；uvicorn 日志对应 7 条请求为 `422 / 422 / 400 / 400 / 422 / 400`（顺序 E1、E2、E5、E6、E4、E7）。
服务端未打印任何 traceback，进程未崩溃 —— 是 FastAPI/Starlette 对 `Request.json()` 的 `RecursionError` 走了
默认 400 兜底，而不是 13 键错误体。

### 6.2 CLI batch

命令（对每个深度）：

```bash
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH \
  C:/Users/ASUS/anaconda3/python.exe src/cli.py batch \
  --input  C:/Users/ASUS/AppData/Local/Temp/cfpb_z4/deep_cli/in_<N>.jsonl \
  --output C:/Users/ASUS/AppData/Local/Temp/cfpb_z4/deep_cli/out_<N>.jsonl
```

期望（按 `interface.md` §3.2 规则 2“坏行不中断：JSON 解析失败的行写成一条 `status="rejected"`”、
§3.2 汇总行为“总行数=3 ok=2 rejected=1”）：退出 1、汇总结论打印到 stderr、3 行进 3 行出，第 2 行
`rejected`（`invalid_record` 或 `invalid_json`），无 traceback。

| 用例 | 输入 | 期望（先写） | 实际（实录） | 一致否 |
| --- | --- | --- | --- | --- |
| F1 `cli_array_depth100`（对照） | 3 行，第 2 行 100 层数组 | exit 1；3 行进 3 行出；第 2 行 `rejected`（`invalid_record` 或 `invalid_json`）；stderr 有汇总 `total=3 ok=2 rejected=1`；无 traceback | exit 1；stderr `批处理汇总：总行数=3 ok=2 warning=0 rejected=1`；输出 3 行 = `ok` / `rejected`（`invalid_record`，`field=null`，`detail="需要 dict/Mapping，实际收到 list"`）/ `ok`；sha256 `4d8cd9a5…950a09` | 一致 |
| F2 `cli_array_depth2000` | 3 行，第 2 行 2000 层数组（4,298 B） | 同 F1 | exit 1；stderr `批处理汇总：总行数=3 ok=2 warning=0 rejected=1`；输出 3 行结果与 F1 相同（sha256 `4d8cd9a5…950a09`） | 一致 |
| **F3 `cli_array_depth3000`** | 3 行，第 2 行 3000 层数组（6,001 B） | exit 1；3 行进 3 行出；第 2 行 `rejected`；stderr 有汇总；无 traceback | **崩溃**：exit 1；stdout 0 字节；stderr 为 Python traceback（1073 B）：`Traceback (most recent call last): File "…\src\cli.py", line 579, in <module> sys.exit(main()) … line 566, in main return args.handler(args) … line 382, in cmd_batch record = json.loads(line) … RecursionError: maximum recursion depth exceeded while decoding a JSON array from a unicode string`；**无**“批处理汇总”；输出文件仅 1 行（727 B，第 1 行 `ok`），第 2 行未写成 `rejected`、第 3 行（正常行）未处理 | **不一致**（Z4-F1） |
| **F4 `cli_array_depth5000`** | 3 行，第 2 行 5000 层数组 | 同 F3 | exit 1；stderr 末行 `RecursionError: maximum recursion depth exceeded while decoding a JSON array from a unicode string`（1073 B traceback）；输出 1 行 727 B | **不一致**（Z4-F1） |
| **F5 `cli_array_depth10000`** | 3 行，第 2 行 10000 层数组 | 同 F3 | exit 1；同 `RecursionError`；输出 1 行 727 B | **不一致**（Z4-F1） |
| **F6 `cli_array_depth100000`** | 3 行，第 2 行 100000 层数组（≈200 KB 行） | 同 F3 | exit 1；同 `RecursionError`；输出 1 行 727 B | **不一致**（Z4-F1） |

补充实录：
- 重跑 F3 得到逐字节相同的截断输出：`out_3000.jsonl` 与 `out_3000_recheck.jsonl` 的 sha256 均为
  `b8b91bd8af6fa9ec6d775580934b80dcfb9f927c6feea594819b11c3b83d2806`（1 行 13 键 `ok`）；
- F4–F6 用独立重跑文件复核（`deep_cli/recheck_out_*.jsonl` / `recheck_err_*.txt`）：三档均 exit 1、输出 1 行
  727 B、stderr 末行同上；`in_2000.jsonl`/`out_2000.jsonl` 为 3 行 / 3 行（2000 层仍安全）；
- 边界：2000 层安全、3000 层崩溃（Python 3.13 默认递归上限附近由 `json` C 扫描器深度触发的
  `RecursionError`；本次未再在两值之间细扫）。

## 7. 重复执行同一 batch 的确定性

输入 `cli_batch_repeat_determinism/in.jsonl`（8 行，952 B）：
1. 正常 Credit card（`CAPITAL ONE FINANCIAL CORPORATION`/`TX`/`Web`）
2. 正常 Credit card（`Bread Financial Holdings, Inc.`/`PA`/`Web`）
3. 只有 `Product`/`Issue`（缺 `Company`/`State`/`Submitted via`）
4. `Debt collection` + `Company="__NOT_A_REAL_COMPANY__"` + `State="ZZ"`（两个未见取值）
5. `Product: 42`（类型错）
6. `this line is not json at all`（非 JSON）
7. 正常 5 字段 + 额外键 `"Bogus": "x"`
8. `Product: "Ｃｒｅｄｉｔ ｃａｒｄ"`（全角未见值）

两次独立进程分别写 `out_A.jsonl` / `out_B.jsonl`（同样命令、同输入、不同输出路径）：

| 核对项 | 期望（先写） | 实际 runA | 实际 runB | 一致否 |
| --- | --- | --- | --- | --- |
| 退出码 | 两次相同（预期 1：第 3/5/6/7 行 rejected） | 1 | 1 | 一致 |
| stderr 汇总 | 两次相同、逐字节一致 | `批处理汇总：总行数=8 ok=3 warning=1 rejected=4` | 同 runA（逐字节相同） | 一致 |
| 输出行数 / 字节 | 8 行、行数相同 | 8 行 / 6,295 B | 8 行 / 6,295 B | 一致 |
| 输出文件 sha256 | 两次**逐字节相同** | `af27c937fb03dd55e262e95a8110ab898f73db4a5255de845835669296cef0c3` | 同左 | 一致 |
| 逐行结果 | 每行 13 键；状态依次 ok / warning / rejected / ok / rejected / rejected / rejected / ok | 行 1 `ok`（explanation）；行 2 `warning`（monetary，0.442 < τ=0.55，warnings 两条：低置信度 + monetary 定量披露）；行 3 `rejected` `missing_field` ×3（`Company`/`State`/`Submitted via`）；行 4 `ok`，`unseen_fields=["Company","State"]`；行 5 `rejected` `invalid_type`(`Product`，detail“需要 str 或缺失，实际收到 int”)；行 6 `rejected` `invalid_json`(detail“第 6 行不是合法 JSON（col 1）：Expecting value；该行长度 28 字符，原文未回显”)；行 7 `rejected` `invalid_body`(`Bogus`)；行 8 `ok`，`unseen_fields=["Product"]`、`unseen_value.Product=true` | 与 runA 逐行相同（概率最大和差 ≤6.7e-16） | 一致 |

结论：同一批输入重复执行，退出码、stderr 汇总、输出文件字节（sha256 相同）完全确定；输出 JSON 里没有时间戳、
路径或随机字段，8 行全部 13 键。

## 8. 清理确认

- 主测服务（8010）在 `results.json` 末尾记录 `"server_stopped": true`；复测服务（8011）由
  `api_deep_recheck.py` `terminate()` 退出，`server_returncode_after_terminate=1`、
  `port_8011_still_listening=false`。
- 收尾复查：`netstat -ano | findstr LISTENING` 无 `8000/8010/8011/8012` 端口；`tasklist` 无 `python.exe`
  进程；`git status -s` 仅 `docs/verification/` 下 4 个新文件（见文末）。

---

## 9. 发现清单

| 编号 | 现象 | 复现 | 严重度建议 |
| --- | --- | --- | --- |
| **Z4-F1** | **CLI batch 遇到合法 JSON 但嵌套深度 ≥ 约 3000 的行会整进程崩溃**：`src/cli.py:382` 的 `json.loads(line)` 未捕获 `RecursionError`，直接打印 Python traceback 到 stderr 并以退出码 1 结束；**没有“批处理汇总”行**；**输出被截断**（3 行输入只写出第 1 行；第 2 行本应写成 `rejected`，第 3 行正常行未处理）；退出码 1 与“存在 rejected”的正常退出码相同，调用方无法从退出码区分崩溃与正常拒绝；stdout 0 字节。深度 3000/5000/10000/100000 均可复现；2000 层正常（写成 `rejected invalid_record`）。违背 `docs/interface.md` §3.2 规则 2“坏行不中断”。（与 T8 F1“非 UTF-8 让批处理崩溃、输出截断”同类但触发路径不同：本次是 JSON 解析的递归上限，不是文件解码。） | 见 §6.2 命令：`env -u … python src/cli.py batch --input C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\deep_cli\in_3000.jsonl --output …\out_3000.jsonl`；输入行 2 为 `"["×3000 + "0" + "]"×3000`。对照 `in_2000.jsonl` 正常 3 行输出。 | **中**（数据完整性与退出码语义：批处理可能静默截断剩余行并伪装成“有 rejected”；修复方向：捕获 `RecursionError` 归为 `invalid_json`/`invalid_record` 并继续下一行——本轮只记录不修）。**状态：已修复，见 T15**（`src/cli.py` 增加 `MAX_JSON_NESTING_DEPTH=100` 预检（拒绝为 `invalid_body`）+ 捕获 `RecursionError`（兜底为 `invalid_json`），该行 rejected、后续行继续、输出不截断；回归 `tests/test_t15_fixes.py::test_batch_depth_over_limit_is_rejected_without_abort` 等 4 条） |
| **Z4-F2** | **API `POST /predict` 的 body 嵌套深度 ≥ 约 3000（数组整体或单字段如 `Product`）时返回 HTTP 400 + 1 键 `{"detail":"There was an error parsing the body"}`**，而不是 422 + 13 键 `rejected`/`invalid_body`；`Request.json()` 的 `RecursionError` 落入 FastAPI 默认 400 兜底（Starlette `HTTPException`），未走本层 13 键错误形状。服务进程存活（随后 `GET /health` 200），无 500。深度 2000 仍为 422 + 13 键 `invalid_body`（`field=null` 或 `Product`）。违背 `docs/interface.md` §10.3 读表第 1 条“`/predict` 的 12 个场景里 body 恒 13 键”与 §10.4 “客户端无条件按 13 键取值”的契约；T8b F2 只把非法 UTF-8 的那条 FastAPI 兜底折成 422+13 键，未覆盖 `RecursionError`。 | 见 §6.1：`POST /predict`，`Content-Type: application/json`，body 为 `"["×3000 + "0" + "]"×3000`（6,001 B）；或 `{"Product": [[…3000 层…]], …}`（6,137 B）。复测脚本 `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\api_deep_recheck.py`；结果 `api_deep_recheck.json`（HTTP 400、`n_keys=1`、`detail=There was an error parsing the body`，`/health` 后 200）。 | **中**（仅需约 6 KB 请求体即可触发；契约破坏：按 13 键解析的客户端在 400 上会 KeyError/解析失败，且 400 与文档承诺的 422 语义不同；服务不崩是唯一缓冲）**。**状态：已修复，见 T15**（`src/api.py` 在 T8b F2 同一条 `StarletteHTTPException` 处理器路径识别 `__cause__` 为 `RecursionError` 的 400，折成 422 + 13 键 + `invalid_body`/`field=null`，detail 不回显原文；回归 `tests/test_t15_fixes.py::test_api_deep_nested_body_is_422_with_service_shape`） |
| Z4-F3 | **Content-Type 缺失 / `text/plain` / `application/x-www-form-urlencoded` 时 `POST /predict` 返回 422 + 13 键 `rejected`/`invalid_body`（`field=null`，detail“请求体必须是 JSON object（5 个特征组成的 dict）”），即使 body 本身是合法 5 字段 JSON 也不解析。** 命中期望的兜底分支（不是裸 400/500），但与“接口 body 是 JSON object，未规定必须携带 `Content-Type: application/json`”的宽松读法存在口径差：文档（`interface.md` §10.3/§10.4）没有一句明确“缺 `Content-Type` 或非 JSON Content-Type 会被拒绝为 422 `invalid_body`”。 | 见 §4 C1–C3：同一合法 body，仅省略/替换 `Content-Type` 头；对比 C4（`application/json; charset=utf-8` → 200 + 13 键）。 | 低/信息（行为安全且仍是 13 键，不是崩溃；建议文档补一句“仅 `application/json`（含带参数）才按 JSON 解析，否则 422 `invalid_body`”即可闭环） |
| Z4-F4 | “超深嵌套”的文档空白：`docs/interface.md` §10.3 列出的 12+1 个场景未包含“超深 JSON（递归深度）”；T8 的 89 条也未触发该路径（否则不会有本轮新发现）。CLI 侧同源（`interface.md` 的“坏行不中断”只举了“JSON 解析失败”的例子，没有区分“语法错”与“解析器递归上限”）。 | 对照 `docs/interface.md` §10.3 场景表、§3.2 规则 2；本轮 E5–E7 / F3–F6。 | 信息（文档补齐“嵌套深度上限”及统一处理承诺，与 F1/F2 的修复配套）**已随 T15 补文档**（`docs/interface.md` §3.2 规则 9、§5.1、§10.3 T15 补充、§10.4、§10.6/§10.8） |

> 与前一轮的关系：T8 的 89 条（`data/attack_results.json`）为 82 consistent / 5 inconsistent / 2 undefined，已记录
> “非 UTF-8 崩溃截断（F1）”“HTTP 非法 UTF-8 返回 400+2 键（F2）”等；本轮 Z4-F1/F2 是**不同触发面**（JSON
> 递归深度而非字节编码），且均不在 T8 的 89 条覆盖内。Z4-F1 与 T8-F1 的后果同型（崩溃 + 输出截断 + 退出码
> 与 rejected 撞车），Z4-F2 与 T8-F2 的后果同型（FastAPI 默认 400 单键 `detail` 破坏 13 键契约）。

---

### 证据文件（仓库外 `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\`）

- `expectations.json`（先写，25 条）、`results.json`（主测 22.6 KB 全量结果）、`api_deep_recheck.py` /
  `api_deep_recheck.json` / `uvicorn_deep_recheck.log`（API 深度复测）、`run_z4.py`
- `deep_cli/in_{2000,3000,5000,10000,100000}.jsonl`、`out3000.stderr`、`out_3000.jsonl`、
  `out_3000_recheck.jsonl`、`out_{5000,10000,100000}.jsonl`、`recheck_out_*` / `recheck_err_*`
- `cli_batch_repeat_determinism/{in.jsonl, out_A.jsonl, out_B.jsonl}`
- 未写入/修改仓库内任何文件（本文件除外）。
