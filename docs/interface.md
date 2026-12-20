# 命令行接口文档（`src/cli.py`）

> 面向**没读过本项目代码**的开发者：读完本文应能独立安装、跑通三个子命令、按 JSON 键名接管道，
> 并知道哪些情况它会拒绝、哪些情况它只是提醒。
>
> 本文所有"输出"区块都是**真实运行的终端输出原文**（2026-12-13，Windows 11 + Python 3.13.9 +
> scikit-learn 1.7.2，模型产物 `nb_v1`）。复现方式见 §8。命令里统一写 `python`；本次实录实际使用的
> 解释器是 `C:\Users\ASUS\anaconda3\python.exe`（`python` 的等价写法）。

---

## 1. 这是什么

`src/cli.py` 是阶段四交付物的**命令行接口**，薄薄一层，架在预测服务层 `src/service.py` 之上：

```
命令行参数 ──► src/cli.py（解析 / IO / 排版 / 退出码）──► src/service.py（校验 + 预测 + 披露）
                                                              └─► models/nb_v1.joblib（版本化产物）
```

它把"一条投诉的 5 个字段"变成"三分类结果 + 置信度 + 警告 + 结构化错误"，支持三种用法：

| 子命令 | 用途 | 输入 | 输出 |
| --- | --- | --- | --- |
| `predict` | 单条预测 | 5 个命令行选项 | 人类可读文本，或 `--json` 单行 JSON |
| `batch` | 批量预测 | JSONL 文件（每行一个 record） | JSONL 文件（每行一个结果），外加 stderr 汇总 |
| `version` | 自述信息 | — | 模型版本 / sklearn 版本 / 训练数据指纹 |

**CLI 不做任何业务判断**：输入是否合法、要不要弃权、是否附带 monetary 披露，全部由服务层决定，
CLI 只负责把结论排版并翻译成退出码。所以想改预测行为要去改 `src/service.py`，改 `cli.py` 是改不动的。

---

## 2. 前置条件

| 项目 | 要求 | 说明 |
| --- | --- | --- |
| Python | 3.10+（本项目在 3.13.9 上开发与验收） | `scikit-learn==1.7.2` 本身要求 ≥ 3.10；代码还用了 `from __future__ import annotations` |
| 依赖 | `pip install -r requirements.txt` | CLI 直接用到 `numpy` / `pandas` / `scikit-learn` / `joblib` |
| 模型产物 | `models/nb_v1.joblib`（132 KB）+ `models/nb_v1.model_card.json` | 已随仓库提供；被删了可重新导出（§2.1） |
| 工作目录 | 任意（脚本按自身路径定位 `models/`） | 本文示例均在仓库根目录执行 |
| 内存 | 预算 ≤ 4 GB | CLI 进程实测峰值 ≈ 150 MB（其中加载产物只增加 ≈ 2 MB，其余是 numpy/pandas/sklearn 的导入） |

### 2.1 模型产物怎么来

按 `README.md` 的「复现：阶段四 T3（MultinomialNB 训练与导出）」一节：

```bash
python src/train_nb.py            # 约 10 秒，输出 models/nb_v1.joblib + .model_card.json
```

前提是 `data/train.parquet` 已存在（同一 README 的「运行方法」第 5 步 `python src/split_temporal.py` 生成）。
**CLI 不读 `data/test.parquet`，也不需要它**——预测只需要产物。

产物缺失或版本错配时 CLI **不会**降级运行，而是直接以退出码 `2` 退出（见 §4）：

```
[启动失败] ServiceStartupError: 找不到产物文件 .../models/nb_v1.joblib；先用 `python src/train_nb.py --version nb_v1` 导出，或检查 models_dir
```

---

## 3. 子命令

### 3.1 `predict`：单条预测

| 参数 | 必填 | 取值 | 语义 |
| --- | --- | --- | --- |
| `--product` | 建议给 | 字符串 | 特征 `Product` |
| `--issue` | 建议给 | 字符串 | 特征 `Issue` |
| `--company` | 建议给 | 字符串 | 特征 `Company` |
| `--state` | 建议给 | 字符串 | 特征 `State`（两字母代码为主） |
| `--via` | 建议给 | 字符串 | 特征 `Submitted via`（完整名带空格，选项名缩写为 `--via`） |
| `--json` | 否 | 开关 | 输出服务层原始 dict 的**单行** JSON（供脚本管道） |
| `--model-version` | 否 | 默认 `nb_v1` | 选哪一份产物：`models/<version>.joblib` |
| `--models-dir` | 否 | 默认仓库 `models/` | 产物目录 |

五个特征选项**都写成"建议给"而不是"必填"**，这是刻意的：不给某个选项 ≠ 参数错误，而是"该字段缺失"，
这个语义要原样交给服务层去判（`Product` 缺失会被拒；`State` / `Submitted via` 缺失会被服务层填
`"Unknown"` 后照常预测；`Issue` / `Company` 缺失按透传处理）。CLI 若在参数层强制必填，就把一条本来
能给出答案的请求挡在了门外；若自己填默认值，则是替调用方编造数据。两种都不做，所以不设 `required=True`。

单条正常预测（`ok` 档）：

```bash
python src/cli.py predict \
  --product "Credit reporting or other personal consumer reports" \
  --issue "Incorrect information on your report" \
  --company "EQUIFAX, INC." --state GA --via Web
```

```
状态：ok
预测类别：Closed with explanation
概率（按 classes 顺序，列和 = 1）：
    Closed with explanation             0.6138
    Closed with non-monetary relief     0.3862
    Closed with monetary relief         0.0000
置信度：最大类别概率 0.614 ≥ τ=0.55（tier=high）
未见取值：无
服务填充：无
需人工复核：否
警告：无
模型版本：nb_v1
```

退出码 `0`。注意 `Closed with monetary relief` 显示 `0.0000` 只是**显示层 4 位小数**的结果，
JSON 里是全精度（`0.0000xx`），不要拿文本输出去算比值。

缺一个字段（不给 `--company`）：

```bash
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
  --state IL --via Web
```

```
状态：rejected
预测类别：（无，输入被拒绝，未产生预测）
错误：
    - [missing_field] Company：缺少字段 'Company'（5 个特征都必须出现）
模型版本：nb_v1
```

退出码 `1`。被拒绝时不打印概率表——服务层返回的 `probabilities` 是 `null`，CLI 不会补零、
也不会用先验分布冒充预测。

State 形态非法（这是本项目最容易被误判的一条边界，见 §7.1）：

```bash
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
  --company "EQUIFAX, INC." --state "12345" --via Web
```

```
状态：rejected
预测类别：（无，输入被拒绝，未产生预测）
错误：
    - [invalid_format] State：State='12345' 形态非法：要求 ASCII 字母开头，仅含字母/空格/.'-；训练期未出现但形态合法的取值（如 'ZZ'）不会被拒，只会打未见值标记
模型版本：nb_v1
```

退出码 `1`。

同一台机器上的 `--json` 输出（单行，可直接喂给 `jq` / `python -c "json.load(sys.stdin)"`）：

```bash
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
  --company "Bread Financial Holdings, Inc." --state PA --via Web --json
```

```json
{"status": "warning", "model_version": "nb_v1", "prediction": "Closed with monetary relief", "probabilities": {"Closed with explanation": 0.40820016711941365, "Closed with non-monetary relief": 0.1494952030958717, "Closed with monetary relief": 0.44230462978471524}, "classes": ["Closed with explanation", "Closed with non-monetary relief", "Closed with monetary relief"], "confidence": {"max_probability": 0.44230462978471524, "tau": 0.55, "tier": "low", "note": "最大类别概率 0.442 < τ=0.55（τ 由 train 内部 2023 年验证集标定，见 data/tau_calibration.json）：置信度不足，建议人工复核"}, "unseen_company": false, "unseen_value": {"Product": false, "Issue": false, "Company": false, "State": false, "Submitted via": false}, "unseen_fields": [], "imputed_fields": [], "warnings": ["最大类别概率 0.442 < τ=0.55（τ 由 train 内部 2023 年验证集标定，见 data/tau_calibration.json）：置信度不足，建议人工复核", "定量披露：monetary relief 类历史 precision≈0.18（阶段三测试集，recall≈0.82），即该类预测中约八成是误报——请把本结果当作「需要人工核实是否已获赔」的线索，不得直接作为赔付结论。"], "needs_review": true, "errors": []}
```

退出码 `0`（`warning` 档不是失败）。这一条同时踩中两个提醒：低置信度（0.442 < τ）与 monetary 强制披露，
所以 `warnings` 有两条、`needs_review` 为 `true`——但 `status` 仍只由置信度决定。

### 3.2 `batch`：批量预测

| 参数 | 必填 | 取值 | 语义 |
| --- | --- | --- | --- |
| `--input` | 是 | 路径 | 输入 JSONL，每行一个 record dict（UTF-8；带 BOM 也能读） |
| `--output` | 是 | 路径 | 输出 JSONL（UTF-8，换行固定为 `\n`，与平台无关） |
| `--max-rows` | 否 | 正整数 | 最多处理前 N 行（上限保护）；到上限后剩余行不处理，并在 stderr 提示 |
| `--model-version` / `--models-dir` | 否 | 同上 | 同上 |

行为约定：

1. **一行进、一行出**：输出行序与输入行序严格一一对应，坏行也占一个位置（不会因为丢行导致下游错位）。
2. **坏行不中断**：JSON 解析失败的行写成一条 `status="rejected"`、`errors[0].code="invalid_json"`
   的结果，其余行照常处理（`json.loads` 抛出 `RecursionError` 的兜底分支也记 `invalid_json`，见规则 9）。
3. **被拒绝的行不中断**：`rejected` 只是这一行的结论，不是批处理的失败。
4. **纯空白行被跳过**（不计入总行数）：JSONL 常见的尾随空行不该把退出码从 `0` 顶成 `1`。
   行号仍按物理行计，报错里的"第 N 行"与编辑器一致。
5. **未知字段拒收**（T8b F3）：一行里出现 5 个特征以外的键时，该行写成 `rejected`、
   `errors[].code="invalid_body"`、`field` = 拼错的键名；与 API 的 `extra="forbid"` 逐字对齐。
   静默忽略会把"字段名拼错"伪装成"字段缺失"，结果是模型少看一列而报告里看不出来。
6. **输入编码预检**（T8b F1）：在打开 `--output` **之前**流式验证整个输入文件可按 UTF-8 解码
   （首行剥 BOM）；失败则整批不处理、退出码 `3`、`--output` 连打开都不打开（已有内容不被截断）。
   预检是文件级的，**不受 `--max-rows` 影响**——文本模式读文件本来就会按缓冲区预读，
   "只验前 N 行"给不出稳定语义。选预检而非"坏行记 rejected"的理由：编码是文件级 IO 属性，
   不是一条 record 的业务结论；且退出码 `3`（输入错误）不会与 `1`（存在 rejected）撞车。
7. **汇总写 stderr**：`批处理汇总：总行数=X ok=Y warning=Z rejected=W`，stdout 不输出任何东西
   （便于 `... 2>/dev/null` 静默跑批）。
8. **流式处理**：逐行读、逐行写，内存占用与文件行数无关（编码预检同样逐行解码，不驻留全文）。
9. **嵌套深度上限 100 层**（T15，Z4-F1）：每行在 `json.loads` **之前**先做字符串感知的词法深度
   预检（只数字符串字面量之外的 `{`/`[`，处理 `\"`/`\\` 转义）；嵌套深度 > 100 的合法/畸形 JSON
   行直接写成 `status="rejected"`、`errors[0].code="invalid_body"`、`field=null`，不进入解析器；
   仍只标记该行、不中断后续行、不截断输出。选 100 的理由：合法 record 是扁平 5 字段对象（深度 1），
   100 层远低于 CPython `json` 解析器约 2000–3000 层才触发的 `RecursionError`（且该阈值随解释器/
   栈大小漂移）；预检把拒绝边界固定且可复现。若预检之外的输入仍触发 `RecursionError`，由
   `except RecursionError` 兜底记 `invalid_json`（同为 13 键 rejected），不会崩溃或截断。

示例：一个 6 行的混合输入（含正常行、低置信度行、缺字段行、未见公司行、类型错误行、非 JSON 行）。

```bash
cat > data/cli_demo_input.jsonl <<'EOF'
{"Product": "Credit reporting or other personal consumer reports", "Issue": "Incorrect information on your report", "Company": "EQUIFAX, INC.", "State": "GA", "Submitted via": "Web"}
{"Product": "Credit card", "Issue": "Getting a credit card", "Company": "Bread Financial Holdings, Inc.", "State": "PA", "Submitted via": "Web"}
{"Product": "Credit card", "Issue": "Getting a credit card"}
{"Product": "Debt collection", "Issue": "Attempts to collect debt not owed", "Company": "__NOT_A_REAL_COMPANY__", "State": "ZZ", "Submitted via": "Web"}
{"Product": 42, "Issue": null, "Company": "X", "State": "CA", "Submitted via": "Web"}
this line is not json at all
EOF

python src/cli.py batch --input data/cli_demo_input.jsonl --output data/cli_demo_output.jsonl
```

stderr：

```
批处理汇总：总行数=6 ok=2 warning=1 rejected=3
```

退出码 `1`（因为存在 `rejected`）。逐行核对 `data/cli_demo_output.jsonl` 的结果（下表由
`python -c` 读输出文件生成，不是手写的）：

| 行 | status | prediction | 最大类概率 | errors |
| --- | --- | --- | --- | --- |
| 1 | `ok` | Closed with explanation | 0.6138 | — |
| 2 | `warning` | Closed with monetary relief | 0.4423 | — |
| 3 | `rejected` | `null` | — | `missing_field` ×3（Company / State / Submitted via） |
| 4 | `ok` | Closed with explanation | 0.9327 | — |
| 5 | `rejected` | `null` | — | `invalid_type`（Product 是数字 42） |
| 6 | `rejected` | `null` | — | `invalid_json` |

第 4 行值得注意：公司是编的（`__NOT_A_REAL_COMPANY__`）、州是 `ZZ`，`status` 仍是 `ok`——
训练期没见过的取值只是"这几列不参与判断"，不是错误；它体现在 `unseen_fields` /
`warnings` 里（详见 §6）。

`--max-rows 2` 的下限保护：

```bash
python src/cli.py batch --input data/cli_demo_input.jsonl \
  --output data/cli_demo_trunc.jsonl --max-rows 2
```

stderr：

```
[截断] 已达 --max-rows 2，剩余行未处理
批处理汇总：总行数=2 ok=1 warning=1 rejected=0
```

退出码 `0`——**注意**：`0` 只表示"处理过的行都成功"，不代表整个文件已处理完。是否被截断要看 stderr
那一行（这是有意的：把截断做成非零退出码会让"先跑 100 行看看"变成脚本里的错误分支）。

### 3.3 `version`：产物自述

| 参数 | 必填 | 语义 |
| --- | --- | --- |
| `--json` | 否 | 以单行 JSON 输出（字段同下） |
| `--model-version` / `--models-dir` | 否 | 同上 |

```bash
python src/cli.py version
```

```
模型版本：nb_v1
产物文件：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\models\nb_v1.joblib（格式 cfpb-nb-bundle/1）
sklearn 版本：1.7.2（模型卡记录 1.7.2，已校验一致）
训练数据指纹（读自模型卡，未重算）：
    算法：sha256-sorted-complaint-id-v1
    sha256：cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667
    行数：4,456,111
    缺失 ID 数：0
    训练文件：data/train.parquet
    训练时间：2026-12-12T16:01:52+00:00
```

退出码 `0`。指纹**读自模型卡**而不是重算：重算要扫 4.46M 行训练集，而 `version` 的用途是"确认我手上这份
产物是不是那一份"，读卡片既够快也不会因为训练集被换掉而给出与卡片不一致的数字（真要重算，用
`src/train_nb.py` 的验收脚本）。

`version --json` 额外给出 `bundle_format`、`bundle_path`、`features`、`classes`、`tau`，便于脚本核对：

```bash
python src/cli.py version --json
```

```json
{"model_version": "nb_v1", "bundle_format": "cfpb-nb-bundle/1", "bundle_path": "D:\\Project\\2026python\\cfpb-project\\cfpb-complaint-analysis\\models\\nb_v1.joblib", "sklearn_version": "1.7.2", "card_sklearn_version": "1.7.2", "features": ["Product", "Issue", "Company", "State", "Submitted via"], "classes": ["Closed with explanation", "Closed with non-monetary relief", "Closed with monetary relief"], "tau": 0.55, "fingerprint": {"algorithm": "sha256-sorted-complaint-id-v1", "description": "域前缀 'cfpb-train-fingerprint/v1\\0' + 行数(8 字节小端 uint64) + 排序后 Complaint ID 按 100 万行分块的 int64 小端 C 序字节流，依次追加进 sha256；排序使指纹与行序无关，缺失 ID 记 -1", "n_missing_ids": 0, "n_rows": 4456111, "sha256": "cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667"}}
```

---

## 4. 退出码

| 码 | 含义 | 典型触发 | 调用方该怎么做 |
| --- | --- | --- | --- |
| `0` | 全部成功 | `ok`（含 `warning` 档） | 正常消费结果 |
| `1` | 至少一条 `rejected` | 缺字段、空串、类型错、State 形态非法、坏 JSON 行 | 读 `errors` 修数据，**不要盲目重试** |
| `2` | 服务启动失败 | sklearn 版本与模型卡不符、产物缺失/格式号不符/特征顺序不符 | 修环境或重新导出产物，重试无用 |
| `3` | 输入文件或参数错误 | 路径不存在、`--input` 与 `--output` 同路径、`--max-rows` 非正数、输入文件非 UTF-8（编码预检失败，T8b F1）、参数写错 | 修命令 / 把输入转成 UTF-8 |

两条容易踩的细节：

- **`warning` 不是失败**：低置信度仍然给出了答案（退出码 `0`），要区分"不可用"与"不确定"请看 `status` 字段。
- **`3` 优先于 `2`**：路径与输入编码预检都在服务启动之前。命令敲错时不必先花两秒加载产物才发现
  路径写错；两者同时出错时报 `3`。`argparse` 默认的参数错误退出码是 `2`，与"启动失败"撞车，
  CLI 已覆盖为 `3`。
- **`3` 不与 `1` 撞车**（T8b F1）：整个文件读不了是"输入错误"（`3`，且不碰 `--output`）；
  文件能读但其中几行被拒是"处理结论"（`1`，输出照常逐行给出）。修复前前者抛
  `UnicodeDecodeError` 被 Python 计成 `1`，调用方误以为"只是数据有几行坏"，而输出其实已被截断为 0 字节。

---

## 5. JSON 输出：13 个键

`predict --json`、`batch` 的每一行输出，都是同一个形状：**键集恒定 13 个**，与 `status` 无关
（被拒绝时该 `null` 的键给 `null`，不删键）。下游可以无条件按固定键名取值。

| # | 键 | 类型 | 取值范围 | 语义 |
| --- | --- | --- | --- | --- |
| 1 | `status` | string | `"ok"` / `"warning"` / `"rejected"` | 三档结论。只表达**置信度档**，不混装"有没有附加信息" |
| 2 | `model_version` | string | 目前恒为 `"nb_v1"` | 产出这条结果所用产物的版本号 |
| 3 | `prediction` | string \| null | 三个类别名之一；`rejected` 时为 `null` | 预测类别（概率最大者） |
| 4 | `probabilities` | object \| null | 3 个 `[0,1]` 浮点，**列序 = `classes` 顺序**，行和 ≈ 1；`rejected` 时为 `null` | 三类概率。别对它排序后再用，列序是编码器/模型的契约 |
| 5 | `classes` | array[string] | 恒为 3 个、顺序固定：`Closed with explanation` / `Closed with non-monetary relief` / `Closed with monetary relief` | 概率列的类名，与 `probabilities` 的键序一致 |
| 6 | `confidence` | object \| null | `{max_probability, tau, tier, note}`；`rejected` 时为 `null` | `max_probability` 为最大类概率，`tau` 为弃权阈值（T7 标定值 `0.55`，见 `data/tau_calibration.json`），`tier` ∈ `"high"`/`"low"`，`note` 是给人看的一句话 |
| 7 | `unseen_company` | boolean | — | `unseen_value["Company"]` 的便捷别名（阶段四最常见的新公司场景，单列一个布尔量便于筛选） |
| 8 | `unseen_value` | object[str→bool] | 恒含 5 个键（= 5 个特征） | 逐字段"该取值训练期未出现"标记；被服务层填成 `Unknown` 的字段（见 `imputed_fields`）恒为 `false` |
| 9 | `unseen_fields` | array[string] | `unseen_value` 为 `true` 的字段，顺序 = 特征顺序 | 便于直接拼接提示语："哪几列没有信号" |
| 10 | `imputed_fields` | array[string] | `"State"` / `"Submitted via"` 的子集 | 服务层替调用方填了 `"Unknown"` 的字段（因为调用方没给或给了 `None`） |
| 11 | `warnings` | array[string] | 0–4 条（低置信度、未见取值、monetary 披露、概率行和异常） | 面向人的提示语，文案原文见 §6。**不改变 `status`** |
| 12 | `needs_review` | boolean | — | "建议人介入"的合并信号：`tier=="low"` 或 `prediction` 为 monetary 类 |
| 13 | `errors` | array[object] | 每项 `{code, field, detail}`；非 `rejected` 时为空数组 | 拒绝原因，可多条同时报（缺 3 个字段就 3 条），`field` 为 `null` 表示"整个入参的问题" |

`status` 的三档与 `needs_review` 的关系（两条**独立**的轴，不要混用）：

| 情形 | `status` | `needs_review` | `warnings` |
| --- | --- | --- | --- |
| 正常且高置信 | `ok` | `false` | 通常空 |
| 训练期没见过的新公司 / 新州名 | `ok` | `false` | 1 条"未出现" |
| 最大类概率 < τ | `warning` | `true` | 1 条"建议人工复核" |
| 判为 monetary 类（无论置信度） | `ok` 或 `warning` | `true` | 必带 1 条 precision≈0.18 的定量披露 |
| 输入不合法 | `rejected` | `false` | 空（原因在 `errors`） |

### 5.1 `errors[].code` 取值表

| `code` | `field` | 触发条件 |
| --- | --- | --- |
| `invalid_record` | `null` | 整条入参不是 dict/Mapping（JSONL 里是数组/字符串/数字） |
| `missing_field` | 字段名 | 5 个特征里缺了某个键（命令行缺对应选项、JSON 里缺该 key） |
| `missing_value` | `"Product"` | `Product` 的键在、值是 `null`/NaN（该列不接受缺失；其余字段缺失另有规则） |
| `invalid_type` | 字段名 | 值不是字符串（数字、数组、布尔、嵌套对象） |
| `empty_string` | 字段名 | 值是空串或纯空白。**注意**：这与"不给这个键"是两件事——空串意味着上游字段错位 |
| `too_long` | 字段名 | 长度 > 200 字符（训练期最长合法值 88，阈值取 2.3 倍余量，专拦"粘进一整段正文"） |
| `invalid_format` | `"State"` | State 形态非法（纯数字、带数字、符号、非 ASCII 等），边界见 §7.1 |
| `invalid_json` | `null` | **只可能由 CLI 产生**：这一行不是合法 JSON（或 `json.loads` 抛出 `RecursionError` 的兜底分支，T15）。`detail` 含行号与列位置/递归超限说明，不回显原文 |
| `invalid_body` | 字段名或 `null` | 请求体 / record 在进服务层之前就被 Provider 拒：API 侧为非法 JSON、非 object、未知字段、类型错、**非法 UTF-8**（T8b F2）、**嵌套过深触发解析器 `RecursionError`**（T15，Z4-F2）；CLI batch 侧为**未知字段**（T8b F3）、**嵌套深度 > 100 层预检**（T15，Z4-F1）；两者同码。服务层自身永不产生此码 |

---

## 6. 警告文案原文

以下三条由 `src/service.py` 定义为常量，接口逐字返回（`tests/test_service.py` 逐字比对）。
引用请整句引用，不要改写——尤其是 monetary 那条，去掉"误报"二字就变成了危险的赔付结论。

**低置信度**（`status` 会变成 `warning`）：

```
最大类别概率 {p:.3f} < τ={tau:g}（τ 由 train 内部 2023 年验证集标定，见 data/tau_calibration.json）：置信度不足，建议人工复核
```

实跑得到的那一条：

```
最大类别概率 0.442 < τ=0.55（τ 由 train 内部 2023 年验证集标定，见 data/tau_calibration.json）：置信度不足，建议人工复核
```

**monetary 定量披露**（判为 `Closed with monetary relief` 时**必然**出现，与置信度无关）：

```
定量披露：monetary relief 类历史 precision≈0.18（阶段三测试集，recall≈0.82），即该类预测中约八成是误报——请把本结果当作「需要人工核实是否已获赔」的线索，不得直接作为赔付结论。
```

**训练期未出现**（`status` 不变，仅提示）：

```
字段取值训练期未出现：{fields}（对应 one-hot 全 0 行，这几列不参与本行判断）
```

另有第四条只在异常情况下出现：概率行和偏离 1 超过 `1e-6` 时追加一条"疑似编码器与模型错配，结果不可信"
——这是产物损坏的征兆，正常不会看到。

---

## 7. 已知限制（如实写）

### 7.1 `State` 的形态校验边界

判据只有一条正则（先 `strip` 再匹配）：`^[A-Za-z][A-Za-z .'\-]*$`，即"ASCII 字母开头，其余只允许字母、
空格、`.`、`'`、`-`"。由此产生的边界行为：

| 输入 | 结果 | 原因 |
| --- | --- | --- |
| `"GA"`、`"DC"` | 正常预测 | 训练期出现过的取值 |
| `"ZZ"`、`"California"`、`" Puerto Rico "`、`"us"` | `ok`，但 `unseen_value["State"]=true` | 形态合法、只是训练期没有：one-hot 全 0，不参与判断 |
| `"12345"`、`"94103"`、`"CA123"`、`"!!@##"` | `rejected`（`invalid_format`） | 州字段出现数字/符号，基本只能是列错位 |
| `"北京"`、`"Ã©Ã©"` | `rejected`（`invalid_format`） | 非 ASCII 一律拒绝，**包括合法中文州名**——这是有意的代价：编码损坏与"多语言输入"在这条正则上无法区分，宁可让上游改建数据契约 |
| `""`、`"   "` | `rejected`（`empty_string`） | 给了空值 ≠ 没给；想表达"不知道"就不要给这个键 |
| 键缺失 / `null` | `ok`，`State="Unknown"`，记入 `imputed_fields` | 与离线清洗同一套填充规则 |

`Company` / `Issue` / `Product` **不做格式校验**：`Company` 有 6,767 个自由文本取值、`Issue` 是长句，
套白名单只会误杀合法输入。所以 `--company "__NOT_A_REAL_COMPANY__"` 会被当成"新公司"照常预测
（§3.2 第 4 行），CLI 不验证公司是否真实存在。

### 7.2 进程与并发

- **单进程、无并发保证**：CLI 每次调用都是"起进程 → 加载产物 → 处理 → 退出"，`predict` 每次付出
  约 2.6 秒的固定启动成本（解释器 + `sklearn`/`pandas` 导入 + 产物加载），单行预测约 13 ms
  （实测见 §8.2）。要跑大量单条请求，用 `batch`，不要 `for` 循环调 `predict`；要跑全量数据，
  两条都别用，走 `train_nb.predict_proba` 的向量化路径。
- **未做线程安全验证**：同一个 `PredictionService` 实例在**同进程多线程**下并发调用 `predict`
  没有压测过（编码器 `transform` 与 NB 的前向计算是只读的，但项目没为并发做过保证）。需要并发
  请起多进程，各自加载产物。
- **`batch` 是串行的**：逐行预测，没有并行、没有分片。吞吐量级见 §8.2 的实测。
- **产物重载策略：每次调用重新加载**。这样"换产物"只需换 `--model-version`，不需要常驻服务；
  代价就是上面说的启动成本。

### 7.3 批量的取舍

- **纯空白行被跳过**，因此"输出行数"可能小于"文件物理行数"。需要严格对齐时，输入文件不要留空行。
- **`--max-rows` 截断后退出码仍按已处理行判定**：可能出现"退出码 0 但文件没处理完"。截断提示只写
  stderr，机器消费方若要严格判断必须解析 stderr 或自己数输出行数。
- **坏 JSON 行不回报原文**：`detail` 只给行号、列位置和解析器原话（不排除该行含调用方敏感数据）。
- **编码预检覆盖整个文件**（T8b F1）：`--max-rows N` 也不会跳过尾部坏字节；文本模式读文件会按
  缓冲区预读，"只验前 N 行"在实测里并不成立。预检是流式的，不把文件读进内存。
- **没有重试**：任何一行失败都不会被重试；容错就是"标记并继续"。
- **`--input` 与 `--output` 不允许同路径**（边读边写会毁掉输入），这条在动手前拦下，退出码 `3`。

### 7.4 语义边界

- **τ = 0.55 是标定值，不是"过半"这种直觉约定**。T7 用 train 内部 2023 年行（1,291,331 行）
  在两个口径上扫格标定：`warning` 档在 2023 年数据上的触发率是 14.44%（nb_v1 直接预测）/ 14.09%
  （只用 ≤2022 重拟合），触发组里 53.1% / 55.2% 确实是判错的——比整体错误率（35.6% / 37.2%）高约
  1.5 倍。**阈值与全部网格数字、代价曲线、产能阶梯见 `data/tau_calibration.json`**，报告素材见
  `docs/tau_calibration.md`。占位的 0.5 卡在"悬崖左边一格"（触发率仅 0.098% / 0.178%），
  T5 那 2,000 行抽样里只有 1 行（0.05%）触发，现按 τ=0.55 重算为 298 行（14.90%，见 §8.2）。
- **`status="ok"` 仍然不代表"可信"**：它只表示"最大类概率 ≥ 0.55"。NB 的最大类概率被压在
  0.42~1.0，区间内每一档都可能错——0.55~0.60 这一带的实测错误率是 53.1%（口径 A）/ 35.7%（口径 B），
  0.95 以上才降到 6.0% / 7.2%。所以 `ok` 的含义是"没达到复核门槛"，不是"预测正确"。
- **模型本身很弱**：阶段三测试集 macro F1 0.4167，monetary 类 precision≈0.18。接口能保证的是
  "错误输入给出结构化错误、不确定时提醒、monetary 必然带披露"，**不保证预测准**。
- **类别集合固定为三个**：`classes` 恒为 3 个、顺序固定；不做二分类或多标签。
- **输出没有 schema 版本号**（只有 `model_version`）。未来若增删键，需要调用方自行做兼容；
  这也是接口文档必须存在的理由之一。
- **不做业务合规判断**：接口不判断投诉是否属于模型适用范围（例如 2024 年之后的新产品），
  全部交给 `unseen_*` 标记由调用方决定。

### 7.5 环境相关

- **输出编码固定为 UTF-8，与系统代码页无关**。`src/cli.py` 的 `__main__` 里对 `sys.stdout` /
  `sys.stderr` 做了 `reconfigure(encoding="utf-8", errors="replace")`，所以不管进程跑在 65001、
  936 还是别的代码页下，**同一份结果总是同一串字节**。这不是洁癖，是 T5 验收时实测到的故障：

  | 环境（同一台机器、同一条 `version`） | 修复前 | 修复后 |
  | --- | --- | --- |
  | 代码页 936，无任何 `PYTHON*` 变量 | 457 字节，GBK 编码，按 UTF-8 严格解码**失败**（`invalid start byte @4`） | 526 字节，合法 UTF-8 |
  | `PYTHONIOENCODING=utf-8`，locale 仍 cp936 | 526 字节，合法 UTF-8 | 526 字节，合法 UTF-8 |
  | `PYTHONUTF8=1`（UTF-8 模式） | 526 字节，合法 UTF-8 | 526 字节，合法 UTF-8 |

  修复前同一份文本有 **457 / 526 两种字节形态**（差 69 字节，全是中文的编码差异）。这直接解释了
  首次验收里两条入口测试在 GBK 控制台变红：`subprocess.run(text=True)` 不传 `encoding` 时，
  **解码**用 `locale.getpreferredencoding(False)`（本机 cp936），而子进程的 stdout 编码由
  `PYTHONIOENCODING` / `PYTHONUTF8` 决定——两者可以不一致，于是中文首字节 `0x8f` 撞出
  `UnicodeDecodeError: 'gbk' codec can't decode byte 0x8f`。被测代码没错，错的是"读的一方用
  的编码约定和写的一方不同"。现在两边都钉死：CLI 写 UTF-8，`tests/test_cli.py` 的 `run_cli()`
  统一 `encoding="utf-8", errors="replace"` 读。

  强制 UTF-8 的**代价与边界**，如实写：

  - 若把输出重定向给只认 GBK 的老工具（`cmd` 的 `type`、部分旧编辑器），会看到乱码。选择
    "输出固定"而不是"跟随终端"，是因为可复现性优先：本文的实录、`--json` 管道、`data/*.jsonl`
    都按字节比对，输出随环境漂移就没法比对。这类场合先 `chcp 65001`，或让消费方按 UTF-8 读。
  - **真控制台**（`isatty()` 为真）本来就走 Windows 的 `WriteConsoleW`（PEP 528），中文由 API
    转成当前代码页显示，不需要 `chcp`；受影响的主要是**重定向 / 管道**。本次会话的 MinTTY 是
    伪终端（背后是管道），所以在 GBK 下曾看到 `状态：ok` 变成 `״̬��ok`。
  - 这条保证只在 `python src/cli.py ...` 这条入口上成立。`main(argv)` 被宿主**同进程**调用时
    **不动**宿主的 stdio（替宿主动 stdio 是越权，也会干扰 pytest 的捕获），宿主自己负责编码。
  - `errors="replace"` 的用意：公司名/问题描述是自由文本，可能夹上游编码损坏留下的孤立代理
    字符。严格模式会在"已经打印了半页结果"时抛 `UnicodeEncodeError`，把一条本来能给出的预测
    变成崩溃——宁可显示一个 `?`，不要丢整条结果。
- **`version` 打印的是绝对路径**（`bundle_path`），不同机器上自然不同；跨机器比对请只看
  `model_version` 与 `fingerprint.sha256`。

---

## 8. 复现与验证基线

### 8.1 本文示例的重跑方式

```bash
# 0) 前置：依赖 + 产物（见 §2.1）
python src/cli.py version                     # 能打出指纹，说明产物可用

# 1) §3.1 三条 predict 示例（命令原样复制即可）
# 2) §3.2 的 batch 示例：先 cat > data/cli_demo_input.jsonl 造输入，再跑 batch
# 3) §3.3 version 与 version --json

# 4) 自动化测试
python -m pytest tests/test_cli.py -q          # 22 passed（实测 10.83 s，含 3 次子进程启动）
python -m pytest tests/ -q                     # 全量 291 passed（实测 35.45 s）
```

本次交付的验证记录（2026-12-13；第 3、4 行是 T5 验收时补的编码鲁棒性回归，同一台机器）：

| 项目 | 结果 |
| --- | --- |
| `python -m pytest tests/test_cli.py -q` | `22 passed in 10.83s` |
| `python -m pytest tests/ -q` | `291 passed in 35.45s` |
| 去掉 `PYTHONUTF8`/`PYTHONIOENCODING`/`LANG`/`LC_ALL`（纯 GBK 代码页）后跑全量 | `291 passed in 35.68s` |
| 代码页 936 + `PYTHONIOENCODING=utf-8`（T5 首次验收变红的那个组合）跑全量 | `291 passed in 34.82s` |
| `git status -s` | `M README.md`（仅追加"CLI 用法"一节）；`M docs/decision_log.md`（追加草稿 T5-①）、`M src/cli.py`、`M tests/test_cli.py`、`M docs/interface.md`；新增 `scripts_dev/make_cli_figs.py`、`figures/fig13_cli_status_mix.png`、`figures/fig14_cli_batch_timing.png`。`src/service.py` 未改动（见 §8.3） |

### 8.2 批量耗时实测

同一台机器、同一份产物，`batch` 跑 N 行真实记录（`data/train.parquet` 首个 row group 抽样 2,000 行，
seed=42；**不读 `test.parquet`**），每种规模 3 次独立进程，取中位数：

| N（`--max-rows`） | 墙钟时间（中位，秒） | 折合吞吐（行/秒） |
| --- | --- | --- |
| 100 | 4.01 | 25 |
| 500 | 9.33 | 54 |
| 1,000 | 15.98 | 63 |
| 2,000 | 29.49 | 68 |

线性拟合（最小二乘）：**固定开销 2.63 s + 13.4 ms/行**。三次重复之间的差异 < 1%。

这 2.63 s 里几乎没有"读模型"的份量：产物只有 132 KB，反序列化实测约 5 ms；时间全花在起进程与
`import pandas / sklearn` 上（单独 `import service` 一项就要约 2.3 s）。所以小批量（N=100）里 66%
的时间是纯启动开销；单行 13.4 ms 则说明这个 CLI 适合**抽检 / 人工排查 / 小批量运维**，不适合当
全量批处理引擎（4.46 M 行训练集按此速率约需 16.6 小时——全量请走 `train_nb.predict_proba` 的
向量化路径，那条路径一次 `transform` 处理整块数据）。

数据源：`data/cli_batch_evidence.csv`（每次运行的原始耗时与三档计数）、
`data/cli_status_distribution.csv`（`fig13` 左图的数据）；图：`figures/fig14_cli_batch_timing.png`
（耗时曲线）、`figures/fig13_cli_status_mix.png`（三档配比 + 最大类概率分布）。均由
`python scripts_dev/make_cli_figs.py` 生成，脚本内 `subprocess` 真跑 CLI，不手画、不截图。

那 2,000 行的三档配比（`fig13`）：`ok` 1,999 行（99.95%）、`warning` 1 行（0.05%）、`rejected` 0 行；
其中最大类概率 < τ 的只有 1 行（0.05%），判为 monetary 类 109 行（5.45%）且全部 `needs_review=true`。
这说明两件事：① 校验路径在**已清洗数据**上基本不触发（拒绝是给上游坏数据准备的，不是常态）；
② 占位 τ=0.5 让 `warning` 档几乎没有区分度，109 条"建议复核"里 108 条来自 monetary 强制披露而不是
低置信度——所以 T5 验收时不能把 `warning` 档当成弃权机制的成效来写。

**T7 标定后按 τ=0.55 重算同一份 2,000 行输入**（只读 `data/cli_bench/input_2000.jsonl` 逐行过
`PredictionService.predict`，**不覆盖** T5 的 `data/cli_demo_output.jsonl` / `data/cli_status_distribution.csv`，
那两份仍是 τ=0.5 时代的记录）：

| 指标 | τ=0.5（T5 记录） | τ=0.55（T7 重算） |
| --- | --- | --- |
| `ok` | 1,999（99.95%） | 1,702（85.10%） |
| `warning` | 1（0.05%） | 298（14.90%） |
| `rejected` | 0 | 0 |
| 最大类概率 < τ | 1（0.05%） | 298（14.90%） |
| `needs_review=true` | 109（5.45%） | 398（19.90%） |
| 判为 monetary | 109（5.45%） | 109（5.45%） |

14.90% 与标定报告在 2023 年验证集上测得的 14.44% 很接近（抽样不同：那 2,000 行取自第一个 row group，
不限于 2023 年），可以互相印证 τ 的触发率不是某一段数据的偶然。

### 8.3 关于"13/14 键"笔误

任务书允许修正 `src/service.py` 与 `docs/decision_log.md` 里"13/14 键"的笔误。本仓库检索
（`grep -rn "13/14\|14 个键\|14个键" --include=*.md --include=*.py .`）**无命中**：`_result()` 实际
返回 13 个键（`len(service.PredictionService('nb_v1').predict({...})) == 13`，且 `ok` 与 `rejected`
两档键集相同），文档与代码里也没有写成 14 的地方。因此 `src/service.py` 一行未动——不是漏改，
是无可改。`docs/decision_log.md` 本任务只追加了草稿 T5-①（输出编码鲁棒性），与键数无关。

---

## 9. 与 HTTP 层的关系

决策日志 #28 定的是"CLI 为主接口 + HTTP API 薄封装，两层共用服务层"。因此：

- 本文定义的 13 键结果形状、三档 `status`、错误码、退出码语义，**是 Provider 层的事实源**；
  将来的 HTTP 层只是把同一份 `service.PredictionService.predict` 的结果换成 JSON body，
  并把退出码映射为 HTTP 状态（`0`→200、`1`→422、`2`→503、`3`→400，具体见该层文档）。
- HTTP 层不得复制本文 §5/§6 的任何规则，只能复用 `src/service.py`。CLI 里也没有这些规则
  （`tests/test_cli.py` 有一条架构断言：`cli.py` 里不出现 `STATE_FORMAT_PATTERN`、`FIELD_MAX_LEN`、
  `LOW_CONFIDENCE_TAU`、`MONETARY_PRECISION_DISCLOSURE` 这些常量名，也不 `import cleaning`）。

> **2026-12-13 更新**：HTTP 层已实现（`src/api.py`，T6），完整契约见 **§10**。本节的分工描述不变：
> HTTP 只是把同一份 `predict` 结果换成 JSON body，映射关系是 `ok`/`warning`→200、`rejected`→422
> （不是按 CLI 退出码 1:1 平移，理由见 §10.3 的注）。

---

## 10. HTTP API（`src/api.py`）

> 面向**要接这个服务**的开发者：读完本节应能起服务、知道三个端点各自返回什么、哪些错误码在哪一层
> 产生、以及它明确**不**提供什么。
>
> 本节所有"输出"区块都是 **2026-12-13 的真实运行实录**（Windows 11 + Python 3.13.9 +
> scikit-learn 1.7.2 + fastapi 0.168.0 + uvicorn 0.56.0，产物 `nb_v1`）。复现方式见 §10.9。

### 10.1 这是什么

`src/api.py` 是服务层之上的**第二个 Provider**，薄封装：把 `PredictionService.predict` 的结论
翻译成 HTTP 语义，此外不做事。

```
HTTP 客户端（curl / httpx）
      │  JSON body（5 个可选字符串字段）
      ▼
uvicorn · ASGI server            单进程、无鉴权、无限流
      ▼
FastAPI 路由 + Pydantic 请求体   非法 JSON / 非 object / 未知字段 / 类型错 → 422（不进入服务层）
      ▼
service.PredictionService.predict  校验 · 弃权 · 披露 —— 唯一预测路径（T4）
      ▼
JSONResponse（ensure_ascii=False → UTF-8）
      ▼
200（ok / warning）或 422（rejected），body = 服务层 13 键 dict，原样透传
```

三件**不做**的事，每件都有测试兜住：

| 不做 | 具体含义 | 兜底断言 |
| --- | --- | --- |
| 不复制业务规则 | 没有第二个 `STATE_FORMAT_PATTERN` / `FIELD_MAX_LEN` / `LOW_CONFIDENCE_TAU` / 披露文案，也不 `import cleaning` | `test_api_does_not_reimplement_business_rules`（扫 AST，不扫文本） |
| 不加工响应 | `predict` 的返回值逐键原样返回，连 `probabilities` 的键序都不动 | `test_predict_ok_returns_200_and_service_dict_verbatim`（`payload == svc.predict(record)`） |
| 不降级 | 产物加载失败 → 进程拒绝启动，不存在"/health 503 但继续服务"的空壳 | `test_startup_failure_aborts_app_instead_of_degrading` |

### 10.2 前置条件与启动

| 项目 | 要求 | 说明 |
| --- | --- | --- |
| Python | 3.10+（本项目在 3.13.9 上开发与验收） | fastapi 0.168 / uvicorn 0.56 均支持 |
| 运行依赖 | `fastapi==0.168.0`、`uvicorn==0.56.0` | 本任务只允许往 `requirements.txt` 追加这两个；实测同时拉入 `starlette==1.10.0`、`opentelemetry-api==1.46.1`、`annotated-doc==0.0.7` |
| 测试依赖 | `httpx==0.28.1` | `fastapi.testclient.TestClient` 的传输层。本任务**不允许**在 `requirements.txt` 里追加 httpx，故记为"测试环境前置"（见 §10.9 的注） |
| 模型产物 | `models/nb_v1.joblib` + `models/nb_v1.model_card.json` | 同 CLI（§2.1）；缺失即拒绝启动 |
| 内存 | 预算 ≤ 4 GB | 服务进程常驻 RSS 实测 **166 MB**（就绪后）、**168 MB**（跑过 200 次 `/predict` 之后） |
| 工作目录 | 任意，但 `--app-dir` 要指向 `src/` | 本文示例均在仓库根目录执行 |

版本钉法的依据：两个包都用 `==` 钉住**本机实测通过**的组合（fastapi 0.168.0 + starlette 1.10.0 +
pydantic 2.12.4 + uvicorn 0.56.0），不用 `>=` 范围。原因是 starlette 1.x 正在换 TestClient 的传输层
（httpx → httpx2，装 httpx 会打一条 `StarletteDeprecationWarning`），范围约束会让不同机器解析到不同
的小版本，而"同一个测试在别人机器上因为 starlette 小版本不同而红"正是这种项目最不想看到的不可复现。


启动（**本文所有实录用的就是这条命令**）：

```bash
python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000
```

```
INFO:     Started server process [11184]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

- `--app-dir src`：让 `api:app` 可导入（`src/` 不是包，没有 `__init__.py`）。等价写法是
  `cd src && python -m uvicorn api:app`。
- **只起单进程**（不要加 `--workers`）：产物在 lifespan 里加载一次，多 worker 就是多份内存，
  而本项目没有并发需求（见 §10.8）。
- 换产物：`CFPB_MODEL_VERSION=nb_v2 python -m uvicorn api:app --app-dir src`（等价于 CLI 的
  `--model-version`），目录用 `CFPB_MODELS_DIR`。环境变量在 import 期读取，**不支持热切换**。

**启动失败不降级**：产物缺失 / 格式号不符 / sklearn 版本错配时，lifespan 抛异常，uvicorn 打印
一行人能读的原因 + traceback，并以**退出码 3** 退出：

```bash
CFPB_MODELS_DIR=D:/nonexistent-models python -m uvicorn api:app --app-dir src --port 8012
```

```
INFO:     Started server process [53916]
INFO:     Waiting for application startup.
ERROR:    启动失败，进程拒绝启动（不降级）：ServiceStartupError: 找不到产物文件 D:\nonexistent-models\nb_v1.joblib；先用 `python src/train_nb.py --version nb_v1` 导出，或检查 models_dir
ERROR:    Traceback (most recent call last):
...
service.ServiceStartupError: 找不到产物文件 D:\nonexistent-models\nb_v1.joblib；先用 `python src/train_nb.py --version nb_v1` 导出，或检查 models_dir

ERROR:    Application startup failed. Exiting.
```

退出码实测 `3`（`echo $?`）。为什么不做"降级成 /health 503"：那等于让一个算不出正确结果的进程
继续对外服务，而 `status` 三档里根本没有"我坏了但还在跑"这一档（同 §4 的退出码 2 语义）。

### 10.3 端点契约

| 方法 | 路径 | 请求体 | 成功响应 | 错误响应 |
| --- | --- | --- | --- | --- |
| `POST` | `/predict` | JSON object，5 个可选字符串字段（`Product` / `Issue` / `Company` / `State` / `Submitted via`） | **200** + 13 键结果（`status` ∈ `ok`/`warning`），见 §5 | **422** + 13 键结果（`status="rejected"`，`errors[]` 说明原因）；**503**（服务未就绪，2 键 body） |
| `GET` | `/health` | — | **200** + 6 键（`status`/`model_version`/`sklearn_version`/`tau`/`checks`/`reasons`） | **503** + 同 6 键，`status="unavailable"`，`reasons[]` 逐项说明 |
| `GET` | `/version` | — | **200** + 9 键（与 `cli.py version --json` 逐键相同） | **503**（服务未就绪） |

三个端点 × 12 个场景的**实际**结果（下表由 `scripts_dev/make_api_figs.py` 对真实运行的服务逐个
发请求、读响应本身生成，数据源 `data/api_contract_matrix.csv`，不是照文档抄的）：

| 端点 | 场景 | 方法 | HTTP | 响应键数 | `status` | `errors[].code` |
| --- | --- | --- | --- | --- | --- | --- |
| `/predict` | ok：5 字段齐全 | POST | 200 | 13 | `ok` | — |
| `/predict` | warning：低置信度 + monetary 披露 | POST | 200 | 13 | `warning` | — |
| `/predict` | rejected：只给 `Product`（缺 4 个字段） | POST | 422 | 13 | `rejected` | `missing_field` ×4 |
| `/predict` | rejected：`State` 形态非法（`"12345"`） | POST | 422 | 13 | `rejected` | `invalid_format` |
| `/predict` | rejected：`State` 是空字符串 | POST | 422 | 13 | `rejected` | `empty_string` |
| `/predict` | rejected：`Product = null` | POST | 422 | 13 | `rejected` | `missing_value` |
| `/predict` | rejected：`Product` 是数字 42 | POST | 422 | 13 | `rejected` | `invalid_body` |
| `/predict` | rejected：未知额外字段 `Bogus` | POST | 422 | 13 | `rejected` | `invalid_body` |
| `/predict` | rejected：body 是数组 | POST | 422 | 13 | `rejected` | `invalid_body` |
| `/predict` | rejected：非法 JSON | POST | 422 | 13 | `rejected` | `invalid_body` |
| `/health` | 就绪 | GET | 200 | 6 | `ok` | — |
| `/version` | 产物自述 | GET | 200 | 9 | （无此字段） | — |

> **T8b 补充（F2）**：上表是 T6 采集的 12 个场景（`data/api_contract_matrix.csv`，未重跑）。
> 第 13 个场景——body 含非法 UTF-8 字节——修复后同样是 **422 + 13 键 + `rejected` +
> `invalid_body`**（`field=null`，`detail` 注明 UTF-8 解码失败且不回显原文），不再是
> 400 + 1 键 `{"detail": "There was an error parsing the body"}`。该场景由
> `tests/test_t8b_fixes.py::test_invalid_utf8_body_is_422_with_service_shape` 守护，不改写上表的来源数据。
>
> **T15 补充（Z4-F2）**：body 嵌套过深（如 3000/10000 层数组或 `Product` 嵌套 3000 层，约
> 6 KB 即可触发）会让 Python `json` 解析抛 `RecursionError`，修复前落入 FastAPI 兜底
> HTTP 400 + 1 键 `{"detail": "There was an error parsing the body"}`。现在由与 T8b F2
> **同一条** `StarletteHTTPException` 处理器路径（判据：状态码 400 且 `__cause__` 是
> `RecursionError`）折成 **422 + 13 键 + `rejected` + `invalid_body`**（`field=null`，
> `detail` 注明嵌套过深/递归深度超限且不回显原文），服务仍存活。回归：
> `tests/test_t15_fixes.py::test_api_deep_nested_body_is_422_with_service_shape`。

读这张表要抓住三件事：

1. **`/predict` 的 12 个场景里 body 恒为 13 键**（10 个 422 里有 10 个是 13 键）。`rejected` 不是
   "另一种响应形状"，而是同一个形状里 `prediction`/`probabilities`/`confidence` 为 `null`——
   客户端可以无条件按 §5 的键名取值，不需要"如果状态码是 422 就换一套解析"。这是本层与
   FastAPI 默认 `{"detail": [...]}` 的分歧点，也是刻意选的（见 §10.4 的 `invalid_body`）。
2. **`ok` 与 `warning` 同为 200**：`warning` 是"给了答案但置信度不足"，不是失败（与 CLI 退出码
   0 一致）。把 `warning` 做成 4xx 会让调用方把"不确定"当成"请求错了"去重试。
3. **`rejected` → 422 而不是 400**：JSON 语法本身没问题，是语义不可处理。400 留给"请求体根本不是
   JSON"这类传输层问题更合适——但本项目把这两类都归到 422 + `errors[].code` 区分（`invalid_body`
   vs `missing_field` 等），理由是：调用方的重试策略对两者都是"别重试，改数据"。

### 10.4 请求体与错误码：两层，一套形状

请求体由 Pydantic 模型 `PredictRequest` 定义：5 个字段**全部可选**（`str | null`）。这一层的
语义细节值得单独写清楚，因为它们决定了"API 与 CLI 的拒绝理由能不能逐字对齐"：

| 请求体 | 服务层收到的 record | 结果 |
| --- | --- | --- |
| `{"Product": "Credit card"}` | `{"Product": "Credit card"}` | 422，`missing_field` ×4（`Issue`/`Company`/`State`/`Submitted via`） |
| `{...5 字段..., "Product": null}` | `{"Product": null, ...}` | 422，`missing_value`（`Product` 不接受缺失） |
| `{...5 字段..., "State": null}` | `{"State": null, ...}` | 200，服务层把 `State` 填 `"Unknown"` 并记入 `imputed_fields` |
| `{...5 字段..., "State": "  "}` | `{"State": "  ", ...}` | 422，`empty_string`（给了空值 ≠ 没给） |
| `{...5 字段..., "Bogus": "x"}` | 不进入服务层 | 422，`invalid_body`（`extra="forbid"`，未知字段明确拒绝） |

"键不存在"与"值是 null"必须分开，靠的是 `model_fields_set`——若用 `model_dump()` 把 5 个键
全填成 `None`，"少给一个字段"就会永远变成"给了空值"，`missing_field` 这条错误码就再也不会出现。

**`invalid_body` 是 Provider 层错误码**，与 CLI 的 `invalid_json` 同性质（"服务层根本收不到这件事"）。
API 侧覆盖六类：非法 JSON、body 不是 object（数组 / 字符串 / 数字）、未知字段、字段类型不是字符串
或 null、**请求体非法 UTF-8**（T8b F2）、**嵌套过深触发解析器 `RecursionError`**（T15，Z4-F2）；
CLI batch 侧自 T8b F3 起也用同一个码拒未知字段、自 T15 起拒嵌套深度 > 100 层（Z4-F1），
使"同一条 record 两通路同码同 field"成立（`tests/test_t8b_fixes.py`、`tests/test_t15_fixes.py` 逐字断言）。
常见的几条 `detail` 原文：

| 触发 | `field` | `detail`（实录） |
| --- | --- | --- |
| `POST --data-binary '{oops'` | `null` | `请求体不是合法 JSON（解析器原话见括号内；不回显原文，可能含敏感内容）：Expecting value` |
| body 是 `[1, 2, 3]` | `null` | `请求体必须是 JSON object（5 个特征组成的 dict），不接受数组 / 字符串 / 数字` |
| `"Product": 42` | `"Product"` | `字段 Product：需要字符串或 null（数字 / 布尔 / 数组 / 嵌套对象都不是合法取值）` |
| `"Bogus": "x"` | `"Bogus"` | `字段 Bogus：不允许的额外字段（本接口只接受 5 个特征，拼错的字段名请对照 docs/interface.md §10.3）` |
| body 含 `0xff`（非法 UTF-8，T8b F2） | `null` | `请求体不是合法 UTF-8（解析 body 时解码失败，原文不回显）：'utf-8' codec can't decode byte 0xff in position 13: invalid start byte`（以 `{"Product": "\xff"}` 为例，position 随 body 变化） |
| body 嵌套 3000 层（数组或 `Product`，T15/Z4-F2） | `null` | `请求体嵌套过深（JSON 解析器递归深度超限，原文不回显）：maximum recursion depth exceeded while decoding a JSON array from a unicode string` |

`field` 一律用**服务层的特征名**（`Submitted via` 带空格，不是 `Submitted_via`），这样正常路径
与服务层拒绝路径的错误对象可以用同一套代码解析。

### 10.5 真实运行实录（curl）

> ⚠ **T7 之后的一处差异（必读）**：以下五条实录采集于 2026-12-13、**τ 仍为 0.5 时**，正文保持原文未改。
> T7 把 τ 标定为 0.55 后，同一命令的响应只在三处不同：`confidence.tau` / 顶层 `tau`（`0.5` → `0.55`）、
> `confidence.note` 与 `warnings` 里那句"τ 为占位常量，待 T7 标定"（现为"τ 由 train 内部 2023 年验证集
> 标定，见 data/tau_calibration.json"），以及 `max_probability ∈ [0.50, 0.55)` 的行会从 `ok` 变 `warning`。
> ①③④⑤ 四条（正常预测 0.614、`/version`、`/health`、非法 JSON）除了 `tau` 的数值 **状态与结构全部不变**；
> ②的拒绝路径与 τ 无关，逐字节不变。键集合、键序、退出码、HTTP 状态码也都不变。
> 需要当前版本的真实 body，看 §3.1 的 CLI 实录（同一条记录、同一个服务层，已按 τ=0.55 重跑）。

以下五条命令与服务输出均为原文（2026-12-13，服务按 §10.2 起在 `127.0.0.1:8000`）。`-i` 打印
响应头，`--noproxy '*'` 是因为本机 shell 里有 `HTTP_PROXY` 环境变量——curl 8.x 默认不走代理访问
localhost，但显式写出来更不容易在别人的机器上踩坑。

**① `POST /predict`，正常输入（`ok` 档，200）**

```bash
curl -s -i --noproxy '*' -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  --data-binary '{"Product": "Credit reporting or other personal consumer reports", "Issue": "Incorrect information on your report", "Company": "EQUIFAX, INC.", "State": "GA", "Submitted via": "Web"}'
```

```
HTTP/1.1 200 OK
date: Sun, 13 Dec 2026 13:48:29 GMT
server: uvicorn
content-length: 679
content-type: application/json

{"status":"ok","model_version":"nb_v1","prediction":"Closed with explanation","probabilities":{"Closed with explanation":0.6137694871217528,"Closed with non-monetary relief":0.38623045983218224,"Closed with monetary relief":5.3046064095064094e-08},"classes":["Closed with explanation","Closed with non-monetary relief","Closed with monetary relief"],"confidence":{"max_probability":0.6137694871217528,"tau":0.5,"tier":"high","note":"最大类别概率 0.614 ≥ τ=0.5"},"unseen_company":false,"unseen_value":{"Product":false,"Issue":false,"Company":false,"State":false,"Submitted via":false},"unseen_fields":[],"imputed_fields":[],"warnings":[],"needs_review":false,"errors":[]}
```

与 `python src/cli.py predict --json`（§3.1）的 body **逐字节同形**：同一个服务层、同一套键序。
注意 `"Closed with monetary relief":5.3046064095064094e-08` —— 极小的概率会以**科学计数法**
出现（JSON 合法），不要用正则从小数点后位数去解析，交给 JSON 库。

**② `POST /predict`，`State` 形态非法（`rejected` 档，422）**

```bash
curl -s -i --noproxy '*' -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  --data-binary '{"Product": "Credit card", "Issue": "Getting a credit card", "Company": "SYNCHRONY FINANCIAL", "State": "12345", "Submitted via": "Web"}'
```

```
HTTP/1.1 422 Unprocessable Content
date: Sun, 13 Dec 2026 13:48:29 GMT
server: uvicorn
content-length: 643
content-type: application/json

{"status":"rejected","model_version":"nb_v1","prediction":null,"probabilities":null,"classes":["Closed with explanation","Closed with non-monetary relief","Closed with monetary relief"],"confidence":null,"unseen_company":false,"unseen_value":{"Product":false,"Issue":false,"Company":false,"State":false,"Submitted via":false},"unseen_fields":[],"imputed_fields":[],"warnings":[],"needs_review":false,"errors":[{"code":"invalid_format","field":"State","detail":"State='12345' 形态非法：要求 ASCII 字母开头，仅含字母/空格/.'-；训练期未出现但形态合法的取值（如 'ZZ'）不会被拒，只会打未见值标记"}]}
```

`detail` 与 CLI 的输出**一字不差**（都来自 `service.py` 的同一处代码）。

**③ `GET /version`（200）**

```bash
curl -s -i --noproxy '*' "http://127.0.0.1:8000/version"
```

```
HTTP/1.1 200 OK
date: Sun, 13 Dec 2026 13:48:29 GMT
server: uvicorn
content-length: 809
content-type: application/json

{"model_version":"nb_v1","bundle_format":"cfpb-nb-bundle/1","bundle_path":"D:\\Project\\2026python\\cfpb-project\\cfpb-complaint-analysis\\models\\nb_v1.joblib","sklearn_version":"1.7.2","card_sklearn_version":"1.7.2","features":["Product","Issue","Company","State","Submitted via"],"classes":["Closed with explanation","Closed with non-monetary relief","Closed with monetary relief"],"tau":0.5,"fingerprint":{"algorithm":"sha256-sorted-complaint-id-v1","description":"域前缀 'cfpb-train-fingerprint/v1\\0' + 行数(8 字节小端 uint64) + 排序后 Complaint ID 按 100 万行分块的 int64 小端 C 序字节流，依次追加进 sha256；排序使指纹与行序无关，缺失 ID 记 -1","n_missing_ids":0,"n_rows":4456111,"sha256":"cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667"}}
```

这 9 个键与 `python src/cli.py version --json` 的输出**完全相等**（`tests/test_api.py::
test_version_matches_cli_version_json` 用断言钉住）。两处各自读模型卡、不重算指纹；不共享代码
是因为本任务不允许改 `cli.py`，"同源"由测试而不是由复用来保证。

**④ `GET /health`（200）**

```bash
curl -s -i --noproxy '*' "http://127.0.0.1:8000/health"
```

```
HTTP/1.1 200 OK
date: Sun, 13 Dec 2026 13:48:29 GMT
server: uvicorn
content-length: 177
content-type: application/json

{"status":"ok","model_version":"nb_v1","sklearn_version":"1.7.2","tau":0.5,"checks":{"service":true,"bundle_present":true,"card_present":true,"sklearn_match":true},"reasons":[]}
```

四项检查：`service`（实例存在）、`bundle_present` / `card_present`（产物文件仍在磁盘上）、
`sklearn_match`（运行环境 sklearn 与模型卡一致）。**口径要说清**：进程内的产物是启动时读进内存的，
所以后两项回答的是"重启 / 复制还能不能起来"，不是"当前进程还能不能预测"。任一不满足 → 503 +
`reasons[]`（`service_not_initialized` / `artifact_missing` / `sklearn_mismatch`）。

**⑤ 非法 JSON（422）**

```bash
curl -s -o /dev/null -w "%{http_code}\n" --noproxy '*' -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" --data-binary '{oops'
```

```
422
```

服务端访问日志（与上面 ①–⑤ 一一对应）：

```
INFO:     127.0.0.1:58668 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:58669 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:58670 - "POST /predict HTTP/1.1" 200 OK
INFO:     127.0.0.1:58671 - "POST /predict HTTP/1.1" 422 Unprocessable Content
INFO:     127.0.0.1:58672 - "GET /version HTTP/1.1" 200 OK
INFO:     127.0.0.1:58673 - "POST /predict HTTP/1.1" 422 Unprocessable Content
```

实录用 `kill -TERM` 结束进程（Windows 上 Git Bash 的 `kill` 走 `TerminateProcess`，**不是**优雅关闭——
所以日志里没有 `Shutting down` 那几行，这是实录的原样）。交互使用时是 Ctrl+C。关闭后 `netstat`
确认 `:8000` 无 `LISTEN`、`tasklist` 里无残留 python 进程。

### 10.6 响应编码：UTF-8 原字符

JSON body 由 Starlette 的 `JSONResponse` 渲染：`json.dumps(..., ensure_ascii=False)` 后
`.encode("utf-8")`。所以：

- **中文以原字符输出**，不是 `\u5b9a\u91cf...` 转义。实录里 `warnings` 那条披露就是直接可读的
  中文（§10.5 ①的 body 里 `warnings` 为空是因为该条判为 `explanation`；判 monetary 时会带出
  §6 那句原文）。`curl ... | grep 定量披露` 能直接命中，字节 diff 也可读。
- **响应头是 `Content-Type: application/json`，不带 `charset`**（实录的 5 行头里可见）。JSON 的
  字符编码由 RFC 8259 规定为 UTF-8，不再用 header 协商；`json.loads` / `response.json()` 都会
  按 UTF-8 解。
- **本层不写第二份编码配置**：`api.py` 不对 `sys.stdout` 做 `reconfigure`，也不改 uvicorn 的
  log config。CLI 的入口 reconfigure（§7.5、决策草稿 T5-①）解决的是"标准流跟着控制台代码页漂移"，
  而 HTTP 的字节由容器自己按 UTF-8 出——同一约定在两个出口上的两种实现，不是两份约定。
- **请求体也是 UTF-8，解码失败有专门的错误形状**（T8b F2）：`POST /predict` 的 body 若含非法
  UTF-8 字节，FastAPI 的兜底 400 + 1 键 `detail` 被本层拦下，折成 422 + 13 键 +
  `invalid_body`（§10.4）；CLI 侧对输入文件的同类问题用退出码 `3` 预检拦下（§3.2 规则 6）。
  超深嵌套触发 `json` 解析器 `RecursionError` 的 400 也在同一条处理器路径折成 422 + 13 键 +
  `invalid_body`（T15，Z4-F2；§10.4）。两条出口都不让"编码坏了/嵌套过深"混进正常的三档结论里。
- **日志/启动失败文本仍走 uvicorn 的 stderr**，编码随控制台（本机 cp936 下中文可正常显示，
  实录见 §10.2 的失败输出）。这一条如实写在限制里：HTTP 层没有替 uvicorn 重定向 stderr 的打算。

### 10.7 OpenAPI 自动文档

| 入口 | 内容 |
| --- | --- |
| `GET /docs` | Swagger UI，可 "Try it out" 直接发请求（指向同源 `/openapi.json`）——实录返回 200 |
| `GET /openapi.json` | OpenAPI 3.1（`openapi: "3.1.0"`，`info.version: "1.0"` = `api.API_VERSION`）——实录返回 200 |
| `docs/openapi.json` | **入 git 的离线快照**（17,834 字节，`ensure_ascii=False`、2 空格缩进、LF） |

导出 / 刷新（改了端点或字段描述后重跑一次；下面这条命令就是把快照生成出来的那条）：

```bash
python -c "import json,sys; sys.path.insert(0,'src'); import api; \
open('docs/openapi.json','w',encoding='utf-8',newline='\n').write( \
json.dumps(api.app.openapi(), ensure_ascii=False, indent=2) + '\n')"
```

`docs/openapi.json` 与 `GET /openapi.json` 是同一份（已核对：`json.loads(快照) == app.openapi()`；
2026-12-19 按上方命令重导一次，同步了 T8b F2 之后新增的两处描述文字）。

> 静态示例的 τ：OpenAPI 的 200 示例 body 与 `/health` 示例里的 `"tau": 0.5` / `note` 里的「τ=0.5」
> 来自 `src/api.py` 的 `PREDICT_OK_EXAMPLE` / `HEALTH_READY_EXAMPLE` 两个**常量**——它们是 T6  era
> 写死的说明性示例，不是运行时读数；`src/` 已冻结，本阶段不改。真实的 `/predict` 与 `/health` 响应
> 一律是 τ=0.55（服务层 `LOW_CONFIDENCE_TAU`）。判断当前阈值请看 `version` / `health` 的**实时返回**
> 或 `data/tau_calibration.json`，不要拿 OpenAPI 示例里的 τ 当现行值。

文档里能看到什么：

- `components.schemas.PredictRequest`：5 个 `anyOf[string, null]` 属性 + `additionalProperties:
  false`（`extra="forbid"` 在 schema 层面的体现），字段描述取自 Pydantic 的 `Field(description=...)`；
- `/predict` 的 200 / 422 / 503 三段：200 有**响应 schema + 一个真实示例 body**；422 有同一份
  schema（`prediction` / `probabilities` / `confidence` 标成 nullable）+ 一句说明；503 说明它是
  2 键 body；
- `/health` 的 200（含示例）与 503。

两个刻意的取舍，写清楚以免被误读成"漏了"：

1. **不给 `/predict` 声明 `response_model`，而是手写一份 JSON Schema 字面量**（`api.RESULT_SCHEMA`）。
   理由：`response_model` 会让 FastAPI **按模型重新序列化**响应（补默认值、丢未知键、改字段名），
   而 13 键形状的事实源在 `service._result()`；声明一个 Pydantic 响应模型就等于在 API 层放第二个
   事实源，且真的会改变字节。手写 schema 只进文档、不进请求/响应路径，行为零影响。
   它与服务层的一致性由 `test_result_schema_matches_service_shape` 守住：**属性集合、属性顺序、
   `required` 列表都必须等于 `svc.predict()` 的键集/键序**，可空性也必须对得上（只有
   `prediction` / `probabilities` / `confidence` 是 nullable）。
2. **422 不给示例 body**：FastAPI 生成 OpenAPI 时会把示例里**值为 `null` 的键整条丢掉**（实测
   `{"b": null}` → 该键消失，只有数组里的 `null` 保留），于是 rejected 的示例会显示成"没有
   `prediction` 键"——正好教错本接口最要紧的一条（13 键恒定）。所以 422 只用 nullable 的 schema +
   一句 description 表达，`test_openapi_rejected_response_has_schema_but_no_example` 钉住这件事。

逐键语义仍以 §5 为准（OpenAPI 里的 description 只是摘要）。

### 10.8 已知限制（如实写）

- **单进程、无并发保证**。端点写成同步 `def`，Starlette 会把它们丢进线程池执行——好处是一次慢
  预测不会卡死 `/health`；代价是同一个 `PredictionService` 实例**可能被并发调用**，而本项目没有为
  并发做过验证（与 §7.2 同一条限制）。要并发请起多进程，每个进程各自加载产物。**不要**加
  `--workers N` 却没算内存：单进程实测 166 MB，N 个 worker 就是 N 份。
- **没有鉴权、没有速率限制**。服务定位是本地工具（`127.0.0.1` + 只读产物 + 单用户），没有身份
  概念、没有配额、没有 TLS。暴露到网络上必须先套网关（认证、限流、TLS、请求体大小上限）。
- **不重载产物**。换 `models/` 里的文件不会生效，必须重启；`CFPB_MODEL_VERSION` /
  `CFPB_MODELS_DIR` 在 import 期读取。
- **`/health` 不是活性探针（liveness）**，是就绪探针（readiness）。它检查"产物还在不在、环境还
  对不对"，不做推理；`service` 为 `false` 只会在 lifespan 没跑时出现（正常启动失败时进程已经
  退出，根本轮不到 `/health` 回答）。
- **503 的 body 是 2 键**（`{"status": "unavailable", "detail": ...}`），不是 13 键。调用方要按
  HTTP 码分支：503 时去读 `detail`，别去读 `status`（它也是 `"unavailable"`，但不是三档之一）。
- **请求体错误与业务拒绝共用 422**，靠 `errors[].code` 区分（`invalid_body` vs 服务层的
  `missing_field` / `invalid_format` / ...）。这意味着"422"本身不足以判断是谁拦下的，必须读 code。
- **未知字段是硬拒绝**，不是忽略。字段名拼错（`"Submitted Via"` vs `"Submitted via"`）会得到
  422 + `invalid_body`，而不是"少了一个字段"的 `missing_field`——这是有意的：静默忽略会把
  "上游字段映射错位"变成"模型少看一列"，而后者在结果里完全看不出来。**CLI batch 自 T8b F3 起
  同样拒绝**（§3.2 规则 5），两条 Provider 现在给出同一个 `code` 与 `field`。
- **请求体非法 UTF-8 不再漏 fastapi 默认 400**（T8b F2）：`POST /predict` 的 body 含非法
  UTF-8 时返回 422 + 13 键 + `invalid_body`，`detail` 只带解码器原话、不回显 body 原文；
  **请求体嵌套过深触发解析器 `RecursionError` 也不再漏 400 + 1 键**（T15，Z4-F2）：同样
  422 + 13 键 + `invalid_body`（`field=null`）；CLI batch 的 >100 层预检记 `invalid_body`、
  `RecursionError` 兜底记 `invalid_json`（§3.2 规则 9）。其他 HTTP 异常（404/405 等）仍走
  FastAPI 默认处理器，形状不变。
- **响应里没有 API/schema 版本号**（只有 `model_version`）：与 §7.4 同一条限制。
- **`/version` 里的 `bundle_path` 是绝对路径**，跨机器不同；比对只看 `model_version` 与
  `fingerprint.sha256`。
- **测试依赖不在 `requirements.txt` 里**：`TestClient` 需要 httpx（本机 0.28.1），而本任务只允许
  追加 fastapi 与 uvicorn。新环境跑 `pytest tests/test_api.py` 前需 `pip install httpx`。
  （另：装了 httpx 后 import 会有一条 `StarletteDeprecationWarning: install httpx2 instead`，
  starlette 1.10 的过渡提示，不影响功能。）

### 10.9 测试与复现

```bash
# 单元 + 契约测试（session 级 TestClient，产物只加载一次）
python -m pytest tests/test_api.py -q        # 27 passed（实测 3.6 s）
python -m pytest tests/test_t15_fixes.py -q  # 12 passed（T15：Z2-F1/Z2-F3/Z4-F1/Z4-F2 回归）
python -m pytest tests/ -q                   # 全量：T6 当时 318 passed（约 37 s）；T8b 后 384 passed（93.99 s）；
                                             # T15 后本机 426 passed（缺 data 的新克隆 422 passed, 4 skipped）

# 证据材料（真起 uvicorn 子进程、真发请求、测完关闭）
python scripts_dev/make_api_figs.py
```

`tests/test_api.py` 的 27 个用例覆盖：ok/warning/rejected 三档的码与 body、`null` 与"缺键"的
区别、空字符串透传、未见取值仍 200、非法 JSON / 非 object / 未知字段 / 类型错 / 非法 UTF-8
五种 `invalid_body`、`/health` 的 200 与两种 503、`/version` 与 CLI 逐键相等、启动失败不降级、`/docs` 与
`/openapi.json` 可用、响应是 UTF-8 原字符、以及"API 里没有第二套业务规则"的架构断言。

**报告素材**（数字全部来自真实运行，脚本可复现）：

| 素材 | 文件 | 数据源 / 生成命令 |
| --- | --- | --- |
| 表：三端点 × 12 场景 × HTTP 码 × 响应结构 | 本节 §10.3 第二张表 | `data/api_contract_matrix.csv` ← `scripts_dev/make_api_figs.py` |
| 表：直连 vs HTTP 各场景耗时 | `data/api_latency.csv` | 同上（每场景 n=200，预热 20） |
| 图：请求-响应分层 + 薄封装成本 | `figures/fig15_api_call_path.png` | 同上 |

**读表**：12 个场景里 `POST /predict` 占 10 个，其中 8 个是 422——不是因为接口脆，而是因为这 8 个
是**刻意构造的坏输入**（缺字段、地址是邮编、空串、null、类型错、未知字段、非 object、非法 JSON）。
body 恒为 13 键这一列才是关键：客户端只需一套解析代码。`ok` 与 `warning` 同为 200，说明本接口把
"不确定"与"不可用"分在两个维度上（`status` 与 HTTP 码），而不是塞进 4xx。

**读图 15**（本机实测，uvicorn 启动 3.89 s）：直连 `service.predict` 中位 **13.7 ms**，HTTP 端到端
（`POST /predict` ok）中位 **15.4 ms**，差 **1.7 ms**（约占端到端耗时的 11%）——薄封装的开销就是
ASGI 分发 + 请求体解析 + JSON 序列化 + 回环，量级上确实"几乎免费"。另一个值得写进报告的数字是
**拒绝路径只要 1.2 ms**：校验在编码与 NB 前向计算之前就返回了，所以"挡掉一条坏输入"比"算一条
预测"便宜一个数量级。启动 3.89 s 也解释了为什么这个接口适合常驻、不适合"每次请求起一个进程"
（同 §8.2 的 CLI 固定开销问题，HTTP 用常驻进程把它摊掉了）。
