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
置信度：最大类别概率 0.614 ≥ τ=0.5（tier=high）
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
{"status": "warning", "model_version": "nb_v1", "prediction": "Closed with monetary relief", "probabilities": {"Closed with explanation": 0.40820016711941365, "Closed with non-monetary relief": 0.1494952030958717, "Closed with monetary relief": 0.44230462978471524}, "classes": ["Closed with explanation", "Closed with non-monetary relief", "Closed with monetary relief"], "confidence": {"max_probability": 0.44230462978471524, "tau": 0.5, "tier": "low", "note": "最大类别概率 0.442 < τ=0.5（τ 为占位常量，待 T7 标定）：置信度不足，建议人工复核"}, "unseen_company": false, "unseen_value": {"Product": false, "Issue": false, "Company": false, "State": false, "Submitted via": false}, "unseen_fields": [], "imputed_fields": [], "warnings": ["最大类别概率 0.442 < τ=0.5（τ 为占位常量，待 T7 标定）：置信度不足，建议人工复核", "定量披露：monetary relief 类历史 precision≈0.18（阶段三测试集，recall≈0.82），即该类预测中约八成是误报——请把本结果当作「需要人工核实是否已获赔」的线索，不得直接作为赔付结论。"], "needs_review": true, "errors": []}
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
   的结果，其余行照常处理。
3. **被拒绝的行不中断**：`rejected` 只是这一行的结论，不是批处理的失败。
4. **纯空白行被跳过**（不计入总行数）：JSONL 常见的尾随空行不该把退出码从 `0` 顶成 `1`。
   行号仍按物理行计，报错里的"第 N 行"与编辑器一致。
5. **汇总写 stderr**：`批处理汇总：总行数=X ok=Y warning=Z rejected=W`，stdout 不输出任何东西
   （便于 `... 2>/dev/null` 静默跑批）。
6. **流式处理**：逐行读、逐行写，内存占用与文件行数无关。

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
{"model_version": "nb_v1", "bundle_format": "cfpb-nb-bundle/1", "bundle_path": "D:\\Project\\2026python\\cfpb-project\\cfpb-complaint-analysis\\models\\nb_v1.joblib", "sklearn_version": "1.7.2", "card_sklearn_version": "1.7.2", "features": ["Product", "Issue", "Company", "State", "Submitted via"], "classes": ["Closed with explanation", "Closed with non-monetary relief", "Closed with monetary relief"], "tau": 0.5, "fingerprint": {"algorithm": "sha256-sorted-complaint-id-v1", "description": "域前缀 'cfpb-train-fingerprint/v1\\0' + 行数(8 字节小端 uint64) + 排序后 Complaint ID 按 100 万行分块的 int64 小端 C 序字节流，依次追加进 sha256；排序使指纹与行序无关，缺失 ID 记 -1", "n_missing_ids": 0, "n_rows": 4456111, "sha256": "cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667"}}
```

---

## 4. 退出码

| 码 | 含义 | 典型触发 | 调用方该怎么做 |
| --- | --- | --- | --- |
| `0` | 全部成功 | `ok`（含 `warning` 档） | 正常消费结果 |
| `1` | 至少一条 `rejected` | 缺字段、空串、类型错、State 形态非法、坏 JSON 行 | 读 `errors` 修数据，**不要盲目重试** |
| `2` | 服务启动失败 | sklearn 版本与模型卡不符、产物缺失/格式号不符/特征顺序不符 | 修环境或重新导出产物，重试无用 |
| `3` | 输入文件或参数错误 | 路径不存在、`--input` 与 `--output` 同路径、`--max-rows` 非正数、参数写错 | 修命令 |

两条容易踩的细节：

- **`warning` 不是失败**：低置信度仍然给出了答案（退出码 `0`），要区分"不可用"与"不确定"请看 `status` 字段。
- **`3` 优先于 `2`**：路径检查在服务启动之前。命令敲错时不必先花两秒加载产物才发现路径写错；
  两者同时出错时报 `3`。`argparse` 默认的参数错误退出码是 `2`，与"启动失败"撞车，CLI 已覆盖为 `3`。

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
| 6 | `confidence` | object \| null | `{max_probability, tau, tier, note}`；`rejected` 时为 `null` | `max_probability` 为最大类概率，`tau` 为弃权阈值（当前 `0.5`，占位值），`tier` ∈ `"high"`/`"low"`，`note` 是给人看的一句话 |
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
| `invalid_json` | `null` | **只可能由 CLI 产生**：这一行不是合法 JSON。`detail` 含行号与列位置，不回显原文 |

---

## 6. 警告文案原文

以下三条由 `src/service.py` 定义为常量，接口逐字返回（`tests/test_service.py` 逐字比对）。
引用请整句引用，不要改写——尤其是 monetary 那条，去掉"误报"二字就变成了危险的赔付结论。

**低置信度**（`status` 会变成 `warning`）：

```
最大类别概率 {p:.3f} < τ={tau:g}（τ 为占位常量，待 T7 标定）：置信度不足，建议人工复核
```

实跑得到的那一条：

```
最大类别概率 0.442 < τ=0.5（τ 为占位常量，待 T7 标定）：置信度不足，建议人工复核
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
- **没有重试**：任何一行失败都不会被重试；容错就是"标记并继续"。
- **`--input` 与 `--output` 不允许同路径**（边读边写会毁掉输入），这条在动手前拦下，退出码 `3`。

### 7.4 语义边界

- **τ = 0.5 是占位常量，不是业务阈值**。它导致 `warning` 档在真实数据上极其罕见：本次 2,000 行
  真实抽样里只有 1 行（0.05%）的最大类概率 < 0.5，与阶段三记录的训练集 5 万行抽样 0.086% 量级一致
  （见 §8.2 的 `fig13`）。看到 `status="ok"` 不代表"可信"，它只表示"最大类概率过半"。
  标定属于 T7。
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
低置信度——所以报告里不能把 `warning` 档当成弃权机制的成效来写，那要等 T7 标定。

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
