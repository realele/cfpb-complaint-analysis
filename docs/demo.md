# 阶段四 T12：三个端到端演示场景（真实运行实录）

> 本文的每个数字、每段终端输出都来自 `demo/run_all.py` 对**真实系统**的一次运行：CLI 用真实子进程
> `python src/cli.py ...`，API 用真实 `uvicorn api:app` 服务 + 真实 `curl` HTTP 请求。绝非回放旧结果。
> 全部日志原样保存在 `demo/logs/*.txt`（命令 + 退出码 + 完整 stdout/stderr），结构化结果在
> `demo/results.json`（其 `meta.generated_at` 记录最近一次运行时间；重跑会刷新该时间，但所有结论数值
> 稳定不变）。解释器 `C:\Users\ASUS\anaconda3\python.exe`。

---

## 0. 场景与通路总览

| 场景 | 关注的设计承诺 | 通路 | 输入文件 | 预期行为 | 实际行为 |
|---|---|---|---|---|---|
| **S1 正常成功** | 高置信预测 + 三分类概率 + 置信度说明 | CLI `predict` | `demo/inputs/s1_normal.json` | `status=ok`，`tier=high`，退出码 0 | `status=ok`，`max_p=0.9978`，退出码 0 ✅ |
| **S2 困难但有效** | 未见取值披露 + 低置信降档 + 人工复核 | API `POST /predict` | `demo/inputs/s2_warning_unseen.json` | `status=warning`，`unseen_company=true`，HTTP 200 | 全部命中 ✅ |
| **S3a 畸形拒绝** | 字段校验/州格式校验 + 跨通路一致 | CLI `predict` + API `POST` | `demo/inputs/s3a_malformed.json` | `rejected`，CLI 退出码 1 / API 422 | 两通路均 `rejected`，错误码一致 ✅ |
| **S3b 坏编码+恢复** | 输入编码预检（T8b F1）+ 已有输出不被截断 + 修正后重跑 | CLI `batch` | `demo/inputs/s3b_bad_encoding.jsonl` → `s3b_recovery.jsonl` | 坏输入退出码 3、输出字节不变；修正后退出码 0 | 全部命中 ✅ |

**一键断言**：`demo/run_all.py` 共 25 项断言，`25/25 PASS`（见 `demo/logs/run_all_console.txt`）。
**全量回归**：`pytest tests/ -q` → `414 passed, 1 warning in 97.18s`（见 `demo/logs/pytest_full.txt`）。

---

## 1. 场景一：正常成功（CLI）

**输入**（`demo/inputs/s1_normal.json`，取自 `train.parquet` 的真实行）：

```json
{"Product": "Debt collection", "Issue": "False statements or representation",
 "Company": "Protas, Spivok & Collins. LLC", "State": "MD", "Submitted via": "Phone"}
```

**命令与实录**（`demo/logs/s1_cli_predict_human.txt`）：

```
$ C:\Users\ASUS\anaconda3\python.exe src/cli.py predict --product "Debt collection" \
    --issue "False statements or representation" --company "Protas, Spivok & Collins. LLC" \
    --state MD --via Phone
# exit_code=0
状态：ok
预测类别：Closed with explanation
概率（按 classes 顺序，列和 = 1）：
    Closed with explanation             0.9978
    Closed with non-monetary relief     0.0017
    Closed with monetary relief         0.0005
置信度：最大类别概率 0.998 ≥ τ=0.55（tier=high）
未见取值：无
服务填充：无
需人工复核：否
警告：无
模型版本：nb_v1
```

**预期 vs 实际**：预期 `status=ok` / 高置信 / 退出码 0；实际 `ok`、`max_p=0.9978`、`tier=high`、退出码 0、
无警告、无需人工复核——全部符合。

**解读**：这条真实投诉的三类概率高度集中在 `Closed with explanation`（0.9978），最大概率远高于
τ=0.55，系统给出确定答案且不打任何警告。它展示了系统「**对训练分布内的典型输入给出稳定、可解释的
高置信预测**」这一承诺：概率表公开全部三类而非只给标签，置信度说明把判定依据（哪个数、跟谁比）写清楚，
调用方无需猜测模型为何这样判。

---

## 2. 场景二：困难但有效处理（API）

**输入**（`demo/inputs/s2_warning_unseen.json`）：公司名 `CFPB DEMO UNSEEN COMPANY LLC` 是训练期从未
出现的取值（编码器 6,767 个公司类别中无此值），`State=CA` 是合法且有见过的州——刻意构造「未见公司 +
合法州」来单测披露行为。

**命令与实录**（`demo/logs/s2_api_predict.txt`，真实 uvicorn 服务 + curl）：

```
$ curl -sS -X POST http://127.0.0.1:<port>/predict -H "Content-Type: application/json" \
    --data-binary @demo/inputs/s2_warning_unseen.json -w "\n__HTTP_CODE__%{http_code}"
# http_code=200
{"status":"warning","prediction":"Closed with explanation",
 "probabilities":{"Closed with explanation":0.512041,"Closed with non-monetary relief":0.487940,
                  "Closed with monetary relief":0.000019},
 "confidence":{"max_probability":0.512041,"tau":0.55,"tier":"low",
               "note":"最大类别概率 0.512 < τ=0.55（τ 由 train 内部 2023 年验证集标定，见 data/tau_calibration.json）：置信度不足，建议人工复核"},
 "unseen_company":true,"unseen_fields":["Company"],"needs_review":true,
 "warnings":["字段取值训练期未出现：Company（对应 one-hot 全 0 行，这几列不参与本行判断）",
             "最大类别概率 0.512 < τ=0.55（…）：置信度不足，建议人工复核"]}
```

**预期 vs 实际**：预期 `status=warning`、`unseen_company=true`、`needs_review=true`、HTTP 200；实际全部命中。
两条警告（未见值披露 + 低置信复核建议）都在，`tier=low`。

**解读**：这条输入同时触发了系统的两道「诚实机制」——未见公司名被明确标记为 `unseen_company=true` 并
披露「该列 one-hot 全 0、不参与判断」，最大概率 0.512 低于 τ=0.55 使状态从 `ok` **降档**为 `warning` 并
置 `needs_review=true`。重点不在预测本身（仍是解释结案），而在系统**主动暴露不确定性、不伪装成高置信**：
HTTP 仍是 200（给出了答案），但把人工复核建议随结果一起交付，正是「困难输入仍有效处理且透明披露」的承诺兑现。

---

## 3. 场景三：失败 / 弃权 / 恢复（两个子场景）

### 3a. 畸形输入被拒绝（CLI 退出码 1 + API 422）

**输入**（`demo/inputs/s3a_malformed.json`）：`State="@@@ILLEGAL"`（形态非法：以 `@` 开头）+ 缺少
`Submitted via` 字段——一条输入同时制造两类错误。

| 通路 | 命令/请求 | 预期 | 实际 | 结论 |
|---|---|---|---|---|
| CLI | `python src/cli.py predict --state @@@ILLEGAL ...`（省略 `--via`） | 退出码 1，`rejected`，错误码 `invalid_format`+`missing_field` | 退出码 1，`rejected`，错误码逐字一致（见 `demo/logs/s3a_cli_predict.txt`） | ✅ |
| API | `curl -X POST .../predict --data-binary @s3a_malformed.json` | HTTP 422，`rejected`，13 键结构，同错误码 | HTTP 422，`rejected`，错误码同 CLI（见 `demo/logs/s3a_api_predict.txt`） | ✅ |

**解读**：同一条畸形输入在 CLI 与 API 两条通路得到**逐字相同的错误码**（`invalid_format` 于 State、
`missing_field` 于 Submitted via），证明校验逻辑集中在服务层 `PredictionService.validate`、两条通路只是
薄壳。CLI 用退出码 1 表达「有拒绝」、API 用 422 表达「语义不可处理」，语义映射不同但结论一致——展示了
「**统一校验契约 + 通路各自的退出码/HTTP 语义**」的设计承诺。注意提示明确区分「形态非法被拒」与「训练期
未见但形态合法（如 ZZ）只打标记不拒」，避免把合法新值误当错误。

### 3b. batch 遇非法编码文件退出码 3，且已有输出不被截断（T8b F1 直接演示）

**坏输入**（`demo/inputs/s3b_bad_encoding.jsonl`）：由 `run_all.py` 用 GBK 字节真实生成（140 B），
含中文公司名 `中国银行`，其 GBK 字节 `0xd6...` 不是合法 UTF-8。

**恢复输入**（`demo/inputs/s3b_recovery.jsonl`）：同样三条记录改写为合法 UTF-8 JSONL。

```
# 坏编码实录（demo/logs/s3b_batch_bad_encoding.txt）
$ python src/cli.py batch --input demo/inputs/s3b_bad_encoding.jsonl --output demo/outputs/s3b_batch_output.jsonl
# exit_code=3
[输入错误] 输入文件编码非法（第 1 行不是合法 UTF-8：'utf-8' codec can't decode byte 0xd6 in position 90:
invalid continuation byte）：整批未处理，--output 未被打开或截断

# 修正后重跑实录（demo/logs/s3b_batch_recovered.txt）
$ python src/cli.py batch --input demo/inputs/s3b_recovery.jsonl --output demo/outputs/s3b_batch_recovered.jsonl
# exit_code=0
批处理汇总：总行数=3 ok=3 warning=0 rejected=0
```

**预期 vs 实际**：预期坏输入退出码 3 且输出文件字节不变；实际退出码 3，`demo/outputs/s3b_batch_output.jsonl`
的校验哨兵行（`# SENTINEL: this line must survive...`）在坏输入运行前后**字节完全一致**。修正输入后
退出码 0，输出 3 行全 `ok`、行数与输入一致。

**解读**：这是 T8b F1 修复的直接演示——编码预检发生在 `open("w")` **之前**，所以坏输入下 `--output` 连打开
都不会打开，已有结果绝不被截断（退出码 3 与「存在 rejected」的退出码 1 彻底分开，调用方可据此分流告警）。
恢复路径清晰：修正输入编码后原命令重跑即成功。它展示了「**输入级错误绝不破坏已有产出、错误可定位到物理行、
修正即可恢复**」的运维承诺。

---

## 4. 报告素材：图 24 与场景对照表

**图 24**（`figures/fig24_scenarios.png`，由 `scripts_dev/make_demo_figs.py` 读取 `demo/results.json` 生成）：
左栏是场景 1 与场景 2 的三类概率条形对照，红色虚线标出 τ=0.55；右栏是五个演示分支的「场景 × 通路 ×
预期 × 实际 × 结论」矩阵。

- **它说明什么**：场景 1 的概率几乎全压在 `explanation`（0.998）而场景 2 的最大概率只有 0.512、刚好落到
  τ 之下——「降档」不是主观判断，而是 `max_p < τ` 这一条可复核的线。右栏显示五个分支结果全部 PASS，
  其中拒绝与输入错误分支各有明确退出码/HTTP 码，说明系统的三条承诺（高置信确定、困难透明、失败可恢复）
  在同一份真实运行里同时成立。

**表：场景 × 通路 × 预期 × 实际 × 结论**（数字来自 `demo/results.json`，表注见下）

| 场景 | 通路 | 预期 | 实际 | 结论 |
|---|---|---|---|---|
| S1 正常成功 | CLI | `ok` / exit 0 | `ok` / exit 0，`max_p=0.9978`，tier=high | 成功 |
| S2 困难有效 | API | `warning` / 200 / unseen=true | `warning` / 200 / unseen=true，needs_review=true | 成功（降档+披露） |
| S3a 畸形 | CLI | `rejected` / exit 1 | `rejected` / exit 1，invalid_format+missing_field | 成功（正确拒绝） |
| S3a 畸形 | API | `rejected` / 422 | `rejected` / 422，错误码同 CLI | 成功（跨通路一致） |
| S3b 坏编码 | CLI batch | exit 3 / 输出字节不变 | exit 3 / 输出字节不变（哨兵保留） | 成功（未截断） |
| S3b 恢复 | CLI batch | exit 0 / 无 rejected | exit 0 / ok=3, warning=0, rejected=0 | 成功（恢复） |

> 表注：全部数字来自 `demo/results.json`（`meta.generated_at` 为最近一次运行时间），由命令
> `C:\Users\ASUS\anaconda3\python.exe demo/run_all.py` 真实运行产生；原始终端输出见
> `demo/logs/*.txt`，图 24 见 `figures/fig24_scenarios.png`。断言 `25/25 PASS`。

---

## 5. 如何重跑三个演示

一键重跑全部场景 + 断言 + 出图：

```bash
cd /d/project/2026python/cfpb-project/cfpb-complaint-analysis
C:/Users/ASUS/anaconda3/python.exe demo/run_all.py
```

只重出图（不重跑场景）：

```bash
C:/Users/ASUS/anaconda3/python.exe scripts_dev/make_demo_figs.py
```

全量回归（确认系统仍冻结、414 测试全绿）：

```bash
C:/Users/ASUS/anaconda3/python.exe -m pytest tests/ -q
```

`run_all.py` 会自动选择空闲端口启动 uvicorn、就绪检查后发请求、结束时终止服务，并把每次运行的
命令与完整输出覆盖写入 `demo/logs/*.txt`。任何一项断言失败即以非 0 退出——可直接作为冒烟测试挂到 CI。
坏编码输入 `s3b_bad_encoding.jsonl` 每次由脚本用 GBK 字节重新生成，保证「非法编码」是可复现构造而非手写残留。

---

## 6. 收尾证据

**pytest 全量实录**（`demo/logs/pytest_full.txt` 末尾）：

```
414 passed, 1 warning in 97.18s (0:01:37)
```

**run_all 实录**（`demo/logs/run_all_console.txt`）：`25/25 PASS`，五个分支全部符合预期。

**git status -s**（本任务新增/修改项，未提交 git）：

```
?? demo/
?? docs/demo.md
?? figures/fig24_scenarios.png
?? scripts_dev/make_demo_figs.py
 M docs/decision_log.md
```

（`models/nb_v1.*`、`src/`、`tests/`、`data/test.parquet` 均未改动/未读取。）

---

## 7. 未明示实现选择（本次演练自行决定并披露）

1. **通路分布**：S1 正常成功用 CLI（最直观展示人类可读概率表），S2 困难有效用 API（展示 HTTP 200+
   warning 的优雅降档），S3a 特意双通路都做（证明校验契约一致），S3b 用 CLI batch（编码预检是 CLI 的
   T8b F1 修复）。作业只要求「CLI 与 API 至少各一次」。
2. **S1 输入**取自 `train.parquet` 第 1 行的真实 5 特征（Debt collection / Protas 律所 / MD / Phone），
   不是合成高置信样本；`max_p=0.9978` 是真实预测值。
3. **S2 未见公司名** `CFPB DEMO UNSEEN COMPANY LLC` 为脚本构造的合法形态字符串（确认不在 6,767 个训练
   公司类别中），州用 `CA`（合法且见过），以隔离「未见公司」单一因素；`State=ZZ` 这类「未见但合法」的
   标记行为在本任务中未单独演示（S3a 用的是形态非法 `@@@ILLEGAL`）。
4. **API 端口**用 `socket.bind(0)` 动态分配空闲端口，避免固定端口冲突；每次运行的实际端口记录在
   `demo/logs/api_server.log` 与 `s2_api_predict.txt`，不写死在文档里。
5. **curl 的 `-w` 尾码**用 `__HTTP_CODE__%{http_code}` 标记，脚本从响应中解析 HTTP 码；curl 输出原样
   存入日志（含换行），保证「完整终端输出」不被脚本改写。
6. **坏编码字集**选 GBK（中文公司名 `中国银行`），因为 GBK 字节 `0xd6` 在 UTF-8 下必然非法且常见于
   遗留系统导出，比随机字节更贴近真实场景；文件每次由脚本 `write_bytes` 生成，不手工保留。
7. **哨兵输出**用一个注释行 + 一行 JSON 作为「已有内容」，验证方式是坏输入运行前后 `read_bytes()`
   完全一致——比只比行数更严格（能抓到任何截断/重写）。
8. **断言粒度**为 25 项细粒度检查（退出码、status、tier、字段、错误码、输出字节、行数等），全部通过
   才算演示成功；`demo/results.json` 保留逐项预期/实际，便于报告引用与回归对比。
