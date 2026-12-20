# Z3 数字核对

- 验证时间：2026-12-20（GMT+8）
- 仓库：`D:\project\2026python\cfpb-project\cfpb-complaint-analysis`（`git log -1` = `bcf6440 phase4: T13 docs finalization`）
- 解释器：`C:/Users/ASUS/anaconda3/python.exe`（Python 3.13.9，scikit-learn 1.7.2）
- 范围与纪律：**只读核对**，未修改 `src/`、`tests/`、`models/`、`data/`、`docs/` 任何既有文件；未读取
  `data/test.parquet`；临时脚本与输出只写到仓库外
  `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\`（`z3_facts.py` → `z3_facts.json`、`z3_facts_stdout.txt`）。
- 方法：
  1. `data/train.parquet` 只读 `Complaint ID` 列，按模型卡 `Training.fingerprint.description` 的算法重算
     （域前缀 `cfpb-train-fingerprint/v1\0` + 行数 8 字节小端 uint64 + 排序后 ID 按 1,000,000 行分块
     的 int64 小端字节流，逐块喂 sha256），再与 `models/nb_v1.model_card.json` 逐字段比对；
  2. 环境版本用 `import sklearn, joblib, ...` 实读模块 `__version__`；
  3. 图片（图 13/14/15）**不读像素**，按“图内文字 = `scripts_dev/make_cli_figs.py` /
     `make_api_figs.py` 对源 CSV/JSONL 的 f-string 取值规则”重算，再对照 `docs/interface.md`
     里对图的转录与解读；每一条都给出源数据重算值；
  4. `data/system_eval.json` 的存储值按文档生成脚本同样的 `:.2%` / `:.4f` 口径格式化后，与
     `docs/system_eval.md` 的表 1–8 逐格比对。

> 记号：下文“一致”= 声明值与复核值在声明精度内相等；“不一致”= 超出声明精度；“不适用/无法复核”= 文档声明
> 在源数据里没有对应字段或不属于数字事实。

---

## 0. 结论摘要

| 核对块 | 条目数 | 一致 | 不一致 | 无法复核 / 不适用 / 近似 |
| --- | ---: | ---: | ---: | ---: |
| 模型卡行数/指纹 vs `train.parquet` 实测 | 5 | 5 | 0 | 0 |
| 模型卡/文档环境版本 vs 环境实测 | 9 | 9 | 0 | 0 |
| 图 13（CLI 三档配比）vs 源 CSV/JSONL | 12 | 12 | 0 | 0 |
| 图 14（CLI 批量计时）vs `cli_batch_evidence.csv` | 10 | 8 | 1（Z3-F1） | 1（Z3-F5 近似） |
| 图 15（API 延迟）vs `api_latency.csv` / §10 | 12 | 11 | 0 | 1（Z3-F3，启动耗时无源字段） |
| τ=0.55 三处一致性 + 运行值 | 12 | 9 | 2（Z3-F2，示例快照） | 1（不适用：模型卡无 τ 字段） |
| `system_eval.json` vs `system_eval.md` 表 1–8 | 68 | 68 | 0 | 0 |
| 测试计数 414 vs 实测 | 4 | 2 | 1（耗时，已记 Z1-F1） | 1（`interface.md` §10.9 历史计数，不适用） |

**没有发现运行结果、模型产物或系统级评估 JSON 与文档之间的数值矛盾。** 不一致集中在文档的叙述/示例层：
`interface.md` “三次重复之间的差异 < 1%”（实测最大 2.79%）与 `src/api.py` / `docs/openapi.json` 里仍写
`tau: 0.5` 的示例快照（运行值已是 0.55）。另有两处说明性观察（图 15 启动耗时无 CSV 字段、产物大小 132 KB
与实测 133,951 B 的取整差）。

> 上一轮口传的“`system_eval.md` error rate 35.61% vs JSON 35.62%”经本次实测**不成立**：JSON 存储值为
> `0.35614999999999997`（`1 - 0.64385` 的浮点结果），按文档生成口径 `f"{x:.2%}"` 得 `35.61%`，
> 与文档一致（`0.35615` 字面量才会格式化成 `35.62%`）。此处按实测结果记为一致。

---

## 1. 模型卡行数 / 指纹 vs `data/train.parquet` 实测

复算命令（只读）：

```bash
C:/Users/ASUS/anaconda3/python.exe C:/Users/ASUS/AppData/Local/Temp/cfpb_z4/z3_facts.py
```

`train.parquet` 实测：逐 row-group 读 `Complaint ID`，合计 **4,456,111** 行，缺失 ID **0**，指纹
`cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667`。

| 核对项 | 声明值（出处） | 复核值（实测） | 一致否 |
| --- | --- | --- | --- |
| 训练行数（`training.rows`） | 4,456,111（`models/nb_v1.model_card.json` → `training.rows`） | 4,456,111（`train.parquet` 逐块计数） | 一致 |
| 指纹内行数（`training.fingerprint.n_rows`） | 4,456,111（同卡；`docs/interface.md` §3.3 版本输出同） | 4,456,111 | 一致 |
| 缺失 ID 数（`n_missing_ids`） | 0（同卡） | 0（`Complaint ID` 空值计数） | 一致 |
| 指纹 sha256 | `cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667`（同卡；`docs/interface.md` 第 277 行 / §10.5 ③） | `cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667`（按卡描述算法重算） | 一致 |
| 指纹算法名 | `sha256-sorted-complaint-id-v1`（同卡） | 重算实现与描述逐句对应（域前缀、uint64 行数、排序、1,000,000 行块、int64 小端） | 一致 |

附记（非声明值，仅供交叉引用）：`data/train.parquet` 整文件 sha256 =
`757ab54e010bbfb55a4921c94f8265910603e10f9236e9237d193415566f860b`，文件大小/修改时间未改动。
模型卡 `class_counts` 3,241,587 / 1,067,875 / 146,649 之和 = 4,456,111，自洽；`encoder.n_features` 7,030
= 15+178+6,767+64+6，自洽（本次未重新按标签分组计数，不属于本核对项）。

---

## 2. 环境版本：模型卡 / 文档 vs 环境实测

| 核对项 | 声明值（出处） | 复核值（实测） | 一致否 |
| --- | --- | --- | --- |
| scikit-learn | 1.7.2（卡片 `environment.scikit_learn`；`docs/interface.md` 第 256 行“sklearn 版本：1.7.2（模型卡记录 1.7.2，已校验一致）”、第 592 行） | `sklearn.__version__` = `1.7.2` | 一致 |
| Python | 3.13.9（卡片 `environment.python`；interface.md 第 38 行“Python 3.10+（本项目在 3.13.9 上开发与验收）”） | `sys.version.split()[0]` = `3.13.9` | 一致 |
| numpy | 2.3.5（卡片） | `numpy.__version__` = `2.3.5` | 一致 |
| pandas | 2.3.3（卡片） | `pandas.__version__` = `2.3.3` | 一致 |
| joblib | 1.5.2（卡片） | `joblib.__version__` = `1.5.2` | 一致 |
| CPython 实现 | CPython（卡片 `python_implementation`） | `sys.implementation.name` = `cpython` | 一致 |
| fastapi | 0.168.0（interface.md 第 592 / 627 行） | `fastapi.__version__` = `0.168.0` | 一致 |
| uvicorn | 0.56.0（interface.md 第 592 / 627 行） | `uvicorn.__version__` = `0.56.0` | 一致 |
| pydantic（补充） | 2.12.4（interface.md 第 634 行） | `pydantic.__version__` = `2.12.4` | 一致 |

附：`/health` 与卡片 `scikit_match` 的对应关系已在 Z1 实测（`/health` 返回 `sklearn_version=1.7.2`、
`sklearn_match=true`、`reasons=[]`），与卡片一致。

---

## 3. 图 13（CLI 三档配比）数字 vs 源 CSV / 源 JSONL

声明出处：`docs/interface.md` §8.2（第 524–556 行），对应图 `figures/fig13_cli_status_mix.png`，生成脚本
`scripts_dev/make_cli_figs.py`（图内文字按 `:.1%` / `:.2%` 取整），源数据
`data/cli_status_distribution.csv` 与 `data/cli_bench/out_2000_3.jsonl`（2,000 行，T5 时 τ=0.5）。

**源 CSV 实录**（`data/cli_status_distribution.csv` 全部 3 行）：

```
status,count,share
ok,1999,0.9995
warning,1,0.0005
rejected,0,0.0
```

**源 JSONL 复算**（2,000 行逐行 `json.loads`）：`status` 计数 ok 1,999 / warning 1 / rejected 0；
`unseen_fields` 或 `unseen_company` 非空的行 0；`needs_review=true` 109；`prediction="Closed with monetary relief"`
109（且 109/109 `needs_review=true`）；`max(probabilities) < 0.5` 1 行（最小值 0.44230463）；
`max(probabilities) < 0.55` 298 行；每条记录的 `confidence.tau` 均为 `0.5`。

| 核对项 | 声明值（出处） | 复核值（源数据重算） | 一致否 |
| --- | --- | --- | --- |
| 总行数 | 2,000 行（图标题 / §8.2 第 537 行） | JSONL 2,000 行；CSV count 合计 2,000 | 一致 |
| `ok` | 1,999 行（99.95%）（§8.2 第 537 行） | CSV 1,999 / 0.9995 → 1,999（99.95%） | 一致 |
| `warning` | 1 行（0.05%）（同上） | CSV 1 / 0.0005 → 1（0.05%） | 一致 |
| `rejected` | 0 行（同上） | CSV 0 / 0.0 → 0 | 一致 |
| 未见取值 | 0 行（图 13 左图注“未见取值 {unseen_any} 行”） | JSONL 复算 0 行 | 一致 |
| 建议复核 `needs_review` | 109 行（图 13 左图注“建议复核 {review} 行”；§8.2 “108 条来自 monetary 强制披露”） | JSONL 复算 109；其中 monetary 109、低置信度 1（与 monetary 重叠 1 行）→ 纯 monetary 披露 108 行 | 一致 |
| 判为 monetary | 109 行（5.45%）且全部 `needs_review=true`（§8.2 第 538 行） | JSONL 109/2000=5.45%；109/109 `needs_review=true` | 一致 |
| 最大类概率 < τ（τ=0.5） | 1 行（0.05%）（§8.2 第 538 行；图 13 右图注“τ=0.5（占位） 低于 τ：1 行（0.05%）”） | JSONL 复算 1 行 / 0.05%，`min max_p`=0.44230463 | 一致 |
| 记录内 τ 取值 | 图注“τ=0.5（占位）”（§8.2 第 544–546 行明示为 T5 τ=0.5 时代记录） | JSONL 全部记录 `confidence.tau = 0.5` | 一致 |
| τ=0.55 重算：`ok` / `warning` / `rejected` | 1,702（85.10%）/ 298（14.90%）/ 0（§8.2 第 547–552 行表） | 用同一 JSONL 的概率按 `max_p<0.55` 重算：1,702 / 298 / 0 | 一致 |
| τ=0.55 重算：`max_p < τ` / `needs_review` / 判 monetary | 298（14.90%）/ 398（19.90%）/ 109（5.45%）（同上表） | 同一 JSONL 重算：298 / 398（=warning 298 ∪ monetary 109 − 重叠 9）/ 109 | 一致 |
| 正文“T5 那 2,000 行抽样里只有 1 行（0.05%）触发，现按 τ=0.55 重算为 298 行（14.90%）” | 第 435 行 | 同源重算 1 行 / 298 行（14.90%） | 一致 |

> 附注：`docs/interface.md` §8.2 的 2,000 行取自 `data/train.parquet` 第一个 row group（seed=42），该抽样
> 过程不在 CSV 内，无法由 CSV 复核；它属于数据来源描述，不计入本表。

---

## 4. 图 14（CLI 批量计时）数字 vs `data/cli_batch_evidence.csv`

声明出处：`docs/interface.md` §8.2 第 518–530 行表格/拟合/正文；图 `figures/fig14_cli_batch_timing.png`；
源 `data/cli_batch_evidence.csv`（12 行 = 4 种 `--max-rows` × 3 次独立进程）。

**源 CSV 关键列实录**：

| N | repeat 1 | repeat 2 | repeat 3 | 中位（s） | 中位吞吐（行/秒） | ok / warning / rejected | exit |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 100 | 4.0559 | 3.9457 | 4.0065 | 4.0065 | 24.96 | 99 / 1 / 0 | 0 |
| 500 | 9.3966 | 9.2432 | 9.3315 | 9.3315 | 53.58 | 499 / 1 / 0 | 0 |
| 1,000 | 15.9784 | 16.0906 | 15.9651 | 15.9784 | 62.58 | 999 / 1 / 0 | 0 |
| 2,000 | 29.4274 | 29.4882 | 30.0681 | 29.4882 | 67.82 | 1,999 / 1 / 0 | 0 |

最小二乘拟合（对 4 个中位数）：**截距 2.6282 s，斜率 13.4144 ms/行**。

| 核对项 | 声明值（出处） | 复核值（源 CSV 重算） | 一致否 |
| --- | --- | --- | --- |
| 墙钟中位 N=100 | 4.01 s（§8.2 表） | CSV 中位 4.0065 s → 4.01 | 一致 |
| 墙钟中位 N=500 | 9.33 s（同上） | 9.3315 s → 9.33 | 一致 |
| 墙钟中位 N=1,000 | 15.98 s（同上） | 15.9784 s → 15.98 | 一致 |
| 墙钟中位 N=2,000 | 29.49 s（同上） | 29.4882 s → 29.49 | 一致 |
| 折合吞吐 100 / 500 / 1,000 / 2,000 | 25 / 54 / 63 / 68 行/秒（同上表右列；fig14 由 CSV 取整） | CSV 中位吞吐 24.96 / 53.58 / 62.58 / 67.82 → 25 / 54 / 63 / 68 | 一致 |
| 线性拟合“固定开销 2.63 s + 13.4 ms/行” | 第 524 行；图 14 图例 `线性拟合：{intercept:.2f}s + {slope*1000:.1f}ms/行` | 2.6282 s → 2.63；13.4144 ms/行 → 13.4 | 一致 |
| N=2,000 启动占比 9%（图 14 注）；N=100 启动占 66%（第 527 行） | 9% / 66% | 2.6282/29.4882=8.91%→9%；2.6282/4.0065=65.6%→66% | 一致 |
| “4.46 M 行训练集按此速率约需 16.6 小时” | 第 530 行 | 4,456,111 × 13.4144 ms = 59,776 s = 16.60 h | 一致 |
| “三次重复之间的差异 < 1%” | 第 524 行 | 按最大/最小−1：**2.79% / 1.66% / 0.79% / 2.18%**；按样本标准差/均值：**1.38% / 0.83% / 0.43% / 1.19%**（均 >1% 出现在 N=100，另 N=2000 的 std/均值 1.19%） | **不一致**（Z3-F1） |
| “产物只有 132 KB”（说明性叙述，非图 14 数字） | 第 526 行 | `models/nb_v1.joblib` = 133,951 B = 130.8 KiB（按 1024）/ 134.0 KB（按 1000） | 近似（两口径均与 132 有 1–2 KB 差，见 Z3-F5，信息） |

---

## 5. 图 15（API 延迟）数字 vs `data/api_latency.csv` 与 `docs/interface.md` §10

声明出处：`docs/interface.md` §10 末“读图 15”第 1012–1016 行；图 `figures/fig15_api_call_path.png`；
源 `data/api_latency.csv`（6 场景 × n=200，预热 20）。

**源 CSV 实录**（`median_ms` / `p95_ms`）：

| target | scenario | http_code | n | median_ms | p95_ms |
| --- | --- | ---: | ---: | ---: | ---: |
| `service.predict`（直连，无 HTTP） | ok（5 字段齐全） | — | 200 | 13.73595 | 14.669345 |
| `POST /predict` | ok（200） | 200 | 200 | 15.43135 | 16.312185 |
| `POST /predict` | rejected（422，State 形态非法） | 422 | 200 | 1.22185 | 1.611090 |
| `POST /predict` | 请求体错误（422，非法 JSON） | 422 | 200 | 1.01205 | 1.363900 |
| `GET /health` | 就绪（200） | 200 | 200 | 1.07655 | 1.498430 |
| `GET /version` | 产物自述（200） | 200 | 200 | 1.06620 | 1.490585 |

重算：差值 = 15.43135 − 13.73595 = **1.6954 ms**；占端到端 `POST /predict` ok 耗时 = 1.6954 / 15.43135 = **10.99%**。

| 核对项 | 声明值（出处） | 复核值（源 CSV 重算 / 实测） | 一致否 |
| --- | --- | --- | --- |
| 直连 `service.predict` 中位 | 13.7 ms（第 1012 行；图内 `直连 predict 中位 {direct:.1f} ms`） | 13.73595 → 13.7 ms | 一致 |
| HTTP 端到端（`POST /predict` ok）中位 | 15.4 ms（第 1013 行；图内 `HTTP 端到端中位 {ok_http:.1f} ms`） | 15.43135 → 15.4 ms | 一致 |
| 薄封装差值 | 1.7 ms（第 1013 行；图内 `差值 {overhead:.1f} ms`） | 1.6954 → 1.7 ms | 一致 |
| 差值占比 | 约占端到端耗时的 11%（第 1012–1013 行；图内 `{overhead / ok_http:.0%}`） | 10.99% → 11% | 一致 |
| 拒绝路径 `POST /predict` rejected | 1.2 ms（第 1015 行；图右侧 `{med:.1f} ms`） | 1.22185 → 1.2 ms | 一致 |
| 非法 JSON | 1.0 ms（图右侧） | 1.01205 → 1.0 ms | 一致 |
| `/health` | 1.1 ms（图右侧） | 1.07655 → 1.1 ms | 一致 |
| `/version` | 1.1 ms（图右侧） | 1.06620 → 1.1 ms | 一致 |
| 每场景样本量 | n=200、预热 20（"读表" / 脚本常量） | CSV `n` 列 6 行均为 200；预热不在 CSV 内（脚本参数） | 一致（n）；预热不适用 |
| uvicorn 启动 | 3.89 s（第 1012 行；图标题 `uvicorn 启动 {startup_seconds:.2f}s`） | **`data/api_latency.csv` 无启动耗时列，无法由该 CSV 复核**；本次复测（Z4 脚本）启动 5.74 s（不同机器负载，仅参考） | 无法复核（Z3-F3，信息） |
| 12 场景 × HTTP 码 × 响应键数（§10.3 表 / `data/api_contract_matrix.csv`） | `/predict` 10 场景：ok/warning 200+13 键、其余 8 个 422+13 键；`/health` 200+6 键；`/version` 200+9 键 | CSV 12 行逐行核对：HTTP 码、`n_keys`（10×13 / 6 / 9）、`status_field`（ok/warning/rejected）、`error_codes` 全部与文档表一致 | 一致 |
| 正文“直连 vs HTTP 差 5.02 ms”（`system_eval.md` 第 3 节） | CLI 22.23 − API 17.20 = 5.03（文档写 5.02 ms） | `system_eval.json` 22.2286 − 17.2048 = 5.0238 → 5.02 ms | 一致（见第 7 节） |

---

## 6. τ=0.55 在三处的一致性（+ 运行时实测值）

| 核对项 | 声明值（出处） | 复核值（实测 / 源文件） | 一致否 |
| --- | --- | --- | --- |
| 代码常量 | τ=0.55（`docs/interface.md` §7.4 第 430 行起；`docs/tau_calibration.md` §0“推荐 τ = 0.55”；`src/service.py`） | `src/service.py` 第 145 行 `LOW_CONFIDENCE_TAU = 0.55` | 一致 |
| 运行时快照（`version` / `/version` / `/health` / `/predict`） | τ=0.55（interface.md §3.3 / §10 当前口径；`docs/system_eval.json` `meta.tau=0.55`、`tau_validation.tau=0.55`） | Z1 实测 `cli version --json` 与 `GET /version` 的 `tau` 为 0.55；Z4 重测 `GET /health` 的 `tau` 为 0.55；`/predict` 的 `confidence.tau` 为 0.55 | 一致 |
| `docs/tau_calibration.md` 推荐值 | 0.55（§0；表 2 ★ 行；表 4 15% 产能行） | `data/tau_calibration.json` `recommendation.tau = 0.55` | 一致 |
| 标定触发率（口径 A / B） | 14.44% / 14.09%（tau_calibration.md §0、§2；interface.md 第 430–431 行） | `tau_calibration.json` `recommendation.scenario_metrics_at_tau.A_in_sample.coverage=0.1443526` → 14.44%；B `0.14086` → 14.09% | 一致 |
| 复核命中率（触发组错误率 A / B） | 53.11% / 55.18%（tau_calibration.md 表 2；§0 写作 53.1% / 55.2%；interface.md 写作 53.1% / 55.2%） | `scenario_metrics_at_tau.A_in_sample.err_triggered=0.531112` → 53.11%；B `err_triggered=0.5518` → 55.18% | 一致 |
| 旧占位 τ=0.5 的触发率 | 0.10% / 0.18%（tau_calibration.md 表 2；interface.md §7.4“0.098% / 0.178%”） | `data/tau_calibration.json` → `scenarios.A_in_sample.grid` 中 `tau=0.5` 的 `coverage=0.0009827` → 0.098%（0.10%）；B `0.0017803` → 0.178%（0.18%）；对应触发组错误率 65.72% / 59.77% 也与表 2 一致 | 一致 |
| 表 2 τ=0.55 行的触发组错误率 | 53.11% / 55.18%（tau_calibration.md 表 2） | JSON `grid[tau=0.55]`：A `err_triggered=0.531112` → 53.11%；B `0.551772` → 55.18% | 一致 |
| 2,000 行重算的 τ=0.55 触发率 298 行（14.90%） | interface.md 第 435 行、§8.2 重算表 | 用 `data/cli_bench/out_2000_3.jsonl` 重算 298/2000=14.90% | 一致 |
| `docs/interface.md` §10.5 五条 curl 的响应 body 中 `tau: 0.5` | interface.md 第 763–770 行已**显式警示**“采集于 2026-12-13、τ 仍为 0.5 时，正文保持原文未改”，当前值 0.55 | 文档声明与文档快照自洽（已披露），Z1 实测当前 body 为 `tau: 0.55`，差异原因与警示一致 | 一致（历史快照，已披露） |
| `src/api.py` 内嵌 OpenAPI 示例中的 `tau: 0.5` | 无文档声明“当前为 0.5”；interface.md §10.5 只声明了“以下五条实录”，未声明 `api.py` 示例 | `src/api.py` 第 226 行 `PREDICT_OK_EXAMPLE`、第 242 行 `HEALTH_READY_EXAMPLE` 仍写 `"tau": 0.5`（均各 1 处）；运行时 `/health`、`/version`、`/predict` 已为 0.55 | **不一致**（Z3-F2，示例快照未随 T7 更新；运行时无影响） |
| `docs/openapi.json` 中的 `tau: 0.5` | 无“当前值”声明 | `grep -o '"tau": 0\.5[0-9]*' docs/openapi.json` 命中 2 处（`0.5`），与 `api.py` 内嵌示例一致，但与运行时 0.55 不同步 | **不一致**（同 Z3-F2） |
| 模型卡是否记录 τ | — | `models/nb_v1.model_card.json` 无 `tau` 字段（键集合中不存在）→ 三处一致性只涉及 `src/service.py` / `tau_calibration.md` / `interface.md`，卡片不参与 | 不适用 |

---

## 7. `data/system_eval.json` 关键数字 vs `docs/system_eval.md` 表 1–8

来源：`data/system_eval.json`（`meta.generated_at=2026-12-15T21:06:46+08:00`）与 `docs/system_eval.md`
（同时间生成）。格式化口径与生成脚本一致（百分比 `:.2%`、F1 `:.4f`、计数带千分位）。

### 7.1 表 1（评估样本与口径）

| 核对项 | 声明值（system_eval.md） | 复核值（JSON） | 一致否 |
| --- | --- | --- | --- |
| 2023 切片总行数 | 1,291,331 | `sample.n_slice_total=1291331` | 一致 |
| 抽样行数 / 占比 | 20,000；1.55%（表 1 与正文） | `sample_size=20000`；`sample_fraction=0.0154879` → 1.55% | 一致 |
| 样本 sha256 前缀 | `50319545038e119e38cf3a3e…` | `50319545038e119e38cf3a3e23298e296e41d81d4646b9f929ac2cd663ba71ac` | 一致 |
| 全切片 explanation 计数/占比 | 726,621（56.27%） | `share=0.5626915` → 56.27% | 一致 |
| 全切片 non-monetary 计数/占比 | 544,355（42.15%） | `0.4215457` → 42.15% | 一致 |
| 全切片 monetary 计数/占比 | 20,355（1.58%） | `0.0157628` → 1.58% | 一致 |
| 样本 explanation 计数/占比 | 11,231（56.16%） | `0.56155` → 56.16% | 一致 |
| 样本 non-monetary 计数/占比 | 8,451（42.25%） | `0.42255` → 42.25% | 一致 |
| 样本 monetary 计数/占比 | 318（1.59%） | `0.0159` → 1.59% | 一致 |
| 最大绝对差（正文） | 0.11 个百分点 | `class_share_max_abs_diff_pp=0.11415` → 0.11 | 一致 |
| 5 特征合法性 | 空值 0 / 空串 0 / 超 200 字符 0；最长 Company=82 | JSON 逐字段 `null_count=0`、`empty_count=0`、`over_limit_count=0`；Company `max_len=82` | 一致 |
| 样本误差率 | 35.61% | `error_rate=0.35614999999999997` → `f"{:.2%}"` = 35.61% | 一致 |
| 对照 A 拟合内 / 差 | 35.60%（差 +0.01 pp） | `t7_full_2023_base_error_rate.A_in_sample=0.3560497` → 35.60%；`sample_error_rate_minus_A_pp=0.010031` → +0.01 | 一致 |
| 对照 B 重拟合 / 差 | 37.19%（差 −1.58 pp） | `B_refit_2022=0.3719139` → 37.19%；`sample_error_rate_minus_B_pp=-1.57639` → −1.58 | 一致 |
| 2 万行二项 CI 半宽（正文） | 约 ±0.49 个百分点 | `sample.justification.ci95_half_width_pp_at_expected_trigger_rate=0.48708` | 一致 |

### 7.2 表 2（两通路端到端）与表 3（系统级总表）

| 核对项 | 声明值（system_eval.md） | 复核值（JSON） | 一致否 |
| --- | --- | --- | --- |
| CLI 计数 ok / warning / rejected | 17,163（85.81%）/ 2,837（14.19%）/ 0（0.00%） | `counts 17163/2837/0`；`shares 0.85815/0.14185/0` → 85.81%/14.19%/0.00% | 一致 |
| CLI 有效预测率 | 100.00% | `valid_prediction_rate=1.0` | 一致 |
| CLI 墙钟 / 吞吐 | 283.1 s / 70.7 行/秒 | `wall_seconds=283.0577` → 283.1；`rows_per_second=70.657` → 70.7 | 一致 |
| API 计数 ok / warning / rejected | 17,163（85.81%）/ 2,837（14.19%）/ 0（0.00%） | `counts 17163/2837/0`；`shares 0.85815/0.14185/0` | 一致 |
| API 有效预测率 / 用户态 HTTP 码 / transport_error | 100.00%；`{'200': 20000}`；0 | `valid_prediction_rate=1.0`；`http_codes={'200':20000}`；`transport_errors=0` | 一致 |
| API 墙钟 / 吞吐 | 351.1 s / 57.0 行/秒 | `wall_seconds=351.1316` → 351.1；`rows_per_second=56.9587` → 57.0 | 一致 |
| 跨通路逐行一致 | status 20000/20000、prediction 20000/20000、概率最大绝对差 0.0e+00 | `status_identical=20000`、`prediction_identical=20000`、`probabilities_identical_within_1e-12=20000`、`max_abs_probability_diff=0.0`、`all_identical=True` | 一致 |
| CLI/API 延迟 p50 / p95 / p99（n=600） | 22.23 / 30.50 / 34.76 ms；17.20 / 23.11 / 25.60 ms | `cli_predict 22.2286/30.4999/34.7566`；`api_predict 17.2048/23.1140/25.6017`；`n=600` | 一致 |
| CLI 进程内比 API 高（正文） | 5.02 ms | 22.2286−17.2048=5.0238 → 5.02 | 一致 |
| 冷启动（中位） | CLI 2.85 s（n=5）；API 4.08 s（n=3） | `cold_start.cli.median_seconds=2.8544`（n=5）；`api.median_seconds=4.0792`（n=3） | 一致 |
| RSS 峰值（psutil 50 ms） | CLI 147.3 MB（3.6%）；API 168.2 MB（4.1%）；评估脚本 1305.1 MB；预算 4096 MB | `cli_batch.rss_peak_mb=147.2656`、`share=0.03595`（3.60%）；`api_server=168.2422`、`share=0.04107`（4.11%）；`evaluator=1305.1016`、`share=0.31863`（31.86%）；`budget_mb=4096.0`；`sampling_interval_ms=50.0` | 一致 |
| 预算占比（正文，表 3 注） | 最高 31.9%；"不足预算的 31.9%" | 0.31863 → 31.9% | 一致 |
| 表 3 "三档分布" | 两通路 17,163 / 2,837 / 0 | JSON 同上 | 一致 |
| 表 3 warning 触发率 | 两通路 14.19%；T7 标定 14.44% / 14.09% | JSON `0.14185` → 14.19%；A 14.4353%、B 14.0865% | 一致 |
| 正文 "p99 都不超过 34.8 ms" | ≤34.8 ms | CLI p99 34.7566 ≤ 34.8 | 一致 |

### 7.3 表 4（模型级指标，拟合内）与表 5（基线比较）

| 核对项 | 声明值（system_eval.md） | 复核值（JSON） | 一致否 |
| --- | --- | --- | --- |
| accuracy | 64.39% | `accuracy=0.64385` → 64.39% | 一致 |
| error rate | 35.61% | `0.35614999999999997` → 35.61% | 一致 |
| macro F1（95% CI） | 0.5479（0.5379 ~ 0.5593） | `0.5479091…`（`0.5379238 ~ 0.5592687`）→ 0.5479（0.5379~0.5593） | 一致 |
| macro F1 CI 宽（正文） | 0.0213 | `width=0.0213449` | 一致 |
| explanation P / R / F1 / support | 0.729 / 0.599 / 0.657 / 11,231 | `0.72918 / 0.59861 / 0.65747 / 11231` | 一致 |
| explanation TP / FP / FN | 6723 / 2497 / 4508 | 同值 | 一致 |
| non-monetary P / R / F1 / support | 0.623 / 0.696 / 0.658 / 8,451 | `0.62319 / 0.69589 / 0.65754 / 8451` | 一致 |
| non-monetary TP / FP / FN | 5881 / 3556 / 2570 | 同值 | 一致 |
| monetary P / R / F1 / support | 0.203 / 0.858 / 0.329 / 318 | `0.20328 / 0.85849 / 0.32872 / 318` | 一致 |
| monetary TP / FP / FN | 273 / 1070 / 45 | 同值 | 一致 |
| 表 5 多数类 | 0.2496（0.2496 ~ 0.2497） | `0.249632`（`0.249556 ~ 0.249708`） | 一致 |
| 表 5 Product×Issue 查表 | 0.3361（0.3352 ~ 0.3369） | `0.336056`（`0.335245 ~ 0.336882`） | 一致 |
| 表 5 Product×Issue×Company 查表 | 0.4797（0.4786 ~ 0.4807） | `0.479672`（`0.478639 ~ 0.480713`） | 一致 |
| 表 5 本系统 nb_v1 | 0.5479（0.5379 ~ 0.5593） | 同表 4 | 一致 |
| 表 5 阶段三 MultinomialNB 测试集引用 | 0.4167（0.4160 ~ 0.4175） | `0.41674`（`0.416049 ~ 0.417451`） | 一致 |
| 正文 "monetary 类 precision≈0.18"（interface.md 同述）；表 4 写 0.203 | 0.18 vs 0.203 | JSON `per_class.monetary.precision=0.20328`（口径：阶段三测试集 0.18 为引用，表 4 为 2023 样本） | 一致（不同口径，文档已分别标注） |

### 7.4 表 6（τ 生效验证）

| 核对项 | 声明值（system_eval.md） | 复核值（JSON） | 一致否 |
| --- | --- | --- | --- |
| 口径 A 标定触发率 / 预期条数 | 14.44% / 2887.1 | `expected_trigger_rate=0.1443526` → 14.44%；`expected_count_at_n=2887.0522` → 2887.1（=14.4353%×20,000） | 一致 |
| 口径 A 实测触发率（条数） | 14.19%（2,837 行） | `measured_trigger_rate=0.14185` → 14.19%（14.185%）；`warning_count=2837` | 一致 |
| 口径 A 偏差 / SE / z / 双侧 p | −0.25 pp / 0.25 pp / −1.01 / 0.314 / 是 | `-0.25026` / `0.24851` / `-1.00704` / `0.31391` / `within_expected_95pct_band=True` | 一致 |
| 口径 B 标定触发率 / 预期条数 | 14.09% / 2817.3 | `0.1408647` → 14.09%；`2817.29` | 一致 |
| 口径 B 实测触发率（条数） | 14.19%（2,837 行） | 同上 | 一致 |
| 口径 B 偏差 / SE / z / 双侧 p | +0.10 pp / 0.25 pp / +0.40 / 0.689 / 是 | `+0.09853` / `0.24599` / `0.40053` / `0.68877` / `True` | 一致 |
| 实测 Wilson 95% CI | 13.71% ~ 14.68% | `lo_pct=13.7083` → 13.71%；`hi_pct=14.6754` → 14.68% | 一致 |
| 阈值边界违规 | 0 行 | `threshold_boundary_violations=0` | 一致 |

### 7.5 表 7（T8 攻击集引用）与表 8（两次复跑）

| 核对项 | 声明值（system_eval.md） | 复核值（JSON） | 一致否 |
| --- | --- | --- | --- |
| 结构畸形 | 18 / 18 / 0 / 0 / 100.0% | `n=18, consistent=18, inconsistent=0, undefined=0, pass_rate=1.0` | 一致 |
| 编码怪异 | 22 / 17 / 3 / 2 / 85.0% | `22 / 17 / 3 / 2 / 0.85` | 一致 |
| 边界长度 | 23 / 23 / 0 / 0 / 100.0% | `23 / 23 / 0 / 0 / 1.0` | 一致 |
| 类型混淆 | 12 / 10 / 2 / 0 / 83.3% | `12 / 10 / 2 / 0 / 0.8333` | 一致 |
| 批量压力 | 11 / 11 / 0 / 0 / 100.0% | `11 / 11 / 0 / 0 / 1.0` | 一致 |
| 资源探针 | 3 / 3 / 0 / 0 / 100.0% | `3 / 3 / 0 / 0 / 1.0` | 一致 |
| 合计 | 89 / 82 / 5 / 2 / 94.2% | `n=89, consistent=82, inconsistent=5, undefined=2, pass_rate=0.9425` → `:.1%` = 94.2% | 一致 |
| 发现数 / 严重度分布 | 10 条（中 3、低 4、信息 3） | `findings_count=10`；`findings_by_severity={'中':3,'低':4,'信息':3}` | 一致 |
| 攻击集来源 sha256 前缀 / 生成时间 | `977e677d5bae619e…` / `2026-12-14T23:18:57+0800` | `source_sha256` 同前缀；`source_generated_at` 同值 | 一致 |
| 确定性字段 22 项 | 22 / 22 通过，最大相对差 0（逐位相等） | `deterministic_checks` 22 条全部 `equal=True`；`deterministic_all_equal=True` | 一致 |
| 时间/资源字段 15 项 | 15 / 15 通过，最大相对差 13.40%（容差 25%） | `timing_checks` 15 条全部 `within_tolerance=True`；`max_timing_relative_diff_pct=13.3978` → 13.40%；`timing_all_within_tolerance=True` | 一致 |
| 总判定 | `all_pass=True` | `all_pass=True` | 一致 |
| 时间字段逐项（上一轮 → 本轮，相对差） | cli_batch.wall 300.1986→283.0577 (5.71%)；cli_batch.rps 66.6226→70.6570 (6.06%)；api.wall 344.8483→351.1316 (1.82%)；api.rps 57.9965→56.9587 (1.79%)；cli_latency p50 21.9715→22.2286 (1.17%)；p95 26.8963→30.4999 (13.40%)；p99 31.0100→34.7566 (12.08%)；api_latency p50 16.2564→17.2048 (5.83%)；p95 21.1964→23.1140 (9.05%)；p99 25.2589→25.6017 (1.36%)；cold cli 3.2692→2.8544 (12.69%)；cold api 3.7010→4.0792 (10.22%)；rss cli 147.7148→147.2656 (0.30%)；rss api 168.1211→168.2422 (0.07%)；rss evaluator 1304.5898→1305.1016 (0.04%) | JSON `timing_checks` 逐条对比：上一轮/本轮/相对差 15 项全部一致（四舍五入到 4 位/2 位后与文档行逐字相符）；详细表见 `z3_facts.json` → `system_eval.repro.tim_fields` | 一致 |
| 两轮生成时间 | 上一轮 `2026-12-15T20:53:08+08:00` → 本轮 `2026-12-15T21:06:46+08:00` | `reproducibility.previous_run_generated_at` / `current_run_generated_at` 同值；`meta.generated_at=2026-12-15T21:06:46+08:00` | 一致 |

**小结**：`docs/system_eval.md` 表 1–8 的 68 项数值与 `data/system_eval.json` 逐格一致，未发现不一致项。
（此前怀疑的 `error rate 35.61%` 已由第 7.1 节实测确认为一致。）

---

## 8. 测试计数 414 vs 实测

| 核对项 | 声明值（出处） | 复核值（实测） | 一致否 |
| --- | --- | --- | --- |
| 全量测试通过数 | `414 passed, 1 warning`（`README.md` 第 354、359 行） | Z1：`414 passed, 1 warning in 214.69s`（退出码 0）；Z2 clone：`1 failed, 409 passed, 4 skipped`（合计收集 414） | 一致 |
| 用例收集数 | 414（README） | pytest 收集 414（Z1：414 passed；Z2 clone：409+4 skipped+1 failed=414） | 一致 |
| 耗时 | “约 97 s”（README 第 359 行） | 214.69 s（Z1 实测） | 不一致（已记 Z1-F1；非本次数字口径外的独立发现） |
| `docs/interface.md` §10.9 的 “T6 当时 318 passed（约 37 s）；T8b 后 384 passed（93.99 s）” | 带时点的历史计数（正文明确写“T6 当时”“T8b 后”） | 当前实测 414 | 不适用（历史时点声明，不算当前值不一致；Z2-F6 已记该文档多处历史计数并存易误读） |

---

## 9. 发现清单

| 编号 | 现象 | 复现 | 严重度建议 |
| --- | --- | --- | --- |
| Z3-F1 | `docs/interface.md` 第 524 行“线性拟合（最小二乘）：**固定开销 2.63 s + 13.4 ms/行**。三次重复之间的差异 < 1%”后半句与源数据不符：4 个规模的三次重复墙钟差值（max/min−1）为 2.79%（N=100）、1.66%（N=500）、0.79%（N=1000）、2.18%（N=2000）；即使按标准差/均值也达 1.38% / 0.83% / 0.43% / 1.19%。 | 读 `data/cli_batch_evidence.csv`：对每个 `n_rows` 分组取 3 个 `wall_seconds` 算 `max/min-1` 与 `std/mean`（或运行 `z3_facts.py` 看 `fig14.repeat_range_pct` / `repeat_std_over_mean_pct`）。拟合截距/斜率本身与 CSV 一致（2.6282 s / 13.4144 ms/行）。 | 低（文案数值口径不实，不影响拟合与结论；建议改为“≤3%”或注明“按中位数拟合、单次重复波动约 1–3%”） |
| Z3-F2 | τ=0.55 在 `src/service.py`、`docs/tau_calibration.md`、`docs/interface.md` 三处一致，运行时（`version --json`、`/version`、`/health`、`/predict`）也均为 0.55；但 `src/api.py` 内嵌 OpenAPI 示例（第 226 行 `PREDICT_OK_EXAMPLE`、第 242 行 `HEALTH_READY_EXAMPLE`）与 `docs/openapi.json` 仍各含 2 处 `"tau": 0.5`（T7 前的示例快照未更新）。 | `grep -n '"tau": 0\.5\b' src/api.py`；`grep -o '"tau": 0\.[0-9]*' docs/openapi.json`；对照 Z1 的 `GET /health` / `GET /version` 实录（`tau:0.55`）。 | 低/信息（不影响任何运行时响应；但 `/openapi.json` 的 example 会误导按示例校验或生成客户端的调用方；interface.md §10.5 已披露其正文快照，未覆盖 `api.py` 的 OpenAPI example） |
| Z3-F3 | 图 15 与其正文的“uvicorn 启动 3.89 s”在源 `data/api_latency.csv` 中没有对应字段（该 CSV 仅 6 个场景的 `median_ms/mean_ms/p95_ms/min_ms/max_ms` 与 `n/http_code`），无法由源 CSV 复核，只能追溯到 `scripts_dev/make_api_figs.py` 运行日志；本次 Z4 复测同机启动为 5.74 s（环境负载不同）。 | 查看 `data/api_latency.csv` 列名；本次复测脚本 `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\api_deep_recheck.py` 输出 `server_ready_seconds=5.738`。 | 信息（追溯性瑕疵：建议把启动耗时写入 CSV 或图注标明为另一次运行的日志值） |
| Z3-F4 | 图 13/14/15（及其 CSV）均为 T5 的 τ=0.5 占位时代产物：`data/cli_bench/out_2000_3.jsonl` 每条 `confidence.tau=0.5`，CSV `warning=1`（0.05%）。文档 §8.2 已明示“不覆盖 T5 记录”，并给出 τ=0.55 重算表（298 行 / 14.90%）与重算值全部一致。 | 读 `out_2000_3.jsonl` 的 `confidence.tau` 均为 0.5；按 `max_p<0.55` 重算得 298 行。 | 信息（已在文档披露；仅提示报告引用图 13/14 时勿把它们当成 τ=0.55 的结果） |
| Z3-F5 | `docs/interface.md` 第 526 行“产物只有 132 KB”与实物 `models/nb_v1.joblib` = 133,951 B 有 1–2 KB 取整差（130.8 KiB / 134.0 KB）。 | `ls -l models/nb_v1.joblib` 或 `os.path.getsize`。 | 信息（量级叙述，不影响任何判断） |
| Z3-F6 | 模型卡无 `tau` 字段：`models/nb_v1.model_card.json` 未记录 τ=0.55，τ 的代码事实源只有 `src/service.py` 的 `LOW_CONFIDENCE_TAU`（文档 `docs/interface.md` §7.4 / `docs/tau_calibration.md` 一致为 0.55）。 | 查看模型卡 JSON 键集合；`grep -n LOW_CONFIDENCE_TAU src/service.py`。 | 信息（不是不一致；仅提示核对 τ 时模型卡不参与） |

---

### 复核脚本与证据位置（仓库外）

- `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\z3_facts.py`：本次全部只读重算（`train.parquet` 指纹、环境版本、
  图 13/14/15 源 CSV 重算、τ 文件检查、`system_eval.json` 格式化值）。
- `C:\Users\ASUS\AppData\Local\Temp\cfpb_z4\z3_facts.json` / `z3_facts_stdout.txt`：上述脚本的完整输出
  （含 `timing_checks` 15 项明细）。
- 未写入/修改仓库内任何文件（本文件除外）。
