# 阶段四 T10：重训运维设计与一次模拟演练

> **范围与口径**：本文档对应任务 T10「重训运维设计与一次模拟演练」。演练只用 `data/train.parquet`（8 列），**未读取 `data/test.parquet`**；`models/nb_v1.*` 只读未覆盖（sha256 前后一致）；`src/` 与既有测试未改动；新增文件仅 `docs/retraining_ops.md`、`scripts_dev/retrain_drill.py`、`tests/test_retrain_drill.py`、`data/retrain_drill.json`、`models/nb_v0.*`、`figures/fig23_*.png`，并在 `docs/decision_log.md` 追加草稿条目 T10-①。
>
> **复现命令**（Windows，显式解释器）：
>
> ```bash
> "/c/Users/ASUS/anaconda3/python.exe" scripts_dev/retrain_drill.py
> "/c/Users/ASUS/anaconda3/python.exe" -m pytest tests/ -q
> ```
>
> 本文档所有数字均来自 `data/retrain_drill.json`（由 `scripts_dev/retrain_drill.py` 真实运行生成）；引用的 T9/T7/阶段三数字分别来自 `data/system_eval.json`、`data/tau_calibration.json`、`data/error_analysis_results.json`。

---

## 1. 重训运维设计

### 1.1 版本命名与产物布局

- **版本号**：`nb_v{N}`，`N` 单调递增（`nb_v1` 为当前线上版本；本演练新增 `nb_v0` 作为"旧版本/候选"模拟，编号在 v1 之前，不与线上冲突）。
- **产物成对**：每个版本必须同时存在
  - `models/nb_v{N}.joblib`（自描述 bundle：`encoder` + `model` + 类别映射 + 特征顺序 + `version` + `format="cfpb-nb-bundle/1"`）
  - `models/nb_v{N}.model_card.json`（版本、训练时间、数据指纹、guard、alpha、环境、测量值、指标指针；本任务起另含 `retraining_audit` 门禁留痕）
- **旧版本保留**：切换成功后**不删除旧版本**，至少保留当前版本 + 最近 2 个历史版本（共 ≥3 对）；回滚只需把配置指回保留的旧版本名。
- **启动期硬校验**（沿用 `src/service.py`，不改动）：产物缺失、`format` 不符、bundle 内 `version` ≠ 请求版本、特征顺序不一致、卡片缺失或 sklearn 版本与当前环境不一致，任一发生即 `ServiceStartupError` 拒绝启动，不降级。
- **本任务落盘现状**（`models/`）：`nb_v1.joblib` + `nb_v1.model_card.json`（原样保留）、`nb_v0.joblib` + `nb_v0.model_card.json`（新增）；坏候选 `nb_drill_bad` 只在临时目录生成、校验后随临时目录删除，不进入 `models/`。

表 23 版本与产物布局

| 版本 | 角色 | 训练切片 | 行数 | 产物（成对） | 保留策略 |
| ---- | ---- | -------- | ---: | ------------ | -------- |
| `nb_v1` | 当前线上版本（基准） | `train.parquet` 全量，2011-12-01 ~ 2023-12-31 | 4,456,111 | `models/nb_v1.joblib`、`models/nb_v1.model_card.json` | 只读保留，本演练不覆盖 |
| `nb_v0` | 模拟旧版本 / 候选 | `train.parquet` ≤2022-12-31 切片 | 3,164,780 | `models/nb_v0.joblib`、`models/nb_v0.model_card.json` | 保留（供审计与回滚演练） |
| `nb_drill_bad` | 故意损坏候选（拒绝演练） | ≤2022 抽样 2 万行 + 标签循环错位 +1 | 20,000 | 仅临时目录，已清理 | 不落 `models/` |

> 表注：来源 `data/retrain_drill.json` → `versions`、`split`、`rejection_drill.artifact`；`models/` 目录清单取自 `rejection_drill.models_dir_files_after`。

### 1.2 重训触发条件

**（A）定期重训（保底节奏）**

- **每季度一次**（每年 4 次），或当新回流的人工标注/复核数据累计 ≥ 50 万行时提前触发，以先到者为准。
- 依据：NB 重训成本极低（本次 ≤2022 切片 316 万行重训含编码、落盘、自检共 **6.72 s**，见 §2.5），季度节奏的算力代价可忽略；同时避免年度节奏被分布漂移甩开。

**（B）漂移信号触发（监控驱动，任意一条满足即提前重训）**

| 信号 | 数据来源 / 计算方式 | 触发阈值 | 证据与基线 |
| ---- | ------------------ | -------- | ---------- |
| 低置信度触发率漂移 | 最近 2 万条在线流（按 T9 同口径）中 `status=warning`（`max_p < τ=0.55`）占比 | 相对基线 14.19% 偏移 > **2 个百分点** | T9 在 2023 切片 2 万行样本实测 14.19%，与 T7 口径 A 14.44% 差 −0.25pp（z=−1.01）、口径 B 14.09% 差 +0.10pp；2 万行二项 95% CI 半宽 ±0.49pp，2pp ≈ 4 倍半宽 |
| 有标签审计批误差率上升 | 复核回流标注批（≥2 万行、分层抽样）上的 `error_rate = 1 − accuracy` | 相对上次门禁基线上升 > **2pp**（约 3σ，σ≈0.34pp/2 万行 @35.6%） | T9 2023 样本 error rate 35.61%，与 T7 全量 2023 拟合内 35.60% 只差 +0.01pp |
| 有标签审计批 macro F1 下滑 | 同上审计批 | 相对基线下降 > **0.02** | T9 2 万行样本 macro F1 95% CI 半宽 0.0107，0.02 ≈ 2 倍半宽 |
| 上游/特征事件 | 数据管道 schema、字段映射、业务口径变更；或确认出现新的大规模 Product/Company 类别 | 人工触发 | `src/service.py` 的未见值只做标记不拒绝，类别词表漂移需重训吸收 |

**为什么必须有漂移触发——阶段三"逐年退化"证据**：

阶段三错误分析（`docs/phase3_report_draft.md` §6；`data/error_analysis_results.json` → `subgroups.groups.year` 与 `attribution.data[1]`）在时间外测试集上给出同一套特征/模型的逐年 macro F1：

| 年份 | 行数 | macro F1 |
| ---- | ---: | -------: |
| 2024 | 2,732,753 | 0.5310 |
| 2025 | 5,432,735 | 0.4831 |
| 2026 | 2,995,470 | 0.4158 |

三年**单调下降**，极差 **0.1152**（2024→2025 −0.0479，2025→2026 −0.0673）。若不重训，模型判别力随数据时点推移持续变差；因此"定期重训"不是口号，而是对已观测退化的直接响应，而 T9 的 2023 系统级基线（error rate 35.61%、warning 触发率 14.19% ±0.49pp、单条延迟 p95 量级、RSS 峰值、双通路 100% 一致）给出可落地的监控参照。本演练在 2023 全量切片上复核：`nb_v1` error rate = 0.35605（与 T7 口径 A diff 3.1e-7），`nb_v0` error rate = 0.371914（与 T7 口径 B diff 6e-8），见 `data/retrain_drill.json → cross_checks`。

### 1.3 评估门禁：时间外验证 + 双指标 AND + 容差论证

**验证切片**：`train.parquet` 内最新年份 **2023-01-01 ~ 2023-12-31 全量 1,291,331 行**（不抽样；由 `model_full.split_train_internal → model_pilot.time_split` 切出，断言无日期交叉、两侧非空）。候选 `nb_v0` 训练最晚 2022-12-31，因此对 2023 是**严格时间外**。

**门禁规则**（实现为纯函数 `evaluate_gate`，见 `scripts_dev/retrain_drill.py`；脚本顶部预注册常量）：

- 条件 1：`macro_f1(candidate) − macro_f1(incumbent) ≥ −0.005`
- 条件 2：`monetary_precision(candidate) − monetary_precision(incumbent) ≥ −0.010`
- **两条同时满足才 `allow`**；任一失败即 `reject`，服务指针保持当前版本。
- 门禁结果逐项落盘：`metric / incumbent / candidate / delta / tolerance / allowed_floor / margin_vs_floor / passed`，并给出 `decision` 与 `failed_metrics`。

**容差自定与论证**（先于演练结果写死，不是看结果回调）：

| 指标 | 容差 | 2023 全量切片上的噪声尺度 | 论证 |
| ---- | ---: | -------------------------- | ---- |
| macro F1（主指标） | 0.005 | `nb_v1` bootstrap 95% CI 宽 0.002712（半宽 ≈0.00136，1000 次，seed=42，std 0.000722） | 0.005 ≈ 1% 相对降幅、约为 CI 半宽的 3.7 倍 / 标准误的 6.9 倍；远在抽样噪声之外，属"允许轻微等价波动、不接受实质变差"的业务等价带 |
| monetary precision（稀有类保护） | 0.010 | 预测为 monetary 的条数约 8.5 万，precision≈0.20 的二项标准误 SE=0.001374 | 0.010 ≈ 5% 相对降幅 ≈ **7.3×SE**；既能容忍稀有类预测条数波动，又拦住"稀有类 precision 明显恶化"的候选 |

**口径披露（保守性）**：`nb_v1` 训练含 2023 年，因而它在 2023 验证切片上的指标是**拟合内**口径（偏乐观）；`nb_v0` 是严格时间外。两者同台比较相当于"候选要追平一个见过考题的基准"，门禁对候选**偏保守**，不会轻易放行不合格候选（本次结果印证：`nb_v0` 虽只差 0.0105 也被拒）。生产环境若候选与线上版本都只用各自训练截止前的数据重训并在同一段更晚切片上评估，该偏差即消失；这一点作为已知限制写入 §4。

**脚本化**：门禁逻辑位于 `scripts_dev/retrain_drill.py` 的 `evaluate_gate()` / `summarize_metrics()` / `score_bundle()`，测试 `tests/test_retrain_drill.py` 覆盖边界（恰好等于容差 → allow；越过 1e-6 → reject；单指标失败只报该指标）；生产可把三函数抽为 ops CLI 子命令，规则与容差常量不变。

### 1.4 切换与回滚（操作步骤与验证命令）

**服务指向哪个版本由配置/参数决定**（现有实现，不改 `src/`）：

- API：`CFPB_MODEL_VERSION` 环境变量（未设置默认 `nb_v1`）+ `CFPB_MODELS_DIR`（默认 `models/`）；`python -m uvicorn api:app --app-dir src`。
- CLI：`--model-version nb_vN` / `--models-dir`。
- 服务进程**不热重载产物**：切换 = 改配置 + 重启进程（`src/api.py` 明确"换版本 = 换进程"）。

**切换 runbook（每次重训照做）**

| 步骤 | 操作 | 通过标准 / 验证命令 |
| ---- | ---- | ------------------- |
| 1 重训落盘 | `python src/train_nb.py --version nb_vN`（或演练脚本的 `train_and_save_candidate`，参数 `version=nb_vN`） | `models/nb_vN.joblib` + `models/nb_vN.model_card.json` 成对存在；自检概率行和=1 |
| 2 门禁评估 | 候选与当前版本在 2023 验证切片（生产为最新标注切片）上跑 `evaluate_gate` | `decision == "allow"` 才进入步骤 3；`reject` 则停止并写留痕（卡片 `retraining_audit` + 记录 JSON） |
| 3 写配置指针 | 把 `CFPB_MODEL_VERSION` 设为 `nb_vN`（旧版本文件保留） | 配置变更单/提交记录；旧版本仍可加载 |
| 4 重启并验证 | 重启 API 进程；`curl http://127.0.0.1:8000/health`、`GET /version`；`python src/cli.py version --model-version nb_vN --json`；各发 1 条 smoke predict | `/health` 200 且 `checks` 全 true；`/version.model_version == nb_vN` 且 `fingerprint` 与卡片一致；CLI 输出同 9 键 |
| 5 观察窗口 | 24h 内看 warning 触发率、延迟、5xx、rejected 率 | 漂移阈值（§1.2）未触发则收尾；触发则回到步骤 1 或回滚 |

**回滚 runbook（秒级）**

1. 将 `CFPB_MODEL_VERSION` 指回旧版本（如 `nb_v1`），保留新版本文件供排查；
2. 重启 API 进程（或直接使用 `--model-version nb_v1` 的 CLI）；
3. 验证：`GET /health` 200、`GET /version` 返回 `model_version=nb_v1`、抽查 3 条探针预测与切换前逐位一致。

本仓库验证命令示例（Git Bash / PowerShell 等价）：

```bash
# 回滚到旧版本 nb_v0（演练中模拟）
CFPB_MODEL_VERSION=nb_v0 "/c/Users/ASUS/anaconda3/python.exe" -m uvicorn api:app --app-dir src --port 8000
"/c/Users/ASUS/anaconda3/python.exe" src/cli.py version --model-version nb_v0 --json
# 恢复当前版本 nb_v1（或不设环境变量使用默认值）
"/c/Users/ASUS/anaconda3/python.exe" src/cli.py version --model-version nb_v1 --json
```

```powershell
$env:CFPB_MODEL_VERSION = "nb_v0"; python -m uvicorn api:app --app-dir src --port 8000
```

**秒级依据**：本次演练进程内直接构造 `PredictionService`（与 API lifespan 创建的是同一个对象/同一路径）耗时 **22.2 ms**、含 3 条探针就绪 **100.1 ms**；真实进程级切换实测 CLI 子进程 `version --model-version` 回滚 **3.26 s** / 恢复 **3.36 s**；真实 uvicorn 冷启动引用 T9 中位 **4.08 s**（`data/system_eval.json → latency.cold_start.api`；CLI 冷启动中位 2.85 s）。「回滚 = 指回旧版本 + 重启」，最慢也在单次进程冷启动量级（秒级）。

### 1.5 责任与记录（留痕）

- **责任分工**：模型维护者负责重训、门禁评估、写卡片 `retraining_audit` 与门禁记录；值班/运维负责改 `CFPB_MODEL_VERSION`、重启与验证；评审者抽查每季度门禁记录并每年至少做一次回滚演练。未经门禁 `allow` 不得切指针；回滚可由值班直接执行、事后补记录。
- **每次重训必留痕**：
  1. 模型卡 `retraining_audit`：触发类型、训练切片日期/行数、验证切片、门禁规则与逐项 checks、`decision`、`failed_metrics`、`incumbent_version`、评估时间、证据文件路径；
  2. 门禁评估结果记录：本次为 `data/retrain_drill.json`（`gate`、`rejection_drill`、`rollback_drill` 块）；生产扩展为只增不改的 `data/retrain_registry.jsonl`（每行一条：`version / trained_at / train_slice / fingerprint / validation_slice / metrics / checks / decision / approver / deployed_at / rolled_back_at`），本任务范围未新建额外文件，故演练以 JSON + 卡片双写落库；
  3. 版本产物成对保留，任何 `nb_vN` 的 joblib 与卡片可相互核对（`version`、指纹、sklearn 版本）。

---

## 2. 模拟演练结果（`scripts_dev/retrain_drill.py` → `data/retrain_drill.json`）

### 2.1 流程

1. `train.parquet`（4,456,111 行 × 8 列）→ `split_train_internal` 切出 sub-train ≤2022（3,164,780 行，2011-12-01 ~ 2022-12-31）与 validation 2023（1,291,331 行，2023-01-01 ~ 2023-12-31），`disjoint=True`；
2. 复用 `train_nb.train_bundle` 在 sub-train 重训 **nb_v0**（alpha=0.1，one-hot 6,568 列），落盘 `models/nb_v0.*`，回读自检；
3. 2023 全量切片上分别给 `nb_v1`（基准）与 `nb_v0`（候选）打分，跑门禁；
4. 构造坏候选 **nb_drill_bad**（≤2022 抽样 20,000 行、标签循环错位 +1），临时目录落盘，结构/启动校验 → 门禁；
5. 回滚演练：`CFPB_MODEL_VERSION` 默认（nb_v1）→ `nb_v0` → 恢复（nb_v1），服务层探针 + CLI 子进程实测；
6. 全程计时/测 RSS，并渲染图 23a/b/c。

### 2.2 版本对照与门禁结果

表 26 演练三个版本在 2023 验证切片（1,291,331 行）上的指标与门禁裁决

| 版本 | 训练切片（行数） | macro F1 | accuracy | error_rate | monetary precision | monetary recall | 门禁 macro F1（Δ / 容差 −0.005） | 门禁 monetary P（Δ / 容差 −0.010） | 裁决 |
| ---- | ---------------- | -------: | -------: | ---------: | -----------------: | --------------: | ------------------------------- | --------------------------------- | ---- |
| `nb_v1`（基准） | 全量 train 含 2023（4,456,111） | 0.545829 | 0.643950 | 0.356050 | 0.199752 | 0.830607 | — | — | — |
| `nb_v0`（候选） | ≤2022（3,164,780） | 0.535363 | 0.628086 | 0.371914 | 0.204452 | 0.808990 | Δ=−0.010466 **FAIL** | Δ=+0.004700 **PASS** | **REJECT** |
| `nb_drill_bad`（损坏） | ≤2022 抽样 2 万行，标签循环错位 +1（20,000） | 0.151299 | 0.187784 | 0.812216 | 0.000156 | 0.004471 | Δ=−0.394530 **FAIL** | Δ=−0.199596 **FAIL** | **REJECT** |

> 表注：来源 `data/retrain_drill.json → gate`、`rejection_drill`（由 `python scripts_dev/retrain_drill.py` 生成）；`nb_v1` 在 2023 上为拟合内口径（训练含 2023），门禁比较对候选更保守；`nb_drill_bad` 的结构/启动校验全部通过（`started=true`、`health=ok`、format/版本/特征顺序/sklearn 1.7.2 一致），仅门禁拦截。

**解读**：候选 `nb_v0` 在 2023 严格时间外切片上 macro F1 比 `nb_v1` 低 0.010466，越过 0.005 容差（FAIL），因此按 AND 规则被拒；它的 monetary precision 反而高 0.0047（PASS），说明单看一个稀有类指标会得出相反的放行结论，双指标 AND 更稳。坏候选 `nb_drill_bad` 通过全部结构/启动校验却在指标上塌方（macro F1 0.1513、monetary precision 0.0002），证明**门禁真的拦住了一次不合格切换**，而且拦的是"校验层看不出来"的语义损坏。

### 2.3 演练步骤 × 预期 × 实际 × 结论

表 27 演练步骤对照（与 `data/retrain_drill.json → drill_steps` 同源）

| # | 演练步骤 | 预期 | 实际 | 结论 |
| - | -------- | ---- | ---- | ---- |
| 1 | 读取 `train.parquet`（8 列）并按时间切成 ≤2022 训练 / 2023 验证 | sub-train 3,164,780 行、validation 1,291,331 行，日期不交叉 | sub-train 3,164,780 行（2011-12-01 ~ 2022-12-31）；validation 1,291,331 行（2023-01-01 ~ 2023-12-31）；`disjoint=True` | PASS |
| 2 | 用 ≤2022 切片重训 `nb_v0`，成对落盘 joblib + 卡片并回读自检 | `models/nb_v0.*` 成对生成、可加载、单条预测概率行和为 1 | 落盘 6.72 s（拟合 0.56 s，编码 5.65 s，峰值 830.4 MB）；self-check 通过；卡片含 `retraining_audit.gate` | PASS |
| 3 | 2023 全量验证切片跑门禁：`nb_v0` vs `nb_v1` | 按双指标 AND 规则判定 allow/reject；给出逐项 Δ 与容差 | macro F1 0.5354 vs 0.5458（Δ=−0.0105，容差 −0.005 → FAIL）；monetary P 0.2045 vs 0.1998（Δ=+0.0047 → PASS）；裁决 **REJECT** | PASS（门禁按规则裁决） |
| 4 | 确认门禁后服务仍指向 `nb_v1`（默认配置，未人工改指针） | `CFPB_MODEL_VERSION` 未设置 → 解析为 `nb_v1`；探针与基线逐位一致 | `resolved=nb_v1`；探针逐位一致=True；`same_checks=True` | PASS |
| 5 | 构造故意损坏候选 `nb_drill_bad`（2 万行、标签循环错位 +1）并做结构/启动校验 | 结构与 sklearn 校验全部通过（证明结构校验拦不住语义损坏） | `PredictionService` 启动=True，`health=ok`，`format=cfpb-nb-bundle/1`，sklearn 1.7.2 一致 | PASS |
| 6 | 对损坏候选跑门禁，并确认 `nb_v1` 未被覆盖、`models/` 未被污染 | 门禁 REJECT；服务仍 `nb_v1`；`nb_v1` sha256 前后一致；坏候选只在临时目录 | macro F1 Δ=−0.3945、monetary P Δ=−0.1996 → **REJECT**；`nb_v1` 哈希不变=True；`models/` 无坏候选产物=True；`models/` 仅 `nb_v0.*`、`nb_v1.*` | PASS |
| 7 | 回滚演练：配置指针 `nb_v1` → `nb_v0`（回滚）→ `nb_v1`（恢复） | 版本解析随配置切换；恢复后预测与基线逐位一致；秒级完成 | 回滚解析 `nb_v0`，构造 22.2 ms / 就绪 100.1 ms；3/3 条探针版本切换、标签变化 0/3、概率最大绝对差 0.1841；恢复与基线逐位一致=True；CLI 子进程回滚 3.26 s、恢复 3.36 s | PASS |
| 8 | 核算完整重训+门禁的墙钟与峰值内存，核对与 T7 口径同源 | 全程单进程、峰值 RSS ≤ 4,096 MB；`nb_v0`/`nb_v1` 误差率与 T7 A/B 一致 | 管线合计（不含绘图）25.84 s；峰值 RSS 830.1 MB；T7 A/B 误差率核对均一致=True | PASS |

> 表注：来源 `data/retrain_drill.json → drill_steps`（脚本真实运行生成）；表中"探针"= 从 2023 验证切片按真实类别各取 1 条的 3 条合法记录（`probe_records`）。

**解读**：8 步预期全部兑现，其中第 3/6 步分别给出两次 REJECT——一次是"数据更少、时间更早"的正常旧版本因 macro F1 降幅超容差被拒；一次是结构完全合法、仅标签被循环错位的坏候选被拒，且 `nb_v1` 的 joblib/卡片 sha256 前后逐字节一致。第 4/7 步把"被拒后指针保持 nb_v1"与"回滚到 nb_v0 再恢复逐位一致"都实测了一遍，门禁—切换—回滚形成闭环，而不是停留在文档。

### 2.4 服务与回滚验证细节

- **回滚等价性**：不启真实 uvicorn。演练直接调用 `PredictionService(version, models_dir)`（与 API lifespan 创建的唯一服务实例是同一构造路径）、`api.version_payload`（`/version` 的同一函数）、`health_report` 与 `api._env_default("CFPB_MODEL_VERSION", "nb_v1")`（与 `create_app` 同一配置解析）。真实进程级切换另以 2 次 CLI 子进程 `version --model-version nb_v0/nb_v1 --json` 实测（3.26 s / 3.36 s，返回码 0，`model_version` 分别为 `nb_v0` / `nb_v1`，`nb_v1` 指纹 `cdfa06fa…` 与卡片一致）。
- **探针行为**：3 条探针在 `nb_v1` 与 `nb_v0` 下预测标签恰好都不变（0/3 标签变化），但 `model_version` 3/3 切换、概率最大绝对差 0.1841（例如第 1 条 top 概率 0.995715 → 0.988515），说明换了产物确实换了模型；恢复后与基线逐位一致（`restored_identical_to_baseline=true`）。

### 2.5 成本核算（"低成本重训"兑现了多少）

表 28 一次重训演练的耗时与资源分解

| 阶段 | 耗时（s） | 备注 |
| ---- | --------: | ---- |
| 读取 `train.parquet` + 时间切分 | 0.71 | 4.46M 行，0.4 s 级读盘（缓存） |
| `nb_v0` 重训（含编码、拟合、落盘、回读自检） | 6.72 | 其中指纹 0.31、one-hot 编码 5.65、NB 拟合 **0.56**、序列化 0.03 |
| 门禁评估（`nb_v1` + `nb_v0` × 129 万行全量打分） | 7.18 | `nb_v1` 3.10 + `nb_v0` 3.87；折合每千行 0.0056 s |
| 拒绝演练（坏候选训练 + 结构校验 + 全量打分） | 3.97 | 坏候选训练仅 0.18 s（2 万行），打分 3.79 s |
| 回滚演练（3 次服务构造 + 3 条探针 + 2 次 CLI 子进程） | 6.82 | 进程内构造 10–22 ms / 就绪 ~95–100 ms；CLI 实测 3.26/3.36 s |
| 绘图（3 张 fig23） | 2.45 | 单独记录 |
| **管线合计（不含绘图）** | **25.84** | 端到端含绘图 28.29 s |
| 峰值 RSS | 830.1 MB | 预算 4,096 MB 的 20.3%，`within_budget=true` |

> 表注：来源 `data/retrain_drill.json → timing`、`cost_claim`、`resources`、`versions.candidate.measurements`；计时为同机单进程 CPU 墙钟，受系统负载影响会有小幅波动；确定性的指标与裁决不受影响。T9 对照：真实 uvicorn 冷启动中位 4.08 s、CLI 冷启动中位 2.85 s（`data/system_eval.json`）。

**解读**：NB 自身拟合只占 0.56 s，"低成本"名不虚传，但一次完整重训的主要成本不在拟合，而在 one-hot 编码（5.65 s）与 129 万行全量门禁打分（7.18 s）——即便如此，"重训 + 门禁"合计仍只有 **13.9 s**、全流程 25.84 s、峰值 830 MB（预算 20.3%），单 CPU 无 GPU 即可在分钟内完成，季度/漂移触发的定期重训在成本上完全可持续。需要如实说明的是：**切换本身不是零成本**，服务不热重载，改指针后必须重启进程，约 4 s 量级（T9 uvicorn 实测），回滚同理，因此属于"秒级"而非"零停机热切换"。

---

## 3. 图 23 解读（供阶段四报告直接改写）

三张图均由 `scripts_dev/retrain_drill.py` 的 `render_figures()` 用 matplotlib 生成到 `figures/`，数字全部来自同一次真实运行（`data/retrain_drill.json`）。

### 图 23a `figures/fig23_version_timeline.png` — 版本时间线 + 部署指针轨迹

**它回答**：候选 `nb_v0` 的训练窗口与 2023 验证切片在时间上是什么关系？两次门禁裁决和一次回滚演练把线上指针推到了哪里？

**解读**：`nb_v0` 的训练窗口止于 2022-12-31，严格早于 2023-01-01 起的 129 万行验证切片，是真正的时间外候选；`nb_v1` 训练包含 2023 年，其在同一验证切片上的指标偏乐观，因此门禁比较对候选更保守。右侧指针轨迹显示，两次门禁裁决（`nb_v0` 与损坏候选）均为 REJECT，服务指针全程保持 `nb_v1`；随后回滚演练把指针临时切到 `nb_v0` 再恢复，探针结果与基线逐位一致。

### 图 23b `figures/fig23_gate_decision.png` — 门禁判定：指标差是否越过容差、是否拦住不合格切换

**它回答**：候选在两个门禁指标上相对基准差了多少、是否越过容差，损坏候选是否被正确拒绝？

**解读**：左图显示 `nb_v0` 的 macro F1 相对 `nb_v1` 低 0.0105，越过 −0.005 容差（FAIL），而 monetary precision 高 0.0047 落在容差内（PASS），AND 规则据此判 REJECT；这说明若只看稀有类 precision 会误放行。右图对照显示，损坏候选 `nb_drill_bad` 已通过全部结构/启动校验（`started=true`、`health=ok`），但 macro F1 仅 0.1513、monetary precision 仅 0.0002，两项 Δ 分别为 −0.3945 / −0.1996，双双 FAIL 被门禁拦住——**门禁真的拦住了一次结构合法但不合格的切换**，服务保持 `nb_v1` 且产物字节未变。

### 图 23c `figures/fig23_retrain_cost.png` — 分阶段墙钟耗时与内存余量

**它回答**：一次重训演练的时间到底花在哪、内存离 4 GB 预算还有多少余量？

**解读**：NB 自身拟合仅 0.56 s，耗时主要落在 one-hot 编码（5.65 s）和 129 万行两模型门禁打分（7.18 s），"重训 + 门禁"合计 13.9 s，整条演练管线（不含绘图）25.84 s；因此"定期重训低成本"在本次演练里兑现为单 CPU、半分钟、无需调参的批处理作业。峰值 RSS 830.1 MB，仅占 4,096 MB 预算的 20.3%，内存余量充足；真正需要计入运维窗口的是切换/回滚时的进程重启（T9 实测 uvicorn 冷启动中位 4.08 s）。

---

## 4. 已知限制与未明示实现选择

1. **容差取值**：`macro_f1` 0.005、`monetary_precision` 0.010 为脚本顶部预注册常量，依据 2023 全量切片的 bootstrap CI 宽（0.002712）与 monetary precision 二项 SE（0.001374，0.010≈7.3×SE）；未按演练结果回调。
2. **验证切片取 2023 全量 1,291,331 行不抽样**：与 T7 / T9 的 2023 时间外口径一致，且把门禁抽样噪声压到最小；代价是每次门禁评分约 7.18 s（分块 20 万行，避免 129 万行一次性占内存）。
3. **基准为拟合内口径的保守性**：`nb_v1` 训练含 2023 年，其 2023 指标偏乐观，门禁对候选更严格；本次 `nb_v0` 因 macro F1 低 0.0105 被拒属于"保守拒绝"。生产环境用统一截止前的重训版本对比即可消除该偏差；本文档显式披露，不把 `nb_v1` 的 0.5458 当作无偏泛化估计。
4. **`nb_v0` 复用既有训练路径**：直接调用 `train_nb.train_bundle / save_bundle / write_card`（未改 `src/`），其 error rate 0.371914 与 T7 口径 B（≤2022 重拟合）逐位一致（diff 6e-8），佐证演练重训与阶段四既有口径同源。
5. **坏候选构造方式**：选择"≤2022 抽样 2 万行 + 标签循环错位 +1"而非改 alpha/特征，是为了让格式、版本、特征顺序、sklearn 版本全部通过启动校验，使"唯一拦截线是门禁"成立；产物只写 tempfile 临时目录并在退出时清理，`models/` 未被污染。
6. **回滚验证不起真实 uvicorn**：直接使用 `PredictionService` / `api.version_payload` / `health_report`（与 lifespan、`/version` 同一代码路径），并补 2 次 CLI 子进程按 `--model-version` 实测进程级切换；真实 uvicorn 冷启动成本引用 T9 `data/system_eval.json` 冷启动中位 4.08 s，不重复起服务。
7. **门禁与卡片双写**：门禁结果同时写入 `models/nb_v0.model_card.json → retraining_audit.gate` 与 `data/retrain_drill.json → gate/rejection_drill/rollback_drill`；因任务范围未允许新增额外数据文件，未创建生产建议的 `data/retrain_registry.jsonl`，只在设计文档中给出字段。
8. **图 23c 不含绘图自身耗时**：`timing.fig_render_seconds=2.45` 单独记录，管线合计（25.84 s）不含绘图；端到端含绘图为 28.29 s。
9. **图表编号**：按本任务范围与要求 3 使用 `figures/fig23_*.png` 接续阶段四 T9 的 fig20–22（任务书通用证据要求提到的 `fig13_*` 模板编号被具体任务编号覆盖）。
10. **表格形式**：按"Markdown（进 docs/）"要求全部写入本文档，数字来源在每张表注写明；未额外输出 CSV。
11. **计时波动**：`data/retrain_drill.json` 中时间/RSS 字段每次运行会有小幅波动（本次管线 25.84 s、峰值 830.1 MB），确定性的指标/裁决/哈希字段应跨次一致；复跑由 `scripts_dev/retrain_drill.py` 一键完成。
