# 阶段四系统架构（定稿）

> 本文是 `figures/fig25_architecture.png` 的文字事实源，也是决策日志 #28「CLI 为主接口 +
> HTTP API 薄封装，两层共用服务层」的落地说明。架构在 T4–T12 期间冻结，本文只做梳理与定稿，
> 不改动任何代码、阈值或产物。原文依据：`docs/interface.md` §9/§10、`src/service.py` 模块文档、
> `src/cli.py` / `src/api.py` 的实现、`src/train_nb.py` 的产物约定。

## 1. 一句话概括

**唯一的预测路径是 `service.PredictionService.predict`**：CLI 与 API 都只是它之上的薄 Provider，
把 5 个原始特征交给同一个服务层，再把同一份结果 dict 换成各自的协议（退出码 / HTTP 码）。
两层 Provider 不复制任何业务规则，规则单点定义在服务层与 `cleaning.py`。

## 2. 三层结构

```
┌───────────────────────────────────────────────────────────────────────────┐
│ 接口层（Provider）                                                        │
│   CLI  src/cli.py      predict / batch / version；参数解析、IO、排版、退出码 │
│   API  src/api.py      POST /predict、GET /health、GET /version；           │
│                         JSON↔dict、status→HTTP 码映射、响应原样透传         │
│   两者都不含 STATE_FORMAT_PATTERN / FIELD_MAX_LEN / τ / 披露文案，不 import │
│   cleaning；架构断言 test_cli/test_api 用 AST 扫描钉住。                    │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ record（5 字段 dict）／ ── 唯一预测路径 ──
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 服务层  src/service.py  PredictionService（构造即校验，predict 不抛异常）  │
│   ① 校验 validate       5 字段齐全 / 类型 / 空串 / 长度≤200 / State 形态    │
│   ② 预处理 preprocess    单条清洗：Product 归并走 cleaning、State/Via 填     │
│                          Unknown、未取值标记 unseen_value                  │
│   ③ 推理 predict_proba   encoder.transform → MultinomialNB.predict_proba    │
│                          → 三类概率 + argmax（τ=0.55 判档由输出策略决定）   │
│   ④ 输出策略 _result      status 三档（ok/warning/rejected）、13 键恒定形状、│
│                          monetary 强制披露、needs_review、warnings          │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ 启动时加载（read-only），不随请求重算
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 产物层  models/                                                           │
│   nb_v1.joblib          format=cfpb-nb-bundle/1；encoder + model +          │
│                          label_to_code / code_to_label + features + classes │
│   nb_v1.model_card.json  版本、environment.scikit_learn、训练指纹、指标     │
│   启动硬校验：bundle 格式号 / 内部版本 / features 顺序 / 卡片版本 / sklearn   │
│   版本任一不符 → ServiceStartupError 子类，进程拒绝启动（不降级）。          │
└───────────────────────────────────────────────────────────────────────────┘
```

## 3. 数据流与协议映射

| 环节 | 输入 | 处理 | 输出 |
| --- | --- | --- | --- |
| CLI `predict` | 5 个命令行选项 | `_build_record`（没给的选项不放键）→ `svc.predict` | 人类可读文本 / `--json` 单行 dict；退出码 `0` ok+warning / `1` rejected / `2` 启动失败 / `3` 输入或参数错 |
| CLI `batch` | JSONL 逐行 | 编码预检（T8b F1）→ 逐行 `svc.predict` → 写 JSONL | 输出与输入行一一对应；stderr 汇总三档计数 |
| API `POST /predict` | 5 字段 JSON object | Pydantic `extra=forbid` → `to_record` → `svc.predict` | `200`（ok/warning）/ `422`（rejected），body = 服务层 13 键 dict 原样透传 |
| API `GET /health` / `GET /version` | — | 读服务层实例状态 / 模型卡 | `200` + 就绪检查 / 版本指纹；`503` 未就绪 |

**关键不变量**：`ok` 与 `warning` 都是成功（CLI 退出码 0 / HTTP 200），区别只在结果里的 `status`
与 `confidence.tier`；`rejected` 时 `prediction` / `probabilities` 为 `None`，但 13 个键一个不少。
`warning` 由 `max_p < τ=0.55` 触发；未见取值与 monetary 披露只写 `warnings` + `needs_review`，
不改 `status`——「提醒」与「置信度不足」是两个独立信号。

## 4. 唯一预测路径的保证机制

1. **规则单点**：`STATE_FORMAT_PATTERN` / `FIELD_MAX_LEN` / `LOW_CONFIDENCE_TAU` /
   `MONETARY_PRECISION_DISCLOSURE` 只定义在 `service.py`；CLI/API 里不出现这些常量名，也不
   `import cleaning`（`tests/test_cli.py`、`tests/test_api.py` 用 AST 扫描钉住）。
2. **响应不加工**：`result_response` 把 `svc.predict` 的返回值逐键原样返回，连
   `probabilities` 的键序都不动（`test_predict_ok_returns_200_and_service_dict_verbatim` 断言
   `payload == svc.predict(record)`）。
3. **形状单一事实源**：13 键形状定义在 `service._result()`，OpenAPI 只用文字 schema + 示例，
   不声明第二份 Pydantic 响应模型（`test_result_schema_matches_service_shape` 校验键集/键序）。
4. **启动失败不降级**：产物缺失 / 格式不符 / sklearn 版本错配 → lifespan 抛异常，uvicorn 退出码 3；
   CLI 捕获 `ServiceStartupError` 返回退出码 2。不存在「带病继续服务」的分支。

## 5. 图 25 的生成与解读

`figures/fig25_architecture.png` 由 `scripts_dev/make_architecture_fig.py` 读取本文所描述的三层结构
用 matplotlib 代码生成（不手画、不截图），每张框/箭头对应上文一个组件或一条数据流。

- **它说明什么**：两条 Provider 通路在接口层分叉、进入服务层后**合并成同一条四步流水线**，最后
  从同一份产物层读模型——这解释了为什么 CLI 与 API 的 `status`、概率、披露文案逐字一致：它们
  本来就是同一个函数的两种外壳。
- **它说明什么**：产物层通过「启动时加载」单向供给服务层，且校验失败即拒绝启动；把版本错配挡在
  请求路径之外，是「静默失效不可接受」这一设计取舍在图上的落点。

## 6. 未明示实现选择

1. 无独立 `architecture.md` 或决策日志 #28 正文（日志最新正式条目为 #27），本文按 `interface.md`
   §9 对 #28 的引用「CLI 为主接口 + HTTP API 薄封装，两层共用服务层」与代码实况梳理定稿。
2. 图 25 只画**部署时**的三层结构，不画训练/评估/重训的离线链路（那属于阶段三与 T10 的范围）。
3. 颜色沿用 `scripts_dev/make_system_eval_figs.py` 的配色（teal/blue/amber/grey），保持报告图风格一致。
