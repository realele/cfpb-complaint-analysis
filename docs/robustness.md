# 鲁棒性攻击集报告（T8）

> 面向报告正文：本文所有数字都来自 `data/attack_results.json`（`python scripts_dev/attack_suite.py`
> 于 2026-12-14 全量运行，10,000 行压力模式，耗时 534.1 s，Windows 11 / Python 3.13.9 /
> scikit-learn 1.7.2 / τ=0.55），表格与图的数字没有一处手写。复现命令见 §8。
>
> 口径先说清：**"通过率"只统计给了明确期望的实例**（一致 ÷（一致+不一致）；其中 2 条编码故障的
> 期望是按 §4「输入文件错误」推断的，已在 `expected.basis` 标注）；文档完全没规定的 2 条单列、
> 不计入。发现清单共 10 条：5 条"与文档不一致"的攻击归并为 3 个发现（F1/F2/F4），另有 7 条
> "单看每条都符合各自文档、放在两条通路/两个字段之间比较才显出不妥"的系统性问题——两者分开写，
> 避免把"契约没写"误报成"实现出错"。

> **T8b 更新（2026-12-15）**：F1 / F2 / F3 已修复（`src/cli.py`、`src/api.py`），状态见 §6。
> 本文所有攻击数字与结果是**修复前快照**，按证据纪律不回写历史数据；修复后的行为由
> `tests/test_t8b_fixes.py`（10 条）守护，接口契约同步在 `docs/interface.md`。
>
> **T15 更新（2026-12-20）**：Z4 第二轮（`docs/verification/Z4_attack_round2.md`）的
> Z4-F1（CLI batch 超深 JSON 触发 `RecursionError`、整进程崩溃且输出截断）与 Z4-F2
> （API 超深 body 返回 400 + 1 键）均已修复，状态为**已修复，见 T15**：`src/cli.py`
> 在 `json.loads` 前预检 >100 层嵌套（拒为 `invalid_body`）并捕获 `RecursionError`
> （拒为 `invalid_json`），只标记该行、不中断、不截断；`src/api.py` 在 T8b F2 同一条
> `StarletteHTTPException` 处理器路径里把 cause 为 `RecursionError` 的 400 折成
> 422 + 13 键 + `invalid_body`。回归测试 `tests/test_t15_fixes.py`（12 条），契约同步
> `docs/interface.md` §3.2 规则 9 / §5.1 / §10.3 / §10.4。另：全仓 LF 检出后
> `tests/test_system_eval.py::test_t8_reference_matches_source` 对新克隆中
> `data/attack_results.json` 的来源哈希改为行尾等价比对（T8 记录的 `source_sha256` 是
> CRLF 工作树字节的哈希；LF 只改行尾，非行尾内容改动仍会失配）。

---

## 1. 做了什么

对已冻结的服务层（`src/service.py`）与其两个 Provider（`src/cli.py`、`src/api.py`）构造
**89 条攻击实例**，覆盖 6 个类别；每条实例都**先按 `docs/interface.md` 写出期望、再执行、再比对**，
记录类别、输入摘要、期望（含依据小节）、实际（HTTP 码 / 退出码 / `status` / `errors[].code` /
耗时 / 行数 / RSS）、是否一致。没有改任何被测代码、没有调 τ、没有读 `data/test.parquet`。

| 维度 | 做法 |
| --- | --- |
| CLI 通路 | 真子进程 `python src/cli.py predict / batch`，收退出码、stdout JSON、stderr 汇总；行级攻击共用一个批处理进程，退出码按组判定 |
| HTTP 通路 | 真起 `uvicorn api:app`（127.0.0.1 + 随机端口），用 `http.client` 发**原始字节** body（非法 UTF-8、BOM、NaN 字面量只有走原始字节才发得出去），响应码/body 原样收；每条预热后重复 3 次取耗时中位 |
| 压力数据 | `data/train.parquet` 第一个 row group 抽样（seed=42，只读 5 个特征列），与 T5/T7 同源；**未读 `data/test.parquet`** |
| 内存 | psutil 每 20 ms 采样子进程 RSS，取峰值（下界估计，短峰值可能漏采） |
| 规模 | HTTP 38 条 + CLI predict 8 条 + 批处理行级 27 条 + 文件/参数级 16 组 = 89 条 |

---

## 2. 表 1：攻击类别 × 实例数 × 一致/不一致/未规定

> 数据来源：`data/attack_results.json` 的 `summary.by_category`（由 `scripts_dev/attack_suite.py`
> 逐条比对生成）。图：`figures/fig19_attack_pass_latency.png`。

| 类别 | 实例数 | 一致 | 不一致 | 文档未规定 | 通过率 | 关联发现（§6） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 结构畸形（`structure`） | 18 | 18 | 0 | 0 | 100.0% | F3、F9、F10 |
| 编码怪异（`encoding`） | 22 | 17 | 3 | 2 | 85.0% | F1、F2、F5、F8 |
| 边界长度（`length`） | 23 | 23 | 0 | 0 | 100.0% | F6 |
| 类型混淆（`type`） | 12 | 10 | 2 | 0 | 83.3% | F4 |
| 批量压力（`batch`） | 11 | 11 | 0 | 0 | 100.0% | — |
| 资源探针（`resource`） | 3 | 3 | 0 | 0 | 100.0% | F7 |
| **合计** | **89** | **82** | **5** | **2** | **94.2%** | 10 条（§6） |

> 「关联发现」按问题涉及的输入类别归属，可跨类（F10 同时涉及 CLI/API 两条通路）；"不一致"列
> 只数攻击实例（5 条），"发现"是问题条目（10 条）——两者不是同一计数单位。

**它说明什么**：结构畸形（坏 JSON、非 object body、未知字段、嵌套 object、数组当值）、长度边界
（空串/纯空白/1/200/201/10 KB）、批量压力、资源探针四类**全部按设计被拒或放行**——校验链的
"形状—长度—类型"三层是稳的，批处理对坏行也确实做到了"标记不中断、行行对应"（1 万行含 10% 坏行
仍是 10,000 行进、10,000 行出）。偏差集中在编码类（非 UTF-8 输入文件、HTTP 非法 UTF-8 body、BOM）
与类型类（`NaN`/`Infinity` 字面量），见 §6。

---

## 3. 表 2：批量压力与退出码

> 数据来源：同上 JSON 的 `attacks[]` 中 `path="cli_batch_group"` 的条目；墙钟为本机墙钟，
> RSS 为子进程峰值。

| 组 | 行数（输入 → 输出） | 退出码 | ok / warning / rejected | 墙钟 | 单行 | RSS 峰值 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 9 条合法行（编码/边界组） | 9 → 9 | 0 | 4 / 5 / 0 | 2.77 s | 启动为主 | 146.7 MB |
| 18 条应拒绝行（含坏 JSON） | 18 → 18 | 1 | 0 / 0 / 18 | 2.54 s | 启动为主 | 145.4 MB |
| 30 行、3 行坏 JSON（10%） | 30 → 30 | 1 | 22 / 5 / 3 | 3.06 s | 启动为主 | 147.2 MB |
| BOM 文件（2 行） | 2 → 2 | 0 | 2 / 0 / 0 | 2.73 s | — | 147.0 MB |
| 空文件 | 0 → 0 | 0 | 0 / 0 / 0 | 2.77 s | — | 145.1 MB |
| 无尾随换行（3 行） | 3 → 3 | 0 | 3 / 0 / 0 | 2.70 s | — | 147.2 MB |
| **10,000 行全合法** | **10,000 → 10,000** | **0** | **8,581 / 1,419 / 0** | **267.32 s** | **26.7 ms** | **147.2 MB** |
| **10,000 行含 1,000 行坏（10%）** | **10,000 → 10,000** | **1** | **7,725 / 1,275 / 1,000** | **200.51 s** | **20.1 ms** | **146.9 MB** |
| 路径不存在 / 输入输出同路径 / `--max-rows 0` / 输入是目录 | — | 3 | — | 2.63~2.82 s | — | ~142.1 MB |
| GBK 文件 / 混入非法 UTF-8 字节 | 0 → 0 | **1（期望 3）** | — | 2.60~2.82 s | — | ~145.5 MB |

**它说明什么**：① 行数与退出码守恒——两组 1 万行都是"10,000 进、10,000 出"，10% 坏行时退出码
按文档变 1，且没有一行丢失；② 内存与文件行数无关（147 MB 量级，远低于 4 GB 预算），psutil 采样
也证明流式处理没有把整文件读进内存；③ 坏行反而**更快**（20.1 vs 26.7 ms/行）：被拒绝的行不进入
编码与 NB 前向计算，和 T6 实测的"拒绝路径 1.2 ms vs 预测 13.7 ms"是同一现象；④ 1 万行合法组的
`warning` 占比 14.19%，与 T7 在 2023 年验证集上标定的 14.44% / 14.09% 接近，是 τ=0.55 的独立复核。

> 绝对耗时只用于**本次组内比较**：用 T5 留下的同一份 `data/cli_bench/input_2000.jsonl` 今天复测
> 为 56.65 s，而 T5 记录的中位数是 29.49 s（同机、同产物、同输入）。两倍差异未能归因（机器功耗/
> 后台负载均可能），因此本文不把 26.7 ms/行 与 T5 的 13.4 ms/行 放在一起下"性能退化"的结论。

---

## 4. 图 19(a)：类别通过率与单请求耗时

![fig19](../figures/fig19_attack_pass_latency.png)

> 生成：`python scripts_dev/make_attack_figs.py`（读 `data/attack_results.json`）；
> 数据源：HTTP 38 条攻击的 `actual.elapsed_ms`。

**它说明什么**：左图显示失败不是均匀分布的——6 类里 4 类 100% 通过，偏差只在编码与类型两类；
右图把拒绝与放行放在同一对数尺度上：422 请求在 2~4 ms 返回（校验阶段就结束），编码类里真正被
放行（200）的几条要走完编码 + NB 预测，本机本次中位约 28 ms（最长 34 ms）；合法最长请求 35.9 ms、
50 KB 五字段探针 6.3 ms、1 MB 单字段 10.1 ms。也就是说"挡掉一条坏输入"通常比"算一条预测"便宜一个量级
（与 T6 的 1.2 ms vs 13.7 ms 同向）；网关若能在 body 体积层再早拦一层，成本还能继续降。

---

## 5. 图 19(b)：1 万行批量压力

![fig19b](../figures/fig19_attack_batch_stress.png)

> 生成同上；数据源：`BAT-ACC` / `BAT-06` / `BAT-11` / `BAT-12` 四组的 `wall_seconds`、
> `rss_peak_mb`、`n_lines`、`rejected`。

**它说明什么**：1 万行的墙钟由"固定启动 ~2.7 s + 单行 ~25 ms"主导，10% 坏行把总时间拉低约 25%
（267.32 → 200.51 s）而不是拉高；两组 RSS 峰值都是 147 MB 量级，和 9 行/30 行的小组几乎相同——**内存不随文件大小增长**，
4 GB 预算在 1 万行规模上有约 27 倍余量。对运维的直接含义：这个 CLI 可以放心用于抽检/小批量，
但 1 万行要约 4 分半，全量 445 万行仍应走向量化路径（与 interface.md §8.2 的结论一致）。

---

## 6. 发现清单（10 条，均不阻塞；F1/F2/F3 已修复，见 T8b；其余 7 条只记录未修）

严重度建议按"对下游使用的影响"给：**中** = 会让调用方拿到错误形状/被中断或放大资源风险；
**低** = 行为可辩护但与文档/跨通路不一致；**信息** = 契约缺口或需要文档补一句。

| # | 现象 | 复现输入 | 严重度 | 阻塞 |
| --- | --- | --- | --- | --- |
| F1 | GBK/非 UTF-8 输入文件让 `batch` 抛 `UnicodeDecodeError`：退出码 1（与"存在 rejected"撞车）、stderr 只有 traceback、输出文件被 `open("w")` 先截断为 0 字节，整批 0 行。**已修复，见 T8b**（打开输出前流式预检编码 → 退 3、输出不被触碰） | `data/attack_bench/in_ENC-19.jsonl`（GBK，含中文公司名）；`in_ENC-20.jsonl`（第 2 行含 `\xff`） | 中 | 否 |
| F2 | HTTP body 含非法 UTF-8 字节 → **400** + `{"detail": "There was an error parsing the body"}`（1 键/48 B），不是文档承诺的 422 + 13 键 `invalid_body`。**已修复，见 T8b**（拦 cause 为解码错的 400 → 422 + 13 键） | `POST /predict`，`--data-binary $'{"Product": "\xff"}'` | 中 | 否 |
| F3 | 未知字段：CLI batch 静默接受（`ok`、无 warnings），API 硬拒 422 `invalid_body`——同一 record 两条通路结论相反。**已修复，见 T8b**（CLI batch 同样拒 `invalid_body`，field 逐字一致） | 5 字段 + `"Bogus": "x"` | 低 | 否 |
| F4 | `NaN` / `Infinity` 字面量被 Python `json` 宽容接受，CLI 分别得到 `missing_value` / `invalid_type`，而非文档的 `invalid_json`；API 侧给 `invalid_body`，词表又不同 | `{"Product": NaN, ...}`、`{"Product": Infinity, ...}` | 低 | 否 |
| F5 | HTTP body 的 UTF-8 BOM 被静默接受（200 `ok`）；CLI 文件的 BOM 是文档明确支持的（§3.2），HTTP 侧未声明 | body 前加 `EF BB BF` | 信息 | 否 |
| F6 | 长度校验在 `strip` 之前：`State = 199 个空格 + "GA"`（strip 后合法）判 `too_long`；同一份代码判空却先 strip | `--state "（199 个空格）GA"`；HTTP 同值 | 低 | 否 |
| F7 | HTTP 无请求体体积上限：1,000,084 B 的 body 被完整读入后才 `too_long`（10.1 ms、RSS +4.2 MB）；50 KB 五字段同理（6.3 ms、+5.4 MB）。`FIELD_MAX_LEN=200` 只在解析后生效 | `Product` 为 1,000,000 字符的 JSON body | 中 | 否 |
| F8 | 零宽字符/emoji 公司名被当"新公司"放行：`EQUIFAX,\u200b INC.`、`ACME 😀 LLC` 都是 200 + `unseen_company=true`，与同名真公司无法区分（State 侧同类字符则 422，属有意不对称） | `Company="EQUIFAX,\u200b INC."` 等 5 种 | 低 | 否 |
| F9 | 重复 JSON 键静默取最后一个：body 里 `"Product"` 写两次，按后者（`Debt collection`，概率 0.8645 与单值完全一致）预测，无告警 | 两个 `"Product"` 键的 body | 信息 | 否 |
| F10 | 同一坏输入的 `errors[].code` 词表因 Provider 而异：非 object body = `invalid_record`（CLI）/ `invalid_body`（API）；非法 JSON = `invalid_json` / `invalid_body` | 对照 JSON 的 `STR-13` 与 `STR-01` | 信息 | 否 |

**每条的证据实例**（JSON 的 `attacks[].id`）：

- F1 → `ENC-19`、`ENC-20`（两条均 `consistent=false`：期望退出码 3，实际 1）→ **已修复，见 T8b**
- F2 → `ENC-10`（`consistent=false`：期望 422/13 键，实际 400/1 键）→ **已修复，见 T8b**
- F3 → `STR-06`（API 422 `invalid_body`）、`STR-12`（CLI `ok`）→ **已修复，见 T8b**

> **T15 状态补充**：上表 T8 的 10 条发现状态不变（F1/F2/F3 已修复见 T8b，其余 7 条仍只记录）；
> Z4 第二轮新增的 2 条发现 **Z4-F1 / Z4-F2 均为“已修复，见 T15”**（详见文首 T15 更新与
> `docs/verification/Z4_attack_round2.md` 发现清单状态列）。
- F4 → `TYP-05`、`TYP-06`（API）、`TYP-12`、`TYP-13`（CLI，均 `consistent=false`）
- F5 → `ENC-09`；F6 → `LEN-10`、`LEN-13`；F7 → `RES-01`、`RES-03`；
  F8 → `ENC-01/03/12/13`；F9 → `ENC-11`；F10 → `STR-01/13/14`

### 6.1 三条主要发现的补充说明

**F1（最严重，建议最先修）**：这不是"某一行坏了"，而是**整批不可用 + 输出被清空**。`cmd_batch`
在读取前就用 `"w"` 打开输出文件，随后 `_iter_input_lines` 的 `encoding="utf-8-sig"` 遇到非 UTF-8
字节直接抛 `UnicodeDecodeError`；`main()` 只接 `ServiceStartupError` 与 `OSError`，于是异常冒到
顶层，Python 以 1 退出——和"至少一条 rejected"同一个码，管道无法区分。GBK 文件在真实场景里很常见
（Excel/旧系统导出），修复前应把该输入视为"输入文件错误（3）"或逐行 `invalid_encoding`，并改成
临时文件 + 原子替换。

> **T8b 修复**：采用前一方向——`cmd_batch` 在 `open("w")` 之前调用流式的
> `preflight_input_encoding()` 验证**整文件** UTF-8（首行剥 BOM），失败打印一条带行号的
> `[输入错误]` 并返回 `3`；既然输出在预检通过前根本没打开，就不需要临时文件 + 原子替换。
> 没选"逐行记 rejected"是因为编码属于文件级 IO 属性，且那样会让坏文件退 `1`、继续与
> "存在 rejected"撞码。预检覆盖全文（不受 `--max-rows` 影响）：文本模式读文件会按缓冲区
> 预读，实测 `--max-rows 1` 也会撞见第 2 行坏字节，"只验前 N 行"没有稳定语义。

**F2**：异常发生在 Starlette 的 `Request.json()`（`UnicodeDecodeError` → `HTTPException(400)`），
没有进入 `RequestValidationError` 处理器，所以绕开了"422 + 13 键"的统一形状。调用方若按 13 键解析
会直接 `KeyError`。建议在异常处理器里把解码错误折成 `invalid_body`，或在 §10.4 明示 400 是第四种形状。

> **T8b 修复**：采纳前一建议。`create_app()` 接管 `starlette.HTTPException` 处理器，但**只**处理
> `status_code == 400` 且 `__cause__` 是 `UnicodeDecodeError` 的那一种（FastAPI 在
> `routing.py` 里 `raise ... from e` 保留了异常链），折成 `invalid_body` + 13 键；404/405 等
> 其他 HTTP 异常原样委托 FastAPI 默认处理器，已回归验证 `/no-such-endpoint` 仍是
> 404 + `{"detail": "Not Found"}`。错误 `detail` 只带解码器原话，不回显 body 原文。

**F3（T8b 修复）**：`cmd_batch` 在 `svc.predict()` 之前检查 record 的键集，5 个特征之外的键
逐条写成 `invalid_body` + 对应 `field`；错误码与字段值都和 API 的 `extra="forbid"` 逐字对齐，
由 `tests/test_t8b_fixes.py::test_cli_and_api_reject_unknown_field_with_same_code_and_field`
在同一条 record 上跨通路断言。`predict` 子命令本来只暴露 5 个选项，无需改动。

**F7**：单请求最大实测 1 MB body（未做更大，避免破坏性测试）：10.1 ms、RSS 增量 4.2 MB；50 KB
五字段为 6.3 ms / +5.4 MB。两点都说明体积只在解析阶段过一遍就被拒绝，但实测只到 1 MB，不能外推
更大体积的线性关系。服务定位是本地单用户，风险有限；一旦按 §10.8 的设想放到网关后面，body 上限
应成为网关的第一道规则。

---

## 7. 未明示实现选择（T8 自己定的口径）

1. **HTTP 攻击走真 uvicorn，而不是 TestClient**：原始字节 body、真实状态码/响应头只有真网络通路
   能给；`tests/test_robustness.py` 用 TestClient 做同一批断言的快速回归版（同一 ASGI app），
   两处不混用耗时数字（TestClient 含进程内开销，比真 HTTP 低）。
2. **行级攻击共用一个批处理进程**，退出码按组判定：因此行级记录里 `exit_code` 标
   `exit_code_scope="group"`，单条行不独立给退出码（否则 27 次进程启动约 80 s，纯浪费）。
3. **1 万行压力数据固定 seed=42、取 `train.parquet` 第一个 row group**，与 T5/T7 同源；不读
   `test.parquet`，不做全量（4.46 M 行按本次 26.7 ms/行约 33 小时，远超批处理定位）。
4. **非 UTF-8 文件的"期望退出码 3"是按 interface.md §4 推断**（文档只写"输入文件或参数错误"，
   未明示编码错误），已在 `expected.basis` 标注；这条推断不影响"实际行为不合理"的判断——崩溃 +
   截断输出本身就不是任何一档语义。
5. **文档未规定的 2 条（HTTP body 带 BOM、重复 JSON 键）标 `defined=false`**，只记录实际行为、
   不计通过率；不把"没规定"包装成"通过"。
6. **RSS 是 psutil 20 ms 采样的下界**，1 MB 请求的 +4.2 MB 不是峰值上限；没有做并发、10 MB+
   或 OOM 类破坏性测试（任务禁止）。
7. **10 KB 的 State 走 batch/HTTP，10 KB 的 Issue 也走 `predict` 参数**（`LEN-14`，总长未触
   Windows 32,767 字符的命令行上限），两条都验证了"超长被服务层拒绝而不是被 OS 截断"。
8. **一致性只比对预期键**（`status`、`errors[].code/field`、HTTP 码、退出码、行数、`unseen_company`），
   不比警告文案全文；文案逐字一致由既有 `tests/test_service.py` 守着，T8 不重复。
9. **HTTP 每条攻击重复 3 次、取耗时中位数**，并在攻击开始前用 3 条正常请求预热：首条请求会带
   ASGI/Pydantic 的一次性初始化（实测能把 422 的中位耗时从 15 ms 拉到 3 ms 量级），不预热就会把
   "首次调用成本"误读成"拒绝成本"。响应码/body 取最后一轮（确定性端点，三轮一致）。
10. **T8 当时不改被测代码**：`src/service.py` / `cli.py` / `api.py` 一行未动，10 条发现只记录；
    **T8b 已获单独审批修复 F1/F2/F3**（仅 `cli.py` / `api.py`，`service.py` 仍未动、阈值未动），
    其余 7 条继续只记录。T8 的攻击数字保持修复前快照，不回写。

---

## 8. 收尾证据

```text
$ python -m pytest tests/test_robustness.py -q
43 passed, 1 warning in 47.90s

$ python -m pytest tests/ -q
374 passed, 1 warning in 106.94s (0:01:46)     ← T8 当时

$ python -m pytest tests/test_t8b_fixes.py -q  ← T8b 新增（F1/F2/F3 回归）
10 passed, 1 warning in 16.08s

$ python -m pytest tests/ -q                   ← T8b 修复后全量
384 passed, 1 warning in 93.99s (0:01:33)

$ python -m pytest tests/test_t15_fixes.py -q  ← T15 新增（Z2-F1/Z2-F3/Z4-F1/Z4-F2 回归）
12 passed, 1 warning in 5.77s

$ python -m pytest tests/ -q                   ← T15 修复后本机全量
426 passed, 1 warning in 186.22s (0:03:06)

$ git clone -c core.autocrlf=true … && python -m pytest tests/ -q  ← T15 修复后新克隆（缺 gitignored 数据）
422 passed, 4 skipped, 1 warning in 178.60s (0:02:58)
```

- 攻击集：`python scripts_dev/attack_suite.py` → `data/attack_results.json`（89 条攻击 + 10 条发现，
  运行 534.1 s；压力数据 10,000 行，seed=42）
- T15 新克隆验证：`git ls-files --eol` 为 `132 i/lf w/lf`（无 `w/crlf`），模型卡 3,667 B、
  sha256 `51144ad6…f99700e`，与 `data/retrain_drill.json` 一致；4 条 skip 即 README「数据获取」
  列出的缺 `data/train.parquet` / `data/sample.csv` 用例（新克隆不含这两个 gitignored 文件）。
- 图：`python scripts_dev/make_attack_figs.py` → `figures/fig19_attack_pass_latency.png`、
  `figures/fig19_attack_batch_stress.png`
- 测试：`tests/test_robustness.py`（43 条，只固化"期望与实际一致"的用例；不一致的发现不写成测试）；
  `tests/test_t8b_fixes.py`（10 条，F1/F2/F3 修复后的契约 + 3 条"没误伤别的"守卫）
- CSV：`python scripts_dev/export_robustness_tables.py` →
  `data/robustness_tables/table1_attack_categories.csv`（§2 表 1，7 行数据）、
  `data/robustness_tables/table2_batch_stress.csv`（§3 表 2，10 行数据）；从本文 Markdown 表
  原样转换、不重算数字，上游事实源仍是 `data/attack_results.json`。
- 中间文件：`data/attack_bench/`（输入/输出 JSONL、uvicorn 日志，`data/` 已 gitignore）

### 8.1 限制（如实写）

- 攻击集是**单进程、串行**的：不做并发攻击（服务层本来就没有并发保证，见 interface.md §7.2/§10.8），
  因此"并发下的鲁棒性"没有证据，不能从本文推断。
- 资源探针只到 1 MB body / 50 KB 五字段；更大体积的耗时/内存是线性外推，未实测。
- 本机绝对耗时受机器状态影响（同输入今天复测比 T5 慢约 1.9 倍），文中所有毫秒数只作组内比较。
- HTTP 攻击覆盖的是 `POST /predict` 的 body 语义；`/health`、`/version` 的畸形请求（如错误方法）
  未纳入本次攻击集（它们不进入服务层）。
- 攻击只覆盖 5 个特征字段与两条 Provider 通路；模型本身的概率质量（分布漂移、校准）不在 T8 范围。
