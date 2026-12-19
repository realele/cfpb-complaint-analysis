# 失败模式与检测证据对照（T13 定稿）

> 本文是 README 文档索引中 `failure_modes` 条目的落点，把「系统会遇到哪些失败 / 退化」与
> **T8 鲁棒性攻击集**、**T9 系统级评估**的实际产出逐条对上。只引用既有证据，不产生新数字；
> 数据来源 `data/attack_results.json`、`data/system_eval.json`、`docs/robustness.md`、
> `docs/system_eval.md`。`docs/failure_modes.md` 此前不存在，T13 按 README 索引要求新建。

## 1. 读到什么

| 失败模式 | 触发条件 | 系统行为（实际） | 检测方法 | 证据位置 |
| --- | --- | --- | --- | --- |
| 缺字段 | record 少 5 特征之一 | `rejected` / `missing_field`，CLI 退出 1 / API 422 | T8 结构畸形攻击 18/18 一致；T12 S3a 双通路复现 | `data/attack_results.json`；`docs/robustness.md` §2；`docs/demo.md` §3a |
| 非法 State 形态 | `State="@@@ILLEGAL"`（数字/符号/非 ASCII） | `rejected` / `invalid_format`（"未见但合法"如 ZZ 只打标记不拒） | T8 `structure` 类；T4 草稿 T4-① 的 6 条非法形态用例 | `docs/robustness.md` §2；`docs/decision_log.md` 草稿 T4-① |
| 非 UTF-8 输入文件 | GBK 字节 / 行内 `\xff` | batch 退出码 3、整批未处理、`--output` 未被打开或截断（T8b F1 修复） | T8 编码类 3 条不一致 → F1；T12 S3b 字节比对哨兵 | `data/attack_bench/in_ENC-19/20.jsonl`；`docs/robustness.md` §6 F1；`demo/logs/s3b_batch_bad_encoding.txt` |
| HTTP body 非法 UTF-8 | `--data-binary` 含 `\xff` | 422 + 13 键 `invalid_body`（T8b F2 修复，原为 400 + 1 键） | T8 `ENC-10` 不一致 → F2；T8b 回归 10 用例 | `docs/robustness.md` §6 F2；`tests/test_t8b_fixes.py` |
| 未知字段 | 5 特征外多一个键 | CLI batch 与 API 均拒 `invalid_body`（T8b F3 修复，原 CLI 静默） | T8 `STR-06`/`STR-12` → F3 | `docs/robustness.md` §6 F3 |
| 低置信度 | `max_p < τ=0.55` | `status=warning`（仍是 200 / 退出 0）、`needs_review=true`；T9 实测触发率 14.19% | T7 标定 + T9 在 2 万行上核对触发率（与口径 A/B 差 −0.25pp / +0.10pp） | `data/tau_calibration.json`；`data/system_eval.json` → `tau_validation`；`docs/system_eval.md` |
| 未见取值 | 公司/产品/州不在训练词表 | `unseen_value`/`unseen_company=true` + warnings，照常预测（one-hot 全 0） | T12 S2 演示（未见公司）；T8 零宽字符公司 F8 记录 | `docs/demo.md` §2；`docs/robustness.md` §6 F8 |
| monetary 误报 | 预测类 = monetary relief | 强制披露 precision≈0.18 随结果返回，与置信度无关 | T8 109 行 monetary 全带披露（§7.5）；T12 S2 披露文案 | `docs/interface.md` §7.5；`docs/demo.md` §2 |
| 启动期错配 | 产物缺失/格式不符/sklearn 版本 ≠ 卡片 | 拒绝启动，CLI 退 2 / uvicorn 退 3，不降级 | T8 架构断言 + T9 cold start；T4 草稿 T4-⑥ | `docs/decision_log.md` 草稿 T4-⑥；`tests/test_api.py` |
| 退化（跨年） | 测试集年份 2024→2026 | macro F1 单调下降（逐年退化证据，触发 T10 重训漂移信号） | 阶段三审计按年分组；T10 漂移触发条件引用 | `docs/decision_log.md` 草稿 T10-①；`data/error_analysis_results.json` |

## 2. 检测方法列 ↔ T8/T9 实际产出的对应核对

逐项核对上表「检测方法」列引用的编号/数字是否能在 T8/T9 产出里找到：

| 引用 | T8/T9 产出中的落点 | 一致？ |
| --- | --- | --- |
| 攻击 89 条 / 82 一致 / 5 不一致 / 2 未规定 / 94.2% | `data/attack_results.json` summary；`docs/robustness.md` 表 1 合计行 | ✅ |
| F1 ↔ `in_ENC-19.jsonl` / `in_ENC-20.jsonl` | `data/attack_bench/` 两文件存在；`docs/robustness.md` §6 F1 | ✅ |
| F2 ↔ `ENC-10` | `docs/robustness.md` §6 映射 `ENC-10 → F2` | ✅ |
| F3 ↔ `STR-06` / `STR-12` | `docs/robustness.md` §6 映射两实例 → F3 | ✅ |
| warning 触发率 14.19%（T9） | `data/system_eval.json` → `tau_validation.measured_trigger_rate_pct=14.19` | ✅ |
| T9 与口径 A/B 差 −0.25pp / +0.10pp | `data/system_eval.json` → `tau_validation.comparisons`；`docs/system_eval.md` | ✅ |
| 13 键恒定 / 422 + 13 键 | `docs/interface.md` §5；`tests/test_api.py` schema 断言 | ✅ |
| 逐年退化 0.5310→0.4831→0.4158 | `docs/decision_log.md` 草稿 T10-①（引用阶段三按年 F1） | ✅ |

结论：上表「检测方法」列每一项都能在 T8/T9 的实际产出文件中定位，无悬空引用。

## 3. 未明示实现选择

1. T8 的「发现」是问题条目（10 条），攻击「不一致」是实例（5 条），两者计数单位不同；本文按
   `robustness.md` 的口径分开写，不相加。
2. monetary 披露的 precision≈0.18 是阶段三测试集历史值（`data/model_comparison.json`），常量文案
   固定它；T9 的 2023 切片不重算该数，本文只引用不更新。
3. 本文只覆盖**部署/在线**失败模式；训练侧（数据质量、类别不平衡）属于阶段二/三文档范围。
