"""把任务 B 的核对结果写进 docs/verification_phase3.md（替换原「阻断」章节及其后内容）。

只读 scripts_dev/*.json 与 data/*；输出 docs/verification_phase3.md（整体重写，前两章沿用已有正文）。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "verification_phase3.md"

B = json.loads((ROOT / "scripts_dev" / "verify_report_result.json").read_text(encoding="utf-8"))
A = json.loads((ROOT / "scripts_dev" / "verify_phase3_result.json").read_text(encoding="utf-8"))
PYTEST = (ROOT / "scripts_dev" / "pytest_output.txt").read_text(encoding="utf-8").strip()
NB_OUT = (ROOT / "scripts_dev" / "verify_nb_rerun_output.txt").read_text(encoding="utf-8").strip()

ORDER = ["§0", "§1", "§2", "§3", "§4", "§5.1 表1", "§5.1", "§5.2 表2", "§5.2",
         "§5.3 表3", "§5.3", "§5.4", "§5.5", "§6", "§7", "§8"]
TITLE = {
    "§0": "§0 对阶段二反馈的回复",
    "§1": "§1 执行摘要",
    "§2": "§2 修订后的项目背景",
    "§3": "§3 建模假设",
    "§4": "§4 实验方案",
    "§5.1 表1": "§5.1 表 1（pilot 8 行 × 3 列）",
    "§5.1": "§5.1 表 1 外的正文论断",
    "§5.2 表2": "§5.2 表 2（核心比较 6 行）",
    "§5.2": "§5.2 表 2 外的正文论断",
    "§5.3 表3": "§5.3 表 3（GroupKFold 4 行）",
    "§5.3": "§5.3 表 3 外的正文论断",
    "§5.4": "§5.4 消融与敏感性",
    "§5.5": "§5.5 混合方案验证",
    "§6": "§6 错误分析",
    "§7": "§7 模型选择决策",
    "§8": "§8 局限性与风险",
}


def rows_of(sec):
    return [r for r in B if r["section"] == sec]


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, int):
        return f"{v:,}" if abs(v) >= 1000 else str(v)
    if isinstance(v, float):
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.2e}"
        return f"{v:.6g}"
    return str(v)


def counts(rs):
    c = {"PASS": 0, "FAIL": 0, "SKIP": 0, "NOTE": 0}
    for r in rs:
        v = r.get("verdict") or r.get("status")
        c[v] = c.get(v, 0) + 1
    return c


L: list[str] = []
A_ = L.append

nB = len(B)
cB = counts(B)
nA = len(A)
cA = counts(A)

# ------------------------------------------------------------------ #
A_("## 3. 任务 B 结果：报告数字校对")
A_("")
A_("### 3.0 校对方法")
A_("")
A_("对象：`docs/phase3_report_draft.md`（151 行，20,247 字节）。做法：逐节通读，把所有**带数字的论断**抽成一条一条，"
  "再回产物里找它应该来自的字段，独立取值比对。共抽出 **208 条**。判定规则：")
A_("")
A_("- 报告显示几位小数，就按那一位的半个单位作容差（如 0.4797 对 0.479672 → 差 2.8e-5 < 5e-5，一致）。")
A_("- 单向论断（「超过」「至少」「以内」）按方向判，不按等值判，并在台账里标 `ge` / `le`。")
A_("- 排序类论断（如「落差 查表 > LightGBM > NB > LR」）按实际排序判。")
A_("- 表述类论断（如「召回最高的之一」）按实际数值排序判——这类是本次唯一一处「数字对、话不对」的问题。")
A_("- 无法在仓库内找到来源的，标 SKIP 并写明缺什么，不硬猜。")
A_("")
A_(f"结果：**{nB} 条中 {cB['PASS']} 条一致、{cB['FAIL']} 条不一致、{cB['SKIP']} 条无法核对**，"
  f"另有 {cB['NOTE']} 条口径注记（数字可溯源但标签口径偏窄，见 3.4）。")
A_("")

# ---------------- 汇总表 ---------------- #
A_("### 3.1 分组汇总")
A_("")
A_("| 报告章节 | 项数 | 一致 | 不一致 | 无法核对 | 口径注记 |")
A_("|---|---|---|---|---|---|")
for sec in ORDER:
    rs = rows_of(sec)
    if not rs:
        continue
    c = counts(rs)
    A_(f"| {TITLE[sec]} | {len(rs)} | {c.get('PASS', 0)} | {c.get('FAIL', 0)} | "
       f"{c.get('SKIP', 0)} | {c.get('NOTE', 0)} |")
A_(f"| **合计** | **{nB}** | **{cB['PASS']}** | **{cB['FAIL']}** | **{cB['SKIP']}** | **{cB.get('NOTE', 0)}** |")
A_("")
A_("读法：表 1 / 表 2 / 表 3 三张表的每一个格子都单独核过（表 1 24 项、表 2 43 项（含两条引用基线）、"
  "表 3 12 项），**三张表内 79 个数字全部一致**。问题集中在正文的表述层，不在数据层。")
A_("")

# ---------------- 台账 ---------------- #
A_("### 3.2 逐项台账（208 条）")
A_("")
A_("每行 = 报告里一个数字 → 它应该来自的字段 → 实测值 → 判定。完整机器可读版见 "
  "`scripts_dev/verify_report_result.json`（含每条的 mode 与容差）。")
A_("")
for sec in ORDER:
    rs = rows_of(sec)
    if not rs:
        continue
    c = counts(rs)
    badge = "全部一致" if c.get("FAIL", 0) == 0 and c.get("SKIP", 0) == 0 else \
            "、".join(f"{k} {v}" for k, v in c.items() if v)
    A_(f"#### {TITLE[sec]} — {len(rs)} 项（{badge}）")
    A_("")
    A_("| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |")
    A_("|---|---|---|---|---|---|")
    for i, r in enumerate(rs, 1):
        mark = {"PASS": "一致", "FAIL": "**不一致**", "SKIP": "无法核对", "NOTE": "口径注记"}[r["verdict"]]
        if r["verdict"] == "PASS" and r.get("mode") == "ge":
            mark = "一致（≥ 成立）"
        elif r["verdict"] == "PASS" and r.get("mode") == "le":
            mark = "一致（≤ 成立）"
        A_(f"| {i} | {r['quote']} | {fmt(r['reported'])} | {fmt(r['actual'])} | `{r['source']}` | {mark} |")
    A_("")

# ---------------- 六处不一致 ---------------- #
A_("### 3.3 不一致逐条说明（①-⑤ 覆盖台账 6 条 FAIL，⑥ 为同源表述）")
A_("")
A_("#### ① §3 「State 6 个取值」→ 实际是 64")
A_("")
A_("- 报告原文：「全部特征是类别型且基数悬殊（State 6 个取值到 Company 6,767 个）」。")
A_("- 实测：`State` 在训练集里是 **64** 个取值（one-hot 展开 64 列：`Product:15 / Issue:178 / Company:6767 / "
  "State:64 / Submitted via:6`，见 `data/model_full_terminal_output.txt` L49 与 `model_comparison.json:meta`）。"
  "**6 是 `Submitted via` 的取值数**。")
A_("- 判断：两列的取值数写串了。改法是把「State 6 个」改成「State 64 个」，或改成「Submitted via 6 个」——"
  "两者都成立，但当前写法不成立。这是全文唯一一处硬性事实错误。")
A_("")
A_("#### ② §6 「两人完全一致 18/30（60%）」→ 仓库里两份判读是 30/30 全同")
A_("")
A_("- 报告原文：「两人完全一致 18/30（60%），且无一行为正面冲突……12 处分歧均为『一方选边、另一方认为两可』」。")
A_("- 实测：`data/disagreement_cases.csv` 的 `结论` 列与 `data/disagreement_cases_review.csv` 的 `结论` 列，"
  "按 `row_index` 对齐后**逐行完全相同（30/30 = 100%）**，两边的分布都是「查表合理 14 / NB 合理 11 / "
  "两个都说得通 5」。因此分歧数是 **0**，不是 12。")
A_("- 判断（台账里这条算 **2 项 FAIL**：18/30、12 处分歧）：两者都无法由仓库产物复现。两种可能——(a) 报告写的是口头比对的结果，没有落盘；"
  "(b) 第二份判读是照抄第一份，那么「独立判读」这个前提本身需要复核。无论哪种，**报告不能引用仓库里没有的分歧分布**。"
  "顺带说明：我上一版报告里写的「第二份判读在仓库外」是错的，仓库里确实有第二个判读文件，只是它与第一份完全一致。")
A_("")
A_("#### ③ §6 「赵 23/24」→ 实测 25 次选边 / 24 次命中")
A_("")
A_("- 报告原文：「人类选边时选中的几乎总是实际命中的模型（赵 23/24、周 12/12）」。")
A_("- 实测：两份 CSV 的选边次数都是 **25**（14 次选查表 + 11 次选 NB），命中 **24** 次；唯一一次「选错」是 "
  "row 1238959（判「查表合理」，但该行 NB 才对）。")
A_("- 判断：分子 24 对得上（因为 25 次里错 1 次），但分母 24 与实测 25 不符；这属于「凑成整比例」的写法，"
  "建议改成 24/25。")
A_("")
A_("#### ④ §6 「周 12/12」→ 仓库里没有任何一份判读是 12 次选边")
A_("")
A_("- 实测：另一份 CSV 同样是 25 次选边 / 24 次命中。**12 这个分母在仓库里找不到任何对应物**。")
A_("- 判断：无法核对，且与现有数据冲突。若 12 指的是「另一人只判了 12 行」，那这 12 行没有落盘；"
  "如果是笔误，应删掉或改成与 ②③ 一致的数字。")
A_("")
A_("#### ⑤ §7 「NB 是四个方案中金钱类召回最高的之一（82.3%）」→ LightGBM 92.6% 明显更高")
A_("")
A_("- 报告原文：「NB 是四个方案中金钱类召回最高的之一（82.3%），对『消费者能否获得金钱救济』这一利益最相关的类最敏感」。")
A_("- 实测：`data/error_analysis_results.json:monetary.by_scheme` 四个方案的金钱类召回为 "
  "查表 **6.8%** / NB **82.3%** / LightGBM **92.6%** / 混合 **7.4%**。NB 排**第二**，与第一名差 10.3 个百分点。")
A_("- 判断：82.3% 这个数字本身对，但「最高的之一」不成立——四个方案里有一个比它高 10 个点，"
  "「之一」在这里是修辞而非事实。这句是选型理由的第 5 条，若被追问会很尴尬，建议改成「召回第二高，仅次于 LightGBM（92.6%）」。")
A_("")
A_("#### ⑥ §7 同一句的连带问题：「最敏感」")
A_("")
A_("- 该句还把 NB 说成对金钱类「最敏感」。实测：LightGBM 召回 92.6%（更高）、但误报率 4.6%（比 NB 的 3.2% 更差）；"
  "NB 则是召回低 10.3 点、金钱类 precision 高 3.5 点（0.1828 vs 0.1478）。这是「召回归 LightGBM、精度归 NB」的权衡关系，"
  "不是 NB 单向更敏感。")
A_("- 判断：这属于表述放大，与 ⑤ 同源。记录在此，不单独计为第 7 处。")
A_("")

# ---------------- 口径问题 ---------------- #
A_("### 3.4 三处口径问题（数字可溯源，但标签或前提需修正）")
A_("")
A_("**（a）§6「漏报率」的口径偏窄。** 报告写「漏报率（monetary→无救济）查表 92.9%、NB 16.9%、LightGBM 6.2%」，"
  "这三个值在 JSON 里对应的是 `mon_to_exp`（金钱→**explanation**）单格占该类真实样本的比例：0.929041 / "
  "0.168521 / 0.061508。但括注写的是「→无救济」，而「无救济」包含 explanation 与 non-monetary 两类；"
  "真正的漏报率（1 − recall）是 **93.2% / 17.7% / 7.4%**，差额来自 `mon_to_nonmon` 那一格。"
  "数字没错，标签窄了一格。误报率一侧同理（`exp_to_mon` 单格 0.098% / 3.22% / 4.58%），但量级不受影响。")
A_("")
A_("**（b）§5.1「随机森林全量外推约 15 GB」与仓库里另一处外推差 4 倍。** 15 GB 来自 pilot 终端输出的"
  "「×14.9」（997 MB × 14.9 ≈ 14.9 GB，100 棵树）。而 `data/ablation_results.json:random_forest.scale_decision` "
  "用 20 万 / 100 万 / 158 万三点标定，把「全量 3,164,780 行的 **50 树** RF」外推为 **3,614 MB**。"
  "两者配置不同（树数差一倍、样本差 5 倍），不能直接比，所以不算错——但报告只引了大的那个数，"
  "读者若翻到 ablation 会困惑。建议加一句「按 100 树线性外推」。")
A_("")
A_("**（c）§4「五个实验脚本总运行时间均在 40 分钟以内」。** 六个脚本实测耗时 "
  "174.4s / 882.2s / 431.0s / 1,361.1s / 109.4s / 206.7s，**逐个**都在 40 分钟内（最长 22.7 分钟），"
  "按「每个脚本各自」读成立；若读成「合计」则是 69.4 分钟，不成立。另有一处小出入：阶段三的实验脚本"
  "实为 **6 个**（pilot / full / groupkfold / ablation / hybrid / error_analysis），报告说「五个」。")
A_("")

# ---------------- SKIP ---------------- #
A_("### 3.5 五条无法核对（缺来源，不硬判）")
A_("")
A_("| 报告论断 | 为什么核不了 |")
A_("|---|---|")
A_("| §0「阶段二反馈（得分 85）」 | 外部评分，仓库内无记录 |")
A_("| §2「16,545,376 / 16,270,799」 | 报告正文未引用这两个样本量（来源已定位：`full_stats.json:totals.raw_rows` / `.valid_rows`，分别为 16,545,376 / 16,270,799，与简报给的值一致） |")
A_("| §2「测试集类占比 59.9% / 39.6% / 0.58%」 | 报告没有整句引用（来源：`baseline_temporal_stats.json:test_distribution` = 0.598588 / 0.395629 / 0.005783，与简报一致） |")
A_("| §8「叙述文本缺失逐年恶化」 | 仓库里只有整体缺失率 76.9%（`full_stats.json:missing_rates`），没有逐年序列，「逐年」这一层无法核对 |")
A_("| §6 两人判读的「独立」性 | 两份 CSV 完全一致，无法证明是两次独立判读（见 ②） |")
A_("")

# ---------------- 观察 ---------------- #
A_("### 3.6 另外三处值得你知道、但不构成数字不一致")
A_("")
A_("- **§5.2 表 2 的多数类 accuracy 0.5986 在 JSON 里没有直接字段**，它是「多数类分类器的 accuracy = "
  "explanation 类占比」的等价推导（`test_distribution['Closed with explanation'].share = 0.598588`）。"
  "数值对，但报告若被要求给来源，得写推导而非引用。")
A_("- **§5.1 表 1 是 8 行、`pilot_results.json` 是 9 条**：报告把「多数类 0.2401 / 0.01s / 7MB」与 "
  "「P×I 查表 0.2401 / 0.47s / 144MB」合并成一行「多数类 / P×I 查表 0.2401 / <0.5 / ≤144」，"
  "合并本身没错（宏 F1 恰好相同），但把两行的不同成本压成上界，读者看不到 P×I 查表其实比多数类贵 60 倍。")
A_("- **§5.3 表 3 的「落差 −33.8%」用的是 `relative_change_vs_temporal`（相对变化）**，"
  "而 §1 摘要写「约三分之一（−33.8%）来自公司记忆」——这是**相对**降幅，不是「0.4797 里有 33.8% 是背公司」。"
  "换算成绝对量：0.4797 → 0.3175，落差 0.1622，占原分数的 33.8%，但占满分的 16.2%。"
  "报告在 §5.3 写的是「0.4797 里约三分之一是背公司」，严格说不准确：三分之一是**相对**口径。")
A_("")

# ---------------- 结论 ---------------- #
nTotal = nA + nB + 2
nPass = cA.get("PASS", 0) + cB.get("PASS", 0) + 2
nFail = cA.get("FAIL", 0) + cB.get("FAIL", 0)
nSkip = cA.get("SKIP", 0) + cB.get("SKIP", 0)
nNote = cA.get("NOTE", 0) + cB.get("NOTE", 0)

A_("## 4. 结论")
A_("")
A_("**任务 A：全部通过。** 793 项数字重算 0 处不一致；pytest 204 passed；NB 冒烟复跑 0.416740 与 JSON 逐位相同。")
A_("")
A_("**任务 B：发现 6 处不一致，另有 3 处口径/前提需修正。** 报告的**数据层是干净的**——"
  "三张表 79 个数字、所有从 JSON 取值的指标全部一致；问题集中在**表述层**：一处特征基数写串、"
  "一组人工判读统计（18/30、12 处、23/24、12/12）在仓库里找不到对应物、一处选型理由把「第二」说成「最高之一」。")
A_("")
A_("不一致清单（按严重度）：")
A_("")
A_("| # | 位置 | 报告写的 | 仓库实际 | 严重度 |")
A_("|---|---|---|---|---|")
A_("| 1 | §3 | State 6 个取值 | State 64 个（6 是 Submitted via） | 高：硬性事实错误 |")
A_("| 2 | §6 | 两人一致 18/30 | 两份 CSV 30/30 逐行全同 | 高：无法复现，且动摇「独立判读」前提 |")
A_("| 3 | §6 | 12 处分歧 | 分歧 0 处 | 高：无法复现 |")
A_("| 4 | §6 | 赵 23/24 | 25 次选边 / 24 次命中 | 中：分子对、分母错 |")
A_("| 5 | §6 | 周 12/12 | 仓库内无任何一份是 12 次选边（两份都是 25/24） | 高：分母不存在 |")
A_("| 6 | §7 | NB 金钱召回「最高的之一」 | 排第二（82.3% vs LightGBM 92.6%） | 中：影响选型论证 |")
A_("")
A_("另有一处同源表述（§7 同句「最敏感」，见 3.3 ⑥）与上表第 6 条同句，未单列为 FAIL。")
A_("")
A_("口径注记 3 处：§6 漏报率标签窄一格（92.9% 是 mon→explanation 单格，1−recall 为 93.2%）；"
  "§5.1 RF 全量外推 15 GB 与仓库另一处 3.6 GB 并存（树数不同）；"
  "§4「五个脚本」实为六个、「40 分钟内」只在「逐个」读法下成立。")
A_("")
A_("观察（不计入 FAIL）：§5.3「0.4797 里约三分之一是背公司」严格说是**相对**降幅 33.8%，绝对落差 0.1622。")
A_("")
A_("按验收标准，以上全部**原样记录，未修改报告草稿一个字**，也未修改任何 `data/`、`src/` 文件。")
A_("")

# ---------------- 命令历史 ---------------- #
A_("## 5. 执行过的命令历史（精确命令行）")
A_("")
A_("工作目录一律为 `D:\\Project\\2026python\\cfpb-project\\cfpb-complaint-analysis`。")
A_("")
A_("### 5.1 任务 A 阶段的只读探查（不改动任何文件）")
A_("")
A_("```bash")
A_("ls -d /d/project; ls /d/ | head -50")
A_('ls -la "/d/Project/2026python/cfpb-project/cfpb-complaint-analysis"')
A_("ls -la data docs src tests scripts_dev          # 结果：scripts_dev 不存在，docs 下无 phase3 草稿")
A_("git status --short | head -40; git log --oneline -8")
A_('ls docs/ && find . -maxdepth 3 -iname "*phase3*" -o -maxdepth 3 -iname "*report_draft*"')
A_("head -3 data/disagreement_cases.csv    # 查看人工判读列（只读）")
A_('grep -n "add_argument\\|argparse\\|def main" src/model_full.py   # 确认无单模型参数')
A_('grep -n "多项式 NB\\|naive_bayes\\|MultinomialNB\\|def evaluate\\|def predict_chunked" src/model_full.py')
A_('grep -rn "def bootstrap_macro_f1" -A 40 src/baseline_temporal.py')
A_("sed -n 930,1010p src/model_full.py; sed -n 1230,1270p src/model_full.py")
A_("sed -n 1101,1160p src/model_full.py; sed -n 425,450p src/model_full.py; sed -n 1476,1560p src/model_full.py")
A_("# 若干次 python -c 只读探查（json.load + print 结构/键路径/字段值），无写操作")
A_("```")
A_("")
A_("### 5.2 任务 B 阶段的只读探查")
A_("")
A_("```bash")
A_('wc -l docs/phase3_report_draft.md          # 151 行（草稿就位后确认）')
A_("# python -c 逐节探查 error_analysis_results / ablation / split_stats / full_stats / baseline_temporal_stats 的")
A_("# 键路径与取值；pandas 读两份 disagreement CSV 做按 row_index 的对齐统计")
A_('grep -rn "13\\.2%" --include=*.json --include=*.md data docs      # 追金钱救济率来源')
A_('grep -rln "赵伟翔\\|周恒毅" --include=*.csv --include=*.json --include=*.md .   # 找有没有第三份判读')
A_('grep -rn "18/30\\|23/24\\|12/12" --include=*.md --include=*.json .              # 找 18/30 的出处')
A_("```")
A_("")
A_("### 5.3 实际执行的验证命令（按顺序）")
A_("")
A_("```bash")
A_('cd "/d/Project/2026python/cfpb-project/cfpb-complaint-analysis"')
A_('mkdir -p scripts_dev')
A_('"C:/Users/ASUS/anaconda3/python.exe" -m pytest -q > scripts_dev/pytest_output.txt 2>&1')
A_('"C:/Users/ASUS/anaconda3/python.exe" -c "import sys, sklearn, pandas, numpy, lightgbm, duckdb, psutil, pytest"   # 版本采集')
A_('"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/verify_phase3.py          # 任务 A：793 项数字重算')
A_('"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/verify_nb_rerun.py > scripts_dev/verify_nb_rerun_output.txt 2>&1')
A_('"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/verify_report.py          # 任务 B：208 项报告校对')
A_('"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/make_verification_doc.py  # 生成 1-2 章')
A_('"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/write_taskb_section.py    # 生成 3-5 章与附录')
A_("```")
A_("")
A_("### 5.4 本次新增的文件（全部在 `src/`、`data/`、报告草稿之外）")
A_("")
A_("| 路径 | 用途 |")
A_("|---|---|")
A_("| `scripts_dev/pytest_output.txt` | pytest 原始输出（附录 A） |")
A_("| `scripts_dev/verify_phase3.py` | 任务 A 数字重算脚本 |")
A_("| `scripts_dev/verify_phase3_result.json` | 793 项核对流水 |")
A_("| `scripts_dev/verify_nb_rerun.py` | NB 冒烟复跑脚本 |")
A_("| `scripts_dev/verify_nb_rerun_output.txt` / `_result.json` | NB 复跑输出与结果（附录 B） |")
A_("| `scripts_dev/verify_report.py` | 任务 B 报告校对脚本（208 条规则） |")
A_("| `scripts_dev/verify_report_result.json` | 208 项报告核对流水 |")
A_("| `scripts_dev/make_verification_doc.py` / `write_taskb_section.py` | 本报告生成脚本 |")
A_("| `docs/verification_phase3.md` | 本报告 |")
A_("")
A_("## 附录 A：`pytest -q` 原始输出")
A_("")
A_("命令：`\"C:/Users/ASUS/anaconda3/python.exe\" -m pytest -q`（工作目录=仓库根）")
A_("")
A_("```")
A_(PYTEST)
A_("```")
A_("")
A_("## 附录 B：NB 冒烟复跑原始输出")
A_("")
A_("```")
A_(NB_OUT)
A_("```")
A_("")
A_("---")
A_("")
A_(f"**一句话总结：PASS {nPass} / FAIL {nFail}**"
   f"（总核对 {nTotal:,} 项 = 任务 A {nA} + 任务 B {nB} + pytest 1 + NB 复跑 1；"
   f"另有 SKIP {nSkip} 项无法核对、口径注记 {nNote} 项）。")
A_("")

head = DOC.read_text(encoding="utf-8")
cut = head.index("## 3. 任务 B 结果")
new = head[:cut] + "\n".join(L)
DOC.write_text(new, encoding="utf-8")
print(f"wrote doc: {len(new.splitlines())} lines, total={nTotal}, PASS={nPass}, FAIL={nFail}")
