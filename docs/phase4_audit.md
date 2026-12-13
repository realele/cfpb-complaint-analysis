# 阶段四开工体检（T1）审计报告

- 审计时间：2026-12-12 23:09 起（本地时间），执行人：WorkBuddy（受委托执行）
- 仓库：`D:\project\2026python\cfpb-project\cfpb-complaint-analysis`
- 解释器：`C:\Users\ASUS\anaconda3\python.exe`
- 审计范围声明：**只核实、只记录**。除本文件（`docs/phase4_audit.md`）外，未新增、未修改、未删除任何仓库文件；未改动 `src/`、`tests/`、`requirements.txt`、`data/model_comparison.json`。NB 复跑的输出被重定向到仓库外的临时路径 `C:\Users\ASUS\AppData\Local\Temp\phase4_nb_rerun.json`，临时脚本以 stdin 方式执行，不落盘。

结论先行：**测试全绿（204 passed）、NB 指标可逐位复现（macro F1 0.41674）、仓库干净；但环境声明与实际不一致 2 项、无任何序列化模型产物、`cleaning` 无法直接用于单条在线预处理、`model_full` 无单模型开关。** 详见第 7 节。

---

## 1. Git 状态与远程一致性

### 1.1 本地状态

命令：

```bash
git log --oneline -3
git status -s
git tag -l
```

输出：

```
3e5e464 phase3: comparative modeling study (report + verification + figures)
3f23ad3 Update README.md
b2707e0 Add EDA figures, temporal baselines and analysis scripts
---STATUS---
---TAGS---
phase-1-submission
phase-2-submission
phase-3-submission
```

- HEAD = `3e5e464`，工作区 `git status -s` 输出为空 → 审计开始时**干净**。
- 三个阶段标签齐备。

### 1.2 远程对比

命令：

```bash
git remote -v
git fetch origin          # 无输出，退出码 0（本地已是最新，无新引用）
git rev-parse phase-3-submission
git ls-remote origin "refs/tags/phase-3-submission*" "refs/heads/*"
git branch -vv
```

输出：

```
origin	https://github.com/realele/cfpb-complaint-analysis.git (fetch)
origin	https://github.com/realele/cfpb-complaint-analysis.git (push)
---FETCH---
exit=0
LOCAL_TAG=ac993ea63b236a5365b23a0efd7920456c3e076e
LOCAL_TAG_SHORT=ac993ea
---LS-REMOTE---
3e5e464d1b85c49a9284f0f47d033b545924e63f	refs/heads/main
ac993ea63b236a5365b23a0efd7920456c3e076e	refs/tags/phase-3-submission
3e5e464d1b85c49a9284f0f47d033b545924e63f	refs/tags/phase-3-submission^{}
---LOCAL-BRANCH---
  backup/t31-docs a4fc7ff Fix LinearSVC non-monetary figure in pilot docs: recall 0.09, not 0.13
* main            3e5e464 [origin/main] phase3: comparative modeling study (report + verification + figures)
---ORIGIN-MAIN---
3e5e464d1b85c49a9284f0f47d033b545924e63f
```

结论：

| 项 | 本地 | 远程 | 一致 |
|---|---|---|---|
| `phase-3-submission`（标签对象） | `ac993ea63b236a5365b23a0efd7920456c3e076e` | `ac993ea63b236a5365b23a0efd7920456c3e076e` | 是 |
| 标签指向的提交（`^{}`） | `3e5e464` | `3e5e464` | 是 |
| `main` | `3e5e464` | `3e5e464` | 是 |

**结论：本地 `phase-3-submission` 与 GitHub remote 完全一致（同一标签对象、同一提交），且 `main` 与 `origin/main` 同步；`git fetch origin` 无新引用，无本地未推送提交（`git status -s` 亦显示无 ahead/behind 提示）。** 存在一个非默认分支 `backup/t31-docs`（`a4fc7ff`），与本次审计无关，仅记录。

---

## 2. 环境核对

命令：

```bash
C:/Users/ASUS/anaconda3/python.exe -V
C:/Users/ASUS/anaconda3/python.exe -m pip list | grep -Ei "scikit-learn|lightgbm|duckdb|pandas|pyarrow|pytest|numpy"
```

输出：

```
Python 3.13.9
duckdb                            2.0.0
lightgbm                          4.7.0
numpy                             2.3.5
pandas                            2.3.3
pyarrow                           21.0.0
pytest                            8.4.2
scikit-learn                      1.7.2
scipy                             1.16.3
```

逐条比对 `requirements.txt`（9 条，全部用 `importlib.metadata.version()` 读取，避免手工誊写出错）。补测两项未进入上一条 grep 的包：

```bash
C:/Users/ASUS/anaconda3/python.exe -m pip list | grep -Ei "matplotlib|psutil"
```

```
matplotlib                        3.10.6
matplotlib-inline                 0.2.1
psutil                            7.0.0
```

逐条比对结果：

```
包             requirements    已安装             结论
pandas        2.3.3           2.3.3           一致
numpy         2.3.5           2.3.5           一致
duckdb        2.0.0           2.0.0           一致
scikit-learn  1.7.2           1.7.2           一致
pyarrow       26.0.1          21.0.0          不一致
matplotlib    3.11.2          3.10.6          不一致
pytest        8.4.2           8.4.2           一致
psutil        7.0.0           7.0.0           一致
lightgbm      4.7.0           4.7.0           一致
```

不一致项（2 条）：

| 包 | requirements.txt 声明 | 实际安装 | 影响面 |
|---|---|---|---|
| `pyarrow` | `26.0.1` | `21.0.0`（低 5 个 minor） | parquet 读写/压缩实现；现有 `train.parquet`/`test.parquet` 已固化，读侧不受影响，但"按 requirements 重建环境"无法在本机原样复现 |
| `matplotlib` | `3.11.2` | `3.10.6` | 仅出图（`figures/`），不影响模型与指标 |

说明：`scipy`、`joblib` 等为 sklearn 传递依赖，未在 `requirements.txt` 中声明，属正常；`psutil`、`lightgbm` 均按声明版本安装，`model_full.py` 的 `try/except ImportError` 兜底（lightgbm 缺失会标 SKIPPED）在本次环境中不会触发。

---

## 3. 测试基线

命令：

```bash
C:/Users/ASUS/anaconda3/python.exe -m pytest tests/ -q
```

输出（完整，含进度条）：

```
........................................................................ [ 35%]
........................................................................ [ 70%]
............................................................             [100%]
204 passed in 11.02s
```

| 指标 | 数值 |
|---|---|
| 收集/总数 | 204 |
| 通过 | 204 |
| 失败 / 错误 / 跳过 | 0 / 0 / 0 |
| 耗时 | 11.02 s |

覆盖文件：`tests/` 下 11 个模块（`test_prototype`、`test_split_temporal`、`test_baseline_temporal`、`test_eda`、`test_aggregate_full`、`test_model_pilot`、`test_model_full`、`test_model_groupkfold`、`test_model_ablation`、`test_model_hybrid`、`test_model_error_analysis`）。全部在默认参数下运行，未加 `-m` 过滤、未跳过任何测试。**无失败，无需贴失败摘要，也未尝试修复。**

---

## 4. MultinomialNB 训练复跑与计时

### 4.1 正式运行入口在哪

- 模块入口：`src/model_full.py:1803` → `if __name__ == "__main__": raise SystemExit(main())`；`main()` 定义在 `src/model_full.py:1476`。
- CLI 参数只有 5 个（`src/model_full.py:1485-1490`）：`--train`、`--test`、`--output`、`--seed`、`--chunk`。**没有 `--models` / `--only` 之类的单模型选择开关。**
- NB 的最终拟合点：`fit_final_one_hot()`（`src/model_full.py:937`），内部 L968 `nb_model = MultinomialNB(alpha=alpha_nb)`；它与逻辑回归**共用同一份全量 one-hot 稀疏矩阵**（L953 `X = encoder.transform(...)`，一次构建、两个模型共享，为省内存）。
- NB 的测试集评估点：`evaluate_on_test()` 的 `[4/4]` 段（`src/model_full.py:1243-1263`）；**`evaluate_on_test` 是全脚本唯一读 `test.parquet` 的地方**，四个模型共用这一次读取。

因此"单独复跑 NB"在 CLI 层面不存在；能真正走通的两条路是：(A) 跑完整 `main()`（4 个模型全程）；(B) 不改代码，直接调用模块内既有函数（`fit_one_hot` / `encode_labels_fast` / `MultinomialNB.fit` / `predict_codes_one_hot` / `metrics_from_codes`）。本次两条都做了，以 (A) 为准、(B) 用于交叉验证与快速计时。

### 4.2 (A) 正式入口全流程复跑（官方口径）

实际命令（`--output` 指向仓库外临时路径，避免覆盖被 git 跟踪的 `data/model_comparison.json`）：

```bash
C:/Users/ASUS/anaconda3/python.exe src/model_full.py \
  --output "C:/Users/ASUS/AppData/Local/Temp/phase4_nb_rerun.json"
```

关键终端片段（原文摘录，行号为该次运行日志行号）：

```
[4/8] 调参：MultinomialNB（alpha ∈ [0.1, 1.0]）
      alpha=0.1  → macro F1 0.5354（F1(mon) 0.3264，  0.3s）
      alpha=1    → macro F1 0.5353（F1(mon) 0.3266，  0.3s）

  [2/3] 逻辑回归 + MultinomialNB（共用一份全量 one-hot）
  one-hot 编码器：5 个特征 → 7,030 列（Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6）
  逻辑回归：7,030 列稀疏（22.3M 非零元），153.6s，289 轮
  多项式 NB：alpha=0.1，0.5s

  [4/4] MultinomialNB（alpha=0.1）
        → macro F1 0.4167 [0.4160, 0.4175]

  MultinomialNB(alpha=0.1)  本任务       0.4167  [0.4160, 0.4175]   0.4754       0.4756   0.2992  +0.1671  -0.0629

  模型                      拟合行数   训练(s)  预测(s)  峰值RSS(MB)  增量(MB)
  MultinomialNB(alpha=0.1)  4,456,111      0.5     17.1          605       230

  进程内存峰值 1,418 MB / 预算 4096 MB → 达标
  总用时 14.9 分钟（目标 < 60 分钟）
  进程内存峰值 1,418 MB（预算 4 GB → 达标）
  总用时 896.3s（14.9 分钟，目标 < 60 分钟）
```

计时与内存（官方口径）：

| 项 | 本次复跑 | 阶段三记录（`data/model_full_terminal_output.txt`） |
|---|---|---|
| NB 全量拟合耗时（4,456,111 行） | **0.5 s** | 0.4 s |
| NB 测试集预测耗时（11,160,958 行，分块 100 万） | **17.1 s** | 16.7 s |
| NB 拟合+预测阶段峰值 RSS | **605 MB**（增量 230 MB） | 606 MB（增量 227 MB） |
| 全流程进程峰值 RSS | **1,418 MB** | 1,391 MB |
| 全流程总用时 | **896.3 s（14.9 min）** | 14.7 min |

阶段三原始记录（`data/model_full_terminal_output.txt` L135-137、L174、L181 摘录）：

```
  MultinomialNB(alpha=0.1)  4,456,111      0.4     16.7          606       227
  进程内存峰值 1,391 MB / 预算 4096 MB → 达标
  总用时 14.7 分钟（目标 < 60 分钟）
  ...全程峰值 RSS 1,391 MB（预算 4 GB），总用时 14.7 分钟。
```

峰值内存口径：`model_pilot.ResourceProbe` 后台线程按 50 ms 采样 RSS（与 T3.1 pilot 同一实现），非 `tracemalloc` 的 Python 分配量；上表的 605 MB / 1,418 MB 均为此口径。

指标是否与 `data/model_comparison.json` 中 NB 的宏 F1 = 0.4167 一致——逐字段机器比对（读两份 JSON 直接 diff，不靠肉眼）：

```
字段                         阶段三JSON        本次复跑
macro_f1                   0.41674        0.41674
accuracy                   0.472682       0.472682
f1_explanation             0.475395       0.475395
f1_non_monetary            0.475583       0.475583
f1_monetary                0.299242       0.299242
ci_lo                      0.416049       0.416049
ci_hi                      0.417451       0.417451
train_seconds              0.4            0.46
predict_seconds            16.662         17.117
memory_delta_mb            226.9          229.5
per_class 阶段三: {"Closed with explanation": 0.475395, "Closed with non-monetary relief": 0.475583, "Closed with monetary relief": 0.299242}
per_class 复跑  : {"Closed with explanation": 0.475395, "Closed with non-monetary relief": 0.475583, "Closed with monetary relief": 0.299242}
混淆矩阵相同: True
```

**结论：指标完全一致（含 3 个分类 F1、accuracy、Bootstrap CI、混淆矩阵逐格相同，`confusion_matrix == True`）；只有计时字段有毫秒级差异（0.4→0.46 s、16.662→17.117 s），属机器负载波动，不是实现漂移。NB 的随机性为零（`MultinomialNB` 无 `random_state` 参数），这是它能逐位复现的根本原因。**

### 4.3 (B) 快速交叉验证（不走全流程，25 秒）

同一台机器、同一解释器，以 stdin 方式（不落盘、不新建文件）直接调用 `src/model_full.py` 的既有函数：`load_parquet` → `guard_final_fit` → `encode_labels_fast` → `fit_one_hot` → `MultinomialNB(alpha=0.1).fit` → `predict_codes_one_hot` → `metrics_from_codes(n_boot=0)`，峰值用独立线程每 200 ms 采样 `psutil` RSS。

```
[A] 读训练集
  读入 train：train.parquet，4,456,111 行 × 7 列，0.2s，内存 243 MB
[A] guard: {"n_fit_rows": 4456111, "fit_date_min": "2011-12-01", "fit_date_max": "2023-12-31", "train_cutoff": "2023-12-31", "leakage_check": "PASS"}
[A] 标签编码: {'Closed with explanation': 3241587, 'Closed with non-monetary relief': 1067875, 'Closed with monetary relief': 146649}
[B] 全量 one-hot
  one-hot 编码器：5 个特征 → 7,030 列（Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6）
[B] X=(4456111, 7030), nnz=22.28M, encode=5.2s, rss=440MB
[C] MultinomialNB(alpha=0.1) 全量拟合
[C] fit_seconds=0.48
[D] 读测试集并分块预测
  读入 test：test.parquet，11,160,958 行 × 7 列，0.3s，内存 342 MB
[D] n_test = 11160958
[D] 测试集最早日期: 2024-01-01 00:00:00
[D] predict_seconds=18.69
[E] NB 复跑指标: {
  "macro_f1": 0.41674,
  "accuracy": 0.472682,
  "f1_explanation": 0.475395,
  "f1_non_monetary": 0.475583,
  "f1_monetary": 0.299242,
  "n_rows": 11160958
}
[E] 混淆矩阵: [[2656364, 3809102, 215350], [1827352, 2566076, 22170], [10877, 520, 53147]]
[Z] 全程 wall=25.4s，进程峰值 RSS=848 MB
```

- 该路径与 (A) 的 macro F1、accuracy、三类 F1、混淆矩阵**完全一致**；(A) 与 (B) 的计时差异来自冷/热缓存与后台任务干扰。
- 该路径的峰值 848 MB 是"只做 NB"的最小资源画像；4 GB 预算余量约 3.2 GB。
- 该路径**不是正式入口**，仅为审计交叉验证；阶段四若要"定期重训"，仍需在 `model_full.py` 里补一个单模型开关（本次范围不允许建实现文件，故只记录需求）。

### 4.4 合规定性

- 没有修改任何代码；没有新建实现文件；没有覆盖 `data/model_comparison.json`（其 mtime 仍为 `Nov 29 01:16`）。
- 代价：本次审计**第 3 次使用了 test.parquet**（阶段三声明使用 2 次：正式评估 + 收官确认/错误分析）。此事实必须进阶段四文档，否则"测试集只用一次/两次"的协议叙述会失真。

---

## 5. 清洗契约确认（`src/cleaning.py`，唯一实现）

### 5.1 函数签名

| 位置 | 签名 | 作用 |
|---|---|---|
| L139 | `clean_data(df: pd.DataFrame, *, dedupe: bool = True, label: str = "") -> tuple[pd.DataFrame, pd.DataFrame]` | 主清洗流程，返回 (清洗后 df, Product 合并映射表) |
| L105 | `normalize_product(series: pd.Series) -> tuple[pd.Series, pd.DataFrame]` | Product 旧命名归并，返回 (归一化列, 映射表) |
| L84 | `require_columns(df, columns: list[str], where: str) -> None` | 缺列抛 `ValueError` |
| L93 | `require_not_empty(df, where: str) -> None` | 空表/非 DataFrame 抛错 |

调用方（`grep` 证据）：`src/split_temporal.py:44,236`（唯一真正调用 `clean_data` 的生产路径）、`src/prototype.py:32,261`（样本原型）、`tests/test_prototype.py`、`tests/test_split_temporal.py`。其余 6 个建模脚本**只 import 常量**（`FEATURES` / `TARGET` / `TARGET_CLASSES`），不 import `clean_data` —— 因为 `train.parquet` / `test.parquet` 已是清洗后产物，建模与清洗之间是**文件级耦合**，不是函数级。

### 5.2 输入需要哪些原始列

`REQUIRED_COLUMNS`（L42）= 目标列 + ID 列 + 5 个特征列，共 7 列，缺一即 `ValueError`：

```
["Complaint ID", "Company response to consumer", "Product", "Issue", "Company", "State", "Submitted via"]
```

`Date received` **不在**必需列中，但 `split_temporal.load_raw()` 会带上（落盘列 `MODEL_COLUMNS` = `["Complaint ID", "Date received"] + FEATURES + [TARGET]`），清洗本身不动它。

### 5.3 输出哪些列

- 输出 DataFrame：**列集合与输入相同**（不发散、不加列、不删列，`out = df[keep]` 后仅就地改写 `Product` / `State` / `Submitted via` 三列），行数为"三主类筛选 → 去重"后的子集。
- 第二返回值：Product 合并映射表，列固定为 `["原名称", "归一化后", "影响行数", "合并理由"]`（`MAPPING_COLUMNS`, L77），无命中时返回带列名的空表而非 `None`。
- 索引：`dedupe=True` 时 `reset_index(drop=True)`；`dedupe=False` 时**保留原始索引**（可能不连续），下游需按位置（`iloc`）而非标签取用。

### 5.4 缺失值与未知类别值的处理

| 情形 | 处理 | 证据 |
|---|---|---|
| 目标列取值不属于三类（含 NaN / `In progress` / `Untimely response`） | 整行剔除，并打印每类剔除量；全部剔除则抛 `ValueError("筛选目标类别后没有剩余数据")` | L163-175 |
| 重复 `Complaint ID` | `drop_duplicates(subset=["Complaint ID"], keep="first")`，保留**首次出现**（按 parquet 行序，无排序键） | L178-181 |
| `Product` 旧命名 | 小写 + `strip` 后查 `PRODUCT_NORMALIZATION`（7 条），命中则改写为现行名称；未命中**原样保留**，不报错 | L46-75, L105-132 |
| `Product` 缺失 | **不处理**；由上游 SQL 过滤（`split_temporal.load_raw` 的 `WHERE "Product" IS NOT NULL AND trim("Product") <> ''`） | `split_temporal.py:177-178` |
| `State` / `Submitted via` 缺失或纯空白 | 先 `astype(str).str.strip()`，再把 NaN / 空串置为 `"Unknown"` | L39, L193-198 |
| `Issue` / `Company` 缺失 | **不填充、不改写**（透传） | 代码中无对应分支 |
| 未见过的类别取值（新公司/新产品） | 清洗层**不识别、不改写**；未见类别在编码层处理：`OneHotEncoder(handle_unknown="ignore")` → 全 0 行 | `model_full.py:533` |

实测（`train.parquet`，5 个特征列）：

```
train 4456111
Product          0
Issue            0
Company          0
State            0
Submitted via    0
State=='Unknown' 行数: 42677
Issue 唯一值: 178 | Company 唯一值: 6767
```

即：清洗后 5 列均无 NaN；`State` 的缺失以 `"Unknown"` 这一合法取值的形式存在（42,677 行，占 0.96%），它会被 one-hot 编码成独立列（`State:64` 个类别中含 `Unknown`）。`Company` 6,767 个取值即 one-hot 的 6,767 列来源。

### 5.5 能否直接用于"单条投诉记录"在线预处理？

**不能直接复用。** 四层阻塞，按严重度排序：

1. **目标列是硬依赖（最致命）。** `REQUIRED_COLUMNS` 含 `"Company response to consumer"`，L155 `require_columns` 缺列即抛 `ValueError`；而线上投诉**尚未处理完毕，没有结果标签**。补一列占位值也不行：L163 `keep = df[TARGET].isin(TARGET_CLASSES)` 对任意占位值均为 `False`，L171-175 直接抛 `ValueError("筛选目标类别后没有剩余数据")`。除非伪造一个三类之一的标签（等于让预处理依赖"未来信息"，与在线场景语义相反）。
2. **`Complaint ID` 同样是硬依赖。** 即使 `dedupe=False`，`require_columns` 仍检查 `REQUIRED_COLUMNS`（含 ID 列），单条记录未必带 ID。
3. **批量语义混在清洗里。** `drop_duplicates`（全表哈希）、`normalize_product` 的映射表统计（对每个命中名称做 `(series.astype(str) == name).sum()` 全列计数，L123）、三处整列 `astype(str).str.strip()` —— 对单条而言都是"能跑但无意义"的开销；且映射表的"影响行数"本身是纯批量报表字段，单条时恒为 1。
4. **返回值形状面向批处理。** 返回 `(df, mapping)` 二元组，`clean_data` 内部还直接 `print()` 十余行统计日志（L168-200），在线路径需要的是"静默 + 单条 transform"，直接调用会把日志打到请求线程里。

补充的隐性假设（虽不阻塞单条，但会改变语义）：去重是**按侧独立**执行的 —— `run_side()` 对 train 与 test 各调一次 `clean_data`，跨侧不比对 ID。本次实测该缺口**当前未造成泄漏**：

```
train ID 唯一数: 4456111 / 行数: 4456111
test  ID 唯一数: 11160958 / 行数: 11160958
跨侧重复 Complaint ID 行数: 0
ID dtype: Int64 Int64 | NaN: 0 0
```

两侧各自 ID 唯一、交集为 0；但这是"数据恰好如此"，代码里没有跨侧断言。

**给阶段四的判断：在线预处理不能复用 `clean_data`，需要一层独立的单条 preprocess（去掉目标列依赖、关闭去重、静默、返回与 `FEATURES` 同形的一行 DataFrame）。本任务范围禁止新建实现文件，故此处只记录契约与缺口，不落地代码。**

---

## 6. 产物清单（训练/评估相关）

`find . -iname "*.pkl" -o -iname "*.joblib" -o -iname "*.cbm" -o -iname "*.onnx"` → **无任何输出**，即仓库内没有序列化模型产物（这与任务背景描述一致）。

| 文件 | 大小（字节，取自 `ls -la`） | 内容 | 阶段四可复用性 |
|---|---|---|---|
| `data/model_comparison.json` | 26,999 B | `meta`（协议/路径/种子/测试集读取次数）、`data`（拟合行数、类别分布、门禁）、`tuning`（LR 3 点 / NB 2 点 / LGBM 4 点轨迹）、`results`（4 模型 macro F1 + CI + 混淆矩阵 + 每类 P/R/F1）、`referenced_baselines` | **★ 一级证据**：NB 的 0.41674 及其 CI、混淆矩阵、逐类指标都在这里；阶段四基线复述直接引用 |
| `data/model_full_terminal_output.txt` | 15,683 B | 阶段三正式跑批的完整终端输出 | **★ 一级证据**：本次 14.9 min 复跑的逐行对照基准（NB 0.4s/16.7s/606MB 即出自此处） |
| `data/hybrid_results.json` | 55,336 B | `routing_rules`、`protocols`、`selection` —— 路由与弃权/回退策略 | **★ 直接复用**：阶段四"未见公司/未见组合时的回退行为"要复用这套路由规则与命中率统计 |
| `data/error_analysis_results.json` | 46,658 B | `failure_taxonomy`、`subgroups`、`monetary`、`attribution`、`disagreement_cases`、`final_confirmation` | **★ 直接复用**：阶段四故障模式表（可能性/严重性/检测/缓解）的输入 |
| `data/disagreement_cases.csv` / `data/disagreement_cases_review.csv` | 12,379 / 16,980 B | 模型分歧个案 + 人工复核结论 | **★ 直接复用**：集成测试与"人工判读一致性"的样例集 |
| `data/groupkfold_results.json` | 46,880 B | 按公司分组的 CV、`temporal_comparison`（NB −5.5%） | **★ 直接复用**：跨公司泛化与鲁棒性论证 |
| `data/ablation_results.json` | 106,685 B | 特征消融、种子敏感性、随机森林排除探针 | ○ 二级证据：解释"为何只有 5 个特征"，不在阶段四主链路 |
| `data/baseline_temporal_stats.json` | 2,904 B | 多数类 0.2496 / P×I 0.3361 等引用基线 | ○ 二级证据：Δ 列的分母来源 |
| `data/pilot_results.json` | 35,367 B | 9 候选模型小样本筛查 + 2 个排除探针 | △ 仅方法学证据：小样本名次不可作最终性能依据（阶段三已自述） |
| `data/split_stats.json` / `data/full_stats.json` | 7,635 / 30,255 B | 划分统计（含 `product_mapping`、公司重叠）、全量画像（缺失率、年份、公司 Top） | ○ 二级证据：阶段四数据漂移/重训监控的对照基线 |
| `data/*_terminal_output.txt`（ablation / error_analysis / groupkfold / hybrid / pilot） | 8,563–19,229 B | 各脚本原始终端输出 | ○ 可追溯性：复验时逐行对照 |
| `figures/fig10_model_comparison.png` / `fig11_groupkfold.png` / `fig12_error_analysis.png` | 34,100–57,104 B | 阶段三三张核心图 | **★ 报告图**，可直接放进阶段四文档 |
| `figures/fig1`–`fig9` | 56,543–256,655 B | EDA 与基线图（目标分布、年度体量、Top 公司、缺失率等） | ○ 可复用作背景图 |
| `data/train.parquet`（23,597,683 B，4,456,111 行）/ `data/test.parquet`（52,775,482 B，11,160,958 行） | — | 时间划分产物（未被 git 跟踪，本地可用） | **★ 数据底座**：阶段四重训与评估的唯一入口 |
| `data/cache/complaints_slim.parquet`（158,196,847 B）+ `data/cache/*.log` | — | 全量瘦身缓存与构建日志 | ○ 重跑 `split_temporal.py` 时的输入；日志可追溯清洗量 |
| `data/complaints.csv`（8,925,381,287 B）、`data/sample.csv`（35,504,069 B） | — | 原始全量与样本 | △ 原始数据，阶段四一般不重跑 |
| `data/*.json` 之外：**序列化模型 / one-hot 编码器 / NB 参数** | — | **不存在** | **✗ 缺口**：阶段四"模型加载与版本化"必须先补导出（详见第 7 节） |

跟踪状态：`data/*.json`、`data/*_terminal_output.txt`、`data/disagreement_cases*.csv`、`figures/*.png`、`docs/*.md` 均已纳入 git（`.gitignore` 用 `!data/*.json` 等白名单保留轻量证据）；`*.parquet` 与 `data/complaints.csv` 被忽略。

---

## 7. 发现的问题与风险

1. **环境声明与实际不一致（2 项，验收项未达成）。** `pyarrow` 声明 26.0.1、实装 21.0.0；`matplotlib` 声明 3.11.2、实装 3.10.6。前者影响 parquet 读写实现（现有产物已固化，短期读侧无碍，但"按 requirements 重建环境"在本机不可复现），后者只影响出图。风险等级：中（可复现性），处置建议：阶段四开工前二选一——升环境到声明版本，或把 `requirements.txt` 改成实装版本并记录变更理由。
2. **没有任何序列化模型产物。** 仓库内 `.pkl/.joblib/.cbm/.onnx` 搜索为空。NB 重训仅需 0.5 s，看似可"每次重训代替加载"，但 **one-hot 编码器（7,030 列，`Company` 6,767 类）也必须一起持久化**，否则阶段四系统里类别码与训练期错位，指标会以极隐蔽的方式崩掉（`CategoryCodeEncoder` 的 docstring 已记录过同类事故）。风险等级：高（阶段四核心交付"模型加载与版本化"目前无输入）。
3. **`cleaning.clean_data` 不能用于单条在线预处理。** 硬依赖目标列 `Company response to consumer` 与 `Complaint ID`；`dedupe` / 映射表统计 / 整列字符串操作都是批量假设；返回值带 `print` 日志。阶段四必须新增独立 preprocess，且**不能**把 `clean_data` 直接塞进请求路径。风险等级：高（在线链路缺口）。
4. **`model_full.py` 无单模型入口。** CLI 只有 `--train/--test/--output/--seed/--chunk`；NB 与 LR 共用一份 one-hot、在 `fit_final_one_hot` 内一起拟合，`evaluate_on_test` 一次读测试集跑四个模型。后果：想单独复跑 NB 只有两条路——跑 14.9 分钟全流程（且默认 `--output` 会覆盖被 git 跟踪的 `data/model_comparison.json`），或绕过 CLI 直接调内部函数（本次审计采用，非正式入口）。阶段四"定期重训"若每次都跑四模型，成本与可维护性都不划算。风险等级：中。
5. **去重是"按侧独立"的，跨侧无断言。** `run_side()` 对 train/test 各调一次 `clean_data`；本次实测跨侧 Complaint ID 交集为 0（两侧 ID 唯一），但这是数据现状而非代码保证，一旦上游出现重复提交/日期边界抖动，测试集可能含训练样本。风险等级：中低（当前未触发，缺守卫）。
6. **`drop_duplicates(keep="first")` 依赖行序且无排序键。** 若上游 parquet 行序变化（例如重新导出、并行写出），保留的"首条"可能不同，训练集内容随之变化。本次两次跑批结果逐位一致，说明当前行序稳定；但这是隐性可复现性依赖。风险等级：低。
7. **测试集使用次数已达 3 次，与阶段三"仅用 2 次"的叙述不一致。** 本次审计为验证 NB 复跑又完整评估了一次。风险等级：中（协议叙述失真，必须在阶段四文档中显式记账，否则"测试集只用一次"的可信度被削弱）。
8. **4 GB 内存预算没有硬门禁，只有打印。** 脚本打印"峰值 1,418 MB / 预算 4096 MB → 达标"，但没有断言，超限不会失败。本次实测：全流程峰值 1,418 MB，单跑 NB 峰值 848 MB，余量充足；风险在于未来加特征/加模型时无人拦截。风险等级：低。
9. **模型能力风险（非工程项，但阶段四必须承接）。** NB 的 monetary F1 = 0.2992、precision 0.18 / recall 82.3%：误报多、漏报少，宏 F1 0.4167 由两类多数类撑起。阶段四的弃权阈值与人工复核队列要按"金钱类误报代价"来设计，不能只看宏 F1。风险等级：中高（业务语义）。
10. **测试全绿但只覆盖 `src/` 的离线路径。** 204 个测试无一条覆盖"单条输入 / 未见类别 / 模型加载 / 版本不匹配"等在线场景；阶段四新写的推理侧必须自带测试，否则现有 204 个绿灯会给"系统可跑"造成错觉。风险等级：中。
