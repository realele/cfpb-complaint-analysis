# CFPB 消费者投诉数据分析

基于美国 CFPB（Consumer Financial Protection Bureau）消费者投诉数据库，分析不同类型的金融产品投诉的分布特征、处理结果与响应时效。

## 数据说明

- **数据来源**：美国消费者金融保护局（CFPB）消费者投诉数据库（Consumer Complaint Database）。
- **原始文件**：`data/complaints.csv`，约 8.4 GB，包含约 18 个字段，其中 `Consumer complaint narrative` 为较长的自由文本。
- **未纳入 Git**：原始数据文件体积过大，已在 `.gitignore` 中排除 `data/` 目录，仓库中不包含原始数据。
- **重新生成样本**：克隆仓库后，把原始 `complaints.csv` 放到 `data/` 目录下，运行 `src/sample_data.py` 即可重新生成分析所用的样本文件 `data/sample.csv`（约 20 万行，固定随机种子 42，结果可复现）。
- **样本文件字段**：

  | 字段 | 说明 |
  | --- | --- |
  | Date received | 投诉收到的日期 |
  | Product | 投诉涉及的产品大类 |
  | Issue | 投诉的问题类型 |
  | Company | 被投诉公司 |
  | State | 消费者所在州 |
  | Submitted via | 投诉提交渠道 |
  | Company response to consumer | 公司对消费者的回应结果 |
  | Timely response? | 公司是否按时回应 |
  | Complaint ID | 投诉唯一编号 |

  为控制内存占用和读取时间，样本未包含 `Consumer complaint narrative`、`Sub-product`、`Sub-issue` 等字段。

- **数据质量提示**：`Date received` 一列同时存在两种格式——纯日期 `YYYY-MM-DD`（约占 93.6%）和带时间戳的 `YYYY-MM-DDTHH:MM:SS.mmmZ`（约占 6.4%）。直接用 `pd.to_datetime()` 会因 pandas 按首个值推断格式而把另一种格式判为无效值，因此脚本中显式使用了 `format="mixed"`。

### 数据获取（原始 CSV 与 `train.parquet` / `test.parquet` 重新生成）

仓库的 `.gitignore` 排除了 `data/` 下的原始数据与大体积 parquet，克隆后**不包含** `data/complaints.csv`、`data/sample.csv`、`data/train.parquet`、`data/test.parquet`（模型产物 `models/nb_v1.*` 随 Git 提供，可直接跑 CLI/API 预测）。需要重训或重建数据时按以下顺序操作（均在项目根目录执行）：

1. **获取原始 CSV**：打开 CFPB Consumer Complaint Database 页面 <https://www.consumerfinance.gov/data-research/consumer-complaints/>，点击 “Download all complaint data (CSV ZIP)”（直链 <https://files.consumerfinance.gov/ccdb/complaints.csv.zip>），解压出 `complaints.csv`，放到 `data/complaints.csv`（当前约 8.4 GB）。CFPB 持续更新该文件，重新下载得到的是下载当日的快照，行数/日期范围可能与本文记录略有差异。
2. **生成样本**（`data/sample.csv`，约 20 万行，seed=42）：`python src/sample_data.py`（只读 `data/complaints.csv`）。
3. **生成 `data/train.parquet` / `data/test.parquet`**：
   - 先跑 `python src/aggregate_full.py`：单遍扫描 `data/complaints.csv`，生成 `data/cache/complaints_slim.parquet`（同时更新 `data/full_stats.json`）；
   - 再跑 `python src/split_temporal.py`：读取 `data/cache/complaints_slim.parquet`，按 `Date received` 在 2024-01-01 切分，写出 `data/train.parquet`（2011-12 ~ 2023-12-31）、`data/test.parquet`（2024-01-01 起）与 `data/split_stats.json`。
4. **重训模型产物**：`python src/train_nb.py` 读取 `data/train.parquet`，导出 `models/nb_v1.joblib` 与 `models/nb_v1.model_card.json`（不读 `test.parquet`）。

**没有 parquet / 样本文件时哪些测试会自动 `pytest.skip`**（`pytest tests/ -q` 仍以退出码 0 结束，只是少跑这 4 条）：

- 缺 `data/train.parquet`（3 条）：`tests/test_service.py::test_preprocess_is_idempotent_on_cleaned_parquet`、`tests/test_service.py::test_service_predict_on_cleaned_rows_matches_batch_encoding`（这两条共用需要 `train.parquet` 的 `cleaned_sample` fixture）、`tests/test_train_nb.py::test_card_rows_match_train_parquet`。
- 缺 `data/sample.csv`（1 条）：`tests/test_service.py::test_preprocess_matches_batch_cleaning_on_raw_rows`。

其余测试不依赖 `data/` 下的真实数据；测试明确不读 `data/test.parquet`。

## 目录结构

```
cfpb-complaint-analysis/
├── data/                 # 数据目录（已加入 .gitignore，不入库）
│   ├── complaints.csv    # 原始数据（约 8.4 GB，需自行下载）
│   ├── sample.csv        # 由 src/sample_data.py 生成的样本（约 20 万行）
│   ├── full_stats.json   # 由 src/aggregate_full.py 生成的全量聚合结果
│   ├── train.parquet     # 时间划分：训练集（2011-12 ~ 2023-12-31）
│   ├── test.parquet      # 时间划分：测试集（2024-01-01 ~ 至今）
│   ├── split_stats.json  # 由 src/split_temporal.py 生成的划分统计
│   ├── baseline_temporal_stats.json  # 由 src/baseline_temporal.py 生成的时间划分基线结果
│   └── cache/            # 全量聚合的 parquet 缓存与临时目录（可随时删除重建）
├── notebooks/            # 分析用 Jupyter Notebook
├── src/                  # 源代码
│   ├── sample_data.py    # 分块读取 + 随机抽样，生成 data/sample.csv
│   ├── aggregate_full.py # 全量聚合（DuckDB 单遍扫描 → data/full_stats.json）
│   ├── cleaning.py       # 清洗规则的唯一实现（三主类筛选 / 去重 / Product 归一化 / 空值填充）
│   ├── split_temporal.py # 时间划分（读 parquet 缓存 → data/train.parquet、test.parquet）
│   ├── baseline_temporal.py # 时间划分基线重跑 + Bootstrap 置信区间（读 train/test.parquet）
│   ├── eda.py           # 探索性数据分析（6 张图回答 6 个问题，输出到 figures/）
│   ├── report.py         # 终端表格对齐与数字格式化（供上面两个脚本共用）
│   └── prototype.py      # 三分类基线原型（清洗 / 划分 / 多数类基线 / 查表基线 / 评估）
├── docs/                 # 文档（数据字典、数据集卡片、决策日志、阶段二验收）
├── figures/              # EDA 图表（PNG，dpi=150）
├── tests/                # 测试
├── requirements.txt
└── README.md
```

> 清洗逻辑只写在 `src/cleaning.py` 一处，`prototype.py`（样本基线）与 `split_temporal.py`（全量时间划分）都从它导入，避免两份实现各自漂移。

## 文档索引

| 文件 | 内容 |
| --- | --- |
| `docs/data_dictionary.md` | 数据字典：原始 CSV 全部 16 字段的类型、缺失率、角色与注意事项 |
| `docs/dataset_card.md` | 数据集卡片：来源、许可、规模、覆盖总体、已知偏差、隐私与用途边界 |
| `docs/decision_log.md` | 决策日志：阶段一 #1–#8、阶段二 #11–#20 的关键决策与理由 |
| `docs/groupkfold_notes.md` | 阶段三预习笔记 —— GroupKFold（按公司分组交叉验证），作者为周恒毅、由赵伟翔代为提交（其 GitHub 账号处于封禁申诉期） |
| `docs/verification_zhou.md` | 数据文档校对记录，独立环境复现记录。作者为周恒毅、由赵伟翔代为提交（其 GitHub 账号处于封禁申诉期） |

## 运行方法

环境要求：Python 3.13（3.9 及以上均可），依赖见 `requirements.txt`。

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 确认原始数据已就位
#    data/complaints.csv（约 8.4 GB；下载地址与 parquet 重新生成步骤见上文「数据获取」）

# 3. 在项目根目录执行，生成样本并查看统计报告
python src/sample_data.py

# 4. 全量聚合，输出 data/full_stats.json（首次会建 parquet 缓存，约 75 秒；之后几秒）
python src/aggregate_full.py
#    python src/aggregate_full.py --refresh    # 原始 CSV 变了才需要重建缓存

# 5. 时间划分，输出 data/train.parquet、data/test.parquet、data/split_stats.json（约 80 秒）
python src/split_temporal.py

# 6. 运行三分类基线原型（需要已生成 data/sample.csv）
python src/prototype.py

# 7. 时间划分基线重跑 + Bootstrap 置信区间（需要已生成 train/test.parquet，约 100 秒）
python src/baseline_temporal.py

# 8. 探索性数据分析（需要已生成 full_stats.json + complaints_slim.parquet，约 3 秒）
python src/eda.py

# 9. 运行自动化测试
pytest -v
```

### 全量聚合（`src/aggregate_full.py`）

对 8.4 GB 原始文件做一次全量扫描，输出 `data/full_stats.json`，包含：总行数 / 有效行数、目标变量 8 类分布、按年份投诉量、`Product` 全类分布、前 30 家公司及三主类占比、16 列缺失率、公开叙述（`Consumer complaint narrative` 非空）行数、`State` 前 15，以及**样本 vs 全量的占比偏差表**（绝对百分点），用于验收 20 万行样本的代表性。

技术方案用 **DuckDB**（`duckdb==2.0.0`），理由：

- 9 组不同维度的分组聚合，在 SQL 里各是一条 `GROUP BY`，比在 pandas 分块里维护多套累加器更好核对；
- `memory_limit` 硬上限 + `temp_directory` 溢写，内存占用可控（实测峰值约 2.0 GB）；
- **本文件的 `Consumer complaint narrative` 含换行，16,545,376 条记录在磁盘上摊成 27,656,645 个物理行**，DuckDB 的并行 CSV 读取器不支持这类文件（会直接报 `NotImplemented`），脚本因此显式 `parallel=false`，用单线程 RFC4180 解析器读取——实测 8.3 GB / 75 秒，之后所有聚合都跑在 0.15 GB 的 parquet 缓存上，仍为 20 线程并行（2.4 秒出全部结果）；
- parquet 缓存可直接用于后续全量建模，不必再扫原始 CSV。

主要结果：总行数 16,545,376，有效行 16,270,799（1.66% 无响应结果或无 Product）；三主类占有效行 60.98% / 33.70% / 1.30%；20 万行样本与全量的三主类占比最大偏差仅 **0.095 pp**，`Product` 前 10 最大偏差 **0.083 pp**。

### 时间划分（`src/split_temporal.py`）

阶段一的随机 80/20 有**时间泄漏**：同一家公司的历史投诉与未来投诉被分到两侧，模型等于提前知道这家公司往后会怎么处理。这里改成按 `Date received` 切：训练集 ≡ **2023-12-31 及以前**，测试集 ≡ **2024-01-01 及以后**，测试集在时间上完全晚于训练集。

数据直接从 `data/cache/complaints_slim.parquet` 读（不再解析 8.4 GB CSV），清洗调用 `src/cleaning.py`（与 `prototype.py` 同一份实现），输出 `data/train.parquet`、`data/test.parquet`、`data/split_stats.json`。

| 集合 | 时间范围 | 行数 | 占比 |
| --- | --- | --- | --- |
| 训练集 | 2011-12-01 ~ 2023-12-31 | 4,456,111 | 28.5% |
| 测试集 | 2024-01-01 ~ 2026-07-03 | 11,160,958 | 71.5% |

三点值得写进报告：

1. **分布确实漂移了**：三主类占比 训练 72.74% / 23.96% / 3.29% → 测试 59.86% / 39.56% / 0.58%，即 explanation **−12.89 pp**、non-monetary **+15.60 pp**、monetary **−2.71 pp**。时间划分下这个漂移是真实存在的，不该当成 bug。
2. **公司维度几乎没泛化压力**：测试集 3,962 家公司里 81.93% 在训练集出现过，且测试集 **99.85% 的行**来自训练集已见过的公司（投诉量前 10 的公司 10/10 都见过）。也就是说，时间划分消除了时间泄漏，但没消除"公司记忆"——想测真正的新公司泛化，还需要再做一版按公司分组的划分。
3. **金钱救济率长期下滑**：13.21%（2012）→ 6.27%（2014）→ 2.92%（2020）→ 1.58%（2023）→ 0.87%（2024）→ 0.48%（2025/2026，2026 为部分年份）。同时 2022 年起 non-monetary 占比从 ~15% 跳到 40%+，与征信类投诉激增同步——这是三分类里 monetary 类只有 1% 量级的直接原因。完整逐年表在 `data/split_stats.json` 的 `yearly` 字段（终端也会打印同名表格，可直接用于 EDA 绘图）。

内存方面两侧**依次**处理（训练集算完统计、写完盘即释放），并先把 Arrow 的字符串列转字典编码再落 pandas：否则 1600 万行的 object 列要 7 GB，转成 category 后只需约 1 GB，实测峰值约 3.1 GB。

### 三分类任务

根据结构化特征 `Product, Issue, Company, State, Submitted via` 预测处理结果 `Company response to consumer`，只保留三个类别：

| 类别 | 样本量 | 占比 |
| --- | --- | --- |
| Closed with explanation | 122,049 | 63.61% |
| Closed with non-monetary relief | 67,202 | 35.02% |
| Closed with monetary relief | 2,622 | 1.37% |

`src/prototype.py` 会依次完成数据清洗（类别筛选、按 Complaint ID 去重、Product 旧命名合并、空值填充）、80/20 分层划分（随机种子 42），并实现两个基线——多数类基线与「Product × Issue 组合查表」基线——输出宏平均 F1、各类 precision/recall/F1 与混淆矩阵做对比。

### 时间划分基线重跑（`src/baseline_temporal.py`）

在 `data/train.parquet` / `data/test.parquet`（时间划分）上重跑阶段一的三个基线（多数类、Product × Issue 查表、Product × Issue × Company 查表），清洗规则复用 `src/cleaning.py`（parquet 已由 `split_temporal.py` 用同一份 `clean_data` 清洗后落盘）。输出格式与 `prototype.py` 完全一致（宏平均 F1、各类 precision/recall/F1、混淆矩阵），并新增：

- **Bootstrap 置信区间**：测试集有放回抽样 1000 次（种子 42），取 2.5%/97.5% 分位。实现用多项分布抽样代替逐行重抽样——重抽样 N 个 (y_true, y_pred) 对后混淆矩阵各格子计数服从 Multinomial(N, p)，与逐行 Bootstrap 分布等价，但 1000 次迭代 < 0.1 秒（逐行需约 180 秒）。
- **与阶段一对比**：时间划分 F1 与随机划分结果（0.2592 / 0.2679 / 0.5226）并排打印，标注下降幅度。

| 基线 | 时间划分 F1 | Bootstrap 95% CI | 随机划分 F1 | 变化 |
| --- | --- | --- | --- | --- |
| 多数类 | 0.2496 | [0.2496, 0.2497] | 0.2592 | −3.69% |
| Product × Issue 查表 | 0.3361 | [0.3352, 0.3369] | 0.2679 | +25.44% |
| Product × Issue × Company 查表 | 0.4797 | [0.4786, 0.4807] | 0.5226 | −8.21% |

内存峰值 1,390 MB（预算 4 GB），总用时约 98 秒。

### 探索性数据分析（`src/eda.py`）

基于 `data/full_stats.json`、`data/split_stats.json` 和 `data/cache/complaints_slim.parquet`，生成 6 张 PNG 图表（dpi=150，中文标题与坐标），每张图回答一个明确的业务问题，生成时附 2-3 句解读打印到终端。图表 5、6 使用双面板布局（上面板=投诉量条形，下面板=金钱救济率条形）避免双轴标签重叠。

| 图 | 文件名 | 问题 | 关键发现 |
| --- | --- | --- | --- |
| 图 3 | `fig3_yearly_volume_relief.png` | 数据的时间漂移有多严重？ | 投诉量 2012→2025 增长 109 倍；金钱救济率从 13.2% 降至 0.48% |
| 图 4 | `fig4_train_test_class.png` | 时间划分两侧的分布差异 | explanation −12.9pp、non-monetary +15.6pp、monetary −2.7pp |
| 图 5 | `fig5_top_companies.png` | 头部公司的处理策略差异有多大？ | 征信三巨头占 77% 投诉但救济率≈0%；银行类 10%+ |
| 图 6 | `fig6_product_relief.png` | 产品间差异 | 征信类占 80% 但救济率 0.05%；预付卡 23% |
| 图 7 | `fig7_missing_rates.png` | 哪些字段不可用？ | narrative 76.94%、Tags 95.28%；核心建模特征 <0.4% |
| 图 8 | `fig8_narrative_consent.png` | 文本字段未来是否可用？ | 2015 年才开放；峰值 47.5%（2017）；2025 年降至 22.5% |

图 6 与图 8 用 DuckDB 直接查询 parquet 缓存（`read_parquet` + `GROUP BY`），分别做产品×目标交叉统计和按年叙述同意率。总用时约 2.5 秒。

### 测试

`pytest` 共 54 个测试，分五个文件：

- `tests/test_prototype.py`（10 个）：类别筛选、去重、Product 归一化、空值填充、划分比例与分层、随机种子可复现性、两个基线（含未见组合回退）、无效输入报错，以及在 10 行手工数据上与手工计算逐条核对；
- `tests/test_aggregate_full.py`（6 个）：用 7 行迷你 CSV 跑通全量聚合流水线，核对行数口径、两种日期格式解析、分布计数、公司占比和为 1、缺失率与叙述非空、样本偏差计算；
- `tests/test_split_temporal.py`（13 个）：划分边界不交叉（含 2023-12-31T23:59 归训练集、2024-01-01T00:00 归测试集）、日期全部落在正确区间、只留三主类、旧命名已归一化、同 ID 去重、空 State 填 Unknown、`split_temporal`/`prototype` 共用同一份 `cleaning.clean_data`（防实现漂移）、公司重叠率与年度金钱救济率的计算口径；
- `tests/test_baseline_temporal.py`（12 个）：`macro_f1_from_cm` 与 sklearn `f1_score` 完全一致（含 zero_division=0）、Bootstrap 区间覆盖率（合成数据上 200 次抽样验证 ~95% 覆盖）、随机种子可复现、多项分布 Bootstrap 与逐行重抽样等价、高效查表与 `prototype.baseline_lookup` 预测逐条一致（含平局打破、未见组合回退）、标签编码往返与未知类别报错；
- `tests/test_eda.py`（13 个）：`truncate` 截断逻辑（短串不截、长串加 …、边界值与 Unicode）、`normalize_product_name` 与 `cleaning.PRODUCT_NORMALIZATION` 完全一致（大小写无关、未知名称原样返回）、归一化后聚合计数与金钱救济率计算正确（模拟 DuckDB 查询结果）、三主类顺序与 `cleaning.TARGET_CLASSES` 一致、`load_stats` 能正确加载 JSON。

测试数据除 `data/train.parquet` / `data/sample.csv` 缺失时自动 skip 的 4 条用例（见上文「数据获取」）外，均在测试文件内手工构造，**不依赖 `data/` 下的真实数据**，因此无需下载原始数据即可运行其余测试。

运行结束后会在 `data/sample.csv` 生成约 20 万行的随机样本，并在终端打印原始总行数、抽样行数、`Company response to consumer` 分布、`Product` 前 10 类分布以及 `Date received` 的时间范围。

> 说明：脚本需要对原始文件读取两遍——第一遍统计总行数与有效行数，第二遍按 `目标行数 / 有效行数` 的比例分块抽样，因此结果与"一次性随机抽样"一致，且内存占用恒定（只与单个分块大小有关，与文件大小无关）。

## 复现：阶段四 T3（MultinomialNB 训练与导出）

阶段三选定的最终模型是 `MultinomialNB(alpha=0.1)`（one-hot 7,030 列，测试集 macro F1 0.41674，
见 `data/model_comparison.json` → `results[key=naive_bayes]`）。`src/train_nb.py` 只做一件事：
在 `data/train.parquet` 上按**阶段三同一条训练路径**（`model_full.guard_final_fit` →
`encode_labels_fast` → `fit_one_hot` → `MultinomialNB.fit` → `check_class_order`）重新拟合，
并把「one-hot 编码器 + 标签编码映射 + NB 模型」作为一个整体导出。**不读 `test.parquet`。**

```bash
# 1. 训练并导出（约 10 秒，峰值 RSS ≈ 1.0 GB / 预算 4 GB）
#    产物：models/nb_v1.joblib、models/nb_v1.model_card.json
python src/train_nb.py

# 自定义输入/输出/版本号（三个参数都有默认值，可全部省略）
python src/train_nb.py --train data/train.parquet --out-dir models --version nb_v1

# 2. 加载后直接预测：5 个原始特征值 → 三分类概率（不需要 import model_full）
python -c "import sys; sys.path.insert(0, 'src'); \
from train_nb import load_bundle, predict_proba; \
b = load_bundle('models/nb_v1.joblib'); \
p = predict_proba(b, {'Product': 'Credit card', 'Issue': 'Billing dispute', \
                      'Company': 'CAPITAL ONE FINANCIAL CORPORATION', \
                      'State': 'CA', 'Submitted via': 'Web'}); \
print(dict(zip(b['classes'], p[0].round(6))))"
```

两个关键约定：

- **产物必须整体加载。** `nb_v1.joblib` 是 dict（`format=cfpb-nb-bundle/1`），同时带
  `encoder` / `model` / `label_to_code` / `code_to_label` / `features` / `classes`。只取模型不取编码器，
  `Company` 的 6,767 个类别码会在新数据上重排，指标会以极隐蔽的方式崩掉（审计 §7 风险 2）。
- **未见类别走全 0 编码。** 编码器是 `handle_unknown="ignore"`，训练期没见过的公司/产品/州
  会让该特征的编码段全 0（"不给信号"），预测仍返回三分类概率，不报错——这与阶段三评估时
  测试集上的行为一致，因此离线指标可以直接迁移到在线场景。

可复现性验收（连跑两次、产物等价性比对、卡片逐键比对）的命令与输出见
`docs/train_nb_verification.md`；硬化测试见 `tests/test_train_nb.py`（17 个用例，含"未见公司走全 0
编码""概率行和为 1""内存门禁非零退出""加载侧不 import model_full"）。

## CLI 用法（阶段四 T5，`src/cli.py`）

`src/cli.py` 是服务层 `src/service.py` 之上的命令行封装：只做参数解析、IO、排版与退出码，
**不重复任何校验或预测规则**（全部判断委托 `PredictionService.predict`）。完整参数表、13 个输出键
的逐键说明、警告文案原文与已知限制见 [`docs/interface.md`](docs/interface.md)。

```bash
# 0) 前置：需要 models/nb_v1.joblib + models/nb_v1.model_card.json（见上一节 train_nb.py）

# 1) 单条预测（人类可读；不给的选项 = 该字段缺失，由服务层决定拒绝还是填 Unknown）
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
    --company "SYNCHRONY FINANCIAL" --state IL --via Web

# 2) 单条预测（服务层原始 dict 的单行 JSON，供脚本管道）
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
    --company "Bread Financial Holdings, Inc." --state PA --via Web --json

# 3) 批量预测：JSONL 进、JSONL 出，逐行容错，末尾在 stderr 打汇总
python src/cli.py batch --input data/cli_demo_input.jsonl --output data/cli_demo_output.jsonl
python src/cli.py batch --input data/cli_demo_input.jsonl --output out.jsonl --max-rows 1000

# 4) 产物自述：模型版本 / sklearn 版本 / 训练数据指纹（读自模型卡）
python src/cli.py version
python src/cli.py version --json

# 5) 测试
python -m pytest tests/test_cli.py -q     # 21 个用例，约 8 秒
```

| 子命令 | 参数 | 输出 |
| --- | --- | --- |
| `predict` | `--product --issue --company --state --via`（均可缺省）、`--json` | 排版文本或单行 JSON |
| `batch` | `--input` `--output`（必填）、`--max-rows` | 输出 JSONL + stderr 汇总 |
| `version` | `--json` | 版本与训练集指纹 |

三个子命令都接受 `--model-version`（默认 `nb_v1`）与 `--models-dir`（默认 `models/`）。

退出码：`0` 全部成功（含 `warning` 档）/ `1` 至少一条 `rejected` / `2` 服务启动失败（sklearn 版本
错配、产物缺失或格式不符）/ `3` 输入文件或参数错误。`warning` 不算失败——它表示"给了答案但置信度不足"，
要看 `status` 而不是退出码来区分"不可用"与"不确定"。

两套证据图由 `scripts_dev/make_cli_figs.py` 生成（`figures/fig13_cli_status_mix.png` 三档输出在真实
投诉上的配比、`figures/fig14_cli_batch_timing.png` 批量耗时 vs 行数），数字同时落到
`data/cli_status_distribution.csv` 与 `data/cli_batch_evidence.csv`，可复现。

## HTTP API 用法（阶段四 T6，`src/api.py`）

`src/api.py` 是同一个服务层之上的 HTTP 薄封装（FastAPI）：只做请求体 JSON 解析、Pydantic 输入模型、
`status` → HTTP 码的映射与响应透传，**不重复任何校验或预测规则**（全部判断仍由
`PredictionService.predict` 给出）。端点契约、12 个场景的码表、curl 实录、OpenAPI 说明与已知限制见
[`docs/interface.md`](docs/interface.md) §10。

```bash
# 0) 前置：pip install -r requirements.txt（需 fastapi / uvicorn；产物见上一节）
#    测试另需 httpx（TestClient 的传输层；本任务只允许往 requirements.txt 追加 fastapi 与 uvicorn）

# 1) 起服务（单进程；--app-dir src 让 api:app 可导入）
python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000

# 2) 单条预测（body = 5 个可选字符串字段；ok/warning → 200，rejected → 422）
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  --data-binary '{"Product": "Credit reporting or other personal consumer reports", "Issue": "Incorrect information on your report", "Company": "EQUIFAX, INC.", "State": "GA", "Submitted via": "Web"}'

# 3) 就绪检查 / 产物自述
curl -s http://127.0.0.1:8000/health      # 200 就绪；503 + reasons[] 未就绪
curl -s http://127.0.0.1:8000/version     # 与 `python src/cli.py version --json` 逐键相同

# 4) 自动生成的接口文档
#    浏览器打开 http://127.0.0.1:8000/docs（Swagger UI）或 GET /openapi.json
#    离线快照已入 git：docs/openapi.json

# 5) 测试与证据图
python -m pytest tests/test_api.py -q     # 27 个用例，约 4 秒
python scripts_dev/make_api_figs.py       # figures/fig15_api_call_path.png + data/api_*.csv
```

| 端点 | 请求体 | 成功 | 错误 |
| --- | --- | --- | --- |
| `POST /predict` | 5 个可选字段的 JSON object | 200 + 13 键结果（`ok`/`warning`） | 422 + 13 键结果（`rejected`，`errors[]` 说明原因）；503 未就绪 |
| `GET /health` | — | 200 + 就绪检查（6 键） | 503 + `reasons[]` |
| `GET /version` | — | 200 + 版本与指纹（9 键） | 503 未就绪 |

产物加载失败（缺失 / 格式不符 / sklearn 版本错配）时进程**拒绝启动**（uvicorn 退出码 `3`），
不存在"降级运行"的分支。单进程、无并发保证、无鉴权、无速率限制（本地工具定位）。

---

## 阶段四：在线预测系统（服务化与可靠性）

> 阶段四把阶段三选定的 `MultinomialNB` 做成可调用的在线系统，重心从"提分"转向"可靠"：
> 统一的预测路径、可解释的置信度与弃权、跨通路的契约一致、可验证的重训与回滚、端到端可演示。
> 系统已冻结：**τ=0.55**（T7 在 train 内部 2023 验证集标定），CLI + API 双通路，产物 `nb_v1`。

### 系统能力

- **唯一预测路径**：CLI 与 API 都是 `service.PredictionService.predict` 的薄外壳，规则单点定义在
  服务层（`src/service.py`），Provider 不复制校验/阈值/披露逻辑；两条通路的 status、概率、披露文案逐字一致。
- **三档输出**：`ok`（高置信）/ `warning`（`max_p < τ=0.55`，给出答案但建议人工复核）/ `rejected`
  （输入不合法，13 键形状不变、`prediction=null`）。未见取值打 `unseen_company` 标记；monetary
  预测强制附 precision≈0.18 的定量披露。
- **启动期硬校验**：bundle 格式号 / 内部版本 / features 顺序 / 卡片版本 / sklearn 版本任一不符即拒绝启动，
  不存在带病降级。
- **可靠性证据**：T8 攻击集 89 条（6 类）、通过率 94.2%（82/87，另 2 条文档未规定），10 条发现中
  F1/F2/F3 已由 T8b 修复；T9 系统级评估在 2023 切片 2 万行上 CLI/API 逐行一致 100%、warning 触发率
  14.19%；T10 重训有版本 + 双指标门禁 + 秒级回滚的可验证机制；T12 三个端到端演示一键重跑 25/25 断言。

### 快速开始

```bash
# 前置：pip install -r requirements.txt；产物 models/nb_v1.joblib + nb_v1.model_card.json 已就位
# 1) 单条预测（CLI）
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
    --company "CAPITAL ONE FINANCIAL CORPORATION" --state TX --via Web
# 2) 单条预测（HTTP，另开一个终端先起服务）
python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  --data-binary '{"Product":"Credit card","Issue":"Getting a credit card","Company":"CAPITAL ONE FINANCIAL CORPORATION","State":"TX","Submitted via":"Web"}'
# 3) 三个端到端演示（真实 CLI + 真实 uvicorn + curl，25 项断言）
python demo/run_all.py
# 4) 全量测试
python -m pytest tests/ -q     # 426 passed, 1 warning（T15 后；缺 data 的新克隆为 422 passed, 4 skipped）
```

### 测试数

全量 `python -m pytest tests/ -q`：阶段四冻结时 **414 passed, 1 warning**（约 97 s，实录见 `demo/logs/pytest_full.txt`）；T15 修复后新增 `tests/test_t15_fixes.py`（12 条），本机为 **426 passed, 1 warning**（2026-12-20），`core.autocrlf=true` 新克隆因缺 gitignored 的 `data/train.parquet` / `data/sample.csv` 为 **422 passed, 4 skipped**（skip 清单见「数据获取」）。
其中 T12 新增 `tests/test_retrain_drill.py`（16 用例）、T8b 修复回归 `tests/test_t8b_fixes.py`（10 用例）、T15 修复回归 `tests/test_t15_fixes.py`（12 用例）。
任务范围明确禁止读 `data/test.parquet` 的演示/演练/评估脚本均已在各自元数据里记录 `test_used=false`。

### 阶段四文档索引

| 文件 | 内容 |
| --- | --- |
| `docs/interface.md` | CLI/API 完整契约：13 键结果形状、三档 status、错误码表、退出码/HTTP 映射、curl 实录 |
| `docs/architecture.md` | 系统架构定稿：三层结构（接口层→服务层→产物层）、唯一预测路径、数据流与启动硬校验，配图 25 |
| `docs/retraining_ops.md` | 重训运维：版本命名 `nb_v{N}`、触发条件、双指标门禁、切换/回滚 runbook、演练表与图 23 |
| `docs/system_eval.md` | 系统级评估：CLI/API 延迟、吞吐/内存、跨通路一致性、τ 触发率核对，配图 20–22 |
| `docs/demo.md` | 三个端到端演示：正常/困难/失败与恢复的预期-vs-实际、重跑命令、图 24 |
| `docs/robustness.md` | 鲁棒性攻击集：89 条实例、10 条发现、F1/F2/F3 修复记录，配图 19 |
| `docs/failure_modes.md` | 失败模式与 T8/T9 检测证据对照表：每条失败模式可读到实际产出位置 |

阶段四证据图：`figures/fig13_*`–`fig25_*`（CLI 三档、API 调用链、τ 标定、攻击集、延迟/吞吐、
重训门禁、演示对照、系统架构），均由 `scripts_dev/` 下脚本生成，可复现。
