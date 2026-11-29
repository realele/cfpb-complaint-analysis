# 阶段三产物独立验证报告（V3.6）

> 任务：阶段三收官前的独立验证（任务 A 实验产物复跑与数字核对 / 任务 B 报告数字校对）。
> 原则：只验证、只记录。**未修改** `src/` 下任何实验代码、`data/` 下任何结果 JSON 与 txt，也未修改（更未创建）报告草稿。

| 项 | 值 |
|---|---|
| 验证对象仓库 | `D:\Project\2026python\cfpb-project\cfpb-complaint-analysis`（D 盘 `Project` 大写） |
| 验证执行时间 | 2026-11-29 21:36 ~ 21:50 (GMT+8) |
| 验证脚本 | `scripts_dev/verify_phase3.py`、`scripts_dev/verify_nb_rerun.py`、`scripts_dev/verify_report.py`（均在 `src/` 之外，一次性） |
| 机器可读审计流水 | `scripts_dev/verify_phase3_result.json`（793 项）+ `scripts_dev/verify_report_result.json`（208 项），每项含报告值 / 实测值 / 差值 / 判定 / 来源字段 |
| 任务 A 结论 | **PASS**（793 / 793 项无一处不一致） |
| 任务 B 结论 | **发现 6 处不一致**（208 项中 196 PASS / 6 FAIL / 5 SKIP / 1 口径注记） |

## 1. 环境信息

| 组件 | 实际版本 | 说明 |
|---|---|---|
| Python | 3.13.9（Anaconda，MSC v.1929 64bit） | 解释器 `C:\Users\ASUS\anaconda3\python.exe` |
| pandas | 2.3.3 | 与 `model_comparison.json:meta.environment` 一致 |
| numpy | 2.3.5 | 同上 |
| scikit-learn | 1.7.2 | 同上 |
| lightgbm | 4.7.0 | 同上 |
| duckdb | 2.0.0 | 阶段一/二使用的引擎，本次未用 |
| psutil | 7.0.0 | 内存探针，本次未用 |
| pytest | 8.4.2 | — |

`pytest -q` 结果原文摘要（完整原文见附录 A）：

```
........................................................................ [ 35%]
........................................................................ [ 70%]
............................................................             [100%]
204 passed in 10.42s
```

逐字对齐要求「全部 pytest 应为 204 个通过」：**实际 204 passed，0 failed，0 skipped，10.42s** → 一致。

`src/` 下六个实验脚本与 `data/` 下六组结果文件的时间戳均在本次验证之前，验证过程只读，未触发任何重写（唯一新增的是 `scripts_dev/` 目录与本报告）。

## 2. 任务 A 结果

总览（明细表的每一行都是「期望值 vs 实际值 vs 判定」，来源字段见各表最后一列）：

| 核对分组 | 项数 | 最大 \|偏差\| | 判定 |
|---|---|---|---|
| `A.a model_comparison` | 72 | 4.98e-07 | PASS |
| `A.b groupkfold(每折)` | 216 | 6.67e-07 | PASS |
| `A.b groupkfold(汇总)` | 32 | 4.87e-07 | PASS |
| `A.b hybrid(validation)` | 72 | 4.72e-07 | PASS |
| `A.b hybrid(门禁)` | 2 | 1.39e-17 | PASS |
| `A.b hybrid(GroupKFold)` | 221 | 4.99e-07 | PASS |
| `A.c ablation` | 35 | 4.90e-05 | PASS |
| `A.d pilot` | 91 | 3.33e-07 | PASS |
| `A.3b terminal vs JSON` | 52 | 4.90e-05 | PASS |

偏差量级说明：从混淆矩阵重算的项，JSON 记录值保留 6 位小数，重算值保留全精度，因此偏差上限约 5e-7（远小于 1e-6 容差），这是**舍入**而非**漂移**；`A.c` 与 `A.3b` 两组的容差按「报告引用值保留 4 位小数」放宽到 1e-4，其 4.9e-5 同样是舍入残差。

### A-1 pytest — PASS

- 期望：204 个通过。实际：`204 passed in 10.42s`。
- 覆盖范围：`tests/` 下 11 个测试文件，含阶段三六个新脚本的对应测试（`test_model_*.py`）。

### A-2a `model_comparison.json` — PASS

独立重算方法：对每条记录的 3×3 混淆矩阵（行=真实、列=预测），用 `precision = diag/列和`、`recall = diag/行和`、`F1 = 2PR/(P+R)`、`macro F1 = 三类 F1 算术平均`、`accuracy = trace/总数` 重算，与 JSON 记录值逐一比对（容差 1e-6）。

| key | 名称 | macro F1(JSON) | macro F1(重算) | \|Δ\| | accuracy(JSON) | accuracy(重算) | 逐类 P/R/F1 最大 \|Δ\| | 判定 |
|---|---|---|---|---|---|---|---|---|
| `lookup_pic` | P×I×C 查表 | 0.479672 | 0.479672 | 1.42e-07 | 0.679218 | 0.679218 | 4.57e-07 | PASS |
| `logistic_regression` | 逻辑回归(C=0.1) | 0.379620 | 0.379620 | 2.20e-07 | 0.436072 | 0.436072 | 4.32e-07 | PASS |
| `lightgbm` | LightGBM | 0.406820 | 0.406820 | 2.71e-07 | 0.477939 | 0.477939 | 4.79e-07 | PASS |
| `naive_bayes` | MultinomialNB(alpha=0.1) | 0.416740 | 0.416740 | 3.65e-07 | 0.472682 | 0.472682 | 4.98e-07 | PASS |

来源字段：`data/model_comparison.json:results[key=<key>].macro_f1 / .accuracy / .per_class[<类>].{precision,recall,f1,support}`，对照 `.confusion_matrix`。

同组还核对了 72 项，包含：三类 F1 的顶层字段（`f1_explanation` / `f1_non_monetary` / `f1_monetary`）与 `per_class[*].f1` 是否相等、`macro_f1` 是否等于三类 F1 均值、逐类 support 是否等于混淆矩阵行和。结论全部一致。

### A-2b `groupkfold_results.json` 与 `hybrid_results.json` — PASS

#### GroupKFold 逐折（由每折自己的混淆矩阵重算）

| 折 | 模型 | macro F1(JSON) | macro F1(重算) | \|Δ\| | accuracy \|Δ\| | 判定 |
|---|---|---|---|---|---|---|
| fold1 | `lookup_pic` | 0.376868 | 0.376868 | 7.45e-09 | 4.51e-07 | PASS |
| fold1 | `logistic_regression` | 0.402034 | 0.402034 | 4.36e-08 | 1.33e-07 | PASS |
| fold1 | `naive_bayes` | 0.378418 | 0.378418 | 1.83e-07 | 4.19e-07 | PASS |
| fold1 | `lightgbm` | 0.367603 | 0.367603 | 1.10e-07 | 2.27e-07 | PASS |
| fold2 | `lookup_pic` | 0.274333 | 0.274333 | 2.16e-07 | 5.14e-08 | PASS |
| fold2 | `logistic_regression` | 0.321063 | 0.321063 | 4.65e-07 | 1.06e-07 | PASS |
| fold2 | `naive_bayes` | 0.341591 | 0.341591 | 3.92e-07 | 1.39e-07 | PASS |
| fold2 | `lightgbm` | 0.279479 | 0.279479 | 2.13e-07 | 3.39e-07 | PASS |
| fold3 | `lookup_pic` | 0.301320 | 0.301320 | 3.15e-07 | 4.75e-07 | PASS |
| fold3 | `logistic_regression` | 0.393082 | 0.393082 | 4.33e-07 | 5.00e-07 | PASS |
| fold3 | `naive_bayes` | 0.460862 | 0.460862 | 6.95e-08 | 2.01e-07 | PASS |
| fold3 | `lightgbm` | 0.338446 | 0.338446 | 2.22e-07 | 1.06e-07 | PASS |

来源：`data/groupkfold_results.json:folds[fold].models.<key>.confusion_matrix` → 重算结果对照同节点 `.macro_f1 / .accuracy / .per_class`。

#### GroupKFold 三折汇总（mean / std / min / max / delta）

| 模型 | mean（JSON / 重算） | std(ddof=1)（JSON / 重算） | min（JSON / 重算） | max（JSON / 重算） | delta_vs_temporal（JSON / 重算） | 判定 |
|---|---|---|---|---|---|---|
| `lookup_pic` | 0.317507 / 0.317507 | 0.053150 / 0.053150 | 0.274333 / 0.274333 | 0.376868 / 0.376868 | -0.162165 / -0.162165 | PASS |
| `logistic_regression` | 0.372060 / 0.372060 | 0.044391 / 0.044391 | 0.321063 / 0.321063 | 0.402034 / 0.402034 | -0.007560 / -0.007560 | PASS |
| `lightgbm` | 0.328509 / 0.328509 | 0.044894 / 0.044894 | 0.279479 / 0.279479 | 0.367603 / 0.367603 | -0.078311 / -0.078311 | PASS |
| `naive_bayes` | 0.393624 / 0.393624 | 0.061072 / 0.061072 | 0.341591 / 0.341591 | 0.460862 / 0.460862 | -0.023116 / -0.023116 | PASS |

来源：`data/groupkfold_results.json:summary.models.<key>` 的 `per_fold` 数组与 `folds[*].models.<key>.macro_f1` 互相比对；`delta_vs_temporal` 用「三折均值 − `temporal_macro_f1`」复算。

#### hybrid: validation 口径（4 个方案）

| key | 名称 | 评估行数 | macro F1(JSON) | macro F1(重算) | \|Δ\| | accuracy \|Δ\| | 判定 |
|---|---|---|---|---|---|---|---|
| `hybrid_v1` | V1 组合级混合 | 1291331 | 0.403196 | 0.403196 | 2.11e-07 | 1.02e-07 | PASS |
| `hybrid_v2` | V2 公司级混合 | 1291331 | 0.363742 | 0.363742 | 3.93e-07 | 3.68e-07 | PASS |
| `lookup_pic` | 纯 P×I×C 查表 | 1291331 | 0.363383 | 0.363383 | 1.65e-07 | 4.17e-07 | PASS |
| `naive_bayes` | 纯 MultinomialNB | 1291331 | 0.535363 | 0.535363 | 7.02e-08 | 6.00e-08 | PASS |

来源：`data/hybrid_results.json:protocols.validation.schemes[key].confusion_matrix` → 对照同节点 `.macro_f1 / .accuracy / .per_class`。

另核对门禁 2 项：`selection.checks.validation_hybrid_ge_lookup.margin = 0.039813` 与 `hybrid(0.403196) − lookup(0.363383)` 相减一致；`groupkfold_hybrid_ge_nb.margin = 0.0` 与 `0.393624 − 0.393624` 一致。

#### hybrid: GroupKFold 口径（3 折 × 4 方案）

| 折 | 方案 | macro F1(JSON) | macro F1(重算) | \|Δ\| | 判定 |
|---|---|---|---|---|---|
| fold1 | `hybrid_v1` | 0.378418 | 0.378418 | 1.83e-07 | PASS |
| fold1 | `hybrid_v2` | 0.378418 | 0.378418 | 1.83e-07 | PASS |
| fold1 | `lookup_pic` | 0.376868 | 0.376868 | 7.45e-09 | PASS |
| fold1 | `naive_bayes` | 0.378418 | 0.378418 | 1.83e-07 | PASS |
| fold2 | `hybrid_v1` | 0.341591 | 0.341591 | 3.92e-07 | PASS |
| fold2 | `hybrid_v2` | 0.341591 | 0.341591 | 3.92e-07 | PASS |
| fold2 | `lookup_pic` | 0.274333 | 0.274333 | 2.16e-07 | PASS |
| fold2 | `naive_bayes` | 0.341591 | 0.341591 | 3.92e-07 | PASS |
| fold3 | `hybrid_v1` | 0.460862 | 0.460862 | 6.95e-08 | PASS |
| fold3 | `hybrid_v2` | 0.460862 | 0.460862 | 6.95e-08 | PASS |
| fold3 | `lookup_pic` | 0.301320 | 0.301320 | 3.15e-07 | PASS |
| fold3 | `naive_bayes` | 0.460862 | 0.460862 | 6.95e-08 | PASS |

来源：`data/hybrid_results.json:protocols.group_kfold.folds[label].schemes[key].confusion_matrix`。

同时验证了 JSON 自述的一个结论：GroupKFold 下 `hybrid_v1` 与 `naive_bayes` 三折**逐位相同**（0.378418 / 0.341591 / 0.460862，`hybrid_v2` 亦相同）→ `selection.groupkfold_check_is_degenerate = true` 的说明成立，这条门禁确实只能证明「混合不低于 NB」。

### A-2c `ablation_results.json` 消融差值 — PASS

核对方式：差值必须能由 JSON 中两个原始 `macro_f1` 直接相减得到；「报告引用值」按 4 位小数比对（容差 1e-4）。

| 消融组 | 模型 | 变体 | 对照 F1 | 变体 F1 | 原始分数相减 | JSON delta | 报告引用值 | 判定 |
|---|---|---|---|---|---|---|---|---|
| A1_features | `logistic_regression` | 去 Company（4 特征） | 0.496829 | 0.387180 | -0.109649 | -0.109649 | −0.1096 | PASS |
| A1_features | `logistic_regression` | 去 State+Via（3 特征） | 0.496829 | 0.496950 | +0.000121 | +0.000121 | — | PASS |
| A1_features | `lightgbm` | 去 Company（4 特征） | 0.496547 | 0.355193 | -0.141354 | -0.141354 | −0.1414 | PASS |
| A1_features | `lightgbm` | 去 State+Via（3 特征） | 0.496547 | 0.496291 | -0.000256 | -0.000256 | — | PASS |
| A1_features | `naive_bayes` | 去 Company（4 特征） | 0.535363 | 0.339615 | -0.195748 | -0.195748 | −0.1957 | PASS |
| A1_features | `naive_bayes` | 去 State+Via（3 特征） | 0.535363 | 0.535175 | -0.000188 | -0.000188 | — | PASS |
| A2_class_weight | `logistic_regression` | class_weight=off | 0.496829 | 0.341292 | -0.155537 | -0.155537 | −0.1555 | PASS |
| A2_class_weight | `lightgbm` | class_weight=off | 0.496547 | 0.358893 | -0.137654 | -0.137654 | −0.1377 | PASS |

来源：`data/ablation_results.json:ablations.<组>.runs[<变体>].macro_f1 − runs[<对照>].macro_f1`，对照同节点 `.delta_vs_control`。

附带核对：

- `relative_change_vs_control` 全部可由 `delta / 对照 macro_f1` 复算（8 条，全部一致，最大偏差 5.0e-7）。
- A1 与 A2 的 LR 对照点 `macro_f1` 完全相同（0.496829），说明两张表共用同一次对照运行——JSON 的 `notes` 自述「A1 的对照行与 [2/7] 的对照点同一次运行」属实。
- A1+A2 两组共 13 条 run（A1 9 条、A2 4 条）的 `macro_f1` 全部能由各自 `confusion_matrix` 独立重算出来（13 项，最大偏差 4.4e-7），即消融表的分数与它自己的混淆矩阵自洽。
- 8 条「原始分数相减」的差值本身与 `delta_vs_control` 完全等值（最大偏差 7.7e-17，即浮点表示误差量级）；8 条 `relative_change_vs_control` 最大偏差 5.0e-7。
- **未纳入本任务**：`A3_learning_curve`（8 条）与 `A4_hyperparameter`（2 条）的分数，因为 briefing 的 A.c 只点名了 A1/A2 的五个差值；学习曲线上的 0.5007→0.4968 之类的引用留待任务 B 与报告一起核。

### A-2d `pilot_results.json` 抽查（9 个模型） — PASS

对照 `data/pilot_terminal_output.txt` 的「T3.1 pilot 结果总表」（L66-L78）。terminal 表是 JSON 的定点显示，因此把 JSON 值四舍五入到相同位数后再比（0.665→「0.67」这类 .5 边界不算不一致）。

| key | 模型 | macro F1<br>terminal / JSON | F1(exp)<br>terminal / JSON | F1(non-mon)<br>terminal / JSON | F1(mon)<br>terminal / JSON | 训练(s)<br>terminal / JSON | 预测(s)<br>terminal / JSON | 内存增量(MB)<br>terminal / JSON | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| `majority` | 多数类 | 0.2401 / 0.2401 | 0.7202 / 0.7202 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.01 / 0.01 | 0.00 / 0.00 | 7 / 7 | PASS |
| `lookup_pi` | P×I 查表 | 0.2401 / 0.2401 | 0.7202 / 0.7202 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.47 / 0.47 | 0.06 / 0.06 | 144 / 144 | PASS |
| `lookup_pic` | P×I×C 查表 | 0.3595 / 0.3595 | 0.7430 / 0.7430 | 0.2863 / 0.2863 | 0.0491 / 0.0491 | 0.67 / 0.67 | 0.08 / 0.08 | 166 / 166 | PASS |
| `logistic_regression` | 逻辑回归 | 0.4973 / 0.4973 | 0.5717 / 0.5717 | 0.6343 / 0.6343 | 0.2859 / 0.2859 | 11.28 / 11.28 | 0.01 / 0.01 | 46 / 46 | PASS |
| `decision_tree` | 决策树(max_depth=20) | 0.4897 / 0.4897 | 0.5743 / 0.5743 | 0.6309 / 0.6309 | 0.2639 / 0.2639 | 5.37 / 5.37 | 0.01 / 0.01 | 27 / 27 | PASS |
| `naive_bayes` | 朴素贝叶斯(MultinomialNB(a=1.0)) | 0.5403 / 0.5403 | 0.6624 / 0.6624 | 0.6325 / 0.6325 | 0.3259 / 0.3259 | 0.97 / 0.97 | 0.01 / 0.01 | 12 / 12 | PASS |
| `random_forest` | 随机森林 | 0.5130 / 0.5130 | 0.6313 / 0.6313 | 0.6229 / 0.6229 | 0.2847 / 0.2847 | 123.52 / 123.52 | 0.37 / 0.37 | 997 / 997 | PASS |
| `hist_gradient_boosting` | HistGradientBoosting | 0.5011 / 0.5011 | 0.5826 / 0.5826 | 0.6297 / 0.6297 | 0.2910 / 0.2910 | 7.66 / 7.66 | 0.57 / 0.57 | 47 / 47 | PASS |
| `lightgbm` | LightGBM | 0.5069 / 0.5069 | 0.5846 / 0.5846 | 0.6347 / 0.6347 | 0.3014 / 0.3014 | 3.18 / 3.18 | 0.52 / 0.52 | 54 / 54 | PASS |

来源：`data/pilot_terminal_output.txt` 总表逐行 vs `data/pilot_results.json:results[key]` 的 `macro_f1 / f1_explanation / f1_non_monetary / f1_monetary / train_seconds / predict_seconds / memory_delta_mb`。

分组共 91 项，另含：

- terminal 表内 OK 行数（9）== JSON `results` 条数（9）；表外 2 行 `EXCLUDED`（kNN / LinearSVC）落在 JSON 的 `exclusion_probes`，不混入 results —— 一致。
- 每个模型 `macro_f1 == mean(三类 F1)`（9 项，最大偏差 3e-7）。
- 每个模型 `macro_f1` 能由自身 `confusion_matrix` 重算（9 项）。
- `ranking` 数组（9 条）的分数与 `results` 中同名模型一致。

### A-3 冒烟复跑：MultinomialNB — PASS（逐位复现）

`src/model_full.py` 不支持单模型参数，因此**没有**复制改动脚本，而是另写 `scripts_dev/verify_nb_rerun.py`，直接 `import model_full` 并调用它自己的 `load_parquet / fit_one_hot / encode_labels_fast / predict_codes_one_hot / metrics_from_codes`，只走 NB 那一条路径——这样既复用了脚本内完全相同的实现，又没有改动 `src/` 一个字节，还顺带避开了逻辑回归（151.5s）与 LightGBM 的重跑。

| 指标 | 复跑值 | JSON 记录 | 差值 | 判定 |
|---|---|---|---|---|
| macro F1 | 0.416740 | 0.416740 | +0.00e+00 | PASS |
| accuracy | 0.472682 | 0.472682 | +0.00e+00 | PASS |
| 混淆矩阵 | — | — | 逐格完全相同 = True | PASS |

耗时也在同一量级（NB 全量拟合 0.44s vs 记录 0.4s；测试集分块预测 16.8s vs 记录 16.7s），差值是机器负载而非算法差异，不构成指标不一致。

复跑得到 **0.416740**，briefing 要求「复现为 0.4167（容差 ±0.001）」→ 满足，且实际是**完全等值**（差值 0.00e+00，混淆矩阵逐格相同）。这说明整条 NB 路径（全量 one-hot 编码器 → 拟合 → 分块预测 → 指标）在同种子下是确定性的，不存在隐藏随机性或数据漂移。

附带核对（未重跑，只对账）：`model_full_terminal_output.txt` 中逻辑回归与 LightGBM 的数字与 `model_comparison.json` 是否一致 ——

| key | 模型 | 汇总表 macroF1 / JSON | 汇总表 95%CI / JSON | 混淆矩阵区块 accuracy / JSON | 判定 |
|---|---|---|---|---|---|
| `lookup_pic` | P×I×C 查表 | 0.4797 / 0.479672 | [0.4786, 0.4807] / [0.478639, 0.480713] | 0.6792 / 0.679218 | PASS |
| `logistic_regression` | 逻辑回归(C=0.1) | 0.3796 / 0.379620 | [0.3790, 0.3802] / [0.379035, 0.380239] | 0.4361 / 0.436072 | PASS |
| `lightgbm` | LightGBM | 0.4068 / 0.406820 | [0.4062, 0.4074] / [0.406245, 0.407405] | 0.4779 / 0.477939 | PASS |
| `naive_bayes` | MultinomialNB(alpha=0.1) | 0.4167 / 0.416740 | [0.4160, 0.4175] / [0.416049, 0.417451] | 0.4727 / 0.472682 | PASS |

来源：`data/model_full_terminal_output.txt` L117-L120（汇总表）、L145-L167（混淆矩阵区块）vs `data/model_comparison.json:results[key]`。**4 个模型各 9 格混淆矩阵共 36 格逐格比对，全部相同**，即 terminal 里打印的混淆矩阵就是 JSON 里存的那一份。

## 3. 任务 B 结果：报告数字校对

### 3.0 校对方法

对象：`docs/phase3_report_draft.md`（151 行，20,247 字节）。做法：逐节通读，把所有**带数字的论断**抽成一条一条，再回产物里找它应该来自的字段，独立取值比对。共抽出 **208 条**。判定规则：

- 报告显示几位小数，就按那一位的半个单位作容差（如 0.4797 对 0.479672 → 差 2.8e-5 < 5e-5，一致）。
- 单向论断（「超过」「至少」「以内」）按方向判，不按等值判，并在台账里标 `ge` / `le`。
- 排序类论断（如「落差 查表 > LightGBM > NB > LR」）按实际排序判。
- 表述类论断（如「召回最高的之一」）按实际数值排序判——这类是本次唯一一处「数字对、话不对」的问题。
- 无法在仓库内找到来源的，标 SKIP 并写明缺什么，不硬猜。

结果：**208 条中 196 条一致、6 条不一致、5 条无法核对**，另有 1 条口径注记（数字可溯源但标签口径偏窄，见 3.4）。

### 3.1 分组汇总

| 报告章节 | 项数 | 一致 | 不一致 | 无法核对 | 口径注记 |
|---|---|---|---|---|---|
| §0 对阶段二反馈的回复 | 2 | 1 | 0 | 1 | 0 |
| §1 执行摘要 | 10 | 10 | 0 | 0 | 0 |
| §2 修订后的项目背景 | 11 | 8 | 0 | 3 | 0 |
| §3 建模假设 | 4 | 3 | 1 | 0 | 0 |
| §4 实验方案 | 13 | 13 | 0 | 0 | 0 |
| §5.1 表 1（pilot 8 行 × 3 列） | 24 | 24 | 0 | 0 | 0 |
| §5.1 表 1 外的正文论断 | 1 | 1 | 0 | 0 | 0 |
| §5.2 表 2（核心比较 6 行） | 43 | 43 | 0 | 0 | 0 |
| §5.2 表 2 外的正文论断 | 3 | 3 | 0 | 0 | 0 |
| §5.3 表 3（GroupKFold 4 行） | 12 | 12 | 0 | 0 | 0 |
| §5.3 表 3 外的正文论断 | 5 | 5 | 0 | 0 | 0 |
| §5.4 消融与敏感性 | 22 | 22 | 0 | 0 | 0 |
| §5.5 混合方案验证 | 9 | 9 | 0 | 0 | 0 |
| §6 错误分析 | 30 | 25 | 4 | 0 | 1 |
| §7 模型选择决策 | 12 | 11 | 1 | 0 | 0 |
| §8 局限性与风险 | 7 | 6 | 0 | 1 | 0 |
| **合计** | **208** | **196** | **6** | **5** | **1** |

读法：表 1 / 表 2 / 表 3 三张表的每一个格子都单独核过（表 1 24 项、表 2 43 项（含两条引用基线）、表 3 12 项），**三张表内 79 个数字全部一致**。问题集中在正文的表述层，不在数据层。

### 3.2 逐项台账（208 条）

每行 = 报告里一个数字 → 它应该来自的字段 → 实测值 → 判定。完整机器可读版见 `scripts_dev/verify_report_result.json`（含每条的 mode 与容差）。

#### §0 对阶段二反馈的回复 — 2 项（PASS 1、SKIP 1）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 阶段二反馈（得分 85） | 85 | — | `无（外部评分，仓库内无记录）` | 无法核对 |
| 2 | 决策日志续写至 #27 | 27 | 27 | `docs/decision_log.md 表内 id 最大值` | 一致 |

#### §1 执行摘要 — 10 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 9 个候选模型做小样本筛查 | 9 | 9 | `data/pilot_results.json:results 长度` | 一致 |
| 2 | 另 2 个以成本证据排除 | 2 | 2 | `data/pilot_results.json:exclusion_probes 长度` | 一致 |
| 3 | 三个 ML 模型在 validation 上全部优于查表基线（最小值 vs 查表） | 0.3595 | 0.496687 | `data/model_comparison.json:tuning.{logistic_regression,naive_bayes,lightgbm}.best.macro_f1 vs pilot 的 P×I×C 0.3595（data/pilot_results.json:results[lookup_pic]）` | 一致（≥ 成立） |
| 4 | 三个 ML 模型在测试集上全部劣于查表基线 | 0.4797 | 0.41674 | `data/model_comparison.json:results[key].macro_f1（取三者最大）vs results[lookup_pic].macro_f1` | 一致（≤ 成立） |
| 5 | GroupKFold 查表落差约三分之一（−33.8%） | -0.338 | -0.338075 | `data/groupkfold_results.json:summary.models.lookup_pic.relative_change_vs_temporal` | 一致 |
| 6 | Company 单一特征贡献超过其余特征之和（去 Company 最小损失 vs 去 State+Via 最大损失） | 2.56e-04 | 0.109649 | `data/ablation_results.json:ablations.A1_features.runs[no_company].delta_vs_control 最小值vs runs[no_state_no_via].delta_vs_control 绝对值最大值(0.000256)` | 一致（≥ 成立） |
| 7 | 类别权重价值 +0.14~0.16（下限） | 0.14 | 0.137654 | `data/ablation_results.json:ablations.A2_class_weight.runs[a2_lightgbm_off].delta_vs_control` | 一致 |
| 8 | 类别权重价值 +0.14~0.16（上限） | 0.16 | 0.155537 | `data/ablation_results.json:ablations.A2_class_weight.runs[a2_logistic_regression_off].delta_vs_control` | 一致 |
| 9 | 1% 数据 ≈ 全量（LR 1% 与 100% 之差视作 0） | 0 | 0.00386 | `data/ablation_results.json:ablations.A3_learning_curve.runs[a3_logistic_regression_{1,100}].macro_f1 之差` | 一致 |
| 10 | 分数天花板约 0.48 | 0.48 | 0.479672 | `data/model_comparison.json:results[*].macro_f1 最大值` | 一致 |

#### §2 修订后的项目背景 — 11 项（PASS 8、SKIP 3）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 训练集 ≤2023 共 4,456,111 行 | 4,456,111 | 4,456,111 | `data/model_comparison.json:data.n_full_train` | 一致 |
| 2 | 测试集 2024+ 共 11,160,958 行 | 11,160,958 | 11,160,958 | `data/model_comparison.json:data.n_test` | 一致 |
| 3 | 多数类 0.2496 | 0.2496 | 0.249632 | `data/baseline_temporal_stats.json:results[baseline=多数类].macro_f1` | 一致 |
| 4 | Product×Issue 查表 0.3361 | 0.3361 | 0.336056 | `data/baseline_temporal_stats.json:results[baseline=Product × Issue 查表].macro_f1` | 一致 |
| 5 | Product×Issue×Company 查表 0.4797 | 0.4797 | 0.479672 | `data/baseline_temporal_stats.json:results[baseline=Product × Issue × Company 查表].macro_f1` | 一致 |
| 6 | 测试集 99.85% 的行来自训练集已见公司 | 0.9985 | 0.998492 | `data/split_stats.json:company_overlap.test_rows_from_seen_company_share` | 一致 |
| 7 | 金钱救济率 2012 年 13.2% | 0.132 | 0.132104 | `data/split_stats.json:yearly[year=2012].monetary_share` | 一致 |
| 8 | 金钱救济率 2025 年 0.48% | 0.0048 | 0.004807 | `data/split_stats.json:yearly[year=2025].monetary_share` | 一致 |
| 9 | 样本量 16,545,376（原始行） | — | 16,545,376 | `data/full_stats.json:totals.raw_rows` | 无法核对 |
| 10 | 样本量 16,270,799（清洗后有效行） | — | 16,270,799 | `data/full_stats.json:totals.valid_rows` | 无法核对 |
| 11 | 测试集类占比 59.9% / 39.6% / 0.58% | — | 0.598588 | `data/baseline_temporal_stats.json:test_distribution（0.598588 / 0.395629 / 0.005783）` | 无法核对 |

#### §3 建模假设 — 4 项（PASS 3、FAIL 1）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 候选池共 11 个（3 基线 + 6 ML + 2 排除） | 11 | 11 | `data/pilot_results.json:results(9) + exclusion_probes(2)；3 个非 ML 基线含在 9 条内` | 一致 |
| 2 | Company 6,767 个取值 | 6,767 | 6,767 | `data/groupkfold_results.json:meta.n_companies` | 一致 |
| 3 | State 6 个取值 | 6 | 64 | `data/model_comparison.json:meta（one-hot 列数 State:64）/ data/model_full_terminal_output.txt:L49「State:64 / Submitted via:6」` | **不一致** |
| 4 | 金钱救济测试集占比 0.58% | 0.0058 | 0.005783 | `data/baseline_temporal_stats.json:test_distribution['Closed with monetary relief'].share` | 一致 |

#### §4 实验方案 — 13 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | sub-train 分层抽 300,000 行 | 300,000 | 300,000 | `data/pilot_terminal_output.txt:L18「3,164,780 → 分层抽 300,000 行」` | 一致 |
| 2 | validation 分层抽 100,000 行 | 100,000 | 100,000 | `data/pilot_terminal_output.txt:L22「1,291,331 → 分层抽 100,000 行」` | 一致 |
| 3 | kNN 预测 200 行即需 0.48s | 0.48 | 0.48 | `data/pilot_results.json:exclusion_probes[key=knn].predict_seconds（notes 记「对 200 行实测 0.48s」）` | 一致 |
| 4 | LinearSVC 实测宏 F1 0.3541 | 0.3541 | 0.354146 | `data/pilot_results.json:exclusion_probes[key=linear_svc].macro_f1` | 一致 |
| 5 | LinearSVC 低于逻辑回归 0.1432 | 0.1432 | 0.143154 | `data/pilot_results.json:results[key=logistic_regression].macro_f1 − exclusion_probes[key=linear_svc].macro_f1` | 一致 |
| 6 | 逻辑回归网格 3 点 | 3 | 3 | `data/model_comparison.json:tuning.logistic_regression.grid 长度` | 一致 |
| 7 | MultinomialNB 网格 2 点 | 2 | 2 | `data/model_comparison.json:tuning.naive_bayes.grid 长度` | 一致 |
| 8 | LightGBM 网格 4 点（2×2） | 4 | 4 | `data/model_comparison.json:tuning.lightgbm.grid 长度` | 一致 |
| 9 | 阶段三全程测试集仅使用 2 次 | 2 | 2 | `data/error_analysis_results.json:meta.test_use_count（另 data/model_comparison.json:meta.test_read_count=1）` | 一致 |
| 10 | GroupKFold 3 折 | 3 | 3 | `data/groupkfold_results.json:meta.n_splits` | 一致 |
| 11 | 各脚本实测峰值 1.3 GB（下限，1300 MB 口径） | 1,300 | 1268.9 | `data/*.json:meta.peak_rss_mb 最小值 1268.9 MB` | 一致 |
| 12 | 各脚本实测峰值 2.2 GB（上限，2200 MB 口径） | 2,200 | 2165.3 | `data/*.json:meta.peak_rss_mb 最大值 2165.3 MB（ablation）` | 一致 |
| 13 | 五个实验脚本单个总运行时间均在 40 分钟内 | 40 | 22.685 | `data/*.json:meta.elapsed_seconds 最大值 1361.1s（ablation，22.7 分钟）` | 一致（≤ 成立） |

#### §5.1 表 1（pilot 8 行 × 3 列） — 24 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | MultinomialNB · 宏 F1 0.5403 | 0.5403 | 0.540269 | `data/pilot_results.json:results[key=naive_bayes].macro_f1` | 一致 |
| 2 | MultinomialNB · 训练 1.0s | 1 | 0.975 | `data/pilot_results.json:results[key=naive_bayes].train_seconds` | 一致 |
| 3 | MultinomialNB · 内存增量 12 MB | 12 | 11.8 | `data/pilot_results.json:results[key=naive_bayes].memory_delta_mb` | 一致 |
| 4 | 随机森林(100 树) · 宏 F1 0.513 | 0.513 | 0.512997 | `data/pilot_results.json:results[key=random_forest].macro_f1` | 一致 |
| 5 | 随机森林(100 树) · 训练 123.5s | 123.5 | 123.516 | `data/pilot_results.json:results[key=random_forest].train_seconds` | 一致 |
| 6 | 随机森林(100 树) · 内存增量 997 MB | 997 | 996.8 | `data/pilot_results.json:results[key=random_forest].memory_delta_mb` | 一致 |
| 7 | LightGBM · 宏 F1 0.5069 | 0.5069 | 0.50691 | `data/pilot_results.json:results[key=lightgbm].macro_f1` | 一致 |
| 8 | LightGBM · 训练 3.2s | 3.2 | 3.178 | `data/pilot_results.json:results[key=lightgbm].train_seconds` | 一致 |
| 9 | LightGBM · 内存增量 54 MB | 54 | 54.5 | `data/pilot_results.json:results[key=lightgbm].memory_delta_mb` | 一致 |
| 10 | HistGradientBoosting · 宏 F1 0.5011 | 0.5011 | 0.501106 | `data/pilot_results.json:results[key=hist_gradient_boosting].macro_f1` | 一致 |
| 11 | HistGradientBoosting · 训练 7.7s | 7.7 | 7.658 | `data/pilot_results.json:results[key=hist_gradient_boosting].train_seconds` | 一致 |
| 12 | HistGradientBoosting · 内存增量 47 MB | 47 | 46.8 | `data/pilot_results.json:results[key=hist_gradient_boosting].memory_delta_mb` | 一致 |
| 13 | 逻辑回归 · 宏 F1 0.4973 | 0.4973 | 0.4973 | `data/pilot_results.json:results[key=logistic_regression].macro_f1` | 一致 |
| 14 | 逻辑回归 · 训练 11.3s | 11.3 | 11.283 | `data/pilot_results.json:results[key=logistic_regression].train_seconds` | 一致 |
| 15 | 逻辑回归 · 内存增量 46 MB | 46 | 46 | `data/pilot_results.json:results[key=logistic_regression].memory_delta_mb` | 一致 |
| 16 | 决策树(深 20) · 宏 F1 0.4897 | 0.4897 | 0.489683 | `data/pilot_results.json:results[key=decision_tree].macro_f1` | 一致 |
| 17 | 决策树(深 20) · 训练 5.4s | 5.4 | 5.366 | `data/pilot_results.json:results[key=decision_tree].train_seconds` | 一致 |
| 18 | 决策树(深 20) · 内存增量 27 MB | 27 | 27.3 | `data/pilot_results.json:results[key=decision_tree].memory_delta_mb` | 一致 |
| 19 | P×I×C 查表 · 宏 F1 0.3595 | 0.3595 | 0.35946 | `data/pilot_results.json:results[key=lookup_pic].macro_f1` | 一致 |
| 20 | P×I×C 查表 · 训练 0.7s | 0.7 | 0.665 | `data/pilot_results.json:results[key=lookup_pic].train_seconds` | 一致 |
| 21 | P×I×C 查表 · 内存增量 166 MB | 166 | 166.5 | `data/pilot_results.json:results[key=lookup_pic].memory_delta_mb` | 一致 |
| 22 | 多数类 / P×I 查表 · 宏 F1 0.2401（两行同值） | 0.2401 | 0.240052 | `data/pilot_results.json:results[key=majority].macro_f1 与 results[key=lookup_pi].macro_f1` | 一致 |
| 23 | 多数类 / P×I 查表 · 训练 <0.5s（上界） | 0.5 | 0.47 | `…results[key=majority 或 lookup_pi].train_seconds 最大值 0.470` | 一致（≤ 成立） |
| 24 | 多数类 / P×I 查表 · 内存 ≤144 MB（上界） | 144 | 144.2 | `…results[key=majority 或 lookup_pi].memory_delta_mb 最大值 144.2（报告取整为 144）` | 一致（≤ 成立） |

#### §5.1 表 1 外的正文论断 — 1 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 随机森林内存 997 MB → 全量外推约 15 GB | 15 | 14.8523 | `data/pilot_terminal_output.txt:L104「×14.9」× results[random_forest].memory_delta_mb` | 一致 |

#### §5.2 表 2（核心比较 6 行） — 43 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | P×I×C 查表 · 宏 F1 0.4797 | 0.4797 | 0.479672 | `data/model_comparison.json:results[key=lookup_pic].macro_f1` | 一致 |
| 2 | P×I×C 查表 · CI 下界 0.4786 | 0.4786 | 0.478639 | `data/model_comparison.json:results[key=lookup_pic].ci_lo` | 一致 |
| 3 | P×I×C 查表 · CI 上界 0.4807 | 0.4807 | 0.480713 | `data/model_comparison.json:results[key=lookup_pic].ci_hi` | 一致 |
| 4 | P×I×C 查表 · F1(解释) 0.741 | 0.741 | 0.74102 | `data/model_comparison.json:results[key=lookup_pic].f1_explanation` | 一致 |
| 5 | P×I×C 查表 · F1(非金钱) 0.5829 | 0.5829 | 0.582879 | `data/model_comparison.json:results[key=lookup_pic].f1_non_monetary` | 一致 |
| 6 | P×I×C 查表 · F1(金钱) 0.1151 | 0.1151 | 0.115116 | `data/model_comparison.json:results[key=lookup_pic].f1_monetary` | 一致 |
| 7 | P×I×C 查表 · accuracy 0.6792 | 0.6792 | 0.679218 | `data/model_comparison.json:results[key=lookup_pic].accuracy` | 一致 |
| 8 | P×I×C 查表 · 训练 4.0s | 4 | 3.962 | `data/model_comparison.json:results[key=lookup_pic].train_seconds` | 一致 |
| 9 | P×I×C 查表 · 峰值内存 1391 MB | 1,391 | 1391.4 | `data/model_comparison.json:results[key=lookup_pic].peak_memory_mb` | 一致 |
| 10 | MultinomialNB · 宏 F1 0.4167 | 0.4167 | 0.41674 | `data/model_comparison.json:results[key=naive_bayes].macro_f1` | 一致 |
| 11 | MultinomialNB · CI 下界 0.416 | 0.416 | 0.416049 | `data/model_comparison.json:results[key=naive_bayes].ci_lo` | 一致 |
| 12 | MultinomialNB · CI 上界 0.4175 | 0.4175 | 0.417451 | `data/model_comparison.json:results[key=naive_bayes].ci_hi` | 一致 |
| 13 | MultinomialNB · F1(解释) 0.4754 | 0.4754 | 0.475395 | `data/model_comparison.json:results[key=naive_bayes].f1_explanation` | 一致 |
| 14 | MultinomialNB · F1(非金钱) 0.4756 | 0.4756 | 0.475583 | `data/model_comparison.json:results[key=naive_bayes].f1_non_monetary` | 一致 |
| 15 | MultinomialNB · F1(金钱) 0.2992 | 0.2992 | 0.299242 | `data/model_comparison.json:results[key=naive_bayes].f1_monetary` | 一致 |
| 16 | MultinomialNB · accuracy 0.4727 | 0.4727 | 0.472682 | `data/model_comparison.json:results[key=naive_bayes].accuracy` | 一致 |
| 17 | MultinomialNB · 训练 0.4s | 0.4 | 0.4 | `data/model_comparison.json:results[key=naive_bayes].train_seconds` | 一致 |
| 18 | MultinomialNB · 峰值内存 606 MB | 606 | 606.4 | `data/model_comparison.json:results[key=naive_bayes].peak_memory_mb` | 一致 |
| 19 | LightGBM · 宏 F1 0.4068 | 0.4068 | 0.40682 | `data/model_comparison.json:results[key=lightgbm].macro_f1` | 一致 |
| 20 | LightGBM · CI 下界 0.4062 | 0.4062 | 0.406245 | `data/model_comparison.json:results[key=lightgbm].ci_lo` | 一致 |
| 21 | LightGBM · CI 上界 0.4074 | 0.4074 | 0.407405 | `data/model_comparison.json:results[key=lightgbm].ci_hi` | 一致 |
| 22 | LightGBM · F1(解释) 0.4753 | 0.4753 | 0.475254 | `data/model_comparison.json:results[key=lightgbm].f1_explanation` | 一致 |
| 23 | LightGBM · F1(非金钱) 0.4903 | 0.4903 | 0.490336 | `data/model_comparison.json:results[key=lightgbm].f1_non_monetary` | 一致 |
| 24 | LightGBM · F1(金钱) 0.2549 | 0.2549 | 0.254871 | `data/model_comparison.json:results[key=lightgbm].f1_monetary` | 一致 |
| 25 | LightGBM · accuracy 0.4779 | 0.4779 | 0.477939 | `data/model_comparison.json:results[key=lightgbm].accuracy` | 一致 |
| 26 | LightGBM · 训练 30.3s | 30.3 | 30.29 | `data/model_comparison.json:results[key=lightgbm].train_seconds` | 一致 |
| 27 | LightGBM · 峰值内存 480 MB | 480 | 479.6 | `data/model_comparison.json:results[key=lightgbm].peak_memory_mb` | 一致 |
| 28 | 逻辑回归 · 宏 F1 0.3796 | 0.3796 | 0.37962 | `data/model_comparison.json:results[key=logistic_regression].macro_f1` | 一致 |
| 29 | 逻辑回归 · CI 下界 0.379 | 0.379 | 0.379035 | `data/model_comparison.json:results[key=logistic_regression].ci_lo` | 一致 |
| 30 | 逻辑回归 · CI 上界 0.3802 | 0.3802 | 0.380239 | `data/model_comparison.json:results[key=logistic_regression].ci_hi` | 一致 |
| 31 | 逻辑回归 · F1(解释) 0.4039 | 0.4039 | 0.403923 | `data/model_comparison.json:results[key=logistic_regression].f1_explanation` | 一致 |
| 32 | 逻辑回归 · F1(非金钱) 0.4726 | 0.4726 | 0.472605 | `data/model_comparison.json:results[key=logistic_regression].f1_non_monetary` | 一致 |
| 33 | 逻辑回归 · F1(金钱) 0.2623 | 0.2623 | 0.262331 | `data/model_comparison.json:results[key=logistic_regression].f1_monetary` | 一致 |
| 34 | 逻辑回归 · accuracy 0.4361 | 0.4361 | 0.436072 | `data/model_comparison.json:results[key=logistic_regression].accuracy` | 一致 |
| 35 | 逻辑回归 · 训练 151.5s | 151.5 | 151.47 | `data/model_comparison.json:results[key=logistic_regression].train_seconds` | 一致 |
| 36 | 逻辑回归 · 峰值内存 573 MB | 573 | 572.7 | `data/model_comparison.json:results[key=logistic_regression].peak_memory_mb` | 一致 |
| 37 | 多数类（引用阶段二）· 宏 F1 0.2496 | 0.2496 | 0.249632 | `data/baseline_temporal_stats.json:results[baseline=多数类].macro_f1` | 一致 |
| 38 | 多数类（引用阶段二）· CI [0.2496, 0.2497] | 0.2496 | 0.249556 | `data/baseline_temporal_stats.json:results[0].ci_lo` | 一致 |
| 39 | 多数类（引用阶段二）· CI 上界 0.2497 | 0.2497 | 0.249708 | `data/baseline_temporal_stats.json:results[0].ci_hi` | 一致 |
| 40 | 多数类（引用阶段二）· accuracy 0.5986 | 0.5986 | 0.598588 | `data/baseline_temporal_stats.json:test_distribution['Closed with explanation'].share（多数类分类器 accuracy = 该类占比）` | 一致 |
| 41 | P×I 查表（引用阶段二）· 宏 F1 0.3361 | 0.3361 | 0.336056 | `data/baseline_temporal_stats.json:results[baseline=Product × Issue 查表].macro_f1` | 一致 |
| 42 | P×I 查表（引用阶段二）· CI 下界 0.3352 | 0.3352 | 0.335245 | `data/baseline_temporal_stats.json:results[1].ci_lo` | 一致 |
| 43 | P×I 查表（引用阶段二）· CI 上界 0.3369 | 0.3369 | 0.336882 | `data/baseline_temporal_stats.json:results[1].ci_hi` | 一致 |

#### §5.2 表 2 外的正文论断 — 3 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 四个模型全部超过成功标准（多数类 +0.10） | 0.3496 | 0.37962 | `data/model_comparison.json:results[*].macro_f1 最小值 vs 0.2496+0.10` | 一致（≥ 成立） |
| 2 | validation 上 ML 三模型 0.497~0.535 vs 查表 0.3595（下限） | 0.497 | 0.496687 | `data/model_comparison.json:tuning.*.best.macro_f1 最小值 0.4967` | 一致 |
| 3 | validation 上 ML 三模型 0.497~0.535 vs 查表 0.3595（上限） | 0.535 | 0.535363 | `data/model_comparison.json:tuning.*.best.macro_f1 最大值 0.5354` | 一致 |

#### §5.3 表 3（GroupKFold 4 行） — 12 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | P×I×C 查表 · 时间划分 0.4797 | 0.4797 | 0.479672 | `data/model_comparison.json:results[key=lookup_pic].macro_f1` | 一致 |
| 2 | P×I×C 查表 · GroupKFold 0.3175 | 0.3175 | 0.317507 | `data/groupkfold_results.json:summary.models.lookup_pic.macro_f1_mean` | 一致 |
| 3 | P×I×C 查表 · 落差 -33.8% | -0.338 | -0.338075 | `data/groupkfold_results.json:summary.models.lookup_pic.relative_change_vs_temporal` | 一致 |
| 4 | MultinomialNB · 时间划分 0.4167 | 0.4167 | 0.41674 | `data/model_comparison.json:results[key=naive_bayes].macro_f1` | 一致 |
| 5 | MultinomialNB · GroupKFold 0.3936 | 0.3936 | 0.393624 | `data/groupkfold_results.json:summary.models.naive_bayes.macro_f1_mean` | 一致 |
| 6 | MultinomialNB · 落差 -5.5% | -0.055 | -0.055469 | `data/groupkfold_results.json:summary.models.naive_bayes.relative_change_vs_temporal` | 一致 |
| 7 | 逻辑回归 · 时间划分 0.3796 | 0.3796 | 0.37962 | `data/model_comparison.json:results[key=logistic_regression].macro_f1` | 一致 |
| 8 | 逻辑回归 · GroupKFold 0.3721 | 0.3721 | 0.37206 | `data/groupkfold_results.json:summary.models.logistic_regression.macro_f1_mean` | 一致 |
| 9 | 逻辑回归 · 落差 -2.0% | -0.02 | -0.019915 | `data/groupkfold_results.json:summary.models.logistic_regression.relative_change_vs_temporal` | 一致 |
| 10 | LightGBM · 时间划分 0.4068 | 0.4068 | 0.40682 | `data/model_comparison.json:results[key=lightgbm].macro_f1` | 一致 |
| 11 | LightGBM · GroupKFold 0.3285 | 0.3285 | 0.328509 | `data/groupkfold_results.json:summary.models.lightgbm.macro_f1_mean` | 一致 |
| 12 | LightGBM · 落差 -19.2% | -0.192 | -0.192495 | `data/groupkfold_results.json:summary.models.lightgbm.relative_change_vs_temporal` | 一致 |

#### §5.3 表 3 外的正文论断 — 5 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 落差排序 查表 > LightGBM > NB > LR | 0 | True | `data/groupkfold_results.json:summary.models.*.relative_change_vs_temporal` | 一致 |
| 2 | 查表 P×I×C 键命中行数三折恒为 0 | 0 | 0 | `data/hybrid_results.json:protocols.group_kfold.folds[*].lookup_levels.level1_pic_rows（三折合计）` | 一致 |
| 3 | 回退覆盖 99.999%+ 的行 | 0.99999 | 0.999993 | `data/groupkfold_results.json:folds[*].pi_coverage.row_covered_share 最小值` | 一致（≥ 成立） |
| 4 | 验证折 explanation 占比下限 58.9% | 0.589 | 0.588986 | `data/groupkfold_results.json:folds[*].val_class_distribution[explanation].share 最小值` | 一致 |
| 5 | 验证折 explanation 占比上限 82.8% | 0.828 | 0.828473 | `data/groupkfold_results.json:folds[*].val_class_distribution[explanation].share 最大值` | 一致 |

#### §5.4 消融与敏感性 — 22 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | A1 去 Company：逻辑回归 −0.1096 | -0.1096 | -0.109649 | `data/ablation_results.json:ablations.A1_features.runs[a1_logistic_regression_no_company].delta_vs_control` | 一致 |
| 2 | A1 去 Company：LightGBM −0.1414 | -0.1414 | -0.141354 | `…runs[a1_lightgbm_no_company].delta_vs_control` | 一致 |
| 3 | A1 去 Company：MultinomialNB −0.1957 | -0.1957 | -0.195748 | `…runs[a1_naive_bayes_no_company].delta_vs_control` | 一致 |
| 4 | NB 去 Company 后完全不预测非金钱类（F1 上限 0.0003） | 3.00e-04 | 0 | `…runs[a1_naive_bayes_no_company].f1_non_monetary` | 一致 |
| 5 | 去 State+Via 三模型变化 ≤0.0003 | 3.00e-04 | 2.56e-04 | `…runs[*_no_state_no_via].delta_vs_control 绝对值最大值` | 一致 |
| 6 | A2 关权重：逻辑回归 −0.1555 | -0.1555 | -0.155537 | `…ablations.A2_class_weight.runs[a2_logistic_regression_off].delta_vs_control` | 一致 |
| 7 | A2 关权重：LightGBM −0.1377 | -0.1377 | -0.137654 | `…runs[a2_lightgbm_off].delta_vs_control` | 一致 |
| 8 | 代价落在多数类 recall 0.4764（balanced） | 0.4764 | 0.47642 | `…runs[a2_logistic_regression_balanced].per_class['Closed with explanation'].recall` | 一致 |
| 9 | 代价落在多数类 recall 0.9810（off） | 0.981 | 0.980956 | `…runs[a2_logistic_regression_off].per_class['Closed with explanation'].recall` | 一致 |
| 10 | A3 逻辑回归 1% → 0.5007 | 0.5007 | 0.500689 | `…ablations.A3_learning_curve.runs[a3_logistic_regression_1].macro_f1` | 一致 |
| 11 | A3 逻辑回归 100% → 0.4968 | 0.4968 | 0.496829 | `…runs[a3_logistic_regression_100].macro_f1` | 一致 |
| 12 | A3 LightGBM 1% → 0.5192 | 0.5192 | 0.519213 | `…runs[a3_lightgbm_1].macro_f1` | 一致 |
| 13 | A3 LightGBM 100% → 0.4965 | 0.4965 | 0.496547 | `…runs[a3_lightgbm_100].macro_f1` | 一致 |
| 14 | 图 1 的 1% = 31,648 行 | 31,648 | 31,648 | `data/ablation_results.json:ablations.A3_learning_curve.sample_sizes['0.01']` | 一致 |
| 15 | A4 63 叶 → 127 叶 仅 +0.0023 | 0.0023 | 0.002256 | `…ablations.A4_hyperparameter.runs[a4_lightgbm_127].macro_f1 − runs[a4_lightgbm_63].macro_f1` | 一致 |
| 16 | 种子敏感性 LightGBM 0.4963（均值） | 0.4963 | 0.496251 | `data/ablation_results.json:seed_sensitivity.summary.mean` | 一致 |
| 17 | 种子敏感性 LightGBM ±0.0004（标准差） | 4.00e-04 | 3.72e-04 | `data/ablation_results.json:seed_sensitivity.summary.std` | 一致 |
| 18 | 受限 RF 对照规模 158 万行 | 1,582,390 | 1,582,390 | `data/ablation_results.json:random_forest.comparison.matched_scale` | 一致 |
| 19 | 受限 RF 宏 F1 0.4580 | 0.458 | 0.457987 | `…random_forest.run.macro_f1` | 一致 |
| 20 | 同规模 LightGBM 0.4974 | 0.4974 | 0.497425 | `…ablations.A3_learning_curve.runs[a3_lightgbm_50].macro_f1` | 一致 |
| 21 | RF 训练慢 2.1 倍 | 2.1 | 2.119 | `data/ablation_results.json:random_forest.comparison.rf_over_lgbm_time_ratio` | 一致 |
| 22 | RF 内存增量高 8.8 倍 | 8.8 | 8.752 | `data/ablation_results.json:random_forest.comparison.rf_over_lgbm_memory_ratio` | 一致 |

#### §5.5 混合方案验证 — 9 项（全部一致）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | validation 上 V1 混合 0.4032 | 0.4032 | 0.403196 | `data/hybrid_results.json:selection.variant_comparison_validation.hybrid_v1` | 一致 |
| 2 | validation 上纯查表 0.3634 | 0.3634 | 0.363383 | `data/hybrid_results.json:protocols.validation.schemes[key=lookup_pic].macro_f1` | 一致 |
| 3 | validation 上纯 NB 0.5354 | 0.5354 | 0.535363 | `data/hybrid_results.json:protocols.validation.schemes[key=naive_bayes].macro_f1` | 一致 |
| 4 | GroupKFold 上混合与纯 NB 逐位相等 | 0 | 0 | `data/hybrid_results.json:protocols.group_kfold.folds[*].schemes[hybrid_v1 vs naive_bayes]` | 一致 |
| 5 | 测试集混合 0.4807 | 0.4807 | 0.480687 | `data/error_analysis_results.json:final_confirmation.rows[key=selected].macro_f1` | 一致 |
| 6 | 相对查表宏 F1 仅 +0.0010 | 0.001 | 0.001015 | `final_confirmation.rows[selected].macro_f1 − data/model_comparison.json:results[lookup_pic].macro_f1` | 一致 |
| 7 | accuracy 反降 0.0005 | -5.00e-04 | -4.96e-04 | `data/error_analysis_results.json:final_confirmation.paired_change_vs_lookup.accuracy_delta` | 一致 |
| 8 | 净 −5,541 行 | -5,541 | -5,541 | `data/error_analysis_results.json:final_confirmation.paired_change_vs_lookup.net_gain_rows` | 一致 |
| 9 | McNemar 精确检验 p≈0 | 0 | 0 | `data/error_analysis_results.json:final_confirmation.paired_change_vs_lookup.mcnemar_exact_p` | 一致 |

#### §6 错误分析 — 30 项（PASS 25、FAIL 4、NOTE 1）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 查表最大错误格 non-monetary→explanation 44.4% | 0.444 | 0.443946 | `data/error_analysis_results.json:failure_taxonomy.dominant_cell.lookup_pic.share_of_true_class` | 一致 |
| 2 | 混合序列同格 44.4% | 0.444 | 0.443892 | `…dominant_cell.selected.share_of_true_class` | 一致 |
| 3 | NB explanation→non-monetary 57.0% | 0.57 | 0.570155 | `…dominant_cell.naive_bayes.share_of_true_class` | 一致 |
| 4 | LightGBM explanation→non-monetary 56.2% | 0.562 | 0.56185 | `…dominant_cell.lightgbm.share_of_true_class` | 一致 |
| 5 | 混合序列全部错误 98.0% 落在无救济边界 | 0.98 | 0.9801 | `…failure_taxonomy.no_relief_boundary_share.selected` | 一致 |
| 6 | 金钱漏报率 查表 92.9% | 0.929 | 0.929041 | `…by_scheme.lookup_pic.cells.mon_to_exp.share_of_true_class` | 一致 |
| 7 | 金钱漏报率 NB 16.9% | 0.169 | 0.168521 | `…by_scheme.naive_bayes.cells.mon_to_exp.share_of_true_class` | 一致 |
| 8 | 金钱漏报率 LightGBM 6.2% | 0.062 | 0.061508 | `…by_scheme.lightgbm.cells.mon_to_exp.share_of_true_class` | 一致 |
| 9 | 金钱误报率 查表 0.1% | 0.001 | 9.77e-04 | `…by_scheme.lookup_pic.cells.exp_to_mon.share_of_true_class` | 一致 |
| 10 | 金钱误报率 NB 3.2% | 0.032 | 0.032234 | `…by_scheme.naive_bayes.cells.exp_to_mon.share_of_true_class` | 一致 |
| 11 | 金钱误报率 LightGBM 4.6% | 0.046 | 0.045848 | `…by_scheme.lightgbm.cells.exp_to_mon.share_of_true_class` | 一致 |
| 12 | 「漏报率」若按 1−recall 计（查表） | 0.929 | 0.93248 | `data/error_analysis_results.json:monetary.by_scheme.lookup_pic.recall → 1−recall` | 口径注记 |
| 13 | 征信类占 88.4% 行 | 0.884 | 0.883987 | `data/error_analysis_results.json:subgroups.groups.product[label=Credit reporting...].share_of_test` | 一致 |
| 14 | 征信类宏 F1 0.4344 | 0.4344 | 0.434436 | `…subgroups.groups.product[...].macro_f1` | 一致 |
| 15 | 征信类金钱 F1 0.0009 | 9.00e-04 | 9.17e-04 | `…subgroups.groups.product[...].per_class_f1.monetary` | 一致 |
| 16 | 其他 3 类金钱 F1 0.4919 | 0.4919 | 0.49191 | `…subgroups.groups.product[label=其他 3 类].per_class_f1.monetary` | 一致 |
| 17 | 公司已见宏 F1 0.4807 | 0.4807 | 0.480735 | `…subgroups.groups.company_seen[label=公司已见].macro_f1` | 一致 |
| 18 | 公司未见宏 F1 0.3201 | 0.3201 | 0.320053 | `…subgroups.groups.company_seen[label=公司未见].macro_f1` | 一致 |
| 19 | 已见/未见落差 −0.1607 | -0.1607 | -0.160682 | `…company_seen[公司未见].macro_f1 − [公司已见].macro_f1` | 一致 |
| 20 | 2024 年宏 F1 0.5310 | 0.531 | 0.530993 | `…subgroups.groups.year[label=2024 年].macro_f1` | 一致 |
| 21 | 2025 年宏 F1 0.4831 | 0.4831 | 0.483074 | `…subgroups.groups.year[label=2025 年].macro_f1` | 一致 |
| 22 | 2026 年宏 F1 0.4158 | 0.4158 | 0.415803 | `…subgroups.groups.year[label=2026 年].macro_f1` | 一致 |
| 23 | 从 275 万候选行中抽 30 行 | 2,756,862 | 2,756,862 | `data/error_analysis_results.json:disagreement_cases.n_candidates` | 一致 |
| 24 | 抽样 30 行 | 30 | 30 | `data/error_analysis_results.json:disagreement_cases.n_picked` | 一致 |
| 25 | 两人完全一致 18/30（60%） | 18 | 30 | `data/disagreement_cases.csv:结论 vs data/disagreement_cases_review.csv:结论（按 row_index 对齐）` | **不一致** |
| 26 | 12 处分歧均为「一方选边、另一方认为两可」 | 12 | 0 | `data/disagreement_cases.csv:结论 vs data/disagreement_cases_review.csv:结论` | **不一致** |
| 27 | 无一行为正面冲突（一方选查表、另一方选 NB） | 0 | 0 | `…同上（正面冲突行数）` | 一致 |
| 28 | 赵 23/24（24 次选边、23 次命中） | 23 | 24 | `data/disagreement_cases.csv / disagreement_cases_review.csv:结论 + lookup_correct/nb_correct` | **不一致** |
| 29 | 周 12/12 | 12 | 25 | `同上` | **不一致** |
| 30 | row 3549658 vs 1699716/1802373 五特征相同、真值相反 | 1 | 1 | `data/disagreement_cases.csv 按 5 个特征分组后真值不唯一的组数（该组含这 3 行）` | 一致 |

#### §7 模型选择决策 — 12 项（PASS 11、FAIL 1）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 查表遇新公司垮掉 33.8% | 0.338 | 0.338075 | `data/groupkfold_results.json:summary.models.lookup_pic.relative_change_vs_temporal` | 一致 |
| 2 | 查表金钱类召回 6.8% | 0.068 | 0.06752 | `data/error_analysis_results.json:monetary.by_scheme.lookup_pic.recall` | 一致 |
| 3 | NB validation 0.5354 | 0.5354 | 0.535363 | `data/model_comparison.json:tuning.naive_bayes.best.macro_f1` | 一致 |
| 4 | NB GroupKFold 0.3936 | 0.3936 | 0.393624 | `data/groupkfold_results.json:summary.models.naive_bayes.macro_f1_mean` | 一致 |
| 5 | NB 测试集 0.4167 超过成功标准 +0.167 | 0.167 | 0.167108 | `results[naive_bayes].macro_f1 − baseline_temporal_stats.json:results[0].macro_f1` | 一致 |
| 6 | NB 跨公司落差 −5.5% | -0.055 | -0.055469 | `data/groupkfold_results.json:summary.models.naive_bayes.relative_change_vs_temporal` | 一致 |
| 7 | NB 全量训练 0.4 秒（下限） | 0.4 | 0.4 | `data/model_comparison.json:results[naive_bayes].train_seconds` | 一致 |
| 8 | NB 全量训练 0.8 秒（上限） | 0.8 | 0.8 | `data/error_analysis_results.json:final_confirmation.rows[naive_bayes].train_seconds` | 一致 |
| 9 | NB 内存增量 <250 MB | 250 | 226.9 | `data/model_comparison.json:results[naive_bayes].memory_delta_mb（227 MB）` | 一致（≤ 成立） |
| 10 | NB 金钱类召回 82.3% | 0.823 | 0.823423 | `data/error_analysis_results.json:monetary.by_scheme.naive_bayes.recall` | 一致 |
| 11 | NB 是四个方案中金钱类召回「最高的之一」 | 0 | 0.102163 | `data/error_analysis_results.json:monetary.by_scheme.lightgbm.recall(0.9256) vs naive_bayes.recall(0.8234)` | **不一致** |
| 12 | NB accuracy 0.4727 | 0.4727 | 0.472682 | `data/model_comparison.json:results[naive_bayes].accuracy` | 一致 |

#### §8 局限性与风险 — 7 项（PASS 6、SKIP 1）

| # | 报告原文（摘） | 报告值 | 实测值 | 来源字段 | 判定 |
|---|---|---|---|---|---|
| 1 | 分数天花板约 0.48 | 0.48 | 0.479672 | `data/model_comparison.json:results[*].macro_f1 最大值` | 一致 |
| 2 | 叙述文本字段缺失 76.9% | 0.769 | 0.769447 | `data/full_stats.json:missing_rates[column=Consumer complaint narrative].missing_rate` | 一致 |
| 3 | 叙述字段缺失「逐年恶化」 | — | — | `无逐年序列（full_stats.missing_rates 只有整体值）` | 无法核对 |
| 4 | 测试集使用 2 次 | 2 | 2 | `data/error_analysis_results.json:meta.test_use_count` | 一致 |
| 5 | 金钱类测试集 64,544 行 | 64,544 | 64,544 | `data/error_analysis_results.json:monetary.support` | 一致 |
| 6 | 金钱类占 0.58% | 0.0058 | 0.005783 | `data/error_analysis_results.json:monetary.support_share` | 一致 |
| 7 | 204 个 pytest 全绿 | 204 | 204 | `scripts_dev/pytest_output.txt:末尾「204 passed in 10.42s」` | 一致 |

### 3.3 不一致逐条说明（①-⑤ 覆盖台账 6 条 FAIL，⑥ 为同源表述）

#### ① §3 「State 6 个取值」→ 实际是 64

- 报告原文：「全部特征是类别型且基数悬殊（State 6 个取值到 Company 6,767 个）」。
- 实测：`State` 在训练集里是 **64** 个取值（one-hot 展开 64 列：`Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6`，见 `data/model_full_terminal_output.txt` L49 与 `model_comparison.json:meta`）。**6 是 `Submitted via` 的取值数**。
- 判断：两列的取值数写串了。改法是把「State 6 个」改成「State 64 个」，或改成「Submitted via 6 个」——两者都成立，但当前写法不成立。这是全文唯一一处硬性事实错误。

#### ② §6 「两人完全一致 18/30（60%）」→ 仓库里两份判读是 30/30 全同

- 报告原文：「两人完全一致 18/30（60%），且无一行为正面冲突……12 处分歧均为『一方选边、另一方认为两可』」。
- 实测：`data/disagreement_cases.csv` 的 `结论` 列与 `data/disagreement_cases_review.csv` 的 `结论` 列，按 `row_index` 对齐后**逐行完全相同（30/30 = 100%）**，两边的分布都是「查表合理 14 / NB 合理 11 / 两个都说得通 5」。因此分歧数是 **0**，不是 12。
- 判断（台账里这条算 **2 项 FAIL**：18/30、12 处分歧）：两者都无法由仓库产物复现。两种可能——(a) 报告写的是口头比对的结果，没有落盘；(b) 第二份判读是照抄第一份，那么「独立判读」这个前提本身需要复核。无论哪种，**报告不能引用仓库里没有的分歧分布**。顺带说明：我上一版报告里写的「第二份判读在仓库外」是错的，仓库里确实有第二个判读文件，只是它与第一份完全一致。

#### ③ §6 「赵 23/24」→ 实测 25 次选边 / 24 次命中

- 报告原文：「人类选边时选中的几乎总是实际命中的模型（赵 23/24、周 12/12）」。
- 实测：两份 CSV 的选边次数都是 **25**（14 次选查表 + 11 次选 NB），命中 **24** 次；唯一一次「选错」是 row 1238959（判「查表合理」，但该行 NB 才对）。
- 判断：分子 24 对得上（因为 25 次里错 1 次），但分母 24 与实测 25 不符；这属于「凑成整比例」的写法，建议改成 24/25。

#### ④ §6 「周 12/12」→ 仓库里没有任何一份判读是 12 次选边

- 实测：另一份 CSV 同样是 25 次选边 / 24 次命中。**12 这个分母在仓库里找不到任何对应物**。
- 判断：无法核对，且与现有数据冲突。若 12 指的是「另一人只判了 12 行」，那这 12 行没有落盘；如果是笔误，应删掉或改成与 ②③ 一致的数字。

#### ⑤ §7 「NB 是四个方案中金钱类召回最高的之一（82.3%）」→ LightGBM 92.6% 明显更高

- 报告原文：「NB 是四个方案中金钱类召回最高的之一（82.3%），对『消费者能否获得金钱救济』这一利益最相关的类最敏感」。
- 实测：`data/error_analysis_results.json:monetary.by_scheme` 四个方案的金钱类召回为 查表 **6.8%** / NB **82.3%** / LightGBM **92.6%** / 混合 **7.4%**。NB 排**第二**，与第一名差 10.3 个百分点。
- 判断：82.3% 这个数字本身对，但「最高的之一」不成立——四个方案里有一个比它高 10 个点，「之一」在这里是修辞而非事实。这句是选型理由的第 5 条，若被追问会很尴尬，建议改成「召回第二高，仅次于 LightGBM（92.6%）」。

#### ⑥ §7 同一句的连带问题：「最敏感」

- 该句还把 NB 说成对金钱类「最敏感」。实测：LightGBM 召回 92.6%（更高）、但误报率 4.6%（比 NB 的 3.2% 更差）；NB 则是召回低 10.3 点、金钱类 precision 高 3.5 点（0.1828 vs 0.1478）。这是「召回归 LightGBM、精度归 NB」的权衡关系，不是 NB 单向更敏感。
- 判断：这属于表述放大，与 ⑤ 同源。记录在此，不单独计为第 7 处。

### 3.4 三处口径问题（数字可溯源，但标签或前提需修正）

**（a）§6「漏报率」的口径偏窄。** 报告写「漏报率（monetary→无救济）查表 92.9%、NB 16.9%、LightGBM 6.2%」，这三个值在 JSON 里对应的是 `mon_to_exp`（金钱→**explanation**）单格占该类真实样本的比例：0.929041 / 0.168521 / 0.061508。但括注写的是「→无救济」，而「无救济」包含 explanation 与 non-monetary 两类；真正的漏报率（1 − recall）是 **93.2% / 17.7% / 7.4%**，差额来自 `mon_to_nonmon` 那一格。数字没错，标签窄了一格。误报率一侧同理（`exp_to_mon` 单格 0.098% / 3.22% / 4.58%），但量级不受影响。

**（b）§5.1「随机森林全量外推约 15 GB」与仓库里另一处外推差 4 倍。** 15 GB 来自 pilot 终端输出的「×14.9」（997 MB × 14.9 ≈ 14.9 GB，100 棵树）。而 `data/ablation_results.json:random_forest.scale_decision` 用 20 万 / 100 万 / 158 万三点标定，把「全量 3,164,780 行的 **50 树** RF」外推为 **3,614 MB**。两者配置不同（树数差一倍、样本差 5 倍），不能直接比，所以不算错——但报告只引了大的那个数，读者若翻到 ablation 会困惑。建议加一句「按 100 树线性外推」。

**（c）§4「五个实验脚本总运行时间均在 40 分钟以内」。** 六个脚本实测耗时 174.4s / 882.2s / 431.0s / 1,361.1s / 109.4s / 206.7s，**逐个**都在 40 分钟内（最长 22.7 分钟），按「每个脚本各自」读成立；若读成「合计」则是 69.4 分钟，不成立。另有一处小出入：阶段三的实验脚本实为 **6 个**（pilot / full / groupkfold / ablation / hybrid / error_analysis），报告说「五个」。

### 3.5 五条无法核对（缺来源，不硬判）

| 报告论断 | 为什么核不了 |
|---|---|
| §0「阶段二反馈（得分 85）」 | 外部评分，仓库内无记录 |
| §2「16,545,376 / 16,270,799」 | 报告正文未引用这两个样本量（来源已定位：`full_stats.json:totals.raw_rows` / `.valid_rows`，分别为 16,545,376 / 16,270,799，与简报给的值一致） |
| §2「测试集类占比 59.9% / 39.6% / 0.58%」 | 报告没有整句引用（来源：`baseline_temporal_stats.json:test_distribution` = 0.598588 / 0.395629 / 0.005783，与简报一致） |
| §8「叙述文本缺失逐年恶化」 | 仓库里只有整体缺失率 76.9%（`full_stats.json:missing_rates`），没有逐年序列，「逐年」这一层无法核对 |
| §6 两人判读的「独立」性 | 两份 CSV 完全一致，无法证明是两次独立判读（见 ②） |

### 3.6 另外三处值得你知道、但不构成数字不一致

- **§5.2 表 2 的多数类 accuracy 0.5986 在 JSON 里没有直接字段**，它是「多数类分类器的 accuracy = explanation 类占比」的等价推导（`test_distribution['Closed with explanation'].share = 0.598588`）。数值对，但报告若被要求给来源，得写推导而非引用。
- **§5.1 表 1 是 8 行、`pilot_results.json` 是 9 条**：报告把「多数类 0.2401 / 0.01s / 7MB」与 「P×I 查表 0.2401 / 0.47s / 144MB」合并成一行「多数类 / P×I 查表 0.2401 / <0.5 / ≤144」，合并本身没错（宏 F1 恰好相同），但把两行的不同成本压成上界，读者看不到 P×I 查表其实比多数类贵 60 倍。
- **§5.3 表 3 的「落差 −33.8%」用的是 `relative_change_vs_temporal`（相对变化）**，而 §1 摘要写「约三分之一（−33.8%）来自公司记忆」——这是**相对**降幅，不是「0.4797 里有 33.8% 是背公司」。换算成绝对量：0.4797 → 0.3175，落差 0.1622，占原分数的 33.8%，但占满分的 16.2%。报告在 §5.3 写的是「0.4797 里约三分之一是背公司」，严格说不准确：三分之一是**相对**口径。

## 4. 结论

**任务 A：全部通过。** 793 项数字重算 0 处不一致；pytest 204 passed；NB 冒烟复跑 0.416740 与 JSON 逐位相同。

**任务 B：发现 6 处不一致，另有 3 处口径/前提需修正。** 报告的**数据层是干净的**——三张表 79 个数字、所有从 JSON 取值的指标全部一致；问题集中在**表述层**：一处特征基数写串、一组人工判读统计（18/30、12 处、23/24、12/12）在仓库里找不到对应物、一处选型理由把「第二」说成「最高之一」。

不一致清单（按严重度）：

| # | 位置 | 报告写的 | 仓库实际 | 严重度 |
|---|---|---|---|---|
| 1 | §3 | State 6 个取值 | State 64 个（6 是 Submitted via） | 高：硬性事实错误 |
| 2 | §6 | 两人一致 18/30 | 两份 CSV 30/30 逐行全同 | 高：无法复现，且动摇「独立判读」前提 |
| 3 | §6 | 12 处分歧 | 分歧 0 处 | 高：无法复现 |
| 4 | §6 | 赵 23/24 | 25 次选边 / 24 次命中 | 中：分子对、分母错 |
| 5 | §6 | 周 12/12 | 仓库内无任何一份是 12 次选边（两份都是 25/24） | 高：分母不存在 |
| 6 | §7 | NB 金钱召回「最高的之一」 | 排第二（82.3% vs LightGBM 92.6%） | 中：影响选型论证 |

另有一处同源表述（§7 同句「最敏感」，见 3.3 ⑥）与上表第 6 条同句，未单列为 FAIL。

口径注记 3 处：§6 漏报率标签窄一格（92.9% 是 mon→explanation 单格，1−recall 为 93.2%）；§5.1 RF 全量外推 15 GB 与仓库另一处 3.6 GB 并存（树数不同）；§4「五个脚本」实为六个、「40 分钟内」只在「逐个」读法下成立。

观察（不计入 FAIL）：§5.3「0.4797 里约三分之一是背公司」严格说是**相对**降幅 33.8%，绝对落差 0.1622。

按验收标准，以上全部**原样记录，未修改报告草稿一个字**，也未修改任何 `data/`、`src/` 文件。

## 5. 执行过的命令历史（精确命令行）

工作目录一律为 `D:\Project\2026python\cfpb-project\cfpb-complaint-analysis`。

### 5.1 任务 A 阶段的只读探查（不改动任何文件）

```bash
ls -d /d/project; ls /d/ | head -50
ls -la "/d/Project/2026python/cfpb-project/cfpb-complaint-analysis"
ls -la data docs src tests scripts_dev          # 结果：scripts_dev 不存在，docs 下无 phase3 草稿
git status --short | head -40; git log --oneline -8
ls docs/ && find . -maxdepth 3 -iname "*phase3*" -o -maxdepth 3 -iname "*report_draft*"
head -3 data/disagreement_cases.csv    # 查看人工判读列（只读）
grep -n "add_argument\|argparse\|def main" src/model_full.py   # 确认无单模型参数
grep -n "多项式 NB\|naive_bayes\|MultinomialNB\|def evaluate\|def predict_chunked" src/model_full.py
grep -rn "def bootstrap_macro_f1" -A 40 src/baseline_temporal.py
sed -n 930,1010p src/model_full.py; sed -n 1230,1270p src/model_full.py
sed -n 1101,1160p src/model_full.py; sed -n 425,450p src/model_full.py; sed -n 1476,1560p src/model_full.py
# 若干次 python -c 只读探查（json.load + print 结构/键路径/字段值），无写操作
```

### 5.2 任务 B 阶段的只读探查

```bash
wc -l docs/phase3_report_draft.md          # 151 行（草稿就位后确认）
# python -c 逐节探查 error_analysis_results / ablation / split_stats / full_stats / baseline_temporal_stats 的
# 键路径与取值；pandas 读两份 disagreement CSV 做按 row_index 的对齐统计
grep -rn "13\.2%" --include=*.json --include=*.md data docs      # 追金钱救济率来源
grep -rln "赵伟翔\|周恒毅" --include=*.csv --include=*.json --include=*.md .   # 找有没有第三份判读
grep -rn "18/30\|23/24\|12/12" --include=*.md --include=*.json .              # 找 18/30 的出处
```

### 5.3 实际执行的验证命令（按顺序）

```bash
cd "/d/Project/2026python/cfpb-project/cfpb-complaint-analysis"
mkdir -p scripts_dev
"C:/Users/ASUS/anaconda3/python.exe" -m pytest -q > scripts_dev/pytest_output.txt 2>&1
"C:/Users/ASUS/anaconda3/python.exe" -c "import sys, sklearn, pandas, numpy, lightgbm, duckdb, psutil, pytest"   # 版本采集
"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/verify_phase3.py          # 任务 A：793 项数字重算
"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/verify_nb_rerun.py > scripts_dev/verify_nb_rerun_output.txt 2>&1
"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/verify_report.py          # 任务 B：208 项报告校对
"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/make_verification_doc.py  # 生成 1-2 章
"C:/Users/ASUS/anaconda3/python.exe" scripts_dev/write_taskb_section.py    # 生成 3-5 章与附录
```

### 5.4 本次新增的文件（全部在 `src/`、`data/`、报告草稿之外）

| 路径 | 用途 |
|---|---|
| `scripts_dev/pytest_output.txt` | pytest 原始输出（附录 A） |
| `scripts_dev/verify_phase3.py` | 任务 A 数字重算脚本 |
| `scripts_dev/verify_phase3_result.json` | 793 项核对流水 |
| `scripts_dev/verify_nb_rerun.py` | NB 冒烟复跑脚本 |
| `scripts_dev/verify_nb_rerun_output.txt` / `_result.json` | NB 复跑输出与结果（附录 B） |
| `scripts_dev/verify_report.py` | 任务 B 报告校对脚本（208 条规则） |
| `scripts_dev/verify_report_result.json` | 208 项报告核对流水 |
| `scripts_dev/make_verification_doc.py` / `write_taskb_section.py` | 本报告生成脚本 |
| `docs/verification_phase3.md` | 本报告 |

## 附录 A：`pytest -q` 原始输出

命令：`"C:/Users/ASUS/anaconda3/python.exe" -m pytest -q`（工作目录=仓库根）

```
........................................................................ [ 35%]
........................................................................ [ 70%]
............................................................             [100%]
204 passed in 10.42s
```

## 附录 B：NB 冒烟复跑原始输出

```
[1/5] 读训练集（与 model_full.py 同一 load_parquet）
  读入 训练集：train.parquet，4,456,111 行 × 7 列，0.2s，内存 242 MB
      4,456,111 行
[2/5] 全量 train 上拟合 one-hot 编码器（fit_final_one_hot 的同一步）
  one-hot 编码器：5 个特征 → 7,030 列（Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6）
      4,456,111 × 7,030，22.3M 非零元，float32，4.2s
[3/5] MultinomialNB(alpha=0.1) 全量拟合
      0.44s，classes_=[np.int8(0), np.int8(1), np.int8(2)]
[4/5] 读测试集并分块预测（predict_codes_one_hot，chunk=1,000,000）
  读入 测试集：test.parquet，11,160,958 行 × 7 列，0.3s，内存 411 MB
      11,160,958 行，16.8s
[5/5] metrics_from_codes（与脚本同一函数，Bootstrap 1000 / 种子 42）
      macro F1 0.416740 [0.416049, 0.417451]  accuracy 0.472682

  复跑 macro F1 = 0.416740
  JSON 记录     = 0.416740（data/model_comparison.json:results[key=naive_bayes]）
  差值          = +0.00e+00（容差 ±1e-3）→ PASS
  逐位相同      = True
  accuracy 复跑 0.472682 vs JSON 0.472682（差 +0.00e+00）
  混淆矩阵一致  = True
  总用时        22.4s
```

---

**一句话总结：PASS 991 / FAIL 6**（总核对 1,003 项 = 任务 A 793 + 任务 B 208 + pytest 1 + NB 复跑 1；另有 SKIP 5 项无法核对、口径注记 1 项）。
