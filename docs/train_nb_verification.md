# 阶段四 T3 可复现性验收：`src/train_nb.py`

- 验收时间：2026-12-12（本地时间）
- 仓库：`D:\project\2026python\cfpb-project\cfpb-complaint-analysis`
- 解释器：`C:\Users\ASUS\anaconda3\python.exe`（Python 3.13.9）
- 环境：scikit-learn 1.7.2、joblib 1.5.2、numpy 2.3.5、pandas 2.3.3、pyarrow 21.0.0
- 输入：`data/train.parquet`（4,456,111 行）
- 范围声明：本文件只记录验证命令与输出。**未读取测试集**；第二次运行的产物写进仓库外的临时目录
  `C:\Users\ASUS\AppData\Local\Temp\nb_v1_recheck`，不进入 git。

## 0. 验收口径

任务书要求"字节级"，但 `joblib` 产物天然带写入时刻的元信息（本轮实测还包含 bundle 自身的
`created_at` 字段），同一份数据两次导出的 sha256 必然不同。因此按任务书给的第二档执行：

| 对象 | 验收方式 | 通过条件 |
|---|---|---|
| `nb_v1.joblib` | 等价性验证 | 加载两份产物，对**同一批构造输入**比较预测概率：逐位相同（`np.array_equal` 为 `True`、`tobytes()` 相等、最大绝对差 0.0） |
| `nb_v1.model_card.json` | 逐键比对 | 除 `trained_at`（时间戳）与 `measurements`（耗时/峰值内存，测量值）外，其余字段完全一致；顶层键集合相同 |

构造输入覆盖：**5 个特征的全部 7,030 个合法取值各一行**（该特征取该值，其余特征固定为各自
首个类别）+ 每个特征一个训练期未见的取值（5 行）+ 5 个特征全部未见（1 行），共 7,036 行。

## 1. 连续运行两次

```bash
cd /d/project/2026python/cfpb-project/cfpb-complaint-analysis
rm -rf models "C:/Users/ASUS/AppData/Local/Temp/nb_v1_recheck"

# 第一次：默认参数（--train data/train.parquet --out-dir models --version nb_v1）
C:/Users/ASUS/anaconda3/python.exe src/train_nb.py

# 第二次：只把 --out-dir 指向临时目录，其余完全相同
C:/Users/ASUS/anaconda3/python.exe src/train_nb.py --out-dir "C:/Users/ASUS/AppData/Local/Temp/nb_v1_recheck"
```

第一次输出（退出码 0）：

```
训练 MultinomialNB(alpha=0.1) → D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\models\nb_v1.joblib
  训练集：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\data\train.parquet
  读入 训练集：train.parquet，4,456,111 行 × 8 列，0.3s，内存 284 MB
[1/4] guard_final_fit: 拟合行数 4,456,111，日期 2011-12-01 ~ 2023-12-31，cutoff 2023-12-31 → PASS
[2/4] 训练集指纹（sha256-sorted-complaint-id-v1）：cdfa06fad115ae6f…（4,456,111 行，0.28s）
      标签编码：Closed with explanation=3,241,587 / Closed with non-monetary relief=1,067,875 / Closed with monetary relief=146,649
  one-hot 编码器：5 个特征 → 7,030 列（Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6）
[3/4] MultinomialNB(alpha=0.1) 拟合完成：7,030 列 / 22.28M 非零元，编码 4.40s，拟合 0.47s，峰值 RSS 986 MB
[4/4] 回读自检通过：nb_v1.joblib 可加载，单条未见公司输入 → 概率行和 1.000000000000
  产物：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\models\nb_v1.joblib（0.13 MB）
  模型卡：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\models\nb_v1.model_card.json
  训练行数 4,456,111，one-hot 7,030 列，峰值 RSS 986 MB / 预算 4,096 MB → 达标
  总用时 5.7s
```

第二次输出（退出码 0）：

```
训练 MultinomialNB(alpha=0.1) → C:\Users\ASUS\AppData\Local\Temp\nb_v1_recheck\nb_v1.joblib
  训练集：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\data\train.parquet
  读入 训练集：train.parquet，4,456,111 行 × 8 列，0.2s，内存 283 MB
[1/4] guard_final_fit: 拟合行数 4,456,111，日期 2011-12-01 ~ 2023-12-31，cutoff 2023-12-31 → PASS
[2/4] 训练集指纹（sha256-sorted-complaint-id-v1）：cdfa06fad115ae6f…（4,456,111 行，0.27s）
      标签编码：Closed with explanation=3,241,587 / Closed with non-monetary relief=1,067,875 / Closed with monetary relief=146,649
  one-hot 编码器：5 个特征 → 7,030 列（Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6）
[3/4] MultinomialNB(alpha=0.1) 拟合完成：7,030 列 / 22.28M 非零元，编码 4.19s，拟合 0.43s，峰值 RSS 1,009 MB
[4/4] 回读自检通过：nb_v1.joblib 可加载，单条未见公司输入 → 概率行和 1.000000000000
  产物：C:\Users\ASUS\AppData\Local\Temp\nb_v1_recheck\nb_v1.joblib（0.13 MB）
  模型卡：C:\Users\ASUS\AppData\Local\Temp\nb_v1_recheck\nb_v1.model_card.json
  训练行数 4,456,111，one-hot 7,030 列，峰值 RSS 1,009 MB / 预算 4,096 MB → 达标
  总用时 5.3s
```

两次的编码器形状（7,030 列，逐特征 15/178/6767/64/6）、三类的训练期计数、指纹摘要完全一致；
只有耗时与峰值内存不同。

## 2. 产物比对

```bash
C:/Users/ASUS/anaconda3/python.exe - <<'SCRIPT_EOF'
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src")
import train_nb as T

A = Path("models")                                            # 第一次：默认 --out-dir
B = Path("C:/Users/ASUS/AppData/Local/Temp/nb_v1_recheck")    # 第二次：--out-dir 指向临时目录

print("== 1. 文件字节层 ==")
for name in ("nb_v1.joblib", "nb_v1.model_card.json"):
    ha = hashlib.sha256((A / name).read_bytes()).hexdigest()
    hb = hashlib.sha256((B / name).read_bytes()).hexdigest()
    print(f"{name:24s} {A.joinpath(name).stat().st_size:>7d} B  sha256={ha[:16]}…  (models/)")
    print(f"{'':24s} {B.joinpath(name).stat().st_size:>7d} B  sha256={hb[:16]}…  (临时目录)  字节相同: {ha == hb}")

print("\n== 2. joblib 等价性（同一批构造输入）==")
ba, bb = T.load_bundle(A / "nb_v1.joblib"), T.load_bundle(B / "nb_v1.joblib")
first = {c: cats[0] for c, cats in zip(ba["features"], ba["encoder"].categories_)}
rows = []
for col, cats in zip(ba["features"], ba["encoder"].categories_):
    for v in cats:                       # 每个合法取值各一行（其余特征固定为首类别）
        rows.append({**first, col: v})
for col in ba["features"]:               # 每个特征一个训练期未见的取值
    rows.append({**first, col: f"__UNSEEN_{col}__"})
rows.append({c: f"__UNSEEN_{c}__" for c in ba["features"]})   # 全未见
frame = pd.DataFrame(rows)
n_legal = sum(len(c) for c in ba["encoder"].categories_)
print(f"构造输入 {len(frame)} 行 = 全部合法取值 {n_legal} + 单特征未见 {len(ba['features'])} + 全未见 1")
pa, pb = T.predict_proba(ba, frame), T.predict_proba(bb, frame)
print("概率形状:", pa.shape, pb.shape)
print("逐位相同 np.array_equal:", np.array_equal(pa, pb))
print("字节流相同 tobytes     :", pa.tobytes() == pb.tobytes())
print("最大绝对差            :", float(np.abs(pa - pb).max()))
print("概率行和 min / max     : %.15f / %.15f" % (pa.sum(1).min(), pa.sum(1).max()))
print("argmax 标签相同        :", np.array_equal(T.predict_labels(ba, frame), T.predict_labels(bb, frame)))
print("feature_log_prob_ 相同 :", np.array_equal(ba["model"].feature_log_prob_, bb["model"].feature_log_prob_))
print("class_log_prior_  相同 :", np.array_equal(ba["model"].class_log_prior_, bb["model"].class_log_prior_))
print("编码器类别表逐列相同   :", all(np.array_equal(x, y) for x, y in zip(ba["encoder"].categories_, bb["encoder"].categories_)))
print("训练集指纹相同         :", ba["train"]["fingerprint"] == bb["train"]["fingerprint"],
      ba["train"]["fingerprint"]["sha256"][:16] + "…")

print("\n== 3. model_card.json 逐键比对 ==")
ca = json.loads((A / "nb_v1.model_card.json").read_text(encoding="utf-8"))
cb = json.loads((B / "nb_v1.model_card.json").read_text(encoding="utf-8"))
print("顶层键集合相同  :", sorted(ca) == sorted(cb))
diff = sorted(k for k in ca if ca[k] != cb[k])
print("顶层不同键      :", diff)
print("除 trained_at 与 measurements 外完全一致:",
      sorted(ca) == sorted(cb) and all(k in ("trained_at", "measurements") for k in diff))
print("measurements 内不同子键:", sorted(k for k in ca["measurements"] if ca["measurements"][k] != cb["measurements"][k]))
print("trained_at:", ca["trained_at"], "|", cb["trained_at"])
print("alpha / 行数 / 指纹 / 类别顺序 / 环境版本相同:",
      ca["training"]["alpha"] == cb["training"]["alpha"],
      ca["training"]["rows"] == cb["training"]["rows"],
      ca["training"]["fingerprint"]["sha256"] == cb["training"]["fingerprint"]["sha256"],
      ca["labels"] == cb["labels"], ca["environment"] == cb["environment"])
SCRIPT_EOF
```

输出（原文，未编辑）：

```
== 1. 文件字节层 ==
nb_v1.joblib              133951 B  sha256=dda6a778029d6b93…  (models/)
                          133951 B  sha256=07ffa14884e45ac8…  (临时目录)  字节相同: False
nb_v1.model_card.json       3667 B  sha256=51144ad603f64658…  (models/)
                            3669 B  sha256=250cc72b6f19efd2…  (临时目录)  字节相同: False

== 2. joblib 等价性（同一批构造输入）==
构造输入 7036 行 = 全部合法取值 7030 + 单特征未见 5 + 全未见 1
概率形状: (7036, 3) (7036, 3)
逐位相同 np.array_equal: True
字节流相同 tobytes     : True
最大绝对差            : 0.0
概率行和 min / max     : 0.999999999999996 / 1.000000000000004
argmax 标签相同        : True
feature_log_prob_ 相同 : True
class_log_prior_  相同 : True
编码器类别表逐列相同   : True
训练集指纹相同         : True cdfa06fad115ae6f…

== 3. model_card.json 逐键比对 ==
顶层键集合相同  : True
顶层不同键      : ['measurements', 'trained_at']
除 trained_at 与 measurements 外完全一致: True
measurements 内不同子键: ['encode_seconds', 'fingerprint_seconds', 'fit_seconds', 'peak_rss_mb', 'serialize_seconds', 'total_seconds']
trained_at: 2026-12-12T16:01:52+00:00 | 2026-12-12T16:02:04+00:00
alpha / 行数 / 指纹 / 类别顺序 / 环境版本相同: True True True True True
```

## 3. 结论

| 检查项 | 结果 |
|---|---|
| 两次运行的退出码 | 0 / 0 |
| `nb_v1.joblib` 字节相同 | **否**（均 133,951 B，sha256 不同）→ 转等价性验证 |
| 等价性：7,036 行构造输入的预测概率逐位相同 | **通过**（`np.array_equal=True`、`tobytes` 相等、最大绝对差 0.0） |
| 等价性：`feature_log_prob_` / `class_log_prior_` / 编码器类别表 | **逐位相同** |
| 等价性：训练集指纹 | **相同**（`cdfa06fad115ae6f…`） |
| 卡片：顶层键集合相同 | **是** |
| 卡片：除 `trained_at` 与 `measurements` 外逐键相同 | **是**（不同键仅这两个） |
| 卡片：行数 / alpha / 类别顺序 / 环境版本 | **相同**（4,456,111 / 0.1 / 三类同序 / 同环境） |
| 概率行和 | 7,036 行全部落在 `[1−4e-15, 1+4e-15]`，远优于 1e-6 容差 |

## 4. 为什么字节层不一致，以及为什么不影响结论

1. **`nb_v1.joblib`**：bundle 内含 `created_at`（UTC 时间戳，两次运行相差 12 秒），pickle 之后字节
   必然不同；joblib 自身还会写入与文件句柄/缓冲区相关的元信息。模型参数（`feature_log_prob_`、
   `class_log_prior_`）、编码器类别表、标签映射都不含时间，因此逐位相同——这正好说明"字节不同"
   来自元信息而非训练结果。概率逐位相同（最大绝对差 0.0）是比 sha256 更强的等价性证据：
   sha256 相同只说明"文件一样"，概率逐位相同说明"行为一样"。
2. **`model_card.json`**：`trained_at` 是时间戳；`measurements` 是耗时（`fingerprint_seconds` /
   `encode_seconds` / `fit_seconds` / `serialize_seconds` / `total_seconds`）与 `peak_rss_mb`，
   是**测量值**而不是内容指纹，天然逐次不同（本轮 986 MB vs 1,009 MB、4.40 s vs 4.19 s）。
   卡片把所有测量值收在 `measurements` 一个顶层键里，正是为了让"除时间戳外完全一致"这句话可以
   被机械核对：不同键集合恒为 `{trained_at, measurements}`，其余 9 个顶层键（`version`、`model`、
   `artifact`、`environment`、`training`、`encoder`、`labels`、`validation_metrics`、`seed`、
   `constraints`）逐键相同。

## 5. 本验证未覆盖的边界

- **跨机器/跨版本**：只在同一解释器、同一 scikit-learn 1.7.2 / joblib 1.5.2 上验证。跨版本反序列化
  可能触发 `InconsistentVersionWarning` 或行为差异，本任务不做保证（卡片已记录环境版本，供加载方比对）。
- **并发/磁盘写失败**：未测两个进程并发写同一 `--out-dir`，也未测磁盘写满的失败路径。
- **内存门禁的真实触发**：单元测试用 monkeypatch 把预算压到 0.001 GB 验证"非零退出且不写卡片"
  （`tests/test_train_nb.py::test_main_exits_nonzero_when_budget_exceeded`）；本轮真实峰值 986/1,009 MB，
  未自然触碰 4 GB 门限。
