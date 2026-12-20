# Z1 独立复跑验证

- 验证时间：2026-12-20（GMT+8）
- 仓库：`D:\project\2026python\cfpb-project\cfpb-complaint-analysis`（验证时 `git log -1` = `bcf6440 phase4: T13 docs finalization`，`git status -s` 为空）
- 解释器：`C:/Users/ASUS/anaconda3/python.exe`（Python 3.13.9，scikit-learn 1.7.2）
- 范围与纪律：只读验证，未修改 `src/`、`tests/`、`models/`、`data/`；所有临时产物写入仓库外
  `C:\Users\ASUS\AppData\Local\Temp\cfpb_verify_z1\`；未读取 `data/test.parquet`。
- “干净命令行”：每条命令显式使用解释器，并用 `env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH`
  去掉宿主环境注入的 Python 变量；curl 显式 `--noproxy '*'` 绕开宿主 `HTTP_PROXY`/`HTTPS_PROXY`。
  （执行前实测宿主环境确实存在 `PYTHONIOENCODING=utf-8`、`PYTHONUTF8=1`、`PYTHONPATH=...shim`、
  `HTTP_PROXY/HTTPS_PROXY=http://127.0.0.1:49735`、`LANG=en_US.UTF-8`、`LC_ALL=C.UTF-8`。）

---

## 1. 全量测试 `python -m pytest tests/ -q`

**命令**

```bash
cd /d/project/2026python/cfpb-project/cfpb-complaint-analysis
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH \
  C:/Users/ASUS/anaconda3/python.exe -m pytest tests/ -q
```

**关键输出实录**（退出码 `0`）

```
........................................................................ [ 17%]
........................................................................ [ 34%]
........................................................................ [ 52%]
........................................................................ [ 69%]
........................................................................ [ 86%]
......................................................                   [100%]
============================== warnings summary ===============================
C:\Users\ASUS\anaconda3\Lib\site-packages\fastapi\testclient.py:1
  ... StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
=========================== short test summary info ===========================
414 passed, 1 warning in 214.69s (0:03:34)
```

| 核对项 | 文档声明 | 本次实测 | 一致否 |
| --- | --- | --- | --- |
| 通过数 / warning 数 | `414 passed, 1 warning`（README §测试数、阶段四快速开始） | `414 passed, 1 warning` | 一致 |
| 退出码 | 全绿应为 0 | 0 | 一致 |
| 耗时 | README 写“约 97 s” | 214.69 s（约 2.2 倍） | 不一致（见发现 Z1-F1） |

---

## 2. `src/train_nb.py --out-dir <临时目录>` 复训与产物等价性

**命令**（临时目录先清空；不触碰 `models/`）

```bash
rm -rf /c/Users/ASUS/AppData/Local/Temp/cfpb_verify_z1/nb_out
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH \
  C:/Users/ASUS/anaconda3/python.exe src/train_nb.py \
  --out-dir "C:/Users/ASUS/AppData/Local/Temp/cfpb_verify_z1/nb_out"
```

退出码 `0`。输出（重定向到文件后为 cp936/GBK 字节，用 `iconv -f GBK -t UTF-8` 转码后读取，见 Z1-F2）：

```
训练 MultinomialNB(alpha=0.1) → C:\Users\ASUS\AppData\Local\Temp\cfpb_verify_z1\nb_out\nb_v1.joblib
  训练集：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\data\train.parquet
  读入 训练集：train.parquet，4,456,111 行 × 8 列，0.9s，内存 284 MB
[1/4] guard_final_fit: 拟合行数 4,456,111，日期 2011-12-01 ~ 2023-12-31，cutoff 2023-12-31 → PASS
[2/4] 训练集指纹（sha256-sorted-complaint-id-v1）：cdfa06fad115ae6f…（4,456,111 行，0.80s）
      标签编码：Closed with explanation=3,241,587 / Closed with non-monetary relief=1,067,875 / Closed with monetary relief=146,649
  one-hot 编码器：5 个特征 → 7,030 列（Product:15 / Issue:178 / Company:6767 / State:64 / Submitted via:6）
[3/4] MultinomialNB(alpha=0.1) 拟合完成：7,030 列 / 22.28M 非零元，编码 10.22s，拟合 0.86s，峰值 RSS 1,028 MB
[4/4] 回读自检通过：nb_v1.joblib 可加载，单条未见公司输入 → 概率行和 1.000000000000
  产物：C:\Users\ASUS\AppData\Local\Temp\cfpb_verify_z1\nb_out\nb_v1.joblib（0.13 MB）
  模型卡：C:\Users\ASUS\AppData\Local\Temp\cfpb_verify_z1\nb_out\nb_v1.model_card.json
  训练行数 4,456,111，one-hot 7,030 列，峰值 RSS 1,028 MB / 预算 4,096 MB → 达标
  总用时 13.3s
```

**产物比对**（沿用 `docs/train_nb_verification.md` §2 的方法，只把 B 路径换成临时目录；脚本在仓库外执行）

```
== 1. 文件字节层 ==
nb_v1.joblib              133951 B  sha256=dda6a778029d6b93…  (models/)
                          133954 B  sha256=42f836c98781cb14…  (临时目录)  字节相同: False
nb_v1.model_card.json       3667 B  sha256=51144ad603f64658…  (models/)
                            3669 B  sha256=73558b425c679aab…  (临时目录)  字节相同: False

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
trained_at: 2026-12-12T16:01:52+00:00 | 2026-12-20T08:07:46+00:00
alpha / 行数 / 指纹 / 类别顺序 / 环境版本相同: True True True True True
```

| 核对项 | `docs/train_nb_verification.md` 口径 | 本次实测 | 一致否 |
| --- | --- | --- | --- |
| `nb_v1.joblib` 字节相同 | 声明为“否”（含时间戳/序列化元信息） | 否（133,951 B vs 133,954 B） | 一致（符合预期） |
| 7,036 行构造输入概率逐位相同 | `np.array_equal=True`、`tobytes` 相等、最大绝对差 0.0 | 全部满足（max diff 0.0） | 一致 |
| `feature_log_prob_` / `class_log_prior_` / 编码器类别表 | 逐位相同 | True / True / True | 一致 |
| 卡片顶层键集合、非测量键逐键相同 | 仅 `trained_at` 与 `measurements` 不同 | 仅这两个顶层键不同 | 一致 |
| 行数 / alpha / 指纹 / 类别顺序 / 环境版本 | 4,456,111 / 0.1 / `cdfa06fad115ae6f…` / 三类同序 / 同环境 | 全部相同 | 一致 |
| 训练耗时/峰值 RSS | 参考实录约 5–6 s / 986–1,009 MB | 本次 13.3 s / 1,028 MB | 量级一致（机器负载差异，非功能性差异） |

---

## 3. CLI 三子命令

### 3.1 `predict` 正常路径（ok）

```bash
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH C:/Users/ASUS/anaconda3/python.exe src/cli.py predict \
  --product "Credit reporting or other personal consumer reports" \
  --issue "Incorrect information on your report" \
  --company "EQUIFAX, INC." --state GA --via Web
```

退出码 `0`，stdout 实录：

```
状态：ok
预测类别：Closed with explanation
概率（按 classes 顺序，列和 = 1）：
    Closed with explanation             0.6138
    Closed with non-monetary relief     0.3862
    Closed with monetary relief         0.0000
置信度：最大类别概率 0.614 ≥ τ=0.55（tier=high）
未见取值：无
服务填充：无
需人工复核：否
警告：无
模型版本：nb_v1
```

与 `docs/interface.md` §3.1（第 93–104 行）逐行一致。

### 3.2 `predict` 缺字段路径

```bash
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH C:/Users/ASUS/anaconda3/python.exe src/cli.py predict \
  --product "Credit card" --issue "Getting a credit card" --state IL --via Web
```

退出码 `1`，stdout 实录：

```
状态：rejected
预测类别：（无，输入被拒绝，未产生预测）
错误：
    - [missing_field] Company：缺少字段 'Company'（5 个特征都必须出现）
模型版本：nb_v1
```

与 `docs/interface.md` §3.1（第 117–123 行）逐行一致。

### 3.3 `version` 与 `version --json`

```bash
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH C:/Users/ASUS/anaconda3/python.exe src/cli.py version
```

退出码 `0`，stdout 实录：

```
模型版本：nb_v1
产物文件：D:\Project\2026python\cfpb-project\cfpb-complaint-analysis\models\nb_v1.joblib（格式 cfpb-nb-bundle/1）
sklearn 版本：1.7.2（模型卡记录 1.7.2，已校验一致）
训练数据指纹（读自模型卡，未重算）：
    算法：sha256-sorted-complaint-id-v1
    sha256：cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667
    行数：4,456,111
    缺失 ID 数：0
    训练文件：data/train.parquet
    训练时间：2026-12-12T16:01:52+00:00
```

`version --json`（退出码 `0`）关键字段实录：

```json
{"model_version": "nb_v1", "bundle_format": "cfpb-nb-bundle/1", "bundle_path": "D:\\Project\\2026python\\cfpb-project\\cfpb-complaint-analysis\\models\\nb_v1.joblib", "sklearn_version": "1.7.2", "card_sklearn_version": "1.7.2", "features": ["Product", "Issue", "Company", "State", "Submitted via"], "classes": ["Closed with explanation", "Closed with non-monetary relief", "Closed with monetary relief"], "tau": 0.55, "fingerprint": {"algorithm": "sha256-sorted-complaint-id-v1", "description": "…", "n_missing_ids": 0, "n_rows": 4456111, "sha256": "cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667"}}
```

与 `docs/interface.md` §3.3（第 254–278 行）逐键一致（`tau` 为当前标定值 0.55）。

### 3.4 附：`batch` 六行混合输入（验证 §3.2 示例）

把 `docs/interface.md` §3.2 的六行输入写到临时目录（不写入仓库 `data/`），运行：

```bash
env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH C:/Users/ASUS/anaconda3/python.exe src/cli.py batch \
  --input "C:/Users/ASUS/AppData/Local/Temp/cfpb_verify_z1/cli_demo_input.jsonl" \
  --output "C:/Users/ASUS/AppData/Local/Temp/cfpb_verify_z1/cli_demo_output.jsonl"
```

退出码 `1`，stdout 空，stderr 实录：

```
批处理汇总：总行数=6 ok=2 warning=1 rejected=3
```

输出 6 行逐行实录（键集均为 13 键）：

| 行 | status | prediction | max_probability | errors 摘要 |
| --- | --- | --- | --- | --- |
| 1 | ok | Closed with explanation | 0.6137694871217528 | — |
| 2 | warning | Closed with monetary relief | 0.44230462978471524 | —（Warnings 含低置信度 + monetary 披露 2 条） |
| 3 | rejected | null | — | `missing_field` ×3：Company / State / Submitted via |
| 4 | ok | Closed with explanation | 0.9326945766337721 | —（`unseen_fields=["Company","State"]`） |
| 5 | rejected | null | — | `invalid_type`（field=Product，int） |
| 6 | rejected | null | — | `invalid_json`（field=null，第 6 行） |

与 `docs/interface.md` §3.2（第 205–219 行、第 225–237 行）一致（第 2 行数值与 §3.1 `--json` 示例完全一致）。

---

## 4. uvicorn 启动 + `docs/interface.md` §10.5 五条 curl

**启动与关闭**：在仓库根目录用后台子进程启动
`env -u PYTHONIOENCODING -u PYTHONUTF8 -u PYTHONPATH C:/Users/ASUS/anaconda3/python.exe -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000`，
轮询 `GET /health` 至 200（本次第 11 次轮询就绪），依次执行 §10.5 的五条 curl，之后 `kill` 该进程并等待退出；
关闭后实测 `netstat -ano | grep ':8000 ' | grep -i listen` 无输出、`tasklist | grep -i python` 无输出。

**① `POST /predict` 正常输入**

命令同 §10.5 ①。实测：

```
HTTP/1.1 200 OK
server: uvicorn
content-length: 681
content-type: application/json

{"status":"ok","model_version":"nb_v1","prediction":"Closed with explanation","probabilities":{"Closed with explanation":0.6137694871217528,"Closed with non-monetary relief":0.38623045983218224,"Closed with monetary relief":5.3046064095064094e-08},"classes":["Closed with explanation","Closed with non-monetary relief","Closed with monetary relief"],"confidence":{"max_probability":0.6137694871217528,"tau":0.55,"tier":"high","note":"最大类别概率 0.614 ≥ τ=0.55"},"unseen_company":false,"unseen_value":{"Product":false,"Issue":false,"Company":false,"State":false,"Submitted via":false},"unseen_fields":[],"imputed_fields":[],"warnings":[],"needs_review":false,"errors":[]}
```

与当前实现（τ=0.55）一致；与 §10.5 实录（τ=0.5 时代 body）仅在文档 §10.5 顶部已声明的 `tau` / `confidence.note` / 长度（679→681）上不同。

**② `POST /predict`，`State` 形态非法**

```
HTTP/1.1 422 Unprocessable Content
content-length: 643

{"status":"rejected","model_version":"nb_v1","prediction":null,"probabilities":null,"classes":["Closed with explanation","Closed with non-monetary relief","Closed with monetary relief"],"confidence":null,"unseen_company":false,"unseen_value":{"Product":false,"Issue":false,"Company":false,"State":false,"Submitted via":false},"unseen_fields":[],"imputed_fields":[],"warnings":[],"needs_review":false,"errors":[{"code":"invalid_format","field":"State","detail":"State='12345' 形态非法：要求 ASCII 字母开头，仅含字母/空格/.'-；训练期未出现但形态合法的取值（如 'ZZ'）不会被拒，只会打未见值标记"}]}
```

HTTP 码、13 键结构、`detail` 与 §10.5 ② 逐字一致。

**③ `GET /version`**

```
HTTP/1.1 200 OK
content-length: 810

{"model_version":"nb_v1","bundle_format":"cfpb-nb-bundle/1","bundle_path":"D:\\Project\\2026python\\cfpb-project\\cfpb-complaint-analysis\\models\\nb_v1.joblib","sklearn_version":"1.7.2","card_sklearn_version":"1.7.2","features":["Product","Issue","Company","State","Submitted via"],"classes":["Closed with explanation","Closed with non-monetary relief","Closed with monetary relief"],"tau":0.55,"fingerprint":{"algorithm":"sha256-sorted-complaint-id-v1","description":"域前缀 'cfpb-train-fingerprint/v1\\0' + 行数(8 字节小端 uint64) + 排序后 Complaint ID 按 100 万行分块的 int64 小端 C 序字节流，依次追加进 sha256；排序使指纹与行序无关，缺失 ID 记 -1","n_missing_ids":0,"n_rows":4456111,"sha256":"cdfa06fad115ae6f0db901b01f6294b76cd2e49a70285af780b55813e23c6667"}}
```

9 键与 `cli.py version --json` 逐键相同；相对 §10.5 ③ 仅 `tau` 0.5→0.55（长度 809→810），已在 §10.5 顶部说明。

**④ `GET /health`**

```
HTTP/1.1 200 OK
content-length: 178

{"status":"ok","model_version":"nb_v1","sklearn_version":"1.7.2","tau":0.55,"checks":{"service":true,"bundle_present":true,"card_present":true,"sklearn_match":true},"reasons":[]}
```

6 键齐全，`checks` 全 true，`reasons=[]`；仅 `tau` 0.5→0.55（长度 177→178），已说明。

**⑤ 非法 JSON**

```
422
```

与 §10.5 ⑤ 一致。

**服务端日志**（`uvicorn.log` 关键行）：

```
INFO:     Started server process [23388]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:55127 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:55128 - "POST /predict HTTP/1.1" 200 OK
INFO:     127.0.0.1:55129 - "POST /predict HTTP/1.1" 422 Unprocessable Content
INFO:     127.0.0.1:55130 - "GET /version HTTP/1.1" 200 OK
INFO:     127.0.0.1:55131 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:55132 - "POST /predict HTTP/1.1" 422 Unprocessable Content
```

### Z1 核对总表

| 项目 | 文档声明 | 本次实测 | 一致否 |
| --- | --- | --- | --- |
| pytest 数量 | 414 passed, 1 warning | 414 passed, 1 warning（214.69 s） | 数量一致；耗时不一致（见 Z1-F1） |
| 复训产物等价性 | joblib 行为等价、卡片除时间戳/测量值外逐键相同 | 7,036 行概率逐位相同（max diff 0.0），卡片仅 `trained_at`/`measurements` 不同 | 一致 |
| CLI predict ok | §3.1 输出 0.6138/0.3862/0.0000，τ=0.55，退出 0 | 逐行一致 | 一致 |
| CLI predict 缺字段 | rejected / missing_field Company / 退出 1 | 逐行一致 | 一致 |
| CLI version | nb_v1、指纹 `cdfa…`、4,456,111 行、sklearn 1.7.2 | 一致 | 一致 |
| CLI batch 示例 | 总行数=6 ok=2 warning=1 rejected=3，退出 1 | 一致 | 一致 |
| API 五条 curl | §10.5（含顶部 T7 差异说明） | ①–⑤ 状态码/结构/文案一致；τ 为 0.55，与说明一致 | 一致 |
| 关闭后无残留 | 无 LISTEN、无残留进程 | 无 `:8000` LISTEN、`tasklist` 无 python | 一致 |

---

## 发现清单（Z1）

| 编号 | 现象 | 复现 | 严重度建议 |
| --- | --- | --- | --- |
| Z1-F1 | 全量 pytest 实测 214.69 s（0:03:34），README 声明“约 97 s”，相差约 2.2 倍；通过数 414 与 warning 1 条一致 | `python -m pytest tests/ -q`（干净环境）后看末尾耗时；多跑几次或在空闲机器复核可区分负载因素 | 低（信息级偏差；建议文档把耗时标为“视机器/负载”或补采集条件） |
| Z1-F2 | `src/train_nb.py` 在 stdout 重定向且未设 `PYTHONIOENCODING` 时，按系统 locale（本机 cp936）输出 GBK 字节，与 `src/cli.py` 明确钉死 UTF-8 的行为不一致；按 UTF-8 读日志会乱码 | `env -u PYTHONIOENCODING C:/Users/ASUS/anaconda3/python.exe src/train_nb.py --out-dir <tmp> > train.log 2>&1`，再用 UTF-8 读 `train.log` | 信息（非 CLI 契约，但跨机采集日志会误导；建议文档记录或脚本统一 `reconfigure(encoding="utf-8")`） |
| Z1-F3 | `docs/interface.md` §10.5 五条 curl 的响应 body 仍是 τ=0.5 时代（`tau:0.5`、旧 note、content-length 少 1–2 字节），与当前 τ=0.55 实测有差异；文档已在 §10.5 顶部明确警示并解释差异 | 对比 §10.5 ①③④ 与本次 curl 实录，或 `python src/cli.py version --json` 看 `tau=0.55` | 信息/瑕疵（已披露；重排文档时可刷新实录或标注“历史快照”） |
