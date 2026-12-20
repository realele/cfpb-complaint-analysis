# Z2 接口文档陌生人测试

- 验证时间：2026-12-20（GMT+8）
- 测试方式：**只依据 `README.md` 与 `docs/interface.md`**（以及它们在阶段四快速开始中指向的 `requirements.txt`），
  在仓库外新建临时目录克隆仓库，按文档从安装依赖走到跑测试、一次 CLI 预测、一次 API 预测；
  记录每一步卡住/说不清的地方。解释器固定为 `C:/Users/ASUS/anaconda3/python.exe`（与 interface.md 实录一致）。
- 克隆位置：`C:\Users\ASUS\AppData\Local\Temp\cfpb_z2_clone`（`git clone /d/project/2026python/cfpb-project/cfpb-complaint-analysis`），
  进目录 `git log --oneline -1` = `bcf6440 phase4: T13 docs finalization`。
- 纪律：对原仓库只读；所有生成物在临时目录；未读取 `data/test.parquet`。

> **T15 修复状态（2026-12-20）**：Z2-F1（CRLF 克隆失败）与 Z2-F3（数据/重训获取路径缺失）
> **已修复，见 T15**：仓库根 `.gitattributes` 改为全仓 `* text=auto eol=lf`（`core.autocrlf=true`
> 新克隆按 LF 检出）；README 新增「数据获取」段（CFPB 原始 CSV 页面与直链、`aggregate_full.py`
> → `split_temporal.py` 重新生成 `train.parquet`/`test.parquet`、缺数据时 skip 的 4 条用例清单）。
> 连带修复：全仓 LF 后 `tests/test_system_eval.py::test_t8_reference_matches_source` 对
> `data/attack_results.json` 的 `source_sha256` 改为行尾等价比对（T8 记录值是 Windows CRLF
> 工作树字节的哈希；LF 检出只是行尾变化，非行尾改动仍会使全部候选哈希变化）。
> T15 验证结果：`core.autocrlf=true` 新克隆中 `git ls-files --eol` 全为 LF（132 条 `i/lf w/lf`，
> 无 `w/crlf`），`pytest tests/ -q` → `422 passed, 4 skipped, 1 warning in 178.60s`（退出码 0；
> 4 条 skip 即 README「数据获取」列出的缺 data 用例）；本机全量 `426 passed`。
> 下方第 1 节的原始实测记录保留为修复前快照，仅在对应条目追加状态。

---

## 0. 一步步走的实录

### 步骤 1：克隆仓库、看有什么

```bash
git clone /d/project/2026python/cfpb-project/cfpb-complaint-analysis /c/Users/ASUS/AppData/Local/Temp/cfpb_z2_clone
```

克隆成功。`ls models` 有 `nb_v0.joblib/.model_card.json`、`nb_v1.joblib/.model_card.json`；
README「阶段四快速开始」说“产物 `models/nb_v1.joblib + nb_v1.model_card.json` 已就位”，**属实（已入 git）**。
`ls data` 只有被 `.gitignore` 例外放行的 `*.json`、`*_terminal_output.txt`、`disagreement_cases*.csv`；
`complaints.csv`、`sample.csv`、`train.parquet`、`test.parquet`、`data/cache/`、
`data/cli_demo_input.jsonl`、`data/cli_bench/` 以及 `cli_status_distribution.csv` / `cli_batch_evidence.csv` /
`api_latency.csv` / `api_contract_matrix.csv` 均**不在克隆里**（均为 gitignore 的 `data/*`）。
`models/` 目录也没有出现在 README 的「目录结构」树里（树只画到阶段一脚本），但阶段四章节与
`docs/interface.md` §2 说明了产物位置。

### 步骤 2：安装依赖（README「运行方法」第 1 步）

```bash
python -m pip install -r requirements.txt
```

退出码 0，所有 11 个直接依赖均 `Requirement already satisfied`（本机 anaconda 已装齐：
pandas 2.3.3 / numpy 2.3.5 / duckdb 2.0.0 / scikit-learn 1.7.2 / pyarrow 21.0.0 / matplotlib 3.10.6 /
pytest 8.4.2 / psutil 7.0.0 / lightgbm 4.7.0 / fastapi 0.168.0 / uvicorn 0.56.0）。

- 卡点（潜在）：`requirements.txt` **不含 `httpx`**；而 `docs/interface.md` §10.2/§10.8 写明
  “测试依赖 `httpx==0.28.1`，本任务不允许在 requirements.txt 追加，新环境跑 `pytest tests/test_api.py`
  前需 `pip install httpx`”。本机 anaconda 预装了 httpx 0.28.1，所以这一步没报错；如果照 README
  只装 requirements 的干净环境，`tests/test_api.py` 收集就会缺依赖。README 没有提 httpx。

### 步骤 3：跑测试（README 阶段四快速开始第 4 步 / 接口文档 §10.9）

```bash
python -m pytest tests/ -q
```

**结果与文档承诺不一致**：

```
1 failed, 409 passed, 4 skipped, 1 warning in 134.66s (0:02:14)
FAILED tests/test_retrain_drill.py::test_nb_v1_never_overwritten - AssertionE...
```

README 写 `414 passed, 1 warning`，`docs/interface.md` §8.1 还写着 `291 passed`（§10.9 写 318/384，
均为历史阶段快照）；实际克隆里是 **409 passed + 4 skipped + 1 failed = 414 收集**。

**失败原文**（`-q` 摘要附近）：

```
________________________ test_nb_v1_never_overwritten _________________________
>       assert _sha256(MODELS_DIR / "nb_v1.model_card.json") == \
            inc["sha256_before"]["card_sha256"]
E       AssertionError: assert 'dd0b572f30c1...46952cdaeb2d9' == '51144ad603f6...5ffb39f99700e'
E         - 51144ad603f64658bf1184f6e81b3eb7e0afb7b412088f555b95ffb39f99700e
E         + dd0b572f30c1861e0e6de327328314a8a74301771f90a684bbf46952cdaeb2d9
tests\test_retrain_drill.py:82: AssertionError
```

**根因定位**（黑盒现象之后的只读核对，用于写清复现条件）：

| 对象 | 字节数 | CRLF 数 | sha256 |
| --- | --- | --- | --- |
| 克隆里的 `models/nb_v1.model_card.json` | 3,790 | 123 | `dd0b572f30c1861e…cdaeb2d9` |
| git blob（`git show HEAD:models/nb_v1.model_card.json`）与原仓库工作区文件 | 3,667 | 0 | `51144ad603f64658…f99700e` |
| `data/retrain_drill.json` 记录的 `card_sha256` | — | — | `51144ad603f64658…f99700e` |

本机 Git for Windows 配置 `core.autocrlf=true`，仓库 `.gitattributes` 为 `* text=auto`；
克隆检出时文本文件被转成 CRLF（123 行 → 多 123 字节），而测试/演练记录对模型卡做了**原始字节 sha256**
比对。于是在同一台机器上：原仓库工作区（脚本以 LF 写出、文件保留 LF）全绿；**新 clone 必红 1 条**。
用 `git -c core.autocrlf=false clone` 理论上可避开，但 README/interface 均未提这一要求。

**4 条 skipped**（`python -m pytest tests/test_service.py tests/test_train_nb.py -q -rs` 实录）：

```
SKIPPED [1] tests\test_service.py:453: data/train.parquet 不存在
SKIPPED [1] tests\test_service.py:475: data/sample.csv 不存在
SKIPPED [1] tests\test_service.py:515: data/train.parquet 不存在
SKIPPED [1] tests\test_train_nb.py:306: 真实产物或 train.parquet 不存在
```

对应的 4 个用例是：
`test_service.py::test_preprocess_is_idempotent_on_cleaned_parquet`、
`test_service.py::test_preprocess_matches_batch_cleaning_on_raw_rows`、
`test_service.py::test_service_predict_on_cleaned_rows_matches_batch_encoding`、
`test_train_nb.py::test_card_rows_match_train_parquet`。
而 README「测试」末句写“测试数据全部在测试文件内手工构造，**不依赖 `data/` 下的真实数据**，因此无需下载
原始数据即可运行”。克隆里没有 `train.parquet`/`sample.csv`，于是这 4 条只能跳过，永远达不到 414 passed。

### 步骤 4：按 README 快速开始做一次 CLI 预测

```bash
python src/cli.py predict --product "Credit card" --issue "Getting a credit card" \
  --company "CAPITAL ONE FINANCIAL CORPORATION" --state TX --via Web
```

退出码 `0`，输出：

```
状态：ok
预测类别：Closed with explanation
概率（按 classes 顺序，列和 = 1）：
    Closed with explanation             0.7082
    Closed with non-monetary relief     0.0876
    Closed with monetary relief         0.2043
置信度：最大类别概率 0.708 ≥ τ=0.55（tier=high）
未见取值：无
服务填充：无
需人工复核：否
警告：无
模型版本：nb_v1
```

`python src/cli.py version` 也能正常输出（`bundle_path` 指向克隆目录的 `models\nb_v1.joblib`）。**CLI 预测通过。**

- 再按 README「CLI 用法」第 3 条试批量示例：

```bash
python src/cli.py batch --input data/cli_demo_input.jsonl --output out.jsonl
```

克隆里没有 `data/cli_demo_input.jsonl`，实测退出码 `3`，stderr：

```
[输入错误] --input 不是存在的文件：data\cli_demo_input.jsonl
```

`docs/interface.md` §3.2 **给出了** `cat > data/cli_demo_input.jsonl <<'EOF' … EOF` 的造输入命令，
所以读全 interface.md 的人能自行补齐；但只照 README 示例复制会卡住，而且 README 该节没有提示文件需自建。

### 步骤 5：按 README 快速开始做一次 API 预测

```bash
python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000
```

轮询 `/health` 第 6 次返回 200 就绪；`GET /health` 返回：

```json
{"status":"ok","model_version":"nb_v1","sklearn_version":"1.7.2","tau":0.55,"checks":{"service":true,"bundle_present":true,"card_present":true,"sklearn_match":true},"reasons":[]}
```

按 README 快速开始的 `curl` 请求（`--noproxy '*'`）：

```bash
curl -s -i --noproxy '*' -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  --data-binary '{"Product":"Credit card","Issue":"Getting a credit card","Company":"CAPITAL ONE FINANCIAL CORPORATION","State":"TX","Submitted via":"Web"}'
```

实测 `HTTP/1.1 200 OK`，content-length 678，13 键，`status=ok`、`prediction="Closed with explanation"`、
概率 `0.7081620939387158 / 0.08755230887858743 / 0.20428559718269668`（与 CLI 同值）、`confidence.tau=0.55`。
停止服务后 `:8000` 无 LISTEN、`tasklist` 无残留 python 进程。**API 预测通过。**

---

## 1. 卡点/不一致清单（按遇到顺序）

| 编号 | 卡点 | 严重度 | 证据 / 复现 |
| --- | --- | --- | --- |
| Z2-F1 | **干净 clone 跑测试不绿**：`test_nb_v1_never_overwritten` 失败（模型卡在 Windows 被 `core.autocrlf=true` 检出为 CRLF，字节 sha256 由 `51144ad6…` 变 `dd0b572f…`，与 `data/retrain_drill.json` 记录不符） | **阻塞**（对“414 passed”验收目标） | 见步骤 3；`git clone … && python -m pytest tests/ -q` → `1 failed, 409 passed, 4 skipped`。修法方向（不在本任务范围）：模型卡测试按文本归一反序列化后比较，或 `.gitattributes` 对该 JSON 标 `-text` 保持 LF，或测试按 LF 重算再比。**状态：已修复，见 T15**（`.gitattributes` 全仓 `* text=auto eol=lf`；并同步把 `tests/test_system_eval.py::test_t8_reference_matches_source` 的 T8 来源哈希改为行尾等价比对；回归 `tests/test_t15_fixes.py::test_gitattributes_declares_eol_lf_for_all_text`，并在 `core.autocrlf=true` 新克隆全量 pytest 验证） |
| Z2-F2 | **4 条测试依赖被 gitignore 的数据文件**（`data/train.parquet`、`data/sample.csv`），克隆里缺失时被 skip，无法达到 README 写的 414 passed；与 README“测试不依赖 data/ 下真实数据、无需下载原始数据即可运行”矛盾 | **阻塞**（对“克隆后可复现 414 全绿”） | 步骤 3 的 `-rs` 实录；`data/train.parquet`、`data/sample.csv` 不在 `git ls-files` |
| Z2-F3 | **数据/重训获取路径文档缺失**：README 运行方法要求把约 8.4 GB 的 `data/complaints.csv` 放到 `data/`，只说“需从 CFPB 官网下载”，没有下载 URL/文件名/校验字段；而 `train_nb.py`（interface §2.1 说“产物被删了可重新导出”）依赖 `data/train.parquet`，后者需先有 complaints.csv。模型产物本身已随仓库提供，所以**使用** CLI/API 不受阻；**重训/重建数据**路径按文档走不通 | **阻塞**（重训/全量复现路径）；对快速开始为信息 | README「运行方法」第 2–5 步、`docs/interface.md` §2.1；克隆 `ls data` 无 csv/parquet。**状态：已修复，见 T15**（README 新增「数据获取」段：CFPB 页面/直链、`aggregate_full.py` → `split_temporal.py` 生成 parquet、缺数据时 4 条 skip 用例；回归 `tests/test_t15_fixes.py::test_readme_documents_data_acquisition_and_skipped_tests`） |
| Z2-F4 | **`requirements.txt` 缺 `httpx`**（测试依赖）。interface §10.2/§10.8 有写“需 pip install httpx”，但 README 快速开始只写 `pip install -r requirements.txt`；本机靠 anaconda 预装 httpx 0.28.1 未触发故障 | 困惑（干净环境为阻塞） | `requirements.txt` 11 行无 httpx；`python -m pip show httpx` = 0.28.1 |
| Z2-F5 | README「CLI 用法」批量示例 `--input data/cli_demo_input.jsonl` 在克隆里不存在，直接跑退出 3；interface §3.2 有造文件步骤但 README 未提示 | 困惑/瑕疵 | 步骤 4 实录：`[输入错误] --input 不是存在的文件：data\cli_demo_input.jsonl` |
| Z2-F6 | README 同一文档内测试数字不一致：前一节写“`pytest` 共 54 个测试，分五个文件”，阶段四写“414 passed, 1 warning”；interface §8.1 写 291 passed、§10.9 写 318/384（历史快照）。陌生人不知道以哪个为准；实际 `tests/` 有 20 个 `test_*.py` | 困惑/瑕疵 | `grep -n "54 个测试\|414 passed\|291 passed" README.md docs/interface.md` |
| Z2-F7 | 文档中的部分证据 CSV 不在 git：`docs/interface.md` §8.2/§10.9/§10.7 引用的 `data/cli_status_distribution.csv`、`data/cli_batch_evidence.csv`、`data/api_latency.csv`、`data/api_contract_matrix.csv` 均被 `data/*` 忽略，克隆里没有；陌生人无法按文档直接查看这些源表 | 瑕疵（复现证据链不完整） | `git ls-files data` 无这四个 CSV；克隆 `ls data` 无它们 |
| Z2-F8 | 版本/前置条件小不一致：README「运行方法」写“Python 3.13（3.9 及以上均可）”，interface §2 写“3.10+（sklearn 1.7.2 本身要求 ≥3.10）”；README 目录树缺 `models/` 与阶段四脚本/文档 | 瑕疵 | 两处原文对比 |

---

## 2. 结论

- **按 README 快速开始做一次 CLI 预测和一次 API 预测：成功**（不需要 `data/` 下任何大文件；
  `models/nb_v1.*` 随 git 提供，产物获取不阻塞）。
- **按 README 跑测试到“414 passed”：失败**——干净克隆在标准 Git for Windows 配置下
  1 failed（CRLF 字节哈希）且 4 skipped（缺 gitignored 的 train.parquet/sample.csv），
  实际 `409 passed, 4 skipped, 1 failed`。
- 次要文档问题：httpx 未入 requirements、示例输入文件需自建、README 内部测试计数/目录树过时、
  证据 CSV 未入 git、重训所需数据下载指引缺失。
