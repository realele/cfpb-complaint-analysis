"""一次性验证脚本：阶段三产物数字独立重算（V3.6 任务 A）。

不属于 src/，不修改任何实验代码与结果 JSON；只读 data/*.json 与 data/*.txt。
运行：C:\\Users\\ASUS\\anaconda3\\python.exe scripts_dev\\verify_phase3.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TOL = 1e-6

ROWS: list[dict] = []


def rec(section: str, item: str, expected, actual, tol: float = TOL,
        status: str | None = None, source: str = "", note: str = "") -> None:
    if status is None:
        if expected is None or actual is None:
            status = "SKIP"
            diff = None
        else:
            diff = float(actual) - float(expected)
            status = "PASS" if abs(diff) <= tol else "FAIL"
    else:
        diff = None
    ROWS.append({
        "section": section, "item": item,
        "expected": None if expected is None else float(expected),
        "actual": None if actual is None else float(actual),
        "diff": diff, "tol": tol, "status": status, "source": source, "note": note,
    })


def cm_metrics(cm) -> dict:
    """由混淆矩阵（行=真实，列=预测）独立重算 per-class P/R/F1、macro F1、accuracy。"""
    cm = np.asarray(cm, dtype=np.int64)
    k = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)      # 真实行数和
    predicted = cm.sum(axis=0).astype(np.float64)    # 预测列数和
    prec = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * prec * recall, prec + recall, out=np.zeros(k), where=(prec + recall) > 0)
    return {"per_class": {"precision": prec, "recall": recall, "f1": f1, "support": support},
            "macro_f1": float(f1.mean()),
            "accuracy": float(tp.sum() / cm.sum()),
            "n": int(cm.sum())}


def check_block(section: str, label: str, block: dict, source: str) -> None:
    """对一条含 confusion_matrix + 记录值的记录做全字段比对。"""
    if "confusion_matrix" not in block:
        rec(section, f"{label} · confusion_matrix 缺失", None, None, status="FAIL", source=source)
        return
    m = cm_metrics(block["confusion_matrix"])
    classes = list(block.get("per_class", {}).keys())
    rec(section, f"{label} · macro_f1", block.get("macro_f1"), m["macro_f1"],
        source=f"{source}.macro_f1 vs 混淆矩阵重算")
    rec(section, f"{label} · accuracy", block.get("accuracy"), m["accuracy"],
        source=f"{source}.accuracy vs 混淆矩阵重算")
    if not classes:
        return
    pc = block["per_class"]
    for i, cls in enumerate(classes):
        short = cls.replace("Closed with ", "")
        for field, arr in (("f1", m["per_class"]["f1"]),
                           ("precision", m["per_class"]["precision"]),
                           ("recall", m["per_class"]["recall"]),
                           ("support", m["per_class"]["support"])):
            rec(section, f"{label} · {short} {field}", pc[cls].get(field), arr[i],
                source=f"{source}.per_class['{cls}'].{field} vs 混淆矩阵重算")
    # f1_<类> 顶层字段是否等于 per_class f1
    top_map = {"Closed with explanation": "f1_explanation",
               "Closed with non-monetary relief": "f1_non_monetary",
               "Closed with monetary relief": "f1_monetary"}
    for cls, key in top_map.items():
        if key in block and cls in pc:
            rec(section, f"{label} · 顶层 {key} == per_class.f1", pc[cls]["f1"], block[key],
                source=f"{source}.{key} vs {source}.per_class['{cls}'].f1")
    # macro_f1 == 三类 f1 均值
    if all(k in block for k in top_map.values()):
        rec(section, f"{label} · macro_f1 == mean(三类 F1)",
            float(np.mean([block[k] for k in top_map.values()])), block["macro_f1"],
            source=f"{source}.macro_f1 vs 三个顶层 f1_* 均值")


def main() -> int:
    # ------------------------------------------------------------------ #
    # A.a  model_comparison.json
    # ------------------------------------------------------------------ #
    mc = json.loads((DATA / "model_comparison.json").read_text(encoding="utf-8"))
    for r in mc["results"]:
        check_block("A.a model_comparison", f"{r['key']}({r.get('name','')})", r,
                    f"data/model_comparison.json:results[key={r['key']}]")

    # ------------------------------------------------------------------ #
    # A.b-1  groupkfold_results.json（3 折 × 4 模型 + summary 汇总）
    # ------------------------------------------------------------------ #
    gk = json.loads((DATA / "groupkfold_results.json").read_text(encoding="utf-8"))
    per_model_folds: dict[str, list[float]] = {}
    for fold in gk["folds"]:
        for key, blk in fold["models"].items():
            tag = f"fold{fold['fold']} · {key}"
            check_block("A.b groupkfold(每折)", tag, blk,
                        f"data/groupkfold_results.json:folds[fold={fold['fold']}].models.{key}")
            per_model_folds.setdefault(key, []).append(blk["macro_f1"])

    for key, blk in gk["summary"]["models"].items():
        arr = np.asarray(per_model_folds[key], dtype=np.float64)
        src = f"data/groupkfold_results.json:summary.models.{key}"
        # summary 的 per_fold 与 folds 明细是否一致
        if "per_fold" in blk:
            for i, v in enumerate(blk["per_fold"]):
                rec("A.b groupkfold(汇总)", f"{key} · per_fold[{i}]", v, arr[i],
                    source=f"{src}.per_fold[{i}] vs folds[{i}].models.{key}.macro_f1")
        rec("A.b groupkfold(汇总)", f"{key} · macro_f1_mean", blk["macro_f1_mean"], arr.mean(),
            source=f"{src}.macro_f1_mean vs 3 折明细均值")
        rec("A.b groupkfold(汇总)", f"{key} · macro_f1_std", blk["macro_f1_std"],
            arr.std(ddof=1), source=f"{src}.macro_f1_std vs 3 折明细 std(ddof=1)")
        rec("A.b groupkfold(汇总)", f"{key} · macro_f1_min", blk["macro_f1_min"], arr.min(),
            source=f"{src}.macro_f1_min vs 3 折明细最小值")
        rec("A.b groupkfold(汇总)", f"{key} · macro_f1_max", blk["macro_f1_max"], arr.max(),
            source=f"{src}.macro_f1_max vs 3 折明细最大值")
        if "delta_vs_temporal" in blk and blk.get("temporal_macro_f1") is not None:
            rec("A.b groupkfold(汇总)", f"{key} · delta_vs_temporal", blk["delta_vs_temporal"],
                arr.mean() - blk["temporal_macro_f1"],
                source=f"{src}.delta_vs_temporal vs (均值 − {src}.temporal_macro_f1)")

    # ------------------------------------------------------------------ #
    # A.b-2  hybrid_results.json
    # ------------------------------------------------------------------ #
    hy = json.loads((DATA / "hybrid_results.json").read_text(encoding="utf-8"))
    val = hy["protocols"]["validation"]
    for s in val["schemes"]:
        check_block("A.b hybrid(validation)", s["key"], s,
                    f"data/hybrid_results.json:protocols.validation.schemes[key={s['key']}]")
    by_key_val = {s["key"]: s["macro_f1"] for s in val["schemes"]}
    for k_gate, gate in hy["selection"]["checks"].items():
        h, l = gate["hybrid"], gate["lookup"] if "lookup" in gate else gate.get("nb")
        rec("A.b hybrid(门禁)", f"{k_gate} · margin", gate["margin"], h - l,
            source=f"data/hybrid_results.json:selection.checks.{k_gate}")

    gkf = hy["protocols"]["group_kfold"]["folds"]
    gk_hybrid: dict[str, list[float]] = {}
    for f in gkf:
        for s in f["schemes"]:
            check_block("A.b hybrid(GroupKFold)", f"{f['label']} · {s['key']}", s,
                        f"data/hybrid_results.json:protocols.group_kfold.folds[{f['label']}].schemes[key={s['key']}]")
            gk_hybrid.setdefault(s["key"], []).append(s["macro_f1"])
    gate_ref = hy["selection"]["checks"]["groupkfold_hybrid_ge_nb"]
    for key, ref_key in (("hybrid_v1", "hybrid"), ("naive_bayes", "nb")):
        rec("A.b hybrid(GroupKFold)", f"{key} · 3 折均值 vs selection.checks 引用值",
            gate_ref[ref_key], float(np.mean(gk_hybrid[key])),
            source=f"data/hybrid_results.json:selection.checks.groupkfold_hybrid_ge_nb.{ref_key} "
                   f"vs protocols.group_kfold.folds[].schemes[key={key}].macro_f1 的 3 折均值")

    # v1/v2 在 GroupKFold 下是否逐位相同（JSON 自述的退化结论）
    for i, f in enumerate(gkf):
        d = {s["key"]: s["macro_f1"] for s in f["schemes"]}
        rec("A.b hybrid(GroupKFold)", f"{f['label']} · hybrid_v1 == naive_bayes（退化声明）",
            d.get("naive_bayes"), d.get("hybrid_v1"),
            source="data/hybrid_results.json:protocols.group_kfold.folds[].schemes")

    # ------------------------------------------------------------------ #
    # A.c  ablation_results.json 差值
    # ------------------------------------------------------------------ #
    ab = json.loads((DATA / "ablation_results.json").read_text(encoding="utf-8"))
    CITED = {
        ("A1_features", "logistic_regression", "no_company"): -0.1096,
        ("A1_features", "lightgbm", "no_company"): -0.1414,
        ("A1_features", "naive_bayes", "no_company"): -0.1957,
        ("A2_class_weight", "logistic_regression", "off"): -0.1555,
        ("A2_class_weight", "lightgbm", "off"): -0.1377,
    }
    for group in ("A1_features", "A2_class_weight"):
        runs = ab["ablations"][group]["runs"]
        controls = {r["model"]: r for r in runs if r.get("is_control")}
        for r in runs:
            if r.get("is_control"):
                continue
            ctrl = controls[r["model"]]
            raw = r["macro_f1"] - ctrl["macro_f1"]
            src = (f"data/ablation_results.json:ablations.{group}.runs"
                   f"[{r['key']}].macro_f1 − runs[{ctrl['key']}].macro_f1")
            rec("A.c ablation", f"{group} · {r['model']} · {r['label']} · 原始分数相减",
                r["delta_vs_control"], raw, source=src)
            if "relative_change_vs_control" in r:
                rec("A.c ablation", f"{group} · {r['model']} · {r['label']} · 相对变化",
                    r["relative_change_vs_control"], raw / ctrl["macro_f1"], tol=1e-6,
                    source=f"{src} / 对照 macro_f1")
            suffix = "no_company" if "no_company" in r["key"] else (
                "off" if r["key"].endswith("_off") else "other")
            cited = CITED.get((group, r["model"], suffix))
            if cited is not None:
                rec("A.c ablation", f"{group} · {r['model']} · 报告引用值 {cited}",
                    cited, raw, tol=1e-4,
                    source=f"报告引用 vs {src}（容差 1e-4，报告保留 4 位）")
        # 控制点复现性：A1 与 A2 的 LR 对照是否同一次运行
    same_ctrl = (ab["ablations"]["A1_features"]["runs"][0]["macro_f1"]
                 == ab["ablations"]["A2_class_weight"]["runs"][0]["macro_f1"])
    rec("A.c ablation", "A1 与 A2 的 LR 对照点同一次运行",
        ab["ablations"]["A1_features"]["runs"][0]["macro_f1"],
        ab["ablations"]["A2_class_weight"]["runs"][0]["macro_f1"],
        source="data/ablation_results.json:ablations.A1_features.runs[0] vs ablations.A2_class_weight.runs[0]",
        status="PASS" if same_ctrl else "FAIL")

    # 消融内部自洽：每条 run 的 macro F1 也可由自己的混淆矩阵重算
    for group in ("A1_features", "A2_class_weight"):
        for r in ab["ablations"][group]["runs"]:
            if "confusion_matrix" in r:
                m = cm_metrics(r["confusion_matrix"])
                rec("A.c ablation", f"{group} · {r['key']} · macro_f1 vs 混淆矩阵",
                    r["macro_f1"], m["macro_f1"],
                    source=f"data/ablation_results.json:ablations.{group}.runs[{r['key']}]")

    # ------------------------------------------------------------------ #
    # A.d  pilot_results.json vs pilot_terminal_output.txt
    # ------------------------------------------------------------------ #
    pr = json.loads((DATA / "pilot_results.json").read_text(encoding="utf-8"))
    txt = (DATA / "pilot_terminal_output.txt").read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(txt) if "训练(s)" in ln and "macroF1" in ln)
    end = next(i for i, ln in enumerate(txt[start:], start) if ln.strip().startswith("说明："))
    rows = []
    for i in range(start + 2, end):
        ln = txt[i]
        m = re.match(r"^\s{2}(.+?)\s{2,}(OK|EXCLUDED)\s+(.*)$", ln)
        if not m:
            continue
        nums = m.group(3).split()
        rows.append({"line": i + 1, "name": m.group(1).strip(), "status": m.group(2), "nums": nums})
    ok_rows = [r for r in rows if r["status"] == "OK"]
    rec("A.d pilot", "terminal_output 表内 OK 行数 == JSON results 条数",
        len(pr["results"]), len(ok_rows), status="PASS" if len(pr["results"]) == len(ok_rows) else "FAIL",
        source="data/pilot_terminal_output.txt 总表 vs data/pilot_results.json:results")

    for js, tr in zip(pr["results"], ok_rows):
        n = tr["nums"]
        src = f"data/pilot_terminal_output.txt:L{tr['line']} vs data/pilot_results.json:results[key={js['key']}]"
        # terminal 表是 JSON 的定点显示：把 JSON 值四舍五入到同样位数再比，
        # 这样 0.665→"0.67" / 0.975→"0.97" 这类 .5 边界不会被误判为不一致
        for tag, idx, js_key, nd in (("macro_f1", 0, "macro_f1", 4),
                                     ("F1(exp)", 1, "f1_explanation", 4),
                                     ("F1(non-mon)", 2, "f1_non_monetary", 4),
                                     ("F1(mon)", 3, "f1_monetary", 4),
                                     ("train_seconds", 4, "train_seconds", 2),
                                     ("predict_seconds", 5, "predict_seconds", 2),
                                     ("memory_delta_mb", 6, "memory_delta_mb", 0)):
            rec("A.d pilot", f"{js['key']} · {tag}", float(n[idx]), round(js[js_key], nd),
                tol=1e-9, source=src + f"（JSON 值四舍五入到 {nd} 位小数）")
        # pilot 记录的 macro_f1 是否等于自身三类 F1 均值（行内自洽）
        rec("A.d pilot", f"{js['key']} · macro_f1 == mean(三类 F1)",
            float(np.mean([js["f1_explanation"], js["f1_non_monetary"], js["f1_monetary"]])),
            js["macro_f1"], tol=2e-6, source=f"data/pilot_results.json:results[key={js['key']}]")
        if "confusion_matrix" in js:
            m = cm_metrics(js["confusion_matrix"])
            rec("A.d pilot", f"{js['key']} · macro_f1 vs 混淆矩阵", js["macro_f1"], m["macro_f1"],
                tol=5e-5, source=f"data/pilot_results.json:results[key={js['key']}]")

    # 排名表自洽
    for item in pr["ranking"]:
        match = [r for r in pr["results"] if r["key"] == item["key"]][0]
        rec("A.d pilot", f"ranking · {item['key']} 分数", item["macro_f1"], match["macro_f1"],
            source="data/pilot_results.json:ranking vs results")

    # ------------------------------------------------------------------ #
    # A.3b  model_full_terminal_output.txt vs model_comparison.json
    # ------------------------------------------------------------------ #
    mtxt = (DATA / "model_full_terminal_output.txt").read_text(encoding="utf-8").splitlines()
    for key, pat in (("lookup_pic", r"P×I×C 查表\s+本任务\s+([\d.]+)\s+\["),
                     ("logistic_regression", r"逻辑回归\(C=0\.1\)\s+本任务\s+([\d.]+)\s+\["),
                     ("lightgbm", r"LightGBM\s+本任务\s+([\d.]+)\s+\["),
                     ("naive_bayes", r"MultinomialNB\(alpha=0\.1\)\s+本任务\s+([\d.]+)\s+\[")):
        blk = [r for r in mc["results"] if r["key"] == key][0]
        hit = [(i + 1, float(m.group(1))) for i, ln in enumerate(mtxt) if (m := re.search(pat, ln))]
        for lineno, val in hit:
            rec("A.3b terminal vs JSON", f"{key} · 汇总表 macro_f1", val, blk["macro_f1"],
                tol=5e-5, source=f"data/model_full_terminal_output.txt:L{lineno} vs "
                                f"data/model_comparison.json:results[key={key}].macro_f1")
        # 汇总表 CI
        ci = [re.findall(r"\[([\d.]+),\s*([\d.]+)\]", ln) for ln in mtxt if re.search(pat, ln)]
        if ci and ci[0]:
            lo, hi = float(ci[0][0][0]), float(ci[0][0][1])
            rec("A.3b terminal vs JSON", f"{key} · ci_lo", lo, blk["ci_lo"], tol=5e-5,
                source=f"data/model_full_terminal_output.txt 汇总表 CI vs results[key={key}].ci_lo")
            rec("A.3b terminal vs JSON", f"{key} · ci_hi", hi, blk["ci_hi"], tol=5e-5,
                source=f"data/model_full_terminal_output.txt 汇总表 CI vs results[key={key}].ci_hi")

    # 末尾混淆矩阵区块 vs JSON 混淆矩阵（逐格）
    NAME2KEY = {"P×I×C 查表": "lookup_pic", "逻辑回归(C=0.1)": "logistic_regression",
                "LightGBM": "lightgbm", "MultinomialNB(alpha=0.1)": "naive_bayes"}
    cur = None
    for i, ln in enumerate(mtxt):
        head = re.match(r"^  (.+?)（macro F1 ([\d.]+)，accuracy ([\d.]+)）$", ln)
        if head:
            cur = head.group(1)
            key = NAME2KEY.get(cur)
            if key:
                blk = [r for r in mc["results"] if r["key"] == key][0]
                rec("A.3b terminal vs JSON", f"{key} · 混淆矩阵区块 accuracy",
                    float(head.group(3)), blk["accuracy"], tol=5e-5,
                    source=f"data/model_full_terminal_output.txt:L{i+1} vs results[key={key}].accuracy")
            continue
        row = re.match(r"^\s*真实(\d)\s+(.+)$", ln)
        if row and cur and NAME2KEY.get(cur):
            key = NAME2KEY[cur]
            blk = [r for r in mc["results"] if r["key"] == key][0]
            vals = [int(x.replace(",", "")) for x in row.group(2).split()]
            ri = int(row.group(1))
            for ci_, v in enumerate(vals):
                rec("A.3b terminal vs JSON", f"{key} · CM[{ri}][{ci_}]",
                    float(v), float(blk["confusion_matrix"][ri][ci_]), tol=0.0,
                    source=f"data/model_full_terminal_output.txt:L{i+1} vs results[key={key}].confusion_matrix")

    # ------------------------------------------------------------------ #
    # 输出
    # ------------------------------------------------------------------ #
    out = ROOT / "scripts_dev" / "verify_phase3_result.json"
    out.write_text(json.dumps(ROWS, ensure_ascii=False, indent=1), encoding="utf-8")

    from collections import Counter, defaultdict
    cnt = Counter(r["status"] for r in ROWS)
    by_sec = defaultdict(Counter)
    for r in ROWS:
        by_sec[r["section"]][r["status"]] += 1
    for sec in by_sec:
        print(f"[{sec:<26}] " + "  ".join(f"{k}={v}" for k, v in sorted(by_sec[sec].items())))
    print()
    print("FAIL 明细：")
    fails = [r for r in ROWS if r["status"] == "FAIL"]
    if not fails:
        print("  （无）")
    for r in fails:
        print(f"  - {r['section']} | {r['item']} | expected={r['expected']} actual={r['actual']} "
              f"diff={r['diff']} | {r['source']}")
    print()
    print(f"总计 {len(ROWS)} 项：PASS={cnt['PASS']} FAIL={cnt['FAIL']} SKIP={cnt['SKIP']}")
    return 0 if cnt["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
