"""冒烟复跑：只重跑 src/model_full.py 的 MultinomialNB 训练+评估路径（V3.6 任务 A.3）。

不重跑逻辑回归与 LightGBM（耗时），不修改 src/ 任何文件；直接 import
src/model_full.py 并调用它自己的 load_parquet / fit_one_hot / encode_labels_fast /
predict_codes_one_hot / metrics_from_codes，因此走的仍是脚本内的同一条 NB 路径。

运行：C:\\Users\\ASUS\\anaconda3\\python.exe scripts_dev\\verify_nb_rerun.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model_full as MF  # noqa: E402

ALPHA = 0.1          # T3.2 调参选点（tuning.naive_bayes.selected_params）
BOOT = MF.N_BOOTSTRAP
SEED = MF.BOOTSTRAP_SEED


def main() -> int:
    t_all = time.perf_counter()

    print("[1/5] 读训练集（与 model_full.py 同一 load_parquet）")
    train_df = MF.load_parquet(ROOT / MF.TRAIN_PATH,
                               ["Date received", MF.TARGET] + MF.FEATURES, "训练集")
    n_train = len(train_df)
    print(f"      {n_train:,} 行")

    print("[2/5] 全量 train 上拟合 one-hot 编码器（fit_final_one_hot 的同一步）")
    t0 = time.perf_counter()
    encoder = MF.fit_one_hot(train_df)
    X = encoder.transform(train_df[MF.FEATURES])
    print(f"      {X.shape[0]:,} × {X.shape[1]:,}，{X.nnz / 1e6:.1f}M 非零元，"
          f"{X.dtype}，{time.perf_counter() - t0:.1f}s")

    print(f"[3/5] MultinomialNB(alpha={ALPHA}) 全量拟合")
    y = MF.encode_labels_fast(train_df[MF.TARGET])
    nb = MultinomialNB(alpha=ALPHA)
    t0 = time.perf_counter()
    nb.fit(X, y)
    nb_seconds = time.perf_counter() - t0
    print(f"      {nb_seconds:.2f}s，classes_={list(nb.classes_)}")
    del X
    import gc
    gc.collect()

    print("[4/5] 读测试集并分块预测（predict_codes_one_hot，chunk=1,000,000）")
    df = MF.load_parquet(ROOT / MF.TEST_PATH,
                         ["Date received", MF.TARGET] + MF.FEATURES, "测试集")
    y_codes = MF.encode_labels_fast(df[MF.TARGET])
    del df[MF.TARGET]
    t0 = time.perf_counter()
    pred_codes = MF.predict_codes_one_hot(nb, encoder, df, chunk_rows=1_000_000)
    pred_seconds = time.perf_counter() - t0
    print(f"      {len(pred_codes):,} 行，{pred_seconds:.1f}s")

    print("[5/5] metrics_from_codes（与脚本同一函数，Bootstrap 1000 / 种子 42）")
    m = MF.metrics_from_codes(y_codes, pred_codes, n_boot=BOOT, seed=SEED)
    print(f"      macro F1 {m['macro_f1']:.6f} [{m['ci_lo']:.6f}, {m['ci_hi']:.6f}]  "
          f"accuracy {m['accuracy']:.6f}")

    ref = json.loads((ROOT / "data" / "model_comparison.json").read_text(encoding="utf-8"))
    ref_nb = [r for r in ref["results"] if r["key"] == "naive_bayes"][0]
    diff = m["macro_f1"] - ref_nb["macro_f1"]
    status = "PASS" if abs(diff) <= 1e-3 else "FAIL"
    print()
    print(f"  复跑 macro F1 = {m['macro_f1']:.6f}")
    print(f"  JSON 记录     = {ref_nb['macro_f1']:.6f}（data/model_comparison.json:results[key=naive_bayes]）")
    print(f"  差值          = {diff:+.2e}（容差 ±1e-3）→ {status}")
    print(f"  逐位相同      = {abs(diff) < 1e-12}")
    print(f"  accuracy 复跑 {m['accuracy']:.6f} vs JSON {ref_nb['accuracy']:.6f}"
          f"（差 {m['accuracy'] - ref_nb['accuracy']:+.2e}）")
    print(f"  混淆矩阵一致  = {np.array_equal(np.asarray(m['confusion_matrix']),
                                     np.asarray(ref_nb['confusion_matrix']))}")
    print(f"  总用时        {time.perf_counter() - t_all:.1f}s")

    out = {
        "alpha": ALPHA, "n_train": n_train, "n_test": int(len(pred_codes)),
        "nb_fit_seconds": round(nb_seconds, 3),
        "predict_seconds": round(pred_seconds, 3),
        "macro_f1": m["macro_f1"], "ci_lo": m["ci_lo"], "ci_hi": m["ci_hi"],
        "accuracy": m["accuracy"],
        "json_macro_f1": ref_nb["macro_f1"],
        "diff": diff, "tolerance": 1e-3, "status": status,
        "confusion_matrix_equal": bool(np.array_equal(np.asarray(m["confusion_matrix"]),
                                                      np.asarray(ref_nb["confusion_matrix"]))),
        "confusion_matrix": m["confusion_matrix"],
    }
    (ROOT / "scripts_dev" / "verify_nb_rerun_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
