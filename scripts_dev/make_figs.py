# 从阶段三已有结果 JSON 出图（不重新训练任何模型，只画已有数字）
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

mc = json.load(open("model_comparison.json", encoding="utf8"))
gk = json.load(open("groupkfold_results.json", encoding="utf8"))
ea = json.load(open("error_analysis_results.json", encoding="utf8"))

names = {"lookup_pic": "P×I×C 查表", "logistic_regression": "逻辑回归",
         "lightgbm": "LightGBM", "naive_bayes": "MultinomialNB"}
order = ["lookup_pic", "naive_bayes", "lightgbm", "logistic_regression"]
colors = {"lookup_pic": "#8a97a0", "naive_bayes": "#2e7d6e",
          "lightgbm": "#4a7fb5", "logistic_regression": "#b5894a"}

# 图 1：核心比较（宏 F1 + 95% CI）
res = {r["key"]: r for r in mc["results"]}
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
xs = range(len(order))
vals = [res[k]["macro_f1"] for k in order]
errs = [(res[k]["macro_f1"] - res[k]["ci_lo"], res[k]["ci_hi"] - res[k]["macro_f1"]) for k in order]
ax.bar(xs, vals, yerr=list(zip(*errs)), capsize=4,
       color=[colors[k] for k in order], width=0.6, edgecolor="white")
ax.axhline(0.2496, ls="--", lw=1, color="#b00020")
ax.text(-0.42, 0.256, "多数类基线 0.2496", color="#b00020", fontsize=8)
ax.axhline(0.3496, ls=":", lw=1, color="#666666")
ax.text(-0.42, 0.356, "成功标准 0.3496（+0.10）", color="#666666", fontsize=8)
for x, v in zip(xs, vals):
    ax.text(x, v + 0.008, f"{v:.4f}", ha="center", fontsize=8.5)
ax.set_xticks(list(xs)); ax.set_xticklabels([names[k] for k in order], fontsize=9)
ax.set_ylim(0, 0.56); ax.set_ylabel("宏平均 F1（测试集 2024+）")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig10_model_comparison.png"); plt.close(fig)

# 图 2：时间划分 vs GroupKFold
summ = gk["summary"]["models"]
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
import numpy as np
xs = np.arange(len(order)); w = 0.36
tvals = [summ[k]["temporal_macro_f1"] for k in order]
gvals = [summ[k]["macro_f1_mean"] for k in order]
gstd = [summ[k]["macro_f1_std"] for k in order]
ax.bar(xs - w/2, tvals, w, label="时间划分（公司全部已见）", color="#9db2bf")
ax.bar(xs + w/2, gvals, w, yerr=gstd, capsize=3,
       label="GroupKFold（公司零重叠，3 折均值±std）", color="#2e6e8e")
for x, (t, g) in zip(xs, zip(tvals, gvals)):
    ax.text(x, max(t, g) + 0.02, f"{(g-t)/t:+.1%}", ha="center", fontsize=8.5, color="#b00020")
ax.set_xticks(xs); ax.set_xticklabels([names[k] for k in order], fontsize=9)
ax.set_ylim(0, 0.58); ax.set_ylabel("宏平均 F1")
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig11_groupkfold.png"); plt.close(fig)

# 图 3：错误分析（左：逐年退化；右：金钱类召回 vs precision）
year = ea["subgroups"]["groups"]["year"]
mon = ea["monetary"]["by_scheme"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=150)
xs = [y["label"] for y in year]; ys = [y["macro_f1"] for y in year]
a1.plot(xs, ys, "o-", color="#2e6e8e")
for x, y in zip(xs, ys):
    a1.text(x, y + 0.006, f"{y:.4f}", ha="center", fontsize=8.5)
a1.set_ylim(0.38, 0.56); a1.set_ylabel("宏平均 F1")
a1.set_title("逐年退化（混合选定口径）", fontsize=10)
a1.spines[["top", "right"]].set_visible(False)
skeys = [k for k in ["lookup_pic", "naive_bayes", "lightgbm", "selected"] if k in mon]
x2 = np.arange(len(skeys)); w = 0.36
a2.bar(x2 - w/2, [mon[k]["recall"] for k in skeys], w, label="召回（漏报越少越高）", color="#2e7d6e")
a2.bar(x2 + w/2, [mon[k]["precision"] for k in skeys], w, label="precision（误报越少越高）", color="#b5894a")
lbl = {"selected": "混合", **names}
a2.set_xticks(x2); a2.set_xticklabels([lbl[k] for k in skeys], fontsize=8)
a2.set_title("金钱类：召回 vs precision", fontsize=10)
a2.legend(fontsize=7.5, frameon=False); a2.set_ylim(0, 1.0)
a2.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig12_error_analysis.png"); plt.close(fig)
print("OK")
