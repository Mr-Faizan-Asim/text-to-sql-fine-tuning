"""Turn the saved predictions into tables, significance tests and charts."""
import json, math, os, sys
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_jsonl

NAMES = sys.argv[1:]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
TAGS = [("base_zero_shot", "Untuned", "#f47230"), ("base_few_shot", "Untuned + worked examples", "#00b894"),
        ("fine_tuned", "Fine-tuned", "#257de0")]
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})


def ci(x, n=4000):
    x = np.asarray(x, float); r = np.random.default_rng(0)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(q) * 100, 1) for q in np.quantile(m, [.025, .975])]


def mcnemar(a, b):
    """Exact two-sided McNemar test, returned as log10(p) because p can underflow."""
    b01 = sum((not x) and y for x, y in zip(a, b)); b10 = sum(x and (not y) for x, y in zip(a, b))
    n, k = b01 + b10, min(b01, b10)
    if n == 0:
        return b01, b10, 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    return b01, b10, min(0.0, (m + math.log(sum(math.exp(l - m) for l in logs)) + math.log(2)) / math.log(10))


summary = {"data": json.load(open("data_report.json")), "models": {}}
for n in NAMES:
    R = json.load(open(f"runs/{n}/results.json"))
    P = {t: load_jsonl(f"runs/{n}/{t}.jsonl") for t, _, _ in TAGS}
    s = {"params": R["total_params"], "trainable": R["trainable_params"], "train_rows": R["train_used"],
         "train_minutes": R["train_minutes"], "peak_gpu_gb": R["peak_gpu_gb"], "best_val_loss": R["best_val"]}
    for t, _, _ in TAGS:
        s[t] = {"exec_acc": round(100 * R[t]["exec_acc"], 1), "ci95": ci([r["correct"] for r in P[t]]),
                "valid_sql": round(100 * R[t]["valid"], 1), "exact_match": round(100 * R[t]["exact"], 1), "n": R[t]["n"]}
    for t in ("base_zero_shot", "base_few_shot"):
        g, l, lp = mcnemar([r["correct"] for r in P[t]], [r["correct"] for r in P["fine_tuned"]])
        s[f"vs_{t}"] = {"fixed": g, "broken": l, "log10_p": round(lp, 1)}
    by = defaultdict(lambda: [0, 0, 0, 0])
    for t, j in (("base_zero_shot", 1), ("base_few_shot", 2), ("fine_tuned", 3)):
        for r in P[t]:
            by[r["complexity"]][j] += r["correct"]; by[r["complexity"]][0] += (j == 1)
    s["by_complexity"] = {k: {"n": v[0], **{t: round(100 * v[j] / v[0], 1) for j, (t, _, _) in enumerate(TAGS, 1)}}
                          for k, v in sorted(by.items(), key=lambda kv: -kv[1][0])}
    s["remaining_errors"] = dict(Counter("runs, wrong rows" if r["valid"] else "does not run"
                                         for r in P["fine_tuned"] if not r["correct"]))
    summary["models"][n] = s
json.dump(summary, open("summary.json", "w"), indent=2)

print("| Model | Setup | Execution accuracy | 95% CI | Runs without error | Exact match |\n|---|---|---|---|---|---|")
for n, s in summary["models"].items():
    for t, lab, _ in TAGS:
        x = s[t]; print(f"| {n} | {lab} | **{x['exec_acc']}%** | {x['ci95'][0]} to {x['ci95'][1]} | {x['valid_sql']}% | {x['exact_match']}% |")
print(json.dumps(summary, indent=1))

# Chart 1: accuracy by model and setup
fig, ax = plt.subplots(figsize=(8.5, 4.6)); w = .25
for j, (t, lab, c) in enumerate(TAGS):
    for i, n in enumerate(NAMES):
        v = summary["models"][n][t]["exec_acc"]
        ax.bar(i + (j - 1) * w, v, w - .02, color=c, label=lab if i == 0 else None, zorder=2)
        ax.text(i + (j - 1) * w, v + 1.2, f"{v:.1f}%", ha="center", color=INK, fontsize=11)
ax.set_xticks(range(len(NAMES)), NAMES); ax.set_ylim(0, 100); ax.set_ylabel("Questions answered correctly (%)")
ax.grid(axis="y", color=GRID, lw=.8, zorder=0); ax.tick_params(length=0)
nq = summary["models"][NAMES[0]]["fine_tuned"]["n"]
fig.suptitle(f"Execution accuracy on {nq:,} held-out questions", x=.02, ha="left", fontsize=13, fontweight="bold")
fig.legend(loc="upper left", bbox_to_anchor=(.01, .93), ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig("accuracy.png", dpi=160, facecolor="white"); plt.close(fig)

# Chart 2: loss curves, one panel per model on a shared scale
fig, axs = plt.subplots(1, len(NAMES), figsize=(5 * len(NAMES), 3.9), sharey=True, squeeze=False); top = 0
for ax, n in zip(axs[0], NAMES):
    H = json.load(open(f"runs/{n}/history.json"))
    tr = [(h["step"], h["train"]) for h in H if "train" in h]; va = [(h["step"], h["val"]) for h in H if "val" in h]
    ax.plot(*zip(*tr), color="#257de0", lw=1.6, label="Training"); ax.plot(*zip(*va), color="#f47230", lw=2, marker="o", ms=5, label="Validation")
    ax.set_title(n, loc="left", fontsize=11, color=INK); ax.set_xlabel("Optimiser step"); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0)
    top = max(top, *(v for _, v in tr + va))
axs[0][0].set_ylim(0, top * 1.06)
axs[0][0].set_ylabel("Loss per SQL token")
h, l = axs[0][0].get_legend_handles_labels()
fig.suptitle("Training and validation loss", x=.02, ha="left", fontsize=13, fontweight="bold")
fig.legend(h, l, loc="upper left", bbox_to_anchor=(.01, .93), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .87)); fig.savefig("loss.png", dpi=160, facecolor="white")
