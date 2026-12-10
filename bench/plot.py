"""Chart for bench/results/retrieval.json: top-1 and top-20 hit rate, current vs. hybrid pipelines."""

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
res = json.loads((ROOT / "results" / "retrieval.json").read_text())
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 10, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})

shown = ["Dense + rerank (current pipeline)", "BM25 keyword", "Hybrid + rerank"]
labels = {"Dense + rerank (current pipeline)": "Before: embeddings + reranker", "BM25 keyword": "Keyword search only",
          "Hybrid + rerank": "After: hybrid + reranker"}
sets = [("golden", "Original set\n(38)"), ("templated", "Generated\n(300)"),
        ("handwritten_named", "New: named\n(24)"),
        ("handwritten_paraphrase", "New: no name,\nparaphrased (24)"),
        ("handwritten_tier_few", "New: profs with\n2-6 ratings (18)")]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
for ax, metric, title in ((axes[0], "recall@1", "Right professor ranked first"),
                          (axes[1], "recall@20", "Right professor in the top 20")):
    w = 0.8 / len(shown)
    for j, r in enumerate(shown):
        vals = [100 * next(x[metric] for x in res if x["set"] == s and x["retriever"] == r) for s, _ in sets]
        xs = np.arange(len(sets)) + (j - 1) * w
        ax.bar(xs, vals, width=w * 0.92, color=SERIES[j], label=labels[r])
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(sets)), [s for _, s in sets], fontsize=8)
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
axes[0].set_ylabel("% of queries")
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=3, fontsize=9)
fig.suptitle("ProfTalk retrieval: adding keyword search to embedding search", x=0.01, ha="left",
             fontweight="bold", fontsize=12, y=1.02)
fig.savefig(ROOT / "results" / "retrieval.png")
print("wrote bench/results/retrieval.png")
