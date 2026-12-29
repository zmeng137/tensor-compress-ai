"""Figures for the survey. Fig 1: published Qwen3-8B results on one storage axis. Fig 2: pilot granularity sweep."""
import json, math, os, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); BLUE, ORANGE, AQUA, YEL = "#257de0", "#f47230", "#00b894", "#f2a600"; INK, SUB = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})

# --- Fig 1. (bits per original parameter, WikiText-2 PPL before, after). Each point is relative to its own paper's baseline.
Q = {"Quantization": (BLUE, "o", [("GPTQ 4-bit", 4.16, 9.72, 10.09), ("GPTQ 3-bit", 3.15, 9.72, 11.47), ("AQLM 2-bit", 2.31, 9.72, 13.27), ("QTIP 2-bit", 2.0, 9.72, 10.39)]),
     "Matrix low rank": (ORANGE, "s", [("ASVD", 14.4, 8.11, 8.76), ("ROCKET", 12.8, 12, 15), ("", 11.2, 12, 18), ("", 9.6, 12, 24), ("", 8.0, 12, 35), ("SVD-LLM", 12.8, 9.72, 27.78)]),
     "Tensor network": (AQUA, "D", [("FTC (attention only)", 15.41, 7.00, 7.12), ("", 14.82, 7.00, 7.36), ("", 14.24, 7.00, 8.48), ("", 13.65, 7.00, 10.70), ("AMPO", 14.4, 8.11, 9.49), ("AMPO", 12.8, 8.11, 37.10)])}
off = {"GPTQ 4-bit": (8, -4), "GPTQ 3-bit": (8, -2), "AQLM 2-bit": (8, 2), "QTIP 2-bit": (4, -14), "ASVD": (-34, -4), "ROCKET": (-8, -15), "SVD-LLM": (-56, -4), "FTC (attention only)": (-112, -14)}
fig, ax = plt.subplots(figsize=(7.4, 4.5), dpi=160)
for name, (c, m, pts) in Q.items():
    ax.scatter([p[1] for p in pts], [100*(p[3]/p[2]-1) for p in pts], s=52, c=c, marker=m, edgecolors="white", linewidths=1.2, zorder=3, label=name)
    for lab, x, b, a in pts:
        if lab: ax.annotate(lab, (x, 100*(a/b-1)), textcoords="offset points", xytext=(-42, -3) if lab == "AMPO" and x < 14 else ((8, 3) if lab == "AMPO" else off[lab]), fontsize=8.5, color=INK)
ax.set_yscale("log"); ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(["+1%", "+3%", "+10%", "+30%", "+100%", "+300%"]); ax.minorticks_off(); ax.set_ylim(1, 600)
ax.set_xlim(1, 16.6); ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16]); ax.grid(axis="y", color="#ececec", lw=.8); ax.set_axisbelow(True)
ax.set_xlabel("Storage: bits per original parameter (16 = uncompressed BF16)"); ax.set_ylabel("Perplexity increase over the uncompressed model")
ax.set_title("Qwen3-8B: published results, no heavy retraining (lower left is better)", loc="left", fontsize=11); ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.45, 1.0))
fig.tight_layout(); fig.savefig(f"{here}/frontier_qwen3_8b.png"); plt.close(fig)

# --- Fig 2. Held-out activation-weighted error relative to matrix SVD at equal parameters.
R = json.load(open(f"{here}/../../pilot/results/gsweep.json")); gs = [1, 2, 4, 8, 16, 32, 64]; rho = 0.5
fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=160); ax.axhline(1, color="#9a9a9a", lw=1); ends = []
for (mod, lab), c, m in zip([("self_attn.q_proj", "attention q_proj"), ("self_attn.o_proj", "attention o_proj"), ("mlp.up_proj", "MLP up_proj"), ("mlp.down_proj", "MLP down_proj")], [BLUE, ORANGE, AQUA, YEL], "osD^"):
    v = collections.defaultdict(list)
    for r in R:
        if r["rho"] == rho and r["name"].endswith(mod): v[r["g"]].append(math.log((r["w_test"] if r["g"] > 1 else r["wsvd_test"]) / r["wsvd_test"]))
    if len(v) < 7: continue
    y = [math.exp(sum(v[g]) / len(v[g])) for g in gs]; ax.plot(range(7), y, color=c, lw=2, marker=m, ms=7, mec="white", mew=1.2, label=lab); ends.append((y[-1], lab))
ax.set_xticks(range(7)); ax.set_xticklabels(["1\n(SVD)", "2", "4", "8", "16", "32", "64\n(near-balanced MPO)"]); ax.set_xlim(-.2, 7.6)
for y, lab in ends: ax.annotate(lab, (6, y), textcoords="offset points", xytext=(10, -3), fontsize=9)
ax.grid(axis="y", color="#ececec", lw=.8); ax.set_axisbelow(True); ax.set_xlabel("Block granularity g of a two-core MPO (parameter count is identical for every g)"); ax.set_ylabel("Held-out weighted error / SVD error"); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Qwen3-1.7B, half the parameters: local error of each cut", loc="left", fontsize=11); fig.tight_layout(); fig.savefig(f"{here}/gsweep.png")
