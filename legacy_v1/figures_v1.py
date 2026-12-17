"""Render Figures 2-5 of the OracleGuard paper at 300 dpi from results.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open("results.json"))
BLUE = "#2a6fdb"; GREY = "#9a9a92"; LIGHT = "#c9c9c2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#777", "axes.labelcolor": "#333"})

# Figure 2
cls = ["H1", "H2", "H3", "H4", "H5", "H6"]
names = ["Fabricated\nfield", "Wrong\nstatus", "Bad\nconstraint", "Rule\nmisbelief", "Tautology", "Non-\ndeterminism"]
gens = ["G-A", "G-B", "G-C"]
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(6)
for i, g in enumerate(gens):
    vals = [r["by_gen_type"][c][g] for c in cls]
    b = ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=BLUE, alpha=0.3 + 0.35 * i, label=g)
    ax.bar_label(b, fontsize=7, padding=2)
ax.set_xticks(x, [f"{c}\n{n}" for c, n in zip(cls, names)], fontsize=8)
ax.set_ylabel("Hallucinated assertions")
ax.axvline(2.5, color=LIGHT, ls="--", lw=1)
ax.text(1, ax.get_ylim()[1] * 0.97, "contradict the spec", ha="center", color="#555", fontsize=8)
ax.text(4, ax.get_ylim()[1] * 0.97, "invisible to spec checks", ha="center", color="#555", fontsize=8)
ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 0.9))
fig.tight_layout(); fig.savefig("Figure2.png", dpi=300); plt.close(fig)

# Figure 3
methods = ["B1", "B2", "B3", "B4", "OG"]
mlabels = ["B1 Spec", "B2 Execution", "B3 Consistency", "B4 Spec + exec", "OracleGuard"]
M = np.array([[r["per_type_recall"][c][m] * 100 for m in methods] for c in cls])
fig, ax = plt.subplots(figsize=(7, 3.6))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=140, aspect="auto")
for i in range(6):
    for j in range(5):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8,
                fontweight="bold" if (i == 4 and j == 4) else "normal")
ax.set_xticks(range(5), mlabels, fontsize=8); ax.set_yticks(range(6), [f"{c} {n.replace(chr(10), ' ')}" for c, n in zip(cls, names)], fontsize=8)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title("Recall per hallucination class (%)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig("Figure3.png", dpi=300); plt.close(fig)

# Figure 4
b = [float(k) for k in r["rq3"]]
gated = [r["rq3"][k]["RHR"] * 100 for k in r["rq3"]]
rand = [r["rq3_random_RHR"][k] * 100 for k in r["rq3"]]
fig, ax = plt.subplots(figsize=(7, 3.4))
bp = [v * 100 for v in b]
ax.plot(bp, gated, "-o", color=BLUE, lw=2, ms=4, label="Risk-gated review")
ax.plot(bp, rand, "-o", color=GREY, lw=1.8, ms=4, label="Random review")
ax.axhline(rand[-1], color=LIGHT, ls="--", lw=1)
ax.text(12, rand[-1] + 0.15, f"random review at 40%: {rand[-1]:.1f}%", fontsize=8, color="#555")
ax.annotate(f"{gated[2]:.1f}%", (bp[2], gated[2]), xytext=(-24, -14), textcoords="offset points", fontsize=8, fontweight="bold")
ax.set_xlabel("Share of assertions sent to a reviewer (%)"); ax.set_ylabel("Residual hallucination rate (%)")
ax.set_ylim(0, 8.5); ax.set_xticks(bp); ax.legend(frameon=False)
ax.grid(axis="y", color="#eee")
fig.tight_layout(); fig.savefig("Figure4.png", dpi=300); plt.close(fig)

# Figure 5
cs = list(r["rq4_robustness"])
fig, ax = plt.subplots(figsize=(7, 3.4))
cp = [float(c) * 100 for c in cs]
for key, lab, col, alpha, lw in [("OG", "OracleGuard", BLUE, 1, 2.2), ("B4", "B4 Spec + execution", GREY, 1, 1.8), ("B1", "B1 Spec validation", GREY, 0.55, 1.8)]:
    ax.plot(cp, [r["rq4_robustness"][c][key] for c in cs], "-o", color=col, alpha=alpha, lw=lw, ms=4, label=lab)
ax.invert_xaxis(); ax.set_ylim(0, 1); ax.set_xticks(cp)
ax.set_xlabel("Specification completeness (%)"); ax.set_ylabel("F1"); ax.legend(frameon=False, loc="lower left")
ax.grid(axis="y", color="#eee")
fig.tight_layout(); fig.savefig("Figure5.png", dpi=300); plt.close(fig)
print("ok")
