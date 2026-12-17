"""Render all manuscript figures (300 dpi PNG + PDF) from results/results.json."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

BLUE, ORANGE, GREY, LIGHT, DARK, GREEN, RED = "#2563a8", "#d9822b", "#8a8a85", "#c9c9c2", "#222222", "#3a8f5c", "#b8453a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666", "axes.labelcolor": "#222",
                     "xtick.color": "#333", "ytick.color": "#333", "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight"})
CLASSES = ["H1", "H2", "H3", "H4", "H5", "H6"]
SHORT = {"H1": "Fabricated\nfield", "H2": "Undeclared\nstatus", "H3": "Constraint\nviolation",
         "H4": "Rule\nmisbelief", "H5": "Tautology", "H6": "Non-\ndeterminism"}


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.png", dpi=300)
    fig.savefig(f"{out}/{name}.pdf")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec="#555", bold=False, size=8, tc=DARK, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, text=None, color="#555", dx=0, dy=0.012):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                                                   shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7, color="#444")


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")
    fs = 6.8
    box(ax, 0.00, 0.72, 0.135, 0.15, "LLM generators\nassertions and\nk resamples", size=fs)
    box(ax, 0.00, 0.43, 0.135, 0.15, "OpenAPI\nspecification", size=fs)
    box(ax, 0.00, 0.14, 0.135, 0.15, "Deployed build\nn runs, mutants", size=fs)
    ax.add_patch(FancyBboxPatch((0.165, 0.06), 0.205, 0.86, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc="#f2f2ef", ec="#888", lw=0.9))
    ax.text(0.2675, 0.885, "Computed signals", ha="center", fontsize=7.4, fontweight="bold")
    for t, y in [("G  spec grounding", 0.71), ("E  pass rate", 0.555), ("D  value volatility", 0.40),
                 ("M  mutation strength", 0.245), ("C  resample agreement", 0.09)]:
        box(ax, 0.175, y, 0.185, 0.12, t, size=fs)
    for y in (0.795, 0.505, 0.215):
        arrow(ax, 0.135, y, 0.165, y)
    box(ax, 0.405, 0.56, 0.175, 0.28, "Stable failure?\nE ≤ 0.2 and D = 0\nand triage score\nt(a) ≥ θ_ρ", size=fs)
    arrow(ax, 0.37, 0.70, 0.405, 0.70)
    box(ax, 0.405, 0.10, 0.175, 0.30, "Risk model r(a):\nprobability of\nhallucination\ngradient boosting\n(logistic for audit)", size=fs)
    arrow(ax, 0.37, 0.25, 0.405, 0.25)
    arrow(ax, 0.4925, 0.56, 0.4925, 0.40, "no", dx=0.02, dy=-0.01)
    box(ax, 0.625, 0.68, 0.19, 0.20, "Defect-triage queue\nwrong oracle or\nwrong service?", fc="#fbe7d2", ec=ORANGE, size=fs, lw=1.4)
    arrow(ax, 0.58, 0.74, 0.625, 0.78)
    ax.text(0.598, 0.79, "yes", fontsize=7, color="#444", ha="center")
    box(ax, 0.625, 0.42, 0.19, 0.14, "Accept  r ≤ λ_acc\n(RHR ≤ α certified)", size=fs)
    box(ax, 0.625, 0.25, 0.19, 0.13, "Review band\nλ_acc < r < λ_rej", fc="#dbe7f5", ec=BLUE, size=fs, lw=1.4)
    box(ax, 0.625, 0.07, 0.19, 0.14, "Reject  r ≥ λ_rej\n(valid share ≤ β)", size=fs)
    for y in (0.49, 0.315, 0.14):
        arrow(ax, 0.58, 0.25, 0.625, y)
    box(ax, 0.855, 0.42, 0.135, 0.26, "Human\nreviewer", bold=True, size=7.4)
    arrow(ax, 0.815, 0.76, 0.86, 0.62)
    arrow(ax, 0.815, 0.315, 0.86, 0.47)
    ax.text(0.93, 0.38, "valid: kept\n(if it fails, a\ndefect report)\nwrong: removed", ha="center", va="top",
            fontsize=6.4, color="#444")
    save(fig, out, "Fig1_architecture")


def fig_simulator(out):
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    ax.set_xlim(-0.025, 1.025); ax.set_ylim(0, 1); ax.axis("off")
    steps = ["Specification\nfields, types,\nbounds, enums,\nstatus codes;\ndocumented w.p. c",
             "Intended service\nscenario values,\nbusiness rules\n(refunds < 0)",
             "Deployed build\nseeded and\nmirror faults,\nvolatile and\nflaky fields",
             "Generators\nG-A, G-B, G-C\nemit assertions;\ncorrelated errors,\nbelief vs noise",
             "Signals computed\nG: spec checks\nE, D: n runs\nM: mutants\nC: k resamples"]
    w, gap = 0.168, 0.04
    for i, t in enumerate(steps):
        x = i * (w + gap)
        box(ax, x, 0.24, w, 0.66, t, size=6.7)
        if i < 4:
            arrow(ax, x + w + 0.004, 0.57, x + w + gap - 0.004, 0.57)
    ax.text(0.5, 0.07, "Ground truth (hallucinated, fault-revealing) is read from the intended service, which the "
            "verification layer never sees.", ha="center", fontsize=7.0, color="#444", style="italic")
    save(fig, out, "Fig2_simulator")


def fig_classes(R, out):
    d = R["rq1"]["by_gen_type"]
    gens = ["G-A", "G-B", "G-C"]
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    x = np.arange(6)
    for i, g in enumerate(gens):
        vals = [d[c].get(g, 0) for c in CLASSES]
        bars = ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=BLUE, alpha=0.35 + 0.3 * i, label=g)
        ax.bar_label(bars, fontsize=6.5, padding=1.5)
    ax.set_xticks(x, [f"{c}\n{SHORT[c]}" for c in CLASSES], fontsize=7.5)
    ax.set_ylabel("Assertions (seed 0)")
    ax.legend(ncol=3, loc="upper right")
    ax.axvline(2.5, color=LIGHT, ls="--", lw=0.9)
    save(fig, out, "Fig3_classes")


def fig_signals(R, out):
    q = R["rq1"]["signal_quantiles"]
    labels = ["VALID", "REVEALING"] + CLASSES
    names = {"G": "G  grounding", "E": "E  pass rate", "D": "D  volatility",
             "M": "M  mutation", "C": "C  agreement"}
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 2.9), sharey=True)
    for ax, s in zip(axes, "GEDMC"):
        for j, l in enumerate(labels):
            p10, p25, p50, p75, p90 = q[l][s]
            col = GREEN if l == "VALID" else ORANGE if l == "REVEALING" else GREY
            if np.isnan(p50):
                ax.text(0.5, j, "n/a", va="center", ha="center", fontsize=6.5, color="#777")
                continue
            ax.plot([p10, p90], [j, j], color=col, lw=0.9)
            ax.add_patch(plt.Rectangle((p25, j - 0.28), max(p75 - p25, 0.012), 0.56, fc=col, alpha=0.55, ec=col))
            ax.plot([p50, p50], [j - 0.3, j + 0.3], color=DARK, lw=1.2)
        ax.set_xlim(-0.05, 1.05)
        ax.set_title(names[s], fontsize=7.6)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(axis="x", color="#eee")
    axes[0].set_yticks(range(len(labels)), ["Valid", "Valid, fault-\nrevealing"] + CLASSES, fontsize=7)
    axes[0].invert_yaxis()
    save(fig, out, "Fig4_signals")


def fig_recall(R, out):
    rec = R["rq2_class_recall"]
    methods = ["B1 Spec validation", "B2 Execution filter", "B3 Self-consistency", "B5 Execution + mutation",
               "OracleGuard-LR (auto)", "OracleGuard (auto)"]
    lab = ["B1\nSpec", "B2\nExecution", "B3\nConsistency", "B5\nExec+mutation", "OracleGuard\nLR", "OracleGuard\nGBM"]
    M = np.array([[rec[c][m] * 100 for m in methods] for c in CLASSES])
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=135, aspect="auto")
    for i in range(6):
        for j in range(len(methods)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5)
    ax.set_xticks(range(len(methods)), lab, fontsize=7.2)
    ax.set_yticks(range(6), [f"{c} {SHORT[c].replace(chr(10), ' ')}" for c in CLASSES], fontsize=7.4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out, "Fig5_recall")


def fig_effort(R, out):
    T, C = R["rq2_table"], R["rq3_curves"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for key, lab, col, ls in [("queue+boundary", "Triage queue + boundary review", BLUE, "-"),
                              ("boundary only", "Boundary review, no queue", GREY, "-"),
                              ("random only", "Random review, no queue", LIGHT, "--")]:
        xs = [C[key][b_]["Load"] * 100 for b_ in C[key]]
        a.plot(xs, [C[key][b_]["FDC"] * 100 for b_ in C[key]], ls, marker="o", ms=3, color=col, label=lab, lw=1.6)
        b.plot(xs, [C[key][b_]["RHR"] * 100 for b_ in C[key]], ls, marker="o", ms=3, color=col, label=lab, lw=1.6)
    pts = [("B2 Execution filter", "B2", 0), ("B5 Execution + mutation", "B5", 0),
           ("B6 Review all failures", "B6 review all\nfailures", None)]
    a.annotate("B2, B5", (0, 0), xytext=(6, 6), textcoords="offset points", fontsize=6.8, color=RED)
    for nm, lab, load in pts:
        L = (T[nm]["Load"]["mean"] if "Load" in T[nm] else 0) * 100
        a.scatter([L], [T[nm]["FDC"]["mean"] * 100], color=RED, zorder=5, s=18)
        b.scatter([L], [T[nm]["RHR"]["mean"] * 100], color=RED, zorder=5, s=18)
        if load != 0:
            a.annotate(lab, (L, T[nm]["FDC"]["mean"] * 100), xytext=(4, 4), textcoords="offset points",
                       fontsize=6.8, color=RED)
        b.annotate(lab, (L, T[nm]["RHR"]["mean"] * 100), xytext=(4, 3), textcoords="offset points",
                   fontsize=6.8, color=RED)
    a.set_xlabel("Human review load (% of assertions)"); a.set_ylabel("Faults still detectable (FDC, %)")
    b.set_xlabel("Human review load (% of assertions)"); b.set_ylabel("Residual hallucination rate (%)")
    a.set_title("(a) Fault preservation"); b.set_title("(b) Hallucinations left in the suite")
    a.set_ylim(-3, 103); b.set_ylim(0, None)
    a.legend(loc="center right", fontsize=6.8)
    for ax in (a, b):
        ax.grid(color="#eee")
    fig.tight_layout()
    save(fig, out, "Fig6_effort")


def fig_calibration(R, out):
    """Reliability of pooled out-of-fold risk scores (15 equal-width bins, the bins used for ECE), with 95%
    Wilson intervals and bin counts, plus the distribution of the scores. Uses results/revision2.json."""
    p2 = os.path.join(os.path.dirname(out.rstrip("/")) or ".", "results", "revision2.json")
    C = json.load(open(p2))["calibration"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    a.plot([0, 1], [0, 1], color=LIGHT, ls="--", lw=1)
    for key, lab, col, dx in [("gbm", "Gradient boosting", BLUE, -0.004), ("lr", "Logistic regression", ORANGE, 0.004)]:
        bins = [x for x in C[key]["bins"] if x["n"] > 0]
        xs = np.array([x["pred"] for x in bins]) + dx
        ys = np.array([x["obs"] for x in bins])
        lo = ys - np.array([x["obs_lo"] for x in bins]); hi = np.array([x["obs_hi"] for x in bins]) - ys
        sz = 8 + 22 * np.log10(np.array([x["n"] for x in bins]))
        a.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=col, elinewidth=0.8, alpha=0.8)
        a.scatter(xs, ys, s=sz, color=col, alpha=0.85, zorder=3, edgecolor="white", lw=0.4,
                  label=f"{lab} (pooled ECE {C[key]['pooled_ece15']:.3f})")
        a.plot(xs, ys, color=col, lw=0.8, alpha=0.6)
    a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.set_xlabel("Predicted probability (bin mean)"); a.set_ylabel("Observed rate of defective oracles")
    a.set_title("(a) Reliability, 15 bins, 95% Wilson intervals", fontsize=8.2)
    a.legend(fontsize=6.6, loc="lower right"); a.grid(color="#eee")
    edges = np.linspace(0, 1, 16)
    for key, lab, col, off in [("gbm", "Gradient boosting", BLUE, -0.0085), ("lr", "Logistic regression", ORANGE, 0.0085)]:
        ns = [x["n"] for x in C[key]["bins"]]
        b.bar(edges[:-1] + 1 / 30 + off, ns, width=0.017, color=col, alpha=0.85, label=lab)
    b.set_yscale("log"); b.set_xlim(0, 1)
    b.set_xlabel("Predicted probability"); b.set_ylabel("Assertions per bin (log scale)")
    b.set_title(f"(b) Scores per bin (n = {C['gbm']['n']:,})", fontsize=8.2)
    b.legend(fontsize=6.6, loc="upper center"); b.grid(color="#eee", axis="y")
    fig.tight_layout()
    save(fig, out, "Fig7_calibration")


def fig_sensitivity(R, out):
    S = R["rq4_sensitivity"]
    spec = [("completeness", "Spec completeness c", True), ("halluc_mult", "Hallucination odds ×", False),
            ("p_mirror", "Mirror-fault rate", False), ("p_flaky_field", "Flaky-field rate", False),
            ("temperature_noise", "Resample noise", False)]
    fig, axes = plt.subplots(1, 5, figsize=(7.6, 2.5), sharey=True)
    for ax, (k, lab, inv) in zip(axes, spec):
        xs = [float(v) for v in S[k]]
        ax.plot(xs, [S[k][v]["OG_F1"] for v in S[k]], "-o", ms=3, color=BLUE, lw=1.6, label="OracleGuard (auto)")
        ax.plot(xs, [S[k][v]["best_base_F1"] for v in S[k]], "-o", ms=3, color=GREY, lw=1.4, label="Best rule baseline")
        ax.plot(xs, [S[k][v]["B1_F1"] for v in S[k]], "--", ms=3, color=LIGHT, lw=1.2, label="B1 Spec validation")
        ax.set_xlabel(lab, fontsize=7.2)
        if inv:
            ax.invert_xaxis()
        ax.grid(color="#eee")
    axes[0].set_ylabel("F1"); axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=6.4, loc="lower left")
    fig.tight_layout()
    save(fig, out, "Fig8_sensitivity")


def graphical_abstract(R, out):
    T = R["rq2_table"]
    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    ax.set_xlim(-0.01, 1.05); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 0.95, "OracleGuard: keep the tests that find bugs, drop the ones that hallucinate", fontsize=11,
            fontweight="bold", va="top")
    box(ax, 0.0, 0.36, 0.13, 0.38, "LLM-generated\nREST API\nassertions", size=8)
    box(ax, 0.165, 0.36, 0.17, 0.38, "Computed\nevidence:\nspec, execution,\nvolatility,\nmutation,\nresampling", size=7.6)
    box(ax, 0.375, 0.58, 0.20, 0.18, "Stable failures\n→ learned defect-\ntriage queue", fc="#fbe7d2", ec=ORANGE, size=7.6)
    box(ax, 0.375, 0.32, 0.20, 0.20, "Risk model +\ncertified accept /\nreview / reject", fc="#dbe7f5", ec=BLUE, size=7.6)
    arrow(ax, 0.13, 0.55, 0.165, 0.55); arrow(ax, 0.335, 0.60, 0.375, 0.66); arrow(ax, 0.335, 0.50, 0.375, 0.43)
    og, q, b5, b6 = T["OracleGuard (auto)"], T["OracleGuard + triage queue"], T["B5 Execution + mutation"], T["B6 Review all failures"]
    lines = [("Detection F1", f"{og['F1']['mean']:.3f}", f"{b5['F1']['mean']:.3f} best rule"),
             ("Hallucinations kept", f"{og['RHR']['mean'] * 100:.1f}%", f"{b5['RHR']['mean'] * 100:.1f}% best rule"),
             ("Faults detectable", f"{q['FDC']['mean'] * 100:.0f}%", "≈0% automatic\nfilters"),
             ("Human review load", f"{q['Load']['mean'] * 100:.1f}%", f"{b6['Load']['mean'] * 100:.0f}% review all\nfailures")]
    ax.add_patch(FancyBboxPatch((0.605, 0.26), 0.435, 0.54, boxstyle="round,pad=0.01,rounding_size=0.012", fc="white", ec="#555"))
    ax.text(0.63, 0.75, "", fontsize=7)
    ax.text(0.835, 0.755, "OracleGuard", fontsize=6.8, fontweight="bold", ha="center", color=BLUE)
    ax.text(0.905, 0.755, "Comparison", fontsize=7.2, fontweight="bold", ha="left", color="#555")
    for i, (lab, v, c) in enumerate(lines):
        y = 0.66 - i * 0.1
        ax.text(0.618, y, lab, fontsize=6.9, va="center")
        ax.text(0.835, y, v, fontsize=8.4, va="center", ha="center", fontweight="bold", color=BLUE)
        ax.text(0.905, y, c, fontsize=6.4, va="center", ha="left", color="#555")
    arrow(ax, 0.575, 0.55, 0.605, 0.55)
    ax.text(0.0, 0.12, "Synthetic, mechanistic benchmark (SynthAPI-Oracle v2): 11,880 assertions per replicate, 12 services, "
            "220 endpoints, 10 replicates. Signals are computed, not sampled.", fontsize=7.2, color="#444")
    save(fig, out, "Graphical_abstract")


if __name__ == "__main__":
    res = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    os.makedirs(out, exist_ok=True)
    R = json.load(open(res))
    fig_architecture(out); fig_simulator(out); fig_classes(R, out); fig_signals(R, out); fig_recall(R, out)
    fig_effort(R, out); fig_calibration(R, out); fig_sensitivity(R, out); graphical_abstract(R, out)
    print("figures written to", out)
