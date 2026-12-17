"""Export every manuscript table (CSV and Markdown) from results/results.json."""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

MAIN_ORDER = ["B0 No filter", "B1 Spec validation", "B2 Execution filter", "B3 Self-consistency",
              "B4 Spec + execution", "B5 Execution + mutation", "LR on raw signals (auto)",
              "OracleGuard-LR (auto)", "OracleGuard (auto)"]
HITL_ORDER = ["B6 Review all failures", "B7 Random review, same load", "OracleGuard + triage queue",
              "OracleGuard + triage queue + 10% review"]


def fmt(x, pct=False, ci=True):
    if x is None:
        return "–"
    m, lo, hi = x["mean"], x["lo"], x["hi"]
    if pct:
        return f"{m * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]" if ci else f"{m * 100:.1f}"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]" if ci else f"{m:.3f}"


def build(R):
    T = R["rq2_table"]
    out = {}
    rows = []
    for nm in MAIN_ORDER:
        t = T[nm]
        rows.append({"Method": nm, "Precision": fmt(t["P"]) if nm != "B0 No filter" else "–",
                     "Recall": fmt(t["R"]), "F1": fmt(t["F1"]) if nm != "B0 No filter" else "–",
                     "AUROC": fmt(t.get("AUROC"), ci=False) if "AUROC" in t else "–",
                     "AUPRC": fmt(t.get("AUPRC"), ci=False) if "AUPRC" in t else "–",
                     "RHR (%)": fmt(t["RHR"], pct=True), "FDC (%)": fmt(t["FDC"], pct=True, ci=False),
                     "VR (%)": fmt(t["VR"], pct=True, ci=False)})
    out["table_main_automatic"] = pd.DataFrame(rows)
    rows = []
    for nm in HITL_ORDER:
        t = T[nm]
        rows.append({"Policy": nm, "Review load (%)": fmt(t["Load"], pct=True),
                     "FDC (%)": fmt(t["FDC"], pct=True), "RHR (%)": fmt(t["RHR"], pct=True),
                     "F1": fmt(t["F1"], ci=False), "VR (%)": fmt(t["VR"], pct=True, ci=False)})
    out["table_human_in_loop"] = pd.DataFrame(rows)
    rows = []
    for grp, key in [("Automatic, F1", ("rq2_tests_auto", "F1")), ("Automatic, RHR", ("rq2_tests_auto", "RHR")),
                     ("Automatic, AUROC", ("rq2_tests_auc", None)), ("Human-in-loop, FDC", ("rq2_tests_hitl", "FDC")),
                     ("Human-in-loop, RHR", ("rq2_tests_hitl", "RHR"))]:
        d = R[key[0]] if key[1] is None else R[key[0]][key[1]]
        for nm in d["p"]:
            rows.append({"Comparison": grp, "Against": nm, "p (Wilcoxon)": f"{d['p'][nm]:.4f}",
                         "p (Holm)": f"{d['p_holm'][nm]:.4f}", "A12": f"{d['A12'][nm]:.2f}"})
    out["table_tests"] = pd.DataFrame(rows)
    rows = []
    for a, g in R["rq3_gating"].items():
        rows.append({"Target alpha": a, "Auto-accepted (%)": f"{g['auto_accept'] * 100:.1f}",
                     "Auto-rejected (%)": f"{g['auto_reject'] * 100:.1f}",
                     "Reviewed (%)": f"{g['review_load'] * 100:.1f}",
                     "RHR in auto-accepted (%)": f"{g['rhr_auto'] * 100:.2f}",
                     "Runs violating alpha": f"{int(round(g['violation_rate'] * g['n_runs']))}/{g['n_runs']}",
                     "Valid share in auto-rejected (%)": f"{g['valid_in_reject'] * 100:.1f}",
                     "Final RHR (%)": f"{g['rhr_final'] * 100:.2f}", "Final FDC (%)": f"{g['fdc_final'] * 100:.1f}"})
    out["table_certified_gating"] = pd.DataFrame(rows)
    rows = [{"Variant": k, "F1": f"{v['F1']:.3f}", "AUROC": f"{v['AUROC']:.3f}"} for k, v in R["rq4_ablation"].items()]
    out["table_ablation"] = pd.DataFrame(rows)
    qa = R["rq4_queue_ablation"]
    rows = []
    for k, v in qa.items():
        if k == "All stable failures":
            continue
        rows.append({"Queue ranking": k, **{f"FDC at {float(L) * 100:g}% load": f"{v[L]['FDC'] * 100:.1f}"
                                            for L in ("0.03", "0.05", "0.1")}})
    a = qa["All stable failures"]
    rows.append({"Queue ranking": f"All stable failures (load {a['load'] * 100:.1f}%)",
                 "FDC at 3% load": "–", "FDC at 5% load": "–", "FDC at 10% load": f"{a['FDC'] * 100:.1f}*"})
    out["table_queue_scores"] = pd.DataFrame(rows)
    rows = [{"rho": k, "Revealing assertions queued (%)": f"{v['revealing_kept'] * 100:.1f}",
             "Review load (%)": f"{v['load'] * 100:.1f}", "FDC (%)": f"{v['FDC'] * 100:.1f}"}
            for k, v in R["rq4_rho_sweep"].items()]
    out["table_rho"] = pd.DataFrame(rows)
    rows = [{"Setting": k, "F1 (transfer)": f"{v['F1']:.3f}", "F1 (in-distribution)": f"{v['F1_in']:.3f}",
             "AUROC (transfer)": f"{v['AUROC']:.3f}"} for k, v in R["rq4_transfer"].items()]
    out["table_transfer"] = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    res = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
    od = sys.argv[2] if len(sys.argv) > 2 else "tables"
    os.makedirs(od, exist_ok=True)
    for name, df in build(json.load(open(res))).items():
        df.to_csv(f"{od}/{name}.csv", index=False)
        with open(f"{od}/{name}.md", "w") as f:
            f.write(df.to_markdown(index=False))
    print("tables written to", od)
