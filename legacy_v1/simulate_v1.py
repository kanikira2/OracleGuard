"""
OracleGuard synthetic benchmark (SynthAPI-Oracle).

Simulates LLM-generated REST API test assertions over 12 synthetic OpenAPI
services, injects a six-class oracle hallucination taxonomy, computes four
verification signals per assertion, and evaluates baselines, OracleGuard
(automatic) and OracleGuard with risk-gated human review.

Everything here is synthetic. Fixed seeds make every number reproducible.
"""
import json, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from scipy.stats import wilcoxon

TYPES = ["VALID", "H1", "H2", "H3", "H4", "H5", "H6"]
TYPE_NAMES = {
    "H1": "Fabricated field or path",
    "H2": "Undeclared status code",
    "H3": "Constraint violation",
    "H4": "Business-rule misbelief",
    "H5": "Tautological oracle",
    "H6": "Non-deterministic over-specification",
}
SERVICES = [
    ("policy-admin", "Insurance", 26), ("claims", "Insurance", 22),
    ("payments", "Fintech", 24), ("ledger", "Fintech", 18),
    ("appointments", "Healthcare", 16), ("ehr-gateway", "Healthcare", 20),
    ("iot-telemetry", "IoT", 14), ("device-registry", "IoT", 12),
    ("catalog", "E-commerce", 22), ("orders", "E-commerce", 20),
    ("identity", "Platform", 15), ("notifications", "Platform", 11),
]
# hallucination mix per generator: P(VALID), then H1..H6
GENERATORS = {
    "G-A": [0.80, 0.030, 0.035, 0.035, 0.040, 0.035, 0.025],
    "G-B": [0.72, 0.050, 0.045, 0.050, 0.050, 0.050, 0.035],
    "G-C": [0.63, 0.085, 0.055, 0.060, 0.060, 0.065, 0.045],
}
TESTS_PER_ENDPOINT = 6
ASSERTS_PER_TEST = 3
FAULTS_PER_SERVICE = 4


def generate(seed, completeness_override=None):
    rng = np.random.default_rng(seed)
    rows = []
    fault_id = 0
    for s_idx, (svc, dom, n_ep) in enumerate(SERVICES):
        c = completeness_override if completeness_override is not None else rng.uniform(0.6, 0.95)
        # seeded implementation faults, each on one endpoint
        faulty = {}
        for _ in range(FAULTS_PER_SERVICE):
            faulty.setdefault(int(rng.integers(n_ep)), []).append(fault_id)
            fault_id += 1
        for ep in range(n_ep):
            for gen, mix in GENERATORS.items():
                n = TESTS_PER_ENDPOINT * ASSERTS_PER_TEST
                types = rng.choice(TYPES, size=n, p=mix)
                for t in types:
                    reveals = -1
                    if t == "VALID" and ep in faulty and rng.random() < 0.18:
                        reveals = int(rng.choice(faulty[ep]))
                    # --- signal G: specification grounding (1 = grounded)
                    documented = rng.random() < c
                    if t in ("H1", "H2", "H3") and documented:
                        g = rng.beta(2, 8)
                    elif t == "VALID" and not documented and rng.random() < 0.25:
                        g = rng.beta(3, 5)  # valid but references undocumented behaviour
                    else:
                        g = rng.beta(8, 2)
                    # --- signal E: execution agreement over 5 runs on reference build
                    if t == "VALID":
                        if reveals >= 0:
                            p_pass = 0.0
                        elif rng.random() < 0.06:  # order-dependent or environment-flaky valid test
                            p_pass = rng.uniform(0.5, 0.9)
                        else:
                            p_pass = 0.99
                    elif t in ("H1", "H2", "H3"):
                        p_pass = 0.25  # permissive SUT accepts the wrong expectation
                    elif t == "H4":
                        p_pass = 0.55  # the implementation shares the misbelief
                    elif t == "H5":
                        p_pass = 1.0
                    else:  # H6
                        p_pass = rng.uniform(0.4, 0.95)
                    e = rng.binomial(5, p_pass) / 5
                    # --- signal M: mutation sensitivity
                    m = {"VALID": rng.beta(4, 3), "H5": rng.beta(2, 6), "H6": rng.beta(3, 4)}.get(t, rng.beta(4, 3.5))
                    # --- signal C: cross-sample consistency (k=5 resamples)
                    cpar = {"VALID": (5, 2), "H1": (2.5, 3.5), "H2": (3, 3.5), "H3": (3, 3),
                            "H4": (5, 2.5), "H5": (5, 2), "H6": (4, 3)}[t]
                    cc = rng.beta(*cpar)
                    rows.append(dict(service=svc, domain=dom, svc_idx=s_idx, endpoint=ep, generator=gen,
                                     type=t, halluc=int(t != "VALID"), reveals=reveals,
                                     G=g, E=e, M=m, C=cc, completeness=c))
    return pd.DataFrame(rows), fault_id


def features(df, drop=()):
    f = pd.DataFrame({
        "g_low": 1 - df.G,
        "fail": 1 - df.E,
        "flaky": 4 * df.E * (1 - df.E),
        "m_low": 1 - df.M,
        "c_low": 1 - df.C,
        # disagreement triage: a failure on a well-grounded, stable assertion points at the SUT, not the oracle
        "triage": (1 - df.E) * df.G * df.C,
    })
    groups = {"G": ["g_low", "triage"], "E": ["fail", "flaky", "triage"], "M": ["m_low"],
              "C": ["c_low", "triage"], "T": ["triage"]}
    cols = [c for c in f.columns if not any(c in groups[d] for d in drop)]
    return f[cols].values


def oof_risk(df, drop=()):
    X, y, grp = features(df, drop), df.halluc.values, df.svc_idx.values
    risk = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=4).split(X, y, grp):
        clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        risk[te] = clf.predict_proba(X[te])[:, 1]
    return risk


def suite_metrics(df, reject, n_faults):
    y = df.halluc.values
    p, r, f, _ = precision_recall_fscore_support(y, reject.astype(int), average="binary", zero_division=0)
    acc = ~reject
    rhr = y[acc].mean() if acc.sum() else 0.0
    revealed = set(df.reveals.values[acc & (df.reveals.values >= 0)])
    fdr = len(revealed) / n_faults
    valid_kept = (acc & (y == 0)).sum() / (y == 0).sum()
    return dict(P=p, R=r, F1=f, RHR=rhr, FDR=fdr, VR=valid_kept)


def hitl(df, risk, budget, threshold, reviewer_acc=0.95, rng=None):
    """Risk-gated review: humans see the budget*N assertions whose risk lies closest to the threshold."""
    n = len(df)
    k = int(round(budget * n))
    reject = risk >= threshold
    if k > 0:
        idx = np.argsort(np.abs(risk - threshold))[:k]
        truth = df.halluc.values[idx].astype(bool)
        correct = rng.random(k) < reviewer_acc
        reject[idx] = np.where(correct, truth, ~truth)
    return reject


def best_threshold(df, risk):
    y = df.halluc.values
    best, bt = -1, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        f = precision_recall_fscore_support(y, (risk >= t).astype(int), average="binary", zero_division=0)[2]
        if f > best:
            best, bt = f, t
    return bt


def run(seed):
    df, nf = generate(seed)
    rng = np.random.default_rng(seed + 1000)
    risk = oof_risk(df)
    # threshold chosen inside the training folds would be ideal; we use a fixed policy threshold from seed 0 calibration
    thr = THRESHOLD
    out = {}
    out["B0 No filter"] = suite_metrics(df, np.zeros(len(df), bool), nf)
    out["B1 Spec validation"] = suite_metrics(df, df.G.values < 0.5, nf)
    out["B2 Execution filter"] = suite_metrics(df, df.E.values < 1.0, nf)
    out["B3 Self-consistency"] = suite_metrics(df, df.C.values < 0.5, nf)
    out["B4 Spec + execution"] = suite_metrics(df, (df.G.values < 0.5) | (df.E.values < 1.0), nf)
    out["OracleGuard auto"] = suite_metrics(df, risk >= thr, nf)
    out["OracleGuard + HITL 10%"] = suite_metrics(df, hitl(df, risk, 0.10, thr, rng=rng), nf)
    out["OracleGuard + HITL 20%"] = suite_metrics(df, hitl(df, risk, 0.20, thr, rng=rng), nf)
    auroc = {
        "B1 Spec validation": roc_auc_score(df.halluc, 1 - df.G),
        "B2 Execution filter": roc_auc_score(df.halluc, 1 - df.E),
        "B3 Self-consistency": roc_auc_score(df.halluc, 1 - df.C),
        "OracleGuard auto": roc_auc_score(df.halluc, risk),
    }
    for k, v in auroc.items():
        out[k]["AUROC"] = v
    return df, nf, risk, out


if __name__ == "__main__":
    # calibrate the policy threshold once, on a held-out calibration seed (99) never used for evaluation
    dfc, _ = generate(99)
    THRESHOLD = round(best_threshold(dfc, oof_risk(dfc)), 2)
    df0, nf0 = generate(0)
    r0 = oof_risk(df0)
    results = {"threshold": THRESHOLD}

    # --- RQ1: dataset description (seed 0)
    desc = df0.groupby(["generator", "type"]).size().unstack(fill_value=0)
    results["n_assertions"] = int(len(df0))
    results["n_tests"] = int(len(df0) / ASSERTS_PER_TEST)
    results["n_endpoints"] = int(sum(s[2] for s in SERVICES))
    results["n_faults"] = int(nf0)
    results["by_gen_type"] = desc.to_dict()
    results["halluc_rate_by_gen"] = df0.groupby("generator").halluc.mean().round(4).to_dict()
    results["halluc_rate_overall"] = round(df0.halluc.mean(), 4)
    results["n_valid_revealing"] = int((df0.reveals >= 0).sum())
    results["faults_reachable"] = int(df0[df0.reveals >= 0].reveals.nunique())
    results["by_domain"] = df0.groupby("domain").halluc.mean().round(4).to_dict()

    # --- RQ2: ten seeds
    seeds = list(range(10))
    per = {}
    per_type_recall = {}
    for s in seeds:
        df, nf, risk, out = run(s)
        for k, v in out.items():
            per.setdefault(k, []).append(v)
        rej = risk >= THRESHOLD
        rej_b4 = (df.G.values < 0.5) | (df.E.values < 1.0)
        for t in TYPES[1:]:
            mask = df.type.values == t
            per_type_recall.setdefault(t, {"B1": [], "B2": [], "B3": [], "B4": [], "OG": []})
            per_type_recall[t]["OG"].append(rej[mask].mean())
            per_type_recall[t]["B4"].append(rej_b4[mask].mean())
            per_type_recall[t]["B1"].append((df.G.values[mask] < 0.5).mean())
            per_type_recall[t]["B2"].append((df.E.values[mask] < 1).mean())
            per_type_recall[t]["B3"].append((df.C.values[mask] < 0.5).mean())
        if s == 0:
            # false positive / fault-revealing analysis
            reveal = df.reveals.values >= 0
            results["revealing_rejected_B2"] = float(rej_b4[reveal].mean())
            results["revealing_rejected_OG"] = float(rej[reveal].mean())
    summary = {}
    for k, lst in per.items():
        summary[k] = {m: [float(np.mean([d[m] for d in lst])), float(np.std([d[m] for d in lst], ddof=1))]
                      for m in lst[0]}
    results["rq2"] = summary
    results["per_type_recall"] = {t: {b: float(np.mean(v)) for b, v in d.items()} for t, d in per_type_recall.items()}
    f1_og = [d["F1"] for d in per["OracleGuard auto"]]
    for b in ["B1 Spec validation", "B2 Execution filter", "B3 Self-consistency", "B4 Spec + execution"]:
        results.setdefault("wilcoxon_F1", {})[b] = float(wilcoxon(f1_og, [d["F1"] for d in per[b]]).pvalue)
    fdr_og = [d["FDR"] for d in per["OracleGuard auto"]]
    results["wilcoxon_FDR_vs_B4"] = float(wilcoxon(fdr_og, [d["FDR"] for d in per["B4 Spec + execution"]]).pvalue)

    # --- RQ3: budget curve (mean over 10 seeds)
    budgets = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    curve = {b: {"RHR": [], "FDR": [], "F1": []} for b in budgets}
    rand_curve = {b: [] for b in budgets}
    for s in seeds:
        df, nf = generate(s)
        risk = oof_risk(df)
        rng = np.random.default_rng(s + 2000)
        for b in budgets:
            m = suite_metrics(df, hitl(df, risk, b, THRESHOLD, rng=rng), nf)
            for key in curve[b]:
                curve[b][key].append(m[key])
            # random-review baseline: humans review a random b*N sample
            rej = risk >= THRESHOLD
            k = int(round(b * len(df)))
            idx = rng.choice(len(df), k, replace=False)
            truth = df.halluc.values[idx].astype(bool)
            correct = rng.random(k) < 0.95
            rej[idx] = np.where(correct, truth, ~truth)
            rand_curve[b].append(suite_metrics(df, rej, nf)["RHR"])
    results["rq3"] = {str(b): {k: float(np.mean(v)) for k, v in d.items()} for b, d in curve.items()}
    results["rq3_random_RHR"] = {str(b): float(np.mean(v)) for b, v in rand_curve.items()}

    # --- RQ4: ablation (mean over 10 seeds) + robustness to spec completeness
    abl = {"Full OracleGuard": (), "without G (spec grounding)": ("G",), "without E (execution)": ("E",),
           "without M (mutation)": ("M",), "without C (consistency)": ("C",), "without triage term": ("T",)}
    abl_res = {}
    for name, drop in abl.items():
        f1s, aucs, fdrs = [], [], []
        for s in seeds:
            df, nf = generate(s)
            risk = oof_risk(df, drop)
            thr = best_threshold(df, risk) if drop else THRESHOLD
            m = suite_metrics(df, risk >= thr, nf)
            f1s.append(m["F1"]); fdrs.append(m["FDR"]); aucs.append(roc_auc_score(df.halluc, risk))
        abl_res[name] = {"F1": float(np.mean(f1s)), "AUROC": float(np.mean(aucs)), "FDR": float(np.mean(fdrs))}
    results["rq4_ablation"] = abl_res

    rob = {}
    for c in [1.0, 0.85, 0.70, 0.55, 0.40]:
        vals = {"B1": [], "B4": [], "OG": []}
        for s in seeds[:5]:
            df, nf = generate(s, completeness_override=c)
            risk = oof_risk(df)
            vals["OG"].append(suite_metrics(df, risk >= THRESHOLD, nf)["F1"])
            vals["B1"].append(suite_metrics(df, df.G.values < 0.5, nf)["F1"])
            vals["B4"].append(suite_metrics(df, (df.G.values < 0.5) | (df.E.values < 1), nf)["F1"])
        rob[str(c)] = {k: float(np.mean(v)) for k, v in vals.items()}
    results["rq4_robustness"] = rob

    # logistic coefficients on full seed-0 data, for interpretability
    clf = LogisticRegression(max_iter=2000).fit(features(df0), df0.halluc)
    results["coefficients"] = dict(zip(["g_low", "fail", "flaky", "m_low", "c_low", "triage"],
                                       [round(float(x), 3) for x in clf.coef_[0]]))
    results["intercept"] = round(float(clf.intercept_[0]), 3)

    df0.assign(risk=r0).to_csv("synthapi_oracle_seed0.csv", index=False)
    json.dump(results, open("results.json", "w"), indent=1, default=float)
    print(json.dumps(results, indent=1, default=float))
