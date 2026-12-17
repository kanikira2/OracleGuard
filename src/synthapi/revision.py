"""
Analyses added in response to the first-round review (results/revision.json).

  R1  fault accounting: injected, detectable and detected faults per method, with exact counts
  R2  bootstrap intervals (resampling unit: replicate) for headline metrics, review load and transfer
  R3  factual hallucinations (H1-H4) versus defective oracles (H5-H6), evaluated separately
  R4  triage-model labels: annotation budget actually used, smaller budgets, and reviewer label noise;
      risk-model label noise
  R5  gating under clustering: fold-, replicate- and service-level exceedance, an endpoint-level
      design-effect (Kish) variant of the binomial test, and the number of independent services a
      service-level Hoeffding bound would need
  R6  signal construction: mutant counts, operator mix, equivalent/duplicate mutants, M imputation
  R7  sensitivity to the number of executions n and resamples k
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import betainc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .experiments import (BASELINES, OG, OGQ, GRID, best_f1_threshold, boot_ci, features, human_all, make_model,
                          oracleguard, run_replicate, sgr_accept, sgr_reject, stable_failure, suite_metrics,
                          triage_features, triage_theta, cross_fit)
from .simulator import CLASSES, Config, generate, mutants, respond, verdict, Scenario

SEEDS = list(range(10))
FACTUAL = ["H1", "H2", "H3", "H4"]
DEFECTIVE = ["H5", "H6"]


def ci(vals, seed=2026):
    v = [float(x) for x in vals]
    lo, hi = boot_ci(v, np.random.default_rng(seed))
    return dict(mean=float(np.mean(v)), lo=lo, hi=hi, sd=float(np.std(v, ddof=1)), values=v)


# ----------------------------------------------------------------------------------------------- generalised fit
def cross_fit_rev(df, seed, label_noise=0.0, tri_budget=None, tri_noise=0.0, rho=0.80, deff=False,
                  alphas=(0.03, 0.05, 0.10), beta=0.10, delta=0.10):
    """Same protocol as experiments.cross_fit, with human-provided labels that can be noisy or scarce.
    label_noise: probability that a training/calibration label of the risk model is flipped.
    tri_budget: number of labelled stable failures available to train the triage model (None = all).
    tri_noise: probability that a triage label (fault-revealing or not) is wrong.
    Evaluation always uses the simulator's ground truth."""
    rng = np.random.default_rng(seed + 7)
    nrng = np.random.default_rng(seed + 9100)
    X = features(df)
    y_true = df.halluc.values
    y_obs = np.where(nrng.random(len(df)) < label_noise, 1 - y_true, y_true)
    grp = df.svc_idx.values
    clus = (df.svc_idx.values * 1000 + df.endpoint.values)
    risk = np.full(len(df), np.nan)
    tau = np.full(len(df), np.nan)
    lam = {a: np.full(len(df), np.nan) for a in alphas}
    lam_d = {a: np.full(len(df), np.nan) for a in alphas}
    lam_rej = np.full(len(df), np.nan)
    theta = np.full(len(df), np.nan)
    tscore = np.full(len(df), np.nan)
    fold = np.full(len(df), -1)
    TF = triage_features(df)
    sf = stable_failure(df)
    rev_true = df.reveals.values >= 0
    rev_obs = np.where(nrng.random(len(df)) < tri_noise, ~rev_true, rev_true)
    n_tri_labels, n_risk_labels = [], []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=4).split(X, y_true, grp)):
        tr_groups = np.unique(grp[tr])
        cal_groups = rng.choice(tr_groups, size=max(1, len(tr_groups) // 4), replace=False)
        cal = tr[np.isin(grp[tr], cal_groups)]
        fit = tr[~np.isin(grp[tr], cal_groups)]
        clf = make_model("gbm").fit(X[fit], y_obs[fit])
        r_cal = clf.predict_proba(X[cal])[:, 1]
        risk[te] = clf.predict_proba(X[te])[:, 1]
        tau[te] = best_f1_threshold(y_obs[cal], r_cal)
        for a in alphas:
            lam[a][te] = sgr_accept(y_obs[cal], r_cal, a, delta)
            if deff:
                lam_d[a][te] = sgr_accept_deff(y_obs[cal], r_cal, clus[cal], a, delta)
        lam_rej[te] = sgr_reject(y_obs[cal], r_cal, beta, delta)
        fit_sf, cal_sf, te_sf = fit[sf[fit]], cal[sf[cal]], te[sf[te]]
        if tri_budget is not None and tri_budget < len(fit_sf):
            fit_sf = np.sort(np.random.default_rng(seed * 31 + k).choice(fit_sf, tri_budget, replace=False))
        n_tri_labels.append(len(fit_sf) + len(cal_sf))
        n_risk_labels.append(len(fit) + len(cal))
        if rev_obs[fit_sf].any() and (~rev_obs[fit_sf]).any():
            tri = LogisticRegression(max_iter=2000).fit(TF[fit_sf], rev_obs[fit_sf])
            tscore[te_sf] = tri.predict_proba(TF[te_sf])[:, 1]
            theta[te] = triage_theta(tri.predict_proba(TF[cal_sf])[:, 1], rev_obs[cal_sf], rho=rho)
        fold[te] = k
    queue = sf & (np.nan_to_num(tscore, nan=-1) >= np.nan_to_num(theta, nan=2.0))
    return dict(risk=risk, tau=tau, lam_acc=lam, lam_acc_deff=lam_d, lam_rej=lam_rej, theta=theta, queue=queue,
                fold=fold, tscore=tscore, n_tri_labels=float(np.mean(n_tri_labels)),
                n_risk_labels=float(np.mean(n_risk_labels)))


# ----------------------------------------------------------------------------------------------- design effect
def icc_binary(y, g):
    """One-way ANOVA estimator of the intra-cluster correlation for a 0/1 outcome (truncated at 0)."""
    df = pd.DataFrame({"y": y, "g": g})
    st = df.groupby("g").y.agg(["sum", "count"])
    k, N = len(st), len(df)
    if k < 2 or N <= k:
        return 0.0
    ybar = df.y.mean()
    ssb = float(((st["sum"] / st["count"] - ybar) ** 2 * st["count"]).sum())
    ssw = float(((df.y - df.g.map(st["sum"] / st["count"])) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (st["count"] ** 2).sum() / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return float(max(0.0, (msb - msw) / den)) if den > 0 else 0.0


def sgr_accept_deff(y_cal, r_cal, clus, alpha, delta):
    """Fixed-sequence test as in sgr_accept, but each binomial test uses a Kish effective sample size
    n_eff = n / DEFF, DEFF = 1 + (m - 1) * ICC, with ICC estimated among the accepted calibration
    assertions at the endpoint level (m = mean accepted assertions per endpoint)."""
    lam = -1.0
    for q in GRID:
        t = float(np.quantile(r_cal, q))
        acc = r_cal <= t
        n, k = int(acc.sum()), int(y_cal[acc].sum())
        if n == 0:
            continue
        m = n / max(1, len(np.unique(clus[acc])))
        d = max(1.0, 1.0 + (m - 1.0) * icc_binary(y_cal[acc], clus[acc]))
        ne, ke = n / d, k / d
        p = 1.0 if ke >= ne else float(betainc(ne - ke, ke + 1.0, 1.0 - alpha))   # Binom CDF with real n
        if p <= delta:
            lam = t
        else:
            break
    return lam


def gate(d, g, alpha, lam_key="lam_acc", rg=None):
    """Three-way gating per fold. Returns per-fold rows and per-held-out-service rows."""
    rows, srows = [], []
    for k in range(4):
        m = g["fold"] == k
        if not m.any():
            continue
        la = g[lam_key][alpha][m][0]
        lj = max(g["lam_rej"][m][0], la)
        y = d.halluc.values[m]
        q = g["queue"][m]
        r = g["risk"][m]
        acc = (r <= la) & ~q
        rej = (r >= lj) & ~q
        rows.append(dict(fold=k, auto_accept=float(acc.mean()), review=float((~acc & ~rej).mean()),
                         rhr_auto=float(y[acc].mean()) if acc.any() else 0.0,
                         exceed=bool(acc.any() and y[acc].mean() > alpha)))
        svc = d.svc_idx.values[m]
        for s in np.unique(svc):
            sm = (svc == s) & acc
            if sm.any():
                srows.append(dict(service=int(s), n_acc=int(sm.sum()), rhr=float(y[sm].mean()),
                                  exceed=bool(y[sm].mean() > alpha)))
    return rows, srows


# ----------------------------------------------------------------------------------------------- R6 helpers
def mutant_audit(seed=0):
    """Mutant counts, operator mix and equivalent/duplicate mutants, by regenerating the passing responses."""
    df, _ = generate(seed)
    out = dict(n_mutants_mean=float(df.loc[df.M.notna(), "n_mutants"].mean()),
               n_mutants_by_kind=df[df.M.notna()].groupby("kind").n_mutants.mean().round(2).to_dict(),
               n_mutants_dist=df[df.M.notna()].n_mutants.value_counts().sort_index().to_dict(),
               m_defined_share=float(df.M.notna().mean()),
               m_zero_mutants_share=float(((df.n_mutants == 0) & df.M.notna()).mean()),
               m_undefined_by_type=df.M.isna().groupby(df.type).mean().round(3).to_dict(),
               partial_pass_share=float(((df.E > 0) & (df.E < 1)).mean()))
    return out


def operator_mix():
    """Operators applied by simulator.mutants() for each kind of asserted target (deterministic)."""
    return {
        "status code": "every other code in {other 2xx, 204, first declared error, 500} (3-4 mutants)",
        "boolean": "delete, null, negate (3)",
        "money (float)": "delete, null, +0.01, x2+1, sign flip, to string (6)",
        "integer": "delete, null, +1, x10+7, -v-1, to string (6)",
        "string / enum": "delete, null, append suffix, empty string (4)",
    }


def equivalent_mutants(seed=0, n=3000):
    """Share of generated mutants whose mutated response equals the original (equivalent) or another mutant
    of the same assertion (duplicate), for a sample of assertions."""
    from .simulator import _make_endpoint, Assertion
    rng = np.random.default_rng(seed)
    cfg = Config()
    eq = dup = tot = 0
    for _ in range(n):
        ep = _make_endpoint(rng, "s", "d", 0, 0.8, cfg)
        det = [f for f in ep.fields if not f.nondet]
        body = {f.name: (round(float(rng.uniform(-50, 50)), 2) if f.ftype == "money" else
                         int(rng.integers(0, 10)) if f.ftype == "int" else
                         bool(rng.random() < .5) if f.ftype == "bool" else
                         (f.enum[0] if f.enum else "alpha")) for f in det}
        f = det[int(rng.integers(len(det)))] if det else None
        a = Assertion("eq", f.name, body[f.name]) if (f and rng.random() < .8) else Assertion("status_eq", None, ep.success)
        muts = mutants(a, ep, ep.success, body)
        seen = set()
        for st, b in muts:
            key = (st, json.dumps(b, sort_keys=True, default=str))
            tot += 1
            eq += (st == ep.success and b == body)
            dup += key in seen
            seen.add(key)
    return dict(sampled_mutants=tot, equivalent=eq, duplicate=dup)


# ----------------------------------------------------------------------------------------------- main
def main(outdir="results", quick=False):
    t0 = time.time()
    seeds = SEEDS[:2] if quick else SEEDS
    R = {"seeds": seeds}
    reps = {s: run_replicate(s) for s in seeds}

    print('# R1 fault accounting', round(time.time()-t0), flush=True)
    # R1 fault accounting -------------------------------------------------------------------------------------
    methods = ["B0 No filter", "B1 Spec validation", "B2 Execution filter", "B3 Self-consistency",
               "B4 Spec + execution", "B5 Execution + mutation", "LR on raw signals (auto)", "OracleGuard-LR (auto)",
               OG, "B6 Review all failures", "B7 Random review, same load", OGQ, OGQ + " + 10% review"]
    acc = {m: {"detected": [], "fdc": [], "coverage": []} for m in methods}
    inj, seeded, mirror, detectable, revealing = [], [], [], [], []
    for s, r in reps.items():
        ft, d = r["faults"], r["df"]
        n_det = int(d[d.reveals >= 0].reveals.nunique())
        inj.append(len(ft)); mirror.append(int(ft.mirror.sum())); seeded.append(int((~ft.mirror).sum()))
        detectable.append(n_det); revealing.append(int((d.reveals >= 0).sum()))
        det_mirror = int(ft.set_index("fault").loc[d[d.reveals >= 0].reveals.unique(), "mirror"].sum())
        R.setdefault("detectable_mirror", []).append(det_mirror)
        for m in methods:
            fdc = r["methods"][m]["FDC"]
            k = int(round(fdc * n_det))
            acc[m]["detected"].append(k); acc[m]["fdc"].append(fdc); acc[m]["coverage"].append(k / len(ft))
    R["faults"] = dict(injected=ci(inj), seeded=ci(seeded), mirror=ci(mirror), detectable=ci(detectable),
                       detectable_mirror=ci(R.pop("detectable_mirror")), revealing_assertions=ci(revealing),
                       seed0=dict(injected=inj[0], seeded=seeded[0], mirror=mirror[0], detectable=detectable[0]),
                       methods={m: {k: ci(v) for k, v in a.items()} for m, a in acc.items()})

    print('# R2 intervals', round(time.time()-t0), flush=True)
    # R2 intervals for headline metrics -----------------------------------------------------------------------
    R["ci"] = {m: {k: ci([reps[s]["methods"][m][k] for s in seeds]) for k in reps[seeds[0]]["methods"][m]}
               for m in methods}

    print('# R3 factual', round(time.time()-t0), flush=True)
    # R3 factual vs defective ---------------------------------------------------------------------------------
    fx = {}
    for s, r in reps.items():
        d = r["df"]
        dec = {**{k: BASELINES[k](d) for k in list(BASELINES)[1:]},
               "LR on raw signals (auto)": None,
               "OracleGuard-LR (auto)": r["lr"]["risk"] >= r["lr"]["tau"], OG: r["gbm"]["risk"] >= r["gbm"]["tau"]}
        dec.pop("LR on raw signals (auto)")
        for subset, cls in (("factual", FACTUAL), ("defective", DEFECTIVE)):
            msk = d.type.isin(["VALID"] + cls).values
            for k, rej in dec.items():
                mm = suite_metrics(d, rej, msk)
                for met in ("P", "R", "F1", "RHR"):
                    fx.setdefault(subset, {}).setdefault(k, {}).setdefault(met, []).append(mm[met])
        for k, rej in dec.items():
            acc_ = ~rej
            fx.setdefault("rhr_factual_in_full_suite", {}).setdefault(k, []).append(
                float(d.type.isin(FACTUAL).values[acc_].mean()))
    R["factual_vs_defective"] = {sub: ({k: {m: ci(v) for m, v in dd.items()} for k, dd in tab.items()}
                                       if sub != "rhr_factual_in_full_suite" else {k: ci(v) for k, v in tab.items()})
                                 for sub, tab in fx.items()}
    R["class_share"] = {c: float(np.mean([(reps[s]["df"].type == c).mean() for s in seeds])) for c in CLASSES}

    print('# R4 labels', round(time.time()-t0), flush=True)
    # R4 labels ------------------------------------------------------------------------------------------------
    lab = {}
    settings = {"default (all labels, exact)": {}}
    for b in (25, 50, 100, 200, 400):
        settings[f"triage budget {b}"] = {"tri_budget": b}
    for e in (0.03, 0.10, 0.20):
        settings[f"triage label noise {e:.2f}"] = {"tri_noise": e}
    for e in (0.03, 0.10):
        settings[f"risk label noise {e:.2f}"] = {"label_noise": e}
    for nm, kw in settings.items():
        v = {k: [] for k in ("load", "FDC", "RHR", "F1_auto", "RHR_auto", "n_tri_labels", "n_risk_labels",
                             "exceed_05")}
        for s in seeds:
            d = reps[s]["df"]
            g = cross_fit_rev(d, s, **kw)
            rej, load = oracleguard(d, g, 0.0, np.random.default_rng(s + 100))
            m = suite_metrics(d, rej)
            ma = suite_metrics(d, g["risk"] >= g["tau"])
            rows, _ = gate(d, g, 0.05)
            v["load"].append(load); v["FDC"].append(m["FDC"]); v["RHR"].append(m["RHR"])
            v["F1_auto"].append(ma["F1"]); v["RHR_auto"].append(ma["RHR"])
            v["n_tri_labels"].append(g["n_tri_labels"]); v["n_risk_labels"].append(g["n_risk_labels"])
            v["exceed_05"].append(float(np.mean([x["exceed"] for x in rows])))
        lab[nm] = {k: ci(x) for k, x in v.items()}
    R["labels"] = lab

    print('# R5 gating', round(time.time()-t0), flush=True)
    # R5 gating under clustering ------------------------------------------------------------------------------
    gt = {}
    for s in seeds:
        d = reps[s]["df"]
        g = cross_fit_rev(d, s, deff=True)
        for a in (0.03, 0.05, 0.10):
            for key, nm in (("lam_acc", "binomial (i.i.d.)"), ("lam_acc_deff", "design-effect adjusted")):
                rows, srows = gate(d, g, a, key)
                e = gt.setdefault(f"{a}", {}).setdefault(nm, {"fold_exceed": [], "rep_any": [], "svc_exceed": [],
                                                              "auto_accept": [], "rhr_auto": [], "n_services": 0,
                                                              "svc_rhr": []})
                e["fold_exceed"] += [x["exceed"] for x in rows]
                e["rep_any"].append(any(x["exceed"] for x in rows))
                e["svc_exceed"] += [x["exceed"] for x in srows]
                e["svc_rhr"] += [x["rhr"] for x in srows]
                e["auto_accept"].append(float(np.mean([x["auto_accept"] for x in rows])))
                e["rhr_auto"].append(float(np.mean([x["rhr_auto"] for x in rows])))
    R["gating"] = {a: {nm: dict(folds=f"{int(sum(e['fold_exceed']))}/{len(e['fold_exceed'])}",
                                replicates=f"{int(sum(e['rep_any']))}/{len(e['rep_any'])}",
                                services=f"{int(sum(e['svc_exceed']))}/{len(e['svc_exceed'])}",
                                service_rate=float(np.mean(e["svc_exceed"])),
                                service_rhr_p90=float(np.percentile(e["svc_rhr"], 90)),
                                service_rhr_max=float(np.max(e["svc_rhr"])),
                                auto_accept=ci(e["auto_accept"]), rhr_auto=ci(e["rhr_auto"]))
                       for nm, e in dd.items()} for a, dd in gt.items()}
    # independent services a Hoeffding service-level bound would need, at the observed mean service risk
    srhr = np.mean(gt["0.05"]["binomial (i.i.d.)"]["svc_rhr"])
    R["gating_services_needed"] = {str(a): (math.ceil(math.log(1 / 0.10) / (2 * (a - srhr) ** 2)) if a > srhr else None)
                                   for a in (0.05, 0.10)}
    R["gating_services_needed"]["mean_service_rhr"] = float(srhr)
    # ICC of hallucination among accepted assertions (endpoint and service level), seed 0, alpha 0.05
    d = reps[0]["df"] if 0 in reps else reps[seeds[0]]["df"]
    g = reps[seeds[0]]["gbm"]
    acc_ = (g["risk"] <= g["lam_acc"][0.05]) & ~g["queue"]
    R["icc_accepted"] = dict(endpoint=icc_binary(d.halluc.values[acc_], (d.svc_idx * 1000 + d.endpoint).values[acc_]),
                             test=icc_binary(d.halluc.values[acc_],
                                             (d.svc_idx * 100000 + d.endpoint * 100 + d.test).values[acc_]),
                             service=icc_binary(d.halluc.values[acc_], d.svc_idx.values[acc_]))

    print('# R6 signal', round(time.time()-t0), flush=True)
    # R6 signal audit -----------------------------------------------------------------------------------------
    R["mutants"] = {**mutant_audit(0), "operators": operator_mix(), **equivalent_mutants()}

    print('# R7 n and k', round(time.time()-t0), flush=True)
    # R7 n and k sensitivity -----------------------------------------------------------------------------------
    sseeds = [1000, 1001, 1002] if not quick else [1000]
    nk = {}
    for knob, vals in (("n_runs", [2, 3, 5, 8, 10]), ("k_resamples", [1, 3, 5, 8, 10])):
        for v in vals:
            a = {k: [] for k in ("OG_F1", "OG_RHR", "B5_F1", "OGQ_FDC", "OGQ_load", "OG_AUROC")}
            for s in sseeds:
                rr = run_replicate(s, replace(Config(), **{knob: v}), full=False)
                ms = rr["methods"]
                a["OG_F1"].append(ms[OG]["F1"]); a["OG_RHR"].append(ms[OG]["RHR"])
                a["OG_AUROC"].append(ms[OG]["AUROC"])
                a["B5_F1"].append(ms["B5 Execution + mutation"]["F1"])
                a["OGQ_FDC"].append(ms[OGQ]["FDC"]); a["OGQ_load"].append(ms[OGQ]["Load"])
            nk.setdefault(knob, {})[str(v)] = {k: float(np.mean(x)) for k, x in a.items()}
    R["n_k_sensitivity"] = nk

    print('# transfer with', round(time.time()-t0), flush=True)
    # transfer with intervals (same protocol as experiments.main) -----------------------------------------------
    tr = {}
    for held in ("G-A", "G-B", "G-C"):
        f1, f1i = [], []
        for s in seeds:
            d = reps[s]["df"]
            tm = d.generator.values != held
            cf = cross_fit(d, s, "gbm", train_mask=tm, test_mask=~tm)
            msk = ~np.isnan(cf["risk"])
            f1.append(suite_metrics(d, cf["risk"] >= cf["tau"], msk)["F1"])
            f1i.append(suite_metrics(d, reps[s]["gbm"]["risk"] >= reps[s]["gbm"]["tau"], d.generator.values == held)["F1"])
        tr[f"Generator {held} unseen"] = dict(F1=ci(f1), F1_in=ci(f1i), diff=ci(np.array(f1) - np.array(f1i)))
    doms = sorted(reps[seeds[0]]["df"].domain.unique())
    lodo = {}
    for s in seeds:
        d = reps[s]["df"]
        cf = cross_fit(d, s, "gbm", groups=pd.factorize(d.domain)[0], n_splits=len(doms))
        for dom in doms:
            msk = d.domain.values == dom
            lodo.setdefault(dom, {"F1": [], "F1_in": []})
            lodo[dom]["F1"].append(suite_metrics(d, cf["risk"] >= cf["tau"], msk)["F1"])
            lodo[dom]["F1_in"].append(suite_metrics(d, reps[s]["gbm"]["risk"] >= reps[s]["gbm"]["tau"], msk)["F1"])
    for dom in doms:
        tr[f"Domain {dom} unseen"] = dict(F1=ci(lodo[dom]["F1"]), F1_in=ci(lodo[dom]["F1_in"]),
                                          diff=ci(np.array(lodo[dom]["F1"]) - np.array(lodo[dom]["F1_in"])))
    R["transfer_ci"] = tr
    R["runtime_s"] = time.time() - t0
    json.dump(R, open(f"{outdir}/revision.json", "w"), indent=1, default=float)
    return R


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
