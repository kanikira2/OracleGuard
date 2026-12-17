"""
OracleGuard experiments on SynthAPI-Oracle v2.

Protocol (per replicate seed):
  outer 4-fold cross-validation grouped by service; inside each training split two
  services are held out as a calibration set. Models are fitted on the remaining
  training services, thresholds are chosen on the calibration services only, and
  every reported number is computed on the held-out test services.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import binom, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GroupKFold

from .simulator import CLASSES, Config, generate

FEATURES = ["g_low", "fail", "flaky", "volatile", "m_low", "c_low", "triage"]
GROUPS = {"G": ["g_low", "triage"], "E": ["fail", "flaky", "triage"], "D": ["volatile", "triage"],
          "M": ["m_low"], "C": ["c_low", "triage"], "T": ["triage"]}


# --------------------------------------------------------------------------------------
# features and models
# --------------------------------------------------------------------------------------
def features(df: pd.DataFrame, drop=(), raw=False) -> np.ndarray:
    M = df.M.fillna(0.5)                     # undefined when the assertion never passes
    if raw:
        return np.c_[df.G, df.E, df.D, M, df.C, df.M.isna()]
    f = pd.DataFrame({
        "g_low": 1 - df.G,
        "fail": 1 - df.E,
        "flaky": 4 * df.E * (1 - df.E),
        "volatile": df.D,
        "m_low": 1 - M,
        "c_low": 1 - df.C,
        # disagreement triage: a stable failure of a grounded, consistent assertion points at the service
        "triage": (1 - df.E) * df.G * df.C * (1 - df.D),
    })
    keep = [c for c in FEATURES if not any(c in GROUPS[d] for d in drop)]
    return f[keep].values


def make_model(name):
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=0)
    return LogisticRegression(max_iter=3000, C=1.0)


def best_f1_threshold(y, r):
    best, bt = -1.0, 0.5
    for t in np.linspace(0.02, 0.98, 97):
        f = precision_recall_fscore_support(y, (r >= t).astype(int), average="binary", zero_division=0)[2]
        if f > best:
            best, bt = f, t
    return bt


GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def sgr_accept(y_cal, r_cal, alpha, delta):
    """Learn-then-Test style fixed-sequence calibration of the acceptance threshold.
    Candidate thresholds are calibration-risk quantiles at acceptance shares 5%, 10%, ..., 95%,
    tested from the most conservative upwards; H0: residual hallucination rate > alpha is rejected
    with a binomial test at level delta. Returns the last certified threshold (-1: accept nothing)."""
    lam = -1.0
    for q in GRID:
        t = float(np.quantile(r_cal, q))
        acc = r_cal <= t
        n, k = int(acc.sum()), int(y_cal[acc].sum())
        if n == 0:
            continue
        if binom.cdf(k, n, alpha) <= delta:
            lam = t
        else:
            break
    return lam


def sgr_reject(y_cal, r_cal, beta, delta):
    """Same procedure for the rejection side: share of valid assertions among the rejected <= beta."""
    lam = 2.0
    for q in GRID:
        t = float(np.quantile(r_cal, 1 - q))
        rej = r_cal >= t
        n, k = int(rej.sum()), int((1 - y_cal[rej]).sum())
        if n == 0:
            continue
        if binom.cdf(k, n, beta) <= delta:
            lam = t
        else:
            break
    return lam


def stable_failure(df):
    """Fails (almost) every run and the asserted value does not vary: a disagreement, not flakiness."""
    return (df.E.values <= 0.2) & (df.D.values == 0)


def triage_score(df):
    return df.G.values * df.C.values


def triage_features(df):
    return np.c_[df.G.values, df.C.values, df.G.values * df.C.values]


def triage_theta(score_cal, rev_cal, rho=0.80):
    """Largest threshold on the triage score that keeps at least rho of the calibration
    fault-revealing stable failures in the queue."""
    t = score_cal[rev_cal]
    if len(t) < 5:
        return 0.0
    return float(np.quantile(t, 1 - rho, method="lower"))


def cross_fit(df, seed, model="gbm", drop=(), raw=False, train_mask=None, test_mask=None, groups=None,
              n_splits=4, sgr=((0.05, 0.10),), beta=0.10, delta=0.10, rho=0.80):
    """Out-of-fold risk scores, the F1 threshold and SGR thresholds chosen per fold on calibration services."""
    rng = np.random.default_rng(seed + 7)
    X = features(df, drop, raw)
    y = df.halluc.values
    grp = df.svc_idx.values if groups is None else groups
    risk = np.full(len(df), np.nan)
    tau = np.full(len(df), np.nan)
    lam_acc = {a: np.full(len(df), np.nan) for a, _ in sgr}
    lam_rej = np.full(len(df), np.nan)
    theta = np.full(len(df), np.nan)
    tscore = np.full(len(df), np.nan)
    TF = triage_features(df)
    fold = np.full(len(df), -1)
    splitter = GroupKFold(n_splits=n_splits)
    for k, (tr, te) in enumerate(splitter.split(X, y, grp)):
        tr_groups = np.unique(grp[tr])
        cal_groups = rng.choice(tr_groups, size=max(1, len(tr_groups) // 4), replace=False)
        cal = tr[np.isin(grp[tr], cal_groups)]
        fit = tr[~np.isin(grp[tr], cal_groups)]
        if train_mask is not None:
            fit = fit[train_mask[fit]]
            cal = cal[train_mask[cal]]
        if test_mask is not None:
            te = te[test_mask[te]]
        clf = make_model(model).fit(X[fit], y[fit])
        r_cal = clf.predict_proba(X[cal])[:, 1]
        risk[te] = clf.predict_proba(X[te])[:, 1]
        tau[te] = best_f1_threshold(y[cal], r_cal)
        for a, d in sgr:
            lam_acc[a][te] = sgr_accept(y[cal], r_cal, a, d)
        lam_rej[te] = sgr_reject(y[cal], r_cal, beta, delta)
        # triage model: among stable failures, P(fault-revealing | G, C), fitted on training services
        sf = stable_failure(df)
        rev = df.reveals.values >= 0
        fit_sf, cal_sf, te_sf = fit[sf[fit]], cal[sf[cal]], te[sf[te]]
        tri = LogisticRegression(max_iter=2000).fit(TF[fit_sf], rev[fit_sf]) if rev[fit_sf].any() else None
        if tri is not None:
            tscore[te_sf] = tri.predict_proba(TF[te_sf])[:, 1]
            sc_cal = tri.predict_proba(TF[cal_sf])[:, 1]
            theta[te] = triage_theta(sc_cal, rev[cal_sf], rho=rho)
        fold[te] = k
    queue = stable_failure(df) & (np.nan_to_num(tscore, nan=-1) >= np.nan_to_num(theta, nan=2.0))
    return dict(risk=risk, tau=tau, lam_acc=lam_acc, lam_rej=lam_rej, theta=theta, queue=queue, fold=fold,
                tscore=tscore)


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def suite_metrics(df, reject, mask=None):
    if mask is None:
        mask = np.ones(len(df), bool)
    y = df.halluc.values[mask]
    rej = reject[mask]
    p, r, f, _ = precision_recall_fscore_support(y, rej.astype(int), average="binary", zero_division=0)
    acc = ~rej
    rhr = float(y[acc].mean()) if acc.any() else 0.0
    rev = df.reveals.values[mask]
    reachable = set(rev[rev >= 0])
    detected = set(rev[acc & (rev >= 0)])
    fdc = len(detected) / max(1, len(reachable))
    vr = float((acc & (y == 0)).sum() / max(1, (y == 0).sum()))
    return dict(P=p, R=r, F1=f, RHR=rhr, FDC=fdc, VR=vr)


def score_metrics(df, risk, mask=None):
    if mask is None:
        mask = ~np.isnan(risk)
    y = df.halluc.values[mask]
    r = risk[mask]
    return dict(AUROC=roc_auc_score(y, r), AUPRC=average_precision_score(y, r),
                Brier=brier_score_loss(y, r), ECE=ece(y, r))


def ece(y, r, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(r[m].mean() - y[m].mean())
    return float(e)


def reliability(y, r, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 20:
            out.append(dict(bin=b, pred=float(r[m].mean()), obs=float(y[m].mean()), n=int(m.sum())))
    return out


def review(df, risk, tau, budget, rng, policy="boundary", a0=0.97, kappa=0.12, base_reject=None):
    """Budgeted human review. Reviewer accuracy falls near the decision boundary:
    acc = a0 - kappa * (1 - |2r - 1|)."""
    n = len(df)
    reject = (risk >= tau) if base_reject is None else base_reject.copy()
    k = int(round(budget * n))
    if k <= 0:
        return reject
    if policy == "boundary":
        idx = np.argsort(np.abs(risk - tau))[:k]
    elif policy == "random":
        idx = rng.choice(n, k, replace=False)
    elif policy == "top_risk":
        idx = np.argsort(-risk)[:k]
    else:
        raise ValueError(policy)
    truth = df.halluc.values[idx].astype(bool)
    acc = a0 - kappa * (1 - np.abs(2 * risk[idx] - 1))
    correct = rng.random(k) < acc
    reject[idx] = np.where(correct, truth, ~truth)
    return reject


def oracleguard(df, cf, budget, rng, policy="boundary", a0=0.97, kappa=0.12, use_queue=True):
    """Full OracleGuard policy. Grounded stable failures go to the human defect-triage queue;
    the rest are gated by risk, with an optional extra review budget (share of the suite).
    Returns (reject mask, review load as share of the suite)."""
    risk, tau = cf["risk"], cf["tau"]
    reject = risk >= tau
    n = len(df)
    reviewed = np.zeros(n, bool)
    if use_queue:
        reviewed |= cf["queue"]
    k = int(round(budget * n))
    if k > 0:
        cand = np.where(~reviewed)[0]
        if policy == "boundary":
            pick = cand[np.argsort(np.abs(risk[cand] - tau[cand]))[:k]]
        elif policy == "random":
            pick = rng.choice(cand, min(k, len(cand)), replace=False)
        else:
            pick = cand[np.argsort(-risk[cand])[:k]]
        reviewed[pick] = True
    idx = np.where(reviewed)[0]
    truth = df.halluc.values[idx].astype(bool)
    acc = a0 - kappa * (1 - np.abs(2 * risk[idx] - 1))
    correct = rng.random(len(idx)) < acc
    reject[idx] = np.where(correct, truth, ~truth)
    return reject, float(reviewed.mean())


def human_all(df, mask, rng, risk=None, a0=0.97, kappa=0.12, base_reject=None):
    """Send every assertion in mask to a reviewer (used for review-all-failures baselines)."""
    reject = np.zeros(len(df), bool) if base_reject is None else base_reject.copy()
    idx = np.where(mask)[0]
    truth = df.halluc.values[idx].astype(bool)
    r = np.full(len(idx), 0.5) if risk is None else risk[idx]
    acc = a0 - kappa * (1 - np.abs(2 * r - 1))
    correct = rng.random(len(idx)) < acc
    reject[idx] = np.where(correct, truth, ~truth)
    return reject


def a12(x, y):
    """Vargha-Delaney A12: probability that a value from x exceeds one from y."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def boot_ci(v, rng, b=10000):
    v = np.asarray(v, float)
    means = rng.choice(v, size=(b, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


# --------------------------------------------------------------------------------------
# one replicate
# --------------------------------------------------------------------------------------
BASELINES = {
    "B0 No filter": lambda d: np.zeros(len(d), bool),
    "B1 Spec validation": lambda d: d.G.values < 1.0,
    "B2 Execution filter": lambda d: d.E.values < 1.0,
    "B3 Self-consistency": lambda d: d.C.values < 0.6,
    "B4 Spec + execution": lambda d: (d.G.values < 1.0) | (d.E.values < 1.0),
    "B5 Execution + mutation": lambda d: (d.E.values < 1.0) | (d.M.fillna(0).values < 0.5),
}
OG = "OracleGuard (auto)"
OGQ = "OracleGuard + triage queue"


def run_replicate(seed, cfg=None, full=True):
    df, ft = generate(seed, cfg)
    out = {"n": len(df), "halluc_rate": float(df.halluc.mean())}
    res = {}
    for name, rule in BASELINES.items():
        res[name] = suite_metrics(df, rule(df))
    gbm = cross_fit(df, seed, "gbm", sgr=((0.03, 0.10), (0.05, 0.10), (0.10, 0.10)))
    res[OG] = {**suite_metrics(df, gbm["risk"] >= gbm["tau"]), **score_metrics(df, gbm["risk"])}
    rng = np.random.default_rng(seed + 100)
    rej, load = oracleguard(df, gbm, 0.0, rng)
    res[OGQ] = {**suite_metrics(df, rej), "Load": load}
    b6_mask = df.E.values < 1.0
    rej6 = human_all(df, b6_mask, rng, risk=gbm["risk"],
                     base_reject=BASELINES["B5 Execution + mutation"](df) & ~b6_mask)
    res["B6 Review all failures"] = {**suite_metrics(df, rej6), "Load": float(b6_mask.mean())}
    if full:
        lr = cross_fit(df, seed, "lr")
        res["OracleGuard-LR (auto)"] = {**suite_metrics(df, lr["risk"] >= lr["tau"]), **score_metrics(df, lr["risk"])}
        raw = cross_fit(df, seed, "lr", raw=True)
        res["LR on raw signals (auto)"] = {**suite_metrics(df, raw["risk"] >= raw["tau"]), **score_metrics(df, raw["risk"])}
        for col, nm in [("G", "B1 Spec validation"), ("E", "B2 Execution filter"), ("C", "B3 Self-consistency")]:
            res[nm].update(score_metrics(df, 1 - df[col].values))
        # random review at the same load as the triage queue
        rr, _ = oracleguard(df, gbm, load, rng, policy="random", use_queue=False)
        res["B7 Random review, same load"] = {**suite_metrics(df, rr), "Load": load}
        rej10, load10 = oracleguard(df, gbm, 0.10, rng)
        res[OGQ + " + 10% review"] = {**suite_metrics(df, rej10), "Load": load10}
        out["lr"] = lr
    out["methods"] = res
    out["df"], out["gbm"], out["faults"] = df, gbm, ft
    return out


def mean_ci(vals, rng):
    lo, hi = boot_ci(vals, rng)
    return dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)), lo=lo, hi=hi)


def paired_tests(reps, ref, others, metric):
    pv, eff = {}, {}
    a = [r["methods"][ref][metric] for r in reps]
    for nm in others:
        b = [r["methods"][nm][metric] for r in reps]
        pv[nm] = 1.0 if np.allclose(a, b) else float(wilcoxon(a, b).pvalue)
        eff[nm] = a12(a, b)
    return {"p": pv, "p_holm": holm(pv), "A12": eff}


def main(seeds=range(10), quick=False, outdir="results"):
    import os
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    R = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in Config().__dict__.items()},
         "seeds": list(seeds)}
    reps = [run_replicate(s) for s in seeds]
    df0 = reps[0]["df"]
    df0.assign(risk_gbm=reps[0]["gbm"]["risk"], risk_lr=reps[0]["lr"]["risk"],
               triage_queue=reps[0]["gbm"]["queue"].astype(int)).to_csv(
        f"{outdir}/synthapi_oracle_v2_seed0.csv", index=False)
    reps[0]["faults"].to_csv(f"{outdir}/faults_seed0.csv", index=False)

    # ---- RQ1
    R["rq1"] = {
        "n_assertions": int(len(df0)), "halluc_rate": float(df0.halluc.mean()),
        "halluc_by_gen": df0.groupby("generator").halluc.mean().to_dict(),
        "by_gen_type": {t: df0[df0.type == t].groupby("generator").size().to_dict() for t in CLASSES},
        "by_domain": df0.groupby("domain").halluc.mean().to_dict(),
        "n_valid": int((df0.halluc == 0).sum()),
        "n_revealing": int((df0.reveals >= 0).sum()),
        "faults_total": int(len(reps[0]["faults"])), "faults_mirror": int(reps[0]["faults"].mirror.sum()),
        "faults_reachable": int(df0[df0.reveals >= 0].reveals.nunique()),
        "signal_means": df0.assign(lab=np.where(df0.reveals >= 0, "REVEALING", df0.type)).groupby("lab")[
            ["G", "E", "D", "M", "C"]].mean().round(3).to_dict(),
        "m_undefined_share": df0.M.isna().groupby(df0.type).mean().to_dict(),
        "valid_flaky_share": float(((df0.E > 0) & (df0.E < 1) & (df0.halluc == 0)).sum() / (df0.halluc == 0).sum()),
        "stable_failure_share": float(stable_failure(df0).mean()),
        "stable_failure_composition": df0[stable_failure(df0)].assign(
            lab=lambda d: np.where(d.reveals >= 0, "REVEALING", d.type)).lab.value_counts().to_dict(),
    }
    alls = pd.concat([r["df"].assign(seed=s) for r, s in zip(reps, seeds)])
    R["rq1"]["halluc_rate_mean"] = float(alls.halluc.mean())
    R["rq1"]["halluc_rate_sd_seeds"] = float(alls.groupby("seed").halluc.mean().std())
    R["rq1"]["reachable_per_seed"] = [int(r["df"][r["df"].reveals >= 0].reveals.nunique()) for r in reps]
    R["rq1"]["revealing_per_seed"] = [int((r["df"].reveals >= 0).sum()) for r in reps]
    # signal distributions for the figure (seed 0, per label)
    lab = np.where(df0.reveals >= 0, "REVEALING", df0.type)
    R["rq1"]["signal_quantiles"] = {
        l: {s: [float(x) for x in np.nanpercentile(df0.loc[lab == l, s], [10, 25, 50, 75, 90])] for s in "GEDMC"}
        for l in ["VALID", "REVEALING"] + CLASSES}

    # ---- RQ2
    rng = np.random.default_rng(2026)
    names = list(reps[0]["methods"])
    R["rq2_table"] = {nm: {m: mean_ci([r["methods"][nm][m] for r in reps], rng)
                           for m in reps[0]["methods"][nm]} for nm in names}
    auto_others = [n for n in names if n.startswith("B") and n not in ("B0 No filter", "B6 Review all failures",
                                                                        "B7 Random review, same load")] + \
                  ["OracleGuard-LR (auto)", "LR on raw signals (auto)"]
    R["rq2_tests_auto"] = {m: paired_tests(reps, OG, auto_others, m) for m in ("F1", "RHR")}
    R["rq2_tests_auc"] = paired_tests(reps, OG, ["B1 Spec validation", "B2 Execution filter", "B3 Self-consistency",
                                                 "OracleGuard-LR (auto)", "LR on raw signals (auto)"], "AUROC")
    R["rq2_tests_hitl"] = {m: paired_tests(reps, OGQ, ["B6 Review all failures", "B7 Random review, same load", OG], m)
                           for m in ("FDC", "RHR", "F1")}
    pcr = {}
    for r in reps:
        d = r["df"]
        rules = {**{k: BASELINES[k](d) for k in list(BASELINES)[1:]},
                 "OracleGuard-LR (auto)": r["lr"]["risk"] >= r["lr"]["tau"], OG: r["gbm"]["risk"] >= r["gbm"]["tau"]}
        for t in CLASSES:
            msk = d.type.values == t
            for k, rej in rules.items():
                pcr.setdefault(t, {}).setdefault(k, []).append(float(rej[msk].mean()))
    R["rq2_class_recall"] = {t: {k: float(np.mean(v)) for k, v in dd.items()} for t, dd in pcr.items()}
    rr = {k: [] for k in ["B2 Execution filter", "B5 Execution + mutation", "OracleGuard-LR (auto)", OG]}
    qk, ql, qcomp = [], [], []
    for r in reps:
        d = r["df"]
        mask = d.reveals.values >= 0
        for k in rr:
            rej = (r["gbm"]["risk"] >= r["gbm"]["tau"]) if k == OG else \
                  (r["lr"]["risk"] >= r["lr"]["tau"]) if k == "OracleGuard-LR (auto)" else BASELINES[k](d)
            rr[k].append(float(rej[mask].mean()))
        q = r["gbm"]["queue"]
        qk.append(float(q[mask].mean())); ql.append(float(q.mean()))
        qcomp.append(pd.Series(np.where(d.reveals >= 0, "REVEALING", d.type)[q]).value_counts(normalize=True))
    R["rq2_revealing_rejected"] = {k: float(np.mean(v)) for k, v in rr.items()}
    R["queue"] = {"revealing_kept": float(np.mean(qk)), "load": float(np.mean(ql)),
                  "composition": pd.concat(qcomp, axis=1).fillna(0).mean(axis=1).to_dict(),
                  "theta_seed0": sorted(set(np.round(reps[0]["gbm"]["theta"], 2).tolist()))}
    clf = LogisticRegression(max_iter=3000).fit(features(df0), df0.halluc)
    R["lr_coefficients"] = dict(zip(FEATURES, map(float, clf.coef_[0])))
    R["lr_intercept"] = float(clf.intercept_[0])
    yy = np.concatenate([r["df"].halluc.values for r in reps])
    R["calibration"] = {"lr": reliability(yy, np.concatenate([r["lr"]["risk"] for r in reps])),
                        "gbm": reliability(yy, np.concatenate([r["gbm"]["risk"] for r in reps]))}

    # ---- RQ3 budget curves (extra review on top of the queue), reviewer sensitivity, guaranteed gating
    budgets = [0, 0.05, 0.10, 0.15, 0.20, 0.30]
    pols = {"queue+boundary": ("boundary", True), "queue+random": ("random", True),
            "boundary only": ("boundary", False), "random only": ("random", False)}
    curves = {p: {b: {"RHR": [], "FDC": [], "F1": [], "Load": []} for b in budgets} for p in pols}
    for s, r in zip(seeds, reps):
        d, g = r["df"], r["gbm"]
        for p, (pol, uq) in pols.items():
            rg = np.random.default_rng(s + 300)
            for b in budgets:
                rej, load = oracleguard(d, g, b, rg, policy=pol, use_queue=uq)
                m = suite_metrics(d, rej)
                for k in ("RHR", "FDC", "F1"):
                    curves[p][b][k].append(m[k])
                curves[p][b]["Load"].append(load)
    R["rq3_curves"] = {p: {str(b): {k: float(np.mean(v)) for k, v in dd.items()} for b, dd in c.items()}
                       for p, c in curves.items()}
    sens = {}
    for a0 in (0.80, 0.85, 0.90, 0.95, 0.99):
        v = {"RHR": [], "FDC": []}
        for s, r in zip(seeds, reps):
            rg = np.random.default_rng(s + 400)
            rej, _ = oracleguard(r["df"], r["gbm"], 0.10, rg, a0=a0)
            m = suite_metrics(r["df"], rej)
            v["RHR"].append(m["RHR"]); v["FDC"].append(m["FDC"])
        sens[str(a0)] = {k: float(np.mean(x)) for k, x in v.items()}
    R["rq3_reviewer_sensitivity"] = sens

    gating = {}
    for alpha in (0.03, 0.05, 0.10):
        rows = []
        for s, r in zip(seeds, reps):
            d, g = r["df"], r["gbm"]
            rg = np.random.default_rng(s + 500)
            for k in range(4):
                m = g["fold"] == k
                risk, la, lj = g["risk"][m], g["lam_acc"][alpha][m][0], g["lam_rej"][m][0]
                lj = max(lj, la)
                y = d.halluc.values[m]
                q = g["queue"][m]
                acc = (risk <= la) & ~q
                rej = (risk >= lj) & ~q
                band = ~acc & ~rej
                truth = y[band].astype(bool)
                ra = 0.97 - 0.12 * (1 - np.abs(2 * risk[band] - 1))
                final_rej = rej.copy()
                final_rej[band] = np.where(rg.random(band.sum()) < ra, truth, ~truth)
                fm = suite_metrics(d[m].reset_index(drop=True), final_rej)
                rows.append(dict(auto_accept=float(acc.mean()), auto_reject=float(rej.mean()),
                                 review_load=float(band.mean()),
                                 rhr_auto=float(y[acc].mean()) if acc.any() else 0.0,
                                 violated=float(acc.any() and y[acc].mean() > alpha),
                                 valid_in_reject=float(1 - y[rej].mean()) if rej.any() else 0.0,
                                 rhr_final=fm["RHR"], fdc_final=fm["FDC"], f1_final=fm["F1"]))
        gt = pd.DataFrame(rows)
        gating[str(alpha)] = {c: float(gt[c].mean()) for c in gt.columns}
        gating[str(alpha)]["violation_rate"] = gating[str(alpha)].pop("violated")
        gating[str(alpha)]["n_runs"] = int(len(gt))
    R["rq3_gating"] = gating

    # ---- RQ4 ablation of the risk model, and of the triage score
    abl = {"Full model": (), "without G (spec grounding)": ("G",), "without E (execution)": ("E",),
           "without D (volatility)": ("D",), "without M (mutation)": ("M",), "without C (consistency)": ("C",),
           "without triage feature": ("T",)}
    ab = {}
    for nm, drop in abl.items():
        f1, auc = [], []
        for s, r in zip(seeds, reps):
            cf = r["gbm"] if not drop else cross_fit(r["df"], s, "gbm", drop=drop)
            f1.append(suite_metrics(r["df"], cf["risk"] >= cf["tau"])["F1"])
            auc.append(roc_auc_score(r["df"].halluc, cf["risk"]))
        ab[nm] = dict(F1=float(np.mean(f1)), AUROC=float(np.mean(auc)))
    R["rq4_ablation"] = ab
    qa = {}
    loads = [0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    scores = {"Learned triage model (default)": lambda d, r: r["gbm"]["tscore"],
              "G x C": lambda d, r: d.G.values * d.C.values, "C only": lambda d, r: d.C.values,
              "G only": lambda d, r: d.G.values}
    for nm, fn in scores.items():
        acc = {L: {"kept": [], "FDC": []} for L in loads}
        for s_, r in zip(seeds, reps):
            d = r["df"]
            sf = stable_failure(d)
            sc = np.where(sf, np.nan_to_num(fn(d, r), nan=-1.0), -np.inf)
            tie = np.random.default_rng(s_).random(len(d)) * 1e-9
            order = np.argsort(-(sc + tie))
            mask = d.reveals.values >= 0
            for L in loads:
                k = min(int(L * len(d)), int(sf.sum()))
                q = np.zeros(len(d), bool); q[order[:k]] = True
                rg = np.random.default_rng(s_ + 600)
                rej = human_all(d, q, rg, risk=r["gbm"]["risk"], base_reject=(r["gbm"]["risk"] >= r["gbm"]["tau"]) & ~q)
                acc[L]["kept"].append(float(q[mask].mean())); acc[L]["FDC"].append(suite_metrics(d, rej)["FDC"])
        qa[nm] = {str(L): {k: float(np.mean(v)) for k, v in a.items()} for L, a in acc.items()}
    sfl, sff = [], []
    for s_, r in zip(seeds, reps):
        d = r["df"]; q = stable_failure(d)
        rej = human_all(d, q, np.random.default_rng(s_ + 600), risk=r["gbm"]["risk"],
                        base_reject=(r["gbm"]["risk"] >= r["gbm"]["tau"]) & ~q)
        sfl.append(float(q.mean())); sff.append(suite_metrics(d, rej)["FDC"])
    qa["All stable failures"] = {"load": float(np.mean(sfl)), "FDC": float(np.mean(sff))}
    R["rq4_queue_ablation"] = qa
    rs = {}
    for rho in (0.6, 0.7, 0.8, 0.9, 0.95):
        kept, load, fdc = [], [], []
        for s, r in zip(seeds, reps):
            d = r["df"]
            cf = cross_fit(d, s, "gbm", rho=rho)
            mask = d.reveals.values >= 0
            kept.append(float(cf["queue"][mask].mean())); load.append(float(cf["queue"].mean()))
            rej, _ = oracleguard(d, cf, 0.0, np.random.default_rng(s + 100))   # same reviewer draws as Table 6
            fdc.append(suite_metrics(d, rej)["FDC"])
        rs[str(rho)] = dict(revealing_kept=float(np.mean(kept)), load=float(np.mean(load)), FDC=float(np.mean(fdc)))
    R["rq4_rho_sweep"] = rs

    # ---- RQ4 transfer
    tr = {}
    for held in ("G-A", "G-B", "G-C"):
        f1, auc, f1_in = [], [], []
        for s, r in zip(seeds, reps):
            d = r["df"]
            tm = d.generator.values != held
            cf = cross_fit(d, s, "gbm", train_mask=tm, test_mask=~tm)
            msk = ~np.isnan(cf["risk"])
            f1.append(suite_metrics(d, cf["risk"] >= cf["tau"], msk)["F1"])
            auc.append(roc_auc_score(d.halluc.values[msk], cf["risk"][msk]))
            f1_in.append(suite_metrics(d, r["gbm"]["risk"] >= r["gbm"]["tau"], d.generator.values == held)["F1"])
        tr[f"Generator {held} unseen"] = dict(F1=float(np.mean(f1)), AUROC=float(np.mean(auc)), F1_in=float(np.mean(f1_in)))
    doms = sorted(reps[0]["df"].domain.unique())
    lodo = {}
    for s, r in zip(seeds, reps):
        d = r["df"]
        g = pd.factorize(d.domain)[0]
        cf = cross_fit(d, s, "gbm", groups=g, n_splits=len(doms))
        for dom in doms:
            msk = d.domain.values == dom
            lodo.setdefault(dom, {"F1": [], "AUROC": [], "F1_in": []})
            lodo[dom]["F1"].append(suite_metrics(d, cf["risk"] >= cf["tau"], msk)["F1"])
            lodo[dom]["AUROC"].append(roc_auc_score(d.halluc.values[msk], cf["risk"][msk]))
            lodo[dom]["F1_in"].append(suite_metrics(d, r["gbm"]["risk"] >= r["gbm"]["tau"], msk)["F1"])
    for dom in doms:
        tr[f"Domain {dom} unseen"] = {k: float(np.mean(v)) for k, v in lodo[dom].items()}
    R["rq4_transfer"] = tr

    # ---- RQ4 sensitivity of the conclusions to simulator assumptions
    knobs = {
        "completeness": [1.0, 0.85, 0.70, 0.55, 0.40],
        "halluc_mult": [0.5, 0.75, 1.0, 1.5, 2.0],
        "p_mirror": [0.0, 0.2, 0.35, 0.5, 0.7],
        "p_flaky_field": [0.0, 0.04, 0.08, 0.16, 0.25],
        "temperature_noise": [0.10, 0.25, 0.40, 0.55],
    }
    sw = {}
    sseeds = [1000, 1001, 1002] if not quick else [1000]
    for knob, vals in knobs.items():
        sw[knob] = {}
        for v in vals:
            acc = {k: [] for k in ("OG_F1", "best_base_F1", "B1_F1", "B5_F1", "OGQ_FDC", "OGQ_load",
                                   "B6_load", "B6_FDC", "OG_RHR", "B5_RHR", "OGQ_RHR")}
            bb_names = []
            for s in sseeds:
                cfg = replace(Config(), **{knob: v})
                ms = run_replicate(s, cfg, full=False)["methods"]
                bases = {k: ms[k]["F1"] for k in BASELINES if k != "B0 No filter"}
                bb = max(bases, key=bases.get)
                bb_names.append(bb)
                acc["OG_F1"].append(ms[OG]["F1"]); acc["best_base_F1"].append(bases[bb])
                acc["B1_F1"].append(ms["B1 Spec validation"]["F1"]); acc["B5_F1"].append(ms["B5 Execution + mutation"]["F1"])
                acc["OGQ_FDC"].append(ms[OGQ]["FDC"]); acc["OGQ_load"].append(ms[OGQ]["Load"])
                acc["B6_FDC"].append(ms["B6 Review all failures"]["FDC"]); acc["B6_load"].append(ms["B6 Review all failures"]["Load"])
                acc["OG_RHR"].append(ms[OG]["RHR"]); acc["B5_RHR"].append(ms["B5 Execution + mutation"]["RHR"])
                acc["OGQ_RHR"].append(ms[OGQ]["RHR"])
            sw[knob][str(v)] = {k: float(np.mean(x)) for k, x in acc.items()}
            sw[knob][str(v)]["best_base"] = max(set(bb_names), key=bb_names.count)
    R["rq4_sensitivity"] = sw
    R["runtime_s"] = time.time() - t0
    json.dump(R, open(f"{outdir}/results.json", "w"), indent=1, default=float)
    return R


if __name__ == "__main__":
    import sys
    main(quick="--quick" in sys.argv)
