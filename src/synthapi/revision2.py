"""
Analyses added in the second revision (editor comments), written to results/revision2.json.

  E1  calibration: pooled out-of-fold reliability with bin counts and Wilson intervals, pooled ECE computed
      from the same predictions and bins as the figure, and the per-replicate ECE reported in Table 4
  E2  transfer: unrounded transfer-minus-in-distribution differences (read from revision.json)
  E3  endpoint-level gating with an independent calibration portfolio: a binomial fixed-sequence test on one
      randomly drawn accepted assertion per calibration endpoint, valid if calibration endpoints are
      independent draws; evaluated per fold, replicate, service and endpoint
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.stats import binom
from sklearn.model_selection import GroupKFold

from .experiments import GRID, ece, features, make_model, run_replicate
from .simulator import Config, generate

SEEDS = list(range(10))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def reliability_table(y, r, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(r, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            rows.append(dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=0))
            continue
        k = int(y[m].sum())
        lo, hi = wilson(k, n)
        rows.append(dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=n, pred=float(r[m].mean()),
                         obs=float(y[m].mean()), obs_lo=lo, obs_hi=hi,
                         contrib=float(m.mean() * abs(r[m].mean() - y[m].mean()))))
    return rows


def ece_equal_mass(y, r, bins=15):
    order = np.argsort(r)
    e = 0.0
    for chunk in np.array_split(order, bins):
        e += len(chunk) / len(r) * abs(r[chunk].mean() - y[chunk].mean())
    return float(e)


def endpoint_test(y_cal, r_cal, ep_cal, alpha, delta, rng):
    """Fixed-sequence test over the acceptance grid using one random accepted assertion per endpoint."""
    lam = -1.0
    u = rng.random(len(r_cal))                     # one draw per assertion, reused across thresholds
    for q in GRID:
        t = float(np.quantile(r_cal, q))
        acc = r_cal <= t
        if not acc.any():
            continue
        # per endpoint, keep the accepted assertion with the smallest u: a uniform draw among accepted ones
        idx = np.flatnonzero(acc)
        order = np.lexsort((u[idx], ep_cal[idx]))
        idx = idx[order]
        first = np.r_[True, ep_cal[idx][1:] != ep_cal[idx][:-1]]
        pick = idx[first]
        n, k = len(pick), int(y_cal[pick].sum())
        if binom.cdf(k, n, alpha) <= delta:
            lam = t
        else:
            break
    return lam


def main(outdir="results", quick=False):
    t0 = time.time()
    seeds = SEEDS[:2] if quick else SEEDS
    R = {"seeds": seeds}
    reps = {s: run_replicate(s) for s in seeds}
    print("replicates", round(time.time() - t0), flush=True)

    # E1 calibration ------------------------------------------------------------------------------------------
    cal = {}
    for key, nm in (("gbm", "OracleGuard (GBM)"), ("lr", "OracleGuard, logistic")):
        ys = np.concatenate([reps[s]["df"].halluc.values for s in seeds])
        rs = np.concatenate([reps[s][key]["risk"] for s in seeds])
        per_rep = [ece(reps[s]["df"].halluc.values, reps[s][key]["risk"]) for s in seeds]
        cal[key] = dict(name=nm, pooled_ece15=ece(ys, rs, 15), pooled_ece10=ece(ys, rs, 10),
                        pooled_ece_equal_mass15=ece_equal_mass(ys, rs, 15),
                        per_replicate_ece_mean=float(np.mean(per_rep)), per_replicate_ece=per_rep,
                        n=int(len(rs)), share_below_0_1=float((rs < 0.1).mean()),
                        share_above_0_9=float((rs > 0.9).mean()),
                        bins=reliability_table(ys, rs, 15))
    R["calibration"] = cal

    # E2 transfer (unrounded, from the first revision's analysis) ------------------------------------------------
    try:
        V = json.load(open(f"{outdir}/revision.json"))
        R["transfer_unrounded"] = {k: dict(diff=v["diff"]["mean"], lo=v["diff"]["lo"], hi=v["diff"]["hi"],
                                           tr=v["F1"]["mean"], ind=v["F1_in"]["mean"])
                                   for k, v in V["transfer_ci"].items()}
        R["transfer_max_abs_diff"] = max(abs(v["diff"]) for v in R["transfer_unrounded"].values())
    except FileNotFoundError:
        pass
    print("calibration", round(time.time() - t0), flush=True)

    # E3 endpoint-level gating with an independent calibration portfolio ----------------------------------------
    alphas, delta = (0.03, 0.05, 0.10), 0.10
    acc = {a: {k: [] for k in ("fold_pooled", "fold_ep", "rep_any", "svc", "svc_rhr", "auto", "rhr", "ep_rhr",
                                "n_ep_cal")} for a in alphas}
    for s in seeds:
        d = reps[s]["df"]
        dc, _ = generate(5000 + s)                      # independent pilot portfolio for calibration
        Xc, yc = features(dc), dc.halluc.values
        epc = (dc.svc_idx.values * 1000 + dc.endpoint.values)
        X, y, grp = features(d), d.halluc.values, d.svc_idx.values
        ep = d.svc_idx.values * 1000 + d.endpoint.values
        queue = reps[s]["gbm"]["queue"]
        rows = {a: [] for a in alphas}
        for k, (tr, te) in enumerate(GroupKFold(n_splits=4).split(X, y, grp)):
            clf = make_model("gbm").fit(X[tr], y[tr])
            rc = clf.predict_proba(Xc)[:, 1]
            rt = clf.predict_proba(X[te])[:, 1]
            for a in alphas:
                lam = endpoint_test(yc, rc, epc, a, delta, np.random.default_rng(s * 100 + k))
                accm = (rt <= lam) & ~queue[te]
                yt, ept, svt = y[te], ep[te], grp[te]
                pooled = float(yt[accm].mean()) if accm.any() else 0.0
                # endpoint-weighted rate: mean over endpoints of the rate among their accepted assertions
                epr = [yt[accm & (ept == e)].mean() for e in np.unique(ept[accm])]
                ep_rate = float(np.mean(epr)) if epr else 0.0
                acc[a]["fold_pooled"].append(pooled > a); acc[a]["fold_ep"].append(ep_rate > a)
                acc[a]["auto"].append(float(accm.mean())); acc[a]["rhr"].append(pooled); acc[a]["ep_rhr"].append(ep_rate)
                acc[a]["n_ep_cal"].append(int(len(np.unique(epc))))
                rows[a].append(pooled > a or ep_rate > a)
                for sv in np.unique(svt[accm]):
                    m = accm & (svt == sv)
                    acc[a]["svc"].append(bool(yt[m].mean() > a)); acc[a]["svc_rhr"].append(float(yt[m].mean()))
        for a in alphas:
            acc[a]["rep_any"].append(any(rows[a]))
        print("gating seed", s, round(time.time() - t0), flush=True)
    R["endpoint_gating"] = {str(a): dict(
        auto_accept=float(np.mean(v["auto"])), rhr_auto=float(np.mean(v["rhr"])), ep_rhr=float(np.mean(v["ep_rhr"])),
        folds_pooled=f"{int(sum(v['fold_pooled']))}/{len(v['fold_pooled'])}",
        folds_ep=f"{int(sum(v['fold_ep']))}/{len(v['fold_ep'])}",
        replicates=f"{int(sum(v['rep_any']))}/{len(v['rep_any'])}",
        services=f"{int(sum(v['svc']))}/{len(v['svc'])}", service_rate=float(np.mean(v["svc"])),
        cal_endpoints=float(np.mean(v["n_ep_cal"])))
        for a, v in acc.items()}
    R["runtime_s"] = time.time() - t0
    json.dump(R, open(f"{outdir}/revision2.json", "w"), indent=1, default=float)
    return R


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
