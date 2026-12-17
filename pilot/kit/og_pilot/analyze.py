"""Analyse a labelled pilot: sim-to-real evaluation of OracleGuard on a real model and a real service.

The OracleGuard models and thresholds come from SynthAPI-Oracle v2 only; pilot labels are used solely for
evaluation (plus one clearly separated leave-one-operation-out retraining for comparison).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score,
                             precision_recall_fscore_support, roc_auc_score)

from . import model as ogm
from .label import read_labels

CLASSES = ["H1", "H2", "H3", "H4", "H5", "H6"]


def map_fault(row, faults):
    cands = [f for f in faults if f["operation"] == row["operation"]]
    if not cands:
        return None
    if row["kind"] in ("status_eq", "status_in"):
        st = [f for f in cands if f["kind"] == "status"]
        return st[0]["id"] if st else None
    tgt = str(row["target"])
    for f in cands:
        fld = f.get("field", "")
        if f["kind"] != "status" and (tgt == fld or tgt.startswith(fld + ".") or tgt.startswith(fld + "[") or fld == "$"):
            return f["id"]
    return None


def suite(df, reject, faults_reach):
    y = df.y.values
    p, r, f, _ = precision_recall_fscore_support(y, reject.astype(int), average="binary", zero_division=0)
    acc = ~reject
    det = set(df.fault[acc & df.reveals.values].dropna())
    return dict(P=float(p), R=float(r), F1=float(f), RHR=float(y[acc].mean()) if acc.any() else 0.0,
                FDC=len(det) / max(1, len(faults_reach)), VR=float((acc & (y == 0)).sum() / max(1, (y == 0).sum())))


def human(df, mask, risk, rng, a0=0.97, kappa=0.12, perfect=False, base=None):
    rej = np.zeros(len(df), bool) if base is None else base.copy()
    idx = np.where(mask)[0]
    truth = df.y.values[idx].astype(bool)
    if perfect:
        rej[idx] = truth
        return rej
    acc = a0 - kappa * (1 - np.abs(2 * risk[idx] - 1))
    rej[idx] = np.where(rng.random(len(idx)) < acc, truth, ~truth)
    return rej


def evaluate(df, M, faults_reach, rng, sims=200):
    meta = M["meta"]
    X = ogm.features(df)
    risk = M["gbm"].predict_proba(X)[:, 1]
    sf = ogm.stable_failure(df)
    tsc = np.full(len(df), -1.0)
    if sf.any():
        tsc[sf] = M["triage"].predict_proba(ogm.triage_features(df[sf]))[:, 1]
    queue = sf & (tsc >= meta["theta"])
    Mv = df.M.astype(float)
    rules = {
        "B1 Spec validation": df.G.values < 1.0,
        "B2 Execution filter": df.E.values < 1.0,
        "B3 Self-consistency": df.C.values < 0.6,
        "B4 Spec + execution": (df.G.values < 1.0) | (df.E.values < 1.0),
        "B5 Execution + mutation": (df.E.values < 1.0) | (Mv.fillna(0).values < 0.5),
        "OracleGuard (auto)": risk >= meta["tau"],
    }
    res = {k: suite(df, v, faults_reach) for k, v in rules.items()}
    # human-in-the-loop policies, averaged over simulated reviewer errors; plus a perfect-reviewer variant
    pol = {"OracleGuard + triage queue": (queue, rules["OracleGuard (auto)"] & ~queue),
           "B6 Review all failures": (df.E.values < 1.0, rules["B5 Execution + mutation"] & ~(df.E.values < 1.0))}
    for name, (mask, base) in pol.items():
        runs = [suite(df, human(df, mask, risk, rng, base=base), faults_reach) for _ in range(sims)]
        res[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        res[name]["Load"] = float(mask.mean())
        res[name + " (perfect reviewer)"] = {**suite(df, human(df, mask, risk, rng, perfect=True, base=base), faults_reach),
                                             "Load": float(mask.mean())}
    y = df.y.values
    scores = {"OracleGuard (auto)": risk, "B1 Spec validation": 1 - df.G.values,
              "B2 Execution filter": 1 - df.E.values, "B3 Self-consistency": 1 - df.C.values}
    if 0 < y.sum() < len(y):
        for k, s in scores.items():
            res[k]["AUROC"] = float(roc_auc_score(y, s))
            res[k]["AUPRC"] = float(average_precision_score(y, s))
        res["OracleGuard (auto)"]["Brier"] = float(brier_score_loss(y, risk))
    res["OracleGuard (auto)"]["mean_risk"] = float(risk.mean())
    return res, risk, queue


def cluster_bootstrap(df, M, faults_reach, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ops = df.operation.unique()
    stats = {"OG_F1": [], "B5_F1": [], "diff_F1": [], "OG_RHR": [], "B5_RHR": [], "OG_AUROC": []}
    for _ in range(B):
        pick = rng.choice(ops, size=len(ops), replace=True)
        d = pd.concat([df[df.operation == o] for o in pick], ignore_index=True)
        if d.y.nunique() < 2:
            continue
        risk = M["gbm"].predict_proba(ogm.features(d))[:, 1]
        og = suite(d, risk >= M["meta"]["tau"], faults_reach)
        b5 = suite(d, (d.E.values < 1.0) | (d.M.astype(float).fillna(0).values < 0.5), faults_reach)
        stats["OG_F1"].append(og["F1"]); stats["B5_F1"].append(b5["F1"]); stats["diff_F1"].append(og["F1"] - b5["F1"])
        stats["OG_RHR"].append(og["RHR"]); stats["B5_RHR"].append(b5["RHR"])
        stats["OG_AUROC"].append(roc_auc_score(d.y, risk))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items() if v}


def pilot_retrained(df):
    """Leave-one-operation-out logistic regression trained on pilot labels (comparison only)."""
    X, y = ogm.features(df), df.y.values
    pred = np.full(len(df), np.nan)
    for op in df.operation.unique():
        te = df.operation.values == op
        if len(np.unique(y[~te])) < 2:
            continue
        pred[te] = LogisticRegression(max_iter=3000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    m = ~np.isnan(pred)
    if m.sum() == 0 or len(np.unique(y[m])) < 2:
        return None
    return dict(AUROC=float(roc_auc_score(y[m], pred[m])), n=int(m.sum()))


def analyze(run_dir: str, cfg: dict, labels_path: str, labels2_path: str | None = None, out_dir=None):
    out_dir = out_dir or run_dir
    A = pd.read_csv(os.path.join(run_dir, "assertions.csv"))
    L = read_labels(labels_path)
    df = A.merge(L, on="aid", how="left")
    n_total = len(df)
    n_unlab = int((df.label.isna() | (df.label == "")).sum())
    n_unsure = int((df.label == "UNSURE").sum())
    df = df[df.label.isin(["VALID"] + CLASSES)].reset_index(drop=True)
    df["y"] = (df.label != "VALID").astype(int)
    faults = yaml.safe_load(open(os.path.join(run_dir, "faults.yaml")))["faults"]
    df["fault"] = [map_fault(r, faults) if (r.label == "VALID" and r.pass_clean == 1 and r.fails_build == 1) else None
                   for _, r in df.iterrows()]
    df["reveals"] = df.fault.notna()
    reach = sorted(set(df.fault.dropna()))
    svc_defects = df[(df.label == "VALID") & (df.pass_clean == 0) &
                     (df.service_defect.astype(str).str.lower().str.strip() == "yes")]
    M = ogm.load()
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    res, risk, queue = evaluate(df, M, reach, rng)
    sf = ogm.stable_failure(df)
    out = {
        "provenance": {
            "fixture": bool(cfg.get("fixture", False) or cfg["llm"]["provider"] == "fake"),
            "llm_provider": cfg["llm"]["provider"], "llm_model": cfg["llm"]["model"],
            "llm_model_note": cfg["llm"].get("note", ""), "temperature": cfg.get("temperature", 0.7),
            "service": cfg["service"].get("name", ""), "service_version": cfg["service"].get("version", ""),
            "n_runs": cfg.get("n_runs", 5), "k_resamples": cfg.get("k_resamples", 5),
            "tests_per_operation": cfg.get("tests_per_operation", 4), "date": cfg.get("date", ""),
            "synthetic_model_meta": M["meta"],
        },
        "generation": json.load(open(os.path.join(run_dir, "gen_stats.json"))),
        "labels": {"n_assertions": n_total, "n_labelled_used": len(df), "n_unlabelled": n_unlab, "n_unsure": n_unsure,
                   "class_counts": df.label.value_counts().to_dict(),
                   "halluc_rate": float(df.y.mean()) if len(df) else None},
        "faults": {"seeded": len(faults), "reachable": reach, "n_reachable": len(reach),
                   "revealing_assertions": int(df.reveals.sum()),
                   "service_defects_found": int(len(svc_defects)),
                   "service_defect_examples": svc_defects[["aid", "operation", "description"]].head(10).to_dict("records")},
        "signals_by_class": df.assign(lab=np.where(df.reveals, "REVEALING", df.label)).groupby("lab")[
            ["G", "E", "D", "M", "C"]].mean().round(3).to_dict(),
        "stable_failures": {"share": float(sf.mean()),
                            "composition": df[sf].assign(lab=np.where(df[sf].reveals, "REVEALING", df[sf].label)).lab.value_counts().to_dict()},
        "methods": res,
        "class_recall": {c: {"OracleGuard (auto)": float((risk >= M["meta"]["tau"])[df.label.values == c].mean())
                             if (df.label == c).any() else None,
                             "B5 Execution + mutation": float((((df.E.values < 1.0) | (df.M.astype(float).fillna(0).values < 0.5)))[df.label.values == c].mean())
                             if (df.label == c).any() else None} for c in CLASSES},
        "bootstrap_ci_by_operation": cluster_bootstrap(df, M, reach) if df.y.nunique() == 2 else {},
        "pilot_retrained_lr": pilot_retrained(df) if df.y.nunique() == 2 else None,
        "queue": {"load": float(queue.mean()), "revealing_queued": float(queue[df.reveals.values].mean()) if df.reveals.any() else None},
    }
    if labels2_path and os.path.exists(labels2_path):
        L2 = read_labels(labels2_path).rename(columns={"label": "label2"})
        j = df.merge(L2[["aid", "label2"]], on="aid")
        j = j[j.label2.isin(["VALID"] + CLASSES)]
        if len(j) >= 10:
            out["agreement"] = {"n": int(len(j)),
                                "kappa_binary": float(cohen_kappa_score(j.label == "VALID", j.label2 == "VALID")),
                                "kappa_7class": float(cohen_kappa_score(j.label, j.label2)),
                                "raw_agreement_7class": float((j.label == j.label2).mean())}
    df.assign(risk=risk, triage_queue=queue.astype(int)).to_csv(os.path.join(out_dir, "pilot_labelled_scored.csv"), index=False)
    with open(os.path.join(out_dir, "results_pilot.json"), "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out
