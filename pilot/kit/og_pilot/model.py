"""OracleGuard models for the pilot: trained only on SynthAPI-Oracle v2 (no pilot labels).

Same features, thresholds and stable-failure rule as the article:
  risk model  : HistGradientBoosting on [1-G, 1-E, 4E(1-E), D, 1-M, 1-C, (1-E)GC(1-D)]
  triage model: logistic regression on [G, C, G*C] among stable failures (E <= 0.2 and D == 0)
  tau         : F1-optimal risk threshold on held-out synthetic replicates
  theta       : triage threshold keeping rho = 0.8 of held-out fault-revealing stable failures
Run `python -m og_pilot.model` to (re)train; it takes about a minute.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

HERE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(HERE, "models.pkl")


def features(df: pd.DataFrame) -> np.ndarray:
    M = df.M.astype(float).fillna(0.5)
    G, E, D, C = (df[c].astype(float) for c in "GEDC")
    return np.c_[1 - G, 1 - E, 4 * E * (1 - E), D, 1 - M, 1 - C, (1 - E) * G * C * (1 - D)]


def triage_features(df: pd.DataFrame) -> np.ndarray:
    return np.c_[df.G.astype(float), df.C.astype(float), df.G.astype(float) * df.C.astype(float)]


def stable_failure(df: pd.DataFrame) -> np.ndarray:
    return (df.E.astype(float).values <= 0.2) & (df.D.astype(float).values == 0)


def train(train_seeds=range(0, 8), cal_seeds=(8, 9), rho=0.8, log=print):
    from synthapi.simulator import generate
    log("training OracleGuard models on SynthAPI-Oracle v2 (synthetic only)...")
    tr = pd.concat([generate(s)[0] for s in train_seeds], ignore_index=True)
    ca = pd.concat([generate(s)[0] for s in cal_seeds], ignore_index=True)
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=0).fit(features(tr), tr.halluc)
    r = gbm.predict_proba(features(ca))[:, 1]
    best, tau = -1, 0.5
    for t in np.linspace(0.02, 0.98, 97):
        f = precision_recall_fscore_support(ca.halluc, (r >= t).astype(int), average="binary", zero_division=0)[2]
        if f > best:
            best, tau = f, float(t)
    sf_tr, sf_ca = stable_failure(tr), stable_failure(ca)
    tri = LogisticRegression(max_iter=2000).fit(triage_features(tr[sf_tr]), (tr.reveals[sf_tr] >= 0))
    rev = (ca.reveals.values >= 0) & sf_ca
    t_cal = tri.predict_proba(triage_features(ca[rev]))[:, 1]
    theta = float(np.quantile(t_cal, 1 - rho, method="lower"))
    meta = dict(tau=tau, theta=theta, rho=rho, train_seeds=list(train_seeds), cal_seeds=list(cal_seeds),
                synthetic_F1_at_tau=float(best))
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"gbm": gbm, "triage": tri, "meta": meta}, f)
    log(f"saved {MODEL_PATH}: tau={tau:.2f}, theta={theta:.3f}")
    return meta


def load():
    if not os.path.exists(MODEL_PATH):
        train()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    print(json.dumps(train(), indent=1))
