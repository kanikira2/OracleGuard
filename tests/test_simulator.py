"""Smoke and invariant tests for SynthAPI-Oracle v2 and the OracleGuard pipeline (run: pytest -q)."""
import numpy as np
import pytest

from synthapi.simulator import Assertion, Config, generate, verdict
from synthapi.experiments import (cross_fit, oracleguard, run_replicate, sgr_accept, stable_failure,
                                  suite_metrics)


@pytest.fixture(scope="module")
def data():
    return generate(0)


def test_size_and_determinism(data):
    df, ft = data
    assert len(df) == 11880
    df2, _ = generate(0)
    assert df.equals(df2), "same seed must give an identical benchmark"


def test_signals_in_range(data):
    df, _ = data
    for c in "GEDC":
        assert df[c].between(0, 1).all()
    assert df.M.dropna().between(0, 1).all()
    # mutation strength is undefined exactly when the assertion never passes on the build
    assert (df.M.isna() == (df.E == 0)).all()


def test_ground_truth_consistency(data):
    df, _ = data
    rev = df[df.reveals >= 0]
    assert (rev.halluc == 0).all(), "only valid assertions can reveal faults"
    assert (rev.E < 1).all(), "a fault-revealing assertion must fail on the build"
    assert (df[df.type == "H1"].G == 0).all(), "fabricated paths are never grounded"


def test_verdict_semantics():
    a = Assertion("eq", "x", 10.00)
    assert verdict(a, 200, {"x": 10.004})          # approx comparison, like pytest.approx
    assert not verdict(a, 200, {"x": 10.02})
    assert not verdict(a, 200, {})
    assert verdict(Assertion("status_range", None, lo=200, hi=299), 201, {})


def test_risk_control_is_conservative():
    rng = np.random.default_rng(1)
    r = rng.random(50000)
    y = (rng.random(50000) < r).astype(int)      # perfectly calibrated scores
    lam = sgr_accept(y, r, alpha=0.05, delta=0.1)
    acc = r <= lam
    assert acc.sum() > 0, "a well-separated calibration set should certify a non-empty acceptance region"
    assert y[acc].mean() <= 0.05


def test_pipeline_quick():
    out = run_replicate(3, Config(), full=False)
    m = out["methods"]
    assert m["OracleGuard (auto)"]["F1"] > m["B2 Execution filter"]["F1"]
    assert m["B2 Execution filter"]["FDC"] == 0.0
    assert m["OracleGuard + triage queue"]["FDC"] > 0.5
