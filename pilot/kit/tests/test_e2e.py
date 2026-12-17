"""End-to-end self-test of the pilot kit with TEST FIXTURES (stand-in Petstore + fake model).
Run:  python -m pytest -q tests      (about 2 minutes, mostly training the synthetic models)"""
import json
import os
import sys

import pytest
import yaml
from openpyxl import load_workbook

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KIT)

from og_pilot import cli, model as ogm  # noqa: E402
from tests.standin_petstore import serve  # noqa: E402


def fill_labels(xlsx, truth):
    wb = load_workbook(xlsx)
    ws = wb["Label"]
    head = [c.value for c in ws[1]]
    ai, li = head.index("aid") + 1, head.index("label") + 1
    for r in range(2, ws.max_row + 1):
        aid = ws.cell(row=r, column=ai).value
        ws.cell(row=r, column=li, value=truth.get(aid, "UNSURE"))
    wb.save(xlsx)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pilot")
    srv = serve(18080)
    cfg = {"run_dir": str(d), "seed": 0, "fixture": True,
           "service": {"name": "STAND-IN (fixture)", "base_url": "http://127.0.0.1:18080/api/v3",
                       "openapi": os.path.join(KIT, "tests", "petstore_openapi.yaml")},
           "llm": {"provider": "fake", "model": "fake"}, "temperature": 0.7, "tests_per_operation": 3,
           "k_resamples": 5, "n_runs": 5, "faults": os.path.join(KIT, "faults.yaml"), "proxy_port": 18081}
    p = d / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    if not os.path.exists(ogm.MODEL_PATH):
        ogm.train(train_seeds=range(0, 3), cal_seeds=(3,))
    cli.main(["prepare", "--config", str(p)])
    tests = json.load(open(d / "tests.json"))
    truth = {f"{t['tid']}.{i}": a.get("_truth", "VALID") for t in tests for i, a in enumerate(t["assertions"])}
    fill_labels(d / "labels_rater1.xlsx", truth)
    fill_labels(d / "labels_rater2.xlsx", truth)
    cli.main(["analyze", "--config", str(p)])
    yield json.load(open(d / "results_pilot.json")), d
    srv.shutdown()


def test_outputs_exist(run):
    res, d = run
    for f in ("tests.json", "assertions.csv", "llm_log.jsonl", "labels_rater1.xlsx", "results_pilot.json",
              "faults_fired.json", "pilot_labelled_scored.csv"):
        assert (d / f).exists(), f


def test_fixture_is_flagged(run):
    res, _ = run
    assert res["provenance"]["fixture"] is True


def test_sane_results(run):
    res, d = run
    assert res["labels"]["n_labelled_used"] > 100
    fired = json.load(open(d / "faults_fired.json"))
    assert sum(fired.values()) > 0, "fault proxy never fired"
    m = res["methods"]
    assert m["B2 Execution filter"]["FDC"] == 0.0
    assert 0 <= m["OracleGuard (auto)"]["F1"] <= 1
    assert res["faults"]["n_reachable"] >= 1
    assert res["agreement"]["kappa_7class"] == pytest.approx(1.0)
