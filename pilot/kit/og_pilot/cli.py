"""OracleGuard pilot runner.

  python -m og_pilot.cli prepare  --config config.yaml   # train models, generate, execute, export label sheets
  python -m og_pilot.cli analyze  --config config.yaml   # after labelling: compute pilot results
Individual steps: train | generate | execute | label | analyze
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from og_pilot import model as ogm                     # noqa: E402
from og_pilot.execute import execute                  # noqa: E402
from og_pilot.faultproxy import FaultProxy, load_faults  # noqa: E402
from og_pilot.generate import generate                # noqa: E402
from og_pilot.label import export                     # noqa: E402
from og_pilot.llm import LLM                          # noqa: E402
from og_pilot.spec import load_spec                   # noqa: E402


def run_dir(cfg):
    d = cfg.get("run_dir", "run")
    os.makedirs(d, exist_ok=True)
    return d


def step_generate(cfg):
    d = run_dir(cfg)
    spec = load_spec(cfg["service"]["openapi"])
    json.dump(spec, open(os.path.join(d, "openapi.json"), "w"), indent=1)
    llm = LLM({**cfg["llm"], "seed": cfg.get("seed", 0)}, os.path.join(d, "llm_log.jsonl"))
    t0 = time.time()
    tests, stats = generate(spec, llm, n_tests=cfg.get("tests_per_operation", 4), k=cfg.get("k_resamples", 5),
                            temperature=cfg.get("temperature", 0.7), ops_filter=cfg.get("operations"))
    stats["seconds"] = round(time.time() - t0, 1)
    json.dump(tests, open(os.path.join(d, "tests.json"), "w"), indent=1)
    json.dump(stats, open(os.path.join(d, "gen_stats.json"), "w"), indent=1)
    print(f"generated {len(tests)} tests; stats: {stats}")


def step_execute(cfg):
    d = run_dir(cfg)
    spec = json.load(open(os.path.join(d, "openapi.json")))
    tests = json.load(open(os.path.join(d, "tests.json")))
    shutil.copy(cfg.get("faults", "faults.yaml"), os.path.join(d, "faults.yaml"))
    faults = load_faults(os.path.join(d, "faults.yaml"))
    port = int(cfg.get("proxy_port", 8081))
    proxy = FaultProxy(cfg["service"]["base_url"], faults)
    srv = proxy.serve(port)
    try:
        rows = execute(spec, tests, f"http://127.0.0.1:{port}", cfg["service"]["base_url"],
                       n_runs=cfg.get("n_runs", 5), seed=cfg.get("seed", 0))
    finally:
        srv.shutdown()
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(d, "assertions.csv"), index=False)
    json.dump(proxy.fired, open(os.path.join(d, "faults_fired.json"), "w"), indent=1)
    print(f"executed {len(tests)} tests -> {len(rows)} assertions; faults fired: {proxy.fired}")


def step_label(cfg):
    d = run_dir(cfg)
    n1, n2 = export(os.path.join(d, "assertions.csv"), os.path.join(d, "labels_rater1.xlsx"),
                    os.path.join(d, "labels_rater2.xlsx"), second_share=cfg.get("second_rater_share", 0.2))
    print(f"label sheets written: rater 1 ({n1} rows), rater 2 blind subset ({n2} rows)")


def step_analyze(cfg):
    from og_pilot.analyze import analyze
    d = run_dir(cfg)
    l2 = os.path.join(d, "labels_rater2.xlsx")
    out = analyze(d, cfg, os.path.join(d, "labels_rater1.xlsx"), l2 if cfg.get("use_second_rater", True) else None)
    m = out["methods"]
    print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in m.items()}, indent=1))
    print(f"wrote {os.path.join(d, 'results_pilot.json')}")


STEPS = {"train": lambda c: ogm.train(rho=c.get("rho", 0.8)), "generate": step_generate, "execute": step_execute,
         "label": step_label, "analyze": step_analyze}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(STEPS) + ["prepare"])
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    if a.step == "prepare":
        if not os.path.exists(ogm.MODEL_PATH):
            STEPS["train"](cfg)
        for s in ("generate", "execute", "label"):
            STEPS[s](cfg)
    else:
        STEPS[a.step](cfg)


if __name__ == "__main__":
    main()
