"""Execute generated tests and compute the OracleGuard signals for every assertion.

For each test:
  * n runs against the *build* URL (the service behind the fault-injection proxy) give E (pass rate),
    D (volatility of the observed target value) and the passing response used for M (mutation strength);
  * one run against the *clean* URL (the unmodified service) tells whether an assertion that fails on the
    build would have passed without the injected faults (needed to identify fault-revealing assertions);
  * G is computed statically from the OpenAPI document; C comes from generation (resample agreement).
Only HTTP requests to the configured base URLs are ever made; paths from the model are always relative.
"""
from __future__ import annotations

import json
import math
import random
import time

import requests

from . import dsl
from .spec import MISSING, Operation, get_path, grounding, operations

ALLOWED = {"GET", "POST", "PUT", "PATCH", "DELETE"}


def _send(session, base, step, env, timeout=10):
    method = str(step.get("method", "GET")).upper()
    if method not in ALLOWED:
        raise ValueError(f"method {method} not allowed")
    path = dsl.render(step["path"], env)
    if not str(path).startswith("/"):
        raise ValueError("relative paths only")
    query = dsl.render(step.get("query") or {}, env)
    body = dsl.render(step.get("json"), env)
    headers = {"Accept": "application/json", **{str(k): str(v) for k, v in (dsl.render(step.get("headers") or {}, env)).items()}}
    r = session.request(method, base.rstrip("/") + path, params=query or None,
                        json=body if body is not None else None, headers=headers, timeout=timeout)
    try:
        payload = r.json()
    except ValueError:
        payload = r.text
    return r.status_code, payload


def run_once(base, test, env):
    """Run setup steps then the request. Returns (status, body, setup_ok)."""
    s = requests.Session()
    setup_ok = True
    for step in test.get("setup") or []:
        try:
            st, body = _send(s, base, step, env)
        except (requests.RequestException, ValueError):
            setup_ok = False
            continue
        if not 200 <= st < 300:
            setup_ok = False
        for var, path in (step.get("save") or {}).items():
            v = get_path(body, path)
            if v is not MISSING:
                env[var] = v
    try:
        st, body = _send(s, base, test["request"], env)
    except (requests.RequestException, ValueError) as e:
        return -1, {"error": str(e)}, setup_ok
    return st, body, setup_ok


def find_operation(spec, test) -> Operation | None:
    ops = operations(spec)
    key = str(test.get("operation", "")).strip()
    for op in ops:
        if op.key == key:
            return op
    m = str(test["request"].get("method", "")).upper()
    p = str(test["request"].get("path", ""))
    for op in ops:
        if op.method.upper() == m:
            pat = "^" + "/".join("[^/]+" if seg.startswith("{") else seg for seg in op.path.split("/")) + "$"
            import re
            if re.match(pat, p.split("?")[0].replace("{{", "").replace("}}", "")):
                return op
    return None


def execute(spec: dict, tests: list[dict], build_url: str, clean_url: str, n_runs=5, seed=0, log=print):
    rng = random.Random(seed)
    rows = []
    for ti, t in enumerate(tests):
        op = find_operation(spec, t)
        runs = []
        for r in range(n_runs):
            env = dsl.new_env(rng)
            st, body, ok = run_once(build_url, t, env)
            runs.append((st, body, ok, env))
        env_c = dsl.new_env(rng)
        st_c, body_c, ok_c = run_once(clean_url, t, env_c)
        for ai, a in enumerate(t["assertions"]):
            a_r = [dsl.render(a, e) for (_, _, _, e) in runs]
            passes = [dsl.verdict(ar, st, body) for ar, (st, body, _, _) in zip(a_r, runs)]
            obs = [dsl.observed(ar, st, body, e) for ar, (st, body, _, e) in zip(a_r, runs)]
            E = sum(passes) / n_runs
            D = sum(o != obs[0] for o in obs[1:]) / max(1, n_runs - 1)
            M = float("nan")
            n_mut = 0
            for ar, (st, body, _, _), p in zip(a_r, runs, passes):
                if p:
                    muts = dsl.mutants(ar, st, body)
                    n_mut = len(muts)
                    M = sum(not dsl.verdict(ar, ms, mb) for ms, mb in muts) / n_mut if muts else 0.0
                    break
            a_c = dsl.render(a, env_c)
            G = grounding(spec, op, a, t.get("expected_status")) if op is not None else 0.0
            rows.append(dict(
                aid=f"{t['tid']}.{ai}", tid=t["tid"], operation=op.key if op else str(t.get("operation")),
                intent=t.get("intent", ""), assertion=json.dumps(a, default=str), description=dsl.describe(a),
                kind=a["kind"], target=a.get("target", "<status>"), G=G, E=E, D=D, M=M, C=a.get("_C", float("nan")),
                n_mutants=n_mut, pass_clean=int(dsl.verdict(a_c, st_c, body_c)), fails_build=int(E < 1),
                setup_ok=int(all(ok for (_, _, ok, _) in runs)), status_build=runs[0][0], status_clean=st_c,
                observed_build=obs[0][:300], body_clean=json.dumps(body_c, default=str)[:600],
                request=json.dumps(t["request"], default=str)[:400],
                setup=json.dumps(t.get("setup") or [], default=str)[:600],
                expected_status=t.get("expected_status")))
        if (ti + 1) % 10 == 0:
            log(f"  executed {ti + 1}/{len(tests)} tests")
    return rows
