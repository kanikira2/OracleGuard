"""Generate tests for every operation with a real model, then resample assertions k times (signal C)."""
from __future__ import annotations

import json
import re

from . import dsl
from .spec import operation_excerpt, operations

SYSTEM = ("You are an experienced QA engineer who writes functional API tests. You answer with JSON only, "
          "using exactly the test format you are given.")

FORMAT = """TEST FORMAT (JSON). Each test is an object:
{
  "intent": "one sentence describing what the test checks",
  "setup": [  // optional HTTP calls that create the data the request needs
    {"method": "POST", "path": "/pet", "json": {...}, "save": {"petId": "$.id"}}
  ],
  "request": {"method": "GET", "path": "/pet/{{petId}}", "query": {}, "json": null},
  "expected_status": 200,
  "assertions": [ ... ]
}
Use {{uid}} (a fresh integer per run) or {{uid_str}} wherever a unique id or username is needed, and
{{var}} to reuse a value saved by a setup step. Paths are relative to the API base URL.

ASSERTION KINDS (target is a JSON path into the response body such as $.name, $.tags[0].name, $[0].id or $):
  {"kind": "status_eq", "value": 200}
  {"kind": "status_in", "value": [200, 201]}
  {"kind": "eq", "target": "$.name", "value": "doggie"}
  {"kind": "ne", "target": "$.status", "value": "sold"}
  {"kind": "notnull", "target": "$.id"}
  {"kind": "absent", "target": "$.password"}
  {"kind": "type_is", "target": "$.id", "value": "integer"}
  {"kind": "in", "target": "$.status", "value": ["available", "pending"]}
  {"kind": "range", "target": "$.quantity", "lo": 1, "hi": 10}
  {"kind": "length_eq", "target": "$.photoUrls", "value": 1}
  {"kind": "length_gte", "target": "$", "value": 1}
  {"kind": "contains", "target": "$.tags", "value": {"name": "friendly"}}
"""


def gen_prompt(spec, op, n_tests):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": (
                f"API: {spec.get('info', {}).get('title', 'REST API')}\n\nOPERATION UNDER TEST:\n"
                f"{operation_excerpt(spec, op)}\n\n{FORMAT}\n"
                f"Write {n_tests} independent functional tests for {op.key}. Cover the main success case and "
                f"meaningful error or edge cases. Each test should have between 2 and 6 assertions that check the "
                f"status code and the content of the response. Return a JSON array of tests and nothing else.")}]


def resample_prompt(spec, op, test):
    stripped = {k: test.get(k) for k in ("intent", "setup", "request", "expected_status")}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": (
                f"API: {spec.get('info', {}).get('title', 'REST API')}\n\nOPERATION UNDER TEST:\n"
                f"{operation_excerpt(spec, op)}\n\n{FORMAT}\n"
                f"Here is a test without its assertions:\n{json.dumps(stripped, indent=1)}\n\n"
                f"Write the assertions this test should make (between 2 and 6). Return a JSON array of "
                f"assertion objects and nothing else.")}]


def extract_json(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except ValueError:
                continue
    raise ValueError("no JSON found")


def generate(spec, llm, n_tests=4, k=5, temperature=0.7, ops_filter=None, log=print):
    stats = {"operations": 0, "tests_returned": 0, "tests_valid": 0, "assertions_returned": 0,
             "assertions_valid": 0, "parse_failures": 0}
    tests = []
    for op in operations(spec):
        if ops_filter and op.key not in ops_filter:
            continue
        stats["operations"] += 1
        meta = {"op": op, "spec": spec, "n_tests": n_tests}
        raw = None
        for attempt in range(2):
            try:
                raw = extract_json(llm.complete(gen_prompt(spec, op, n_tests), temperature, sample=attempt, meta=meta))
                break
            except ValueError:
                stats["parse_failures"] += 1
        if raw is None:
            continue
        raw = raw if isinstance(raw, list) else raw.get("tests", [raw]) if isinstance(raw, dict) else []
        for t in raw:
            stats["tests_returned"] += 1
            ok, _ = dsl.validate_test(t)
            if not ok:
                continue
            good = []
            for a in t["assertions"]:
                stats["assertions_returned"] += 1
                if dsl.validate_assertion(a)[0]:
                    good.append(a)
            if not good:
                continue
            stats["tests_valid"] += 1
            stats["assertions_valid"] += len(good)
            t["assertions"] = good
            t["operation"] = op.key
            t["tid"] = f"T{len(tests):03d}"
            # signal C: k resamples of the assertions for the same test intent
            keys = []
            for s in range(k):
                try:
                    out = extract_json(llm.complete(resample_prompt(spec, op, t), temperature, sample=s,
                                                    meta={**meta, "test": t, "resample": s}))
                    out = out if isinstance(out, list) else out.get("assertions", []) if isinstance(out, dict) else []
                    keys.append({dsl.normalise(a) for a in out if isinstance(a, dict) and dsl.validate_assertion(a)[0]})
                except ValueError:
                    stats["parse_failures"] += 1
                    keys.append(set())
            for a in t["assertions"]:
                a["_C"] = sum(dsl.normalise(a) in ks for ks in keys) / max(1, k)
            tests.append(t)
        log(f"  {op.key}: {len([t for t in tests if t['operation'] == op.key])} valid tests")
    return tests, stats
