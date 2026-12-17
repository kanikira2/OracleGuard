"""A small, safe JSON test language for LLM-generated REST API tests, plus its evaluator.

Model output is never executed as code. A test is data:

{
  "intent": "Fetch an existing pet by id",
  "operation": "GET /pet/{petId}",
  "setup": [{"method": "POST", "path": "/pet", "json": {...}, "save": {"petId": "$.id"}}],
  "request": {"method": "GET", "path": "/pet/{{petId}}", "query": {}, "json": null, "headers": {}},
  "expected_status": 200,
  "assertions": [{"kind": "status_eq", "value": 200},
                 {"kind": "eq", "target": "$.name", "value": "doggie"}]
}

{{uid}} expands to a fresh integer in every run, so tests can create unique resources.
"""
from __future__ import annotations

import copy
import json
import random
import re

from .spec import MISSING, get_path, parse_path

KINDS = {"status_eq", "status_in", "eq", "ne", "notnull", "absent", "type_is", "in", "range",
         "length_eq", "length_gte", "contains"}
STATUS_KINDS = {"status_eq", "status_in"}
_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


# --------------------------------------------------------------------------------- templating
def render(obj, env: dict):
    """Replace {{var}} in strings; a string that is exactly one placeholder keeps the variable's type."""
    if isinstance(obj, str):
        m = _VAR.fullmatch(obj.strip())
        if m and m.group(1) in env:
            return env[m.group(1)]
        return _VAR.sub(lambda mo: str(env.get(mo.group(1), mo.group(0))), obj)
    if isinstance(obj, list):
        return [render(x, env) for x in obj]
    if isinstance(obj, dict):
        return {k: render(v, env) for k, v in obj.items()}
    return obj


def canonical(x, env: dict):
    """Observed value with run-specific identifiers replaced, so they do not count as volatility."""
    s = json.dumps(x, sort_keys=True, default=str) if not isinstance(x, str) else x
    for k in ("uid",):
        if k in env:
            s = s.replace(str(env[k]), "{{" + k + "}}")
    return s


# --------------------------------------------------------------------------------- validation
def validate_test(t: dict) -> tuple[bool, str]:
    if not isinstance(t, dict):
        return False, "test is not an object"
    req = t.get("request")
    if not isinstance(req, dict) or not isinstance(req.get("method"), str) or not isinstance(req.get("path"), str):
        return False, "request.method and request.path are required"
    if not req["path"].startswith("/"):
        return False, "request.path must start with /"
    for s in t.get("setup", []) or []:
        if not isinstance(s, dict) or "method" not in s or "path" not in s:
            return False, "malformed setup step"
    a = t.get("assertions")
    if not isinstance(a, list) or not a:
        return False, "no assertions"
    return True, ""


def validate_assertion(a: dict) -> tuple[bool, str]:
    if not isinstance(a, dict) or a.get("kind") not in KINDS:
        return False, f"unknown kind {a.get('kind') if isinstance(a, dict) else a}"
    if a["kind"] not in STATUS_KINDS and parse_path(a.get("target", "")) is None:
        return False, "target must be a JSON path such as $.name or $[0].id"
    return True, ""


def normalise(a: dict) -> str:
    """Canonical string used to decide whether two assertions are equivalent (signal C)."""
    keep = {k: a.get(k) for k in ("kind", "target", "value", "lo", "hi") if a.get(k) is not None}
    if keep.get("kind") == "status_in" and isinstance(keep.get("value"), list):
        keep["value"] = sorted(map(str, keep["value"]))
    if isinstance(keep.get("value"), list) and keep.get("kind") == "in":
        keep["value"] = sorted(map(lambda v: json.dumps(v, sort_keys=True), keep["value"]))
    if isinstance(keep.get("value"), (int, float)) and not isinstance(keep.get("value"), bool):
        keep["value"] = float(keep["value"])
    return json.dumps(keep, sort_keys=True, default=str)


# --------------------------------------------------------------------------------- verdicts
_PYTYPES = {"int": int, "integer": int, "number": (int, float), "float": float, "str": str, "string": str,
            "bool": bool, "boolean": bool, "list": list, "array": list, "dict": dict, "object": dict}


def _eq(actual, expected) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected or actual == expected and type(actual) is type(expected)
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(actual - expected) <= 1e-9 * max(1.0, abs(expected))
    if isinstance(actual, (int, float)) and isinstance(expected, str):
        return str(actual) == expected
    return actual == expected


def verdict(a: dict, status: int, body) -> bool:
    k = a["kind"]
    if k == "status_eq":
        try:
            return status == int(a.get("value"))
        except (TypeError, ValueError):
            return False
    if k == "status_in":
        vals = a.get("value") if isinstance(a.get("value"), list) else [a.get("value")]
        try:
            return status in [int(v) for v in vals]
        except (TypeError, ValueError):
            return False
    x = get_path(body, a.get("target", "$"))
    if k == "absent":
        return x is MISSING
    if x is MISSING:
        return False
    if k == "notnull":
        return x is not None
    if k == "eq":
        return _eq(x, a.get("value"))
    if k == "ne":
        return not _eq(x, a.get("value"))
    if k == "type_is":
        t = _PYTYPES.get(str(a.get("value")).lower())
        if t is None:
            return False
        if isinstance(x, bool) and t in (int, float, (int, float)):
            return False
        return isinstance(x, t)
    if k == "in":
        vals = a.get("value") if isinstance(a.get("value"), list) else [a.get("value")]
        return any(_eq(x, v) for v in vals)
    if k == "range":
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            return False
        lo, hi = a.get("lo"), a.get("hi")
        return (lo is None or x >= lo) and (hi is None or x <= hi)
    if k in ("length_eq", "length_gte"):
        if not isinstance(x, (list, str, dict)):
            return False
        try:
            n = int(a.get("value"))
        except (TypeError, ValueError):
            return False
        return len(x) == n if k == "length_eq" else len(x) >= n
    if k == "contains":
        v = a.get("value")
        if isinstance(x, list):
            if isinstance(v, dict):
                return any(isinstance(it, dict) and all(_eq(it.get(kk, MISSING), vv) for kk, vv in v.items())
                           for it in x)
            return any(_eq(it, v) for it in x)
        if isinstance(x, str):
            return isinstance(v, str) and v in x
        if isinstance(x, dict):
            return v in x
        return False
    return False


def observed(a: dict, status: int, body, env: dict) -> str:
    if a["kind"] in STATUS_KINDS:
        return str(status)
    x = get_path(body, a.get("target", "$"))
    if x is MISSING:
        return "<absent>"
    if a["kind"] in ("length_eq", "length_gte") and isinstance(x, (list, str, dict)):
        return f"len={len(x)}"
    return canonical(x, env)


# --------------------------------------------------------------------------------- mutants
def _set(body, toks, value=MISSING):
    """Return a copy of body with the value at toks replaced (or deleted when value is MISSING)."""
    b = copy.deepcopy(body)
    cur = b
    for t in toks[:-1]:
        cur = cur[t]
    last = toks[-1]
    if value is MISSING:
        if isinstance(cur, dict):
            cur.pop(last, None)
        elif isinstance(cur, list) and isinstance(last, int) and last < len(cur):
            cur.pop(last)
    else:
        cur[last] = value
    return b


def mutants(a: dict, status: int, body) -> list[tuple[int, object]]:
    """Field-local mutants of a passing response for assertion a (status or the asserted target)."""
    if a["kind"] in STATUS_KINDS:
        alts = [200, 201, 204, 400, 404, 500]
        return [(s, body) for s in alts if s != status][:4]
    toks = parse_path(a.get("target", "$"))
    if toks is None:
        return []
    if a["kind"] == "absent":
        if not toks or not isinstance(body, dict) or len(toks) != 1:
            return []
        return [(status, _set(body, toks, "x")), (status, _set(body, toks, 0))]
    if not toks:                                  # the whole body
        x = body
        out = [(status, None)]
        if isinstance(x, list):
            out += [(status, x[:-1]), (status, []), (status, x + x[-1:] if x else [0])]
        elif isinstance(x, dict):
            out += [(status, {})]
        return out
    x = get_path(body, a["target"])
    if x is MISSING:
        return []
    out = [(status, _set(body, toks)), (status, _set(body, toks, None))]
    if isinstance(x, bool):
        out.append((status, _set(body, toks, not x)))
    elif isinstance(x, int):
        out += [(status, _set(body, toks, v)) for v in (x + 1, x * 10 + 7, -x - 1, str(x))]
    elif isinstance(x, float):
        out += [(status, _set(body, toks, v)) for v in (round(x + 0.01, 6), x * 2 + 1, -x - 1.0, str(x))]
    elif isinstance(x, str):
        out += [(status, _set(body, toks, v)) for v in (x + "_m", "", x.upper() if x != x.upper() else x.lower(), 0)]
    elif isinstance(x, list):
        out += [(status, _set(body, toks, v)) for v in (x[:-1], [], x + x[-1:] if x else [0])]
    elif isinstance(x, dict):
        out += [(status, _set(body, toks, {}))]
    return out


def describe(a: dict) -> str:
    """Human-readable assertion for the labelling sheet."""
    k = a["kind"]
    t = a.get("target", "")
    v = json.dumps(a.get("value"), default=str)
    return {
        "status_eq": f"status == {v}", "status_in": f"status in {v}", "eq": f"{t} == {v}", "ne": f"{t} != {v}",
        "notnull": f"{t} is present and not null", "absent": f"{t} is absent", "type_is": f"{t} is of type {v}",
        "in": f"{t} in {v}", "range": f"{a.get('lo')} <= {t} <= {a.get('hi')}", "length_eq": f"len({t}) == {v}",
        "length_gte": f"len({t}) >= {v}", "contains": f"{t} contains {v}",
    }.get(k, json.dumps(a))


def new_env(rng: random.Random) -> dict:
    uid = rng.randint(10_000_000, 99_999_999)
    return {"uid": uid, "uid_str": f"u{uid}"}
