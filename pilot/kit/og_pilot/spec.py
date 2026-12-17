"""OpenAPI 3 helpers: load a spec, list operations, resolve schemas, and compute the G signal.

G (specification grounding) = 1 - V/max(1, K): the share of applicable documented-spec checks that an
assertion satisfies. Only what the specification documents is checked; nothing is inferred.
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass

import yaml

METHODS = ("get", "post", "put", "patch", "delete")


def load_spec(src: str) -> dict:
    if src.startswith(("http://", "https://")):
        with urllib.request.urlopen(src, timeout=30) as r:
            text = r.read().decode()
    else:
        text = open(src, encoding="utf-8").read()
    return json.loads(text) if text.lstrip().startswith("{") else yaml.safe_load(text)


@dataclass
class Operation:
    method: str
    path: str
    op: dict

    @property
    def key(self) -> str:
        return f"{self.method.upper()} {self.path}"

    @property
    def statuses(self) -> list[str]:
        return [s for s in self.op.get("responses", {}) if s != "default"]


def operations(spec: dict) -> list[Operation]:
    out = []
    for path, item in spec.get("paths", {}).items():
        for m, op in item.items():
            if m in METHODS:
                out.append(Operation(m, path, op))
    return out


def resolve(spec: dict, node, depth=0):
    """Inline $ref references (bounded depth)."""
    if depth > 12:
        return node
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"].lstrip("#/").split("/")
            target = spec
            for part in ref:
                target = target[part]
            return resolve(spec, target, depth + 1)
        return {k: resolve(spec, v, depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve(spec, v, depth + 1) for v in node]
    return node


def response_schema(spec: dict, op: Operation, status) -> dict | None:
    resp = op.op.get("responses", {}).get(str(status))
    if resp is None:
        return None
    resp = resolve(spec, resp)
    content = resp.get("content") or {}
    for ctype in ("application/json", "*/*"):
        if ctype in content and "schema" in content[ctype]:
            return content[ctype]["schema"]
    for v in content.values():
        if "schema" in v:
            return v["schema"]
    return None


def operation_excerpt(spec: dict, op: Operation, max_chars=6000) -> str:
    """Compact, fully resolved description of one operation for prompting."""
    ex = {"operation": op.key, "summary": op.op.get("summary"), "description": op.op.get("description"),
          "parameters": resolve(spec, op.op.get("parameters", [])),
          "requestBody": resolve(spec, op.op.get("requestBody")),
          "responses": {s: resolve(spec, r) for s, r in op.op.get("responses", {}).items()}}
    s = json.dumps(ex, indent=1, default=str)
    return s[:max_chars]


# --------------------------------------------------------------------------------- JSON path
_TOKEN = re.compile(r"\.([A-Za-z_][A-Za-z0-9_\-]*)|\[(\d+|\*)\]")


def parse_path(path: str) -> list | None:
    """'$.tags[0].name' -> ['tags', 0, 'name']; '$' -> []. Returns None if malformed."""
    if not isinstance(path, str) or not path.startswith("$"):
        return None
    rest, out, pos = path[1:], [], 0
    while pos < len(rest):
        m = _TOKEN.match(rest, pos)
        if not m:
            return None
        out.append(m.group(1) if m.group(1) is not None else ("*" if m.group(2) == "*" else int(m.group(2))))
        pos = m.end()
    return out


MISSING = object()


def get_path(obj, path: str):
    toks = parse_path(path)
    if toks is None:
        return MISSING
    cur = obj
    for t in toks:
        if t == "*":
            return MISSING
        if isinstance(t, int):
            if not isinstance(cur, list) or t >= len(cur):
                return MISSING
            cur = cur[t]
        else:
            if not isinstance(cur, dict) or t not in cur:
                return MISSING
            cur = cur[t]
    return cur


def schema_at(schema: dict | None, path: str):
    """Walk a resolved schema along a JSON path; None if the path is not documented."""
    toks = parse_path(path)
    if schema is None or toks is None:
        return None
    cur = schema
    for t in toks:
        if cur is None:
            return None
        for comb in ("allOf", "oneOf", "anyOf"):
            if comb in cur and isinstance(cur[comb], list) and cur[comb]:
                merged = {"type": "object", "properties": {}}
                for s in cur[comb]:
                    merged["properties"].update(s.get("properties", {}))
                cur = merged if merged["properties"] else cur[comb][0]
        if isinstance(t, int) or t == "*":
            if cur.get("type") != "array":
                return None
            cur = cur.get("items")
        else:
            props = cur.get("properties")
            if props and t in props:
                cur = props[t]
            elif isinstance(cur.get("additionalProperties"), dict):
                cur = cur["additionalProperties"]
            else:
                return None
    return cur


_TYPES = {"integer": (int,), "number": (int, float), "string": (str,), "boolean": (bool,),
          "array": (list,), "object": (dict,)}


def _type_ok(x, sch) -> bool:
    t = sch.get("type")
    if t is None:
        return True
    if t in ("integer", "number") and isinstance(x, bool):
        return False
    return isinstance(x, _TYPES.get(t, (object,)))


def value_checks(x, sch: dict) -> tuple[int, int]:
    """(applicable checks K, violations V) for one expected value against a documented schema."""
    K = V = 0
    if sch is None or x is None:
        return 0, 0
    if "type" in sch:
        K += 1
        ok = _type_ok(x, sch)
        V += not ok
        if not ok:
            return K, V
    if "enum" in sch:
        K += 1
        V += x not in sch["enum"]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        for key, bad in (("minimum", lambda v, b: v < b), ("maximum", lambda v, b: v > b)):
            if key in sch:
                K += 1
                V += bad(x, sch[key])
        if "multipleOf" in sch:
            K += 1
            V += abs(round(x / sch["multipleOf"]) * sch["multipleOf"] - x) > 1e-9
    if isinstance(x, str):
        if sch.get("format") == "date-time":
            K += 1
            V += not re.match(r"^\d{4}-\d{2}-\d{2}T", x)
        if "pattern" in sch:
            K += 1
            V += re.search(sch["pattern"], x) is None
    return K, V


def grounding(spec: dict, op: Operation, a: dict, expected_status=None) -> float:
    """G for one assertion (see module docstring). `a` is a DSL assertion dict."""
    kind = a.get("kind")
    K = V = 0
    declared = [str(s) for s in op.statuses]
    if kind in ("status_eq", "status_in"):
        vals = a.get("value") if kind == "status_in" else [a.get("value")]
        vals = vals if isinstance(vals, list) else [vals]
        for v in vals:
            K += 1
            V += str(v) not in declared
        return 1.0 - V / max(1, K)
    # body assertions: documented under the status the test expects (fall back to any 2xx)
    statuses = [str(expected_status)] if expected_status is not None else [s for s in declared if s.startswith("2")]
    sch = None
    for s in statuses:
        sch = response_schema(spec, op, s)
        if sch is not None:
            break
    target = a.get("target", "$")
    K += 1                                           # path is documented
    node = schema_at(sch, target) if kind not in ("length_eq", "length_gte") or target else None
    if kind in ("length_eq", "length_gte"):
        node = schema_at(sch, target)
        if node is None or node.get("type") != "array":
            return 1.0 - 1 / K
        return 1.0
    if node is None:
        return 1.0 - 1 / K
    vals = []
    if kind in ("eq", "ne"):
        vals = [a.get("value")]
    elif kind == "in":
        vals = a.get("value") if isinstance(a.get("value"), list) else [a.get("value")]
    elif kind == "range":
        vals = [v for v in (a.get("lo"), a.get("hi")) if v is not None]
    elif kind == "type_is":
        K += 1
        want = {"int": "integer", "integer": "integer", "number": "number", "float": "number", "str": "string",
                "string": "string", "bool": "boolean", "boolean": "boolean", "list": "array", "array": "array",
                "dict": "object", "object": "object"}.get(str(a.get("value")).lower())
        V += node.get("type") is not None and want is not None and want != node.get("type") and not (
            want == "number" and node.get("type") == "integer")
    for x in vals:
        if isinstance(x, str) and "{{" in x:
            continue                                 # templated values are not checked statically
        k, v = value_checks(x, node)
        K += k
        V += v
    return 1.0 - V / max(1, K)
