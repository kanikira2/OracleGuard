"""Fault-injection reverse proxy.

Sits between the tests and the unmodified service and applies seeded faults to responses, so the
"deployed build" has known defects without changing the service's code or data. Faults are declared in
faults.yaml. Run:  python -m og_pilot.faultproxy --upstream http://localhost:8080/api/v3 --port 8081
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import requests
import yaml

from .spec import MISSING, get_path, parse_path


def template_regex(path_template: str) -> re.Pattern:
    parts = []
    for seg in path_template.strip("/").split("/"):
        parts.append(r"(?P<%s>[^/]+)" % re.sub(r"\W", "_", seg[1:-1]) if seg.startswith("{") else re.escape(seg))
    return re.compile("^/" + "/".join(parts) + "/?$")


def _apply(body, status, f):
    kind = f["kind"]
    if kind == "status":
        return body, int(f.get("to", 201 if status == 200 else status))
    toks = parse_path(f.get("field", "$"))
    if toks is None:
        return body, status
    x = get_path(body, f.get("field", "$"))
    if x is MISSING:
        return body, status
    def put(v):
        nonlocal body
        if not toks:
            body = v
            return
        cur = body
        for t in toks[:-1]:
            cur = cur[t]
        if v is MISSING:
            cur.pop(toks[-1], None) if isinstance(cur, dict) else None
        else:
            cur[toks[-1]] = v
    if kind == "delete_field":
        put(MISSING)
    elif kind == "enum_swap" and isinstance(x, str):
        put(f.get("map", {}).get(x, x))
    elif kind == "off_by_one" and isinstance(x, int) and not isinstance(x, bool):
        put(x + int(f.get("delta", 1)))
    elif kind == "bool_flip" and isinstance(x, bool):
        put(not x)
    elif kind == "string_case" and isinstance(x, str):
        put(x.upper())
    elif kind == "drop_last" and isinstance(x, list) and len(x) > 1:
        put(x[:-1])
    return body, status


def _triggered(f, groups, body) -> bool:
    when = f.get("when", "always")
    if when == "always":
        return True
    if when == "even_id":
        cand = list(groups.values()) + ([body.get("id")] if isinstance(body, dict) else [])
        for c in cand:
            try:
                return int(str(c)) % 2 == 0
            except (TypeError, ValueError):
                continue
        return False
    return False


class FaultProxy:
    def __init__(self, upstream: str, faults: list[dict]):
        self.upstream = upstream.rstrip("/")
        self.faults = [dict(f, _re=template_regex(f["operation"].split(" ", 1)[1]),
                            _method=f["operation"].split(" ", 1)[0].upper()) for f in faults]
        self.fired = {f["id"]: 0 for f in faults}
        self.lock = threading.Lock()

    def handler(self):
        proxy = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _do(self):
                n = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(n) if n else None
                url = urlsplit(self.path)
                hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
                try:
                    r = requests.request(self.command, proxy.upstream + self.path, data=data, headers=hdrs, timeout=30)
                except requests.RequestException as e:
                    self.send_response(502); self.end_headers(); self.wfile.write(str(e).encode()); return
                status, raw = r.status_code, r.content
                ctype = r.headers.get("Content-Type", "")
                try:
                    body = r.json()
                except ValueError:
                    body = None
                changed = False
                for f in proxy.faults:
                    m = f["_re"].match(url.path)
                    if f["_method"] != self.command or not m:
                        continue
                    if body is None and f["kind"] != "status":
                        continue
                    if _triggered(f, m.groupdict(), body if body is not None else {}):
                        body, status = _apply(body, status, f)
                        changed = True
                        with proxy.lock:
                            proxy.fired[f["id"]] += 1
                if changed and body is not None:
                    raw = json.dumps(body).encode()
                    ctype = "application/json"
                self.send_response(status)
                self.send_header("Content-Type", ctype or "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _do

        return H

    def serve(self, port: int):
        srv = ThreadingHTTPServer(("127.0.0.1", port), self.handler())
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv


def load_faults(path: str) -> list[dict]:
    return yaml.safe_load(open(path, encoding="utf-8"))["faults"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--faults", default="faults.yaml")
    a = ap.parse_args()
    srv = FaultProxy(a.upstream, load_faults(a.faults)).serve(a.port)
    print(f"fault proxy on http://127.0.0.1:{a.port} -> {a.upstream}")
    threading.Event().wait()
