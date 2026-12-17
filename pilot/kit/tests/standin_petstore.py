"""TEST FIXTURE ONLY: a small in-memory stand-in for the Swagger Petstore v3 API, used to exercise the
pilot kit where the real service cannot be run. Never use it to produce results for the paper; the real
pilot runs against the official swaggerapi/petstore3 service."""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

STATUSES = ("available", "pending", "sold")


class Store:
    def __init__(self):
        self.pets, self.orders, self.users = {}, {}, {}
        self.lock = threading.Lock()


def make_handler(store: Store, prefix="/api/v3"):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj=None, text=None):
            raw = json.dumps(obj).encode() if obj is not None else (text or "").encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json" if obj is not None else "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return None
            try:
                return json.loads(self.rfile.read(n))
            except ValueError:
                return "__invalid__"

        def handle_any(self):
            u = urlsplit(self.path)
            if not u.path.startswith(prefix):
                return self._send(404, {"code": 404, "message": "not found"})
            p, q, m = u.path[len(prefix):], {k: v for k, v in parse_qs(u.query).items()}, self.command
            b = self._body() if m in ("POST", "PUT") else None
            S = store
            with S.lock:
                if p == "/openapi.json":
                    return self._send(404, {"message": "use file"})
                if p == "/pet" and m in ("POST", "PUT"):
                    if not isinstance(b, dict) or "name" not in b or "photoUrls" not in b:
                        return self._send(400 if b == "__invalid__" else 422, {"code": 422, "message": "invalid pet"})
                    if b.get("status") is not None and b["status"] not in STATUSES:
                        return self._send(400, {"code": 400, "message": "invalid status"})
                    pid = b.get("id")
                    if m == "PUT" and pid not in S.pets:
                        return self._send(404, {"code": 404, "message": "Pet not found"})
                    if pid is None:
                        pid = max(S.pets, default=1000) + 1
                    pet = {"id": pid, "name": b["name"], "category": b.get("category"), "photoUrls": b["photoUrls"],
                           "tags": b.get("tags", []), "status": b.get("status")}
                    pet = {k: v for k, v in pet.items() if v is not None}
                    S.pets[pid] = pet
                    return self._send(200, pet)
                if p == "/pet/findByStatus" and m == "GET":
                    st = (q.get("status") or ["available"])[0]
                    if st not in STATUSES:
                        return self._send(400, {"code": 400, "message": "Invalid status value"})
                    return self._send(200, [x for x in S.pets.values() if x.get("status") == st])
                if p == "/pet/findByTags" and m == "GET":
                    tags = set(q.get("tags") or [])
                    return self._send(200, [x for x in S.pets.values() if tags & {t.get("name") for t in x.get("tags", [])}])
                mm = re.fullmatch(r"/pet/([^/]+)(/uploadImage)?", p)
                if mm:
                    try:
                        pid = int(mm.group(1))
                    except ValueError:
                        return self._send(400, {"code": 400, "message": "Invalid ID supplied"})
                    if mm.group(2):
                        if pid not in S.pets:
                            return self._send(404, {"code": 404, "message": "Pet not found"})
                        return self._send(200, {"code": 200, "type": "unknown", "message": "uploaded"})
                    if m == "GET":
                        return self._send(200, S.pets[pid]) if pid in S.pets else self._send(404, {"code": 404, "message": "Pet not found"})
                    if m == "POST":
                        if pid not in S.pets:
                            return self._send(400, {"code": 400, "message": "Invalid input"})
                        if "name" in q:
                            S.pets[pid]["name"] = q["name"][0]
                        if "status" in q:
                            S.pets[pid]["status"] = q["status"][0]
                        return self._send(200, S.pets[pid])
                    if m == "DELETE":
                        S.pets.pop(pid, None)
                        return self._send(200, text="Pet deleted")
                if p == "/store/inventory" and m == "GET":
                    inv = {}
                    for x in S.pets.values():
                        inv[x.get("status", "unknown")] = inv.get(x.get("status", "unknown"), 0) + 1
                    return self._send(200, inv)
                if p == "/store/order" and m == "POST":
                    if not isinstance(b, dict):
                        return self._send(400, {"code": 400, "message": "Invalid input"})
                    oid = b.get("id") or max(S.orders, default=0) + 1
                    o = {"id": oid, "petId": b.get("petId"), "quantity": b.get("quantity", 1), "shipDate": b.get("shipDate"),
                         "status": b.get("status", "placed"), "complete": b.get("complete", False)}
                    S.orders[oid] = {k: v for k, v in o.items() if v is not None}
                    return self._send(200, S.orders[oid])
                mm = re.fullmatch(r"/store/order/([^/]+)", p)
                if mm:
                    try:
                        oid = int(mm.group(1))
                    except ValueError:
                        return self._send(400, {"code": 400, "message": "Invalid ID supplied"})
                    if oid not in S.orders:
                        return self._send(404, {"code": 404, "message": "Order not found"})
                    if m == "GET":
                        return self._send(200, S.orders[oid])
                    S.orders.pop(oid)
                    return self._send(200, text="Order deleted")
                if p in ("/user", "/user/createWithList") and m == "POST":
                    us = b if isinstance(b, list) else [b]
                    for u_ in us:
                        if isinstance(u_, dict) and u_.get("username"):
                            S.users[u_["username"]] = u_
                    return self._send(200, us[-1] if us else {})
                if p == "/user/login" and m == "GET":
                    return self._send(200, text="Logged in user session: 1234567890")
                if p == "/user/logout" and m == "GET":
                    return self._send(200, text="User logged out")
                mm = re.fullmatch(r"/user/([^/]+)", p)
                if mm:
                    un = mm.group(1)
                    if un not in S.users:
                        return self._send(404, {"code": 404, "message": "User not found"})
                    if m == "GET":
                        return self._send(200, S.users[un])
                    if m == "PUT":
                        if isinstance(b, dict):
                            S.users[un] = {**S.users[un], **b}
                        return self._send(200, S.users[un])
                    if m == "DELETE":
                        S.users.pop(un)
                        return self._send(200, text="User deleted")
            return self._send(404, {"code": 404, "message": "not found"})

        do_GET = do_POST = do_PUT = do_DELETE = handle_any

    return H


def serve(port: int):
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Store()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
