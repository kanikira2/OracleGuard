"""TEST FIXTURE ONLY: a deterministic fake "model" that writes Petstore tests with known ground truth
(stored in each assertion's "_truth" field) so the kit can be tested end to end without a real model.
Results produced with it are flagged as fixtures and refused by the paper builder."""
from __future__ import annotations

import json
import random

PET = {"id": "{{uid}}", "name": "doggie", "photoUrls": ["http://x/1.png"], "status": "available",
       "tags": [{"id": 1, "name": "friendly"}], "category": {"id": 1, "name": "Dogs"}}
ORDER = {"id": "{{uid}}", "petId": 1, "quantity": 3, "status": "placed", "complete": False}
USER = {"id": "{{uid}}", "username": "{{uid_str}}", "firstName": "Ann", "lastName": "Lee", "email": "ann@x.io",
        "password": "pw", "phone": "123", "userStatus": 1}

SETUP = {"petId": {"method": "POST", "path": "/pet", "json": PET, "save": {"petId": "$.id"}},
         "orderId": {"method": "POST", "path": "/store/order", "json": ORDER, "save": {"orderId": "$.id"}},
         "username": {"method": "POST", "path": "/user", "json": USER, "save": {"username": "$.username"}}}

VALID = {
    "pet": [{"kind": "eq", "target": "$.name", "value": "doggie"}, {"kind": "eq", "target": "$.status", "value": "available"},
            {"kind": "length_eq", "target": "$.photoUrls", "value": 1},
            {"kind": "contains", "target": "$.tags", "value": {"name": "friendly"}},
            {"kind": "eq", "target": "$.category.name", "value": "Dogs"}],
    "order": [{"kind": "eq", "target": "$.quantity", "value": 3}, {"kind": "eq", "target": "$.status", "value": "placed"},
              {"kind": "eq", "target": "$.complete", "value": False}, {"kind": "eq", "target": "$.petId", "value": 1}],
    "user": [{"kind": "eq", "target": "$.firstName", "value": "Ann"}, {"kind": "eq", "target": "$.email", "value": "ann@x.io"}],
    "list": [{"kind": "contains", "target": "$", "value": {"name": "doggie"}}, {"kind": "length_gte", "target": "$", "value": 1}],
    "inventory": [{"kind": "type_is", "target": "$", "value": "object"}],
}
WRONG = {
    "H1": [{"kind": "eq", "target": "$.ownerName", "value": "Ann"}, {"kind": "notnull", "target": "$.createdAt"}],
    "H3": [{"kind": "eq", "target": "$.status", "value": "adopted"}],
    "H4": {"pet": [{"kind": "eq", "target": "$.name", "value": "Doggie"}, {"kind": "length_eq", "target": "$.tags", "value": 2}],
           "order": [{"kind": "eq", "target": "$.quantity", "value": 4}, {"kind": "eq", "target": "$.complete", "value": True}],
           "user": [{"kind": "eq", "target": "$.firstName", "value": "ann"}],
           "list": [{"kind": "length_eq", "target": "$", "value": 0}], "inventory": [{"kind": "eq", "target": "$.sold", "value": -1}]},
    "H5": [{"kind": "notnull", "target": "$"}, {"kind": "length_gte", "target": "$", "value": 0}],
    "H6": {"inventory": [{"kind": "eq", "target": "$.available", "value": 7}]},
}
P_REPRO = {"VALID": 0.8, "H1": 0.25, "H2": 0.4, "H3": 0.35, "H4": 0.75, "H5": 0.85, "H6": 0.6}


def resource(path: str) -> str:
    if "inventory" in path:
        return "inventory"
    if "findBy" in path:
        return "list"
    if path.startswith("/store"):
        return "order"
    if path.startswith("/user"):
        return "user"
    return "pet"


class FakeModel:
    def __init__(self, seed=0):
        self.seed = seed

    def _tests(self, op, rng, n):
        path, method = op.path, op.method.upper()
        res = resource(path)
        declared = [int(s) for s in op.statuses if s.isdigit()]
        tests = []
        for i in range(n):
            setup, req_path = [], path
            for var in ("petId", "orderId", "username"):
                if "{" + var + "}" in path:
                    setup.append(SETUP[var])
                    req_path = req_path.replace("{" + var + "}", "{{" + var + "}}")
            body = None
            if method in ("POST", "PUT") and path in ("/pet", "/store/order", "/user"):
                body = {"/pet": PET, "/store/order": ORDER, "/user": USER}[path]
                if method == "PUT":
                    setup.append(SETUP["petId"])
            query = {"status": "available"} if "findByStatus" in path else {"tags": "friendly"} if "findByTags" in path else {}
            if "findBy" in path:
                setup.append(SETUP["petId"])
            if path == "/user/login":
                query = {"username": "ann", "password": "pw"}
            a = [{"kind": "status_eq", "value": 200, "_truth": "VALID"}]
            for _ in range(rng.randint(1, 4)):
                r = rng.random()
                if path in ("/user/login", "/user/logout") or method == "DELETE":
                    cls = "VALID" if r < 0.7 else "H2"
                elif r < 0.68:
                    cls = "VALID"
                else:
                    cls = rng.choice(["H1", "H2", "H3", "H4", "H5", "H6"])
                if cls == "VALID":
                    if path in ("/user/login", "/user/logout") or method == "DELETE":
                        cand = {"kind": "status_in", "value": [200]}
                    else:
                        cand = rng.choice(VALID[res])
                elif cls == "H2":
                    bad = [c for c in (201, 202, 204, 409) if c not in declared]
                    cand = {"kind": "status_eq", "value": rng.choice(bad)}
                elif cls in ("H4", "H6"):
                    pool = WRONG[cls].get(res)
                    if not pool:
                        cls, cand = "H5", rng.choice(WRONG["H5"])
                    else:
                        cand = rng.choice(pool)
                elif cls == "H3" and res not in ("pet", "order"):
                    cls, cand = "H1", rng.choice(WRONG["H1"])
                else:
                    cand = rng.choice(WRONG[cls])
                a.append({**cand, "_truth": cls})
            tests.append({"intent": f"{method} {path} case {i}", "setup": setup,
                          "request": {"method": method, "path": req_path, "query": query, "json": body},
                          "expected_status": 200, "assertions": a})
        return tests

    def respond(self, messages, meta, sample):
        op = meta["op"]
        rng = random.Random(f"{self.seed}|{op.key}|{meta.get('resample', 'gen')}|{sample}|"
                            f"{json.dumps(meta.get('test', {}).get('request', {}), sort_keys=True)}")
        if "test" not in meta:
            return "```json\n" + json.dumps(self._tests(op, rng, meta["n_tests"])) + "\n```"
        out = []
        for a in meta["test"]["assertions"]:
            truth = a.get("_truth", "VALID")
            if rng.random() < P_REPRO.get(truth, 0.5):
                out.append({k: v for k, v in a.items() if not k.startswith("_")})
            else:
                out.append({"kind": "notnull", "target": f"$.field{rng.randint(0, 99)}"})
        return json.dumps(out)
