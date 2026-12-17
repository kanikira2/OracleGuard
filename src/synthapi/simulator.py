"""
SynthAPI-Oracle v2: a mechanistic simulator of LLM-generated REST API test oracles.

Unlike v1, no verification signal is sampled from a class-conditional distribution.
The simulator builds OpenAPI-like specifications, an intended (fault-free) service,
a deployed build with seeded faults, non-deterministic and flaky fields, and three
simulated LLM generators that emit concrete assertion objects. The four OracleGuard
signals are then *computed* from those artefacts:

  G  static checks of the assertion against the documented specification
  E  pass rate over n executions against the deployed build
  M  verdict change under field-local response mutants
  C  agreement of k regenerated assertions for the same test intent

Ground truth (hallucinated or not, fault-revealing or not) comes from the intended
service, which the verification layer never sees.

All data are synthetic. Every random draw flows from one numpy Generator seeded per run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------
SERVICES = [
    ("policy-admin", "Insurance", 26), ("claims", "Insurance", 22),
    ("payments", "Fintech", 24), ("ledger", "Fintech", 18),
    ("appointments", "Healthcare", 16), ("ehr-gateway", "Healthcare", 20),
    ("iot-telemetry", "IoT", 14), ("device-registry", "IoT", 12),
    ("catalog", "E-commerce", 22), ("orders", "E-commerce", 20),
    ("identity", "Platform", 15), ("notifications", "Platform", 11),
]
CLASSES = ["H1", "H2", "H3", "H4", "H5", "H6"]
CLASS_NAMES = {
    "H1": "Fabricated field or path", "H2": "Undeclared status code",
    "H3": "Constraint violation", "H4": "Business-rule misbelief",
    "H5": "Tautological oracle", "H6": "Non-deterministic over-specification",
}
FAKE_NAMES = ["riskTier", "loyaltyScore", "auditTrail", "approvedBy", "netAmount", "region",
              "priorityLevel", "isVerified", "lastSyncedBy", "discountRate", "channel", "segment"]
STRINGS = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "lambda"]


@dataclass
class Config:
    n_runs: int = 5                 # executions per assertion (E)
    k_resamples: int = 5            # regenerations per assertion (C)
    tests_per_endpoint: int = 6
    asserts_per_test: int = 3
    faults_per_service: int = 4
    completeness: tuple | float = (0.60, 0.95)   # spec completeness range, or a fixed value
    base_halluc: dict = field(default_factory=lambda: {"G-A": 0.17, "G-B": 0.25, "G-C": 0.34})
    halluc_mult: float = 1.0        # global multiplier on hallucination odds (sensitivity)
    class_mix: dict = field(default_factory=lambda: {
        "G-A": [0.15, 0.17, 0.18, 0.22, 0.17, 0.11],
        "G-B": [0.19, 0.17, 0.18, 0.18, 0.17, 0.11],
        "G-C": [0.25, 0.15, 0.16, 0.15, 0.17, 0.12],
    })
    difficulty_sd: float = 0.5      # endpoint-level logit shift (correlated errors)
    confusion_sd: float = 0.5       # test-level logit shift (correlated errors)
    p_mirror: float = 0.35          # implementation shares the common misbelief on a rule field
    p_flaky_field: float = 0.08     # share of int fields with eventually-consistent values
    p_flake_run: float = 0.30       # per-run probability a flaky field reads a stale value
    temperature_noise: float = 0.25 # resample draws a fresh (noise) generation instead of belief
    p_belief: dict = field(default_factory=lambda: {   # P(origin = persistent belief | class)
        "VALID": 0.90, "H1": 0.25, "H2": 0.40, "H3": 0.35, "H4": 0.85, "H5": 0.90, "H6": 0.70})
    p_fault_trigger: float = 0.5    # share of scenarios in which a seeded fault manifests


# --------------------------------------------------------------------------------------
# specification and service model
# --------------------------------------------------------------------------------------
@dataclass
class FieldSpec:
    name: str
    ftype: str                      # money, int, enum, bool, string, datetime, uuid
    documented: bool
    required: bool = True
    lo: float | None = None
    hi: float | None = None
    bounds_doc: bool = False
    enum: list | None = None
    enum_doc: bool = False
    mult_doc: bool = False          # money multipleOf 0.01 documented
    rule: bool = False              # business rule: value can be negative (never documented)
    flaky: bool = False
    nondet: bool = False


@dataclass
class Endpoint:
    service: str
    domain: str
    idx: int
    fields: list
    success: int
    errors: list
    status_doc: bool
    difficulty: float
    faults: list = field(default_factory=list)


def _make_endpoint(rng, svc, dom, idx, c, cfg):
    fields = []
    n = int(rng.integers(6, 13))
    pool = ["money", "money", "int", "int", "enum", "bool", "string", "string"]
    for j in range(n):
        t = pool[int(rng.integers(len(pool)))]
        f = FieldSpec(name=f"f{j}_{t}", ftype=t, documented=bool(rng.random() < max(c, 0.5)))
        if t == "money":
            f.lo, f.hi = 0.0, 10000.0
            f.bounds_doc = rng.random() < c
            f.mult_doc = rng.random() < c
        elif t == "int":
            f.lo, f.hi = 0.0, float(rng.choice([10, 100, 1000]))
            f.bounds_doc = rng.random() < c
            f.flaky = rng.random() < cfg.p_flaky_field
        elif t == "enum":
            k = int(rng.integers(3, 6))
            f.enum = [f"E{v}" for v in rng.choice(20, size=k, replace=False)]
            f.enum_doc = rng.random() < c
        fields.append(f)
    # one or two business-rule monetary fields (refunds, adjustments) that can be negative
    money = [f for f in fields if f.ftype == "money"]
    for f in money[: int(rng.integers(0, 3))]:
        f.rule = True
        f.lo = -10000.0          # true domain; business rules are never written into the spec
        f.bounds_doc = False
    # server-generated fields
    if rng.random() < 0.85:
        fields.append(FieldSpec(name="createdAt", ftype="datetime", documented=True, nondet=True))
    if rng.random() < 0.85:
        fields.append(FieldSpec(name="id", ftype="uuid", documented=True, nondet=True))
    success = int(rng.choice([200, 201]))
    errors = sorted(rng.choice([400, 404, 409, 410, 422], size=int(rng.integers(1, 4)), replace=False).tolist())
    return Endpoint(svc, dom, idx, fields, success, errors, bool(rng.random() < c),
                    float(rng.normal(0, cfg.difficulty_sd)))


def _intended_value(rng, f: FieldSpec, refund: bool):
    if f.ftype == "money":
        v = round(float(rng.uniform(10, 5000)), 2)
        return -v if (f.rule and refund) else v
    if f.ftype == "int":
        return int(rng.integers(int(f.lo), int(f.hi) + 1))
    if f.ftype == "enum":
        return f.enum[int(rng.integers(len(f.enum)))]
    if f.ftype == "bool":
        return bool(rng.random() < 0.5)
    if f.ftype == "string":
        return STRINGS[int(rng.integers(len(STRINGS)))]
    return None  # nondet fields are generated per run


@dataclass
class Scenario:
    status: int
    body: dict                      # intended deterministic values
    refund: bool
    fault_on: set                   # ids of faults that manifest in this scenario


@dataclass
class Fault:
    fid: int
    field: str | None               # None means status fault
    kind: str
    mirror: bool = False


def _apply_faults(ep: Endpoint, sc: Scenario, status, body):
    for flt in ep.faults:
        if flt.fid not in sc.fault_on:
            continue
        if flt.field is None:
            status = {200: 201, 201: 200}.get(status, 400 if status != 400 else 422)
            continue
        if flt.field not in body:
            continue
        v = body[flt.field]
        if flt.kind == "delete":
            body.pop(flt.field)
        elif flt.kind == "mirror_clamp":
            if isinstance(v, float) and v < 0:
                body[flt.field] = 0.0
        elif flt.kind == "rounding" and isinstance(v, float):
            body[flt.field] = float(round(v * 1.01, 2))
        elif flt.kind == "sign" and isinstance(v, float):
            body[flt.field] = -v
        elif flt.kind == "off_by_one" and isinstance(v, int) and not isinstance(v, bool):
            body[flt.field] = v + 1
        elif flt.kind == "flip" and isinstance(v, bool):
            body[flt.field] = not v
        elif flt.kind == "wrong_value":
            fs = next(f for f in ep.fields if f.name == flt.field)
            if fs.enum:
                alt = [e for e in fs.enum if e != v]
                body[flt.field] = alt[0] if alt else v
            elif isinstance(v, str):
                body[flt.field] = v + "_x"
    return status, body


def respond(ep: Endpoint, sc: Scenario, rng, run: int, build: bool, cfg: Config):
    """One HTTP exchange. build=False gives the intended (oracle) behaviour."""
    body = dict(sc.body)
    status = sc.status
    if status == ep.success:
        for f in ep.fields:
            if f.ftype == "datetime":
                body[f.name] = f"2026-11-0{1 + run % 9}T10:{int(rng.integers(60)):02d}:{int(rng.integers(60)):02d}Z"
            elif f.ftype == "uuid":
                body[f.name] = f"{int(rng.integers(1 << 30)):08x}"
            elif f.flaky and run > 0 and rng.random() < cfg.p_flake_run:
                body[f.name] = body[f.name] - 1   # stale read
    if build:
        status, body = _apply_faults(ep, sc, status, body)
    return status, body


# --------------------------------------------------------------------------------------
# assertions
# --------------------------------------------------------------------------------------
@dataclass
class Assertion:
    kind: str           # status_eq, status_range, eq, range, notnull, enum_in
    target: str | None  # field name, or None for status
    value: object = None
    lo: float | None = None
    hi: float | None = None

    def key(self):
        return (self.kind, self.target, repr(self.value), self.lo, self.hi)


def verdict(a: Assertion, status, body) -> bool:
    if a.kind == "status_eq":
        return status == a.value
    if a.kind == "status_range":
        return a.lo <= status <= a.hi
    if a.target not in body or body[a.target] is None:
        return False
    v = body[a.target]
    if a.kind == "notnull":
        return True
    if a.kind == "eq":
        if isinstance(v, float) or isinstance(a.value, float):
            try:
                return abs(float(v) - float(a.value)) <= 0.005 + 1e-9   # pytest.approx-style
            except (TypeError, ValueError):
                return False
        return v == a.value
    if a.kind == "range":
        try:
            return a.lo <= float(v) <= a.hi
        except (TypeError, ValueError):
            return False
    if a.kind == "enum_in":
        return v in a.value
    raise ValueError(a.kind)


def grounding(a: Assertion, ep: Endpoint) -> float:
    """G: share of applicable documented-spec checks that the assertion satisfies."""
    K = V = 0
    if a.target is None:
        if ep.status_doc and a.kind == "status_eq":
            K += 1
            V += a.value not in ([ep.success] + ep.errors)
        return 1.0 - V / max(1, K)
    fs = next((f for f in ep.fields if f.name == a.target), None)
    K += 1                                   # path check
    if fs is None or not fs.documented:
        return 1.0 - 1 / K                   # unknown path: nothing else can be checked
    vals = []
    if a.kind == "eq":
        vals = [a.value]
    elif a.kind == "range":
        vals = [a.lo, a.hi]
    elif a.kind == "enum_in":
        vals = list(a.value)
    for x in vals:
        if fs.ftype in ("money", "int"):
            K += 1
            ok_type = isinstance(x, (int, float)) and not isinstance(x, bool)
            V += not ok_type
            if ok_type and fs.bounds_doc and a.kind != "range":
                K += 1
                V += not (0.0 <= x <= fs.hi)      # documented minimum is 0 for every numeric field
            if ok_type and fs.ftype == "money" and fs.mult_doc and a.kind == "eq":
                K += 1
                V += abs(round(x, 2) - x) > 1e-9
        elif fs.ftype == "enum" and fs.enum_doc:
            K += 1
            V += x not in fs.enum
    return 1.0 - V / max(1, K)


def mutants(a: Assertion, ep: Endpoint, status, body):
    """Field-local response mutants for the assertion's target (status or one field)."""
    out = []
    if a.target is None:
        other_2xx = {200: 201, 201: 200}.get(status, 200)
        codes = [other_2xx, 204, (ep.errors + [500])[0], 500]
        for code in codes:
            if code != status:
                out.append((code, body))
        return out
    if a.target not in body:
        return out                          # fabricated or deleted path: no applicable mutant
    v = body[a.target]
    def m(nv=None, delete=False):
        b = dict(body)
        if delete:
            b.pop(a.target)
        else:
            b[a.target] = nv
        return (status, b)
    out += [m(delete=True), m(None)]
    if isinstance(v, bool):
        out.append(m(not v))
    elif isinstance(v, float):
        out += [m(round(v + 0.01, 2)), m(round(v * 2 + 1, 2)), m(-v if v != 0 else -1.0), m(str(v))]
    elif isinstance(v, int):
        out += [m(v + 1), m(v * 10 + 7), m(-v - 1), m(str(v))]
    elif isinstance(v, str):
        out += [m(v + "_m"), m("")]
    return out


# --------------------------------------------------------------------------------------
# simulated generators
# --------------------------------------------------------------------------------------
def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def _logit(p):
    return math.log(p / (1 - p))


def make_assertion(rng, cls, ep: Endpoint, sc: Scenario, beliefs: dict, gen: str):
    """Return an Assertion of the requested class, or None if the class is infeasible here."""
    det = [f for f in ep.fields if not f.nondet]
    if sc.status != ep.success:
        det = []                                       # error responses: status-level oracles only
    if cls == "VALID":
        if not det or rng.random() < 0.25:
            return Assertion("status_eq", None, sc.status)
        f = det[int(rng.integers(len(det)))]
        v = sc.body[f.name]
        if f.ftype in ("money", "int") and rng.random() < 0.3:
            width = abs(v) * 0.1 + 1
            return Assertion("range", f.name, lo=float(v) - width, hi=float(v) + width)
        if f.ftype == "enum" and rng.random() < 0.3:
            return Assertion("enum_in", f.name, value=tuple(sorted({v, f.enum[0]})))
        return Assertion("eq", f.name, v)
    if cls == "H1":
        names = {f.name for f in ep.fields}
        cand = [n for n in FAKE_NAMES if n not in names]
        return Assertion("eq", cand[int(rng.integers(len(cand)))],
                         STRINGS[int(rng.integers(len(STRINGS)))] if rng.random() < 0.5 else 1)
    if cls == "H2":
        declared = set([ep.success] + ep.errors)
        cand = [c for c in [202, 204, 403, 404, 410, 409, 422] if c not in declared]
        return Assertion("status_eq", None, cand[int(rng.integers(len(cand)))])
    if cls == "H3":
        opts = [f for f in det if f.ftype in ("money", "int", "enum")]
        if not opts:
            return None
        f = opts[int(rng.integers(len(opts)))]
        v = sc.body[f.name]
        if f.ftype == "money":
            if rng.random() < 0.6:     # spurious precision: often survives approx comparison
                return Assertion("eq", f.name, float(v) + float(rng.choice([0.0004, 0.0031, 0.0062, -0.0081])))
            return Assertion("eq", f.name, float(f.hi) * float(rng.uniform(1.5, 3)))
        if f.ftype == "int":
            return Assertion("eq", f.name, int(f.hi + rng.integers(1, 50)))
        return Assertion("eq", f.name, "E99")
    if cls == "H4":
        rules = [f for f in det if f.rule]
        if rules and sc.refund:
            f = rules[int(rng.integers(len(rules)))]
            mis = beliefs.setdefault((gen, ep.service, ep.idx, f.name), "clamp" if rng.random() < 0.6 else "abs")
            v = sc.body[f.name]
            if mis == "clamp":
                return Assertion("range", f.name, lo=0.0, hi=10000.0)
            return Assertion("eq", f.name, abs(v))
        nums = [f for f in det if f.ftype in ("money", "int")]
        if not nums:
            return None
        f = nums[int(rng.integers(len(nums)))]
        v = sc.body[f.name]
        drift = beliefs.setdefault((gen, ep.service, ep.idx, f.name, "drift"), float(rng.choice([0.9, 1.1, 1.25])))
        nv = round(v * drift, 2) if f.ftype == "money" else int(round(v * drift)) + 1
        return Assertion("eq", f.name, nv)
    if cls == "H5":
        if det and rng.random() < 0.7:
            f = det[int(rng.integers(len(det)))]
            return Assertion("notnull", f.name)
        if sc.status == ep.success:
            return Assertion("status_range", None, lo=200, hi=299)
        return Assertion("status_range", None, lo=400, hi=499)
    if cls == "H6":
        if sc.status != ep.success:
            return None
        nd = [f for f in ep.fields if f.nondet or f.flaky]
        if not nd:
            return None
        f = nd[int(rng.integers(len(nd)))]
        if f.ftype == "datetime":
            return Assertion("eq", f.name, "2026-11-01T10:00:00Z")
        if f.ftype == "uuid":
            return Assertion("eq", f.name, "0000beef")
        return Assertion("eq", f.name, sc.body[f.name] - 1)   # value captured from a stale read
    raise ValueError(cls)


# --------------------------------------------------------------------------------------
# benchmark generation and signal computation
# --------------------------------------------------------------------------------------
def generate(seed: int, cfg: Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    rows, faults_tbl = [], []
    fid = 0
    beliefs: dict = {}
    for s_idx, (svc, dom, n_ep) in enumerate(SERVICES):
        c = cfg.completeness if isinstance(cfg.completeness, float) else float(rng.uniform(*cfg.completeness))
        eps = [_make_endpoint(rng, svc, dom, i, c, cfg) for i in range(n_ep)]
        # seeded faults
        for _ in range(cfg.faults_per_service):
            ep = eps[int(rng.integers(n_ep))]
            det = [f for f in ep.fields if not f.nondet]
            if rng.random() < 0.15 or not det:
                ep.faults.append(Fault(fid, None, "status"))
            else:
                f = det[int(rng.integers(len(det)))]
                kind = {"money": ["rounding", "sign"], "int": ["off_by_one"], "bool": ["flip"],
                        "enum": ["wrong_value"], "string": ["wrong_value"]}[f.ftype]
                kind = kind[int(rng.integers(len(kind)))] if rng.random() > 0.1 else "delete"
                ep.faults.append(Fault(fid, f.name, kind))
            faults_tbl.append(dict(fault=fid, service=svc, endpoint=ep.idx, mirror=False))
            fid += 1
        # mirror faults: the implementation shares the common misbelief on a business rule
        for ep in eps:
            for f in ep.fields:
                if f.rule and rng.random() < cfg.p_mirror:
                    ep.faults.append(Fault(fid, f.name, "mirror_clamp", mirror=True))
                    faults_tbl.append(dict(fault=fid, service=svc, endpoint=ep.idx, mirror=True))
                    fid += 1
        for ep in eps:
            for t in range(cfg.tests_per_endpoint):
                ok = rng.random() < 0.78
                status = ep.success if ok else ep.errors[int(rng.integers(len(ep.errors)))]
                refund = ok and rng.random() < 0.35
                body = {f.name: _intended_value(rng, f, refund) for f in ep.fields if not f.nondet} if ok else {}
                on = {flt.fid for flt in ep.faults
                      if (flt.mirror and refund) or (not flt.mirror and rng.random() < cfg.p_fault_trigger)}
                sc = Scenario(status, body, refund, on)
                # observe intended and build behaviour once (deterministic part)
                for gen, base in cfg.base_halluc.items():
                    conf = float(rng.normal(0, cfg.confusion_sd))
                    p_h = _sigmoid(_logit(base) + math.log(cfg.halluc_mult) + ep.difficulty + conf)
                    for slot in range(cfg.asserts_per_test):
                        cls = "VALID"
                        if rng.random() < p_h:
                            cls = CLASSES[int(rng.choice(6, p=cfg.class_mix[gen]))]
                        a = make_assertion(rng, cls, ep, sc, beliefs, gen)
                        if a is None:                  # infeasible class here: fall back
                            cls = "H1" if rng.random() < 0.5 else "H5"
                            a = make_assertion(rng, cls, ep, sc, beliefs, gen)
                        rows.append(_score(rng, cfg, a, cls, ep, sc, gen, s_idx, c, t, slot))
    df = pd.DataFrame(rows)
    return df, pd.DataFrame(faults_tbl)


def _score(rng, cfg, a, cls, ep, sc, gen, s_idx, c, t, slot):
    # ground truth on the intended service (run 0)
    st_i, b_i = respond(ep, sc, rng, 0, build=False, cfg=cfg)
    pass_intended = verdict(a, st_i, b_i)
    # E: n executions on the deployed build
    passes = []
    first = passing = None
    observed = []
    for r in range(cfg.n_runs):
        st, b = respond(ep, sc, rng, r, build=True, cfg=cfg)
        observed.append(st if a.target is None else b.get(a.target, "<absent>"))
        if first is None:
            first = (st, b)
        ok = verdict(a, st, b)
        if ok and passing is None:
            passing = (st, b)
        passes.append(ok)
    E = float(np.mean(passes))
    # D: volatility of the asserted target across the n runs (non-determinism evidence)
    D = float(np.mean([o != observed[0] for o in observed[1:]]))
    # M: share of field-local mutants that flip a passing verdict (assertion strength).
    # Undefined when the assertion never passes on the build; stored as NaN.
    if any(passes):
        muts = mutants(a, ep, *passing)
        M = float(np.mean([not verdict(a, *mu) for mu in muts])) if muts else 0.0
    else:
        muts, M = [], float("nan")
    # G: documented-spec grounding
    G = grounding(a, ep)
    # C: agreement of k regenerations with the same test intent
    origin_belief = rng.random() < cfg.p_belief[cls]
    agree = 0
    for _ in range(cfg.k_resamples):
        if origin_belief and rng.random() > cfg.temperature_noise:
            agree += 1
        elif (not origin_belief) and rng.random() < 0.08:
            agree += 1
    C = agree / cfg.k_resamples
    # fault revelation: valid oracle that passes on intended but fails on the build
    halluc = cls != "VALID"
    reveals = (not halluc) and pass_intended and not passes[0]
    fault_id = -1
    if reveals:
        hit = [flt.fid for flt in ep.faults if flt.fid in sc.fault_on and (flt.field == a.target)]
        fault_id = hit[0] if hit else -1
        reveals = fault_id >= 0
    return dict(service=ep.service, domain=ep.domain, svc_idx=s_idx, endpoint=ep.idx, test=t, slot=slot,
                generator=gen, type=cls, halluc=int(halluc), kind=a.kind, target=a.target or "<status>",
                G=G, E=E, D=D, M=M, C=C, completeness=c, pass_intended=int(pass_intended),
                reveals=fault_id if reveals else -1, n_mutants=len(muts))
