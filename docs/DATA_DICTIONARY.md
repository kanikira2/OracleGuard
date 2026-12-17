# Data dictionary

All data in this package are synthetic and produced by `src/synthapi/simulator.py`. No real service,
user, organisation or language model is involved.

## `results/synthapi_oracle_v2_seed0.csv` — one row per generated assertion (reference replicate, seed 0)

| Column | Type | Meaning |
|---|---|---|
| `service`, `domain`, `svc_idx` | str, str, int | Synthetic service, its domain and index (0–11). Cross-validation groups by `svc_idx`. |
| `endpoint`, `test`, `slot` | int | Endpoint index within the service, test index within the endpoint (0–5), assertion slot within the test (0–2). |
| `generator` | str | Simulated LLM generator: `G-A`, `G-B` or `G-C` (rising hallucination propensity). |
| `type` | str | Ground-truth class: `VALID` or `H1`–`H6` (see the taxonomy table in the article). |
| `halluc` | 0/1 | 1 if the assertion is hallucinated or defective (`type != VALID`). The positive class. |
| `kind`, `target` | str | Assertion form (`eq`, `range`, `enum_in`, `notnull`, `status_eq`, `status_range`) and asserted field (`<status>` for status oracles). |
| `G` | float [0,1] | Specification grounding: share of applicable documented-spec checks satisfied. |
| `E` | float [0,1] | Pass rate over n = 5 executions against the deployed build. |
| `D` | float [0,1] | Volatility: share of runs 2–5 whose observed target value differs from run 1. |
| `M` | float [0,1] or empty | Mutation strength: share of field-local response mutants that flip a passing verdict. Empty when the assertion never passes (`E = 0`). |
| `C` | float [0,1] | Agreement of k = 5 regenerations with the original assertion. |
| `completeness` | float | Specification completeness *c* of the service. |
| `pass_intended` | 0/1 | Verdict against the intended (fault-free) service. Ground truth only; never visible to OracleGuard. |
| `reveals` | int | Id of the seeded or mirror fault this valid assertion exposes; −1 if none. |
| `n_mutants` | int | Number of applicable mutants for `M`. |
| `risk_gbm`, `risk_lr` | float | Out-of-fold hallucination risk from the gradient-boosting and logistic models. |
| `triage_queue` | 0/1 | 1 if OracleGuard routes the assertion to the human defect-triage queue. |

## `results/faults_seed0.csv` — one row per implementation fault

| Column | Meaning |
|---|---|
| `fault` | Fault id (matches `reveals`). |
| `service`, `endpoint` | Location. |
| `mirror` | True when the fault is a *mirror fault*: the implementation shares the generators' common business-rule misbelief. |

## `results/results.json`

Every number reported in the article, keyed by research question (`rq1`, `rq2_*`, `rq3_*`, `rq4_*`),
plus the full simulator configuration (`config`) and the seeds used. Means are over ten replicates (seeds 0–9);
`lo`/`hi` are 95% percentile-bootstrap intervals over replicates.
