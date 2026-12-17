# OracleGuard + SynthAPI-Oracle v2 — replication package

Replication package for **"OracleGuard: Risk-controlled human–AI triage of hallucinated test oracles in
LLM-generated REST API test suites"** (K. P. Kanikaram, submitted to *Machine Learning with Applications*).

> **All data are synthetic.** No real language model, service, organisation or person is involved.
> SynthAPI-Oracle v2 is a mechanistic simulator: verification signals are *computed* by executing concrete
> assertion objects against simulated specifications, services and builds, not sampled from class labels.

## Quick start

```bash
python -m pip install -r requirements.txt     # Python 3.11+ (tested on 3.13)
bash run_all.sh                               # tests, all experiments, tables, figures (~8-10 min, 1 CPU core)
```

Outputs: `results/results.json` (every number in the article), `tables/` (CSV + Markdown for each table),
`figures/` (300-dpi PNG and vector PDF for each figure and the graphical abstract).

**Code Ocean:** the capsule entry point is `code/run`; it writes to `/results` as the platform expects.

## Expected headline results (10 replicates, seeds 0–9)

| Quantity | Value |
|---|---|
| OracleGuard F1 (automatic, gradient boosting) | 0.933 |
| Strongest rule baseline F1 (B5 execution + mutation) | 0.856 |
| Residual hallucination in accepted suite: OracleGuard vs B5 | 2.8% vs 7.1% |
| Fault detection capability of any automatic filter | ≈ 0–1% |
| OracleGuard + learned triage queue: review load / FDC | 5.8% / 77.4% |
| Review all failing assertions (B6): review load / FDC | 22.0% / 95.5% |
| Certified gating, alpha = 0.05: auto-accepted / RHR among them / violations | 70.6% / 2.66% / 0/40 folds |

Results are deterministic for a given platform and library versions (pinned in `requirements.txt`).

## Layout

```
src/synthapi/simulator.py    SynthAPI-Oracle v2: specs, services, faults, generators, computed signals
src/synthapi/experiments.py  OracleGuard (risk model, triage queue, certified gating), baselines, all RQs
src/synthapi/tables.py       exports every manuscript table from results.json
src/synthapi/figures.py      renders every manuscript figure from results.json
tests/                       pytest smoke and invariant tests (determinism, ground truth, risk control)
results/                     results.json, per-assertion dataset (seed 0), fault list (seed 0)
tables/, figures/            generated outputs
docs/DATA_DICTIONARY.md      column-by-column description of the released data
code/run                     Code Ocean entry point
legacy_v1/                   superseded v1 benchmark (sampled signals), kept for provenance only
```

## Using the simulator

```python
from synthapi.simulator import generate, Config
df, faults = generate(seed=0, cfg=Config(completeness=0.7, p_mirror=0.5))
```

Every assumption is a field of `Config` (see Table 3 of the article and the docstrings).

## Citation and licence

Code under the MIT licence (see `LICENSE`); cite via `CITATION.cff`.
Archive DOI: *to be added on deposit (Zenodo or Code Ocean).*


## Revision (first review round)

`src/synthapi/revision.py` adds the analyses requested by the reviewer and writes `results/revision.json`
(run by `run_all.sh`, about 8 minutes):

- fault accounting: injected, detectable and detected faults per method, with FDC and coverage of all injected faults;
- bootstrap intervals (replicate as resampling unit) for headline metrics, review load and transfer;
- factual hallucinations (H1-H4) and defective oracles (H5-H6) evaluated separately;
- triage-label budget and label noise, risk-model label noise, and the annotation counts used per fold;
- gating under clustering: fold-, replicate- and service-level exceedance, an endpoint-level design-effect variant,
  and the number of services a service-level Hoeffding bound would need;
- mutant audit (counts, operators, equivalent and duplicate mutants) and sensitivity to n executions and k resamples.

`experiments.py` now draws the simulated reviewer decisions of the retention-target sweep (Table 9) from the same
random stream as the main human-in-the-loop table, so both report 77.4% at rho = 0.8.

## Revision 2 (editor comments)

`src/synthapi/revision2.py` writes `results/revision2.json` (about 1 minute) and must run after `revision.py`:

- calibration: pooled out-of-fold reliability in the 15 equal-width bins used for ECE, with bin counts, 95% Wilson
  intervals, pooled ECE (equal-width and equal-mass) and the per-replicate ECE reported in Table 4;
  `figures.py` draws Figure 7 from these values;
- transfer: unrounded transfer-minus-in-distribution differences (maximum |difference| 0.0015);
- endpoint-level gating: calibration on an independent pilot portfolio (seed 5000 + replicate), drawing one
  accepted assertion per calibration endpoint for the fixed-sequence binomial test; exceedances per fold,
  replicate and held-out service.

## Revision 3: real-model pilot

`pilot/` holds the pilot kit and the complete pilot run with Qwen2.5-Coder 7B on Swagger Petstore (Section 4.6). See
`pilot/README.md`.
