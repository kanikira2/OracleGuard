# OracleGuard pilot kit: one real model, one real open-source service

This kit runs the pilot study described in Section 6.6 of the OracleGuard manuscript. A real language model
writes functional tests for the **Swagger Petstore (OpenAPI 3.0)**. The kit executes them, computes the
same five signals as the paper (G, E, D, M, C), and plants nine documented faults through a proxy. You
label the assertions, and the kit evaluates OracleGuard **using models and thresholds trained only on the
synthetic benchmark** (a genuine sim-to-real test). One command then rebuilds the manuscript with the
real pilot section.

Nothing here touches company systems or data. Model output is never executed as code: tests are JSON data,
and HTTP requests go only to the URLs in your config.

## Time and cost

| Step | Time |
|---|---|
| Setup (Docker, Ollama or API key, Python packages) | 20–30 min |
| Generation, 19 operations × 4 tests + 5 resamples each (~460 model calls) | ~1–1.5 h with a 7B model on Apple Silicon or a GPU; a few minutes with an API model (a few US dollars at most) |
| Execution against Petstore | ~5 min |
| Labelling ~250–350 assertions | ~3–4 h (plus ~45 min for a second rater on the 20% subset) |
| Analysis and paper rebuild | ~2 min |

On a CPU-only laptop a local 7B model is slow (several hours); use an API model instead, or set
`tests_per_operation: 3`.

## Steps

**1. Start the real service.** With Docker:

```bash
docker run -d --name petstore -p 8080:8080 swaggerapi/petstore3:unstable
curl http://localhost:8080/api/v3/openapi.json | head -c 300     # note info.version for config.yaml
```

Without Docker (Java 17+ and Maven): `git clone https://github.com/swagger-api/swagger-petstore && cd swagger-petstore && mvn package jetty:run`.

**2. Pick a real model.**

* Local, open weights (default): install [Ollama](https://ollama.com), then `ollama pull qwen2.5-coder:7b`.
  Give it enough context for the prompts: `OLLAMA_CONTEXT_LENGTH=8192 ollama serve` (recent Ollama
  versions; on older ones create a Modelfile with `PARAMETER num_ctx 8192`). Record the model digest from
  `ollama list` in `config.yaml` (`llm.note`).
* Hosted: set `provider: anthropic` (key in `ANTHROPIC_API_KEY`) or `provider: openai` with `base_url`
  `https://api.openai.com/v1` (key in `OPENAI_API_KEY`), and use the exact model id from the provider's docs.

**3. Install and self-test the kit.**

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests        # ~1 min; uses a stand-in service and a fake model, never the paper
```

**4. Configure.** `cp config.example.yaml config.yaml` and fill in `date`, `service.version` and `llm`.
Read `faults.yaml` once. **Freeze both files before generating**; they are copied into the results.

**5. Generate and execute.** Restart Petstore first so every run starts from the same data
(`docker restart petstore`), then:

```bash
python -m og_pilot.cli prepare --config config.yaml
```

This trains the OracleGuard models on synthetic data, then generates tests, executes them, and writes
`run_petstore/labels_rater1.xlsx` and `run_petstore/labels_rater2.xlsx`.

**6. Label.** Open `labels_rater1.xlsx`, read the *Instructions* sheet, and choose a label for every row.
You are blind to the signals and the faulted build by design, so judge each assertion against the
specification and what the API should do. Mark `service_defect = yes` when a valid assertion shows that the
real Petstore itself is wrong. If possible, ask a colleague to label `labels_rater2.xlsx` (a random 20%)
without seeing your labels; the paper then reports Cohen's κ.

**7. Analyse.**

```bash
python -m og_pilot.cli analyze --config config.yaml
```

This writes `run_petstore/results_pilot.json` and prints every method's metrics.

**8. Put it in the paper.** Either send `results_pilot.json` back for the rebuild, or do it yourself
(Node 18+ required):

```bash
cd paper_builder && npm install
python build_paper.py ../run_petstore/results_pilot.json
```

This adds RQ6, Section 6.6 and Table 11, and updates the abstract, threats to validity, conclusion and data
statement. The text adapts to the outcome: if OracleGuard does not beat the best rule baseline on
Petstore, the section says so. Results from the self-test fixtures are refused.

## Rules that keep the pilot credible

1. Fix `config.yaml`, `faults.yaml` and the prompts (in `og_pilot/generate.py`) **before** generating, and
   do not regenerate after looking at results. If you must re-run, report why in the paper.
2. Label every assertion; use UNSURE sparingly (the count is reported).
3. Keep labelling blind: do not open `assertions.csv` or `results_pilot.json` before labelling.
4. Release the whole run folder with the replication package: `llm_log.jsonl` (every raw prompt and
   response), `tests.json`, `assertions.csv`, both label sheets, `faults.yaml`, `faults_fired.json`,
   `config.yaml` and `results_pilot.json`.

## Layout

```
og_pilot/spec.py        OpenAPI loading, JSON paths, grounding checks (G)
og_pilot/dsl.py         JSON test language, verdicts, observed values (D), mutants (M)
og_pilot/llm.py         model clients (OpenAI-compatible, Anthropic) with full logging and caching
og_pilot/generate.py    prompts, generation, k resamples (C)
og_pilot/execute.py     n runs on the faulted build, one on the clean service (E, D, M)
og_pilot/faultproxy.py  fault-injection reverse proxy;   faults.yaml: the nine seeded faults
og_pilot/label.py       blind labelling workbooks;        og_pilot/analyze.py: sim-to-real evaluation
og_pilot/model.py       OracleGuard models trained on SynthAPI-Oracle v2 (synthapi/ is the simulator)
paper_builder/          rebuilds the manuscript with the pilot section
tests/                  self-test with a stand-in Petstore and a fake model (fixtures only)
```

Licences: kit code MIT. `tests/petstore_openapi.yaml` is the Swagger Petstore v3 specification
(Apache-2.0, © SmartBear), used unmodified for the self-test.
