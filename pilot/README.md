# Real-model pilot (Section 4.6, RQ6)

`kit/` is the pilot kit that produced the run (generation, execution with fault injection, signals, labelling sheets
and analysis). `run_qwen/` is the complete run:

| File | Content |
|---|---|
| `llm_log.jsonl` | every prompt and raw response of Qwen2.5-Coder 7B Instruct (Ollama digest dae161e27b0e) |
| `tests.json`, `assertions.csv` | parsed tests; one row per assertion with its signals G, E, D, M, C |
| `faults.yaml`, `faults_fired.json` | the nine seeded faults and how often each fired |
| `openapi.json` | the Swagger Petstore specification served by the tested image (1.0.17) |
| `labels_ai_draft.xlsx` | first-pass labels drafted by an AI assistant (Claude) |
| `labels_rater1_before_adjudication.xlsx` | first author's labels after reviewing the drafts (50 of 180 drafts changed) |
| `labels_rater2.xlsx` | second author's independent labels on a random 20% subset (36 assertions) |
| `adjudication_rater1_vs_rater2.xlsx` | the 24 first-round disagreements with consensus labels and reasons |
| `labels_rater1.xlsx` | final labels (first author's labels with the consensus applied) |
| `models.pkl` | OracleGuard models trained on SynthAPI-Oracle v2, exactly as used in the analysis |
| `results_pilot.json`, `pilot_labelled_scored.csv` | results and per-assertion scores |

Service: `swaggerapi/petstore3:unstable`, image digest
`sha256:7013040e865d642be5ddafd113116710acdb16addb0c4c59d29f0a6d68d2aa93`, run on 14 Dec 2026 on an Intel Mac
(three tests per operation, three resamples, five executions, temperature 0.7).

First-round agreement (second author vs first author before adjudication, n = 36): 33.3% raw, Cohen's kappa 0.08
(seven classes) and 0.39 (VALID vs defective). The `agreement` block in `results_pilot.json` compares the second
author with the final, post-adjudication labels and is therefore inflated by the consensus step; it is not a
reliability estimate.

To re-run the analysis, copy `run_qwen/models.pkl` to `kit/og_pilot/models.pkl` and run
`python -m og_pilot.cli analyze --config <config with run_dir: ../run_qwen>` from `kit/` (retraining the synthetic
models with other library versions changes the thresholds slightly).
