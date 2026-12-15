# Controlled TREC-COVID end-to-end evaluation

This experiment runs the production agent on a fixed, human-judged candidate collection drawn from TREC-COVID. It evaluates planning, screening, Policy B relevance classification, assessment, report generation and verification. Production code, prompts, models and validation rules are reused unchanged. Only the external boundaries are replaced, and only for the duration of each run.

Run every command from the repository root with the project environment (`.venv/bin/python`).

## Questions and sample

| ID | Research question (TREC-COVID description, verbatim) | Sample source |
| --- | --- | --- |
| 40 | What are the observed mutations in the SARS-CoV-2 genome and how often do the mutations occur? | Earlier workbook, validated |
| 42 | Does Vitamin D impact COVID-19 prevention and treatment? | Regenerated, seed 42 |
| 45 | How has the COVID-19 pandemic impacted mental health? | Earlier workbook, validated |
| 47 | what are the health outcomes for children who contract COVID-19? | Earlier workbook, validated |

Each question has up to 10 publications per human relevance class (0, 1, 2), sampled without replacement with `random_state=42`. A class with fewer than 10 publications is kept whole. The earlier workbooks are reused only when every sheet carries the expected question ID, the doc IDs are unique and present in the qrels, and the class sizes are within the limit. For Q40, Q45 and Q47, re-running the previous sampling method on the `ir_datasets` judgements reproduces the workbook samples exactly, and the workbook scores agree with the qrels. Each question's publications are then shuffled with a question-specific seed (`42 × 1000 + question ID`).

Documents come from the CORD-19 2020-07-16 release used by `cord19/trec-covid`. The corpus provides no authors. Missing abstracts are kept, so title-only records are screened on the title alone. Where a document ID has several corpus records, the first in iteration order is used and the conflicting fields are logged in `data/sampling_metadata.json`.

Production validation requires OpenAlex-style work IDs, so each CORD-19 document gets a local ID (`W9` plus 9 digits, assigned over the sorted doc IDs). These IDs are never looked up. The mapping lives only in the ground-truth file.

## Files

| Path | Contents |
| --- | --- |
| `prepare_dataset.py` | Builds `data/` from `ir_datasets` and the earlier workbooks, then validates it |
| `data/agent_input.json` | Questions and publications: local ID, title, abstract, DOI, year. No scores, strata, narratives or CORD-19 IDs |
| `data/ground_truth.json` | Human scores, CORD-19 doc IDs, strata and presentation ranks |
| `data/sampling_metadata.json`, `data/dataset_statistics.json` | Sources, seeds, workbook validation, duplicates and composition |
| `run_experiment.py` | Dry run, live run, resume and pilot reuse |
| `evaluate_screening.py` | Binary, graded and policy metrics, plus assessment summaries. No LLM calls |
| `export_results.py` | Summary workbook and offline review preparation. No LLM calls |
| `run_llm_judge.py` | Optional, separate LLM-as-a-judge pass. Never run by the experiment |
| `offline.py` | Synthetic OpenAI and Crossref stand-ins for the dry run and tests |
| `runs/<UTC timestamp>_<mode>/` | One directory per execution; existing directories are never overwritten |

## Pipeline per question

The production `ResearchController` runs once with `max_iterations=1` and `min_relevance_score=1`:

1. Planner research-question analysis: one call that yields topics, constraints and one required evidence criterion (E1).
2. The search step receives the fixed collection instead of OpenAlex results.
3. Local publication validation.
4. The production Screening Judge runs on batches of at most four publications.
5. Policy B classification, coverage across every assessable, successfully screened publication, and the would-be requery decision.
6. The Assessment Judge receives the Controller-selected publications and the final coverage snapshot.
7. Draft report, citation integrity, report consistency and Crossref bibliographic checks, then the final report and HTML.

The final report gains one source line stating that the publications came from a fixed TREC-COVID collection and that no OpenAlex searches were run.

## Guards

| Restriction | How it is enforced |
| --- | --- |
| Zero OpenAlex calls | The Controller's search function returns the fixed collection. The OpenAlex retrieval functions and any DNS lookup of an `openalex` host raise and are counted. |
| Zero requeries | `max_iterations=1`. Requery planning raises if reached. The would-be requery instructions are recorded. |
| Zero retries | Experiment OpenAI client with `max_retries=0`, which overrides the Assessment Judge's default of 2. A second HTTP request inside one production call raises. Crossref uses an adapter with `max_retries=0`, and each URL is requested at most once per question, also across resumes. |
| No regeneration | Each call key (`planner_analysis`, `screening_<IDs>`, `assessment`) is attempted at most once. A failed or interrupted attempt is never repeated automatically. |
| Failed screening batch | Recorded with its publication IDs. The Controller round is repeated without those publications, reusing every completed call, so independent batches continue. Failed publications have no prediction and are never counted as exclusions. |
| Planner failure | No dependent screening or assessment calls are made for that question. |
| Call limits | Planner 1, screening 8 and assessment 1 per question; 10 per question; 40 in the run. Unused calls are not transferable. |
| Token limit | 400,000 tokens in the run. Before each call, measured usage plus a conservative estimate (input characters ÷ 3 plus an output allowance of 4k for the Planner, 12k per screening batch and 10k for assessment) must fit. Planner and screening calls also keep a worst-case Assessment Judge reserve. Production requests set no output cap, so the allowance is a reservation, not a hard limit. |
| Ground-truth leakage | The runner never reads `ground_truth.json`. Evaluation loads it only after every question has saved its outputs. |

## Commands

```bash
# Dataset preparation and validation (downloads CORD-19 metadata, about 440 MB, through ir_datasets)
.venv/bin/python -m agent.Experiments.trec_covid_e2e.prepare_dataset
.venv/bin/python -m agent.Experiments.trec_covid_e2e.prepare_dataset --validate-only

# Offline tests
.venv/bin/python -m pytest -q agent/Experiments/trec_covid_e2e

# Dry run: the full pipeline offline with synthetic model outputs; prints calls and token estimates
.venv/bin/python -m agent.Experiments.trec_covid_e2e.run_experiment --dry-run

# Live pilot: Q47 only (paid OpenAI calls and Crossref lookups)
.venv/bin/python -m agent.Experiments.trec_covid_e2e.run_experiment --live --questions 47

# Live: all four questions, reusing an identical Q47 pilot
.venv/bin/python -m agent.Experiments.trec_covid_e2e.run_experiment --live --questions 40 42 45 47 \
  --reuse-from agent/Experiments/trec_covid_e2e/runs/<pilot_run>

# Live: all four questions from scratch
.venv/bin/python -m agent.Experiments.trec_covid_e2e.run_experiment --live

# Resume an interrupted run (completed calls are reused; attempted calls are not repeated)
.venv/bin/python -m agent.Experiments.trec_covid_e2e.run_experiment --live --questions 40 42 45 47 \
  --resume agent/Experiments/trec_covid_e2e/runs/<run>

# Recalculate metrics without LLM calls
.venv/bin/python -m agent.Experiments.trec_covid_e2e.evaluate_screening agent/Experiments/trec_covid_e2e/runs/<run>

# Export the summary workbook and prepare the offline review and LLM-judge inputs
.venv/bin/python -m agent.Experiments.trec_covid_e2e.export_results agent/Experiments/trec_covid_e2e/runs/<run> --evaluate

# Optional, separate LLM-as-a-judge pass (paid; one call per item; not part of the experiment)
.venv/bin/python -m agent.Experiments.trec_covid_e2e.run_llm_judge \
  agent/Experiments/trec_covid_e2e/runs/<run>/results/offline_evaluation/llm_judge_inputs.json \
  --model <model> --output agent/Experiments/trec_covid_e2e/runs/<run>/results/offline_evaluation/llm_judgments.json --live
"evaluation/offline report verification/export_batch.py" agent/Experiments/trec_covid_e2e/runs/<run>/questions/Q*/state.json \
  --judgments agent/Experiments/trec_covid_e2e/runs/<run>/results/offline_evaluation/llm_judgments.json \
  --output agent/Experiments/trec_covid_e2e/runs/<run>/results/offline_evaluation/offline_review_judged.xlsx --seed 42
```

`--reuse-from` copies completed questions only when the configuration, prompts, models, production code and agent input all have the same fingerprint as the pilot.

## Outputs

Each question directory under `runs/<run>/questions/Q<id>/` holds:

- `state.json`, the full production state
- `planner_output.json`, `screening_outputs.json` and `assessment_output.json`, the raw calls with usage
- `coverage_snapshot.json`, `draft_report.md`, `verification_results.json`, `final_report.md` and `final_report.html`
- `execution_log.jsonl` and `question_summary.json` (guards, failures, would-be requery, usage per component)
- `calls/`, the ledger, written before and after every call

`results/` holds:

- `metrics.json` and `records.json`
- `trec_covid_e2e_summary.xlsx`, with 12 tabs: Summary, Dataset_statistics, Planner_outputs, Screening_results, Binary_metrics, Graded_metrics, Policy_comparison, Error_analysis, Assessment_results, Report_verification, Resource_usage and Configuration
- `offline_evaluation/`: the existing review workbook and its blinded copy, with the existing rubric and structure (groundedness, attribution, synthesis accuracy, human annotation and LLM-judge columns), plus `llm_judge_inputs.json` and `llm_judge_estimate.json`

## Evaluation

- **Binary, primary:** a publication is included when its score is 1 or more, for both the human ground truth and the agent's prediction. Reports TP, TN, FP, FN, precision, recall, F1, F2, balanced accuracy, MCC and the confusion matrix.
- **Graded, secondary:** compares the 0–2 scores directly. Reports exact accuracy, macro F1, per-class precision, recall and F1, linearly weighted Cohen's kappa and the 3×3 confusion matrix.
- **Groupings:** per question, the macro-average over questions, pooled over all pairs, and title-and-abstract versus title-only records.
- **Denominators:** metrics use predicted pairs only. Failed, unscreened and non-assessable pairs are reported separately. A metric with a zero denominator is reported as undefined, not as 0.
- **Policy comparison:** policies A (Evidence Unknown excluded), B (Unknown included) and C (Unknown included only when every topic and applicable constraint matches) are recomputed from the saved criterion matches, without LLM calls. All three need at least one confirmed topic match. Only Policy B, the production policy, feeds the Assessment Judge and the report.

## Deviations from production

- The fixed collection replaces OpenAlex. The production tracker counts this local injection as one search request, because production requires a completed search to record an attempt. Its call limit is therefore 10 LLM calls plus 1.
- `max_iterations=1`, so the run stops after one pass. The termination reason reads `iteration_limit_reached` when coverage targets are unmet.
- All OpenAI clients are replaced by one experiment client with `max_retries=0` and usage recording. Request contents are unchanged.
- One source line is added to the final report.
- Crossref requests use a no-retry session with a per-URL cache. Production has no DataCite fallback, so none is used.
