# IA_PCOM7E_Group_B

University of Essex Intelligent Agents (IA_PCOM7E), Group B: an LLM-powered agent for preliminary academic literature exploration. It assists human research; its output is not a comprehensive systematic review or verified academic synthesis.

The controller coordinates input parsing, research planning, OpenAlex retrieval, screening and subquestion mapping, coverage and assessment, controlled search/plan revision, and report writing. Reports contain the evidence and execution record. Prompts, decision rules, API models and execution limits are defined in the source.

## Repository structure

```text
agent/                    Active agent package
  main.py                 Interactive entry point
  controller.py           Workflow and operational limits
  shared_state.py         Validated research/execution state
  planner.py              Research planning and revision
  openalex_retrieval.py    OpenAlex retrieval and CSV export
  screening_judge.py      Relevance screening and subquestion mapping
  assessment_judge.py     Research-level sufficiency and next actions
  api_usage.py            API usage and budget tracking
  input_parser.py         Research question and filter parsing
  report_write.py         Report formatting without LLM calls
evaluation/               Evaluation scripts and experiment support
  relevance_judge.py      Judge still used by evaluate_relevance
  sufficiency_judge.py    Judge still used by sufficiency experiments
  data/                   Preserved CSV/XLSX/JSON datasets and saved results
tests/                    Existing offline test and report scripts
archive/                  Superseded implementations retained for reference
reports/                  Generated reports and agent state (Git-ignored)
README.md
requirements.txt
.gitignore
.env.example
```

`archive/` contains the older assessment implementation, few-shot relevance judge and standalone subquestion mapping judge. None is imported by the active agent or current evaluation scripts. The older relevance and sufficiency judges remain in `evaluation/` because evaluation scripts still use them. The old `coverage.py` and superseded tests are archived; active coverage counts are calculated by the controller.

## Setup

Use Python 3.10+ (3.11 or 3.12 recommended). From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and copy with `Copy-Item .env.example .env`.

Set your own `OPENAI_API_KEY` in the root `.env`; `OPENALEX_API_KEY` is optional. Never commit real credentials. The agent loads the root `.env` through python-dotenv. Components that instantiate OpenAI clients during import require an API key even for some offline commands; a dummy key is sufficient when all API operations are mocked. The legacy relevance evaluator expects `OPENAI_API_KEY` in the process environment.

Dependencies include the OpenAI SDK, Pydantic, python-dotenv, requests, scikit-learn and openpyxl (workbook evaluations). No dependency installation is needed if your environment already has them.

## Run the agent

Adaptive assessment format 2 uses the baseline's structured categories (`claims`, `evidence_gaps`, `limitations`, `contradictions`, `recommendations`, cited `assessment`, and `evidence_sufficient`). One assessment call receives screened findings/gaps plus titles and abstracts, and performs a model self-check before synthesis. Nonempty abstracts are required; this is not independent verification and human source checking remains necessary. `assessment_results.assessment_format_version` is 2, with `assessment_status` equal to `completed`, `no_evidence`, `skipped_budget`, or `failed` after assessment processing. Unavailable assessments are reported explicitly instead of as empty findings. Historical unversioned or version-1 states retain their legacy renderer and do not require migration.

The assessment evaluators support format 2 and validate abstracts before any paid calls. Workbook outputs record the format version and assessment status alongside structured claim/citation fields. `--legacy-input` preserves prose abstracts and converts historical SQ IDs in memory; source workbooks and prior annotations remain unchanged. Sufficiency evaluation defaults to explicitly synthetic version-2 scenarios in `evaluation/evidence_scenarios_v2.json`; the original version-1 scenarios are preserved. Token-budget controls remain unchanged.

Run package commands from the repository root:

```bash
python -m agent.main
```

Enter a research question at the prompt. You may include a minimum citation count and publication year range. By default, minimum citations is zero and years are unrestricted.

For an exact question with explicit filters, skip the LLM input parser using:

```bash
python -m agent.main --structured-input --question "How do bedtime routines affect children's sleep?" --min-citations 5 --year-from 2015 --year-to 2026
```

The filter flags require `--structured-input`; omitted filters mean zero minimum citations and unrestricted years. This mode still runs the normal planner, retrieval, screening and assessment workflow, including their API calls. Natural-language parsing remains the default. Saved state runtime includes input parsing and controller execution, excluding time waiting for interactive input. Parser API usage remains outside the controller's request/token counters.

Review the CLI limits before a live run. Defaults in `agent/main.py` are `max_iterations=1`, `max_api_calls=20`, `max_tokens=15000`, and `max_results_per_query=3`. Override them with `--max-iterations`, `--max-api-calls`, `--max-tokens`, and `--max-results-per-query`. These are application safeguards checked between requests, not hard account spending limits; changing them can change cost and completeness. OpenAI calls require available API credits, and retrieval requires internet access.

The controller saves timestamped `reports/literature_report_*.txt` files. The entry point saves validated final state as `reports/research_state_<timestamp>.json`. Use `--reports-dir PATH` to change the entry point's state/snapshot output directory; the controller's normal report directory remains repository-root `reports/`.

Adaptive CLI runs automatically save `human_review_<timestamp>.csv` beside the final state and print its path. The state's `human_review_path` records that location. Completed format-2 assessments use the same 11 columns and item categories as baseline `human_review.csv`, including each statement's explicit citations and cited abstracts. Human scores, attribution judgments, supporting quotes, reviewer/date and notes remain blank. OpenAlex short IDs and URLs are matched for evidence lookup without changing the saved citation text. This deterministic export makes no API calls and does not verify claim support. Empty, skipped or failed assessments, and historical formats, do not generate invented review items.

Comparison runs additionally expose `adaptive/human_review.csv` alongside the baseline file and record the adaptive review path in `comparison.json`. A skipped/unavailable assessment produces headers only; check assessment status in the saved state. Existing adaptive review files are preserved to protect annotations; standalone runs use timestamped filenames. The existing sleep comparison and its manually created review file are not regenerated.

If input parsing, controller execution or final-state validation raises an exception, the entry point tries to save `failed_research_state_<timestamp>.json` and a matching incomplete `.txt` report. The JSON contains `state` (raw partial data with failed status) and `failure` (stage and exception type). Snapshots deliberately bypass final-state validation so invalid results can still be inspected. The original exception is re-raised. These snapshots are diagnostic artifacts, not automatic resume files. No exception messages, API credentials or HTTP headers are added to snapshots. Filesystem/report errors are reported without replacing the original failure.

Successful retrievals are retained as unscreened publications if a later request fails or the budget expires before screening. They do not count toward relevant-publication coverage until screened.

Requery requests include `target_diagnostics` for undercovered subquestions: `subquestion_id`, cumulative unique `retrieved_count`, `screened_count`, `relevant_count` (overall-question relevance score >=3), and `relevance_rate` (relevant/retrieved, as a fraction from 0 to 1). The rate is `null` for zero retrievals or incomplete screening, so unscreened papers are not interpreted as irrelevant. Associations identify which searches retrieved a publication; they do not prove it answers an individual subquestion. Final states preserve diagnostics for all subquestions in `retrieval_diagnostics`. The stopping threshold remains two relevant publications per subquestion.

Subquestion IDs use the exact lowercase format `subq1`, `subq2`, etc. The planner response schema enforces `^subq[1-9][0-9]*$`; its initial prompt requests consecutive IDs in order. Requery preserves the original IDs. Case/whitespace correction for query references remains available when it unambiguously matches a declared canonical ID, but different prefixes (`SQ1`/`sq1`) are not translated. Active examples, JSON fixtures and tests use the canonical prefix. Historical workbooks and saved results are preserved: old planner/assessment inputs with other prefixes require migration in a separate copy, updating subquestions, query mappings, targets, diagnostics and gap keys together before reuse. Historical result rows must not be silently relabelled or mixed with migrated inputs in a cached rerun.

The requery prompt asks for a different evidence angle or controlled relaxation of restrictive search wording, rather than cosmetic synonym substitutions. Counts are heuristics; the defining exposure and outcome, original question, subquestions and evidence eligibility remain fixed. No lexical-novelty rejection rule is added. Initial planning accepts 2–4 subquestions, using as few as needed for adequate coverage; screening and assessment prompts/schemas are unchanged.

Prior root-level `output.json` and `output.txt` snapshots remain preserved under `evaluation/data/`. Reports and new run snapshots are Git-ignored.

## Run the fixed-search baseline and adaptive agent

To run both workflows with one command and matching inputs:

```bash
python -m evaluation.run_comparison \
  --question "How does generative AI affect critical thinking among undergraduate students?" \
  --year-from 2020 --year-to 2026 \
  --output-dir reports/comparison_01
```

This command makes live API calls for both systems. It runs the adaptive agent first using structured input, then the baseline, without changing their judges. Defaults are 20 API calls, 15,000 tokens and 3 results per query **per workflow**, plus one adaptive iteration. Pass `--max-iterations 2` to allow adaptive requery. Other shared settings are `--min-citations`, `--year-from`, `--year-to`, `--max-api-calls`, `--max-tokens` and `--max-results-per-query`. Baseline-only options include repeated `--query`, `--max-queries`, `--max-selected` and `--max-output-tokens`.

Choose a new output directory for every comparison. `comparison.json` records the shared inputs, individual settings, code fingerprint, run statuses, usage and output paths; it is saved before running and updated after each workflow. Adaptive states and a copy of its completed draft report (`report.txt`) go under `adaptive/`; baseline artifacts go under `baseline/`. The controller also continues writing its normal report in root `reports/`. If the adaptive workflow raises an exception, the runner records its type and any saved failure snapshot, then still attempts the baseline. Ctrl+C stops the comparison and skips any workflow not yet started. Exit status is 1 for a failed workflow or incomplete baseline and 130 for interruption. Adaptive operational limits remain normal controller outcomes; check the manifest and assessment to judge completeness. The runner does not calculate quality metrics or make the two evidence-selection/synthesis methods identical.

The baseline has its own entry point. It uses fixed queries, selects the first eligible publications in query/provider order (up to eight), and produces a one-pass synthesis. It does not call the adaptive planner, screening judge or assessment judge. The adaptive workflow retains its existing judges and relevance-based assessment inputs.

Use the same exact question, publication filters and explicit limits for both runs. For example, run these commands from the repository root in the same terminal:

```bash
research_question="How does generative AI affect critical thinking among undergraduate students?"

python -m agent.main \
  --structured-input --question "$research_question" \
  --min-citations 0 --year-from 2020 --year-to 2026 \
  --max-results-per-query 3 --max-api-calls 20 --max-tokens 15000 \
  --reports-dir reports/comparison_01/adaptive

python -m agent.baseline \
  --question "$research_question" \
  --min-citations 0 --year-from 2020 --year-to 2026 \
  --max-results-per-query 3 --max-api-calls 20 --max-tokens 15000 \
  --output-dir reports/comparison_01/baseline
```

Both commands make live API calls and may incur charges. The limits above are explicit comparison settings, not changes to either system's defaults or hard spending caps. Equal limits do not imply equal actual usage. The baseline reserves one request for synthesis and checks an estimated input-token allowance before synthesis; it may stop without a synthesis if the token budget is too small. Inspect the saved status and failure metadata before interpreting any report.

Without `--query`, the baseline searches using the question as its single query. To supply several predefined searches, repeat `--query "search text"` (up to `--max-queries`, default four). That option limits supplied queries; it does not generate queries. Choose and record fixed queries before inspecting the adaptive results if comparing independent systems.

The baseline output directory must not already exist; use a new comparison directory for each run. It saves `state.json`, `evidence.json`, `evidence.csv`, `verification.json`, `report.md` and `human_review.csv`. A `synthesis_request.json` file is also saved when synthesis is attempted. The adaptive state goes under `reports/comparison_01/adaptive`; its literature report continues to go to the root `reports/` directory.

These runs compare complete workflows, including different evidence selection and synthesis methods. They do not isolate search quality. Baseline citation checks verify identifier membership, not whether a source supports a claim; use the report, saved abstracts and human-review CSV for qualitative review.

Shared retrieval retains its existing OpenAlex `has_abstract:true` filter. The baseline additionally retains any returned records whose reconstructed abstract is empty so it can document their exclusion. The adaptive workflow continues to discard those records by default.

OpenAlex HTTP-success responses are validated before publication data reaches either workflow. A valid `results: []` means an empty search. Invalid JSON, a missing/non-array `results` field, excess results, invalid work IDs/titles or malformed consumed metadata raise `OpenAlexResponseError`. The whole affected batch is rejected rather than silently dropping malformed records or passing a partial batch to the judges. Optional metadata may be missing/null, and extra API fields are ignored. Validation failures are not retried; they propagate into the normal failure snapshots, with error text limited to field names and result indices rather than response contents. HTTP timeouts/retries and per-attempt request accounting remain unchanged.

Offline baseline checks:

```bash
python -m pytest -q tests/test_baseline.py tests/test_openalex_retrieval.py
```

## Offline checks

With the existing development environment activated:

```bash
python -m pytest -q tests
```

The suite requires pytest and the project dependencies. `tests/conftest.py` supplies a dummy OpenAI key and blocks socket connections and DNS for each test. It does not require real API credentials or an internet connection. No dependencies are automatically installed by these checks.

Checks include:

- Unit and controller integration tests for planning, screening, assessment, retrieval, input handling and reporting.
- SDK-generated schemas for all four active API response models: input parsing, planning, screening and final assessment. These local checks require closed objects, complete required-field lists and resolvable local references; they are not a replacement for server validation.
- End-to-end runs through the real input parser, controller, API usage tracker, SDK JSON parsing, validators and report/state saving. Only HTTP responses are mocked with synthetic JSON; no agent stage is replaced with a prevalidated result.
- Coverage completion, targeted requery (including case-normalised IDs), duplicate retrieval, iteration/API/token limits and empty OpenAlex results.
- Rejection of unknown IDs, repeated queries, duplicate gaps, missing screening/assessment fields and malformed JSON, plus preservation of partial state after a retrieval HTTP error.
- Original exceptions still propagate even if saving partial progress fails.

The local transport tests use the HTTP client dependency already installed with the OpenAI SDK (`httpx2` or `httpx`). The schemas and parsing are exercised locally; model behavior, service availability and live API acceptance remain unverified until a separately approved live test.

## Evaluations

See [evaluation/README.md](evaluation/README.md) for current judge interfaces, workbook compatibility, preserved legacy benchmarks and runnable commands.

Validate current inputs without API calls:

```bash
python -m evaluation.evaluate_screening --validate
python -m evaluation.evaluate_screening_sample --input evaluation/data/screening_judge_deduplicated_76.xlsx --validate
python -m evaluation.evaluate_assessment --input archive/assessement_evaluation_sample.xlsx --rows 3 --legacy-input --validate
python -m evaluation.evaluate_evidence_sufficiency --validate
```

Current Screening Judge evaluations write relevance, key findings and per-subquestion gaps. Current Assessment Judge evaluations write semantic synthesis and evidence sufficiency; they do not predict controller actions. Existing labels/results are retained in separate columns and output files.

Assessment row 2 is incomplete: its mappings reference ten publications absent from the exported evidence. Fix that input before attempting a paid run for that row. Both supplied screening workbook layouts are supported.

Actual judge evaluations incur OpenAI API usage. Historical relevance and action-based sufficiency scripts are explicitly labelled legacy and retain their original methodology; their outputs should not be presented as current-judge performance.

## Limitations

The agent relies primarily on metadata and abstracts. Coverage is an operational indicator, not proof of comprehensive evidence. LLM judgements can be inaccurate, and execution limits can stop searches early. Reports require human verification; full synthesis and source verification remain outside the reporting scope.
