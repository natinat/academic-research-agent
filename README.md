# Final Submision of Academic Assignment: Adaptive Agent for Academic Research

University of Essex Intelligent Agents (IA_PCOM7E), Group B: an LLM-powered agent for preliminary academic literature exploration. It assists human research; its output is not a comprehensive systematic review or verified academic synthesis.

The Planner extracts the topics, explicit constraints, and required evidence from the original question. The Screening Judge assesses publications against those fixed criteria. After retrieval, the Assessment Judge synthesises the relevant publications and the CLI saves the assessment and draft report in the run state.

## Repository structure

```text
agent/                    Active agent package
  main.py                 Interactive entry point
  controller.py           Workflow and operational limits
  shared_state.py         Validated research/execution state
  planner.py              Research question analysis and single-query formulation
  openalex_retrieval.py    OpenAlex retrieval and CSV export
  screening_judge.py      Publication screening against fixed research criteria
  publication_validator.py  Metadata validation and screening eligibility
  controller_policy.py    Topic coverage, retrieval metrics, and strategy rules
  assessment_judge.py     Research-level sufficiency and next actions
  api_usage.py            API usage and budget tracking
  input_parser.py         Research question and filter parsing
  report_write.py         Report formatting without LLM calls
evaluation/               Evaluation scripts and experiment support
  relevance_judge.py      Judge still used by evaluate_relevance
  sufficiency_judge.py    Judge still used by sufficiency experiments
  data/                   Preserved CSV/XLSX/JSON datasets and saved results
tests/                    Existing offline test and report scripts
archive/                  Historical workflows and evaluations
reports/                  Generated reports and agent state (Git-ignored)
README.md
requirements.txt
.gitignore
.env.example
```

`archive/` contains the historical workflow modules, retired judges, and earlier evaluation scripts. Historical evaluation commands import their judges from there. The active Planner continues to export `ResearchPlan`, `SearchQuery`, and `Subquestion` from the archived Planner for compatibility. The historical workflow entry point is `python -m archive.legacy_main`.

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

Run package commands from the repository root:

```bash
python -m agent.main
```

For an exact research question and explicit filters, skip the LLM input parser:

```bash
python -m agent.main --structured-input --question "How do bedtime routines affect children's sleep?" --year-from 2015 --work-type article --max-iterations 3
```

The citation and year flags require structured input. Main-agent searches exclude editorials, letters, errata, other works, paratexts, and retraction notices. Repeat `--work-type` to restrict the remaining types. This optional allowlist runs on the returned OpenAlex page and keeps records whose type is unknown. The agent shares one budget across input parsing, question analysis, query formulation, retrieval, and screening. The Planner uses GPT-6 Luna for question analysis and defaults to it for Q2 formulation, with reasoning effort `none`, temperature 0, and the standard tier. The Controller records question analysis usage under `execution.planner_analysis_usage`. Override the Q2 model with `PLANNER_MODEL` or `--planner-model`.

The CLI and Controller default to three retrieval iterations, 20 API calls, 100,000 tokens, and an OpenAlex page size of 10. Change these with `--max-iterations`, `--max-api-calls`, `--max-tokens`, and `--openalex-page-size`. Each topic, explicit constraint and required evidence criterion needs one confirmed `Yes` from a screened publication. Different publications can satisfy different criteria. The CLI still accepts the legacy percentage settings, but they do not control when retrieval stops.

The controller searches with the original question verbatim (Q0) without a Planner API call, then uses Q2 phrase search for any requery. Every main-agent search uses OpenAlex's English-language filter (`language:en`). Coverage fractions use distinct publications with current assessments. For Q2, the Planner receives the unchanged question, fixed topics and constraints, required evidence, structured coverage diagnostics, and previous queries. The Planner uses the Controller's threshold flags to focus on underrepresented topics, required constraints, or the relationship or outcome sought while retaining the original terms and scope.

Retrieval stops for sufficient coverage when every applicable individual target passes. A duplicate Q2 query also ends retrieval. Use `--max-iterations` to allow follow-up searches within the API and token limits.

The `criterion-coverage-v5` policy derives relevance from criterion assessments. Each question has one or more topics, zero or more constraints and exactly one required evidence criterion (`E1`). A publication's constraint matches are summarised as an alignment:

| Alignment | Definition |
| --- | --- |
| All | All criteria return Yes. |
| Partial | At least one criterion returns Yes, with remaining criteria returning No or Unknown. |
| Unknown | No criterion returns Yes and at least one returns Unknown. |
| None | All criteria return No. |

| Topic matches | Constraint alignment | Evidence match | Category | Score |
| --- | --- | --- | --- | --- |
| At least one | All / No constraints | Yes | Fully relevant | 2 |
| At least one | Partial / None / Unknown | Yes | Partially relevant | 1 |
| At least one | Any | Unknown | Partially relevant | 1 |
| At least one | Any | No | Not relevant | 0 |
| None | Any | Any | Not relevant | 0 |

- **2 – Fully relevant:** the required evidence and all applicable constraints are confirmed, with at least one topic match.
- **1 – Partially relevant:** the required evidence is confirmed but constraints are not fully satisfied, or the evidence status is Unknown.
- **0 – Not relevant:** no confirmed topic match, or the required evidence explicitly mismatches.

Scores of 1 or higher count as relevant by default. Use `--min-relevance-score` (0, 1 or 2) to change the cutoff for binary metrics and downstream publication selection; 2 keeps only fully relevant publications. Coverage and retrieval stopping use the individual criterion matches and their coverage thresholds. Iteration and cumulative metrics include category counts, score counts, the mean score among assessed publications, counts of relevant, newly relevant and fully relevant publications (`highly_relevant_publications`), and the relevance rate. Earlier saved executions retain their original diagnostics and scores, including the five-level scale (5 to 1) and default minimum of 3 used by `criterion-coverage-v4`.

The CLI saves each run in `reports/` or `--reports-dir PATH` as `research_state_<UTC start timestamp>_<run_id>.json`. The timestamp uses the fixed-width UTC format `YYYYMMDDTHHMMSSffffffZ` with six digits for microseconds, so filenames sort by run start time. A unique UUID distinguishes runs even when their timestamps match.

The state records `run_id` and `run_started_at` before input parsing. When the Controller produces a draft, `draft_report_metadata` records its UUID (`report_id`), stage (`draft`), UTC generation time (`report_generated_at`) and SHA-256 digest (`report_sha256`) of the exact UTF-8 Markdown stored in `draft_report`. Input parsing failures retain the run details without a draft. Older saved states remain readable without these fields.

The CLI saves partial state on execution failures and budget stops. The state includes the collection reason, search and screening history, assessment status and the Markdown draft. The Assessment Judge uses the same run budget as retrieval and receives the relevant publications and final coverage snapshot. Assessment usage is recorded separately from the retrieval metrics shown in the report.

The final Markdown and HTML reports list cited works under **References** and other publications that passed screening for relevance under **Bibliography**. Citations used only in internal assessments do not count as report citations. The verification summary shows Crossref matches, conflicts and unresolved lookups separately for each list. Both lists share a 15-second lookup budget and one lookup per unique DOI, with key findings first, then other citations, then uncited works.

Prior root-level `output.json` and `output.txt` snapshots remain preserved under `evaluation/data/`. Reports and new run snapshots are Git-ignored.

## Run the fixed-search baseline and adaptive agent

To run both workflows with one command and matching inputs:

```bash
python -m evaluation.run_comparison \
  --question "How does generative AI affect critical thinking among undergraduate students?" \
  --year-from 2020 --year-to 2026 \
  --output-dir reports/comparison_01
```

This command makes live API calls for both systems. It runs the current adaptive agent first using structured input, then the baseline. Defaults are 20 API calls, 100,000 tokens and an OpenAlex page size of 10 **per workflow**, plus three adaptive iterations. Pass `--max-iterations` to override the adaptive iteration limit. Other shared settings are `--min-citations`, `--year-from`, `--year-to`, `--max-api-calls`, `--max-tokens` and `--openalex-page-size`. Baseline-only options include repeated `--query`, `--max-queries`, `--max-selected` and `--max-output-tokens`.

Choose a new output directory for every comparison. `comparison.json` records the shared inputs, individual settings, code fingerprint, run statuses, usage and output paths; it is saved before running and updated after each workflow. The adaptive state, linked `report.md` and claim-level `human_review.csv` go under `adaptive/`. Baseline artifacts go under `baseline/`. If the adaptive workflow raises an exception, the runner records its type and any saved failure snapshot, then still attempts the baseline. Ctrl+C stops the comparison and skips any workflow not yet started. Exit status is 1 for a failed workflow or incomplete baseline and 130 for interruption. Adaptive operational limits remain normal controller outcomes; check the manifest and assessment to judge completeness. The runner does not calculate quality metrics or make the two evidence-selection/synthesis methods identical.

The baseline has its own entry point. It uses fixed queries, selects the first eligible publications in query/provider order (up to eight), and produces a one-pass synthesis. It does not call the adaptive planner, screening judge or assessment judge. The adaptive workflow retains its existing judges and relevance-based assessment inputs.

Use the same exact question, publication filters and explicit limits for both runs. For example, run these commands from the repository root in the same terminal:

```bash
research_question="How does generative AI affect critical thinking among undergraduate students?"

python -m agent.main \
  --structured-input --question "$research_question" \
  --min-citations 0 --year-from 2020 --year-to 2026 \
  --openalex-page-size 3 --max-api-calls 20 --max-tokens 15000 \
  --reports-dir reports/comparison_01/adaptive

python -m agent.baseline \
  --question "$research_question" \
  --min-citations 0 --year-from 2020 --year-to 2026 \
  --openalex-page-size 3 --max-api-calls 20 --max-tokens 15000 \
  --output-dir reports/comparison_01/baseline
```

Both commands make live API calls and may incur charges. The limits above are explicit comparison settings, not changes to either system's defaults or hard spending caps. Equal limits do not imply equal actual usage. The baseline reserves one request for synthesis and checks an estimated input-token allowance before synthesis; it may stop without a synthesis if the token budget is too small. Inspect the saved status and failure metadata before interpreting any report.

Without `--query`, the baseline searches using the question as its single query. To supply several predefined searches, repeat `--query "search text"` (up to `--max-queries`, default four). That option limits supplied queries; it does not generate queries. Choose and record fixed queries before inspecting the adaptive results if comparing independent systems.

The baseline output directory must not already exist; use a new comparison directory for each run. It saves `state.json`, `evidence.json`, `evidence.csv`, `verification.json`, `report.md` and `human_review.csv`. A `synthesis_request.json` file is also saved when synthesis is attempted. The standalone adaptive command saves the draft report inside the state JSON under `reports/comparison_01/adaptive`.

These runs compare complete workflows, including different evidence selection and synthesis methods. They do not isolate search quality. Baseline citation checks verify identifier membership, not whether a source supports a claim; use the report, saved abstracts and human-review CSV for qualitative review.

The baseline uses OpenAlex's `has_abstract:true` filter and records exclusions for works with an empty reconstructed abstract. The current adaptive agent applies its own English-language and publication-type filters and can screen title-only records.

OpenAlex HTTP-success responses are validated before publication data reaches either workflow. A valid `results: []` means an empty search. Invalid JSON, a missing/non-array `results` field, excess results, invalid work IDs/titles or malformed consumed metadata raise `OpenAlexResponseError`. The whole affected batch is rejected rather than silently dropping malformed records or passing a partial batch to the judges. Optional metadata may be missing/null, and extra API fields are ignored. Validation failures are not retried; they propagate into the normal failure snapshots, with error text limited to field names and result indices rather than response contents. HTTP timeouts/retries and per-attempt request accounting remain unchanged.

Offline baseline checks:

```bash
python -m pytest -q tests/test_baseline.py tests/test_openalex_retrieval.py
```

## Offline checks

With the existing development environment activated:

```bash
python -m pytest -q
```

The default suite discovers tests in `tests/` and `agent/Experiments/`. Run `python -m pytest -q archive/legacy_tests` for the historical workflow regressions. Both suites require pytest and the project dependencies. `tests/conftest.py` supplies a dummy OpenAI key and blocks socket connections and DNS for each test. It does not require real API credentials or an internet connection. No dependencies are automatically installed by these checks.

Checks include:

- Unit and controller integration tests for planning, screening, assessment, retrieval, input handling and reporting.
- SDK-generated response schemas for input parsing, query formulation, screening and assessment. These local checks require closed objects, complete required-field lists and resolvable local references.
- Current CLI and Controller tests use local fixtures to verify saved-state and report generation. The archived end-to-end suite exercises SDK parsing through mocked HTTP responses.
- Coverage completion, targeted requery (including case-normalised IDs), duplicate retrieval, iteration/API/token limits and empty OpenAlex results.
- Rejection of unknown IDs, repeated queries, duplicate gaps, missing screening/assessment fields and malformed JSON, plus preservation of partial state after a retrieval HTTP error.

The local transport tests use the HTTP client dependency already installed with the OpenAI SDK (`httpx2` or `httpx`). The schemas and parsing are exercised locally; model behavior, service availability and live API acceptance remain unverified until a separately approved live test.

## Evaluations

See [evaluation/README.md](evaluation/README.md) for current judge interfaces, workbook compatibility, preserved legacy benchmarks and runnable commands.

Validate current inputs without API calls:

```bash
python -m evaluation.evaluate_criterion_planner --validate
python -m evaluation.evaluate_topic_screening benchmark --validate
python -m evaluation.evaluate_assessment --input evaluation/data/assessment_evaluation_template_v3.xlsx --validate
python -m evaluation.evaluate_evidence_sufficiency --validate
```

The [current Screening Judge benchmark](evaluation/README.md#criterion-based-screening-evaluation) uses fixed topics and constraints. It records relevance, findings, publication gaps, topic assignments, mismatches, constraint assessments, and methodology. The workbook-based screening evaluators are available under `archive.legacy_evaluation`. Assessment Judge evaluations write semantic synthesis and evidence sufficiency. Existing labels and results stay in their original files.

Actual judge evaluations incur OpenAI API usage. Historical relevance and action-based sufficiency scripts are explicitly labelled legacy and retain their original methodology; their outputs should not be presented as current-judge performance.

## Limitations

The agent relies primarily on metadata and abstracts. Coverage is an operational indicator, not proof of comprehensive evidence. LLM judgements can be inaccurate, and execution limits can stop searches early. Reports require human verification; full synthesis and source verification remain outside the reporting scope.
