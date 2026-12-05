# Reorganisation validation

Validated locally on 8 November 2026 with the existing Python 3.12 environment. Local checkpoint: `0509ea8` (before moves). No dependencies were installed, no API requests were made, and nothing was pushed.

## File movements

All 44 moved files used `git mv`. No files were deleted. Existing report files remain on disk.

| Destination | Count | Original root filenames |
| --- | ---: | --- |
| `agent/` | 11 | `api_usage.py`, `assessment_judge.py`, `controller.py`, `coverage.py`, `input_parser.py`, `main.py`, `openalex_retrieval.py`, `planner.py`, `report_write.py`, `screening_judge.py`, `shared_state.py` |
| `evaluation/` | 11 | `evaluate_assessment.py`, `evaluate_relevance.py`, `evaluate_screening.py`, `evaluate_screening_sample.py`, `evaluate_sufficiency.py`, `evaluate_sufficiency_consolidated.py`, `evaluate_sufficiency_revise_plan.py`, `evaluate_sufficiency_test2.py`, `prepare_sufficiency_publications.py`, `relevance_judge.py`, `sufficiency_judge.py` |
| `tests/` | 3 | `test_assessment_mock.py`, `test_controller_mock.py`, `test_report_write.py` |
| `archive/` | 3 | `assessment-depracated.py`, `relevance_judge_few_shot.py`, `subquestion_mapping_judge.py` |
| `evaluation/data/` | 16 | `assessement_evaluation_sample.xlsx`, `assessement_evaluation_sample_assessed.xlsx`, `mock_assessment_responses.json`, `openalex_publications.csv`, `output.json`, `output.txt`, `relevance-test-1-results.csv`, `relevance-test-1.csv`, `relevance-test-2-results.csv`, `relevance-test-3-fewshots.results.csv`, `relevance-test-3-zeroshots.results.csv`, `relevance-test-3.csv`, `screening_judge_annotation.xlsx`, `screening_judge_deduplicated_76.xlsx`, `screening_judge_deduplicated_76_results.xlsx`, `sufficiency_candidate_publications.csv` |

## Imports and paths

- Active imports now use `agent.*`, including `agent.coverage` (avoids importing the unrelated coverage library).
- Evaluation scripts import active components from `agent.*` and experimental judges from `evaluation.*`. Archived implementations import active shared helpers from `agent.*`.
- Test imports and mock patch targets use package-qualified names. JSON fixtures and the report snapshot resolve under `evaluation/data/` using the test file location.
- New agent state and reports resolve under repository-root `reports/`. Fixed evaluation CSV input/output paths resolve under `evaluation/data/`. Workbook CLI arguments remain explicit paths relative to the working directory.
- Package markers were added to agent, evaluation, tests and archive. Entry commands and documentation use `python -m`.
- `openpyxl` was already used by workbook scripts and present locally; it is now declared in requirements. No API configuration was changed.

## Checks and results

- Compilation passed for all packages, and `git diff --check` passed.
- All import specifications resolved across 32 Python files. All active components and evaluation/archive support implementations imported successfully. Executable evaluation modules were checked without triggering their API calls.
- All 16 datasets and saved results remain byte-identical to the pre-move checkpoint. Existing generated reports also remain byte-identical. All five XLSX workbooks opened successfully.
- Prompt/instruction assignments and API model, temperature and limit arguments match the checkpoint across all moved Python files.
- Assessment workbook scenario listing succeeded with the moved XLSX; synthetic screening scenario listing and workbook screening help succeeded.
- The existing report smoke script succeeded using the moved output snapshot.
- The existing unittest suite ran before and after reorganisation: 5 test methods, 8 errors (four assessment subtests plus four controller methods), zero assertion failures. Every error is the same missing `synthesised_findings_gaps` fixture field. Fixture contents and schemas are preserved.
- The `agent.main` module completed an offline execution using the real parser, planner, controller, screening, assessment, report generation and state validation. Only external service boundaries and terminal input were mocked. It read input, searched synthetic publications, screened, assessed, refined and stopped, then wrote `reports/output.json`, `reports/output.txt` and a timestamped report. Network connections were blocked throughout.
- Installed SDK `client.beta.chat.completions.parse` is available. No unresolved imports or missing installed dependencies were found.

Generated test and smoke logs are in ignored `reports/validation/`. The smoke test's generated state uses synthetic publications.

## Outstanding baseline issues and validation limits

1. The preserved mock assessment fixture lacks the required `synthesised_findings_gaps` field in both mock responses and expected assessments. Existing tests cannot pass until fixtures are updated to the current schema. No fixture data or agent decision logic was changed in this reorganisation.
2. **Fixed after the reported live-run failure:** the controller now uses the schema's existing `evidence_sufficient` status when assessment decides to stop. Report formatting recognises this status while retaining compatibility with historical saved statuses. The new offline regression `tests.test_controller_stop` exercises actual controller/assessment stop routing, report formatting, final state validation and JSON round-trip with external calls mocked. It passes with network access blocked. Prompts and stop decision rules are unchanged.
3. Live OpenAI/OpenAlex behavior and evaluation quality were not tested. No paid calls are required to validate the package moves, and none were made. Live runs require user approval for paid API testing.


## Follow-up cross-file audit

After the stop-status fix, a network-blocked local audit checked all 33 Python files: syntax/compilation, 145 imports/imported symbols, all 6 mock targets, and 22 direct calls to imported project functions (argument signatures). No unresolved cross-file references were found.

All 16 evaluation data/result files were readable. Fixed relevance CSV paths, both JSON fixture loaders and the saved-report input resolved. Assessment workbook listing, screening scenario listing, CLI help and documented package execution commands passed. Three stale evaluation docstrings were corrected to describe repository-root package execution.

The full suite still reports the same 8 missing-field errors across 6 test methods; no import/path errors occurred, and the stop-path regression passes. Logs: `reports/validation/link_audit_tests.txt`. No live API calls were made. API-based evaluator bodies were inspected statically rather than executed against live services.


## Offline end-to-end hardening (9 November 2026)

Added network-blocked end-to-end tests that use the real OpenAI SDK parser with locally supplied HTTP JSON, plus schema checks for every active API response model. The test suite no longer replaces `agent.planner` in the module registry during collection. Controller/final-state failures now preserve partial diagnostic JSON and reports; successful retrievals survive interruption before screening. Snapshots contain raw state and exception type/stage, and do not resume automatically. Prompts, model selection and existing research decision rules are unchanged.

Run current checks with `python -m pytest -q tests`. This section supersedes historical baseline failure counts above; those counts describe earlier versions. No paid API or live OpenAlex calls are made by these tests. Live service behavior still requires a separately approved smoke run.


## Approved live smoke test (9 November 2026)

Executed one live run for sleeping habits in children aged 1–3, minimum five citations, 2015–2026, with `--max-iterations 1 --max-api-calls 8 --max-tokens 4000 --max-results-per-query 2`. The initial sandbox attempt could not resolve the API host; the same command was run with approved network access.

The live run exited successfully with `operational_limit_reached`: four OpenAlex queries returned eight publications; all eight were screened, five scored relevant. Controller-tracked usage was seven API calls and 6,246 OpenAI tokens (input parsing is outside these counts). The 4,000-token threshold was exceeded by the last response because it is checked between requests. Post-loop synthesis was skipped for budget exhaustion, so live assessment acceptance remains unverified. No additional paid run was attempted.

The saved state passed `ResearchState` validation, and its draft report exactly matched `reports/literature_report_20261109_220607.txt`. State: `reports/live_smoke/research_state_20261109_220607_308044.json`. Generated outputs remain Git-ignored.
