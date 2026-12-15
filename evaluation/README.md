# Judge evaluations

The active Planner, Screening Judge and Assessment Judge default to GPT-6 Luna. Their current evaluations use fixed topics, constraints and required evidence. Historical subquestion workbooks, fixtures and results remain available for reproducing earlier evaluations.

Run package commands from the repository root. `--list`/`--validate` commands below do not call APIs. Actual judge evaluations call OpenAI and require your own key; they are not run automatically by tests.

## Current judge interfaces

| Evaluator | Component | Inputs and outputs |
| --- | --- | --- |
| `evaluate_criterion_planner` | Production Planner | Question analysis, verbatim Q0, Q2 with fixed criteria and coverage gaps, and blank semantic review fields. |
| `evaluate_topic_screening` | Production Screening Judge | Fixed topics, constraints, required evidence and validator-assigned screening bases. Exports blind annotations and compares model statuses with labelled cases. |
| `evaluate_assessment` | Current Assessment Judge | Format-3 workbook inputs, cited synthesis and blank human review fields. |
| `evaluate_evidence_sufficiency` | Current Assessment Judge | Criterion JSON scenarios or saved Controller state, with structured synthesis and usage. |
| `run_comparison` | Current agent and fixed-search baseline | Matched inputs, separate outputs and claim-level human review. |
| [Offline report verification](offline%20report%20verification/README.md) | Saved final Markdown | Digest validation, reproducible sampling, optional saved judge results and blinded human evaluation. |

The current Assessment Judge returns criterion and treatment-type assessments, a cited executive summary, a sufficiency verdict, findings, strengths, limitations, gaps, consistency and recommendations. Coverage represents the screened set. Qualitative synthesis uses the relevant subset.

## What counts as coverage

The active Controller requires one confirmed `Yes` from a screened publication for **each** topic, explicit constraint and required evidence criterion. Neither `No` nor `Unknown` counts. A criterion with one match in ten passes. The rate is reported for context. Q2 targets criteria with zero matches, subject to the remaining retrieval budget and query rules.

Different publications can satisfy different targets. Joint coverage counts unique publications with a confirmed match on every criterion. The Assessment Judge separately decides whether the relevant evidence supports a qualified answer. By default, the Controller selects publications scoring at least 3 on its 1–5 relevance scale.

The [previous percentage-based inputs](data/legacy_percentage/) are preserved for historical comparisons. Use the original evaluator revision for those Planner scenarios. Saved-state assessment replay uses the coverage snapshot from the original run, including historical thresholds.

## Criterion-based screening evaluation

The production Screening Judge uses GPT-6 Luna with reasoning effort `medium` and the standard service tier. It omits the temperature parameter, which the API rejects with this configuration.

Use the [criterion annotation template](data/screening_topic_annotation_template.csv) or export a blind CSV from saved state. The CSV and model results use the same fixed topics, constraints, required evidence, and validator-assigned screening basis. To supply reviewed criteria explicitly, pass `--analysis fixed_analysis.json` to both commands. Include the exact `research_question`, `topics`, `constraints`, and `required_evidence`. Use an empty constraints list when applicable.

```bash
# Offline. Populates publication context and leaves all human fields blank.
python -m evaluation.evaluate_topic_screening template --state reports/research_state.json --output reports/screening_annotations_v2.csv

# Paid. Reuses the saved publications and fixed inputs, with no new retrieval or question analysis.
python -m evaluation.evaluate_topic_screening screen --state reports/research_state.json --output reports/screening_judge_v2.json
```

Record each topic and constraint in `human_topic_matches` and `human_constraint_matches` as a JSON list of objects with `criterion_id`, `status`, and `justification`. Use one object with the same fields for `human_evidence_match`. Use `Yes`, `No`, or `Unknown` independently for each criterion. Record only explicitly supported methodology. Ground up to three findings and two publication gaps in the available abstract, distinguishing reported limitations from information missing relative to the question. Title-only records leave findings and gaps empty. Samples with historical criteria lacking required evidence still use the earlier annotation columns.

The separate paid `analyze-question` mode uses the Planner and saves the question, proposed topics, constraints, and required evidence for review. Each mode requires a new output file. Compare publication judgments using `publication_id`.

Live `screen` requires fixed topics, constraints, and a required-evidence description. For historical states that lack those criteria, supply them with `--analysis` before screening. Offline `template` still exports the historical annotation columns for samples with no required evidence. Use `--batch-size N` with `screen` or `benchmark --live` to set the maximum publications per batch. The default is four.

The [synthetic benchmark](criterion_screening_scenarios.json) covers positive, negative and null findings, a study protocol without results, partial age overlap, a geographical mismatch, and title-only, abstract-only and unassessable records. Benchmark reports compare statuses per criterion ID and aggregate agreement by criterion type. Missing or invalid responses are listed separately. Review extract quality and justifications against the text; status agreement is limited to these synthetic cases.

```bash
python -m evaluation.evaluate_topic_screening benchmark --validate
python -m evaluation.evaluate_topic_screening benchmark --results reports/screening_saved.json --output reports/screening_offline_benchmark.json
# Paid. Runs only screening on the synthetic metadata.
python -m evaluation.evaluate_topic_screening benchmark --live --output reports/screening_benchmark.json
```

Saved benchmark results must use the exact benchmark question and criteria and be in the Screening Judge report format with the `publications` array. Use `--input` to supply a different labelled synthetic fixture.

## Production Planner evaluation

```bash
python -m evaluation.evaluate_criterion_planner --validate
python -m evaluation.evaluate_criterion_planner --responses saved_planner_responses.json --output reports/criterion_planner_offline.json
# Paid. Question analysis and each selected Q2 case use one Planner call apiece.
python -m evaluation.evaluate_criterion_planner --live --output reports/criterion_planner_live.json
```

The [Planner scenarios](criterion_planner_scenarios.json) exercise question analysis, verbatim Q0, and Q2 with separate topic, constraint, and evidence coverage gaps. Q2 uses fixed reviewed analysis, synthetic coverage counts, and search history. The supplied counts describe confirmed matches; remaining assessments represent unknown matches. Select an individual case with `--case NAME`. A saved response file maps case names to analysis objects or `QueryPlan` objects. Reports preserve the exact requests, outputs, and structural validation outcomes and leave the semantic ratings blank. Apply the review rubric to question analysis and Q2 outputs. [Planner rubric](planner_rubric.md)

## Current Assessment Judge evaluation

Use the [format-3 workbook template](data/assessment_evaluation_template_v3.xlsx) or the [JSON scenarios](evidence_scenarios_v3.json). Both contain the same six synthetic cases. The workbook leaves model outputs and human ratings blank. Each case supplies only the publications the Controller would select: those with a matched topic whose required evidence is not explicitly mismatched. A complete live run makes four judge calls, because `no_evidence` and `coverage_with_evidence_gaps` have no selected publications and skip assessment. In `coverage_with_evidence_gaps`, the screened pilots match the topic and constraint but not the required evidence, so coverage shows the evidence gap without any publication reaching synthesis.

Compare rows 6 and 7. Both meet every operational target with identical criterion counts. In `individual_targets_without_joint_evidence`, the academic benchmark measures only speed, so it is not selected; the selected accuracy comparison uses an unspecified collection and is partially relevant. In `one_direct_benchmark`, the selected academic study itself compares precision and recall and is fully relevant. The expected sufficiency judgments differ. These hypotheses guide review and are excluded from judge inputs.

```bash
python -m evaluation.evaluate_assessment --input evaluation/data/assessment_evaluation_template_v3.xlsx --validate
python -m evaluation.evaluate_evidence_sufficiency --validate
python -m evaluation.evaluate_evidence_sufficiency --state reports/research_state.json --validate

python -m evaluation.evaluate_assessment --input evaluation/data/assessment_evaluation_template_v3.xlsx --live --output reports/assessment_v3.xlsx
python -m evaluation.evaluate_evidence_sufficiency --live --output reports/sufficiency_v3.json
python -m evaluation.evaluate_evidence_sufficiency --state reports/research_state.json --live --output reports/assessment_replay.json
```

Workbook inputs use `research_question`, `scenario_description`, `analysis`, `coverage`, and `publications`. The last three cells contain JSON. Supply the original fixed criteria, the final Controller coverage snapshot, and the selected publication records with `is_relevant: true`, screening basis and all criterion assessments. Coverage may include more publications than the relevant subset. Title-only records must have empty findings and gaps. Use `--rows` to select workbook rows or `--case` to select JSON scenarios. The JSON runner also accepts a single input object with `research_question`, `analysis`, `coverage`, and `publications`.

Both tools validate all selected inputs before live calls, preserve exact criterion and publication IDs, and check returned references. Empty evidence is recorded as `no_evidence` without a model call. Live outputs go to a new file, preserve human annotations, and record the model, usage, status and synthesis. Use the supplied abstracts to assess claim support and the sufficiency verdict manually. The synthetic hypotheses are review aids.

## Final report evaluation and comparisons

The comparison runner checks the SHA-256 digest of the adaptive final Markdown before copying its exact UTF-8 bytes to `adaptive/report.md`. This preserves corrections, relative state links, verification outcomes, References and Bibliography. The adaptive record in `comparison.json` includes the run ID, final report ID, stage and digest. A digest mismatch fails the adaptive comparison. Older draft-only snapshots are labelled `draft`. The claim-level CSV is derived from the assessment. Use the offline workbook to evaluate the statements actually displayed in the final report.

```bash
python "evaluation/offline report verification/export_batch.py" reports/my_run/research_state_*.json --output reports/review/batch.xlsx --seed 42
python -m pytest -q "evaluation/offline report verification"
```

The exporter prepares joint groundedness and per-publication attribution checks, plus human-only synthesis review. It can import saved LLM judgments and produces a separate blinded copy. It makes no live calls. Default `python -m pytest -q` discovery includes these tests.

## Historical evaluations

The [historical evaluation commands](../archive/legacy_evaluation/) retain their subquestion or format-2 contracts. They use the original workbooks and labels.

```bash
python -m archive.legacy_evaluation.evaluate_planner --validate
python -m archive.legacy_evaluation.evaluate_screening --validate
python -m archive.legacy_evaluation.evaluate_screening_sample --input evaluation/data/screening_judge_deduplicated_76.xlsx --validate
python -m archive.legacy_evaluation.evaluate_legacy_assessment --input evaluation/data/assessment_evaluation_template_v2.xlsx --tab Example --rows 2 --validate
python -m archive.legacy_evaluation.evaluate_legacy_assessment --input archive/assessement_evaluation_sample.xlsx --rows 3 --legacy-input --validate
```

The archived prose workbook's row 2 is missing mapped publications and fails preflight. Use the historical adapter with complete exported evidence when reproducing that evaluation.

### Historical subquestion Planner evaluation

`evaluate_planner.py` uses six fixed requests in `planner_scenarios.json`: three initial planning cases (literature exploration, child sleep and financial fraud) and three requery cases (one, several and all existing targets). Review guidance is separate from the request sent to the planner; it is not a gold-standard answer or an extra model prompt.

Requery cases are dependent evaluations. JSON scenarios declare `depends_on`; workbook rows can use an optional `original_case` column. Existing `RUNn_requery` rows link to `RUNn_original` automatically. For older differently named templates, a unique initial case with the exact same RQ can supply the link; ambiguous/missing links are rejected before calls. Original and dependent requests must have identical research questions.

The original runs first. An accepted original result supplies the requery's complete subquestions (same IDs, wording and order) and full generated query history. The evaluator does not call OpenAlex; this history represents searches that an initial research iteration would execute. Supplied reference history is never substituted for the original's actual generated queries. Narrow/broad rows remain independent initial cases.

Workbook `targets_json` values refer to the reference questions in `existing_subquestions_json`. For a subset, each intended question must match exactly after case/whitespace normalisation to one actual original question; a matching ID alone is insufficient when its wording/topic differs. All-reference-question targets mean all actual original subquestions, even if their decomposition differs. Ambiguous/missing topic matches produce `skipped` with an explanation in the existing `error_type` column, not a guessed ID/positional remap.

The default six-case JSON configuration instead declares `target_positions` explicitly: `[2]`, `[1, 3]` or `"all"`. These are simulated undercoverage positions in the generated original plan, not fixed research-topic labels. The default configuration contains no predefined requery subquestions or search histories. Positions are used only when explicitly configured; they are never a fallback for workbook topic mismatches.

Selecting a requery with `--case` also selects its original, so a single dependent case can require two planner calls. Validation/listing explains the dependency without calling APIs. Original validation failures skip dependent calls. A service error stops further paid calls and marks remaining cases skipped. Acceptance rates count attempted cases; skips remain visible in status counts without being counted as calls or quality scores.

Results retain the existing JSON structure and workbook column names. In the output copy, the requery's `targets_json`, `existing_subquestions_json` and `queries_already_run_json` show the resolved inputs actually used. Human annotation columns and source workbooks remain unchanged.

The earlier 16-case output is historical and is not rewritten. The initial audit found RUN1/RUN4 ID/context mismatches and a RUN3 cultural-practices versus screen-time mismatch. The intended sample targets have since been explicitly confirmed: second SQ for RUN1, first/third for RUN2, fourth for RUN3, and all four for RUN4. `workbook_requery_targets` in `planner_scenarios.json` records these sample-specific positions and takes precedence over the outdated reference wording in those four workbook rows. Other workbook cases retain strict question matching unless explicitly configured.

To regenerate only the requeries, reuse the populated initial results:

```bash
python -m archive.legacy_evaluation.evaluate_planner --input evaluation/data/planner_evaluation_sample_evaluated.xlsx --reuse-initial-results evaluation/data/planner_evaluation_sample_evaluated.json --validate
python -m archive.legacy_evaluation.evaluate_planner --input evaluation/data/planner_evaluation_sample_evaluated.xlsx --reuse-initial-results evaluation/data/planner_evaluation_sample_evaluated.json --output evaluation/data/planner_evaluation_sample_requery_evaluated.xlsx
```

The second command makes four paid planner calls and requires approval before execution. It makes no initial-planning calls. Cached initial requests and plans are revalidated, and the workbook must agree with its previous JSON results. Initial/narrow/broad rows and their original JSON outcomes are carried over unchanged. The separate output contains updated requery inputs/results and a `Requery rerun metrics` sheet; its aggregate summary includes the reused initial outcomes. The previous files are not overwritten. Human review annotations are retained; review any old requery quality notes against the newly generated plans. `--reuse-initial-results` is not combined with `--case` or `--plans`.


Offline scenario validation:

```bash
python -m archive.legacy_evaluation.evaluate_planner --validate
```

Planner workbooks are also supported directly. For your filled sample:

```bash
python -m archive.legacy_evaluation.evaluate_planner --input evaluation/data/planner_evaluation_sample.xlsx --validate
```

After approval for paid calls:

```bash
python -m archive.legacy_evaluation.evaluate_planner --input evaluation/data/planner_evaluation_sample.xlsx --output evaluation/data/planner_evaluation_sample_evaluated.xlsx
```

The evaluator reads only the request columns from `Planner evaluation` (or `--tab`): `case_name`, `mode`, `original_research_question`, plus the JSON-list fields `targets_json`, `existing_subquestions_json`, `queries_already_run_json` and local `review_focus_json`. It preflights all cases before calls. Human annotations and rubric sheets are not sent to the planner.

XLSX output preserves the original sheets and human-review values, populates returned plans/checks/metrics, and adds a `Current planner metrics` sheet. A matching `.json` companion retains complete machine-readable outcomes. Both output paths must be new; each completed case is checkpointed. Earlier Excel templates may state that manual JSON conversion is required; direct workbook support supersedes that instruction. Review quality ratings manually, and do not interpret structural acceptance as a quality score.

Offline evaluation of saved raw responses:

```bash
python -m archive.legacy_evaluation.evaluate_planner --plans path/to/plans.json --output reports/planner_offline.json
```

The `--plans` file is a JSON object mapping each selected scenario name to a raw `ResearchPlan` object (research_question, subquestions, search_queries and reasoning). Use `--case NAME` to select a subset. All selected names must be present. The evaluator reports both raw structural checks and checks after the active planner's unambiguous case/whitespace ID normalisation. It preserves the supplied raw objects.

A deliberate live evaluation would use the following command; it makes one planner call per selected case and requires approval for paid API testing:

```bash
python -m archive.legacy_evaluation.evaluate_planner --case initial_literature --output reports/planner_live.json
```

Outputs must be new files; results are checkpointed after each case. No other agent stage is called. In live mode, the active planner validates before returning, so rejected raw responses are unavailable. Such rejections are counted separately without fabricated raw metrics. A service error is saved and stops further requests. The evaluator does not retry failed cases itself; the existing SDK settings are unchanged.

Quantitative results include structural acceptance over attempted cases, status counts, per-check pass rates, target coverage, duplicate-query rate and reuse of previous query text. Per-check rates use only checks available for that case; missing schemas and service errors are separately reported, not silently treated as structurally valid. These are measurements on the selected cases, not a population accuracy estimate.

Qualitative fields remain blank for human review: RQ alignment, initial subquestion coverage/distinctness, query usefulness and requery novelty. Follow [planner_rubric.md](planner_rubric.md), record the reviewer and rationale, and retain `null` for unreviewed scores. Structural acceptance does not assign a quality score. Retrieval effectiveness requires a separate labelled retrieval evaluation and is outside this evaluator.

### Historical subquestion screening

The subquestion screening commands in `archive/legacy_evaluation/` reproduce the historical judge with relevance scores and per-subquestion gaps. Use `evaluate_topic_screening` for current criterion-based screening.

The older snapshots `archive/evaluate_screening.py`, `archive/evaluate_screening_sample.py`, and `archive/test_controller_mock.py` require a repository revision with their original subquestion-based screening or Controller APIs. Use the maintained `archive.legacy_evaluation` entry points for the archived subquestion protocol on this checkout. The later topic-and-constraint relevance-scoring contract is preserved in `archive/legacy_topic_screening_judge.py` with offline tests in `archive/legacy_tests/test_topic_screening_legacy.py`.

The ontology screening prototype uses a pinned judge in `agent/Experiments/ontology_screening/experimental_judge.py`. That snapshot preserves the request contract of the recorded runs for experimental reruns.

The synthetic evaluator retains the source abstracts and relevance/findings hypotheses but removes obsolete mapping and limitations expectations. Explicit retrieval associations are fixture inputs. It checks current scores, findings presence, gap keys and gap structure; semantic gap accuracy still requires human review. `--output` optionally writes a new JSON results file after each scenario. A failed automated hypothesis check produces exit code 1; malformed responses are rejected before writing a successful result.

The workbook evaluator validates all inputs and populated human-relevance labels before any paid calls. Each returned batch is checked completely before cells are updated, and successful batches are saved incrementally. It writes the current relevance score/justification, findings and gap dictionary to `current_*` columns while preserving the original annotations and sheets.

### Screening workbook layouts

Both the `screening evaluation` sheet in the original 75-record file and the `Screening annotations` sheet in the 76-record result file are supported. `Sheet1` is also detected automatically. `--tab` selects another sheet. Subquestion text is read from `Subquestions`, `Mapping pairs`, `Sufficiency publications backup` or `Sufficiency evaluation sample`. Alternatively, supply `--subquestions path.json` with a list of `{ "id": "subq1", "question": "..." }` objects.

For `--resume`, saved predictions must have the current schema marker, complete valid result fields and an input fingerprint. Original source inputs must match the output copy, and fingerprints must still match the research question, subquestion definitions and publication inputs. Changed/corrupted results or old outputs without fingerprints are rejected before additional API calls; choose a new output for those runs. Human/provisional/old judge annotations are not part of model inputs.

The input must include `retrieved_for_SQ` or `retrieved_for_subquestion_ids`. IDs may be comma/semicolon-separated or a JSON list. Human labels, old judge mappings and provisional AI annotations are never passed to the historical judge. Rows must have unique publication IDs.

For the simple sample workbook, use `human_relevance_1_4` for scores 1–4 and include a `Subquestions` sheet with `subquestion_id` and `subquestion_text`. No manual findings/gap labels are required for qualitative review. A blank `jung_identified_gaps` display column is populated with the generated gap dictionary in the output copy. Existing notes in that column are retained; the complete model output is always in `current_gaps_by_subquestion`. Human relevance labels and review notes are never included in judge inputs.

```bash
python -m archive.legacy_evaluation.evaluate_screening_sample --input "/path/to/screening_evaluation_sample.xlsx" --validate
```

The matching remote-work subquestion definitions are also available in `archive/legacy_evaluation/screening_sample_subquestions.json` for the optional `--subquestions` argument.

Relevance precision/recall/F1 and 1–4 MAE retain the existing threshold of 3. They use predictions from the historical screening contract and populated human-relevance columns. Those labels still require independent annotation review. Historical mapping metrics remain in the workbook but are not regenerated or reported as performance of the current judge. Gap/findings quality requires manual review; no gap-accuracy metric is invented in the absence of human gap labels.

### Historical assessment workbooks

`evaluate_legacy_assessment` retains format-2 synthesis for the original workbook inputs. The prose adapter requires `--legacy-input`, preserves source abstracts and records its assumptions in `assessment_input_notes`. The earlier [version-1](../archive/legacy_evaluation/evidence_scenarios.json) and [version-2](../archive/legacy_evaluation/evidence_scenarios_v2.json) scenario files are archived.

## Preserved legacy experiments

The following retain their historical judges, fixtures, rubrics and methodology. Their modules are safe to import; API calls occur only when executing `main()`.

- `archive/evaluate_relevance.py` uses the historical 1–5 relevance judge and its original CSV output behaviour. The current Controller derives its 1–5 scores from individual criterion judgments.
- The archived `evaluate_sufficiency`, `evaluate_sufficiency_test2`, `evaluate_sufficiency_consolidated` and `evaluate_sufficiency_revise_plan` scripts use `archive.sufficiency_judge`, which predicts legacy actions. Their expected decisions do not apply to the current post-loop Assessment Judge.
- The [mock assessment responses](../archive/legacy_evaluation/mock_assessment_responses.json) and the copy in `evaluation/data/` are historical fixtures.
- `prepare_sufficiency_publications` collects current OpenAlex candidate metadata with the Controller's language and type filters. Pass `--question`, optional reviewed `--query` values and a new `--output` CSV. It records query provenance and screening eligibility without making an LLM call.

All supplied datasets and saved results are preserved. New current-schema outputs should be compared only with appropriate current annotations, not silently pooled with old judge scores/actions.

## Regression checks

```bash
python -m pytest -q
python -m pytest -q archive/legacy_tests
```

Evaluation tests use temporary output workbooks and mocked judge responses with sockets blocked. They check the supplied workbook layouts, current function arguments, gap propagation, absence of label leakage, preservation of historical columns, explicit resume behavior and rejection of incomplete evidence before API calls.
