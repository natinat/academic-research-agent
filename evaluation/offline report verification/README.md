# Offline final-report review

Run from the repository root with the project's Python environment and openpyxl. The exporter reads local JSON files only. It never imports the Controller, loads credentials, runs a judge or edits a source report.

## Create a batch

```bash
.venv/bin/python "evaluation/offline report verification/export_batch.py" \
  reports/uk_bedtime_readable_TKDcO3Af/research_state_*.json \
  --output reports/review/bedtime.xlsx --seed 42
```

Supply one or more run JSON paths or shell globs. Use a new output name for each export to protect annotations. The example creates `bedtime.xlsx` and `bedtime_blinded.xlsx`. Distribute only the blinded file for independent review. It contains the same rows and keys, without model columns, model identifiers or prompt versions. It is not anonymised. Both files include source paths and research questions.

The exporter checks the SHA-256 of the UTF-8 bytes of the exact saved `final_report` against `final_report_metadata.report_sha256` before parsing. It requires the final stage, original run and final report IDs, and the six numbered sections of the agent's Markdown report. A hash mismatch, missing final report or duplicate report ID stops the batch. The draft, HTML citation numbers, external Markdown and judge synthesis are never used as substitute report text.

## Select review items

By default, include all eligible units. Use `--findings 1 --synthesis 4` to limit the sample per report. Zero excludes that category. Each report must contribute at least one check. For each category, take the lowest SHA-256 ranks of `seed|item_id`, then display in source order. The default seed is 42. A new seed changes selection without renaming items.

- Each displayed key-finding bullet gets one joint groundedness row and one attribution row per distinct final citation ID. Missing citations stay explicit on the joint row. An unresolved ID still gets its own attribution row.
- Human-only synthesis units are executive-summary paragraphs, the evidence sufficiency verdict, strengths, limitations and gaps, consistency, and recommendations. Each bullet or paragraph stays intact, including qualifying sentences. Each row includes the research question, coverage, stopping context, all currently relevant publications and any additional cited IDs.
- The statement preserves the displayed text and final citation suffix, excluding structural bullets, labels and the writer's blue correction note. The note has its own column. Superseded IDs in that note are never scored as citations.
- Expand the grouped columns after `evidence` with the Excel **+** control. Read `evidence`, `evidence_2` and so on through `evidence_cells`. Concatenating the parts without separators recovers the full evidence. Missing abstracts and unresolved IDs are explicit. The form uses text cells for imported strings, including those beginning with an equals sign.

## Import saved judge outputs

Copy keys from an initial workbook. The same finding shares its `item_id` across checks. Always join on **item_id, check_type, publication_id**. Leave the singular publication ID blank except for attribution. The separate `citation_ids` column lists all displayed IDs. The opaque item key derives from both original IDs, the final digest, document position, section and statement, independent of file path, seed and batch.

Use `--judgments path/to/results.json` or `--judgments path/to/results.csv` with the same inputs and sampling settings and a fresh output name. CSV headers match the following JSON array fields. Replace the illustrative key and judgments with the saved outputs.

```json
[
  {
    "item_id": "replace-with-exported-id",
    "check_type": "Citation attribution",
    "publication_id": "W101",
    "llm_verdict": "contributes",
    "llm_rationale": "W101 reports the same direction of association.",
    "llm_evidence_excerpt": "Later bedtimes correlated with shorter sleep duration.",
    "judge_model": "fixture-only",
    "prompt_version": "example-v1"
  }
]
```

Use the exact verdict labels in **Scoring rubric**. One judge model and prompt version are allowed per report. Optional `run_id` and `report_id` are checked when supplied. Unmatched, duplicate, human-only and invalid-label judgments are rejected. Partial imports leave unjudged LLM fields blank. Synthesis has N/A in all three LLM fields. Imports produce new blank human forms and do not merge earlier human annotations.

## Test offline

```bash
.venv/bin/python -m pytest -q "evaluation/offline report verification"
```
