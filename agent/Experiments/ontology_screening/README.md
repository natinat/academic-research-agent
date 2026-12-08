# Ontology-enhanced Screening Judge experiment

This experiment tests whether local population-ontology references help the Screening Judge recognize semantic constraint alignment. Both configurations screen the same saved publications against the same fixed criteria. A change in classification measures disagreement between the configurations. Human annotations are needed to measure accuracy.

## Ontology

The bundled `data/BCIO_Population_Expanded.xlsx` is the Intervention Population Ontology workbook from the Human Behaviour Change Project. It was downloaded on 2026-12-07 at repository commit `0f8565c70df579adad889c66b4b7a4b474432c73`. Its SHA-256 is `3c8f54a2b39e0a65b28be802e95449c65a68d2c8f1fe4c45b462a9bcb1235051`. The unmodified workbook is distributed under CC BY 4.0. [Pinned workbook](https://github.com/HumanBehaviourChangeProject/ontologies/blob/0f8565c70df579adad889c66b4b7a4b474432c73/Population/BCIO_Population_Expanded.xlsx) · [License](https://github.com/HumanBehaviourChangeProject/ontologies/blob/0f8565c70df579adad889c66b4b7a4b474432c73/LICENSE)

The workbook has one sheet, 21 columns, and 975 identifier-bearing entries. It includes a parent-label column, three explicit `REL` columns, a logical-definition column, and a sparsely populated synonyms column. Many aggregate relationships describe population statistics. Some definitions contain age ranges, including the imported `ADDICTO:0001050` entry for teenagers. The entry for children, `BCIO:015096`, uses maturity and supplies no numerical bounds. There is no separate age-range lookup table. The loader preserves the recorded definitions and relationships as supplied.

## Method

The standalone runner uses the saved question, fixed topics, constraints, required evidence, publication metadata and saved validation. It uses the current evaluation loader's publication-ID order and excludes prior screening conclusions from the request. Both arms use the screening judge's configured model and settings, batches of four, identical eligibility and screening bases, and independent trackers with identical API and token limits.

Both arms use the pinned, experiment-local judge in `experimental_judge.py` to preserve the original prompts, model settings and structured request contract. The production judge can evolve independently of this historical comparison.

The enhanced arm loads and indexes the local workbook once. For every eligible publication and constraint, it ranks workbook labels, definitions and available synonyms using word TF-IDF with light plural normalization. It uses the lower of the publication-text and constraint-description cosine similarities as the score. Scores below 0.08 are omitted, and tied scores sort by ontology identifier. It sends at most five entries per publication and constraint by default. Each entry is linked to its publication and constraint. A batch with no qualifying entries uses the original screening prompt. A missing or invalid workbook stops the enhanced run before screening, and no external knowledge service is used.

## Run locally

Run from the repository root with its Python environment active. Set `STATE` to an existing criterion-based research-state JSON. These commands make paid Screening Judge API calls.

```bash
STATE=reports/research_state.json
RESULTS=agent/Experiments/ontology_screening/results

python -m agent.Experiments.ontology_screening.screening_experiment \
  --state "$STATE" --configuration baseline --output-dir "$RESULTS/baseline"

python -m agent.Experiments.ontology_screening.screening_experiment \
  --state "$STATE" --configuration ontology-enhanced --output-dir "$RESULTS/enhanced"

python -m agent.Experiments.ontology_screening.screening_experiment \
  --state "$STATE" --configuration both --output-dir "$RESULTS/paired"
```

Use a fresh output directory for each invocation. Optional flags include `--ontology PATH`, `--max-entries N`, `--max-api-calls N` and `--max-tokens N`. API and token limits default to `UsageLimits`. A custom workbook is recorded by filename and checksum. The upstream commit and date are reported only for the pinned file.

## Results and limitations

A paired run writes `baseline_results.json`, `ontology_results.json`, `ontology_retrieval_log.json`, and `comparison_results.json`. These record screening outcomes, missing assessments, usage and timing, retrieval scores, and status transitions for constraints, topics and required evidence. The retrieval log lists every eligible publication–constraint pair, including pairs with no hits.

Pass `--human-annotations PATH` with `--configuration both` to score reviewed constraint matches. The JSON maps canonical publication IDs to fixed constraint IDs and expected statuses, for example `{"W123":{"C1":"Unknown"}}`. The report gives accuracy, per-class and macro precision, recall and F1, and a confusion matrix on annotated pairs assessed by both arms. Rows are human labels and columns are model labels. Undefined per-class scores use zero, with class support reported alongside them.

Lexical retrieval can miss synonyms, especially with sparse ontology coverage, and a retrieved entry can be irrelevant to a particular study. Associations in the workbook may be too broad to establish alignment. Model outputs can vary across calls even at temperature zero. Offline tests verify the experiment mechanics. Measuring semantic benefit requires reviewed live results.

```bash
python -m pytest -q agent/Experiments/ontology_screening
```
