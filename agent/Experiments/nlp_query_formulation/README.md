# NLP query formulation feasibility

This experiment runs spaCy's `en_core_web_sm` on five fixed research questions and saves its native linguistic annotations for inspection. It runs locally and makes zero LLM or OpenAlex calls.

## Setup and run

The benchmark uses Python 3.12.16, spaCy 3.8.18 and `en_core_web_sm` 3.8.0. Use the existing project environment and run these installation commands from the repository root.

```bash
.venv/bin/python -m pip install 'spacy==3.8.18'
.venv/bin/python -m spacy download en_core_web_sm-3.8.0 --direct
```

Run the experiment:

```bash
.venv/bin/python -m agent.Experiments.nlp_query_formulation.explore_nlp
```

The terminal shows the noun phrases, labeled entities, dependency relationships and processing times. The complete JSON is saved to `results/nlp_exploration_<UTC timestamp>.json` alongside this README. It also contains each token's original text, lemma, coarse POS, fine-grained tag and dependency head. Tokens, noun chunks and named entities include `start_char` and `end_char_exclusive`, which slice the original question using zero-based Python character indices. Token indices are also zero-based, span end indices are exclusive, and spaCy represents the root as its own head. Noun phrases are spaCy's base noun chunks. Empty phrase or entity lists reflect the pipeline output.

The script loads the model once and processes one warm-up sentence before timing ten passes per question. All intervals use `time.perf_counter()`. Model loading and each pipeline call are measured separately. The JSON saves the linguistic analysis once per question, using the final pass. Extraction, JSON writing and terminal output take place outside the timed intervals.

The JSON records all 50 timed samples, the mean and median for each question and across all 50 samples, and whether every timed pass finished in under 100 ms.

## Experiment 3 generalisation evaluation

The five development questions and the twenty generalisation questions use the same frozen R1–R5 extractor. The original evaluation command still defaults to the development questions.

```bash
.venv/bin/python -m agent.Experiments.nlp_query_formulation.evaluate_concept_extraction
.venv/bin/python -m agent.Experiments.nlp_query_formulation.evaluate_concept_extraction --dataset generalisation
```

The generalisation command creates a new `results/generalisation_<UTC timestamp>/` directory. It contains `structured_results.json`, `execution_summary.json`, and the two annotation CSVs. The JSON includes native linguistic analysis, all rule stages, original text and offsets, related attributes, and unresolved candidates.

The evaluator loads the model once, warms up once, and times ten passes per question. Baseline time is the spaCy pipeline interval, as in Experiment 2. Treatment time adds the rules interval, which includes starting from the native noun chunks. Repeatability checks and serialisation occur outside the timed intervals. Each method's structured output is compared with its first pass, without timings. The JSON lists the numbers of any differing passes.

### Human annotation

1. Complete `generalisation_reference_annotations.csv` using the question text alone. Record expected concepts, constraints and the concept each constraint qualifies. Enter `[]` for an explicitly empty reference field and leave unknown fields blank.
2. Compare each method's row in `generalisation_extraction_results.csv` with that reference. Enter counts as nonnegative integers. Use `0` for a judged count of zero and leave unjudged counts blank. Count each concept once. A concept can be preserved in a related attribute, so review the JSON in `related_attributes` for the text and its association. Punctuation markers and redundant clause components do not count as separate concepts.
3. Use mutually exclusive concept categories. **Correct** means a complete reference match. **Incomplete** means a partial match to an expected concept, counted once. **Incorrect** means an extracted concept that matches no expected concept. **Missing** means an expected concept with neither a complete nor a partial match. Count a constraint as preserved when both its meaning and its association are represented correctly.

Analyse the completed CSVs from the repository root.

```bash
.venv/bin/python -m agent.Experiments.nlp_query_formulation.concept_annotations \
  agent/Experiments/nlp_query_formulation/results/GENERALISATION_RUN
```

The command saves `analysis.json` in the run directory. To analyse revised annotations, supply a new path with `--output`. Use `--reference` or `--extractions` if you saved the edited CSVs elsewhere.

Let C be correct, I incorrect, M missing, and U incomplete. Precision is C / (C + I + U). Recall is C / (C + M + U). F1 is the harmonic mean of precision and recall when both are defined. Phrase completeness is C / (C + U). Constraint preservation is preserved / total. Micro scores pool the counts before division. Macro precision, recall and F1 average the defined per-question values separately. Aggregate phrase completeness and constraint preservation pool their respective counts. Blank reference or count fields leave the affected scores unavailable, as do zero denominators. The report includes scoring coverage, method-specific timings, unresolved candidate counts and repeatability.
