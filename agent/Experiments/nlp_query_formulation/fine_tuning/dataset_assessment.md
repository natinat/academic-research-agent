# OpenScholar query dataset assessment

**Recommendation:** Use this dataset as a source of academic questions for a curated annotation pilot. Direct supervised fine-tuning would require target labels the dataset does not supply, such as concept spans, numerical constraints and their associations, or corrected linguistic annotations for the spaCy component being trained. Keep the existing development and generalisation questions independent of that pilot.

## Access, licence and fields

The public JSONL downloaded without credentials. The pinned revision `8e83d7e833d7e8c205d40faecd8a9e7942d84aa8` contains **55,774 records** and **10,351,251 bytes**. Hugging Face exposes a single **`train`** split. The card identifies the queries as real-world inputs collected from Ai2's scientific question-answering demo and lists English as the dataset language. The dataset is licensed under **CC BY 4.0**. [Dataset card](https://huggingface.co/datasets/allenai/openscilm_queries) · [Pinned source file](https://huggingface.co/datasets/allenai/openscilm_queries/blob/8e83d7e833d7e8c205d40faecd8a9e7942d84aa8/queries.jsonl) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

| Source field | CSV field | Contents |
|---|---|---|
| `query` | `research_question` | Original user input |
| `Subject` | `academic_discipline` | Provider's topical label, which mixes broad disciplines and subfields |
| `Query Intents` | `query_intent` | Provider's intent label |
| Absent | `original_dataset_id` | Blank for every sample row |

All three source fields are strings. The sample's `question_id` is a local identifier derived from the one-based line number in the pinned source. For example, `OSQ-20523` refers to line 20,523.

## Corpus profile

Computer science accounts for **41.57%** of the corpus. Computer science, medicine, engineering, and biology together account for **65.78%**. The remaining subject labels form a long tail, including topical labels at different levels of specificity. The [full statistics](dataset_statistics.json) preserve counts for all **182** source subject labels and all eight raw intent labels.

| Query intent | Rows | Share |
|---|---:|---:|
| Literature Understanding | 34,358 | 61.60% |
| Paper Finding | 15,151 | 27.16% |
| Other | 3,753 | 6.73% |
| Paper Understanding | 1,407 | 2.52% |
| Ideation | 929 | 1.67% |
| Metadata | 170 | 0.30% |
| Cannot be determined | 5 | <0.01% |
| Cannot determine | 1 | <0.01% |

Surface-form checks found 19,237 entries with an interrogative opening or final question mark, 10,038 with one of the checked request openings and no interrogative cue, and 26,499 in other forms. These checks complement the provider's intent labels and estimate how closely the input resembles the full-sentence questions used in the spaCy experiments.

## Quality and fit

- **Short or context-dependent input.** There were 3,891 rows with at most four words and no final question mark, and 407 with cues such as references to a specific paper or preceding text. Short topic searches can be valid retrieval queries while offering little sentence structure for parser fine-tuning.
- **Repeated or closely related input.** There were zero exact text duplicates. Unicode normalization, case folding, whitespace collapse, and punctuation normalization identified **453 rows beyond the first** across 432 duplicate groups. The sample review also found a near-duplicate pair about post-2030 technology growth. Corpus-wide semantic near-duplicate prevalence remains unmeasured.
- **Non-research tasks.** A narrow opening-pattern check flagged 18 direct editing or non-research writing requests, including rewriting academic prose. The provider's broader `Other` category contains 3,753 rows. Screening cues can overlap, and estimating the actual prevalence of unsuitable inputs would require manual review.
- **Domain concentration.** Several inputs use narrow technical terminology, and a proportional draw would put roughly four in ten questions in computer science. For an annotation pilot, use a balanced draw and an independent evaluation set. Adopt a deduplication strategy before assigning records to new training and validation splits.

## Reproducible sample

The [sample CSV](openscholar_sample_50.csv) contains **50 verbatim questions across 32 source subject labels**. The script shuffles one-based source rows with seed **20261205**, then takes five from each of ten broad disciplinary strata, with at most two per source subject. Each stratum contributes four Literature Understanding questions and one Paper Finding question. This design favours diversity for the pilot and should not be used to estimate corpus proportions.

The sample requires a single-line input of 7–80 word tokens with an interrogative opening and a final question mark. It excludes detected editing requests, context pointers, contact addresses and URLs, and normalized duplicates. A manual screen excluded ten candidates for reasons including near-duplication, underspecification, and off-task requests. The script records the excluded source lines and reasons for deterministic replacement. Corpus counts use the full source before these sample-specific filters.

From the repository root, pass the downloaded pinned JSONL to the audit script. Use a fresh output directory to reproduce the delivered files.

```bash
curl -fL 'https://huggingface.co/datasets/allenai/openscilm_queries/resolve/8e83d7e833d7e8c205d40faecd8a9e7942d84aa8/queries.jsonl' -o /tmp/openscholar-queries.jsonl
.venv/bin/python -m agent.Experiments.nlp_query_formulation.fine_tuning.assess_openscholar \
  /tmp/openscholar-queries.jsonl --output-dir /tmp/openscholar-audit-reproduction
```

**Attribution:** Allen Institute for AI (Ai2), *Literature Synthesis Queries* (`allenai/openscilm_queries`), associated with *OpenScholar: Synthesizing Scientific Literature with Retrieval-Augmented Language Models*. The CSV selects and reformats a subset of the source records and adds local row IDs. The source query text and labels are reproduced verbatim. [Source and citation](https://huggingface.co/datasets/allenai/openscilm_queries#citation) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
