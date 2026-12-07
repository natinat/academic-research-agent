# Experiment 4 · Prepare the spaCy parser pilot

This directory contains the locked question splits and the proposed annotation schema. The three CSVs contain source questions and metadata. The five schema examples are illustrative, unverified examples drawn from the training split. The installed model, previous benchmark questions and frozen extraction rules remain the references for this experiment.

## Prepare the datasets

Use the existing project environment with Python 3.12.16, spaCy 3.8.18 and `en_core_web_sm` 3.8.0. Preparation uses the existing model for sampling cues and needs no additional dependencies. From the repository root, use a fresh output directory to reproduce the delivered CSVs and summary.

```bash
curl -fL 'https://huggingface.co/datasets/allenai/openscilm_queries/resolve/8e83d7e833d7e8c205d40faecd8a9e7942d84aa8/queries.jsonl' \
  -o /tmp/openscholar-queries.jsonl
.venv/bin/python -m agent.Experiments.nlp_query_formulation.fine_tuning.prepare_dataset \
  /tmp/openscholar-queries.jsonl --output-dir /tmp/openscholar-experiment4
```

The script checks the pinned JSONL's SHA-256 and uses seed `20261205`. It fills the seven requested training quotas and assigns one-tenth of each quota to validation and test. Each split keeps the exact source text, the original subject and intent labels, the mapped domain and a one-based JSONL row number. `question_id` is a local identifier derived from that row number. [Pinned source and dataset card](https://huggingface.co/datasets/allenai/openscilm_queries/tree/8e83d7e833d7e8c205d40faecd8a9e7942d84aa8)

The standalone-question screen requires a single final question mark, an interrogative opening and 7–80 word tokens. It screens out detected incomplete endings, editing or personal-advice requests, references that rely on external context, contact or link cues, and questions outside the mapped subjects or the Literature Understanding and Paper Finding intents. These checks are conservative heuristics. The pipeline and surface patterns supply sampling cues for compounds, possessives, coordination, comparisons, infinitives, gerunds, prepositions, and numerical, age, geographic and temporal wording. These cues describe the sample and carry no authority as linguistic or functional labels. Selection reserves a numerical age example per split, prioritizes underrepresented cues, checks coverage in every split, and caps each question-opener and root-lemma template within its domain.

The duplicate check uses exact and normalized text, equal word sequences, and a symmetric lexical similarity screen. The latter uses content-word Jaccard similarity of at least 0.84 with at least four shared words, or Jaccard similarity of at least 0.55 with at least two shared words and tokenized-text character similarity of at least 0.88. The script checks selected rows within and across splits and against all 25 development and generalisation questions. Semantic paraphrases can escape this lexical check. The [dataset summary](dataset_summary.json) records exclusive exclusion counts, eligible but unselected rows, quotas, cue distributions and overlap results.

## Parser-only training annotation

The first training experiment should source the existing parser weights and update that component alone. Freeze the shared `tok2vec`, the tagger and all other pipeline components. Reassess the tagger only if POS errors remain a meaningful source of functional failures on validation and regression examples. The installed parser and tagger both listen to the shared `tok2vec`; updating it can change tagger output even with the tagger weights frozen. In this model, NER has an independent encoder. The attribute ruler maps the tag and context to coarse POS and morphology, and the rule-based lemmatizer can depend on that analysis. [spaCy training and shared layers](https://spacy.io/usage/training#shared-tok2vec-listener-layer)

R1 uses native noun chunks. R2 uses nominal POS, modifiers and dependency heads. R3 uses clause dependencies, verbal POS and the fine-grained `TO` tag. R4 uses possessive dependencies and local token evidence. R5 uses parser links to help attach numeric expressions that the frozen text pattern detects. Parser improvements can repair attachments. Written-out ages such as “under five years old” can still fall outside R5's pattern.

Use the `parser_annotation` branch in [annotation_schema.json](annotation_schema.json). Provide the annotator with the exact question, its split, and fixed tokens from `nlp.make_doc`. Character offsets are zero-based Python string indices with exclusive ends, and head indices refer to tokens in the same question. Supply one `ROOT` per sentence with a self-head. Use the installed English parser's dependency labels, including `dobj`, `poss`, `relcl`, `prep` and `pobj`. Its tagger uses 50 Penn Treebank-style fine-grained tags and extensions; coarse POS uses the universal categories. Optional POS and tag fields are diagnostic. Parser targets are the heads, dependency labels and sentence starts.

For eventual conversion, verify that each annotated token matches the provided text span and the frozen tokenizer. Verify label and head indices, sentence boundaries, and a connected acyclic dependency tree with one self-headed root per sentence. Have a human review proposed parses and keep uncertain cases marked for review. Then verified annotations can populate reference `Doc` objects through `Example.from_dict` and be serialized with `DocBin` as `.spacy` files. [spaCy Example and alignment](https://spacy.io/api/example#alignment) · [spaCy training data](https://spacy.io/usage/training#preparing-training-data)

## Functional evaluation and held-out access

Use the separate `functional_evaluation` branch for human reference concepts, complete phrase spans, explicit constraints and the concept IDs those constraints qualify. Score concept precision, recall and F1, phrase completeness, and **constraint preservation with the correct association**. An attribute can count as preserved when it appears in a linked field. Report parsing accuracy as a secondary diagnostic. Judge whether the change helps the agent using extraction and constraint outcomes with R1–R5 held fixed.

Use training examples to develop annotation guidance and validation to select training settings. Keep the 25 earlier questions as a separate regression benchmark. Restrict access to `datasets/test_questions.csv` and its functional references until the protocol, settings and candidate model are fixed. Use the held-out split for the final assessment. Keep test examples out of annotation prompt development, parameter selection and implementation decisions. This stage uses the held-out text programmatically for deterministic sampling and split-isolation checks. The summary records each CSV's SHA-256 so the held-out file can be checked before scoring.

**Attribution** Allen Institute for AI (Ai2), *Literature Synthesis Queries* (`allenai/openscilm_queries`), associated with *OpenScholar: Synthesizing Scientific Literature with Retrieval-Augmented Language Models*. The CSVs select and reformat source rows and add local IDs, domain mappings and split labels. Source wording and provider labels are preserved. [Source and citation](https://huggingface.co/datasets/allenai/openscilm_queries#citation) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
