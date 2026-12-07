# Experimental adaptive search

Run these commands from the repository root using the existing Python environment.

## Offline experiment checks

```sh
.venv/bin/python -m pytest -q agent/Experiments
```

The tests block network access and use fake Planners or mocked OpenAI responses. Both Planners run against the same eight isolated scenarios, the full S0 → S1 → S2 → S3 → stop sequence, and an early budget stop. The tests compare the Controller's decisions with expected actions stored separately from the case inputs. SPIDER tests also check structured response validation, deterministic Boolean construction and evaluation logging.

The Q0–Q4 OpenAlex query-format comparison lives in `query_formats/` with its original query fixtures. `planner_query_formats.py` preserves the previous Q0–Q4 formulation prompt and validation. The historical workflow uses that planner for its initial Q2 search.

## Live Planner evaluation

Run the following only after approving live OpenAI usage and supplying `OPENAI_API_KEY` in the environment or the repository-root `.env`.

```sh
.venv/bin/python -m agent.Experiments.evaluate_planner_requery --suite all
```

The default is the V2 Planner (`--planner requery`). To run V3 across both fixture suites, use this command.

```sh
.venv/bin/python -m agent.Experiments.evaluate_planner_requery --suite all --planner spider
```

V3 applies SPIDER concept identification and Python Boolean query construction to S1 and S2. S3 uses the same semantic prompt and response format as V2.

To evaluate just the full transition sequence, run:

```sh
.venv/bin/python -m agent.Experiments.evaluate_planner_requery --suite sequences --case sleep_full_sequence
```

The default OpenAI model is `gpt-4o-mini`. Use `--model` to select a compatible model. The full suite can use up to 10 model calls. The selected sequence can use up to three. Each requery makes one call and proposes at most one query. A valid empty plan ends a sequence immediately. An API or validation failure ends the affected case, records available data, and the evaluation continues with the remaining cases. The process exits with a nonzero status if any case failed.

To run SPIDER through Hugging Face Inference Providers, set `HF_API_KEY` in the environment or repository-root `.env` and select a model that supports structured responses.

```sh
.venv/bin/python -m agent.Experiments.evaluate_planner_requery --suite all --planner spider \
  --provider huggingface --model Qwen/Qwen2.5-72B-Instruct:deepinfra
```

The evaluation records the requested model and API provider in the JSONL header. Hugging Face runs include `huggingface` in the result filename. Changing models also changes an experimental variable when comparing results.

Each run writes a uniquely named JSON Lines file with a timestamp and the Planner name in `agent/Experiments/results/`. The header records the experiment version, Planner, system prompts, model settings and review criteria. Each case records the synthetic input, Controller decisions, requests, validation outcomes and raw SDK responses when available. The terminal output and final `summary` record show elapsed wall-clock time and reported input, output and total tokens across the run. The totals include responses from failed cases when usage is available. The summary also counts Planner calls with unavailable usage.

V3 Boolean decisions log the parsed `spider_draft` with component labels, source text, search terms, concept relationships and justification. In `required_blocks`, terms within a concept and concepts within a block are alternatives joined by OR. Each block is mandatory and joined to the others by AND. The log retains the draft if construction fails and retains `constructed_query` if construction succeeds before a later validation failure. Human reviewers assess framework suitability, concept completeness and correctness, constraint preservation, synonym quality and trigger-specific adaptation.

## Decision rules and assumptions

- S0 uses the exact research question as its sole query and bypasses the Planner.
- Each outcome declares exactly one trigger. The fixture supplies publication and duplicate counts, relevant-publication counts and the evidence gap where appropriate. Counts are descriptive. Numerical thresholds and precedence for overlapping triggers are open design decisions.
- No publications, low yield and low relevance select S1. Relevant publications with an explicit gap select S2. High duplication and insufficient improvement after a Boolean search select S3. Evidence sufficiency and resource-budget exhaustion stop the run. Resource-budget exhaustion is a fixture input.
- Sequential fixtures feed newly generated queries into search history. The outcomes are predetermined and apply to the position in the sequence. A fixture ending after a requery is logged as consumed. Explicit stopping triggers and an empty valid plan have their own end reasons.
- Duplicate detection normalizes case and whitespace within each retrieval mechanism. S0, S1 and S2 share the standard mechanism. S3 uses the semantic mechanism. Meaningful novelty and scope preservation require human judgment.
- All retrieval, screening and evidence assessment outcomes are synthetic. Evaluating actual search performance remains outside this experiment.
