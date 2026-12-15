"""Separate, optional LLM-as-a-judge pass over prepared groundedness and attribution items.

Not part of the experiment run. One call per item, max_retries=0, no regeneration.
The output is a judgments JSON for the existing review exporter's --judgments option.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, create_model

PROMPT_VERSION = "trec-covid-e2e-judge-v1"
INSTRUCTIONS = """You review one statement from a preliminary literature report against the supplied
publication evidence (titles and abstracts only). Apply the rubric exactly.
- Claim groundedness: judge the whole statement against all cited evidence together.
- Citation attribution: judge only whether the named publication contributes to the statement.
Use only the supplied evidence. Missing information is not evidence of absence.
Return the verdict label, a rationale naming the publication IDs, and a short exact excerpt
copied from the evidence (empty if no excerpt applies)."""


def response_format(labels):
    return create_model("JudgeVerdict", __base__=BaseModel, verdict=(Literal[tuple(labels)], ...),
                        rationale=(str, ...), evidence_excerpt=(str, ...))


def judge(inputs: dict, client, model: str, output: Path, limit=None) -> list[dict]:
    results, items = [], inputs["items"][:limit]
    for item in items:
        rubric = inputs["rubric"][item["check_type"]]
        payload = {"check_type": item["check_type"], "rubric": rubric, "research_question": item["research_question"],
                   "statement": item["statement"], "publication_id": item["publication_id"],
                   "evidence": item["evidence"]}
        record = {"item_id": item["item_id"], "check_type": item["check_type"],
                  "publication_id": item["publication_id"] or "", "run_id": item["run_id"],
                  "report_id": item["report_id"], "judge_model": model, "prompt_version": PROMPT_VERSION}
        try:
            response = client.responses.parse(
                model=model, text_format=response_format([entry["label"] for entry in rubric]),
                input=[{"role": "system", "content": INSTRUCTIONS},
                       {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
            parsed = response.output_parsed
            if parsed is None:
                raise ValueError("No parsed verdict")
            record.update(llm_verdict=parsed.verdict, llm_rationale=parsed.rationale,
                          llm_evidence_excerpt=parsed.evidence_excerpt,
                          usage=getattr(response.usage, "total_tokens", None))
            results.append(record)
        except Exception as error:  # recorded, never retried
            print(f"{item['item_id']} {item['check_type']}: {type(error).__name__}", file=sys.stderr)
        output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="results/offline_evaluation/llm_judge_inputs.json")
    parser.add_argument("--output", type=Path, required=True, help="New judgments JSON")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--live", action="store_true", required=True, help="Confirms paid OpenAI usage")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new file")
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    results = judge(json.loads(args.inputs.read_text(encoding="utf-8")), OpenAI(max_retries=0), args.model,
                    args.output, args.limit)
    print(f"{len(results)} judgments saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
