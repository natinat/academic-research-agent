"""Build offline review batches from saved final reports, without loading the agent."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from review_workbook import ATTRIBUTION, GROUNDEDNESS, SYNTHESIS, LABELS, write_pair


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def sections(markdown):
    """Read the numbered sections emitted by the report writer, ignoring end matter."""
    result = {}
    chunks = re.split(r"^## (.+?)\s*$", markdown, flags=re.M)
    for heading, body in zip(chunks[1::2], chunks[2::2]):
        match = re.match(r"([1-6])\. ", heading)
        if match:
            number = int(match[1])
            if number in result:
                raise ValueError(f"Ambiguous report section {heading}")
            result[number] = body.strip()
    if not {1, 2, 3, 4, 5, 6} <= result.keys():
        raise ValueError("Expected the six numbered sections of a final literature report")
    return result


def bullets(text):
    return [match.strip() for match in re.findall(r"^- (.*?)(?=^- |\Z)", text, re.M | re.S)]


def statements(parts):
    """One unit per displayed paragraph, bullet, verdict or consistency statement."""
    for text in re.split(r"\n\s*\n", parts[1]):
        if text.startswith("**Evidence sufficiency:** "):
            yield "Evidence sufficiency", text.removeprefix("**Evidence sufficiency:** ")
        elif text and not text.startswith(("No screened-relevant evidence available.",
                                           "Qualitative assessment unavailable")):
            yield "Executive summary", text
    for text in bullets(parts[3]):
        yield "Key findings", text
    segments = re.split(r"^\*\*(Strengths|Limitations and gaps|Consistency:)\*\*", parts[4], flags=re.M)
    for label, body in zip(segments[1::2], segments[2::2]):
        if label == "Consistency:":
            if body.strip() and body.strip() != "Not available":
                yield "Consistency", body.strip()
        else:
            for text in bullets(body):
                yield label, text
    for text in bullets(parts[6]):
        yield "Recommendations for future exploration", text


def extract(display):
    # Old identifiers in the writer's blue note are evidence of an edit, not citations.
    statement, marker, note = display.partition(" 🔵 *")
    suffix = re.search(r"\[([^\[\]\n]+)\]$", statement)
    ids = []
    if suffix and not statement[:suffix.start()].endswith("\\"):
        ids = list(dict.fromkeys(value.strip() for value in suffix[1].split(",")))
    return statement, ids, (marker + note).strip()


def sampled(items, limit, seed):
    if limit is None:
        return items
    ranked = sorted(items, key=lambda item: digest(f"{seed}|{item['item_id']}"))
    chosen = {item["item_id"] for item in ranked[:limit]}
    return [item for item in items if item["item_id"] in chosen]


def evidence(ids, publications):
    if not ids:
        return "[No citation supplied]"
    blocks = []
    for pid in ids:
        paper = publications.get(pid)
        if paper is None:
            blocks.append(f"[{pid}] [Unresolved citation: publication absent from saved run]")
            continue
        title = paper.get("title") or "[Missing title]"
        abstract = paper.get("abstract")
        if not abstract or not abstract.strip():
            abstract = "[Missing abstract]"
        blocks.append(f"[{pid}] {title}\n{abstract}")
    return "\n\n".join(blocks)


def read_run(path, seed, findings, synthesis):
    state = json.loads(path.read_text(encoding="utf-8"))
    report = state.get("final_report")
    meta = state.get("final_report_metadata") or {}
    if not (state.get("run_id") and meta.get("report_id") and meta.get("report_stage") == "final"
            and isinstance(report, str) and report.strip()):
        raise ValueError(f"{path}: missing final report, stage or identity")
    checksum = digest(report)
    if checksum != meta.get("report_sha256"):
        raise ValueError(f"{path}: final Markdown SHA-256 mismatch")
    identity = {"run_id": state["run_id"], "report_id": meta["report_id"]}
    question = state["research_question"]
    publications = {p["publication_id"]: p for p in state["publications"]}
    if len(publications) != len(state["publications"]):
        raise ValueError(f"{path}: duplicate publication ID")
    relevant = [pid for pid, p in publications.items() if p.get("is_relevant") is True]
    parts = sections(report.replace("\r\n", "\n"))
    execution = state["execution"]
    context = (f"Stopping reason: {execution.get('termination_reason')} after "
               f"{execution.get('iteration')} iterations.\n{parts[2]}")
    pools = {GROUNDEDNESS: [], SYNTHESIS: []}
    for position, (section, display) in enumerate(statements(parts), 1):
        statement, ids, note = extract(display)
        item_id = digest(json.dumps([*identity.values(), checksum, position, section, statement]))[:24]
        kind = GROUNDEDNESS if section == "Key findings" else SYNTHESIS
        pools[kind].append({**identity, "item_id": item_id, "section": section,
                            "statement": statement, "correction_note": note,
                            "research_question": question, "citation_ids": ", ".join(ids),
                            "ids": ids, "publication_id": None})
    rows = []
    for kind, limit in ((GROUNDEDNESS, findings), (SYNTHESIS, synthesis)):
        for item in sampled(pools[kind], limit, seed):
            ids = item.pop("ids")
            if kind == GROUNDEDNESS:
                rows.append({**item, "check_type": kind, "evidence": evidence(ids, publications)})
                for pid in ids:
                    rows.append({**item, "check_type": ATTRIBUTION, "publication_id": pid,
                                 "evidence": evidence([pid], publications)})
            else:
                included = list(dict.fromkeys(ids + relevant))
                rows.append({**item, "check_type": kind, "coverage_and_stopping": context,
                             "evidence": evidence(included, publications) if included else
                             "[No relevant publications or citations]"})
    if not rows:
        raise ValueError(f"{path}: no eligible checks selected")
    counts = {kind: sum(row["check_type"] == kind for row in rows) for kind in pools}
    rules = (f"{counts[GROUNDEDNESS]} of {len(pools[GROUNDEDNESS])} findings, "
             f"{counts[SYNTHESIS]} of {len(pools[SYNTHESIS])} synthesis units. "
             f"Per-report limits {findings if findings is not None else 'all'} and "
             f"{synthesis if synthesis is not None else 'all'}, ranked by SHA-256(seed|item_id). "
             "Keep all distinct citation pairs.")
    details = {**identity, "report_sha256": checksum, "research_question": question,
               "source_file": str(path.resolve()), "sampling_rules": rules, "seed": seed,
               "checks": len(rows)}
    return rows, details


def key(row):
    return row["item_id"], row["check_type"], row.get("publication_id") or ""


def import_judgments(path, rows, details):
    targets = {key(row): row for row in rows}
    metadata = {d["report_id"]: d for d in details}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream)) if path.suffix.lower() == ".csv" else json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON array or CSV of LLM judgments")
    for record in records:
        join = key(record)
        row = targets.get(join)
        if row is None or row["check_type"] == SYNTHESIS or "llm_verdict" in row:
            raise ValueError(f"Unknown, human-only or duplicate LLM judgment: {join}")
        if record["llm_verdict"] not in LABELS[row["check_type"]]:
            raise ValueError(f"Invalid verdict for {join}")
        for field in ("report_id", "run_id"):
            if record.get(field) and record[field] != row[field]:
                raise ValueError(f"Wrong {field} for {join}")
        detail = metadata[row["report_id"]]
        for field in ("judge_model", "prompt_version"):
            value = record[field].strip()
            if not value or detail.setdefault(field, value) != value:
                raise ValueError(f"Missing or inconsistent {field} for {join}")
        for field in ("llm_verdict", "llm_rationale", "llm_evidence_excerpt"):
            row[field] = record.get(field) or None


def export(paths, output, *, seed=42, findings=None, synthesis=None, judgments=None):
    if any(n is not None and n < 0 for n in (findings, synthesis)):
        raise ValueError("Sample limits must be nonnegative")
    rows, details = [], []
    for path in sorted(paths):
        checks, detail = read_run(path, seed, findings, synthesis)
        if any(d["report_id"] == detail["report_id"] for d in details):
            raise ValueError(f"Duplicate report ID in {path}")
        rows.extend(checks)
        details.append(detail)
    if judgments:
        import_judgments(judgments, rows, details)
    return write_pair(output, rows, details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="New batch .xlsx path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--findings", type=int, help="Maximum findings per report, default all")
    parser.add_argument("--synthesis", type=int, help="Maximum synthesis units per report, default all")
    parser.add_argument("--judgments", type=Path, help="Saved LLM results in CSV or JSON")
    args = parser.parse_args()
    try:
        for output in export(args.states, args.output, seed=args.seed, findings=args.findings,
                             synthesis=args.synthesis, judgments=args.judgments):
            print(output)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
