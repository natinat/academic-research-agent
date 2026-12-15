"""Build the fixed TREC-COVID candidate collections and the separate human ground truth.

Agent input and ground truth are written to separate files. The agent input holds
only local IDs, titles, abstracts, DOIs and years: no relevance scores, strata,
narratives or CORD-19 identifiers.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from agent.Experiments.trec_covid_e2e import config
from agent.fixed_search import normal_doi


def _blank(value):
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value)
    return text if text.strip() else None


def load_trec(question_ids):
    import ir_datasets

    dataset = ir_datasets.load(config.IR_DATASET)
    queries = {q.query_id: q for q in dataset.queries_iter() if q.query_id in question_ids}
    qrels = pd.DataFrame(
        [(r.query_id, r.doc_id, r.relevance, r.iteration) for r in dataset.qrels_iter() if r.query_id in question_ids],
        columns=["query_id", "doc_id", "relevance", "iteration"],
    )
    return dataset, queries, qrels


def sample_judgements(question_judgements: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Previous method; categories with fewer than n publications are kept whole."""
    eligible = question_judgements[question_judgements["relevance"].isin(config.RELEVANCE_CLASSES)]
    sizes = eligible.groupby("relevance").size()
    if (sizes >= n).all():
        return eligible.groupby("relevance", group_keys=False).sample(n=n, random_state=seed).reset_index(drop=True)
    # Same sequential random state as GroupBy.sample, with the size capped per category.
    state = np.random.RandomState(seed)
    parts = []
    for _, group in eligible.groupby("relevance"):
        parts.append(group.iloc[state.choice(len(group), size=min(n, len(group)), replace=False)])
    return pd.concat(parts).reset_index(drop=True)


def read_prior_workbook(path: Path, question_id: str):
    """Return (doc_ids, workbook ground truth, workbook metadata, problems)."""
    from openpyxl import load_workbook

    problems = []
    if not path.exists():
        return None, None, None, [f"workbook not found: {path}"]
    book = load_workbook(path, read_only=True)
    try:
        sheets = {name: list(book[name].iter_rows(values_only=True)) for name in book.sheetnames}
    finally:
        book.close()
    required = {"Planner_input", "Screening_input", "Ground_truth"}
    if not required <= sheets.keys():
        return None, None, None, [f"missing sheets: {sorted(required - sheets.keys())}"]

    def records(name):
        header, *rows = sheets[name]
        return [dict(zip(header, row)) for row in rows if any(value is not None for value in row)]

    planner, screening, truth = records("Planner_input"), records("Screening_input"), records("Ground_truth")
    for name, rows in (("Planner_input", planner), ("Screening_input", screening), ("Ground_truth", truth)):
        ids = {str(row.get("query_id")).strip() for row in rows}
        if ids != {question_id}:
            problems.append(f"{name} query IDs {sorted(ids)} do not match {question_id}")
    doc_ids = [str(row["doc_id"]).strip() for row in screening]
    if len(set(doc_ids)) != len(doc_ids):
        problems.append("duplicate doc IDs in Screening_input")
    truth_scores = {str(row["doc_id"]).strip(): int(row["ground_truth_score"]) for row in truth}
    if set(truth_scores) != set(doc_ids):
        problems.append("Ground_truth and Screening_input doc IDs differ")
    metadata = {str(row["doc_id"]).strip(): {"title": _blank(row.get("title")), "abstract": _blank(row.get("abstract"))}
                for row in screening}
    question = planner[0].get("research_question") if planner else None
    return {"doc_ids": doc_ids, "research_question": question}, truth_scores, metadata, problems


def collect_documents(dataset, doc_ids):
    """Scan the corpus once; choose the first record per ID and log conflicting duplicates."""
    wanted = set(doc_ids)
    found = defaultdict(list)
    for doc in dataset.docs_iter():
        if doc.doc_id in wanted:
            found[doc.doc_id].append({"title": _blank(doc.title), "abstract": _blank(doc.abstract),
                                      "doi": _blank(doc.doi), "date": _blank(doc.date)})
    chosen, conflicts = {}, []
    for doc_id in sorted(found):
        records = found[doc_id]
        chosen[doc_id] = records[0]
        if len(records) > 1:
            differing = sorted(field for field in records[0] if len({json.dumps(r[field]) for r in records}) > 1)
            conflicts.append({"doc_id": doc_id, "records": len(records), "differing_fields": differing,
                              "rule": "first record in corpus iteration order"})
    return chosen, conflicts, sorted(wanted - found.keys())


def _year(date):
    return int(date[:4]) if date and date[:4].isdigit() else None


def local_ids(doc_ids):
    return {doc_id: f"{config.LOCAL_ID_PREFIX}{index:0{config.LOCAL_ID_DIGITS}d}"
            for index, doc_id in enumerate(sorted(set(doc_ids)), start=1)}


def prepare(question_ids=None, prior_workbooks=None, data_dir: Path = config.DATA_DIR, loader=load_trec):
    question_ids = list(question_ids or config.QUESTION_IDS)
    prior_workbooks = config.PRIOR_WORKBOOKS if prior_workbooks is None else prior_workbooks
    dataset, queries, qrels = loader(question_ids)
    sampling, samples = {}, {}
    for qid in question_ids:
        if qid not in queries:
            raise ValueError(f"Question {qid} is not in {config.IR_DATASET}")
        judgements = qrels[qrels["query_id"] == qid].reset_index(drop=True)
        if judgements.duplicated(["query_id", "doc_id"]).any():
            raise ValueError(f"Question {qid} has duplicate judgements")
        regenerated = sample_judgements(judgements, config.MAX_PER_RELEVANCE_CLASS, config.RANDOM_SEED)
        record = {"description": queries[qid].description, "class_sizes": {
            str(k): int(v) for k, v in judgements["relevance"].value_counts().sort_index().items()}}
        prior = prior_workbooks.get(qid)
        chosen = None
        if prior is not None:
            workbook, truth, metadata, problems = read_prior_workbook(Path(prior), qid)
            record["workbook"] = {"path": str(prior), "problems": problems}
            if workbook is not None and not problems:
                by_doc = judgements.set_index("doc_id")
                missing = [d for d in workbook["doc_ids"] if d not in by_doc.index]
                if missing:
                    problems.append(f"doc IDs absent from qrels: {missing}")
                else:
                    sample = by_doc.loc[workbook["doc_ids"]].reset_index()
                    counts = sample["relevance"].value_counts()
                    if (counts > config.MAX_PER_RELEVANCE_CLASS).any():
                        problems.append("workbook exceeds the per-class maximum")
                    else:
                        chosen = sample
                        record["workbook"].update(
                            sha256=hashlib.sha256(Path(prior).read_bytes()).hexdigest(),
                            research_question=workbook["research_question"],
                            score_conflicts=[{"doc_id": d, "workbook": truth[d], "qrels": int(by_doc.loc[d, "relevance"])}
                                             for d in workbook["doc_ids"] if truth[d] != int(by_doc.loc[d, "relevance"])],
                            regenerated_sample_matches=set(regenerated["doc_id"]) == set(workbook["doc_ids"]),
                            metadata=metadata,
                        )
        record["source"] = "prior_workbook" if chosen is not None else "regenerated"
        samples[qid] = chosen if chosen is not None else regenerated
        sampling[qid] = record

    all_doc_ids = sorted({d for sample in samples.values() for d in sample["doc_id"]})
    documents, duplicate_records, missing_docs = collect_documents(dataset, all_doc_ids)
    if missing_docs:
        raise ValueError(f"Documents missing from the corpus: {missing_docs}")
    ids = local_ids(all_doc_ids)

    agent_questions, truth_rows, statistics = [], [], {}
    for qid in question_ids:
        sample = samples[qid]
        doc_ids = sorted(sample["doc_id"])
        if len(set(doc_ids)) != len(doc_ids) or len(doc_ids) > config.MAX_PUBLICATIONS_PER_QUESTION:
            raise ValueError(f"Question {qid} sample is not unique or too large")
        order = list(doc_ids)
        random.Random(config.shuffle_seed(qid)).shuffle(order)
        relevance = dict(zip(sample["doc_id"], sample["relevance"].astype(int)))
        iteration = dict(zip(sample["doc_id"], sample["iteration"]))
        publications, dois = [], Counter()
        for doc_id in order:
            doc = documents[doc_id]
            publications.append({"publication_id": ids[doc_id], "title": doc["title"], "abstract": doc["abstract"],
                                 "doi": doc["doi"], "publication_year": _year(doc["date"]), "authors": []})
            if doc["doi"]:
                dois[normal_doi(doc["doi"])] += 1
            truth_rows.append({"question_id": qid, "publication_id": ids[doc_id], "doc_id": doc_id,
                               "relevance": relevance[doc_id], "iteration": str(iteration[doc_id]),
                               "stratum": f"relevance_{relevance[doc_id]}", "presentation_rank": len(publications)})
        shared_dois = sorted(doi for doi, count in dois.items() if count > 1)
        agent_questions.append({"question_id": qid, "research_question": queries[qid].description,
                                "publications": publications})
        workbook_meta = sampling[qid].get("workbook", {}).pop("metadata", None) or {}
        sampling[qid]["metadata_differences_from_workbook"] = [
            {"doc_id": d, "field": f} for d, meta in sorted(workbook_meta.items()) for f in ("title", "abstract")
            if (meta[f] or "").strip() != (documents[d][f] or "").strip()
        ]
        sampling[qid].update(sample_size=len(order), shuffle_seed=config.shuffle_seed(qid), shared_dois=shared_dois,
                             description_matches_expected=(queries[qid].description.strip().casefold()
                                                           == config.EXPECTED_QUESTIONS.get(qid, "").casefold()))
        statistics[qid] = {
            "publications": len(order),
            "by_relevance": {str(k): int(v) for k, v in Counter(relevance.values()).items()},
            "title_and_abstract": sum(bool(p["title"]) and bool(p["abstract"]) for p in publications),
            "title_only": sum(bool(p["title"]) and not p["abstract"] for p in publications),
            "abstract_only": sum(not p["title"] and bool(p["abstract"]) for p in publications),
            "no_title_or_abstract": sum(not p["title"] and not p["abstract"] for p in publications),
            "missing_doi": sum(not p["doi"] for p in publications),
            "missing_year": sum(p["publication_year"] is None for p in publications),
            "missing_authors": len(publications),
        }
    statistics["pooled"] = {key: sum(statistics[q][key] for q in question_ids)
                            for key in statistics[question_ids[0]] if key != "by_relevance"}
    statistics["pooled"]["by_relevance"] = dict(Counter(str(r["relevance"]) for r in truth_rows))
    statistics["pairs_shared_across_questions"] = sum(
        count > 1 for count in Counter(r["doc_id"] for r in truth_rows).values())

    import ir_datasets
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": config.IR_DATASET, "ir_datasets_version": getattr(ir_datasets, "__version__", None),
        "corpus_release": "CORD-19 2020-07-16", "random_seed": config.RANDOM_SEED,
        "max_per_relevance_class": config.MAX_PER_RELEVANCE_CLASS,
        "max_publications_per_question": config.MAX_PUBLICATIONS_PER_QUESTION,
        "local_id_rule": "W9 + 9-digit index over sorted CORD-19 doc IDs",
        "duplicate_document_records": duplicate_records, "questions": sampling,
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "agent_input.json": {"source": "TREC-COVID (CORD-19 2020-07-16) fixed candidate collection",
                             "questions": agent_questions},
        "ground_truth.json": {"rows": truth_rows},
        "sampling_metadata.json": metadata,
        "dataset_statistics.json": statistics,
    }
    for name, payload in outputs.items():
        (data_dir / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metadata["file_sha256"] = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
                               for name in ("agent_input.json", "ground_truth.json")}
    (data_dir / "sampling_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    return outputs


LEAKAGE_KEYS = {"relevance", "ground_truth_score", "narrative", "stratum", "iteration", "doc_id", "expected_matches",
                "human_relevance", "include"}


def validate(data_dir: Path = config.DATA_DIR) -> list[str]:
    """Return problems with the saved datasets; an empty list means valid."""
    agent = json.loads((data_dir / "agent_input.json").read_text(encoding="utf-8"))
    truth = json.loads((data_dir / "ground_truth.json").read_text(encoding="utf-8"))["rows"]
    problems = []
    pairs = {(row["question_id"], row["publication_id"]) for row in truth}
    seen = set()
    for question in agent["questions"]:
        qid = question["question_id"]
        pids = [p["publication_id"] for p in question["publications"]]
        if len(pids) != len(set(pids)):
            problems.append(f"{qid}: duplicate publication IDs")
        if len(pids) > config.MAX_PUBLICATIONS_PER_QUESTION:
            problems.append(f"{qid}: more than {config.MAX_PUBLICATIONS_PER_QUESTION} publications")
        for publication in question["publications"]:
            leaked = LEAKAGE_KEYS & publication.keys()
            if leaked:
                problems.append(f"{qid}/{publication['publication_id']}: ground-truth fields {sorted(leaked)}")
            seen.add((qid, publication["publication_id"]))
        counts = Counter(row["relevance"] for row in truth if row["question_id"] == qid)
        if any(count > config.MAX_PER_RELEVANCE_CLASS for count in counts.values()):
            problems.append(f"{qid}: a relevance class exceeds {config.MAX_PER_RELEVANCE_CLASS}")
    if seen != pairs:
        problems.append("agent input and ground truth pairs differ")
    if LEAKAGE_KEYS & set(agent):
        problems.append("ground-truth fields at the top level of the agent input")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.validate_only:
        prepare()
    problems = validate()
    statistics = json.loads(config.DATASET_STATISTICS_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(config.SAMPLING_METADATA_FILE.read_text(encoding="utf-8"))
    for qid in config.QUESTION_IDS:
        q = metadata["questions"][qid]
        print(f"Q{qid}: {statistics[qid]['publications']} publications {statistics[qid]['by_relevance']} "
              f"source={q['source']} title_only={statistics[qid]['title_only']} "
              f"workbook_problems={q.get('workbook', {}).get('problems')}")
    print("Validation:", "passed" if not problems else problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
