"""Offline regression tests for workbook content, sampling and blinding."""
import json
from hashlib import sha256
from zipfile import ZipFile

import pytest
from openpyxl import load_workbook

from export_batch import ATTRIBUTION, GROUNDEDNESS, SYNTHESIS, export, key, read_run
from review_workbook import HUMAN, LLM

REPORT = """# Report

## 1. Executive summary

Sleep varied. [W1]

**Evidence sufficiency:** Insufficient.

## 2. Evidence coverage

2 of 2 individual coverage targets met. No publication matched both criteria.

## 3. Key findings

- Sleep varied. [W1, W2, W404] 🔵 *restored from \\[W99\\]*
- A different finding without citations.

## 4. Evidence strengths, limitations and gaps

**Strengths**

- Two sources. [W1, W2]

**Limitations and gaps**

- No subgroup estimates.

**Consistency:** Agreement unclear.

## 5. Execution transparency

| Number of iterations | 2 (coverage conditions met) |

## 6. Recommendations for future exploration

- Compare groups.

## References

- This must not become a finding. [W99]
"""


def save(path, report_id="final"):
    data = {
        "run_id": "run-" + report_id, "research_question": "How does sleep vary?",
        "draft_report": "- Uncorrected. [W99]", "final_report": REPORT,
        "final_report_metadata": {"report_id": report_id, "report_stage": "final",
                                  "report_sha256": sha256(REPORT.encode()).hexdigest()},
        "execution": {"iteration": 2, "termination_reason": "collection_target_met"},
        "publications": [
            {"publication_id": "W1", "title": "First", "abstract": "Sleep varied.", "is_relevant": True},
            {"publication_id": "W2", "title": "Second", "abstract": None, "is_relevant": True},
            {"publication_id": "W3", "title": "Third", "abstract": "Other " * 6000, "is_relevant": True},
            {"publication_id": "W99", "title": "Excluded", "abstract": "Unrelated.", "is_relevant": False},
        ],
    }
    path.write_text(json.dumps(data))
    return path


def rows(sheet):
    values = iter(sheet.values)
    headers = next(values)
    return [dict(zip(headers, values)) for values in values]


def test_batch(tmp_path):
    source = save(tmp_path / "one.json")
    original = source.read_bytes()
    batch, details = read_run(source, 42, None, None)
    claim, *pairs = batch[:4]
    assert details["report_id"] == "final"
    assert claim["statement"] == "Sleep varied. [W1, W2, W404]"
    assert [row["publication_id"] for row in pairs] == ["W1", "W2", "W404"]
    assert "First" in claim["evidence"] and "Second" in claim["evidence"]
    assert "Missing abstract" in claim["evidence"] and "Unresolved citation" in claim["evidence"]
    assert "Second" not in pairs[0]["evidence"] and "First" not in pairs[1]["evidence"]
    assert "[No citation supplied]" == batch[4]["evidence"]
    assert all(r["check_type"] == SYNTHESIS for r in batch[5:])
    assert len(batch) == 11
    judgments = tmp_path / "judgments.json"
    payload = [{"item_id": row["item_id"], "check_type": row["check_type"],
                "publication_id": row["publication_id"], "llm_verdict": verdict,
                "judge_model": "fixture-only", "prompt_version": "test-version",
                "llm_rationale": f"=fixture-{i}", "llm_evidence_excerpt": f"excerpt-{i}"}
               for i, (row, verdict) in enumerate(zip(batch, ["partially supported", "contributes",
                                                               "unassessable", "unassessable"]))]
    judgments.write_text(json.dumps(payload[::-1]))
    full, blind = export([source], tmp_path / "batch.xlsx", judgments=judgments)
    wb, reviewer = load_workbook(full), load_workbook(blind)
    assert wb.sheetnames == reviewer.sheetnames == ["Evaluation", "Instructions", "Run details", "Scoring rubric"]
    assert wb["Scoring rubric"].max_row == 13
    assert wb["Instructions"].max_row >= 10
    assert rows(wb["Run details"])[0]["judge_model"] == "fixture-only"
    checked, hidden = rows(wb["Evaluation"]), rows(reviewer["Evaluation"])
    assert [key(r) for r in checked] == [key(r) for r in hidden] == [key(r) for r in batch]
    for full_row, clean, expected in zip(checked, hidden, batch):
        assert not LLM.keys() & clean.keys()
        assert all(full_row[k] == clean[k] is None for k in HUMAN)
        assert all(full_row[k] == v for k, v in clean.items())
        text = "".join(clean["evidence" if i == 1 else f"evidence_{i}"]
                       for i in range(1, clean["evidence_cells"] + 1))
        assert text == expected["evidence"]
        if clean["check_type"] == SYNTHESIS:
            assert all(full_row[k] == "N/A" for k in LLM)
            assert "Third" in text and "Excluded" not in text
            assert "collection_target_met" in clean["coverage_and_stopping"]
    for row, expected in zip(checked, payload):
        assert all(row[field] == expected[field] for field in LLM)
    assert not any(c.data_type == "f" for row in wb["Evaluation"] for c in row)
    with ZipFile(blind) as archive:
        assert all(b"fixture-" not in archive.read(name) and b"excerpt-" not in archive.read(name)
                   for name in archive.namelist())
    assert original == source.read_bytes()


def test_sampling_is_stable_across_batches(tmp_path):
    one, two = save(tmp_path / "a.json"), save(tmp_path / "b.json", "other")
    kwargs = dict(seed=123, findings=1, synthesis=2)
    a = export([two, one], tmp_path / "a.xlsx", **kwargs)[0]
    b = export([one, two], tmp_path / "b.xlsx", **kwargs)[0]
    sampled = rows(load_workbook(a)["Evaluation"])
    assert sampled == rows(load_workbook(b)["Evaluation"])
    assert len({key(row) for row in sampled}) == len(sampled)
    assert sum(row["check_type"] == GROUNDEDNESS for row in sampled) == 2
    assert sum(row["check_type"] == SYNTHESIS for row in sampled) == 4
    assert set(map(key, sampled)) <= {key(r) for path in (one, two) for r in read_run(path, 3, None, None)[0]}


def test_hash_and_import_guards(tmp_path):
    source = save(tmp_path / "one.json")
    output = tmp_path / "bad.xlsx"
    results = tmp_path / "llm.json"
    batch = read_run(source, 42, None, None)[0]
    fixture = dict(item_id=batch[0]["item_id"], check_type=ATTRIBUTION, publication_id="W1",
                   llm_verdict="contributes", judge_model="fake", prompt_version="1")
    for bad in ([fixture, fixture], [dict(fixture, publication_id="unknown")],
                [dict(fixture, llm_verdict="supported")],
                [dict(fixture, item_id=batch[-1]["item_id"], check_type=SYNTHESIS, publication_id=None)]):
        results.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            export([source], output, judgments=results)
    data = json.loads(source.read_text())
    data["final_report"] += " "
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export([source], output)
    assert not output.exists()
