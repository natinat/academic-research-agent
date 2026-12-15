"""Hand-checked metric cases, offline policy comparison and dataset sampling."""

import json

import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score, matthews_corrcoef

from agent.Experiments.trec_covid_e2e import config, prepare_dataset
from agent.Experiments.trec_covid_e2e.evaluate_screening import (
    binary_metrics, graded_metrics, linear_weighted_kappa, policy_include,
)


def test_binary_metrics_match_a_hand_built_confusion_matrix():
    # 3 TP, 1 FN, 2 FP, 4 TN.
    truth = [True] * 4 + [False] * 6
    predicted = [True, True, True, False, True, True, False, False, False, False]
    m = binary_metrics(truth, predicted)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 2, 4)
    assert m["precision"] == pytest.approx(3 / 5) and m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(2 * 0.6 * 0.75 / 1.35)
    assert m["f2"] == pytest.approx(5 * 0.6 * 0.75 / (4 * 0.6 + 0.75))
    assert m["balanced_accuracy"] == pytest.approx((3 / 4 + 4 / 6) / 2)
    assert m["mcc"] == pytest.approx(matthews_corrcoef(truth, predicted))
    assert m["confusion_matrix"]["values"] == [[4, 2], [1, 3]] and m["undefined"] == []


def test_undefined_binary_metrics_are_flagged_not_zeroed():
    m = binary_metrics([False, False], [False, False])
    assert m["precision"] is m["recall"] is m["f1"] is m["mcc"] is m["balanced_accuracy"] is None
    assert {"precision", "recall", "f1", "f2", "mcc", "balanced_accuracy"} <= set(m["undefined"])
    assert m["specificity"] == 1


def test_graded_metrics_match_hand_calculation_and_sklearn():
    truth = [0, 0, 1, 1, 2, 2, 2, 0]
    predicted = [0, 1, 1, 2, 2, 2, 0, 0]
    m = graded_metrics(truth, predicted)
    assert m["exact_accuracy"] == pytest.approx(5 / 8)
    assert m["confusion_matrix"]["values"] == [[2, 1, 0], [0, 1, 1], [1, 0, 2]]
    assert m["per_class"]["2"]["precision"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx(f1_score(truth, predicted, average="macro"))
    assert m["linear_weighted_kappa"] == pytest.approx(cohen_kappa_score(truth, predicted, weights="linear"))


def test_kappa_is_undefined_when_agreement_by_chance_is_total():
    assert linear_weighted_kappa([1, 1], [1, 1]) is None


def match(criterion_id, status):
    return {"criterion_id": criterion_id, "status": status, "justification": "x"}


@pytest.mark.parametrize("topics,constraints,evidence,expected", [
    (["Yes"], ["Yes"], "Yes", (True, True, True)),
    (["Yes"], ["No"], "Yes", (True, True, True)),
    (["Yes"], ["Yes"], "Unknown", (False, True, True)),
    (["Yes"], [], "Unknown", (False, True, True)),
    (["Yes"], ["Unknown"], "Unknown", (False, True, False)),
    (["Yes", "No"], ["Yes"], "Unknown", (False, True, False)),
    (["Yes"], ["Yes"], "No", (False, False, False)),
    (["No"], ["Yes"], "Yes", (False, False, False)),
])
def test_offline_policies_from_saved_matches(topics, constraints, evidence, expected):
    record = {"topic_matches": [match(f"T{i}", s) for i, s in enumerate(topics, 1)],
              "constraint_matches": [match(f"C{i}", s) for i, s in enumerate(constraints, 1)],
              "evidence_match": match("E1", evidence)}
    assert tuple(policy_include(policy, record) for policy in "ABC") == expected


def test_sampling_keeps_small_categories_and_reproduces_groupby_sample():
    judgements = pd.DataFrame({"query_id": "1", "doc_id": [f"d{i}" for i in range(40)],
                               "relevance": [0] * 20 + [1] * 3 + [2] * 17, "iteration": 1})
    sample = prepare_dataset.sample_judgements(judgements, 10, 42)
    assert sample["relevance"].value_counts().to_dict() == {0: 10, 1: 3, 2: 10}
    assert sample["doc_id"].is_unique
    full = judgements[judgements["relevance"] != 1]
    expected = full.groupby("relevance", group_keys=False).sample(n=10, random_state=42).reset_index(drop=True)
    assert prepare_dataset.sample_judgements(full, 10, 42)["doc_id"].tolist() == expected["doc_id"].tolist()


def test_saved_dataset_matches_the_specification():
    statistics = json.loads(config.DATASET_STATISTICS_FILE.read_text())
    metadata = json.loads(config.SAMPLING_METADATA_FILE.read_text())
    truth = json.loads(config.GROUND_TRUTH_FILE.read_text())["rows"]
    for qid in config.QUESTION_IDS:
        assert statistics[qid]["publications"] <= config.MAX_PUBLICATIONS_PER_QUESTION
        assert all(count <= config.MAX_PER_RELEVANCE_CLASS for count in statistics[qid]["by_relevance"].values())
        assert metadata["questions"][qid]["description_matches_expected"]
    for qid in ("40", "45", "47"):
        workbook = metadata["questions"][qid]["workbook"]
        assert metadata["questions"][qid]["source"] == "prior_workbook" and workbook["problems"] == []
        assert workbook["score_conflicts"] == []
    assert metadata["questions"]["42"]["source"] == "regenerated"
    pairs = [(row["question_id"], row["doc_id"]) for row in truth]
    assert len(pairs) == len(set(pairs))


def test_workbook_with_another_question_id_is_not_reused(tmp_path):
    from openpyxl import Workbook

    book = Workbook()
    book.active.title = "Planner_input"
    book["Planner_input"].append(["query_id", "research_question"])
    book["Planner_input"].append(["45", "Other question"])
    for name, header, row in (("Screening_input", ["query_id", "doc_id", "title", "abstract"], ["45", "d1", "T", None]),
                              ("Ground_truth", ["query_id", "doc_id", "ground_truth_score"], ["45", "d1", 0])):
        sheet = book.create_sheet(name)
        sheet.append(header)
        sheet.append(row)
    path = tmp_path / "wrong.xlsx"
    book.save(path)
    _, _, _, problems = prepare_dataset.read_prior_workbook(path, "40")
    assert any("do not match 40" in problem for problem in problems)
