"""LEGACY benchmark: evaluates the historical 1–5 relevance judge, not the active agent judge.
Use current screening/assessment evaluations for the active pipeline.
"""

#Evaluate the relevance of retrieved publications against human-labelled scores, and compute precision, recall, and F1 score.

import csv
from pathlib import Path

from sklearn.metrics import precision_score, recall_score, f1_score
from archive.relevance_judge import evaluate_relevance

# Update this filename if yours is different.
INPUT_FILE = Path(__file__).resolve().parents[1] / "evaluation" / "data" / "relevance-test-3.csv"
OUTPUT_FILE = Path(__file__).resolve().parents[1] / "evaluation" / "data" / "relevance-test-3-zeroshots.results.csv"

RESEARCH_QUESTION = (
    "How can intelligent agents improve academic literature exploration?"
)



def main():
    print("LEGACY benchmark: results are not comparable to the current active judges.")
    results = []

    with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if not row["human_relevance_score"].strip():
                continue

            title = row["title"]
            abstract = row["abstract"]

            if not title or not abstract:
                continue

            prediction = evaluate_relevance(
                research_question=RESEARCH_QUESTION,
                title=title,
                abstract=abstract,
            )

            predicted_score = prediction.score
            predicted_relevant = int(predicted_score >= 3)
            human_score = int(row["human_relevance_score"])
            human_relevant = int(human_score >= 3)

            row["predicted_relevance_score"] = predicted_score
            row["predicted_relevant"] = predicted_relevant
            row["human_relevant"] = human_relevant
            row["judge_justification"] = prediction.justification
            row["score_agreement"] = int(predicted_score == human_score)

            results.append(row)

            print(
                f"{len(results)}. {title[:60]} | "
                f"Human: {human_score} | Judge: {predicted_score}"
            )

    if not results:
        raise ValueError("No labelled publications found in the CSV.")

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    y_true = [int(row["human_relevant"]) for row in results]
    y_pred = [int(row["predicted_relevant"]) for row in results]

    print("\n--- Zero-shot relevance evaluation ---")
    print(f"Publications evaluated: {len(results)}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"F1 score:  {f1_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Results saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
