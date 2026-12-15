"""Fixed parameters for the controlled TREC-COVID end-to-end evaluation."""

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
RUNS_DIR = EXPERIMENT_DIR / "runs"
RESULTS_DIR = EXPERIMENT_DIR / "results"

# Dataset
IR_DATASET = "cord19/trec-covid"
QUESTION_IDS = ["40", "42", "45", "47"]
RANDOM_SEED = 42
MAX_PER_RELEVANCE_CLASS = 10
MAX_PUBLICATIONS_PER_QUESTION = 30
RELEVANCE_CLASSES = (0, 1, 2)
EXPECTED_QUESTIONS = {
    "40": "What are the observed mutations in the SARS-CoV-2 genome and how often do the mutations occur?",
    "42": "Does Vitamin D impact COVID-19 prevention and treatment?",
    "45": "How has the COVID-19 pandemic impacted mental health?",
    "47": "What are the health outcomes for children who contract COVID-19?",
}
# Earlier samples, reused after validation. Missing files fall back to regeneration.
PRIOR_WORKBOOKS = {
    "40": Path.home() / "Downloads" / "trec_covid_q40_evaluation.xlsx",
    "45": Path.home() / "Downloads" / "trec_covid_q45_evaluation.xlsx",
    "47": Path.home() / "Downloads" / "trec_covid_q47_evaluation.xlsx",
}
# Local OpenAlex-style IDs are required by production validation; they are never looked up.
LOCAL_ID_PREFIX = "W9"
LOCAL_ID_DIGITS = 9

AGENT_INPUT_FILE = DATA_DIR / "agent_input.json"
GROUND_TRUTH_FILE = DATA_DIR / "ground_truth.json"
SAMPLING_METADATA_FILE = DATA_DIR / "sampling_metadata.json"
DATASET_STATISTICS_FILE = DATA_DIR / "dataset_statistics.json"


def shuffle_seed(question_id: str) -> int:
    """Question-specific, reproducible seed for presentation order."""
    return RANDOM_SEED * 1000 + int(question_id)


# Pipeline
SCREENING_BATCH_SIZE = 4
MIN_RELEVANCE_SCORE = 1

# Resource limits
MAX_QUESTIONS = 4
MAX_PRODUCTION_LLM_CALLS = 40
MAX_LLM_CALLS_PER_QUESTION = 10
COMPONENT_CALL_LIMITS = {"planner_analysis": 1, "screening": 8, "assessment": 1}
MAX_TOTAL_TOKENS = 400_000
MAX_OPENALEX_CALLS = 0
MAX_RETRIES = 0
MAX_REQUERIES = 0
OPENAI_TIMEOUT_SECONDS = 300.0

# Conservative pre-call token estimates. Production requests set no output cap,
# so the guard reserves an output allowance per component instead.
CHARS_PER_TOKEN_ESTIMATE = 3.0
OUTPUT_TOKEN_RESERVE = {"planner_analysis": 4_000, "screening": 12_000, "assessment": 10_000}
