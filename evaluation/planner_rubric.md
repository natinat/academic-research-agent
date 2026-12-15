# Planner evaluation rubric

## Research question analysis

Review the original question alongside the Planner's fixed topics, explicit
constraints, and required evidence. Score whether the topics cover the question
without overlap or invented scope, whether each constraint preserves the
question's specificity, and whether the evidence description identifies the
relationship, finding, or outcome needed. Record a rationale for each score.

## Criterion-based Q2 planner

Review accepted Q2 queries from an evaluator report or saved production run. For each query, use the
original question, fixed topics and constraints, required evidence, the
coverage diagnostics, earlier searches, and
the recorded query and justification. Use the 1–5 scale below, with a rationale
for each rating. Leave unavailable ratings blank.

| Criterion | What to inspect |
| --- | --- |
| Terminology preservation | The query retains the original terms for essential concepts and uses meaningful phrase boundaries. |
| Constraint preservation | Every explicit constraint remains represented with the original specificity. |
| Research question alignment | The search retains the question's intent, essential concepts and requested scope. |
| Responsiveness to coverage | The phrase choice addresses the flagged topic, individual constraint or evidence gap. The justification should explain the choices in light of earlier searches. |

Review examples with zero confirmed matches for a topic, constraint or evidence criterion.
One confirmed match satisfies an individual target regardless of the percentage. Rate
the query and justification together. Record the Planner model and the run and
iteration identifiers alongside the ratings so another reviewer can inspect
the same inputs. Semantic review is separate from syntax checks and retrieval
effectiveness.

## Historical subquestion planner

Structural validity and planning quality are reported separately. Neither is retrieval effectiveness or factual accuracy. These scenarios are a small fixed inspection set, not a representative sample or a collection of gold-standard plans.

Review each saved `request`, returned `plan`, and scenario `review_focus`. Fill the appropriate `human_review.criteria` scores and rationales, plus reviewer and date, in a separate copy of the results file. Do not award quality scores to failed or unavailable plans. Unreviewed scores must remain `null`, not zero.

| Criterion | Applies to | What to inspect |
| --- | --- | --- |
| RQ alignment | Both modes | Meaning, population, domain and requested scope preserved without unsupported assumptions. |
| Subquestion coverage | Initial | Important aspects represented at a useful level of detail, without unjustified expansion. |
| Subquestion distinctness | Initial | Complementary aspects, manageable overlap and no redundant decomposition. |
| Query usefulness | Both modes | Scholarly terminology, appropriate specificity and correspondence with the intended subquestions. |
| Requery novelty | Requery | Useful alternate concepts/terminology rather than superficial paraphrases of searches already run. |

For each applicable criterion:

- **1 — Poor:** misses the main requirement or is substantially unsuitable; major revision needed.
- **2 — Weak:** material omissions or mismatches; significant revision needed.
- **3 — Adequate:** broadly usable with identifiable limitations and some revision.
- **4 — Good:** meets the requirement well, with only minor shortcomings.
- **5 — Strong:** clearly meets the requirement; no material shortcoming apparent in this review.

Support ratings with concrete subquestion IDs or query examples. A structurally valid plan is not automatically adequate on any quality criterion. Ambiguity can admit several valid decompositions; do not require wording to match a reference answer.

For comparisons, use the same cases and review procedure, ideally independent reviewers followed by discussion of disagreements. Report the number reviewed and the score distributions for each criterion; describe disagreement rather than presenting subjective scores as objective accuracy. Do not pool inapplicable criteria or missing scores as zero.

Quantitative checks report preservation, unique/nonempty IDs, initial subquestion count, allowed query targets, one mapping per target, duplicate queries and reuse of earlier searches. The saved-plan mode reports both raw checks and checks after the active planner's unambiguous ID normalisation. Live `plan_research` validates before returning, so raw rejected responses are unavailable; rejection counts are retained, and no raw metrics are fabricated. Service errors are reported separately and stop further calls.

Measuring retrieval quality requires a separate labelled publication set and execution of the queries. This evaluator does not retrieve publications or call the screening/assessment judges.
