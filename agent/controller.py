"""Orchestrate retrieval, screening, assessment and draft reporting."""

from time import perf_counter

from agent.api_usage import DEFAULT_OPENALEX_PAGE_SIZE, APIUsageTracker, BudgetExceededError, UsageLimits
from agent.assessment_judge import ASSESSMENT_MODEL, EvidenceAssessment, evaluate_assessment
from agent.bibliographic_lookup import check_bibliography
from agent.controller_policy import classify_relevance, criterion_coverage, requery_instructions
from agent.openalex_retrieval import EXCLUDED_WORK_TYPES, retrieve_publications
from agent.planner import DuplicateQueryError, PlannerRequest, QueryPlan, analyse_research_question, plan_research, _query_key
from agent.publication_validator import canonical_publication, canonical_work_id, validate_publication
from agent.report_verify import verify_draft
from agent.report_write import correct_draft, write_final_report, write_report
from agent.screening_judge import SCREENING_MODEL, CriterionScreeningResult, evaluate_criterion_screening_batch
from agent.shared_state import (
    CRITERION_POLICY_VERSION, RELEVANCE_SCORE_BY_CATEGORY, AssessmentResult, CollectionSettings, IterationRecord,
    IterationUsage, Publication, QueryAttempt, ResearchQuestionAnalysis, ResearchState,
    RetrievalSettings, RunConfiguration, ScreeningObservation, SearchRecord, UnidentifiedPublication,
    derive_relevance, validate_retrieval_criteria,
)

POLICY_VERSION = CRITERION_POLICY_VERSION
SCREENING_BATCH_SIZE = 4
MATCH_TARGET_PER_CRITERION = 1
_UNSET = object()


def resolve_run_configuration(
    usage_limits: UsageLimits, collection_settings: CollectionSettings, **retrieval_overrides,
) -> RunConfiguration:
    """Resolve the settings shared by CLI and programmatic adaptive runs."""
    return RunConfiguration(
        usage_limits=usage_limits,
        collection_settings=collection_settings,
        retrieval_settings=RetrievalSettings(
            language="en", excluded_work_types=EXCLUDED_WORK_TYPES, **retrieval_overrides,
        ),
    )


class ResearchController:
    """Run the workflow with resolved settings or the individual constructor options."""

    def __init__(
        self, max_iterations=UsageLimits.max_iterations, max_api_calls=UsageLimits.max_api_calls,
        max_tokens=UsageLimits.max_tokens,
        openalex_page_size=DEFAULT_OPENALEX_PAGE_SIZE, *,
        min_topic_coverage=CollectionSettings.model_fields["min_topic_coverage"].default,
        min_constraint_coverage=CollectionSettings.model_fields["min_constraint_coverage"].default,
        min_evidence_coverage=CollectionSettings.model_fields["min_evidence_coverage"].default,
        min_relevance_score=CollectionSettings.model_fields["min_relevance_score"].default,
        planner_model=None, configuration: RunConfiguration | None = None,
    ):
        if configuration is None:
            configuration = resolve_run_configuration(
                UsageLimits(max_iterations=max_iterations, max_api_calls=max_api_calls, max_tokens=max_tokens),
                CollectionSettings(
                    min_topic_coverage=min_topic_coverage, min_constraint_coverage=min_constraint_coverage,
                    min_evidence_coverage=min_evidence_coverage, min_relevance_score=min_relevance_score,
                ),
                openalex_page_size=openalex_page_size,
            )
        self.limits = configuration.usage_limits
        # All active runs use a fixed count target; legacy rates are diagnostic only.
        self.settings = CollectionSettings.model_validate({
            **configuration.collection_settings.model_dump(),
            "min_matches_per_criterion": MATCH_TARGET_PER_CRITERION,
        })
        if self.settings.min_relevance_score not in RELEVANCE_SCORE_BY_CATEGORY.values():
            raise ValueError("Minimum relevance score must be 0, 1 or 2")
        self.retrieval_settings = configuration.retrieval_settings
        if planner_model is not None and not planner_model.strip():
            raise ValueError("planner_model must not be blank")
        self.planner_model = planner_model

    @property
    def openalex_page_size(self) -> int:
        return self.retrieval_settings.openalex_page_size

    def run(
        self, research_question: str, state: ResearchState | None = None, *,
        min_citations=_UNSET, year_from=_UNSET, year_to=_UNSET, work_types=_UNSET,
        state_filename: str | None = None,
    ) -> ResearchState:
        """Return validated workflow state and its preliminary report, including partial runs."""
        retrieval_settings = self.retrieval_settings
        overrides = {
            key: value for key, value in {
                "min_citations": min_citations, "year_from": year_from, "year_to": year_to, "work_types": work_types,
            }.items() if value is not _UNSET and value != getattr(retrieval_settings, key)
        }
        if overrides:
            retrieval_settings = RetrievalSettings.model_validate({**retrieval_settings.model_dump(), **overrides})
        if state is None:
            state = ResearchState(
                research_question=research_question, usage_limits=self.limits,
                retrieval_settings=retrieval_settings, collection_settings=self.settings,
            )
        # Reusing a completed run would mix earlier search results and costs into this evaluation.
        if (state.research_question != research_question or state.execution.status != "not_started"
                or state.iteration_history):
            raise ValueError("The controller requires fresh state matching the original research question")
        state.start_tracking()
        state.retrieval_settings = retrieval_settings
        state.collection_settings = self.settings
        state.usage_limits = self.limits
        state.policy_version = POLICY_VERSION
        execution = state.execution
        execution.status = "running"
        counters = {"api_calls": execution.api_calls, "tokens_used": execution.tokens_used}
        retrieval_before = counters.copy()
        tracker = APIUsageTracker(counters, self.limits)
        started = perf_counter()
        stage = "research_question_analysis"
        previous_queries = []
        instructions = []

        try:
            analysis_before = counters.copy()
            analysis_started = perf_counter()
            try:
                # Analyse the question once so later searches can change wording while every
                # publication is still judged against the same criteria.
                analysis = self._llm_call(tracker, analyse_research_question, research_question)
                validate_retrieval_criteria(analysis.topics, analysis.constraints, analysis.required_evidence)
            finally:
                execution.planner_analysis_usage = IterationUsage(
                    api_calls=counters["api_calls"] - analysis_before["api_calls"],
                    tokens_used=counters["tokens_used"] - analysis_before["tokens_used"],
                    elapsed_seconds=perf_counter() - analysis_started,
                )
            state.research_topics, state.research_constraints = analysis.topics, analysis.constraints
            state.required_evidence = analysis.required_evidence

            # Keep the original question as the first search so later refinements
            # can be traced to gaps observed in the retrieved collection.
            for number in range(1, self.limits.max_iterations + 1):
                tracker.check_budget()
                strategy = "Q0" if number == 1 else "Q2"
                row = IterationRecord(
                    iteration=number, search_strategy=strategy,
                    selection_reason=("Original question verbatim." if number == 1
                                      else " ".join(instructions)),
                    coverage_before=criterion_coverage(state),
                )
                state.iteration_history.append(row)
                execution.iteration, execution.search_strategy = number, strategy
                before = counters.copy()
                iteration_started = perf_counter()
                try:
                    stage = "planning"
                    plan = self._plan(state, row, previous_queries, tracker)
                    if plan is None:
                        execution.termination_reason = "no_viable_query"
                        break
                    stage = "retrieval"
                    returned = self._retrieve(state, row, plan, tracker)
                    previous_queries.append(plan.query)

                    stage = "publication_validation"
                    pending = self._validate_publications(state, row, returned)
                    stage = "screening"
                    self._screen(state, row, analysis, pending, tracker)
                    row.completed = True
                finally:
                    # Keep the coverage snapshot even after a partial failure so a reviewer
                    # can distinguish missing evidence from unfinished screening.
                    row.coverage_after = criterion_coverage(state)
                    row.pending_screening_ids = [
                        p.publication_id for p in state.publications if p.validation and p.validation.eligible
                        and p.screening_basis is None
                    ]
                    row.usage = IterationUsage(
                        api_calls=counters["api_calls"] - before["api_calls"],
                        tokens_used=counters["tokens_used"] - before["tokens_used"],
                        elapsed_seconds=perf_counter() - iteration_started,
                    )

                # Coverage decides whether to search again. Even when each criterion has a match,
                # the combined evidence may still be too weak to answer the question.
                instructions = requery_instructions(row.coverage_after)
                if not instructions:
                    execution.termination_reason = "collection_target_met"
                    print("Stop. Reason: operational coverage target met")
                    break
                execution.termination_reason = self._execution_limit(state, tracker)
                if execution.termination_reason is not None:
                    break
        except BudgetExceededError:
            execution.termination_reason = "budget_exhausted"
        except (Exception, KeyboardInterrupt) as error:
            execution.termination_reason = "execution_failure"
            execution.failure_stage = stage
            execution.error_type = type(error).__name__
        finally:
            execution.status = "failed" if execution.termination_reason == "execution_failure" else "completed"
            execution.retrieval_usage = IterationUsage(
                api_calls=counters["api_calls"] - retrieval_before["api_calls"],
                tokens_used=counters["tokens_used"] - retrieval_before["tokens_used"],
                elapsed_seconds=perf_counter() - started,
            )

        # A planned budget stop can leave usable evidence. A failed collection stage
        # may leave an incomplete batch, so skip synthesis and report the failure.
        if execution.status == "failed":
            state.assessment_results = AssessmentResult(
                status="skipped_retrieval", explanation="Evidence collection failed before assessment."
            )
        else:
            state.assessment_results = self._assess(state, tracker)
        execution.api_calls = counters["api_calls"]
        execution.tokens_used = counters["tokens_used"]
        execution.runtime_seconds = perf_counter() - started
        draft = write_report(state.model_dump(mode="json"))
        if draft is not None:
            # Verification must refer to the exact draft it inspected. Capture its
            # identity before corrections can change the text.
            state.record_draft_report(draft)
            state.verification_results = {
                **verify_draft(state),
                "bibliography": check_bibliography(state),
            }
            corrected, corrections = correct_draft(state.model_dump(mode="json"))
            state.verification_results["corrections"] = corrections
            final = write_final_report(state.model_dump(mode="json"), corrected_draft=corrected,
                                       state_filename=state_filename)
            state.record_final_report(final)
        return ResearchState.model_validate(state.model_dump())

    @staticmethod
    def _llm_call(tracker, operation, *args, **kwargs):
        tracker.check_budget()
        before = tracker.execution["api_calls"]
        try:
            return operation(*args, tracker=tracker, **kwargs)
        except BudgetExceededError:
            raise
        except Exception:
            # The SDK may raise before exposing response usage.
            if tracker.execution["api_calls"] == before:
                tracker.record_openai_response(None)
            raise

    def _plan(self, state, row, previous_queries, tracker):
        strategy = row.search_strategy
        attempt = QueryAttempt(strategy=strategy, selection_reason=row.selection_reason, outcome="accepted")
        row.query_attempts.append(attempt)
        if strategy == "Q0":
            plan = QueryPlan(query=state.research_question, justification=row.selection_reason)
            attempt.query, attempt.justification = plan.query, plan.justification
            return plan

        print("Requery with Q2")
        before = tracker.execution["api_calls"]
        try:
            request = PlannerRequest(
                research_question=state.research_question, search_strategy=strategy,
                research_topics=state.research_topics, research_constraints=state.research_constraints,
                required_evidence=state.required_evidence, coverage_diagnostics=row.coverage_before,
                previous_queries=previous_queries,
            )
            options = {"model": self.planner_model} if self.planner_model is not None else {}
            plan = QueryPlan.model_validate(self._llm_call(tracker, plan_research, request, **options))
            attempt.query, attempt.justification = plan.query, plan.justification
            # Repeating an equivalent query would spend retrieval budget without targeting a new gap.
            if _query_key(plan.query) not in {_query_key(query) for query in previous_queries}:
                return plan
            attempt.outcome = "duplicate"
        except DuplicateQueryError as error:
            attempt.outcome = "duplicate"
            attempt.query, attempt.justification = error.plan.query, error.plan.justification
        except (Exception, KeyboardInterrupt) as error:
            attempt.outcome = "budget_interrupted" if isinstance(error, BudgetExceededError) else "failed"
            attempt.error_type = type(error).__name__
            raise
        finally:
            attempt.api_calls = tracker.execution["api_calls"] - before
        return None

    def _retrieve(self, state, row, plan, tracker):
        started = perf_counter()
        before = tracker.execution["api_calls"]
        try:
            tracker.check_budget()
            returned = retrieve_publications(
                query=plan.query, max_results=state.retrieval_settings.openalex_page_size,
                tracker=tracker, include_unidentified=True,
                **state.retrieval_settings.model_dump(exclude={"openalex_page_size"}),
            )
        except (Exception, KeyboardInterrupt) as error:
            row.search = SearchRecord(
                query=plan.query, justification=plan.justification, error_type=type(error).__name__,
                outcome="budget_interrupted" if isinstance(error, BudgetExceededError) else "failed",
                request_attempts=tracker.execution["api_calls"] - before, elapsed_seconds=perf_counter() - started,
            )
            raise
        row.search = SearchRecord(
            query=plan.query, justification=plan.justification, outcome="completed",
            request_attempts=tracker.execution["api_calls"] - before, elapsed_seconds=perf_counter() - started,
        )
        return returned

    @staticmethod
    def _validate_publications(state, row, returned):
        identified = []
        for rank, metadata in enumerate(returned, 1):
            # Keep the original rank for audit purposes. Without a stable ID we cannot
            # reliably link a screening decision to this result across searches.
            if canonical_work_id(metadata.get("publication_id")) is None:
                row.search.unidentified.append(UnidentifiedPublication(
                    rank=rank, validation=validate_publication(metadata),
                ))
            else:
                identified.append(metadata)
                row.search.unmerged_publication_ids.append(canonical_work_id(metadata["publication_id"]))
        row.search.publication_ids = state.merge_publications(canonical_publication(item) for item in identified)
        row.search.unmerged_publication_ids.clear()
        touched = set(row.search.publication_ids)
        pending = []
        for publication in state.publications:
            if publication.publication_id in touched:
                validation = validate_publication(publication)
                publication.validation = validation
                row.validation_changes[publication.publication_id] = validation
                if not validation.eligible and publication.screening_basis is None:
                    publication.screening_basis = "not_assessable"
                    publication.screened_iteration = row.iteration
            # A later search may supply a missing abstract. Admit newly eligible works
            # while avoiding a second paid judgement for an already screened paper.
            if publication.validation and publication.validation.eligible and publication.screening_basis is None:
                pending.append(publication)
        return pending

    def _screen(self, state, row, analysis, pending, tracker):
        positions = {publication.publication_id: index for index, publication in enumerate(state.publications)}
        for start in range(0, len(pending), SCREENING_BATCH_SIZE):
            batch = pending[start:start + SCREENING_BATCH_SIZE]
            result = self._llm_call(
                tracker, evaluate_criterion_screening_batch, state.research_question, analysis,
                [publication.model_dump() for publication in batch],
            )
            state.execution.screening_model = SCREENING_MODEL
            result = CriterionScreeningResult.model_validate(result)
            by_id = {item.publication_id: item for item in result.results}
            # Match by ID because the model can return papers in a different order.
            if len(result.results) != len(batch) or set(by_id) != {p.publication_id for p in batch}:
                raise ValueError("Screening results do not match the requested batch")
            topic_ids = {topic.topic_id for topic in state.research_topics}
            constraint_ids = {constraint.constraint_id for constraint in state.research_constraints}
            assessed = []
            for publication in batch:
                item = by_id[publication.publication_id]
                if item.screening_basis == "not_assessable":
                    raise ValueError("Eligible publications require a completed screening assessment")
                item.validate_criterion_ids(topic_ids, constraint_ids)
                # Keeping the threshold separate lets us compare inclusion rules offline
                # using the same screening judgements.
                category = classify_relevance(item)
                score, relevant = derive_relevance(category, state.collection_settings.min_relevance_score)
                observation = ScreeningObservation(
                    **item.model_dump(exclude={"publication_id"}),
                    relevance_category=category, relevance_score=score, is_relevant=relevant,
                    topic_ids=item.confirmed_topic_ids,
                )
                assessed.append((Publication.model_validate({
                    **publication.model_dump(), **observation.model_dump(), "screened_iteration": row.iteration,
                }), observation))
            # Validate the entire batch before updating shared state so one malformed
            # response cannot leave only part of the batch marked as screened.
            for publication, observation in assessed:
                state.publications[positions[publication.publication_id]] = publication
                row.screening[publication.publication_id] = observation

    def _assess(self, state: ResearchState, tracker: APIUsageTracker) -> AssessmentResult:
        # Coverage describes the whole collection. Restrict synthesis to selected
        # papers so excluded records cannot supply findings.
        relevant = state.relevant_publications()
        if not relevant:
            return AssessmentResult(status="no_evidence")

        before = tracker.execution.copy()
        started = perf_counter()
        try:
            analysis = ResearchQuestionAnalysis(
                topics=state.research_topics, constraints=state.research_constraints,
                required_evidence=state.required_evidence,
            )
            result = self._llm_call(
                tracker, evaluate_assessment, state.research_question, analysis.model_dump(mode="json"),
                [publication.model_dump(mode="json") for publication in relevant],
                state.iteration_history[-1].coverage_after.model_dump(mode="json"),
            )
            assessment = AssessmentResult(status="completed", synthesis=EvidenceAssessment.model_validate(result))
        # Keep budget exhaustion distinct from an evidence judgement. A skipped
        # assessment tells us nothing about whether the evidence was sufficient.
        except BudgetExceededError:
            return AssessmentResult(status="skipped_budget", explanation="No API budget remained for assessment.")
        except (Exception, KeyboardInterrupt) as error:
            state.execution.status = "failed"
            state.execution.failure_stage = "assessment"
            state.execution.error_type = type(error).__name__
            assessment = AssessmentResult(status="failed", explanation="The Assessment Judge did not return a valid result.")
        assessment.model = ASSESSMENT_MODEL
        assessment.usage = IterationUsage(
            api_calls=tracker.execution["api_calls"] - before["api_calls"],
            tokens_used=tracker.execution["tokens_used"] - before["tokens_used"],
            elapsed_seconds=perf_counter() - started,
        )
        return assessment

    def _execution_limit(self, state, tracker):
        if state.execution.iteration >= self.limits.max_iterations:
            return "iteration_limit_reached"
        if not tracker.remaining_api_calls() or not tracker.remaining_tokens():
            return "budget_exhausted"
        return None
