"""Orchestrate preliminary academic literature exploration."""

import copy

from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.Experiments.planner_query_formats import PlannerRequest, plan_research
from archive.legacy_planner import PlannerRequest as LegacyPlannerRequest
from archive.legacy_planner import plan_research as plan_legacy_research
from agent.openalex_retrieval import retrieve_baseline_publications as search_openalex
from archive.legacy_planner import ResearchPlan, SearchQuery, Subquestion
from archive.legacy_screening_judge import evaluate_screening_batch
from agent.report_write import write_report
from archive.legacy_assessment_judge import ASSESSMENT_FORMAT_VERSION, evaluate_assessment
from datetime import datetime
from pathlib import Path
from time import perf_counter



class ResearchController:
    def __init__(
        self,
        max_iterations=2,
        max_api_calls=20,
        max_tokens=15000,
        openalex_page_size=3,
    ):
        self.max_iterations = max_iterations
        self.max_api_calls = max_api_calls
        self.max_tokens = max_tokens
        self.openalex_page_size = openalex_page_size
        self.tracker = None

    def _check_budget(self):
        self.tracker.check_budget()

    def _initial_plan(self, research_question: str) -> ResearchPlan:
        query = plan_research(
            PlannerRequest(research_question=research_question, search_strategy="Q2"),
            tracker=self.tracker,
            model="gpt-4o-mini",
        )
        # The existing evidence and requery pipeline still keys coverage by subquestion ID.
        return ResearchPlan(
            research_question=research_question,
            subquestions=[Subquestion(id="subq1", question=research_question)],
            search_queries=[SearchQuery(query=query.query, subquestion_ids=["subq1"])],
            reasoning=query.justification,
        )

    @staticmethod
    def _query_key(query):
        return " ".join(query.casefold().split())

    
    def coverage_counts(self, state):
        """Count distinct relevant publications retrieved for each subquestion."""
        return {sid: item['relevant_count'] for sid, item in self.retrieval_diagnostics(state).items()}

    def retrieval_diagnostics(self, state):
        """Describe accumulated unique evidence without treating unscreened as irrelevant."""
        diagnostics = {}
        for sq in state['plan'].get('subquestions', []):
            publications = {p['publication_id']: p for p in state['publications']
                            if sq['id'] in p.get('retrieved_for_subquestion_ids', [])}
            retrieved = len(publications)
            screened = sum(p.get('relevance_score') is not None for p in publications.values())
            relevant = sum((p.get('relevance_score') or 0) >= 3 for p in publications.values())
            diagnostics[sq['id']] = {
                'subquestion_id': sq['id'], 'retrieved_count': retrieved,
                'relevant_count': relevant, 'screened_count': screened,
                'relevance_rate': relevant / retrieved if retrieved and screened == retrieved else None,
            }
        return diagnostics

    def run(self, research_question, state, min_citations=0, year_from=None, year_to=None):
        if type(min_citations) is not int or min_citations < 0:
            raise ValueError("min_citations must be a non-negative integer.")
        if year_from is not None and type(year_from) is not int:
            raise ValueError("year_from must be an integer or None.")
        if year_to is not None and type(year_to) is not int:
            raise ValueError("year_to must be an integer or None.")
        if year_from is not None and year_to is not None and year_from > year_to:
            raise ValueError("year_from cannot exceed year_to.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        self.min_citations, self.year_from, self.year_to = min_citations, year_from, year_to
        start_time = perf_counter()
        state["research_question"] = research_question
        state["execution"]["status"] = "running"
        self.tracker = APIUsageTracker(
            state["execution"],
            UsageLimits(max_api_calls=self.max_api_calls, max_tokens=self.max_tokens),
        )
        try:
            if not state["plan"]:
                plan = self._initial_plan(research_question)
                state["plan"] = plan.model_dump()
                state["plan_history"].append(copy.deepcopy(state["plan"]))
                self.queue_plan_queries(state)
            elif state["plan"].get("research_question") != research_question:
                raise ValueError("Saved plan does not match research question")

            while state["execution"]["iteration"] < self.max_iterations:
                self._check_budget()
                if not state["pending_search_queries"]:
                    state["execution"]["status"] = "no_new_queries"
                    break
                state["execution"]["iteration"] += 1
                self.retrieve_publications(state)
                self.deduplicate_publications(state)
                self.evaluate_screening(state)

                diagnostics = self.retrieval_diagnostics(state)
                counts = {sid: item['relevant_count'] for sid, item in diagnostics.items()}
                targets = [sqid for sqid, count in counts.items() if count < 2]
                if not targets:
                    state["execution"]["status"] = "coverage_met"
                    break
                if state["execution"]["iteration"] >= self.max_iterations:
                    state["execution"]["status"] = "operational_limit_reached"
                    break

                # The Planner does not alter subquestions or the original plan.
                history = [
                    SearchQuery(query=item["query"], subquestion_ids=item.get(
                        "subquestion_ids", [item["subquestion_id"]]
                    )) for item in state["search_history"]
                ]
                next_queries = plan_legacy_research(
                    LegacyPlannerRequest(
                        original_rq=research_question,
                        mode="requery",
                        targets=targets,
                        existing_subquestions=state["plan"]["subquestions"],
                        queries_already_run=history,
                        target_diagnostics=[diagnostics[sid] for sid in targets],
                    ),
                    tracker=self.tracker,
                )
                self._queue_search_queries(
                    state, [q.model_dump() for q in next_queries.search_queries],
                    allowed_ids=targets,
                )
                if not state["pending_search_queries"]:
                    state["execution"]["status"] = "no_new_queries"
                    break
            if state["execution"]["status"] == "running":
                state["execution"]["status"] = "operational_limit_reached"
        except BudgetExceededError:
            state["execution"]["status"] = "operational_limit_reached"
        except Exception:
            state["execution"]["status"] = "failed"
            raise
        finally:
            # Keep successful retrievals if a later request fails or hits budget
            # before the normal deduplication/screening stage is reached.
            if state.get("_new_publications"):
                self.deduplicate_publications(state)
            state.pop("_new_publications", None)
            state["execution"]["runtime_seconds"] = round(perf_counter() - start_time, 2)
            counts = self.coverage_counts(state)
            state['retrieval_diagnostics'] = self.retrieval_diagnostics(state)
            state["execution"]["unresolved_subquestion_ids"] = [
                sqid for sqid, count in counts.items() if count < 2
            ]
            state["assessment_results"] = {
                "coverage_counts": counts,
                "subquestions_needing_search": state["execution"]["unresolved_subquestion_ids"],
                "justification": "Operational coverage only; semantic evidence assessment pending.",
            }

        # One post-loop semantic assessment. If budget is exhausted, retain
        # deterministic coverage and report the missing synthesis transparently.
        relevant = [p for p in state["publications"] if (p.get("relevance_score") or 0) >= 3]
        state['assessment_results'].update(
            assessment_format_version=ASSESSMENT_FORMAT_VERSION, assessment_status='pending')
        try:
            synthesis = evaluate_assessment(
                plan=ResearchPlan.model_validate(state["plan"]),
                publications=relevant,
                publication_mappings={
                    sq["id"]: [
                        p["publication_id"]
                        for p in relevant
                        if sq["id"] in p.get("retrieved_for_subquestion_ids", [])
                    ]
                    for sq in state["plan"]["subquestions"]
                },
                coverage_counts=state["assessment_results"]["coverage_counts"],
                execution_status=state["execution"]["status"],
                tracker=self.tracker,
            )
            if synthesis is not None:
                state["assessment_results"].update(synthesis.model_dump(), assessment_status='completed')
            else:
                state['assessment_results'].update(
                    assessment_status='no_evidence', evidence_sufficient=False,
                    justification='No screened-relevant publications were available for synthesis.')
        except BudgetExceededError:
            state['assessment_results']['assessment_status'] = 'skipped_budget'
            state["assessment_results"]["justification"] = (
                "Post-loop assessment skipped: API budget exhausted; coverage counts remain available."
            )
        except Exception as error:
            state['assessment_results'].update(
                assessment_status='failed', failure_type=type(error).__name__,
                justification='Post-loop assessment failed; no completed synthesis is available.')
            state['execution']['status'] = 'failed'
            raise
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(__file__).resolve().parents[1] / "reports" / f"literature_report_{timestamp}.txt"
        state["draft_report"] = write_report(state, output_path=output_path)
        return state

    def _queue_search_queries(self, state, queries, allowed_ids=None):
        """Queue unique searches while retaining all intended subquestion IDs."""
        allowed = set(allowed_ids) if allowed_ids is not None else None
        valid = {sq["id"] for sq in state["plan"]["subquestions"]}
        history = {self._query_key(r["query"]) for r in state["search_history"]}
        pending = {
            self._query_key(item["query"]): item
            for item in state["pending_search_queries"]
        }
        for entry in queries:
            ids = list(dict.fromkeys(entry["subquestion_ids"]))
            if allowed is not None:
                ids = [sqid for sqid in ids if sqid in allowed]
            if not ids:
                continue
            if set(ids) - valid:
                raise ValueError("Query references unknown subquestions")
            query = entry["query"].strip()
            key = self._query_key(query)
            if not key or key in history:
                continue
            if key in pending:
                current = pending[key]
                current_ids = current.get("subquestion_ids") or [current["subquestion_id"]]
                current["subquestion_ids"] = list(dict.fromkeys(current_ids + ids))
            else:
                item = {
                    "query": query,
                    "subquestion_ids": ids,
                    # Retain legacy field until shared_state.py is updated.
                    "subquestion_id": ids[0],
                }
                state["pending_search_queries"].append(item)
                pending[key] = item

    def queue_plan_queries(self, state):
        self._queue_search_queries(state, state["plan"]["search_queries"])

    def retrieve_publications(self, state):
        """Retrieve the current query queue before research-level assessment."""
        state["_new_publications"] = []

        # Finish all currently planned queries before assessing evidence.
        # Budget checks still apply to every retrieval call.
        max_queries_per_iteration = len(state["pending_search_queries"])

        for _ in range(max_queries_per_iteration):
            if not state["pending_search_queries"]:
                break

            self._check_budget()

            item = state["pending_search_queries"][0]

            publications = search_openalex(
                query=item["query"],
                max_results=self.openalex_page_size,
                min_citations=self.min_citations,
                year_from=self.year_from,
                year_to=self.year_to,
                tracker=self.tracker, retain_missing_abstracts=False,
            )

            state["pending_search_queries"].pop(0)

            state["search_history"].append({
                "query": item["query"],
                "subquestion_id": item["subquestion_id"],
                "subquestion_ids": item.get("subquestion_ids", [item["subquestion_id"]]),
                "iteration": state["execution"]["iteration"],
                "results_count": len(publications),
            })

            for publication in publications:
                authors = publication.get("authors", [])

                if isinstance(authors, str):
                    authors = [
                        author.strip()
                        for author in authors.split(";")
                        if author.strip()
                    ]

                state["_new_publications"].append({
                    "publication_id": publication["publication_id"],
                    "title": publication.get("title", ""),
                    "abstract": publication.get("abstract", ""),
                    "authors": authors,
                    "publication_year": publication.get("publication_year"),
                    "doi": publication.get("doi") or None,
                    "work_type": publication.get("work_type"),
                    "cited_by_count": publication.get("cited_by_count"),
                    "relevance_score": None,
                    "relevance_justification": None,
                    "key_findings": [],
                    "gaps_by_subquestion": {},
                    "retrieved_for_subquestion_ids": list(dict.fromkeys(
                        item.get("subquestion_ids") or [item["subquestion_id"]]
                    )),
                })

    def deduplicate_publications(self, state):
        """Merge retrieval associations across queries and prior iterations."""
        by_id = {}
        by_doi = {}

        def doi_key(publication):
            doi = publication.get("doi")
            if not doi:
                return None
            return doi.strip().casefold().removeprefix("https://doi.org/").removeprefix("http://doi.org/").removeprefix("doi:")

        def index(publication):
            if publication.get("publication_id"):
                by_id[publication["publication_id"]] = publication
            if doi_key(publication):
                by_doi[doi_key(publication)] = publication

        for publication in state["publications"]:
            index(publication)

        for publication in state.get("_new_publications", []):
            publication_id = publication.get("publication_id")
            existing = (by_id.get(publication_id) if publication_id else None)
            if existing is None:
                existing = by_doi.get(doi_key(publication)) if doi_key(publication) else None
            if existing is None:
                state["publications"].append(publication)
                index(publication)
                continue

            old_ids = existing.get("retrieved_for_subquestion_ids", [])
            new_ids = list(dict.fromkeys(
                old_ids + publication.get("retrieved_for_subquestion_ids", [])
            ))
            if new_ids != old_ids:
                existing["retrieved_for_subquestion_ids"] = new_ids
            # Preserve the canonical ID already used by publication_mappings.
            if publication_id:
                by_id[publication_id] = existing
            if doi_key(publication):
                by_doi[doi_key(publication)] = existing
        state["_new_publications"] = []

    def evaluate_screening(self, state):
        """Screen only publications that have not yet been evaluated."""
        batch_size = 4

        pending = [
            p for p in state["publications"]
            if p.get("relevance_score") is None
        ]

        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]

            result = evaluate_screening_batch(
                research_question=state["research_question"],
                subquestions=state["plan"]["subquestions"],
                publications=batch,
                tracker=self.tracker,
            )

            publications_by_id = {
                p["publication_id"]: p for p in batch
            }

            for item in result.results:
                publication = publications_by_id[item.publication_id]

                publication["relevance_score"] = item.relevance_score
                publication["relevance_justification"] = item.relevance_justification
                publication["key_findings"] = item.key_findings
                publication["gaps_by_subquestion"] = item.gaps_by_subquestion
