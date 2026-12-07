"""Offline compatibility tests for the legacy subquestion Planner."""
import types
from unittest.mock import Mock

import pytest
from archive import legacy_planner as planner

RQ = "How do research agents support literature exploration?"
SQS = [planner.Subquestion(id=f"subq{i}", question=f"Question {i}?") for i in range(1, 4)]


def query(text, *ids):
    return planner.SearchQuery(query=text, subquestion_ids=list(ids))


def plan(queries, subquestions=None, rq=RQ):
    return planner.ResearchPlan(
        research_question=rq,
        subquestions=SQS if subquestions is None else subquestions,
        search_queries=queries,
        reasoning="Test rationale",
    )


def fake_response(monkeypatch, result):
    parse = Mock(return_value=types.SimpleNamespace(output_parsed=result))
    monkeypatch.setattr(planner, "client", types.SimpleNamespace(responses=types.SimpleNamespace(parse=parse)))
    return parse


def diagnostic(**updates):
    return dict(subquestion_id='subq1', retrieved_count=8, screened_count=8,
                relevant_count=1, relevance_rate=0.125, **updates)


def test_requery_diagnostics_sent_to_api(monkeypatch):
    import json
    parse = fake_response(monkeypatch, plan([query('new measurement evidence', 'subq1')]))
    request = planner.PlannerRequest(original_rq=RQ, mode='requery', targets=['subq1'],
        existing_subquestions=SQS, target_diagnostics=[diagnostic()])
    planner.plan_research(request)
    context = json.loads(parse.call_args.kwargs['input'][1]['content'])
    assert context['target_diagnostics'] == [diagnostic()]
    assert 'not\n  merely reordering or synonym substitution' in planner.PLANNER_SYSTEM_PROMPT


@pytest.mark.parametrize('updates', [
    {'relevant_count': 9}, {'retrieved_count': -1}, {'screened_count': 9},
    {'relevance_rate': 12.5}, {'relevance_rate': 0.5}, {'relevance_rate': None},
    {'screened_count': 7}, {'retrieved_count': True},
])
def test_invalid_diagnostic_counts_rejected(updates):
    with pytest.raises(ValueError):
        planner.SubquestionDiagnostics(**{**diagnostic(), **updates})


@pytest.mark.parametrize('retrieved,screened,relevant', [(0, 0, 0), (3, 1, 1)])
def test_diagnostic_rate_null_for_empty_or_incomplete_screening(retrieved, screened, relevant):
    item = planner.SubquestionDiagnostics(subquestion_id='subq1', retrieved_count=retrieved,
        screened_count=screened, relevant_count=relevant, relevance_rate=None)
    assert item.relevance_rate is None


@pytest.mark.parametrize('mode,targets,items', [
    ('initial', [], [diagnostic()]),
    ('requery', ['subq1'], [diagnostic(), diagnostic()]),
    ('requery', ['subq1', 'subq2'], [diagnostic()]),
    ('requery', ['subq2'], [diagnostic()]),
])
def test_invalid_diagnostic_target_associations_rejected(mode, targets, items):
    with pytest.raises(ValueError):
        planner.PlannerRequest(original_rq=RQ, mode=mode, targets=targets,
            existing_subquestions=SQS, target_diagnostics=items)


def test_initial_plan_accepts_shared_query(monkeypatch):
    result = plan([query("retrieval screening", "subq1", "subq2"), query("synthesis", "subq3")])
    parse = fake_response(monkeypatch, result)
    assert planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode="initial")) == result
    assert parse.call_count == 1


def test_initial_rejects_missing_mapping(monkeypatch):
    fake_response(monkeypatch, plan([query("retrieval", "subq1"), query("screening", "subq2")]))
    with pytest.raises(ValueError, match="Exactly one"):
        planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode="initial"))


@pytest.mark.parametrize('count', [0, 1, 5])
def test_initial_rejects_out_of_range_subquestions(monkeypatch, count):
    sqs = [planner.Subquestion(id=f'subq{i}', question=f'Aspect {i}?') for i in range(1, count + 1)]
    fake_response(monkeypatch, plan([query(f'search {sq.id}', sq.id) for sq in sqs], sqs))
    with pytest.raises(ValueError, match="2–4"):
        planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode="initial"))


@pytest.mark.parametrize('count', [2, 3, 4])
def test_initial_accepts_supported_subquestion_counts(monkeypatch, count):
    sqs = [planner.Subquestion(id=f'subq{i}', question=f'Aspect {i}?') for i in range(1, count + 1)]
    result = plan([query(f'search {sq.id}', sq.id) for sq in sqs], sqs)
    fake_response(monkeypatch, result)
    assert planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode='initial')) == result


def test_requery_accepts_only_targets_and_shared_query(monkeypatch):
    result = plan([query("alternative research terminology", "subq1", "subq3")])
    fake_response(monkeypatch, result)
    request = planner.PlannerRequest(
        original_rq=RQ, mode="requery", targets=["subq1", "subq3"],
        existing_subquestions=SQS, queries_already_run=[query("old terms", "subq1")],
    )
    assert planner.plan_research(request) == result


def test_requery_rejects_modified_subquestion(monkeypatch):
    modified = [planner.Subquestion(id="subq1", question="Changed?"), *SQS[1:]]
    fake_response(monkeypatch, plan([query("new", "subq1")], modified))
    with pytest.raises(ValueError, match="preserve"):
        planner.plan_research(planner.PlannerRequest(
            original_rq=RQ, mode="requery", targets=["subq1"], existing_subquestions=SQS
        ))


@pytest.mark.parametrize("bad_queries,pattern", [
    ([query("new", "subq1"), query("another", "subq1")], "Exactly one"),
    ([query("new", "subq2")], "non-requested"),
    ([query("  OLD   TERMS ", "subq1")], "previously executed"),
    ([query("new", "subq1"), query(" NEW ", "subq1")], "duplicate"),
])
def test_requery_rejects_invalid_queries(monkeypatch, bad_queries, pattern):
    fake_response(monkeypatch, plan(bad_queries))
    with pytest.raises(ValueError, match=pattern):
        planner.plan_research(planner.PlannerRequest(
            original_rq=RQ, mode="requery", targets=["subq1"],
            existing_subquestions=SQS, queries_already_run=[query("old terms", "subq1")]
        ))


def test_invalid_request_fails_before_api(monkeypatch):
    parse = fake_response(monkeypatch, None)
    with pytest.raises(ValueError, match="existing subquestions"):
        planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode="requery", targets=["subq1"]))
    parse.assert_not_called()


def test_original_question_cannot_change(monkeypatch):
    fake_response(monkeypatch, plan([query("one", "subq1"), query("two", "subq2"), query("three", "subq3")], rq="Different"))
    with pytest.raises(ValueError, match="original research question"):
        planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode="initial"))


@pytest.mark.parametrize('returned_id', ['SUBQ2', ' subq2 ', ' Subq2 '])
def test_requery_canonicalises_target_id_case_and_whitespace(monkeypatch, returned_id):
    fake_response(monkeypatch, plan([query('new terms', returned_id)]))
    request = planner.PlannerRequest(
        original_rq=RQ, mode='requery', targets=['subq2'], existing_subquestions=SQS,
    )
    result = planner.plan_research(request)
    assert result.search_queries[0].subquestion_ids == ['subq2']
    assert result.subquestions == SQS


def test_initial_canonicalises_query_references(monkeypatch):
    fake_response(monkeypatch, plan([
        query('first terms', 'SUBQ1'), query('second terms', 'SUBQ2'), query('third terms', 'SUBQ3'),
    ]))
    result = planner.plan_research(planner.PlannerRequest(original_rq=RQ, mode='initial'))
    assert [q.subquestion_ids for q in result.search_queries] == [['subq1'], ['subq2'], ['subq3']]


@pytest.mark.parametrize('ids,pattern', [
    (['sq1'], 'non-requested'),
    (['sq999'], 'non-requested'),
    (['subq2', 'SUBQ2'], 'unique'),
])
def test_id_canonicalisation_preserves_target_and_duplicate_checks(monkeypatch, ids, pattern):
    fake_response(monkeypatch, plan([query('new terms', *ids)]))
    with pytest.raises(ValueError, match=pattern):
        planner.plan_research(planner.PlannerRequest(
            original_rq=RQ, mode='requery', targets=['subq2'], existing_subquestions=SQS,
        ))


@pytest.mark.parametrize('identifier', ['SQ1', 'sq1', 'Subq1', 'subq0', 'subq01', 'subqA', ' subq1 '])
def test_subquestion_schema_rejects_noncanonical_ids(identifier):
    with pytest.raises(ValueError, match='pattern'):
        planner.Subquestion(id=identifier, question='Aspect?')


def test_subquestion_schema_exposes_id_pattern():
    schema = planner.Subquestion.model_json_schema()
    assert schema['properties']['id']['pattern'] == r'^subq[1-9][0-9]*$'


def requery_wire_request(targets=None):
    return planner.PlannerRequest(
        original_rq=RQ, mode='requery', targets=targets or ['subq2'],
        existing_subquestions=[planner.Subquestion(id=f'subq{i}', question=f'Aspect {i}?') for i in range(1, 4)],
        queries_already_run=[query('previous search', 'subq2')],
    )


def wire_payload(request, queries):
    return {'research_question': request.original_rq,
            'subquestions': [sq.model_dump() for sq in request.existing_subquestions],
            'search_queries': queries, 'reasoning': 'Targeted refinement'}


def test_requery_response_requires_exactly_one_slot_for_subq2():
    from openai.lib._pydantic import to_strict_json_schema
    from tests.api_schema_checks import assert_closed_schema
    request = requery_wire_request()
    model = planner._requery_response_format(request)
    schema = to_strict_json_schema(model)
    assert_closed_schema(schema)
    assert schema['$defs']['RequeryQueries']['required'] == ['target_1']
    assert schema['$defs']['RequeryTarget1']['properties']['subquestion_id']['const'] == 'subq2'
    response = model.model_validate(wire_payload(request, {'target_1': {'subquestion_id': 'subq2', 'query': 'alternative search'}}))
    result = planner._decode_requery_response(response)
    assert type(result) is planner.ResearchPlan
    assert result.search_queries == [query('alternative search', 'subq2')]


@pytest.mark.parametrize('queries', [
    {},
    {'target_1': {'subquestion_id': 'subq2', 'query': 'a'},
     'target_2': {'subquestion_id': 'subq2', 'query': 'b'},
     'target_3': {'subquestion_id': 'subq2', 'query': 'c'}},
    [{'query': text, 'subquestion_ids': ['subq2']} for text in ['a', 'b', 'c']],
    {'target_1': {'subquestion_id': 'subq1', 'query': 'wrong target'}},
])
def test_requery_wire_rejects_missing_excess_or_wrong_mappings(queries):
    from pydantic import ValidationError
    request = requery_wire_request()
    with pytest.raises(ValidationError):
        planner._requery_response_format(request).model_validate(wire_payload(request, queries))


def test_requery_wire_preserves_shared_queries_without_discarding_targets(monkeypatch):
    import json
    request = requery_wire_request(['subq1', 'subq3'])
    payload = wire_payload(request, {
        'target_1': {'subquestion_id': 'subq1', 'query': 'Shared scholarly query'},
        'target_2': {'subquestion_id': 'subq3', 'query': ' SHARED scholarly query '},
    })
    def parse(**kwargs):
        return types.SimpleNamespace(output_parsed=kwargs['text_format'].model_validate_json(json.dumps(payload)))
    mock = Mock(side_effect=parse)
    monkeypatch.setattr(planner, 'client', types.SimpleNamespace(responses=types.SimpleNamespace(parse=mock)))
    result = planner.plan_research(request)
    assert result.search_queries == [query('Shared scholarly query', 'subq1', 'subq3')]
    assert result.subquestions == request.existing_subquestions
    assert result.research_question == request.original_rq
    mock.assert_called_once()


def test_preparsed_three_queries_for_subq2_are_still_rejected(monkeypatch):
    request = requery_wire_request()
    fake_response(monkeypatch, plan([query(text, 'subq2') for text in ['a', 'b', 'c']],
                                   request.existing_subquestions))
    with pytest.raises(ValueError, match="Exactly one query mapping required per target:.*subq2.*3"):
        planner.plan_research(request)
