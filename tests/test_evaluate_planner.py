"""Offline checks of planner evaluation, metrics and unassigned human ratings."""
from copy import deepcopy
import json
from unittest.mock import Mock

import pytest

from agent.planner import ResearchPlan
from evaluation import evaluate_planner as evaluator


def valid_plan(request):
    subquestions = [sq.model_dump() for sq in request.existing_subquestions] or [
        {'id': f'subq{i}', 'question': f'Aspect {i}?'} for i in range(1, 4)
    ]
    targets = request.targets or [sq['id'] for sq in subquestions]
    return {
        'research_question': request.original_rq, 'subquestions': subquestions,
        'search_queries': [{'query': f'{"alternative" if request.mode == "requery" else "new"} scholarly terms {sid}', 'subquestion_ids': [sid]} for sid in targets],
        'reasoning': 'Synthetic rationale',
    }


def test_resolved_requery_retains_diagnostics_with_actual_ids():
    from agent.planner import PlannerRequest
    request = PlannerRequest(original_rq='Question?', mode='requery', targets=['subq12'],
        existing_subquestions=[{'id': f'subq1{i}', 'question': text} for i, text in enumerate(
            ['First aspect?', 'Second aspect?', 'Third aspect?'], 1)],
        target_diagnostics=[{'subquestion_id': 'subq12', 'retrieved_count': 4,
            'screened_count': 4, 'relevant_count': 1, 'relevance_rate': 0.25}])
    parent = {'status': 'accepted', 'plan': {
        'research_question': 'Question?',
        'subquestions': [{'id': f'subq2{i}', 'question': text} for i, text in enumerate(
            ['First aspect?', 'Second aspect?', 'Third aspect?'], 1)],
        'search_queries': [{'query': f'search {i}', 'subquestion_ids': [f'subq2{i}']}
                           for i in range(1, 4)], 'reasoning': 'Original plan',
    }}
    resolved = evaluator.resolve_requery({'depends_on': 'original'}, request, {'original': parent})
    assert resolved.targets == ['subq22']
    assert resolved.target_diagnostics[0].model_dump() == {
        'subquestion_id': 'subq22', 'retrieved_count': 4, 'screened_count': 4,
        'relevant_count': 1, 'relevance_rate': 0.25,
    }
    assert request.target_diagnostics[0].subquestion_id == 'subq12'


def resolved_default_cases():
    outcomes = {}
    prepared = []
    for case, request in evaluator.load_cases(evaluator.DEFAULT_INPUT):
        if request.mode == 'requery':
            request = evaluator.resolve_requery(case, request, outcomes)
        prepared.append((case, request))
        outcomes[case['name']] = {'status': 'accepted', 'plan': valid_plan(request)}
    return prepared


def test_default_cases_validate_and_list_without_api_calls(monkeypatch):
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    cases = evaluator.load_cases(evaluator.DEFAULT_INPUT)
    assert len(cases) == 6
    assert {request.mode for _, request in cases} == {'initial', 'requery'}
    assert evaluator.main(['--validate']) == 0
    assert evaluator.main(['--list']) == 0
    call.assert_not_called()


def test_saved_plans_round_trip_and_leave_reviews_blank(tmp_path, monkeypatch):
    cases = evaluator.load_cases(evaluator.DEFAULT_INPUT)
    plans = tmp_path / 'plans.json'
    raw = {case['name']: valid_plan(request) for case, request in resolved_default_cases()}
    plans.write_text(json.dumps(raw))
    before = plans.read_bytes()
    output = tmp_path / 'results.json'
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--plans', str(plans), '--output', str(output)]) == 0
    saved = json.loads(output.read_text())
    assert saved['summary']['accepted_cases'] == 6
    assert saved['summary']['acceptance_rate'] == 1
    assert saved['summary']['duplicate_query_rate'] == 0
    for row in saved['outcomes']:
        assert row['metrics']['target_coverage'] == 1
        assert row['raw_plan'] == raw[row['case']]
        assert all(item['score'] is None for item in row['human_review']['criteria'].values())
        assert ('requery_novelty' in row['human_review']['criteria']) == (row['mode'] == 'requery')
    assert plans.read_bytes() == before
    call.assert_not_called()
    with pytest.raises(SystemExit):
        evaluator.main(['--plans', str(plans), '--output', str(output)])


@pytest.mark.parametrize('mutation,failed_check', [
    ('rq', 'original_question_preserved'),
    ('count', 'initial_subquestion_count'),
    ('duplicate', 'queries_nonempty_and_distinct'),
    ('target', 'only_allowed_target_ids'),
    ('missing', 'exactly_one_mapping_per_target'),
])
def test_initial_structural_errors_are_measured(mutation, failed_check):
    request = evaluator.load_cases(evaluator.DEFAULT_INPUT)[0][1]
    plan = valid_plan(request)
    if mutation == 'rq':
        plan['research_question'] = 'Changed question'
    elif mutation == 'count':
        plan['subquestions'] = plan['subquestions'][:1]
    elif mutation == 'duplicate':
        plan['search_queries'][1]['query'] = plan['search_queries'][0]['query'].upper()
    elif mutation == 'target':
        plan['search_queries'][0]['subquestion_ids'] = ['UNKNOWN']
    elif mutation == 'missing':
        plan['search_queries'].pop()
    outcome = evaluator.evaluate_plan(request, plan)
    assert outcome['status'] == 'invalid_structure'
    assert outcome['checks'][failed_check] is False
    if mutation == 'duplicate':
        assert outcome['metrics']['duplicate_query_count'] == 1
    if mutation == 'missing':
        assert outcome['metrics']['target_coverage'] == pytest.approx(2 / 3)


@pytest.mark.parametrize('count', [0, 1, 2, 3, 4, 5])
def test_initial_count_boundaries_match_planner(count):
    request = evaluator.PlannerRequest(original_rq='Question?', mode='initial')
    raw = {'research_question': request.original_rq,
           'subquestions': [{'id': f'subq{i}', 'question': f'Aspect {i}?'} for i in range(1, count + 1)],
           'search_queries': [{'query': f'search {i}', 'subquestion_ids': [f'subq{i}']}
                              for i in range(1, count + 1)], 'reasoning': 'Boundary test'}
    outcome = evaluator.evaluate_plan(request, raw)
    assert outcome['checks']['initial_subquestion_count'] == (2 <= count <= 4)
    assert (outcome['status'] == 'accepted') == (2 <= count <= 4)


@pytest.mark.parametrize('position', [3, 4])
def test_two_subquestion_parent_does_not_redirect_missing_positional_target(position):
    parent_request = evaluator.PlannerRequest(original_rq='Question?', mode='initial')
    raw = valid_plan(parent_request)
    raw['subquestions'] = raw['subquestions'][:2]
    raw['search_queries'] = raw['search_queries'][:2]
    parent = evaluator.evaluate_plan(parent_request, raw)
    assert parent['status'] == 'accepted'
    child = evaluator.PlannerRequest(original_rq='Question?', mode='requery')
    with pytest.raises(ValueError, match='no requested target position'):
        evaluator.resolve_requery({'depends_on': 'parent', 'target_positions': [position]},
                                  child, {'parent': parent})
    resolved = evaluator.resolve_requery({'depends_on': 'parent', 'target_positions': 'all'},
                                        child, {'parent': parent})
    assert resolved.targets == ['subq1', 'subq2']


def test_schema_rejection_is_counted_without_inventing_metrics():
    request = evaluator.load_cases(evaluator.DEFAULT_INPUT)[0][1]
    outcome = evaluator.evaluate_plan(request, {'reasoning': 'Incomplete'})
    assert outcome['status'] == 'invalid_schema'
    assert 'metrics' not in outcome
    summary = evaluator.summarise([outcome])
    assert summary['acceptance_rate'] == 0
    assert summary['checks']['schema_valid'] == {'passed': 0, 'evaluated': 1, 'pass_rate': 0}
    assert summary['duplicate_query_rate'] is None


@pytest.mark.parametrize('identifier', ['SQ1', 'sq1', 'Subq1', 'subq0'])
def test_noncanonical_plan_id_is_invalid_schema(identifier):
    request = evaluator.PlannerRequest(original_rq='Question?', mode='initial')
    raw = valid_plan(request)
    raw['subquestions'][0]['id'] = identifier
    assert evaluator.evaluate_plan(request, raw)['status'] == 'invalid_schema'


def test_requery_measures_normalisation_and_preservation():
    request = resolved_default_cases()[3][1]
    plan = valid_plan(request)
    plan['search_queries'][0]['subquestion_ids'] = [' SUBQ2 ']
    before = deepcopy(plan)
    outcome = evaluator.evaluate_plan(request, plan)
    assert outcome['status'] == 'accepted'
    assert outcome['raw_checks']['only_allowed_target_ids'] is False
    assert outcome['checks']['only_allowed_target_ids'] is True
    assert outcome['id_normalisation_applied'] is True
    assert plan == before
    plan['subquestions'][0]['question'] = 'Modified wording'
    plan['search_queries'][0]['query'] = request.queries_already_run[0].query
    outcome = evaluator.evaluate_plan(request, plan)
    assert outcome['checks']['existing_subquestions_preserved'] is False
    assert outcome['checks']['queries_not_previously_executed'] is False
    assert outcome['metrics']['repeated_previous_query_count'] == 1


@pytest.mark.parametrize('problem', ['duplicate_name', 'invalid_targets', 'initial_context'])
def test_invalid_case_files_fail_preflight(tmp_path, problem):
    data = json.loads(evaluator.DEFAULT_INPUT.read_text())
    if problem == 'duplicate_name':
        data['cases'][1]['name'] = data['cases'][0]['name']
    elif problem == 'invalid_targets':
        data['cases'][3]['request']['targets'] = ['UNKNOWN']
    else:
        data['cases'][0]['request']['targets'] = ['subq1']
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evaluator.load_cases(path)


def test_live_path_records_rejections_and_stops_on_service_error(tmp_path, monkeypatch):
    cases = evaluator.load_cases(evaluator.DEFAULT_INPUT)
    call = Mock(side_effect=[
        ResearchPlan.model_validate(valid_plan(cases[0][1])),
        ValueError('Rejected query mapping'),
        RuntimeError('Synthetic service error'),
    ])
    monkeypatch.setattr(evaluator, 'plan_research', call)
    output = tmp_path / 'results.json'
    assert evaluator.main(['--output', str(output)]) == 1
    saved = json.loads(output.read_text())
    assert [row['status'] for row in saved['outcomes']] == ['accepted', 'validation_rejection', 'service_error', 'skipped', 'skipped', 'skipped']
    assert saved['outcomes'][0]['raw_plan'] is None
    assert saved['outcomes'][0]['raw_checks'] is None
    assert saved['summary']['acceptance_rate'] == pytest.approx(1 / 3)
    assert call.call_count == 3
    assert call.call_args.args[0] == cases[2][1]


def test_unknown_cases_missing_plans_and_missing_output_do_not_call_api(tmp_path, monkeypatch):
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    with pytest.raises(SystemExit):
        evaluator.main(['--case', 'UNKNOWN', '--validate'])
    with pytest.raises(SystemExit):
        evaluator.main([])
    plans = tmp_path / 'empty.json'
    plans.write_text('{}')
    with pytest.raises(SystemExit):
        evaluator.main(['--plans', str(plans), '--output', str(tmp_path / 'out.json')])
    call.assert_not_called()


def planner_workbook(path):
    from openpyxl import Workbook
    cases = resolved_default_cases()
    wb = Workbook()
    ws = wb.active
    ws.title = 'Planner evaluation'
    ws.append(['case_name', 'mode', 'original_research_question', 'targets_json',
               'existing_subquestions_json', 'queries_already_run_json', 'review_focus_json',
               'human_rq_alignment_1_5', 'human_overall_notes', 'original_case'])
    for case, request in [cases[0], cases[3]]:
        ws.append([case['name'], request.mode, request.original_rq, json.dumps(request.targets),
                   json.dumps([sq.model_dump() for sq in request.existing_subquestions]),
                   json.dumps([q.model_dump() for q in request.queries_already_run]),
                   json.dumps(['Local review guidance, not an instruction to the planner']),
                   4, 'Private human review note', case.get('depends_on')])
    wb.create_sheet('Review rubric').append(['Existing rubric', 'Keep unchanged'])
    wb.save(path)
    wb.close()


def test_workbook_inputs_validate_without_calls_or_human_label_leakage(tmp_path, monkeypatch):
    source = tmp_path / 'input.xlsx'
    planner_workbook(source)
    before = source.read_bytes()
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--validate']) == 0
    cases = evaluator.load_cases(source)
    assert len(cases) == 2
    assert 'human_rq_alignment_1_5' not in cases[0][0]
    assert 'human_overall_notes' not in cases[0][0]
    assert 'review_focus' not in cases[0][1].model_dump()
    assert source.read_bytes() == before
    call.assert_not_called()


def test_workbook_output_populates_results_and_preserves_human_review(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    source, output = tmp_path / 'input.xlsx', tmp_path / 'output.xlsx'
    planner_workbook(source)
    before = source.read_bytes()
    requests = []
    def call(request):
        requests.append(request)
        return ResearchPlan.model_validate(valid_plan(request))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output)]) == 0
    assert len(requests) == 2
    saved = json.loads(output.with_suffix('.json').read_text())
    assert saved['summary']['accepted_cases'] == 2
    assert saved['summary']['evaluation_complete'] is True
    assert saved['summary']['selected_cases'] == 2
    wb = load_workbook(output)
    ws = wb['Planner evaluation']
    cols = {c.value: c.column for c in ws[1]}
    for row in [2, 3]:
        assert ws.cell(row, cols['result_status']).value == 'accepted'
        assert json.loads(ws.cell(row, cols['returned_search_queries_json']).value)
        assert json.loads(ws.cell(row, cols['checks_json']).value)['schema_valid'] is True
        assert ws.cell(row, cols['target_coverage']).value == 1
        assert ws.cell(row, cols['human_rq_alignment_1_5']).value == 4
        assert ws.cell(row, cols['human_overall_notes']).value == 'Private human review note'
    assert wb['Review rubric'].cell(1, 2).value == 'Keep unchanged'
    assert 'Current planner metrics' in wb.sheetnames
    wb.close()
    assert source.read_bytes() == before
    with pytest.raises(SystemExit):
        evaluator.main(['--input', str(source), '--output', str(output)])


def test_workbook_bad_json_prevents_all_calls(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    source = tmp_path / 'input.xlsx'
    planner_workbook(source)
    wb = load_workbook(source)
    wb['Planner evaluation'].cell(3, 4, '[broken json')
    wb.save(source)
    wb.close()
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    with pytest.raises(ValueError, match='Row 3, targets_json'):
        evaluator.main(['--input', str(source), '--output', str(tmp_path / 'output.xlsx')])
    call.assert_not_called()


def test_excel_output_companion_overwrite_is_rejected(tmp_path, monkeypatch):
    source, output = tmp_path / 'input.xlsx', tmp_path / 'output.xlsx'
    planner_workbook(source)
    output.with_suffix('.json').write_text('Existing results')
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    with pytest.raises(SystemExit):
        evaluator.main(['--input', str(source), '--output', str(output)])
    assert output.with_suffix('.json').read_text() == 'Existing results'
    call.assert_not_called()


def test_workbook_service_failure_saves_partial_results(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    source, output = tmp_path / 'input.xlsx', tmp_path / 'output.xlsx'
    planner_workbook(source)
    case = evaluator.load_cases(source)[0][1]
    call = Mock(side_effect=[ResearchPlan.model_validate(valid_plan(case)), RuntimeError('Synthetic service error')])
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output)]) == 1
    wb = load_workbook(output)
    ws = wb['Planner evaluation']
    cols = {c.value: c.column for c in ws[1]}
    assert ws.cell(2, cols['result_status']).value == 'accepted'
    assert ws.cell(3, cols['result_status']).value == 'service_error'
    assert ws.cell(3, cols['error_type']).value == 'RuntimeError'
    assert ws.cell(3, cols['returned_search_queries_json']).value is None
    wb.close()


def dependency_scenarios(path, original_last=False):
    rq = 'How does remote work affect productivity and wellbeing?'
    original = {'name': 'RUN1_original', 'request': {'mode': 'initial', 'original_rq': rq}}
    child = {'name': 'RUN1_requery', 'depends_on': 'RUN1_original', 'request': {
        'mode': 'requery', 'original_rq': rq, 'targets': ['subq2'],
        'existing_subquestions': [
            {'id': 'subq1', 'question': 'Productivity?'}, {'id': 'subq2', 'question': 'Wellbeing?'},
            {'id': 'subq3', 'question': 'Other effects?'},
        ], 'queries_already_run': [{'query': 'independently supplied old query', 'subquestion_ids': ['subq2']}],
    }}
    path.write_text(json.dumps({'cases': [child, original] if original_last else [original, child]}))
    return rq


def actual_dependency_plan(rq):
    return ResearchPlan.model_validate({
        'research_question': rq, 'reasoning': 'Actual generated plan',
        'subquestions': [{'id': 'subq1', 'question': 'Other effects?'},
                         {'id': 'subq2', 'question': 'Productivity?'},
                         {'id': 'subq3', 'question': 'Wellbeing?'}],
        'search_queries': [{'query': 'actual shared search', 'subquestion_ids': ['subq1', 'subq3']},
                           {'query': 'actual productivity search', 'subquestion_ids': ['subq2']}],
    })


def test_requery_uses_exact_original_output_and_remaps_targets_by_question(tmp_path, monkeypatch):
    source, output = tmp_path / 'cases.json', tmp_path / 'results.json'
    rq = dependency_scenarios(source, original_last=True)
    original = actual_dependency_plan(rq)
    requests = []
    def call(request):
        requests.append(request.model_copy(deep=True))
        if request.mode == 'initial':
            return original
        assert request.existing_subquestions == original.subquestions
        assert request.queries_already_run == original.search_queries
        assert request.targets == ['subq3']  # Topic match, not suffix/position guessing.
        return ResearchPlan.model_validate(valid_plan(request))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output), '--case', 'RUN1_requery']) == 0
    assert [r.mode for r in requests] == ['initial', 'requery']
    saved = json.loads(output.read_text())
    child = saved['outcomes'][1]['request']
    assert child['existing_subquestions'] == original.model_dump()['subquestions']
    assert child['queries_already_run'] == original.model_dump()['search_queries']
    assert child['targets'] == ['subq3']


@pytest.mark.parametrize('failure', ['invalid_schema', 'invalid_structure', 'validation_rejection', 'service_error'])
def test_original_failure_skips_dependent_without_calling_planner(tmp_path, monkeypatch, failure):
    source, output = tmp_path / 'cases.json', tmp_path / 'results.json'
    rq = dependency_scenarios(source)
    if failure == 'validation_rejection':
        call = Mock(side_effect=ValueError('Invalid original plan'))
        args = []
    elif failure == 'service_error':
        call = Mock(side_effect=RuntimeError('Synthetic service error'))
        args = []
    else:
        plans = tmp_path / 'plans.json'
        original = actual_dependency_plan(rq).model_dump()
        if failure == 'invalid_schema':
            original = {'reasoning': 'Missing plan data'}
        else:
            original['research_question'] = 'Changed RQ'
        plans.write_text(json.dumps({'RUN1_original': original, 'RUN1_requery': original}))
        call = Mock(side_effect=AssertionError('Offline evaluation must not call planner'))
        args = ['--plans', str(plans)]
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output), *args]) == 1
    saved = json.loads(output.read_text())
    assert saved['outcomes'][1]['status'] == 'skipped'
    assert 'RUN1_original' in saved['outcomes'][1]['error_type']
    assert failure in saved['outcomes'][1]['error_type']
    assert saved['summary']['attempted_cases'] == 1
    assert call.call_count == (0 if args else 1)


def test_target_with_changed_meaning_is_skipped_even_if_id_matches(tmp_path, monkeypatch):
    source, output = tmp_path / 'cases.json', tmp_path / 'out.json'
    rq = dependency_scenarios(source)
    original = actual_dependency_plan(rq)
    # Reuse the old target ID with different wording: ID equality cannot prove topic equality.
    original.subquestions[1].id = 'subq3'
    original.search_queries[1].subquestion_ids = ['subq3']
    original.subquestions[2].id = 'subq2'
    original.subquestions[2].question = 'Screen time rather than wellbeing?'
    original.search_queries[0].subquestion_ids = ['subq1', 'subq2']
    call = Mock(return_value=original)
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output)]) == 1
    saved = json.loads(output.read_text())
    assert saved['outcomes'][1]['status'] == 'skipped'
    assert 'Cannot unambiguously map' in saved['outcomes'][1]['error_type']
    assert call.call_count == 1


def test_all_targets_follow_actual_decomposition_not_reference_wording(tmp_path, monkeypatch):
    source, output = tmp_path / 'cases.json', tmp_path / 'out.json'
    rq = dependency_scenarios(source)
    data = json.loads(source.read_text())
    data['cases'][1]['request']['targets'] = ['subq1', 'subq2', 'subq3']
    source.write_text(json.dumps(data))
    original = actual_dependency_plan(rq)
    for sq in original.subquestions:
        sq.question += ' New wording.'
    def call(request):
        if request.mode == 'initial':
            return original
        assert request.targets == [sq.id for sq in original.subquestions]
        assert request.existing_subquestions == original.subquestions
        return ResearchPlan.model_validate(valid_plan(request))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output)]) == 0


@pytest.mark.parametrize('problem', ['missing_parent', 'wrong_rq', 'wrong_mode'])
def test_invalid_dependencies_fail_before_calls(tmp_path, problem):
    source = tmp_path / 'cases.json'
    dependency_scenarios(source)
    data = json.loads(source.read_text())
    if problem == 'missing_parent':
        data['cases'][1]['depends_on'] = 'UNKNOWN'
    elif problem == 'wrong_rq':
        data['cases'][1]['request']['original_rq'] = 'Different RQ'
    else:
        data['cases'][0]['request']['mode'] = 'requery'
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evaluator.load_cases(source)


def test_all_sixteen_workbook_cases_remain_supported_with_linked_inputs(tmp_path, monkeypatch):
    from openpyxl import Workbook, load_workbook
    source, output = tmp_path / 'sample.xlsx', tmp_path / 'evaluated.xlsx'
    wb = Workbook()
    ws = wb.active
    ws.title = 'Planner evaluation'
    ws.append(['case_name', 'mode', 'original_research_question', 'targets_json',
               'existing_subquestions_json', 'queries_already_run_json', 'review_focus_json',
               'human_rq_alignment_1_5', 'human_overall_notes'])
    reference = [{'id': f'subq{i}', 'question': f'Topic {i}?'} for i in range(1, 4)]
    for run in range(1, 5):
        for kind in ['original', 'narrow', 'broad', 'requery']:
            mode = 'requery' if kind == 'requery' else 'initial'
            rq = f'RUN{run} original question?' if kind in ('original', 'requery') else f'RUN{run} {kind} independent question?'
            targets = ['subq1', 'subq2', 'subq3'] if run == 4 else ['subq2']
            ws.append([f'RUN{run}_{kind}', mode, rq, json.dumps(targets if mode == 'requery' else []),
                       json.dumps(reference if mode == 'requery' else []),
                       json.dumps([{'query': 'unrelated reference query', 'subquestion_ids': targets}] if mode == 'requery' else []),
                       '[]', 4, f'Private annotation for RUN{run}_{kind}'])
    wb.save(source)
    wb.close()
    before = source.read_bytes()
    calls = []
    def call(request):
        calls.append(request.model_copy(deep=True))
        if request.mode == 'initial':
            plan = valid_plan(request)
            plan['subquestions'].append({'id': 'subq4', 'question': 'Fourth aspect?'})
            plan['search_queries'].append({'query': 'fourth search', 'subquestion_ids': ['subq4']})
            for index, sq in enumerate(plan['subquestions'], 1):
                sq['question'] = f'Changed topic {index}?' if request.original_rq.startswith('RUN4') else f'Topic {index}?'
            return ResearchPlan.model_validate(plan)
        return ResearchPlan.model_validate(valid_plan(request))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    assert evaluator.main(['--input', str(source), '--output', str(output)]) == 0
    assert len(calls) == 16
    assert sum(request.mode == 'initial' for request in calls) == 12
    assert source.read_bytes() == before
    payload = json.loads(output.with_suffix('.json').read_text())
    outcomes = {row['case']: row for row in payload['outcomes']}
    assert payload['summary']['accepted_cases'] == 16
    evaluated = load_workbook(output)
    sheet = evaluated['Planner evaluation']
    cols = {cell.value: cell.column for cell in sheet[1]}
    for run in range(1, 5):
        parent = outcomes[f'RUN{run}_original']['plan']
        child = outcomes[f'RUN{run}_requery']['request']
        assert child['existing_subquestions'] == parent['subquestions']
        assert child['queries_already_run'] == parent['search_queries']
        assert set(child['targets']) <= {sq['id'] for sq in parent['subquestions']}
        assert child['targets'] == {1: ['subq2'], 2: ['subq1', 'subq3'], 3: ['subq4'], 4: ['subq1', 'subq2', 'subq3', 'subq4']}[run]
        row = 1 + list(outcomes).index(f'RUN{run}_requery') + 1
        assert json.loads(sheet.cell(row, cols['existing_subquestions_json']).value) == parent['subquestions']
        assert json.loads(sheet.cell(row, cols['queries_already_run_json']).value) == parent['search_queries']
    for row in range(2, 18):
        name = sheet.cell(row, cols['case_name']).value
        assert sheet.cell(row, cols['human_rq_alignment_1_5']).value == 4
        assert sheet.cell(row, cols['human_overall_notes']).value == f'Private annotation for {name}'
    evaluated.close()


def test_requery_only_run_reuses_initial_results_without_repeating_calls(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    source, previous, output = tmp_path / 'input.xlsx', tmp_path / 'previous.xlsx', tmp_path / 'rerun.xlsx'
    planner_workbook(source)
    monkeypatch.setattr(evaluator, 'plan_research', lambda request: ResearchPlan.model_validate(valid_plan(request)))
    assert evaluator.main(['--input', str(source), '--output', str(previous)]) == 0
    old_json_path = previous.with_suffix('.json')
    old = json.loads(old_json_path.read_text())
    previous_bytes, json_bytes = previous.read_bytes(), old_json_path.read_bytes()
    calls = []
    def requery_only(request):
        assert request.mode == 'requery'
        calls.append(request)
        parent = old['outcomes'][0]['plan']
        assert [sq.model_dump() for sq in request.existing_subquestions] == parent['subquestions']
        assert [q.model_dump() for q in request.queries_already_run] == parent['search_queries']
        result = valid_plan(request)
        result['search_queries'][0]['query'] += ' fresh rerun'
        return ResearchPlan.model_validate(result)
    monkeypatch.setattr(evaluator, 'plan_research', requery_only)
    args = ['--input', str(previous), '--reuse-initial-results', str(old_json_path)]
    assert evaluator.main(args + ['--validate']) == 0
    assert not calls
    assert evaluator.main(args + ['--output', str(output)]) == 0
    assert len(calls) == 1
    new = json.loads(output.with_suffix('.json').read_text())
    assert new['outcomes'][0] == old['outcomes'][0]
    assert new['outcomes'][1]['plan'] != old['outcomes'][1]['plan']
    assert previous.read_bytes() == previous_bytes
    assert old_json_path.read_bytes() == json_bytes
    wb, saved = load_workbook(previous), load_workbook(output)
    ws, updated = wb['Planner evaluation'], saved['Planner evaluation']
    # Entire initial row, including result references and human annotations, is preserved.
    assert [c.value for c in ws[2]] == [c.value for c in updated[2]]
    assert 'Requery rerun metrics' in saved.sheetnames
    wb.close()
    saved.close()


def test_reused_initial_plan_is_revalidated_before_calls(tmp_path, monkeypatch):
    source, previous = tmp_path / 'input.xlsx', tmp_path / 'previous.xlsx'
    planner_workbook(source)
    monkeypatch.setattr(evaluator, 'plan_research', lambda request: ResearchPlan.model_validate(valid_plan(request)))
    evaluator.main(['--input', str(source), '--output', str(previous)])
    cached = previous.with_suffix('.json')
    data = json.loads(cached.read_text())
    data['outcomes'][0]['plan']['subquestions'][0]['id'] = 'BROKEN'
    cached.write_text(json.dumps(data))
    call = Mock(side_effect=AssertionError('Unexpected paid call'))
    monkeypatch.setattr(evaluator, 'plan_research', call)
    with pytest.raises(ValueError, match='Previous initial plan is invalid'):
        evaluator.main(['--input', str(previous), '--reuse-initial-results', str(cached), '--validate'])
    call.assert_not_called()


def test_confirmed_sample_targets_resolve_against_saved_originals_without_calls():
    # This test uses synthetic four-question originals with different generated IDs.
    settings = json.loads(evaluator.DEFAULT_INPUT.read_text())['workbook_requery_targets']
    assert settings == {'RUN1_requery': [2], 'RUN2_requery': [1, 3], 'RUN3_requery': [4], 'RUN4_requery': [1, 2, 3, 4]}
    for run, positions in enumerate(settings.values(), 1):
        request = evaluator.PlannerRequest(original_rq='Question?', mode='requery')
        plan = {'research_question': 'Question?', 'reasoning': 'Cached',
                'subquestions': [{'id': f'subq{i}', 'question': f'Actual question {i}?'} for i in range(1, 5)],
                'search_queries': [{'query': f'actual search {i}', 'subquestion_ids': [f'subq{i}']} for i in range(1, 5)]}
        case = {'depends_on': f'RUN{run}_original', 'target_positions': positions}
        resolved = evaluator.resolve_requery(case, request, {case['depends_on']: {'status': 'accepted', 'plan': plan}})
        assert resolved.targets == [f'subq{i}' for i in positions]
        assert [sq.model_dump() for sq in resolved.existing_subquestions] == plan['subquestions']
        assert [q.model_dump() for q in resolved.queries_already_run] == plan['search_queries']
