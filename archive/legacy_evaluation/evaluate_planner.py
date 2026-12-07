"""Structural and human-review evaluation of the historical subquestion Planner.

--list/--validate are offline. --plans scores supplied raw JSON plans offline.
Without --plans, evaluation calls the legacy subquestion planner once per selected case.
Excel inputs use the Planner evaluation worksheet; XLSX outputs preserve the
workbook and populate results alongside a JSON companion.
Qualitative scores are left blank for human reviewers; no quality is inferred
from structural validity. Outputs must be new files.
"""
import argparse
import json
from copy import deepcopy
from collections import Counter
from pathlib import Path

from pydantic import ValidationError
from openpyxl import load_workbook

from evaluation.current_schema import ensure_columns

from archive.legacy_planner import MIN_SUBQUESTIONS, MAX_SUBQUESTIONS, PlannerRequest, ResearchPlan, _canonicalise_query_ids, _query_key, plan_research

DEFAULT_INPUT = Path(__file__).with_name('planner_scenarios.json')
CRITERIA = {
    'rq_alignment': ('both', 'Does the plan address the original question without adding unsupported assumptions?'),
    'subquestion_coverage': ('initial', 'Do the subquestions cover the important aspects at a useful level of detail?'),
    'subquestion_distinctness': ('initial', 'Are the subquestions complementary rather than redundant?'),
    'query_usefulness': ('both', 'Are queries focused, scholarly and appropriate for the intended subquestions?'),
    'requery_novelty': ('requery', 'Do queries offer meaningful alternatives beyond cosmetic wording changes?'),
}


def workbook_cases(path, tab='Planner evaluation'):
    """Read only declared request fields, never human review annotations."""
    wb = load_workbook(path)
    try:
        if tab not in wb.sheetnames:
            raise ValueError(f'Worksheet {tab!r} not found')
        ws = wb[tab]
        cols = {str(c.value).strip(): c.column for c in ws[1] if c.value is not None}
        required = {'case_name', 'mode', 'original_research_question'}
        if required - cols.keys():
            raise ValueError(f'Missing planner columns: {sorted(required - cols.keys())}')
        cases = []
        for row in range(2, ws.max_row + 1):
            def value(name):
                return ws.cell(row, cols[name]).value if name in cols else None
            name = value('case_name')
            if name is None or not str(name).strip():
                if value('mode') or value('original_research_question'):
                    raise ValueError(f'Row {row}: case_name is required')
                continue
            def array(name):
                raw = value(name)
                try:
                    result = [] if raw is None or not str(raw).strip() else json.loads(raw)
                except (TypeError, ValueError) as error:
                    raise ValueError(f'Row {row}, {name}: invalid JSON') from error
                if not isinstance(result, list):
                    raise ValueError(f'Row {row}, {name}: expected a JSON array')
                return result
            cases.append({'name': str(name).strip(), 'request': {
                'original_rq': value('original_research_question'), 'mode': value('mode'),
                'targets': array('targets_json'), 'existing_subquestions': array('existing_subquestions_json'),
                'queries_already_run': array('queries_already_run_json'),
            }, 'review_focus': array('review_focus_json'),
                'depends_on': value('original_case') or (str(name).strip()[:-8] + '_original'
                                                       if str(name).strip().endswith('_requery') else None)})
        return {'cases': cases}
    finally:
        wb.close()


def load_cases(path, tab='Planner evaluation'):
    path = Path(path)
    data = workbook_cases(path, tab) if path.suffix.lower() == '.xlsx' else json.loads(path.read_text())
    cases = data['cases']
    if not isinstance(cases, list) or not cases:
        raise ValueError('A nonempty cases list is required')
    if path.suffix.lower() == '.xlsx':
        confirmed = json.loads(DEFAULT_INPUT.read_text()).get('workbook_requery_targets', {})
        for case in cases:
            if case['request']['mode'] == 'requery' and case['name'] in confirmed:
                case['target_positions'] = confirmed[case['name']]
                case['request'].update(targets=[], existing_subquestions=[], queries_already_run=[])
    # Older templates have no dependency column. A unique initial case for
    # the identical RQ is unambiguous; multiple candidates require an explicit link.
    for case in cases:
        if case.get('request', {}).get('mode') == 'requery' and not case.get('depends_on'):
            candidates = [original['name'] for original in cases
                          if original.get('request', {}).get('mode') == 'initial'
                          and original['request'].get('original_rq') == case['request'].get('original_rq')]
            if len(candidates) == 1:
                case['depends_on'] = candidates[0]
    names = set()
    prepared = []
    for case in cases:
        name = case['name']
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError('Cases require unique nonempty names')
        names.add(name)
        request = PlannerRequest.model_validate(case['request'])
        if not request.original_rq.strip():
            raise ValueError(f'{name}: research question is empty')
        if request.mode == 'initial':
            if request.targets or request.existing_subquestions or request.queries_already_run:
                raise ValueError(f'{name}: initial requests cannot include requery context')
        else:
            if not case.get('depends_on'):
                raise ValueError(f'{name}: requery requires depends_on/original_case')
            positions = case.get('target_positions')
            if positions is not None:
                if request.targets or request.existing_subquestions or request.queries_already_run:
                    raise ValueError(f'{name}: target_positions cannot be mixed with predefined requery context')
                if positions != 'all' and (not isinstance(positions, list) or not positions
                        or any(type(index) is not int or index < 1 for index in positions)
                        or len(positions) != len(set(positions))):
                    raise ValueError(f'{name}: target_positions must be unique positive positions or all')
                prepared.append((case, request))
                continue
            ids = [sq.id for sq in request.existing_subquestions]
            if not ids or len(ids) != len(set(ids)) or any(not sq.id.strip() or not sq.question.strip() for sq in request.existing_subquestions):
                raise ValueError(f'{name}: existing subquestions must have unique nonempty IDs/text')
            if not request.targets or len(request.targets) != len(set(request.targets)) or set(request.targets) - set(ids):
                raise ValueError(f'{name}: requery targets must be unique existing IDs')
            if any(not q.query.strip() or not q.subquestion_ids or set(q.subquestion_ids) - set(ids)
                   or len(q.subquestion_ids) != len(set(q.subquestion_ids)) for q in request.queries_already_run):
                raise ValueError(f'{name}: invalid search history')
        prepared.append((case, request))
    return order_cases(prepared)


def order_cases(prepared):
    by_name = {case['name']: (case, request) for case, request in prepared}
    ordered, visiting, visited = [], set(), set()
    def visit(name):
        if name in visited:
            return
        if name in visiting:
            raise ValueError('Cyclic planner evaluation dependencies')
        visiting.add(name)
        case, request = by_name[name]
        parent = case.get('depends_on')
        if parent:
            if parent not in by_name:
                raise ValueError(f'{name}: unknown original case {parent}')
            original, original_request = by_name[parent]
            if request.mode != 'requery' or original_request.mode != 'initial':
                raise ValueError(f'{name}: requery must depend on an initial case')
            if request.original_rq != original_request.original_rq:
                raise ValueError(f'{name}: research question differs from original case {parent}')
            visit(parent)
        visiting.remove(name)
        visited.add(name)
        ordered.append((case, request))
    for name in by_name:
        visit(name)
    return ordered


def resolve_requery(case, request, outcomes):
    parent = case['depends_on']
    original = outcomes.get(parent)
    if original is None or original['status'] != 'accepted' or not original.get('plan'):
        status = original['status'] if original else 'unavailable'
        raise ValueError(f'Original case {parent} did not produce an accepted plan ({status})')
    plan = ResearchPlan.model_validate(original['plan'])
    actual = plan.subquestions
    positions = case.get('target_positions')
    if positions == 'all':
        targets = [sq.id for sq in actual]
    elif positions is not None:
        if any(index > len(actual) for index in positions):
            raise ValueError(f'Original case {parent} has no requested target position {positions}')
        targets = [actual[index - 1].id for index in positions]
    else:
        reference = {sq.id: sq.question for sq in request.existing_subquestions}
        if request.targets and set(request.targets) == set(reference):
            # An all-subquestions scenario stays all-subquestions even if the
            # original generated a different decomposition or different IDs.
            targets = [sq.id for sq in actual]
        else:
            targets = []
            for target in request.targets:
                question = reference[target]
                matches = [sq.id for sq in actual if _query_key(sq.question) == _query_key(question)]
                if len(matches) != 1:
                    raise ValueError(f'Cannot unambiguously map target {target} ({question}) to original case {parent}; no positional or ID-only fallback')
                targets.append(matches[0])
    if not targets or len(targets) != len(set(targets)):
        raise ValueError('Resolved requery targets must be unique and nonempty')
    target_map = dict(zip(request.targets, targets))
    return PlannerRequest(
        original_rq=plan.research_question, mode='requery', targets=targets,
        existing_subquestions=[sq.model_copy(deep=True) for sq in actual],
        # These are the searches an original iteration would execute. This
        # planner-only evaluation does not actually call OpenAlex.
        queries_already_run=[query.model_copy(deep=True) for query in plan.search_queries],
        target_diagnostics=[item.model_copy(update={
            'subquestion_id': target_map.get(item.subquestion_id, item.subquestion_id)
        }) for item in request.target_diagnostics],
    )


def load_initial_results(path, prepared, workbook=None, tab='Planner evaluation'):
    saved = json.loads(Path(path).read_text())['outcomes']
    if len({row['case'] for row in saved}) != len(saved):
        raise ValueError('Previous results contain duplicate case names')
    previous = {row['case']: row for row in saved}
    initial = {}
    for case, request in prepared:
        if request.mode != 'initial':
            continue
        row = previous.get(case['name'])
        if row is None or row.get('mode') != 'initial' or PlannerRequest.model_validate(row['request']) != request:
            raise ValueError(f"Previous initial result is missing or mismatched: {case['name']}")
        if row['status'] == 'accepted' and evaluate_plan(request, row.get('plan'))['status'] != 'accepted':
            raise ValueError(f"Previous initial plan is invalid: {case['name']}")
        initial[case['name']] = deepcopy(row)
    if workbook:
        wb = load_workbook(workbook)
        try:
            ws = wb[tab]
            cols = {c.value: c.column for c in ws[1]}
            for cells in ws.iter_rows(min_row=2):
                name = cells[cols['case_name'] - 1].value
                if name not in initial:
                    continue
                row = initial[name]
                if 'result_status' not in cols or cells[cols['result_status'] - 1].value != row['status']:
                    raise ValueError('Reuse requires the previously populated results workbook as --input')
                if row['status'] == 'accepted':
                    for column, field in [('returned_subquestions_json', 'subquestions'), ('returned_search_queries_json', 'search_queries')]:
                        if column not in cols or json.loads(cells[cols[column] - 1].value) != row['plan'][field]:
                            raise ValueError(f'Previous workbook/JSON initial results disagree: {name}')
        finally:
            wb.close()
    return initial


def write_workbook_results(source, destination, payload, tab, json_path, preserve_initial=False):
    """Fill a separate workbook copy and preserve all human review cells."""
    wb = load_workbook(source)
    try:
        ws = wb[tab]
        names = ['result_status', 'returned_subquestions_json', 'returned_search_queries_json',
                 'planner_reasoning', 'raw_checks_json', 'checks_json', 'id_normalisation_applied',
                 'query_count', 'duplicate_query_count', 'repeated_previous_query_count',
                 'target_count', 'targets_covered', 'target_coverage', 'error_type', 'results_json_reference']
        cols = ensure_columns(ws, names)
        row_for = {str(ws.cell(row, cols['case_name']).value).strip(): row for row in range(2, ws.max_row + 1)}
        for outcome in payload['outcomes']:
            if preserve_initial and outcome['mode'] == 'initial':
                continue
            plan = outcome.get('plan') or {}
            values = {
                'result_status': outcome['status'], 'returned_subquestions_json': plan.get('subquestions'),
                'returned_search_queries_json': plan.get('search_queries'), 'planner_reasoning': plan.get('reasoning'),
                'raw_checks_json': outcome.get('raw_checks'), 'checks_json': outcome.get('checks'),
                'id_normalisation_applied': outcome.get('id_normalisation_applied'),
                'error_type': outcome.get('error_type'), 'results_json_reference': str(json_path),
                **{name: outcome.get('metrics', {}).get(name) for name in names[7:13]},
            }
            if outcome['mode'] == 'requery' and outcome['status'] != 'skipped':
                request = outcome['request']
                for column, field in [('targets_json', 'targets'), ('existing_subquestions_json', 'existing_subquestions'),
                                      ('queries_already_run_json', 'queries_already_run')]:
                    if column in cols:
                        values[column] = json.dumps(request[field], ensure_ascii=False)
            for name, value in values.items():
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                if isinstance(value, str) and len(value) > 32767:
                    raise ValueError('Result exceeds the Excel cell limit; complete results remain in the JSON companion')
                cell = ws.cell(row_for[outcome['case']], cols[name])
                cell.value = value
                if isinstance(value, str):
                    cell.data_type = 's'
        metrics = wb.create_sheet('Requery rerun metrics' if preserve_initial else 'Current planner metrics')
        metrics.append(['Metric', 'Value'])
        for name, value in payload['summary'].items():
            metrics.append([name, json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value])
        metrics.column_dimensions['A'].width = 32
        metrics.column_dimensions['B'].width = 110
        wb.save(destination)
    finally:
        wb.close()


def structural_checks(request, plan):
    ids = [sq.id for sq in plan.subquestions]
    targets = set(ids if request.mode == 'initial' else request.targets)
    counts = Counter(sid for query in plan.search_queries for sid in query.subquestion_ids)
    keys = [_query_key(query.query) for query in plan.search_queries]
    prior = {_query_key(query.query) for query in request.queries_already_run}
    return {
        'schema_valid': True,
        'original_question_preserved': plan.research_question == request.original_rq,
        'subquestions_unique_and_nonempty': len(ids) == len(set(ids)) and bool(ids)
            and all(sq.id.strip() and sq.question.strip() for sq in plan.subquestions),
        'initial_subquestion_count': MIN_SUBQUESTIONS <= len(ids) <= MAX_SUBQUESTIONS if request.mode == 'initial' else None,
        'existing_subquestions_preserved': plan.subquestions == request.existing_subquestions if request.mode == 'requery' else None,
        'queries_nonempty_and_distinct': bool(keys) and all(keys) and len(keys) == len(set(keys)),
        'queries_not_previously_executed': not bool(set(keys) & prior) if request.mode == 'requery' else None,
        'query_ids_unique_and_nonempty': all(query.subquestion_ids and len(query.subquestion_ids) == len(set(query.subquestion_ids))
                                              for query in plan.search_queries),
        'only_allowed_target_ids': not bool(set(counts) - targets),
        'exactly_one_mapping_per_target': bool(targets) and all(counts[sid] == 1 for sid in targets),
    }


def review_template(mode):
    return {
        'reviewer': '', 'review_date': '',
        'criteria': {name: {'score': None, 'rationale': '', 'guidance': guidance}
                     for name, (scope, guidance) in CRITERIA.items() if scope in ('both', mode)},
        'scale': '1=poor; 2=weak; 3=adequate; 4=good; 5=strong. Unreviewed scores remain null.',
    }


def evaluate_plan(request, raw):
    try:
        parsed = ResearchPlan.model_validate(raw)
    except ValidationError:
        return {'status': 'invalid_schema', 'raw_plan': raw, 'checks': {'schema_valid': False},
                'raw_checks': {'schema_valid': False}, 'id_normalisation_applied': False}
    normalised = _canonicalise_query_ids(parsed)
    checks = structural_checks(request, normalised)
    return {
        'status': 'accepted' if all(value for value in checks.values() if value is not None) else 'invalid_structure',
        'raw_plan': raw, 'plan': normalised.model_dump(),
        'raw_checks': structural_checks(request, parsed), 'checks': checks,
        'metrics': plan_metrics(request, normalised),
        'id_normalisation_applied': normalised != parsed,
    }


def plan_metrics(request, plan):
    targets = set(sq.id for sq in plan.subquestions) if request.mode == 'initial' else set(request.targets)
    covered = {sid for query in plan.search_queries for sid in query.subquestion_ids} & targets
    keys = [_query_key(query.query) for query in plan.search_queries]
    previous = {_query_key(query.query) for query in request.queries_already_run}
    return {
        'query_count': len(keys), 'duplicate_query_count': len(keys) - len(set(keys)),
        'repeated_previous_query_count': sum(key in previous for key in keys),
        'target_count': len(targets), 'targets_covered': len(covered),
        'target_coverage': len(covered) / len(targets) if targets else None,
    }


def summarise(outcomes):
    counts = Counter(row['status'] for row in outcomes)
    checks = {}
    for name in sorted({name for row in outcomes for name in row['checks']}):
        values = [row['checks'][name] for row in outcomes if row['checks'].get(name) is not None]
        checks[name] = {'passed': sum(bool(value) for value in values), 'evaluated': len(values),
                        'pass_rate': sum(bool(value) for value in values) / len(values) if values else None}
    metrics = [row['metrics'] for row in outcomes if 'metrics' in row]
    query_count = sum(item['query_count'] for item in metrics)
    duplicate_count = sum(item['duplicate_query_count'] for item in metrics)
    accepted = counts['accepted']
    attempted = sum(row['status'] != 'skipped' for row in outcomes)
    return {
        'attempted_cases': attempted, 'accepted_cases': accepted,
        'acceptance_rate': accepted / attempted if attempted else None,
        'status_counts': dict(counts), 'checks': checks,
        'duplicate_query_rate': duplicate_count / query_count if query_count else None,
        'queries_in_duplicate_rate': query_count,
        'interpretation': 'Structural acceptance is not planning quality. Per-check rates cover only available checks; inspect schema rejections and service errors separately. Human scores remain unassigned.',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--tab', default='Planner evaluation', help='Worksheet for Excel inputs')
    parser.add_argument('--case', nargs='+', help='Case names')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--plans', type=Path, help='Offline JSON object mapping case names to raw ResearchPlan objects')
    parser.add_argument('--reuse-initial-results', type=Path, help='Previous results JSON; reuse initial cases and run only requeries')
    parser.add_argument('--output', type=Path, help='New JSON results file, or an XLSX copy plus JSON companion for Excel input')
    args = parser.parse_args(argv)
    prepared = load_cases(args.input, args.tab)
    if args.reuse_initial_results and (args.plans or args.case):
        parser.error('--reuse-initial-results reruns all requeries; do not combine with --plans or --case')
    cached_initial = load_initial_results(args.reuse_initial_results, prepared,
        args.input if args.input.suffix.lower() == '.xlsx' else None, args.tab) if args.reuse_initial_results else {}
    if args.case:
        known = {case['name'] for case, _ in prepared}
        if set(args.case) - known:
            parser.error(f'Unknown cases: {sorted(set(args.case) - known)}')
        selected = set(args.case)
        by_name = {case['name']: case for case, _ in prepared}
        for name in list(selected):
            parent = by_name[name].get('depends_on')
            if parent:
                selected.add(parent)
        prepared = [(case, request) for case, request in prepared if case['name'] in selected]
    raw_plans = None
    if args.plans:
        raw_plans = json.loads(args.plans.read_text())
        if not isinstance(raw_plans, dict) or {case['name'] for case, _ in prepared} - raw_plans.keys():
            parser.error('--plans must map every selected case name to a raw plan')
    if args.list or args.validate:
        for case, request in prepared:
            targets = resolve_requery(case, request, cached_initial).targets if request.mode == 'requery' and cached_initial else (
                f"resolved from {case['depends_on']} after its original plan succeeds" if request.mode == 'requery' else request.targets)
            print(f"{case['name']}: {request.mode}; targets={targets}; {request.original_rq}")
        return 0
    if args.output is None:
        parser.error('--output is required')
    if args.output.exists() or args.output.resolve() in {args.input.resolve(), args.plans.resolve() if args.plans else args.input.resolve()}:
        parser.error('Output must be a new file, different from scenario and plan inputs')
    excel_output = args.output.suffix.lower() == '.xlsx'
    if excel_output and args.input.suffix.lower() != '.xlsx':
        parser.error('XLSX output requires an XLSX input workbook')
    json_path = args.output.with_suffix('.json') if excel_output else args.output
    if excel_output and (json_path.exists() or args.plans and json_path.resolve() == args.plans.resolve()):
        parser.error('The JSON companion must also be a new file')
    call_count = sum(request.mode == 'requery' or not cached_initial for _, request in prepared)
    print('Offline saved-plan evaluation' if args.plans else f'Live planner evaluation: {call_count} calls; no retrieval or other judges are run.')
    outcomes = []
    outcomes_by_name = {}
    halted = False
    for case, request in prepared:
        dependency_error = None
        if request.mode == 'requery':
            try:
                request = resolve_requery(case, request, outcomes_by_name)
            except ValueError as error:
                dependency_error = str(error)
        if request.mode == 'initial' and cached_initial:
            outcome = deepcopy(cached_initial[case['name']])
            source = 'reused_initial'
        elif dependency_error or halted:
            reason = dependency_error or 'Further API calls stopped after an earlier service error'
            outcome = {'status': 'skipped', 'checks': {}, 'error_type': f'DependencyFailed: {reason}' if dependency_error else f'ServiceHalted: {reason}'}
            source = 'dependency_not_run' if dependency_error else 'service_not_run'
        elif raw_plans is not None:
            outcome = evaluate_plan(request, raw_plans[case['name']])
            source = 'saved_raw_plan'
        else:
            source = 'active_planner_return'
            try:
                # The legacy planner validates/normalises before returning. Rejected
                # response bodies are unavailable here; never fabricate a raw plan.
                plan = plan_research(request)
                outcome = evaluate_plan(request, plan.model_dump())
                outcome['raw_plan'] = None
                outcome['raw_checks'] = None
                outcome['id_normalisation_applied'] = None
            except (ValueError, ValidationError) as error:
                outcome = {'status': 'validation_rejection', 'checks': {}, 'error_type': type(error).__name__}
            except Exception as error:
                outcome = {'status': 'service_error', 'checks': {}, 'error_type': type(error).__name__}
        if source != 'reused_initial':
            outcome.update(case=case['name'], mode=request.mode, source=source, request=request.model_dump(),
                           review_focus=case.get('review_focus', []), human_review=review_template(request.mode))
        outcomes.append(outcome)
        outcomes_by_name[case['name']] = outcome
        payload = {'summary': summarise(outcomes), 'outcomes': outcomes}
        payload['summary'].update(selected_cases=len(prepared), evaluation_complete=len(outcomes) == len(prepared) and not any(row['status'] == 'skipped' for row in outcomes))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        if excel_output:
            write_workbook_results(args.input, args.output, payload, args.tab, json_path, preserve_initial=bool(cached_initial))
        print(f"{case['name']}: {outcome['status']}")
        if outcome['status'] == 'service_error' and source != 'reused_initial':
            # Do not keep making paid requests after an authentication/network failure.
            halted = True
    return int(any(row['status'] != 'accepted' for row in outcomes))


if __name__ == '__main__':
    raise SystemExit(main())
