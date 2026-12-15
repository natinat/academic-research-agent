"""Run both complete workflows with matching inputs; live runs incur API usage.

Run from the repository root: python -m evaluation.run_comparison --help
"""
import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from agent.api_usage import DEFAULT_OPENALEX_PAGE_SIZE, UsageLimits
from agent.baseline import BaselineConfig, implementation_version, run_baseline
from agent.controller import MATCH_TARGET_PER_CRITERION, resolve_run_configuration
from agent.fixed_search import prepare_queries
from agent.input_parser import ResearchInput
from agent.baseline_report import save_adaptive_human_review
from agent.report_write import write_report
from agent.shared_state import CollectionSettings, RunConfiguration


def run_adaptive(arguments, *, configuration: RunConfiguration | None = None):
    from agent.main import main

    if configuration is None:
        return main(arguments)
    return main(arguments, configuration=configuration)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question', required=True)
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New comparison directory; existing directories are never reused.')
    parser.add_argument('--min-citations', type=int, default=0)
    parser.add_argument('--year-from', type=int)
    parser.add_argument('--year-to', type=int)
    parser.add_argument('--max-api-calls', type=int, default=UsageLimits.max_api_calls, help='Allowance per workflow.')
    parser.add_argument('--max-tokens', type=int, default=UsageLimits.max_tokens, help='Allowance per workflow.')
    parser.add_argument('--openalex-page-size', '--max-results-per-query', type=int, default=DEFAULT_OPENALEX_PAGE_SIZE)
    parser.add_argument('--max-iterations', type=int, default=UsageLimits.max_iterations, help='Adaptive only.')
    parser.add_argument('--query', action='append', help='Repeat for predefined baseline queries.')
    parser.add_argument('--max-queries', type=int, default=BaselineConfig.model_fields['max_queries'].default, help='Baseline only.')
    parser.add_argument('--max-selected', type=int, default=BaselineConfig.model_fields['max_selected'].default, help='Baseline only.')
    parser.add_argument('--max-output-tokens', type=int, default=BaselineConfig.model_fields['max_output_tokens'].default,
                        help='Baseline synthesis only.')
    return parser


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _adaptive_outputs(directory):
    paths = sorted(directory.glob('*research_state_*.json'))
    if not paths:
        return {}
    state_path = paths[-1]
    payload = json.loads(state_path.read_text(encoding='utf-8'))
    state = payload.get('state', payload)
    result = {'status': state.get('execution', {}).get('status', 'unknown'),
              'execution': state.get('execution', {}), 'state_path': str(state_path)}
    assessment = state.get('assessment_results') or {}
    if 'status' in assessment:
        result['assessment_status'] = assessment['status']
        if assessment.get('model'):
            result['assessment_model'] = assessment['model']
    if payload.get('failure'):
        result['failure'] = payload['failure']
    final = state.get('final_report')
    metadata = state.get('final_report_metadata') or {}
    if final is not None or metadata:
        if not final or not state.get('run_id') or not metadata.get('report_id') or metadata.get('report_stage') != 'final':
            raise ValueError('Missing final adaptive report or identity')
        markdown = final.encode('utf-8')
        if sha256(markdown).hexdigest() != metadata.get('report_sha256'):
            raise ValueError('Adaptive final Markdown digest mismatch')
        report_path = directory / 'report.md'
        report_path.write_bytes(markdown)
        result.update(report_path=str(report_path), run_id=state['run_id'],
                      report_id=metadata['report_id'], report_stage=metadata['report_stage'],
                      report_sha256=metadata['report_sha256'])
    elif state.get('draft_report'):
        # Older snapshots predate final rendering. Keep their comparison path explicit.
        report_path = directory / 'report.md'
        if 'status' in assessment:
            write_report(state, report_path, publication_data_path=state_path)
        else:
            report_path.write_text(state['draft_report'], encoding='utf-8')
        result['report_path'] = str(report_path)
        result['report_stage'] = 'draft'
    review_path = directory / 'human_review.csv'
    if not review_path.exists():
        save_adaptive_human_review(state, review_path)
    result['human_review_path'] = str(review_path)
    return result


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        request = ResearchInput(research_question=args.question.strip(),
                                min_citations=args.min_citations,
                                year_from=args.year_from, year_to=args.year_to)
        filters = request.model_dump(exclude={'research_question'})
        budget = UsageLimits(max_iterations=args.max_iterations, max_api_calls=args.max_api_calls, max_tokens=args.max_tokens)
        adaptive_config = resolve_run_configuration(
            budget, CollectionSettings(min_matches_per_criterion=MATCH_TARGET_PER_CRITERION),
            openalex_page_size=args.openalex_page_size, **filters,
        )
        shared_limits = {
            'max_api_calls': adaptive_config.usage_limits.max_api_calls,
            'max_tokens': adaptive_config.usage_limits.max_tokens,
            'openalex_page_size': adaptive_config.retrieval_settings.openalex_page_size,
        }
        config = BaselineConfig(
            **filters, **shared_limits,
            max_queries=args.max_queries, max_selected=args.max_selected,
            max_output_tokens=args.max_output_tokens)
        queries = prepare_queries(request.research_question, args.query, config.max_queries)
    except ValueError as error:
        parser.error(str(error))

    destination = args.output_dir.resolve()
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error('Output directory already exists; choose a new comparison directory.')
    manifest_path = destination / 'comparison.json'
    adaptive_dir, baseline_dir = destination / 'adaptive', destination / 'baseline'
    shared = {**request.model_dump(), **shared_limits}
    max_iterations = adaptive_config.usage_limits.max_iterations
    manifest = {
        'schema_version': 1, 'started_at': datetime.now(timezone.utc).isoformat(),
        'implementation_version': implementation_version(), 'shared_inputs': shared,
        'adaptive_settings': {
            'max_iterations': max_iterations, 'structured_input': True, **adaptive_config.model_dump(mode='json'),
        },
        'baseline_settings': {**config.model_dump(), 'queries': queries},
        'comparison_scope': 'Complete workflows; evidence selection and synthesis differ.',
        'runs': {'adaptive': {'status': 'pending'}, 'baseline': {'status': 'pending'}},
    }
    _write_json(manifest_path, manifest)
    adaptive_args = ['--structured-input', '--question', request.research_question,
                     '--reports-dir', str(adaptive_dir)]

    interrupted = False
    try:
        for system in ('adaptive', 'baseline'):
            record = manifest['runs'][system]
            record.update(status='running', output_dir=str(destination / system))
            _write_json(manifest_path, manifest)
            try:
                if system == 'adaptive':
                    record['exit_code'] = run_adaptive(adaptive_args, configuration=adaptive_config)
                    record.update(_adaptive_outputs(adaptive_dir))
                    if record['exit_code'] == 130:
                        record['status'] = 'interrupted'
                        manifest['runs']['baseline'] = {
                            'status': 'skipped', 'reason': 'Comparison interrupted during adaptive run',
                        }
                        interrupted = True
                        break
                    if record['status'] == 'running':
                        raise ValueError('Adaptive run produced no saved state')
                else:
                    state = run_baseline(request.research_question, baseline_dir,
                                         queries=queries, config=config)
                    record.update(status=state['execution']['status'], execution=state['execution'],
                                  state_path=str(baseline_dir / 'state.json'),
                                  report_path=str(baseline_dir / 'report.md'))
                    record['exit_code'] = 0 if (
                        record['status'] in ('completed', 'no_evidence')
                        and state['verification']['mechanical_checks_passed']) else 1
                    if state.get('failure'):
                        record['failure'] = state['failure']
            except Exception as error:
                if system == 'adaptive':
                    try:
                        record.update(_adaptive_outputs(adaptive_dir))
                    except Exception as snapshot_error:
                        record['snapshot_error_type'] = type(snapshot_error).__name__
                record.update(status='failed', exit_code=1,
                              error_type=type(error).__name__)
            except KeyboardInterrupt:
                record.update(status='interrupted', exit_code=130)
                interrupted = True
                if system == 'adaptive':
                    manifest['runs']['baseline'] = {
                        'status': 'skipped', 'reason': 'Comparison interrupted during adaptive run'}
                break
            finally:
                _write_json(manifest_path, manifest)
    finally:
        manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
        _write_json(manifest_path, manifest)
    print(f'Comparison manifest: {manifest_path}')
    for system, record in manifest['runs'].items():
        print(f"{system}: {record['status']}")
    if interrupted:
        return 130
    return 1 if any(record.get('exit_code') or record['status'] == 'failed'
                    for record in manifest['runs'].values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
