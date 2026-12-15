"""Offline checks for paired orchestration; production workflows stay separate."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from evaluation import run_comparison as comparison


@pytest.fixture
def runs(monkeypatch):
    calls = []

    def adaptive(arguments, *, configuration):
        calls.append(('adaptive', arguments, configuration))
        directory = Path(arguments[arguments.index('--reports-dir') + 1])
        directory.mkdir()
        (directory / 'research_state_test.json').write_text(json.dumps({
            'research_question': arguments[arguments.index('--question') + 1],
            'execution': {'status': 'coverage_met', 'api_calls': 9},
            'draft_report': 'Adaptive assessment report',
        }))
        return 0

    def baseline(question, directory, **kwargs):
        calls.append(('baseline', question, kwargs))
        directory.mkdir()
        state = {'execution': {'status': 'completed', 'api_calls': 2},
                 'verification': {'mechanical_checks_passed': True}}
        (directory / 'state.json').write_text(json.dumps(state))
        (directory / 'report.md').write_text('Baseline report')
        return state

    monkeypatch.setattr(comparison, 'run_adaptive', adaptive)
    monkeypatch.setattr(comparison, 'run_baseline', baseline)
    return calls


def invoke(tmp_path, *extra):
    return comparison.main(['--question', '  Same exact question?  ', '--output-dir',
                            str(tmp_path / 'pair'), *extra])


def manifest(tmp_path):
    return json.loads((tmp_path / 'pair' / 'comparison.json').read_text())


def test_matching_inputs_separate_outputs_and_manifest(tmp_path, runs):
    assert invoke(tmp_path, '--min-citations', '5', '--year-from', '2020',
                  '--year-to', '2025', '--max-api-calls', '12', '--max-tokens', '9000',
                  '--openalex-page-size', '2', '--max-iterations', '2') == 0
    assert [call[0] for call in runs] == ['adaptive', 'baseline']
    arguments = runs[0][1]
    question, options = runs[1][1:]
    assert question == 'Same exact question?'
    assert arguments[arguments.index('--question') + 1] == question
    assert '--structured-input' in arguments
    config = options['config']
    adaptive_config = runs[0][2]
    for name in ('min_citations', 'year_from', 'year_to', 'max_api_calls',
                 'max_tokens', 'openalex_page_size'):
        assert '--' + name.replace('_', '-') not in arguments
        settings = adaptive_config.usage_limits if name in ('max_api_calls', 'max_tokens') else adaptive_config.retrieval_settings
        assert getattr(settings, name) == getattr(config, name)
    assert adaptive_config.usage_limits.max_iterations == 2
    assert options['queries'] == [question]
    saved = manifest(tmp_path)
    adaptive_saved = saved['adaptive_settings']
    assert adaptive_saved['collection_settings']['min_matches_per_criterion'] == 1
    assert adaptive_saved['usage_limits'] == adaptive_config.model_dump(mode='json')['usage_limits']
    assert adaptive_saved['retrieval_settings'] == adaptive_config.model_dump(mode='json')['retrieval_settings']
    assert saved['runs']['adaptive']['status'] == 'coverage_met'
    assert saved['runs']['baseline']['status'] == 'completed'
    assert saved['runs']['adaptive']['execution']['api_calls'] == 9
    assert saved['finished_at']
    assert Path(saved['runs']['adaptive']['report_path']).read_text() == 'Adaptive assessment report'
    assert Path(saved['runs']['baseline']['report_path']).read_text() == 'Baseline report'
    assert Path(saved['runs']['adaptive']['human_review_path']).name == 'human_review.csv'
    assert Path(saved['runs']['adaptive']['human_review_path']).is_file()


def test_comparison_defaults_to_shared_adaptive_allowances(tmp_path, runs):
    from agent.api_usage import UsageLimits
    from agent.baseline import BaselineConfig
    from agent.shared_state import RetrievalSettings

    assert invoke(tmp_path) == 0
    adaptive_config = runs[0][2]
    paired_baseline = runs[1][2]['config']
    assert adaptive_config.usage_limits == UsageLimits()
    assert paired_baseline.max_api_calls == UsageLimits().max_api_calls
    assert paired_baseline.max_tokens == UsageLimits().max_tokens
    assert paired_baseline.openalex_page_size == RetrievalSettings().openalex_page_size
    assert BaselineConfig().max_tokens == 60000 and BaselineConfig().openalex_page_size == 20


def test_existing_adaptive_review_annotations_are_preserved(tmp_path):
    directory = tmp_path / 'adaptive'
    directory.mkdir()
    (directory / 'research_state_test.json').write_text(json.dumps({
        'execution': {'status': 'coverage_met'}, 'assessment_results': {}}))
    review = directory / 'human_review.csv'
    review.write_text('Existing annotations')
    result = comparison._adaptive_outputs(directory)
    assert result['human_review_path'] == str(review)
    assert review.read_text() == 'Existing annotations'


def test_adaptive_output_uses_exact_final_report_and_checks_digest(tmp_path):
    final = "Corrected [W1] 🔵\r\n\r\n## Verification summary\n\n## References\n\n## Bibliography\n"
    checksum = sha256(final.encode()).hexdigest()
    state = {
        "execution": {"status": "completed"}, "run_id": "run-one",
        "draft_report": "Original [W2]", "verification_results": {"report_id": "draft-id"},
        "final_report": final, "final_report_metadata": {
            "report_id": "final-id", "report_stage": "final", "report_sha256": checksum,
        },
    }
    source = tmp_path / "research_state_test.json"
    source.write_text(json.dumps(state))
    result = comparison._adaptive_outputs(tmp_path)
    assert result["run_id"] == "run-one" and result["report_id"] == "final-id"
    assert result["report_stage"] == "final" and result["report_sha256"] == checksum
    report = Path(result["report_path"])
    assert report.read_bytes() == final.encode()
    state["final_report"] += "altered"
    source.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="digest mismatch"):
        comparison._adaptive_outputs(tmp_path)
    assert report.read_bytes() == final.encode()


def test_legacy_adaptive_output_links_state_and_exports_version_three_claims(tmp_path):
    source = tmp_path / 'research_state_test.json'
    source.write_text(json.dumps({
        'research_question': 'Question?',
        'execution': {'status': 'completed'},
        'draft_report': 'Draft',
        'assessment_results': {'status': 'completed', 'model': 'gpt-6-luna', 'synthesis': {
            'executive_summary': {'text': 'Supported summary', 'citation_ids': ['W1']},
            'evidence_sufficient': False,
            'evidence_gaps': [{'text': 'Collection gap', 'citation_ids': []}],
        }},
        'publications': [
            {'publication_id': 'W1', 'is_relevant': True, 'abstract': 'Selected evidence'},
            {'publication_id': 'W2', 'is_relevant': False, 'abstract': 'Excluded evidence'},
        ],
    }))
    result = comparison._adaptive_outputs(tmp_path)
    assert result["report_stage"] == "draft"
    assert result['assessment_status'] == 'completed' and result['assessment_model'] == 'gpt-6-luna'
    report = Path(result['report_path'])
    assert report.name == 'report.md'
    assert '[Supporting publication data](research_state_test.json)' in report.read_text()
    with Path(result['human_review_path']).open(newline='') as file:
        rows = list(csv.DictReader(file))
    assert [row['kind'] for row in rows] == ['executive_summary', 'evidence_gaps']
    assert all(row['evidence'] == 'W1: Selected evidence' and not row['score'] for row in rows)


def test_adaptive_dispatch_uses_active_cli(monkeypatch):
    from agent import main
    active_main = Mock(return_value=0)
    monkeypatch.setattr(main, 'main', active_main)
    assert comparison.run_adaptive(['--structured-input']) == 0
    active_main.assert_called_once_with(['--structured-input'])


def test_predefined_queries_only_affect_baseline(tmp_path, runs):
    invoke(tmp_path, '--query', 'first search', '--query', 'second search')
    assert runs[1][2]['queries'] == ['first search', 'second search']
    assert '--query' not in runs[0][1]


@pytest.mark.parametrize('extra', [
    ['--max-iterations', '0'], ['--max-api-calls', '1'], ['--min-citations', '-1'],
    ['--year-from', '2025', '--year-to', '2020'], ['--query', '   '],
    ['--openalex-page-size', '101'],
])
def test_invalid_settings_rejected_before_runs(tmp_path, runs, extra):
    with pytest.raises(SystemExit):
        invoke(tmp_path, *extra)
    assert runs == []
    assert not (tmp_path / 'pair').exists()


def test_existing_comparison_is_never_overwritten(tmp_path, runs):
    invoke(tmp_path)
    before = (tmp_path / 'pair' / 'comparison.json').read_bytes()
    with pytest.raises(SystemExit):
        invoke(tmp_path)
    assert len(runs) == 2
    assert (tmp_path / 'pair' / 'comparison.json').read_bytes() == before


def test_adaptive_failure_still_runs_baseline(tmp_path, runs, monkeypatch):
    def fail(arguments, *, configuration):
        directory = Path(arguments[arguments.index('--reports-dir') + 1])
        directory.mkdir()
        (directory / 'failed_research_state_test.json').write_text(json.dumps({
            'state': {'execution': {'status': 'failed'}},
            'failure': {'stage': 'controller', 'type': 'RuntimeError'},
        }))
        raise RuntimeError('Private error detail')
    monkeypatch.setattr(comparison, 'run_adaptive', fail)
    assert invoke(tmp_path) == 1
    saved = manifest(tmp_path)
    assert saved['runs']['adaptive']['failure']['stage'] == 'controller'
    assert saved['runs']['baseline']['status'] == 'completed'
    assert 'Private error detail' not in json.dumps(saved)


def test_corrupt_adaptive_output_still_runs_baseline(tmp_path, runs, monkeypatch):
    def fail(arguments, *, configuration):
        directory = Path(arguments[arguments.index('--reports-dir') + 1])
        directory.mkdir()
        (directory / 'research_state_test.json').write_text('invalid json')
        return 0
    monkeypatch.setattr(comparison, 'run_adaptive', fail)
    assert invoke(tmp_path) == 1
    assert manifest(tmp_path)['runs']['baseline']['status'] == 'completed'


def test_baseline_failure_preserves_adaptive_result(tmp_path, runs, monkeypatch):
    monkeypatch.setattr(comparison, 'run_baseline', Mock(side_effect=RuntimeError('failure')))
    assert invoke(tmp_path) == 1
    saved = manifest(tmp_path)
    assert saved['runs']['adaptive']['status'] == 'coverage_met'
    assert saved['runs']['baseline']['status'] == 'failed'


def test_interrupt_does_not_launch_second_workflow(tmp_path, runs, monkeypatch):
    monkeypatch.setattr(comparison, 'run_adaptive', Mock(side_effect=KeyboardInterrupt))
    baseline = Mock()
    monkeypatch.setattr(comparison, 'run_baseline', baseline)
    assert invoke(tmp_path) == 130
    baseline.assert_not_called()
    saved = manifest(tmp_path)
    assert saved['runs']['adaptive']['status'] == 'interrupted'
    assert saved['runs']['baseline']['status'] == 'skipped'
