"""Offline tests for OpenAlex retrieval; no network access."""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from agent import openalex_retrieval as retrieval
from agent.api_usage import APIUsageTracker, UsageLimits, BudgetExceededError


def response(status=200):
    obj = Mock()
    obj.status_code = status
    obj.raise_for_status.side_effect = (Exception(f'HTTP {status}') if status >= 400 else None)
    obj.json.return_value = {"results": [{
        "id": "https://openalex.org/W1", "title": "Paper", "abstract_inverted_index": {"hello": [0], "world": [1]},
        "authorships": [{"author": {"display_name": "A"}}], "publication_year": 2024,
    }]}
    return obj


def tracker(limit=5):
    return APIUsageTracker({"api_calls": 0, "tokens_used": 0}, UsageLimits(max_api_calls=limit))


def test_production_fields_exclude_annotation_and_mislabel(monkeypatch):
    get = Mock(return_value=response())
    monkeypatch.setattr(retrieval.requests, 'get', get)
    papers = retrieval.retrieve_publications('query', retry_delay=0)
    assert get.call_args.kwargs['params']['per_page'] == 10
    assert len(papers) == 1
    assert papers[0]['abstract'] == 'hello world'
    assert not {'research_question', 'human_relevance_score', 'human_relevant'} & papers[0].keys()


def test_retries_429_and_counts_every_attempt(monkeypatch):
    replies = iter([response(429), response(200)])
    monkeypatch.setattr(retrieval.requests, 'get', lambda *a, **k: next(replies))
    t = tracker()
    assert len(retrieval.retrieve_publications('query', tracker=t, retry_delay=0)) == 1
    assert t.execution['api_calls'] == 2


def test_budget_stops_before_retry(monkeypatch):
    calls = []
    def get(*args, **kwargs):
        calls.append(1)
        return response(503)
    monkeypatch.setattr(retrieval.requests, 'get', get)
    t = tracker(limit=1)
    with pytest.raises(BudgetExceededError):
        retrieval.retrieve_publications('query', tracker=t, retry_delay=0)
    assert len(calls) == 1
    assert t.execution['api_calls'] == 1


def test_no_retry_on_client_error(monkeypatch):
    calls = []
    def get(*args, **kwargs):
        calls.append(1)
        return response(400)
    monkeypatch.setattr(retrieval.requests, 'get', get)
    with pytest.raises(Exception, match='HTTP 400'):
        retrieval.retrieve_publications('query', retry_delay=0)
    assert len(calls) == 1


def test_timeout_retry(monkeypatch):
    replies = iter([retrieval.requests.Timeout('timeout'), response(200)])
    def get(*args, **kwargs):
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(retrieval.requests, 'get', get)
    t = tracker()
    retrieval.retrieve_publications('query', tracker=t, retry_delay=0)
    assert t.execution['api_calls'] == 2


def test_filters_and_limits(monkeypatch):
    captured = {}
    def get(*args, **kwargs):
        captured.update(kwargs)
        return response()
    monkeypatch.setattr(retrieval.requests, 'get', get)
    retrieval.retrieve_publications('query', max_results=2, min_citations=10, year_from=2020, year_to=2025)
    assert captured['params']['per_page'] == 2
    assert 'cited_by_count:>9' in captured['params']['filter']
    assert 'from_publication_date:2020-01-01' in captured['params']['filter']
    assert 'to_publication_date:2025-12-31' in captured['params']['filter']


def test_english_filter_composes_with_filters_and_excludes_unknown_languages(monkeypatch):
    reply = response()
    reply.json.return_value["results"] = [
        {"id": "W1", "title": "English work", "language": "en"},
        {"id": "W2", "title": "French work", "language": "fr"},
        {"id": "W3", "title": "Unknown language"},
    ]
    get = Mock(return_value=reply)
    monkeypatch.setattr(retrieval.requests, "get", get)
    papers = retrieval.retrieve_publications("query", language="en", year_from=2020)
    assert get.call_args.kwargs["params"]["filter"] == "language:en,from_publication_date:2020-01-01"
    assert [paper["publication_id"] for paper in papers] == ["W1"]
    assert papers[0]["abstract"] is None


@pytest.mark.parametrize("work_types", [None, ("article", "letter")])
def test_work_type_exclusions_apply_even_with_an_explicit_allowlist(monkeypatch, work_types):
    excluded = ("editorial", "letter", "erratum", "other", "paratext", "retraction")
    reply = response()
    reply.json.return_value["results"] = [
        {"id": f"W{index}", "title": "Excluded work", "language": "en", "type": work_type}
        for index, work_type in enumerate(excluded, 1)
    ] + [
        {"id": "W7", "title": "Research article", "language": "en", "type": "article"},
        {"id": "W8", "title": "Unknown type", "language": "en"},
    ]
    get = Mock(return_value=reply)
    monkeypatch.setattr(retrieval.requests, "get", get)
    papers = retrieval.retrieve_publications(
        "query", language="en", work_types=work_types, excluded_work_types=excluded,
    )
    assert get.call_args.kwargs["params"]["filter"].split(",") == [
        "language:en", *(f"type:!{work_type}" for work_type in excluded),
    ]
    assert [paper["publication_id"] for paper in papers] == ["W7", "W8"]


def test_invalid_year_range():
    with pytest.raises(ValueError):
        retrieval.retrieve_publications('query', year_from=2025, year_to=2020)


@pytest.mark.parametrize('retain', [False, True])
def test_missing_abstract_retention_defaults_to_true(monkeypatch, retain):
    reply = response()
    reply.json.return_value['results'].append({
        'id': 'https://openalex.org/W2', 'title': 'Missing abstract',
        'abstract_inverted_index': None,
    })
    get = Mock(return_value=reply)
    monkeypatch.setattr(retrieval.requests, 'get', get)
    options = {} if retain else {'retain_missing_abstracts': False}
    papers = retrieval.retrieve_publications('query', **options)
    assert [p['publication_id'] for p in papers] == (
        ['https://openalex.org/W1', 'https://openalex.org/W2'] if retain
        else ['https://openalex.org/W1'])
    if retain:
        assert papers[1]['abstract'] is None
        assert 'filter' not in get.call_args.kwargs['params']
    else:
        assert get.call_args.kwargs['params']['filter'] == 'has_abstract:true'


@pytest.mark.parametrize('work_types,expected', [
    (None, [('W1', 'article'), ('W2', 'book'), ('W3', None)]),
    (('Article',), [('W1', 'article'), ('W3', None)]),
])
def test_optional_work_types_keep_unknown_types(monkeypatch, work_types, expected):
    reply = response()
    reply.json.return_value['results'] = [
        {'id': 'W1', 'title': 'First', 'type': 'article'},
        {'id': 'W2', 'abstract_inverted_index': {'Summary': [0]}, 'type': 'book'},
        {'id': 'W3', 'title': '   '},
    ]
    get = Mock(return_value=reply)
    monkeypatch.setattr(retrieval.requests, 'get', get)
    papers = retrieval.retrieve_publications('query', work_types=work_types)
    assert [(paper['publication_id'], paper['work_type']) for paper in papers] == expected
    assert papers[-1]['title'] is None and papers[-1]['abstract'] is None
    assert 'filter' not in get.call_args.kwargs['params']
    if work_types is None:
        assert papers[1]['title'] is None and papers[1]['abstract'] == 'Summary'


def test_fixed_search_baseline_keeps_its_provider_filters(monkeypatch):
    get = Mock(return_value=response())
    monkeypatch.setattr(retrieval.requests, 'get', get)
    retrieval.retrieve_baseline_publications('query')
    assert get.call_args.kwargs['params']['filter'].split(',') == [
        'has_abstract:true', 'type:' + '|'.join(retrieval.ALLOWED_WORK_TYPES),
    ]


@pytest.mark.parametrize('payload', [None, [], 'unexpected', {}, {'error': 'private'},
                                     {'results': None}, {'results': {}}, {'results': 'bad'}])
def test_invalid_envelope_is_not_empty_evidence(monkeypatch, payload):
    reply = response()
    reply.json.return_value = payload
    get = Mock(return_value=reply)
    monkeypatch.setattr(retrieval.requests, 'get', get)
    t = tracker()
    with pytest.raises(retrieval.OpenAlexResponseError, match='results array'):
        retrieval.retrieve_publications('query', tracker=t, retry_delay=0)
    assert get.call_count == t.execution['api_calls'] == 1


def test_invalid_json_has_safe_error_and_is_not_retried(monkeypatch):
    reply = response()
    reply.json.side_effect = ValueError('Private response body')
    get = Mock(return_value=reply)
    monkeypatch.setattr(retrieval.requests, 'get', get)
    with pytest.raises(retrieval.OpenAlexResponseError, match='not valid JSON') as error:
        retrieval.retrieve_publications('query')
    assert 'Private response body' not in str(error.value)
    assert error.value.__suppress_context__
    assert get.call_count == 1


def test_valid_empty_results(monkeypatch):
    reply = response()
    reply.json.return_value = {'results': [], 'meta': {'count': 0}}
    monkeypatch.setattr(retrieval.requests, 'get', Mock(return_value=reply))
    t = tracker()
    assert retrieval.retrieve_publications('query', tracker=t) == []
    assert t.execution['api_calls'] == 1


@pytest.mark.parametrize('field,value', [
    ('id', None), ('id', ''), ('id', 'https://example.org/W1'), ('id', 'W0'),
    ('title', []),
    ('doi', {}), ('type', []), ('publication_year', '2024'),
    ('publication_year', True), ('cited_by_count', -1), ('cited_by_count', 2.5),
    ('authorships', {}), ('authorships', [None]), ('authorships', [{'author': 'bad'}]),
    ('authorships', [{'author': {'display_name': ['bad']}}]),
    ('abstract_inverted_index', []), ('abstract_inverted_index', {'word': '0'}),
    ('abstract_inverted_index', {'word': [-1]}),
    ('abstract_inverted_index', {'word': [True]}),
    ('abstract_inverted_index', {'word': [0, 0]}),
    ('abstract_inverted_index', {'word': [0], 'other': [0]}),
])
def test_malformed_records_reject_entire_batch(monkeypatch, field, value):
    reply = response()
    # A valid preceding record must not turn a malformed batch into partial success.
    valid = reply.json.return_value['results'][0]
    reply.json.return_value['results'].append({**valid, field: value})
    monkeypatch.setattr(retrieval.requests, 'get', Mock(return_value=reply))
    with pytest.raises(retrieval.OpenAlexResponseError, match='result 1: invalid'):
        retrieval.retrieve_publications('query', retain_missing_abstracts=True)


@pytest.mark.parametrize('record', [None, [], 'bad record', 12])
def test_non_object_records_rejected(monkeypatch, record):
    reply = response()
    reply.json.return_value = {'results': [record]}
    monkeypatch.setattr(retrieval.requests, 'get', Mock(return_value=reply))
    with pytest.raises(retrieval.OpenAlexResponseError, match='publication record'):
        retrieval.retrieve_publications('query')


def test_missing_required_id_is_rejected(monkeypatch):
    reply = response()
    del reply.json.return_value['results'][0]['id']
    monkeypatch.setattr(retrieval.requests, 'get', Mock(return_value=reply))
    with pytest.raises(retrieval.OpenAlexResponseError, match='invalid id'):
        retrieval.retrieve_publications('query')


def test_optional_null_metadata_and_extra_fields_are_supported(monkeypatch):
    reply = response()
    record = reply.json.return_value['results'][0]
    record.update(doi=None, type=None, publication_year=None, cited_by_count=None,
                  authorships=[{'author': None}, {'author': {'display_name': None}}],
                  additional_api_field={'anything': True})
    monkeypatch.setattr(retrieval.requests, 'get', Mock(return_value=reply))
    paper = retrieval.retrieve_publications('query')[0]
    assert paper['publication_id'] == 'https://openalex.org/W1'
    assert paper['abstract'] == 'hello world'
    assert paper['cited_by_count'] is None
    assert paper['doi'] is None
    assert paper['work_type'] is None
    assert paper['publication_year'] is None
    record['authorships'] = None
    assert retrieval.retrieve_publications('query')[0]['authors'] == ''
    record['cited_by_count'] = 0
    assert retrieval.retrieve_publications('query')[0]['cited_by_count'] == 0


def test_provider_cannot_exceed_requested_limit(monkeypatch):
    reply = response()
    reply.json.return_value['results'] *= 2
    monkeypatch.setattr(retrieval.requests, 'get', Mock(return_value=reply))
    with pytest.raises(retrieval.OpenAlexResponseError, match='more results than requested'):
        retrieval.retrieve_publications('query', max_results=1)


def test_controller_mode_retains_unidentified_records_for_diagnostics(monkeypatch):
    reply = response()
    reply.json.return_value["results"].append({"title": "A work without an identifier"})
    monkeypatch.setattr(retrieval.requests, "get", Mock(return_value=reply))
    papers = retrieval.retrieve_publications("query", include_unidentified=True)
    assert [paper["publication_id"] for paper in papers] == ["https://openalex.org/W1", None]
