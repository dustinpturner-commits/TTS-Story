import base64
import io
import json
import wave
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.engines import gemini_quota
from src.engines.gemini_quota import (
    GeminiBudgetStore,
    GeminiQuotaExhausted,
    GeminiRequestBudget,
    classify_rate_limit,
    next_daily_reset,
)
from src.engines.gemini_tts_engine import GeminiTTSEngine
from src.text_processor import TextProcessor


@pytest.fixture(autouse=True)
def fresh_registry():
    gemini_quota.reset_registry_for_tests()
    yield
    gemini_quota.reset_registry_for_tests()


def wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(24000)
        stream.writeframes(b'\0\0' * 240)
    return buf.getvalue()


def ok():
    return SimpleNamespace(status_code=200, headers={}, json=lambda: {
        'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'inlineData': {
            'mimeType': 'audio/wav', 'data': base64.b64encode(wav_bytes()).decode()}}]}}]})


def quota_429(quota_id, retry='30s'):
    body = {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED', 'message': 'You exceeded your current quota.',
                      'details': [
                          {'@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                           'violations': [{'quotaId': quota_id, 'quotaMetric': 'generativelanguage.googleapis.com/x'}]},
                          {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': retry}]}}
    return SimpleNamespace(status_code=429, headers={}, json=lambda: body)


class FakeTime:
    def __init__(self, now):
        self.now = now
        self.tick = 0.0
        self.sleeps = []

    def clock(self):
        return self.tick

    def wall(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.tick += seconds
        self.now += timedelta(seconds=seconds)


def budget(fake, store=None):
    return GeminiRequestBudget('k:m', state=store or GeminiBudgetStore(None),
                               clock=fake.clock, now=fake.wall, sleep=fake.sleep)


def test_daily_reset_is_next_pacific_midnight():
    # 23:30 UTC on Dec 20 is 15:30 PST; next reset is Dec 21 00:00 PST = 08:00 UTC.
    now = datetime(2026, 12, 20, 23, 30, tzinfo=timezone.utc)
    assert next_daily_reset(now) == datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc)
    # In daylight time the reset is 07:00 UTC.
    summer = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
    assert next_daily_reset(summer).hour in (7, 8)


@pytest.mark.parametrize('quota_id, daily', [
    ('GenerateRequestsPerDayPerProjectPerModel', True),
    ('GenerateRequestsPerMinutePerProjectPerModel', False),
])
def test_classifies_daily_versus_per_minute(quota_id, daily):
    is_daily, delay = classify_rate_limit(quota_429(quota_id, '41.5s'))
    assert is_daily is daily
    assert delay == 41.5


def test_classify_tolerates_non_json_and_message_only():
    assert classify_rate_limit(SimpleNamespace(status_code=429, headers={'Retry-After': '3'},
                                               json=Mock(side_effect=ValueError))) == (False, 3.0)
    text = SimpleNamespace(status_code=429, headers={}, json=lambda: {'error': {
        'message': 'Rate limit exceeded (limit: 100 requests per day on Tier 1).'}})
    assert classify_rate_limit(text)[0] is True


def test_rpm_limit_waits_for_window_instead_of_sending():
    fake = FakeTime(datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
    b = budget(fake)
    for _ in range(3):
        b.acquire(rpm_limit=3, rpd_limit=0)
    assert fake.sleeps == []
    b.acquire(rpm_limit=3, rpd_limit=0)
    assert fake.sleeps and fake.tick >= 60


def test_rpd_limit_raises_without_sending_and_persists(tmp_path):
    path = tmp_path / 'quota.json'
    fake = FakeTime(datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
    b = budget(fake, GeminiBudgetStore(path))
    b.acquire(rpm_limit=0, rpd_limit=2)
    b.acquire(rpm_limit=0, rpd_limit=2)
    with pytest.raises(GeminiQuotaExhausted) as info:
        b.acquire(rpm_limit=0, rpd_limit=2)
    assert info.value.resume_at > fake.now
    saved = json.loads(path.read_text())
    assert saved['k:m']['count'] == 2
    assert 'secret' not in path.read_text()
    # A restart keeps the count and the exhausted marker.
    again = budget(fake, GeminiBudgetStore(path))
    with pytest.raises(GeminiQuotaExhausted):
        again.acquire(rpm_limit=0, rpd_limit=2)


def test_new_pacific_day_resets_count():
    fake = FakeTime(datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
    b = budget(fake)
    b.acquire(0, 1)
    with pytest.raises(GeminiQuotaExhausted) as info:
        b.acquire(0, 1)
    fake.now = info.value.resume_at + timedelta(seconds=1)
    b.acquire(0, 1)
    assert b.usage()['count'] == 1


def engine(request, tmp_path=None, **kw):
    return GeminiTTSEngine('secret-key', request_func=request, sleep_func=Mock(),
                           audio_converter=lambda raw, **k: raw,
                           quota_state_path=(tmp_path / 'q.json') if tmp_path else None, **kw)


def test_daily_429_raises_quota_and_blocks_later_requests(tmp_path):
    request = Mock(side_effect=[quota_429('GenerateRequestsPerDayPerProjectPerModel'), ok()])
    first = engine(request, tmp_path, auto_limits=True)
    with pytest.raises(GeminiQuotaExhausted):
        first.generate_audio('Hello')
    assert request.call_count == 1  # no retry loop against a spent daily quota
    second = engine(request, tmp_path, auto_limits=True)  # another job, same key and model
    with pytest.raises(GeminiQuotaExhausted):
        second.generate_audio('Hello')
    assert request.call_count == 1
    assert 'secret-key' not in (tmp_path / 'q.json').read_text()


def test_per_minute_429_retries_after_google_suggested_delay():
    request = Mock(side_effect=[quota_429('GenerateRequestsPerMinutePerProjectPerModel', '7s'), ok()])
    e = engine(request, auto_limits=True)
    assert e.generate_audio('Hello')[:4] == b'RIFF'
    e._sleep.assert_called_once_with(7.0)


def test_limits_default_off_and_models_have_separate_budgets():
    request = Mock(side_effect=[ok(), ok()])
    flash = engine(request)
    lite = engine(request, engine_name='gemini_tts_lite')
    assert flash.rpm_limit == flash.rpd_limit == 0
    assert flash.budget is not lite.budget
    flash.generate_audio('a')
    lite.generate_audio('b')
    assert request.call_count == 2


def test_engine_rpd_limit_stops_before_sending():
    request = Mock(side_effect=[ok(), ok()])
    e = engine(request, rpd_limit=1)
    e.generate_audio('a')
    with pytest.raises(GeminiQuotaExhausted):
        e.generate_audio('b')
    assert request.call_count == 1


TAGGED = (
    '[narrator]First paragraph.[/narrator]\n'
    '[narrator]Second paragraph.[/narrator]\n'
    '[direction]Whisper.[/direction][narrator]Quiet part.[/narrator]\n'
    '[direction]Whisper.[/direction][narrator]Still quiet.[/narrator]\n'
    '[alice]Hi.[/alice]\n'
    '[narrator]After Alice.[/narrator]\n'
    '******\n'
    '[narrator]After the pause.[/narrator]\n'
)


def test_merge_is_off_by_default():
    processor = TextProcessor(chunk_strategy='characters', char_soft_limit=1000, char_hard_limit=1150)
    assert len(processor.process_text(TAGGED)) == len(TextProcessor(chunk_strategy='characters').parse_speaker_segments(TAGGED))


def test_merge_joins_only_identical_neighbours():
    processor = TextProcessor(chunk_strategy='characters', char_soft_limit=1000, char_hard_limit=1150,
                              merge_adjacent_segments=True)
    segments = processor.process_text(TAGGED)
    texts = [(s['speaker'], s.get('delivery_instruction'), s['text']) for s in segments]
    assert texts[0] == ('narrator', None, 'First paragraph.\n\nSecond paragraph.')
    assert texts[1] == ('narrator', 'Whisper.', 'Quiet part.\n\nStill quiet.')
    assert texts[2][:2] == ('alice', None)
    assert texts[3][2] == 'After Alice.'
    # The pause marker stays its own segment between the two narrator passages.
    assert any(s['text'].strip() == '******' for s in segments)
    assert segments[-1]['text'] == 'After the pause.'
    assert all(len(s['chunks']) == 1 for s in segments)


def test_merge_respects_character_limit():
    text = ''.join(f'[narrator]{"x" * 40}.[/narrator]' for _ in range(5))
    processor = TextProcessor(chunk_strategy='characters', char_soft_limit=120, char_hard_limit=270,
                              merge_adjacent_segments=True)
    segments = processor.process_text(text)
    assert all(len(s['text']) <= 120 for s in segments)
    assert sum(s['text'].count('x') for s in segments) == 200
    assert len(segments) == 3


def test_job_pauses_for_quota_keeps_chunks_and_auto_resumes(monkeypatch, tmp_path):
    import queue as queue_module
    from pathlib import Path
    import app as app_module

    job_id = 'quota-pause'
    rendered = []
    resume_at = datetime(2026, 12, 21, 8, 2, tzinfo=timezone.utc)
    sections = [{'title': 'Chapter 1', 'content': 'a|b|c|d'}]

    class Engine:
        sample_rate = 24000
        device = 'test'

        def generate_batch(self, segments, voice_config, output_dir, speed=1, progress_cb=None, chunk_cb=None):
            files, order = [], 0
            for si, segment in enumerate(segments):
                for ci, text in enumerate(segment['chunks']):
                    if len(rendered) == 2 and not getattr(self, 'reset', False):
                        raise GeminiQuotaExhausted('Daily quota used up.', resume_at)
                    path = Path(output_dir) / f'chunk_{order:06d}.wav'
                    path.write_bytes(text.encode())
                    rendered.append(text)
                    progress_cb()
                    chunk_cb(ci, {'segment_index': si, 'chunk_index': ci, 'order_index': order}, str(path))
                    files.append(str(path))
                    order += 1
            return files

    engine_instance = Engine()
    monkeypatch.setattr(app_module, 'OUTPUT_DIR', tmp_path)
    monkeypatch.setattr(app_module, 'jobs', {})
    monkeypatch.setattr(app_module, 'pause_flags', {})
    monkeypatch.setattr(app_module, 'cancel_flags', {})
    monkeypatch.setattr(app_module, 'cancel_events', {})
    monkeypatch.setattr(app_module, 'job_queue', queue_module.Queue())
    monkeypatch.setattr(app_module, '_persist_job_state', lambda *a, **k: None)
    monkeypatch.setattr(app_module, '_create_text_processor_for_engine', lambda *a: SimpleNamespace(
        process_text=lambda text: [{'speaker': 'narrator', 'chunks': text.split('|')}]))
    monkeypatch.setattr(app_module, 'split_text_into_book_sections', lambda *a: {'sections': sections})
    monkeypatch.setattr(app_module, 'get_tts_engine', lambda *a, **k: engine_instance)
    monkeypatch.setattr(app_module, '_merge_review_job', lambda _id, entry, manifest: entry.update(status='completed'))
    config = {**app_module.DEFAULT_CONFIG, 'tts_engine': 'breeze_tts_2'}
    data = {'job_id': job_id, 'text': 'test', 'config': config, 'voice_assignments': {},
            'total_chunks': 4, 'review_mode': True, 'split_by_chapter': True, 'generate_full_story': True}
    entry = {'status': 'processing', 'total_chunks': 4, 'config_snapshot': config}
    app_module.jobs[job_id] = entry

    app_module._process_audio_job(data)
    assert entry['status'] == 'paused'
    assert entry['quota_resume_at'] == resume_at.isoformat()
    assert entry['resume_from_chunk_index'] == 2
    assert len(entry['chunks']) == 2
    assert 'Daily quota' in entry['error']
    assert app_module._serialize_job_payload(entry)['quota_resume_at'] == resume_at.isoformat()

    # Not due yet: nothing is requeued.
    assert app_module._resume_quota_paused_jobs(resume_at - timedelta(minutes=1)) == []
    # A plain user pause (no quota marker) is never auto-resumed.
    app_module.jobs['manual'] = {'status': 'paused'}
    monkeypatch.setattr(app_module, '_build_job_data_from_entry',
                        lambda jid, e: {**data, 'resume_from_chunk_index': e['resume_from_chunk_index']})
    assert app_module._resume_quota_paused_jobs(resume_at + timedelta(seconds=1)) == [job_id]
    assert entry['status'] == 'queued' and entry['quota_resume_at'] is None and entry['error'] is None
    assert app_module.jobs['manual']['status'] == 'paused'
    requeued = app_module.job_queue.get_nowait()
    assert requeued['resume_from_chunk_index'] == 2

    engine_instance.reset = True
    entry['status'] = 'processing'
    app_module._process_audio_job(requeued)
    assert rendered == list('abcd')
    assert entry['status'] == 'completed'
    assert [c['text'] for c in entry['chunks']] == list('abcd')


def test_settings_reach_engine_and_text_processor(monkeypatch, tmp_path):
    import app as app_module
    monkeypatch.setattr(app_module, 'GEMINI_TTS_QUOTA_FILE', tmp_path / 'q.json')
    config = {**app_module.DEFAULT_CONFIG, 'gemini_tts_api_key': 'k', 'gemini_tts_rpm_limit': '9',
              'gemini_tts_rpd_limit': 100, 'gemini_tts_merge_passages': True, 'gemini_tts_chunk_size': 1400}
    engine = app_module._create_engine('gemini_tts', config)
    assert (engine.rpm_limit, engine.rpd_limit) == (9, 100)
    processor = app_module._create_text_processor_for_engine('gemini_tts', 500, config)
    assert processor.merge_adjacent_segments is True and processor.merge_char_limit == 1400
    defaults = app_module._create_text_processor_for_engine('gemini_tts', 500, app_module.DEFAULT_CONFIG)
    assert defaults.merge_adjacent_segments is False
    for key in ('gemini_tts_merge_passages', 'gemini_tts_rpm_limit', 'gemini_tts_rpd_limit'):
        assert key in app_module.DEFAULT_CONFIG


def ok_with_usage(prompt=12, out=600):
    response = ok()
    body = response.json()
    body['usageMetadata'] = {'promptTokenCount': prompt, 'candidatesTokenCount': out, 'totalTokenCount': prompt + out}
    return SimpleNamespace(status_code=200, headers={}, json=lambda: body)


@pytest.mark.parametrize('status', [500, 502, 503, 504])
def test_server_errors_are_retried(status):
    error = SimpleNamespace(status_code=status, headers={}, json=lambda: {'error': {'message': 'overloaded'}})
    request = Mock(side_effect=[error, ok()])
    e = engine(request, auto_limits=True)
    assert e.generate_audio('Hello')[:4] == b'RIFF'
    assert request.call_count == 2


def test_server_error_gives_up_after_retries():
    from src.engines.gemini_tts_engine import GeminiTTSError
    error = SimpleNamespace(status_code=503, headers={}, json=lambda: {'error': {'message': 'overloaded'}})
    request = Mock(side_effect=[error, error, error])
    with pytest.raises(GeminiTTSError, match='503'):
        engine(request, max_retries=2, auto_limits=True).generate_audio('Hello')
    assert request.call_count == 3


def test_client_errors_are_not_retried():
    from src.engines.gemini_tts_engine import GeminiTTSError
    bad = SimpleNamespace(status_code=400, headers={}, json=lambda: {'error': {'message': 'bad'}})
    request = Mock(side_effect=[bad, ok()])
    with pytest.raises(GeminiTTSError):
        engine(request).generate_audio('Hello')
    assert request.call_count == 1


def batch(e, tmp_path, segments, voice='Kore'):
    seen = []
    files = e.generate_batch(segments, {'narrator': {'voice': voice}}, tmp_path / 'out',
                             chunk_cb=lambda i, meta, path: seen.append(meta))
    return files, seen


def test_cache_reuses_identical_takes_and_reports_usage(tmp_path):
    from src.engines import audio_cache
    audio_cache.reset_registry_for_tests()
    request = Mock(side_effect=[ok_with_usage(), ok_with_usage()])
    e = engine(request, audio_cache_dir=tmp_path / 'cache', audio_cache_max_mb=5)
    segments = [{'speaker': 'narrator', 'chunks': ['One.', 'Two.']}]
    _, first = batch(e, tmp_path, segments)
    assert request.call_count == 2
    assert first[0]['usage'] == {'requests': 1, 'input_tokens': 12, 'output_tokens': 600}
    _, second = batch(e, tmp_path, segments)
    assert request.call_count == 2  # nothing sent the second time
    assert all(meta['usage'].get('cache_hit') and meta['usage']['requests'] == 0 for meta in second)


def test_cache_key_includes_voice_direction_and_model(tmp_path):
    from src.engines import audio_cache
    audio_cache.reset_registry_for_tests()
    request = Mock(side_effect=[ok() for _ in range(4)])
    e = engine(request, audio_cache_dir=tmp_path / 'cache', audio_cache_max_mb=5)
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['Same.']}])
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['Same.']}], voice='Puck')
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['Same.'], 'delivery_instruction': 'Whisper.'}])
    lite = engine(request, engine_name='gemini_tts_lite', audio_cache_dir=tmp_path / 'cache', audio_cache_max_mb=5)
    batch(lite, tmp_path, [{'speaker': 'narrator', 'chunks': ['Same.']}])
    assert request.call_count == 4


def test_fresh_take_bypasses_and_replaces_cache(tmp_path):
    from src.engines import audio_cache
    audio_cache.reset_registry_for_tests()
    request = Mock(side_effect=[ok(), ok()])
    e = engine(request, audio_cache_dir=tmp_path / 'cache', audio_cache_max_mb=5)
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['Again.']}])
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['Again.'], 'fresh_take': True}])
    assert request.call_count == 2
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['Again.']}])
    assert request.call_count == 2


def test_cache_off_by_default(tmp_path):
    request = Mock(side_effect=[ok(), ok()])
    e = engine(request)
    assert e.audio_cache is None
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['x.']}])
    batch(e, tmp_path, [{'speaker': 'narrator', 'chunks': ['x.']}])
    assert request.call_count == 2


def test_cache_evicts_least_recently_used(tmp_path):
    import os, time as _time
    from src.engines.audio_cache import AudioChunkCache
    wav = wav_bytes()
    cache = AudioChunkCache(tmp_path, max_bytes=len(wav) * 3)
    for index, key in enumerate(['a' * 64, 'b' * 64, 'c' * 64]):
        cache.put(key, wav)
        os.utime(cache._path(key), (1000 + index, 1000 + index))
    assert cache.get('a' * 64) is not None  # touch: now most recent
    cache.put('d' * 64, wav)
    assert cache.get('b' * 64) is None
    assert cache.get('a' * 64) is not None and cache.get('d' * 64) is not None
    assert cache.get('f' * 64) is None


def test_job_records_usage_totals(monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, 'jobs', {'j': {'status': 'processing'}})
    app_module._record_tts_usage('j', {'requests': 2, 'input_tokens': 10, 'output_tokens': 500})
    app_module._record_tts_usage('j', {'requests': 0, 'cache_hit': True})
    app_module._record_tts_usage('j', None)
    assert app_module.jobs['j']['tts_usage'] == {'chunks': 2, 'requests': 2, 'input_tokens': 10,
                                                 'output_tokens': 500, 'cache_hits': 1}
    assert app_module._serialize_job_payload(app_module.jobs['j'])['tts_usage']['chunks'] == 2


def test_cache_setting_reaches_engine(monkeypatch, tmp_path):
    import app as app_module
    monkeypatch.setattr(app_module, 'GEMINI_TTS_QUOTA_FILE', tmp_path / 'q.json')
    monkeypatch.setattr(app_module, 'GEMINI_TTS_AUDIO_CACHE_DIR', tmp_path / 'cache')
    config = {**app_module.DEFAULT_CONFIG, 'gemini_tts_api_key': 'k', 'gemini_tts_audio_cache_mb': 64}
    assert app_module._create_engine('gemini_tts', config).audio_cache.max_bytes == 64 * 1024 * 1024
    assert app_module._create_engine('gemini_tts', {**config, 'gemini_tts_audio_cache_mb': 0}).audio_cache is None


def test_presets_cover_every_tier():
    from src.gemini_tts_profiles import TIER_LIMITS, optimized_settings
    free, tier1, tier2 = (optimized_settings(t) for t in ('free', 'tier1', 'tier2'))
    assert (free['gemini_tts_rpm_limit'], free['gemini_tts_rpd_limit'], free['gemini_tts_max_parallel']) == (3, 10, 1)
    assert (tier1['gemini_tts_rpm_limit'], tier1['gemini_tts_rpd_limit'], tier1['gemini_tts_max_parallel']) == (9, 100, 2)
    assert (tier2['gemini_tts_rpm_limit'], tier2['gemini_tts_rpd_limit']) == (0, 0)
    for preset in (free, tier1, tier2):
        assert preset['gemini_tts_merge_passages'] and preset['gemini_tts_auto_limits']
        assert preset['gemini_tts_audio_cache_mb'] > 0 and preset['llm_gemini_chunk_size'] == 1500
    import app as app_module
    assert set(tier1) <= set(app_module.DEFAULT_CONFIG)
    with pytest.raises(ValueError):
        optimized_settings('tier9')


def test_optimize_endpoint_saves_preset(monkeypatch, tmp_path):
    import app as app_module
    monkeypatch.setattr(app_module, 'CONFIG_FILE', str(tmp_path / 'config.json'))
    client = app_module.app.test_client()
    bad = client.post('/api/gemini-tts/optimize', json={'tier': 'gold'})
    assert bad.status_code == 400
    response = client.post('/api/gemini-tts/optimize', json={'tier': 'tier1'})
    data = response.get_json()
    assert response.status_code == 200 and data['success']
    saved = app_module.load_config()
    assert saved['gemini_tts_rpd_limit'] == 100 and saved['gemini_tts_merge_passages'] is True
    assert saved['llm_gemini_chunk_size'] == 1500
    assert any('Rate limit' in note for note in data['notes'])


def test_learns_smaller_limits_from_google(tmp_path):
    body = quota_429('GenerateRequestsPerDayPerProjectPerModel-FreeTier').json()
    body['error']['details'][0]['violations'][0]['quotaValue'] = '10'
    daily = SimpleNamespace(status_code=429, headers={}, json=lambda: body)
    request = Mock(side_effect=[daily])
    e = engine(request, tmp_path, rpd_limit=100, auto_limits=True)
    with pytest.raises(GeminiQuotaExhausted):
        e.generate_audio('Hello')
    assert e._limits() == (0, 10)
    plain = engine(Mock(), rpd_limit=100)
    assert plain._limits() == (0, 100)


def test_learned_limits_expire_with_the_day():
    fake = FakeTime(datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
    b = budget(fake)
    b.learn_limit('rpm', 3)
    assert b.learned_limits() == {'rpm': 3, 'rpd': None}
    fake.now += timedelta(days=1)
    assert b.learned_limits() == {'rpm': None, 'rpd': None}


def test_effective_limit_takes_the_stricter():
    from src.engines.gemini_quota import effective_limit, reported_quota_limit
    assert effective_limit(0, None) == 0
    assert effective_limit(9, None) == 9
    assert effective_limit(0, 3) == 3
    assert effective_limit(9, 3) == 3
    assert reported_quota_limit(SimpleNamespace(json=lambda: {})) is None


def test_defaults_keep_upstream_request_behaviour(tmp_path):
    """No limits and no limit learning: no budget, no server-error retries, 429 retried then failed."""
    from src.engines.gemini_tts_engine import GeminiTTSError
    server = SimpleNamespace(status_code=503, headers={}, json=lambda: {'error': {'message': 'overloaded'}})
    request = Mock(side_effect=[server, ok()])
    with pytest.raises(GeminiTTSError, match='503'):
        engine(request, tmp_path).generate_audio('Hello')
    assert request.call_count == 1
    daily = quota_429('GenerateRequestsPerDayPerProjectPerModel')
    request = Mock(side_effect=[daily, daily])
    e = engine(request, tmp_path, max_retries=1)
    with pytest.raises(GeminiTTSError, match='429'):
        e.generate_audio('Hello')
    assert request.call_count == 2  # Retry-After/backoff then fail, as before
    e._sleep.assert_called_once_with(1)
    assert not (tmp_path / 'q.json').exists()  # nothing recorded without quota-aware mode
    assert e.quota_aware is False


def test_raising_the_daily_limit_takes_effect_immediately():
    fake = FakeTime(datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
    b = budget(fake)
    for _ in range(3):
        b.acquire(0, 3)
    with pytest.raises(GeminiQuotaExhausted):
        b.acquire(0, 3)
    b.acquire(0, 100)  # e.g. switched from the Free preset to Tier 1
    assert b.usage()['count'] == 4


def test_googles_daily_exhaustion_still_holds_after_raising_limit():
    fake = FakeTime(datetime(2026, 12, 20, 12, tzinfo=timezone.utc))
    b = budget(fake)
    b.mark_daily_exhausted(100)
    with pytest.raises(GeminiQuotaExhausted):
        b.acquire(0, 10000)


def test_refused_requests_are_refunded_and_patiently_retried():
    minute = quota_429('GenerateRequestsPerMinutePerProjectPerModel', '5s')
    request = Mock(side_effect=[minute, minute, minute, ok()])
    e = engine(request, rpd_limit=100, max_retries=1)
    assert e.generate_audio('Hello')[:4] == b'RIFF'
    assert request.call_count == 4  # more than max_retries=1: waiting is free
    assert e.budget.usage()['count'] == 1  # only the served request counts


def test_optimize_endpoint_respects_admin_check(monkeypatch, tmp_path):
    import app as app_module
    monkeypatch.setattr(app_module, 'CONFIG_FILE', str(tmp_path / 'config.json'))
    monkeypatch.setattr(app_module.api_access, 'access_mode', lambda config: app_module.api_access.KEY_REQUIRED)
    monkeypatch.setattr(app_module, '_network_api_settings_admin', lambda config: False)
    response = app_module.app.test_client().post('/api/gemini-tts/optimize', json={'tier': 'tier1'})
    assert response.status_code == 403
    assert app_module.load_config()['gemini_tts_rpd_limit'] == 0


def test_temporary_errors_only_in_quota_aware_mode():
    from src.engines.gemini_tts_engine import GeminiTemporaryError, GeminiTTSError
    server = SimpleNamespace(status_code=503, headers={}, json=lambda: {'error': {'message': 'overloaded'}})
    with pytest.raises(GeminiTemporaryError):
        engine(Mock(side_effect=[server, server]), max_retries=1, auto_limits=True).generate_audio('x')
    with pytest.raises(GeminiTTSError) as info:
        engine(Mock(side_effect=[server]), max_retries=1).generate_audio('x')
    assert not isinstance(info.value, GeminiTemporaryError)
    bad = SimpleNamespace(status_code=400, headers={}, json=lambda: {'error': {'message': 'bad'}})
    with pytest.raises(GeminiTTSError) as info:
        engine(Mock(side_effect=[bad]), auto_limits=True).generate_audio('x')
    assert not isinstance(info.value, GeminiTemporaryError)
    import requests as http
    with pytest.raises(GeminiTemporaryError):
        engine(Mock(side_effect=http.ConnectionError('down')), auto_limits=True).generate_audio('x')


def test_error_pause_schedule_escalates_and_resets_on_progress():
    import app as app_module
    entry = {}
    steps = [app_module._next_error_pause(entry, 3)[1] for _ in range(7)]
    assert steps == [300, 900, 1800, 3600, 7200, 7200, 7200]
    assert app_module._next_error_pause(entry, 4) == (1, 300)  # progress since last error
    assert app_module._next_error_pause(entry, 4) == (2, 900)


def test_job_pauses_on_temporary_error_and_auto_resumes(monkeypatch, tmp_path):
    import queue as queue_module
    from pathlib import Path
    import app as app_module
    from src.engines.gemini_tts_engine import GeminiTemporaryError

    job_id = 'error-pause'
    rendered = []

    class Engine:
        sample_rate = 24000
        device = 'test'
        fail = True

        def generate_batch(self, segments, voice_config, output_dir, speed=1, progress_cb=None, chunk_cb=None):
            files, order = [], 0
            for si, segment in enumerate(segments):
                for ci, text in enumerate(segment['chunks']):
                    if len(rendered) == 1 and self.fail:
                        raise GeminiTemporaryError('Gemini TTS HTTP 503: overloaded')
                    path = Path(output_dir) / f'chunk_{order:06d}.wav'
                    path.write_bytes(text.encode())
                    rendered.append(text)
                    progress_cb()
                    chunk_cb(ci, {'segment_index': si, 'chunk_index': ci, 'order_index': order}, str(path))
                    files.append(str(path))
                    order += 1
            return files

    engine_instance = Engine()
    monkeypatch.setattr(app_module, 'OUTPUT_DIR', tmp_path)
    monkeypatch.setattr(app_module, 'jobs', {})
    monkeypatch.setattr(app_module, 'pause_flags', {})
    monkeypatch.setattr(app_module, 'cancel_flags', {})
    monkeypatch.setattr(app_module, 'cancel_events', {})
    monkeypatch.setattr(app_module, 'job_queue', queue_module.Queue())
    monkeypatch.setattr(app_module, '_persist_job_state', lambda *a, **k: None)
    monkeypatch.setattr(app_module, '_create_text_processor_for_engine', lambda *a: SimpleNamespace(
        process_text=lambda text: [{'speaker': 'narrator', 'chunks': text.split('|')}]))
    monkeypatch.setattr(app_module, 'split_text_into_book_sections', lambda *a: {'sections': [{'title': 'Chapter 1', 'content': 'a|b|c'}]})
    monkeypatch.setattr(app_module, 'get_tts_engine', lambda *a, **k: engine_instance)
    monkeypatch.setattr(app_module, '_merge_review_job', lambda _id, entry, manifest: entry.update(status='completed'))
    config = {**app_module.DEFAULT_CONFIG, 'tts_engine': 'breeze_tts_2'}
    data = {'job_id': job_id, 'text': 'test', 'config': config, 'voice_assignments': {},
            'total_chunks': 3, 'review_mode': True, 'split_by_chapter': True, 'generate_full_story': True}
    entry = {'status': 'processing', 'total_chunks': 3, 'config_snapshot': config}
    app_module.jobs[job_id] = entry

    before = datetime.now(timezone.utc)
    app_module._process_audio_job(data)
    assert entry['status'] == 'paused' and entry['auto_pause_reason'] == 'error'
    assert entry['resume_from_chunk_index'] == 1 and entry['error_pause_count'] == 1
    wait = datetime.fromisoformat(entry['quota_resume_at']) - before
    assert timedelta(minutes=4, seconds=50) < wait < timedelta(minutes=5, seconds=10)
    assert app_module._serialize_job_payload(entry)['error_pause_count'] == 1

    monkeypatch.setattr(app_module, '_build_job_data_from_entry',
                        lambda jid, e: {**data, 'resume_from_chunk_index': e['resume_from_chunk_index']})
    assert app_module._resume_quota_paused_jobs(before + timedelta(minutes=6)) == [job_id]
    requeued = app_module.job_queue.get_nowait()
    engine_instance.fail = False
    entry['status'] = 'processing'
    app_module._process_audio_job(requeued)
    assert rendered == ['a', 'b', 'c'] and entry['status'] == 'completed'


def test_resume_takes_current_pacing_but_keeps_chunk_shape(monkeypatch, tmp_path):
    import app as app_module
    current = {**app_module.DEFAULT_CONFIG, 'gemini_tts_rpd_limit': 100, 'gemini_tts_auto_limits': True,
               'gemini_tts_merge_passages': True, 'gemini_tts_chunk_size': 1400}
    monkeypatch.setattr(app_module, 'load_config', lambda: dict(current))
    monkeypatch.setattr(app_module, '_load_job_text', lambda path: 'text')
    old_snapshot = {**app_module.DEFAULT_CONFIG, 'gemini_tts_chunk_size': 1000}
    data = app_module._build_job_data_from_entry('j', {'config_snapshot': old_snapshot})
    assert data['config']['gemini_tts_rpd_limit'] == 100 and data['config']['gemini_tts_auto_limits'] is True
    assert data['config']['gemini_tts_merge_passages'] is False and data['config']['gemini_tts_chunk_size'] == 1000
