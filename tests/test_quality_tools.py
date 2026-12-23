import json
import os
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src import speech_check

SR = 24000


def make_book(root, job_id='book1'):
    job = root / job_id
    chunks_dir = job / 'chapter_01' / 'chunks'
    chunks_dir.mkdir(parents=True)
    chunks, files = [], []
    texts = [('narrator', 'Gold. Probably gold.'), ('cress', 'No.'), ('narrator', 'She said it twice.')]
    for i, (speaker, text) in enumerate(texts):
        name = f'tts_chunk_{i:06d}.wav'
        t = np.arange(int(SR * 1.0)) / SR
        sf.write(chunks_dir / name, (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), SR)
        rel = f'chapter_01/chunks/{name}'
        chunks.append({'id': f'1-{i}', 'speaker': speaker, 'text': text, 'relative_file': rel.replace('/', '\\'),
                       'voice_assignment': {'voice': 'v', 'speed': 0.97 if speaker == 'narrator' else 1.0}})
        files.append(rel)
    (job / 'chunks_metadata.json').write_text(json.dumps({'engine': 'gemini_tts', 'chunks': chunks}), encoding='utf-8')
    manifest = {'chapter_mode': True, 'chapters': [{'index': 0, 'title': 'Chapter 1', 'chapter_dir': 'chapter_01',
                                                    'chunk_files': files}],
                'all_full_story_chunks': files}
    (job / 'review_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return job


@pytest.fixture
def app_module(monkeypatch, tmp_path):
    import app as module
    monkeypatch.setattr(module, 'OUTPUT_DIR', tmp_path)
    monkeypatch.setattr(module, 'CONFIG_FILE', str(tmp_path / 'config.json'))
    monkeypatch.setattr(module, 'REDO_HISTORY_PATH', tmp_path / 'redo_history.json')
    module._quality_pass_state.clear()
    return module


class FakeTranscriber:
    """Returns queued transcripts per file name; the last one repeats."""
    model_name = 'fake'
    heard = {}

    def __init__(self, *a):
        pass

    @staticmethod
    def available():
        return True

    def transcribe(self, path):
        options = FakeTranscriber.heard[os.path.basename(path)]
        return options.pop(0) if len(options) > 1 else options[0]


def test_quality_pass_checks_then_stops_for_review(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    monkeypatch.setattr(speech_check, 'Transcriber', FakeTranscriber)
    scheduled = []
    monkeypatch.setattr(app_module, '_schedule_chunk_regeneration', lambda *a: scheduled.append(a))
    app_module._run_quality_pass('book1', job, 'fake')
    state = app_module._quality_pass_state['book1']
    assert state['stage'] == 'review' and state['flagged'] == 1, state
    assert state['kind'] == 'check' and state['checked_now'] == 3
    assert state['message'].startswith('Quality pass finished: 3 passages checked now.') and 'Nothing was regenerated' in state['message']
    # Run again with nothing changed: it says so instead of looking idle.
    app_module._run_quality_pass('book1', job, 'fake')
    state = app_module._quality_pass_state['book1']
    assert state['checked_now'] == 0 and '0 passages checked now, 3 unchanged since the last check' in state['message']
    assert scheduled == []  # nothing is sent to a voice service before a person decides
    items = app_module.app.test_client().get('/api/library/book1/speech-check/review').get_json()['items']
    assert [i['chunk_id'] for i in items] == ['1-0']
    diff = items[0]['differences'][0]
    assert (diff['expected'], diff['heard'], diff['reason']) == ('gold', 'golf', None)
    assert diff['script_after'] == 'probably gold' and diff['next_passage'] == 'no'


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_redo_regenerates_only_ticked_passages_rechecks_and_rebuilds(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.', 'Gold. Probably gold.'],
                             'tts_chunk_000001.wav': ['Know.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    monkeypatch.setattr(speech_check, 'Transcriber', FakeTranscriber)
    speech_check.check_job(job, FakeTranscriber())
    scheduled = []

    def fake_restore(job_id):
        app_module.jobs[job_id] = {'regen_tasks': {}}
        return app_module.jsonify({'success': True})

    def fake_schedule(job_id, chunk_id, text, voice, **kwargs):
        scheduled.append(chunk_id)
        path = job / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
        data, sr = sf.read(path)
        sf.write(path, data * 0.9, sr)  # new take
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
        app_module.jobs[job_id]['regen_tasks'][chunk_id] = {'status': 'completed'}
    monkeypatch.setattr(app_module, 'restore_library_item_to_review', fake_restore)
    monkeypatch.setattr(app_module, '_schedule_chunk_regeneration', fake_schedule)
    monkeypatch.setattr(app_module, 'jobs', {})
    app_module._run_redo('book1', job, 'fake', ['1-0'])  # '1-1' ("Know." for "No.") left unticked
    state = app_module._quality_pass_state['book1']
    assert state['stage'] == 'done', state
    assert scheduled == ['1-0'] and state['regenerated'] == 1 and state['still_flagged'] == 0
    assert state['kind'] == 'redo'
    assert state['passages'] == [{'chunk_id': '1-0', 'status': 'completed', 'error': None, 'still_flagged': False}]
    assert (job / 'full_story.mp3').exists()


def test_redo_requires_ticked_passages_within_limit(app_module, tmp_path):
    make_book(tmp_path)
    client = app_module.app.test_client()
    assert client.post('/api/library/book1/speech-check/redo', json={'chunk_ids': []}).status_code == 400
    too_many = [f'x{i}' for i in range(app_module.QUALITY_PASS_MAX_REGENERATIONS + 1)]
    assert client.post('/api/library/book1/speech-check/redo', json={'chunk_ids': too_many}).status_code == 400


def test_marking_fine_and_accepting_a_spelling_are_remembered(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    speech_check.check_job(job, FakeTranscriber())
    client = app_module.app.test_client()
    assert client.post('/api/library/book1/speech-check/decision',
                       json={'chunk_id': '1-0', 'decision': 'fine'}).get_json()['success']
    item = client.get('/api/library/book1/speech-check/review').get_json()['items'][0]
    assert item['decision'] == 'fine'
    client.post('/api/library/book1/speech-check/accept-spelling', json={'expected': 'Gold', 'heard': 'Golf'})
    item = client.get('/api/library/book1/speech-check/review').get_json()['items'][0]
    assert item['verdict'] == 'fine' and item['differences'][0]['reason'] == 'accepted'
    # A new take of the passage clears the old "fine" decision.
    path = job / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
    speech_check.check_job(job, FakeTranscriber())
    assert client.get('/api/library/book1/speech-check/review').get_json()['items'][0]['decision'] is None


def test_quality_pass_requires_speech_package(app_module, monkeypatch, tmp_path):
    make_book(tmp_path)
    monkeypatch.setattr(speech_check.Transcriber, 'available', staticmethod(lambda: False))
    response = app_module.app.test_client().post('/api/library/book1/quality-pass')
    assert response.status_code == 400 and 'Install' in response.get_json()['error']


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_preview_builds_with_book_settings(app_module, tmp_path):
    make_book(tmp_path)
    response = app_module.app.test_client().post('/api/library/book1/preview', json={})
    data = response.get_json()
    assert data['success'] and data['chunks'] == 3
    assert (tmp_path / 'book1' / 'preview' / 'preview.mp3').exists()



@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_preview_continues_past_a_short_title_chapter(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    manifest = json.loads((job / 'review_manifest.json').read_text(encoding='utf-8'))
    files = manifest['chapters'][0]['chunk_files']
    # Title card: chapter one holds only the first passage, chapter two the rest.
    manifest['chapters'] = [{'index': 0, 'title': 'Title', 'chapter_dir': 'chapter_01', 'chunk_files': files[:1]},
                            {'index': 1, 'title': 'Chapter 1', 'chapter_dir': 'chapter_01', 'chunk_files': files[1:]}]
    (job / 'review_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    monkeypatch.setattr(app_module, 'PREVIEW_SECONDS', 2.5)
    client = app_module.app.test_client()
    assert client.post('/api/library/book1/preview', json={}).get_json()['chunks'] == 3
    assert client.post('/api/library/book1/preview', json={'chapter': 0}).get_json()['chunks'] == 1


def test_speaker_tempo_is_saved_per_book(app_module, tmp_path):
    make_book(tmp_path)
    client = app_module.app.test_client()
    assert client.post('/api/library/book1/speaker-tempo', json={'speaker': 'narrator', 'factor': 1.0309}).get_json()[
        'speaker_tempo'] == {'narrator': 1.0309}
    assert client.post('/api/library/book1/speaker-tempo', json={'speaker': 'cress', 'factor': 9}).status_code == 400
    assert client.post('/api/library/book1/speaker-tempo', json={'speaker': 'narrator', 'factor': 1}).get_json()[
        'speaker_tempo'] == {}
    chunks = client.get('/api/library/book1/chunks').get_json()
    assert chunks['speaker_tempo'] == {}


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_rebuild_many_applies_current_settings(app_module, tmp_path):
    make_book(tmp_path, 'a')
    make_book(tmp_path, 'b')
    config = {**app_module.DEFAULT_CONFIG, 'natural_pauses': True, 'chunk_leveling': True}
    app_module.save_config(config)
    response = app_module.app.test_client().post('/api/library/rebuild-many',
                                                 json={'job_ids': ['a', 'b', 'missing', '../x']})
    results = {r['job_id']: r['success'] for r in response.get_json()['results']}
    assert results == {'a': True, 'b': True, 'missing': False}
    assert app_module.load_job_metadata(tmp_path / 'a')['natural_pauses'] is True
    assert (tmp_path / 'a' / 'full_story.mp3').exists()


def test_install_endpoint(app_module, monkeypatch):
    calls = []
    monkeypatch.setattr(speech_check.Transcriber, 'available', staticmethod(lambda: False))
    monkeypatch.setattr(app_module.subprocess, 'run', lambda cmd, **k: calls.append(cmd) or types.SimpleNamespace(
        returncode=0, stdout='ok', stderr=''))

    class Now:
        def __init__(self, target, **k):
            self.target = target

        def start(self):
            self.target()
    monkeypatch.setattr(app_module.threading, 'Thread', Now)
    client = app_module.app.test_client()
    assert client.get('/api/speech-check/install').get_json()['available'] is False
    client.post('/api/speech-check/install')
    assert calls and calls[0][-1] == 'faster-whisper' and calls[0][1:4] == ['-m', 'pip', 'install']
    monkeypatch.setattr(app_module, '_settings_change_allowed', lambda: False)
    app_module._speech_install_state.update(running=False)
    assert client.post('/api/speech-check/install').status_code == 403


def test_apply_rewrites_replaces_only_the_named_words(app_module):
    text = 'Then Cress said, “Cress!”'
    assert app_module.apply_rewrites(text, [{'start': 5, 'end': 10, 'original': 'Cress', 'text': 'Kress'}]) == \
        'Then Kress said, “Cress!”'
    with pytest.raises(ValueError):  # script changed since the review was loaded
        app_module.apply_rewrites(text, [{'start': 0, 'end': 4, 'original': 'When', 'text': 'x'}])
    with pytest.raises(ValueError):
        app_module.apply_rewrites(text, [{'start': 5, 'end': 10, 'original': 'Cress', 'text': 'a'},
                                         {'start': 8, 'end': 14, 'original': 'ss sai', 'text': 'b'}])


def test_redo_sends_rewritten_words_but_keeps_the_script(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    monkeypatch.setattr(speech_check, 'Transcriber', FakeTranscriber)
    speech_check.check_job(job, FakeTranscriber())
    calls = []

    def fake_restore(job_id):
        app_module.jobs[job_id] = {'regen_tasks': {}}
        return app_module.jsonify({'success': True})

    def fake_schedule(job_id, chunk_id, text, voice, spoken_text=None, **kwargs):
        calls.append((chunk_id, text, spoken_text))
        app_module.jobs[job_id]['regen_tasks'][chunk_id] = {'status': 'completed'}
    monkeypatch.setattr(app_module, 'restore_library_item_to_review', fake_restore)
    monkeypatch.setattr(app_module, '_schedule_chunk_regeneration', fake_schedule)
    monkeypatch.setattr(app_module, '_rebuild_library_all', lambda job_id: None)
    monkeypatch.setattr(app_module, 'jobs', {})
    item = app_module.app.test_client().get('/api/library/book1/speech-check/review').get_json()['items'][0]
    d = item['differences'][0]
    rewrite = {'start': d['script_start'], 'end': d['script_end'], 'original': d['script_original'], 'text': 'Gohld'}
    app_module._run_redo('book1', job, 'fake', ['1-0'], {'1-0': [rewrite]})
    assert calls == [('1-0', 'Gold. Probably gold.', 'Gohld. Probably gold.')]


def test_redo_endpoint_refuses_a_stale_rewrite(app_module, tmp_path):
    make_book(tmp_path)
    response = app_module.app.test_client().post('/api/library/book1/speech-check/redo', json={
        'chunk_ids': ['1-0'], 'rewrites': {'1-0': [{'start': 0, 'end': 4, 'original': 'Lead', 'text': 'Led'}]}})
    assert response.status_code == 400 and 'no longer there' in response.get_json()['error']


def test_words_not_to_check_clear_existing_flags_in_every_view(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably golf.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    monkeypatch.setattr(speech_check, 'Transcriber', FakeTranscriber)
    speech_check.check_job(job, FakeTranscriber())
    client = app_module.app.test_client()
    assert len(client.get('/api/library/book1/speech-check/review').get_json()['items']) == 1
    assert client.get('/api/library/book1/speech-check').get_json()['summary']['mismatch'] == 1
    words = client.post('/api/speech-check/ignore-words', json={'add': 'Gold'}).get_json()['words']
    assert words == ['Gold']
    assert client.post('/api/speech-check/ignore-words', json={'add': 'gold'}).get_json()['words'] == ['Gold']
    review = client.get('/api/library/book1/speech-check/review').get_json()
    assert review['items'] == [] and review['ignore_words'] == ['Gold']
    assert client.get('/api/library/book1/speech-check').get_json()['summary']['mismatch'] == 0
    assert client.post('/api/speech-check/ignore-words', json={'remove': 'GOLD'}).get_json()['words'] == []
    assert len(client.get('/api/library/book1/speech-check/review').get_json()['items']) == 1


def test_redo_ticks_and_rewrites_are_remembered_until_a_new_take(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    speech_check.check_job(job, FakeTranscriber())
    client = app_module.app.test_client()
    item = client.get('/api/library/book1/speech-check/review').get_json()['items'][0]
    assert item['redo_choice'] is None
    d = item['differences'][0]
    rewrite = {'start': d['script_start'], 'end': d['script_end'], 'original': d['script_original'], 'text': 'Gohld'}
    assert client.post('/api/library/book1/speech-check/selection',
                       json={'chunk_id': '1-0', 'redo': False, 'rewrites': [rewrite]}).get_json()['success']
    item = client.get('/api/library/book1/speech-check/review').get_json()['items'][0]
    assert item['redo_choice'] is False and item['rewrites'] == [rewrite]
    path = job / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
    speech_check.check_job(job, FakeTranscriber())
    item = client.get('/api/library/book1/speech-check/review').get_json()['items'][0]
    assert item['redo_choice'] is None and item['rewrites'] == []
    bad = {**rewrite, 'original': 'Lead'}
    assert client.post('/api/library/book1/speech-check/selection',
                       json={'chunk_id': '1-0', 'redo': True, 'rewrites': [bad]}).status_code == 400


def test_redo_queue_lists_passage_regenerations_by_book(app_module, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, 'jobs', {
        'book1': {'collection_title': 'Lamp 13', 'chunks': [{'id': '1-0', 'speaker': 'narrator', 'text': 'Gold.'},
                                                            {'id': '1-1', 'speaker': 'cress', 'text': 'No.'}],
                  'regen_tasks': {'1-0': {'status': 'completed', 'requested_at': '2026-12-22T20:09:00'},
                                  '1-1': {'status': 'running', 'requested_at': '2026-12-22T20:09:01'}}},
        'job2': {'status': 'completed'},
    })
    data = app_module.app.test_client().get('/api/queue/redos').get_json()
    assert data['active'] == 1 and len(data['books']) == 1
    book = data['books'][0]
    assert book['title'] == 'Lamp 13'
    assert [p['chunk_id'] for p in book['passages']] == ['1-1', '1-0']  # working first
    assert book['passages'][1]['text'] == 'Gold.'


@pytest.mark.parametrize('reason', ['quota', 'error'])
def test_redo_waits_out_provider_limits_like_a_job(app_module, monkeypatch, tmp_path, reason):
    from datetime import datetime, timedelta, timezone
    job = make_book(tmp_path)
    calls = []

    def fake_restore(job_id):
        app_module.jobs[job_id] = {'regen_tasks': {}}
        return app_module.jsonify({'success': True})

    def fake_schedule(job_id, chunk_id, text, voice, spoken_text=None, pause_on_limits=False):
        calls.append(chunk_id)
        assert pause_on_limits
        if len(calls) == 1:  # first try hits the limit
            resume = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
            app_module.jobs[job_id]['regen_tasks'][chunk_id] = {
                'status': 'paused', 'pause_reason': reason, 'resume_at': resume if reason == 'quota' else None}
        else:
            app_module.jobs[job_id]['regen_tasks'][chunk_id] = {'status': 'completed'}
    seen = []
    original = app_module._set_quality_pass

    def spy(job_id, **changes):
        if changes.get('stage') == 'paused':
            seen.append(changes['message'])
        original(job_id, **changes)
    monkeypatch.setattr(app_module, '_set_quality_pass', spy)
    monkeypatch.setattr(app_module, 'ERROR_PAUSE_SCHEDULE_SECONDS', (1, 1))
    monkeypatch.setattr(app_module, 'restore_library_item_to_review', fake_restore)
    monkeypatch.setattr(app_module, '_schedule_chunk_regeneration', fake_schedule)
    monkeypatch.setattr(app_module, '_rebuild_library_all', lambda job_id: None)
    monkeypatch.setattr(app_module, 'jobs', {})
    monkeypatch.setattr(speech_check.Transcriber, 'available', staticmethod(lambda: False))
    app_module._run_redo('book1', job, 'fake', ['1-0'])
    state = app_module._quality_pass_state['book1']
    assert calls == ['1-0', '1-0'] and state['stage'] == 'done' and state['regenerated'] == 1, state
    assert len(seen) == 1 and ('daily limit' in seen[0] if reason == 'quota' else 'failing for now' in seen[0])


def test_scheduled_regeneration_pauses_on_daily_limit_only_when_asked(app_module, monkeypatch):
    import time as _time
    from datetime import datetime, timezone
    from src.engines.gemini_quota import GeminiQuotaExhausted
    resume = datetime(2026, 12, 23, 8, 0, tzinfo=timezone.utc)

    def boom(*a, **k):
        raise GeminiQuotaExhausted('daily limit', resume)
    monkeypatch.setattr(app_module, '_perform_chunk_regeneration', boom)
    monkeypatch.setattr(app_module, 'jobs', {'b': {'regen_tasks': {}}})
    app_module.chunk_regen_controls.pop('b', None)
    for chunk_id, pause in (('1-0', True), ('1-1', False)):
        app_module._schedule_chunk_regeneration('b', chunk_id, 'Text.', {}, pause_on_limits=pause)
    deadline = _time.time() + 5
    tasks = app_module.jobs['b']['regen_tasks']
    while _time.time() < deadline and not all(t['status'] in ('paused', 'failed') for t in tasks.values()):
        _time.sleep(0.05)
    assert tasks['1-0']['status'] == 'paused' and tasks['1-0']['pause_reason'] == 'quota'
    assert tasks['1-0']['resume_at'] == resume.isoformat()
    assert tasks['1-1']['status'] == 'failed'


def test_finished_redos_stay_in_the_queue_after_the_book_is_reopened(app_module, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, 'jobs', {
        'book1': {'collection_title': 'Lamp 13', 'chunks': [{'id': '1-43', 'speaker': 'narrator', 'text': 'Corvanes.'}],
                  'regen_tasks': {'1-43': {'status': 'running', 'requested_at': '2026-12-22T20:57:00'}}}})
    app_module._update_regen_status('book1', '1-43', status='completed', completed_at='2026-12-22T20:57:30')
    app_module.redo_history.mark_still_flagged(app_module.REDO_HISTORY_PATH, 'book1', {'1-43': True}, None)
    app_module.redo_history.record_run(app_module.REDO_HISTORY_PATH, {
        'job_id': 'book1', 'started_at': '2026-12-22T20:56:59', 'message': 'Done: 1 passage regenerated'})
    # Reopening the book for review replaces the job entry and its in-memory tasks.
    app_module.jobs['book1'] = {'collection_title': 'Lamp 13', 'chunks': []}
    client = app_module.app.test_client()
    book = client.get('/api/queue/redos').get_json()['books'][0]
    assert book['title'] == 'Lamp 13' and book['run']['message'] == 'Done: 1 passage regenerated'
    passage = book['passages'][0]
    assert (passage['chunk_id'], passage['status'], passage['still_flagged']) == ('1-43', 'completed', True)
    assert passage['text'] == 'Corvanes.'
    client.post('/api/queue/redos/clear', json={'job_id': 'book1'})
    assert client.get('/api/queue/redos').get_json()['books'] == []


def test_review_shows_take_time_and_the_previous_take(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.', 'Gulf. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    speech_check.check_job(job, FakeTranscriber())
    path = job / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
    previous = job / app_module.PREVIOUS_TAKES_DIR / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
    previous.parent.mkdir(parents=True)
    shutil.copy2(path, previous)
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 60))  # the new take
    speech_check.check_job(job, FakeTranscriber())
    item = app_module.app.test_client().get('/api/library/book1/speech-check/review').get_json()['items'][0]
    assert item['previous_heard'] == 'Golf. Probably gold.' and item['heard'] == 'Gulf. Probably gold.'
    assert item['previous_url'].startswith('/static/audio/book1/previous_takes/chapter_01/chunks/tts_chunk_000000.wav?take=')
    assert item['file_url'].endswith(f'?take={int(path.stat().st_mtime)}') and item['take_time']


def test_redo_can_correct_the_script_or_only_the_spoken_words(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    speech_check.check_job(job, FakeTranscriber())
    calls = []

    def fake_restore(job_id):
        app_module.jobs[job_id] = {'regen_tasks': {}}
        return app_module.jsonify({'success': True})

    def fake_schedule(job_id, chunk_id, text, voice, spoken_text=None, **kwargs):
        calls.append((text, spoken_text))
        app_module.jobs[job_id]['regen_tasks'][chunk_id] = {'status': 'completed'}
    monkeypatch.setattr(app_module, 'restore_library_item_to_review', fake_restore)
    monkeypatch.setattr(app_module, '_schedule_chunk_regeneration', fake_schedule)
    monkeypatch.setattr(app_module, '_rebuild_library_all', lambda job_id: None)
    monkeypatch.setattr(app_module, 'jobs', {})
    # "Gold. Probably gold." -> correct the first word in the script, respell the last one for the voice only.
    script_fix = {'start': 0, 'end': 4, 'original': 'Gold', 'text': "Gold's", 'scope': 'script'}
    spoken_fix = {'start': 15, 'end': 19, 'original': 'gold', 'text': 'gohld', 'scope': 'spoken'}
    app_module._run_redo('book1', job, 'fake', ['1-0'], {'1-0': [script_fix]})
    app_module._run_redo('book1', job, 'fake', ['1-0'], {'1-0': [script_fix, spoken_fix]})
    assert calls == [("Gold's. Probably gold.", None), ("Gold's. Probably gold.", "Gold's. Probably gohld.")]
    with pytest.raises(ValueError):
        app_module.apply_rewrites('Gold.', [{**script_fix, 'scope': 'everywhere'}])


def test_regenerated_passages_stay_reviewable_after_they_pass_the_check(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    FakeTranscriber.heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.', 'Gold. Probably gold.'],
                             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}
    speech_check.check_job(job, FakeTranscriber())
    path = job / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 60))  # the new take
    speech_check.check_job(job, FakeTranscriber())
    app_module.redo_history.record_passage(app_module.REDO_HISTORY_PATH, {
        'job_id': 'book1', 'chunk_id': '1-0', 'status': 'completed',
        'requested_at': '2026-12-22T21:10:00', 'completed_at': '2026-12-22T21:10:20'})
    data = app_module.app.test_client().get('/api/library/book1/speech-check/review').get_json()
    assert data['items'] == []  # no longer flagged...
    recent = data['recent'][0]  # ...but still there to listen to
    assert (recent['chunk_id'], recent['check'], recent['heard']) == ('1-0', 'matches the script', 'Gold. Probably gold.')
    assert recent['previous_heard'] == 'Golf. Probably gold.' and recent['regenerated_at'] == '2026-12-22T21:10:20'
    assert recent['file_url'].startswith('/static/audio/book1/chapter_01/chunks/tts_chunk_000000.wav?take=')


def test_a_whole_passage_edit_is_accepted(app_module):
    text = '“Lake’s a day’s drive up. Lake, town, the lot. Up there.”'
    edited = '“Lake’s a day’s drive up. Lake, town, the whole lot. Up there.”'
    whole = {'start': 0, 'end': len(text), 'original': text, 'text': edited, 'scope': 'script'}
    assert app_module.apply_rewrites(text, [whole]) == edited
