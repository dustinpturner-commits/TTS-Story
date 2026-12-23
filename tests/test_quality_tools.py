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
    module._quality_pass_state.clear()
    return module


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_quality_pass_regenerates_flagged_once_rechecks_and_rebuilds(app_module, monkeypatch, tmp_path):
    job = make_book(tmp_path)
    heard = {'tts_chunk_000000.wav': ['Golf. Probably gold.', 'Gold. Probably gold.'],
             'tts_chunk_000001.wav': ['No.'], 'tts_chunk_000002.wav': ['She said it twice.']}

    class Fake:
        model_name = 'fake'

        def __init__(self, *a):
            pass

        def transcribe(self, path):
            options = heard[os.path.basename(path)]
            return options.pop(0) if len(options) > 1 else options[0]
    monkeypatch.setattr(speech_check, 'Transcriber', Fake)
    scheduled = []

    def fake_restore(job_id):
        app_module.jobs[job_id] = {'regen_tasks': {}}
        return app_module.jsonify({'success': True})

    def fake_schedule(job_id, chunk_id, text, voice):
        scheduled.append((chunk_id, text, voice))
        path = job / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
        data, sr = sf.read(path)
        sf.write(path, data * 0.9, sr)  # new take
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
        app_module.jobs[job_id]['regen_tasks'][chunk_id] = {'status': 'completed'}
    monkeypatch.setattr(app_module, 'restore_library_item_to_review', fake_restore)
    monkeypatch.setattr(app_module, '_schedule_chunk_regeneration', fake_schedule)
    monkeypatch.setattr(app_module, 'jobs', {})
    app_module._run_quality_pass('book1', job, 'fake')
    state = app_module._quality_pass_state['book1']
    assert state['stage'] == 'done', state
    assert scheduled == [('1-0', 'Gold. Probably gold.', {})]
    assert state['flagged'] == 1 and state['regenerated'] == 1 and state['still_flagged'] == 0
    assert (job / 'chapter_01').glob('*.mp3') and (job / 'full_story.mp3').exists()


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
