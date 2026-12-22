import json
import os

import numpy as np
import pytest
import soundfile as sf

from src import speech_check
from src.speech_check import compare, words


def test_flags_a_different_word():
    result = compare('Watch chain. Gold. Probably gold. Let me out.', 'Watch chain. Golf. Probably gold. Let me out.')
    assert result['status'] == 'mismatch'
    assert result['differences'] == [{'expected': 'gold', 'heard': 'golf', 'kind': 'replace'}]


@pytest.mark.parametrize('script, heard', [
    ('“There’s no such thing as a little bit out.”', "There's no such thing as a little bit out."),
    ('Tuppence had stolen a hole-punch.', 'Tuppence had stolen a hole punch.'),
    ('Mr. Gubbins owes me 3 favours.', 'Mister Gubbins owes me three favours.'),
    ('Cressida Corvane had been on the train.', 'Cresida Corvane had been on the train.'),  # name spelling
])
def test_ignores_punctuation_spelling_and_name_variants(script, heard):
    assert compare(script, heard)['status'] == 'ok'


def test_flags_missing_and_extra_words():
    assert compare('She opened the little red book.', 'She opened the red book.')['differences'][0]['kind'] == 'delete'
    assert compare('No.', 'No, no.')['status'] == 'mismatch'


def test_words_normalizes():
    assert words('“Shiny, SHINY!”') == ['shiny', 'shiny']


class FakeTranscriber:
    model_name = 'fake'

    def __init__(self, heard):
        self.heard, self.calls = heard, []

    def transcribe(self, path):
        self.calls.append(os.path.basename(path))
        return self.heard[os.path.basename(path)]


def make_job(tmp_path):
    chunks_dir = tmp_path / 'chapter_01' / 'chunks'
    chunks_dir.mkdir(parents=True)
    chunks = []
    for i, text in enumerate(['Gold. Probably gold.', '******', 'Said the voice.']):
        name = f'tts_chunk_{i:06d}.wav' if text != '******' else f'pause_chunk_{i:06d}.wav'
        sf.write(chunks_dir / name, np.zeros(2400, dtype=np.float32), 24000)
        chunks.append({'id': f'1-{i}', 'text': text, 'relative_file': f'chapter_01\\chunks\\{name}'})
    (tmp_path / 'chunks_metadata.json').write_text(json.dumps({'chunks': chunks}), encoding='utf-8')
    return chunks


def test_check_job_is_incremental_and_skips_pauses(tmp_path):
    chunks = make_job(tmp_path)
    fake = FakeTranscriber({'tts_chunk_000000.wav': 'Golf. Probably gold.', 'tts_chunk_000002.wav': 'Said the voice.'})
    results = speech_check.check_job(tmp_path, fake)
    assert sorted(fake.calls) == ['tts_chunk_000000.wav', 'tts_chunk_000002.wav']
    assert results['chunks']['1-0']['status'] == 'mismatch' and results['chunks']['1-2']['status'] == 'ok'
    assert speech_check.summarize(results, chunks, tmp_path) == {'checked': 2, 'mismatch': 1, 'error': 0}
    fake.calls.clear()
    speech_check.check_job(tmp_path, fake)
    assert fake.calls == []  # nothing changed, nothing re-checked
    path = tmp_path / 'chapter_01' / 'chunks' / 'tts_chunk_000000.wav'
    sf.write(path, np.zeros(4800, dtype=np.float32), 24000)  # regenerated take
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
    speech_check.check_job(tmp_path, fake)
    assert fake.calls == ['tts_chunk_000000.wav']


def test_api_reports_results_and_missing_package(monkeypatch, tmp_path):
    import app as app_module
    job = tmp_path / 'job1'
    job.mkdir()
    make_job(job)
    fake = FakeTranscriber({'tts_chunk_000000.wav': 'Golf. Probably gold.', 'tts_chunk_000002.wav': 'Said the voice.'})
    speech_check.check_job(job, fake)
    monkeypatch.setattr(app_module, 'OUTPUT_DIR', tmp_path)
    client = app_module.app.test_client()
    chunks = client.get('/api/library/job1/chunks').get_json()['chunks']
    assert chunks[0]['speech_check']['status'] == 'mismatch' and 'fingerprint' not in chunks[0]['speech_check']
    monkeypatch.setattr(speech_check.Transcriber, 'available', staticmethod(lambda: False))
    response = client.post('/api/library/job1/speech-check')
    assert response.status_code == 400 and 'faster-whisper' in response.get_json()['error']
    status = client.get('/api/library/job1/speech-check').get_json()
    assert status['summary'] == {'checked': 2, 'mismatch': 1, 'error': 0}
    assert client.get('/api/library/..%2Fetc/speech-check').status_code == 404
