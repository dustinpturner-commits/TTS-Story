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


def test_numbers_are_compared_as_spoken_words():
    assert speech_check.words('LAMP 13, the 11th of 300') == ['lamp', 'thirteen', 'the', 'eleventh', 'of', 'three', 'hundred']
    assert speech_check.compare('Lamp thirteen', 'Lamp 13')['status'] == 'ok'


def test_flag_reasons_separate_recognizer_spelling_from_real_changes():
    reason = lambda e, h: speech_check.difference_reason(speech_check.words(e), speech_check.words(h), 10)
    assert reason('Cress', 'Kress') == 'sound-alike'
    assert reason('hole', 'whole') == 'sound-alike'
    assert reason('as sleep', 'asleep') == 'joined'
    assert reason('in', 'and') == 'small word'
    for real in [('Cress', 'Chris'), ('goats', 'coats'), ('Tad', 'Dad'), ('Er', 'Her'), ('pistons', 'pissing')]:
        assert reason(*real) is None, real
    assert speech_check.difference_reason(['in'], ['and'], 3) is None  # short line: every word matters


def test_review_differences_show_context_and_neighbouring_passages():
    diffs = speech_check.review_differences('Then, very softly out of the dark', 'Then very softly out of the dark I think',
                                            before=['silence'], after=['he', 'crouched', 'down'])
    assert len(diffs) == 1
    d = diffs[0]
    assert (d['kind'], d['heard'], d['reason']) == ('insert', 'i think', None)
    assert d['script_before'] == 'very softly out of the dark' and d['next_passage'] == 'he crouched down'
    assert speech_check.verdict(diffs, 7) == 'likely'  # two added words


def test_review_items_use_book_order_and_show_whole_neighbouring_passages(tmp_path):
    import numpy as np
    import soundfile as sf
    chunks = []
    # order_index restarts in each chapter: sorting by it alone would mix the chapters.
    layout = [(1, 0, 'narrator', 'Chapter one ends here.'), (2, 0, 'narrator', 'Then, very softly, out of the dark:'),
              (2, 1, 'violet', '“A sad walrus.”'), (1, 1, 'narrator', 'He crouched down.')]
    for n, (chapter, order, speaker, text) in enumerate(layout):
        rel = f'c{chapter}/{order}.wav'
        (tmp_path / f'c{chapter}').mkdir(exist_ok=True)
        sf.write(tmp_path / rel, np.zeros(2400, dtype=np.float32), 24000)
        chunks.append({'id': f'{chapter}-{order}', 'chapter_index': chapter, 'order_index': order,
                       'speaker': speaker, 'text': text, 'relative_file': rel})
    heard = {'2-0': 'Then very softly out of the dark, I think...'}
    results = {'chunks': {}}
    for c in chunks:
        entry = speech_check.compare(c['text'], heard.get(c['id'], c['text']))
        entry['fingerprint'] = speech_check._fingerprint(tmp_path / c['relative_file'])
        results['chunks'][c['id']] = entry
    (tmp_path / 'speech_check.json').write_text(__import__('json').dumps(results), encoding='utf-8')
    items = speech_check.review_items(tmp_path, chunks)
    assert len(items) == 1
    item = items[0]
    assert item['previous']['text'] == 'He crouched down.'
    assert item['next'] == {'speaker': 'violet', 'text': '“A sad walrus.”', 'chapter': ''}
    assert {'missing': 'i think'} in item['script_marked']
    assert {'text': 'I think', 'mark': True} in item['heard_marked']
    assert ''.join(s.get('text', '') for s in item['script_marked']) == 'Then, very softly, out of the dark:'
