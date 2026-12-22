import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src import speech_layout
from src.audio_merger import AudioMerger
from src.speech_layout import (CONTINUATION_PAUSE_MS, SENTENCE_PAUSE_MS, SPEAKER_CHANGE_PAUSE_MS, ChunkInfo,
                               leveling_gain_db, pause_after, speech_level_db)

SR = 24000


def tone(seconds, level_db, freq=180.0):
    t = np.arange(int(SR * seconds)) / SR
    amplitude = 10 ** (level_db / 20) * np.sqrt(2)  # RMS -> peak for a sine
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize('previous, following, expected', [
    # Lines from the chapter that ran together.
    (('narrator', 'stolen nothing at all.'), ('narrator', 'Tuppence had stolen a hole-punch'), SENTENCE_PAUSE_MS),
    (('tuppence', 'Shiny,'), ('narrator', 'said the voice in the back of her head'), CONTINUATION_PAUSE_MS),
    (('cress', '“No,”'), ('narrator', 'Cress said under her breath.'), CONTINUATION_PAUSE_MS),
    (('tuppence', 'Little bit out.'), ('cress', '“There’s no such thing as a little bit out.”'), SPEAKER_CHANGE_PAUSE_MS),
    (('narrator', 'said Tuppence.'), ('narrator', 'Cress pressed her forehead'), SENTENCE_PAUSE_MS),
    (('cress', '“Stop!”'), ('narrator', 'she hissed.'), CONTINUATION_PAUSE_MS),
])
def test_pause_follows_punctuation_and_speaker(previous, following, expected):
    assert pause_after(ChunkInfo(previous[1], previous[0]), ChunkInfo(following[1], following[0])) == expected


def test_no_pause_next_to_pause_markers_and_default_without_text():
    assert pause_after(ChunkInfo('******', 'narrator', is_pause=True), ChunkInfo('Next.', 'narrator')) == 0
    assert pause_after(ChunkInfo(), ChunkInfo()) == SENTENCE_PAUSE_MS


def test_leveling_moves_loud_and_quiet_toward_target_but_keeps_some_difference():
    loud = leveling_gain_db(tone(1, -13), SR)
    quiet = leveling_gain_db(tone(1, -25), SR)
    assert loud < 0 < quiet
    loud_after = speech_level_db(tone(1, -13), SR) + loud
    quiet_after = speech_level_db(tone(1, -25), SR) + quiet
    assert abs(loud_after - quiet_after) < 3.0  # was 12 dB apart
    assert loud_after > quiet_after  # ordering preserved
    assert leveling_gain_db(np.zeros(SR, dtype=np.float32), SR) == 0.0


def test_leveling_is_capped_and_respects_peak_ceiling():
    assert leveling_gain_db(tone(1, -60 + 0.1), SR) == 0.0  # below speech floor: untouched
    whisper = leveling_gain_db(tone(1, -40), SR)
    assert whisper <= speech_layout.MAX_GAIN_DB
    spiky = tone(1, -30)
    spiky[100] = 0.9  # a click near full scale limits the gain
    assert leveling_gain_db(spiky, SR) <= speech_layout.PEAK_CEILING_DB - 20 * np.log10(0.9) + 1e-6


def write_job(tmp_path, chunks):
    chunk_dir = tmp_path / 'chapter_01' / 'chunks'
    chunk_dir.mkdir(parents=True)
    meta, files = [], []
    for index, (speaker, text, level, seconds) in enumerate(chunks):
        name = f'pause_chunk_{index:06d}.wav' if text == '******' else f'tts_chunk_{index:06d}.wav'
        path = chunk_dir / name
        data = np.zeros(int(SR * seconds), dtype=np.float32) if text == '******' else tone(seconds, level)
        sf.write(path, data, SR, subtype='PCM_16')
        meta.append({'speaker': speaker, 'text': text, 'relative_file': f'chapter_01\\chunks\\{name}',
                     'file_path': f'C:\\elsewhere\\{name}'})
        files.append(str(path))
    (tmp_path / 'chunks_metadata.json').write_text(json.dumps({'chunks': meta}), encoding='utf-8')
    return files


def test_plan_reads_job_metadata_with_windows_paths(tmp_path):
    files = write_job(tmp_path, [('tuppence', 'Shiny,', -30, .5), ('narrator', 'said the voice.', -22, .5),
                                 ('narrator', '******', 0, .5), ('cress', '“No,”', -13, .5)])
    assert speech_layout.plan_pauses(files, True) == [CONTINUATION_PAUSE_MS, 0, 0, 0]
    assert speech_layout.plan_pauses(files, False) == [0, 0, 0, 0]


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_merge_inserts_pauses_and_levels(tmp_path):
    files = write_job(tmp_path, [('narrator', 'stolen nothing at all.', -24, 1.0),
                                 ('cress', '“There’s no such thing.”', -13, 1.0)])
    out = tmp_path / 'out.wav'
    AudioMerger(natural_pauses=True, chunk_leveling=True).merge_wav_files(files, str(out), format='wav',
                                                                         cleanup_chunks=False)
    data, sr = sf.read(out)
    assert abs(len(data) / sr - (2.0 + SPEAKER_CHANGE_PAUSE_MS / 1000)) < 0.03
    first = speech_level_db(data[: sr], sr)
    second = speech_level_db(data[-sr:], sr)
    assert abs(first - second) < 3.0  # were 11 dB apart
    assert all(Path(f).exists() for f in files)  # originals untouched
    assert not list(tmp_path.glob('.out.leveled*'))  # temporary copies removed


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_merge_defaults_unchanged(tmp_path):
    files = write_job(tmp_path, [('narrator', 'One.', -24, 1.0), ('cress', 'Two.', -13, 1.0)])
    out = tmp_path / 'plain.wav'
    AudioMerger().merge_wav_files(files, str(out), format='wav', cleanup_chunks=False)
    data, sr = sf.read(out)
    assert abs(len(data) / sr - 2.0) < 0.03
    assert speech_level_db(data[-sr:], sr) - speech_level_db(data[:sr], sr) > 9


def test_settings_flow_to_mergers_and_library_rebuild(monkeypatch, tmp_path):
    import app as app_module
    config = {**app_module.DEFAULT_CONFIG, 'natural_pauses': True, 'chunk_leveling': True}
    merger = app_module._build_review_merger(config)
    assert merger.natural_pauses and merger.chunk_leveling
    defaults = app_module._build_review_merger(dict(app_module.DEFAULT_CONFIG))
    assert not defaults.natural_pauses and not defaults.chunk_leveling
    monkeypatch.setattr(app_module, 'load_config', lambda: dict(config))
    monkeypatch.setattr(app_module, 'load_job_metadata', lambda job_dir: {'inter_chunk_silence_ms': 0})
    options = app_module._load_library_merge_options(tmp_path, {})
    assert options['natural_pauses'] is True  # older jobs pick up the current setting on rebuild
    from src.gemini_tts_profiles import optimized_settings
    assert optimized_settings('tier1')['natural_pauses'] and optimized_settings('free')['chunk_leveling']


def test_jobs_db_uses_wal_and_longer_timeout(monkeypatch, tmp_path):
    import app as app_module
    monkeypatch.setattr(app_module, 'JOBS_DB_PATH', tmp_path / 'jobs.db')
    app_module._init_jobs_db()
    conn = app_module._get_jobs_db_connection()
    assert conn.execute('PRAGMA journal_mode').fetchone()[0].lower() == 'wal'
    assert app_module.JOBS_DB_TIMEOUT_SECONDS >= 30


def test_outcome_persistence_failure_does_not_mask_error(monkeypatch):
    import sqlite3
    import app as app_module
    calls = []

    def locked(*args, **kwargs):
        calls.append(1)
        raise sqlite3.OperationalError('database is locked')
    monkeypatch.setattr(app_module, '_persist_job_state', locked)
    monkeypatch.setattr(app_module, '_persist_chunks_metadata', lambda *a: None)
    monkeypatch.setattr(app_module.time, 'sleep', lambda s: None)
    app_module._persist_job_outcome('j', None)  # logs, does not raise
    assert len(calls) == 3


def test_restart_does_not_mark_partial_chapter_job_completed(monkeypatch, tmp_path):
    import app as app_module
    job_dir = tmp_path / 'job'
    (job_dir / 'chapter_01').mkdir(parents=True)
    (job_dir / 'chapter_01' / 'Chapter-1.mp3').write_bytes(b'x')
    entries = {
        'partial': {'status': 'processing', 'job_dir': str(job_dir), 'total_chunks': 351, 'processed_chunks': 120,
                    'last_completed_chunk_index': 119},
        'done': {'status': 'processing', 'job_dir': str(job_dir), 'total_chunks': 10, 'processed_chunks': 10},
    }
    monkeypatch.setattr(app_module, '_load_jobs_from_db', lambda: {k: dict(v) for k, v in entries.items()})
    monkeypatch.setattr(app_module, '_persist_job_state', lambda *a, **k: None)
    monkeypatch.setattr(app_module, 'jobs', {})
    app_module._restore_jobs_from_db()
    assert app_module.jobs['partial']['status'] == 'interrupted'
    assert app_module.jobs['partial']['resume_from_chunk_index'] == 120
    assert app_module.jobs['done']['status'] == 'completed'


def test_parallel_failure_keeps_chunks_already_finished(tmp_path):
    import time as _time
    from unittest.mock import Mock
    from src.engines.openai_tts_engine import OpenAITTSEngine
    engine = OpenAITTSEngine.__new__(OpenAITTSEngine)
    engine.name, engine.max_parallel = 'x', 2
    engine._work_items = lambda segments, voices: [
        {'order_index': i, 'text': t, 'assignment': None, 'speaker': 'n', 'segment_index': 0, 'chunk_index': i}
        for i, t in enumerate(['a', 'b', 'fail', 'd'])]

    def synth(text, assignment, fallback_speed):
        if text == 'fail':
            raise RuntimeError('boom')
        if text == 'b':
            _time.sleep(0.2)  # still in flight when 'fail' errors
        return b'RIFF'
    engine._synthesize = synth
    seen = []
    with pytest.raises(RuntimeError):
        engine.generate_batch([], {}, tmp_path, chunk_cb=lambda i, meta, path: seen.append(meta['order_index']),
                              parallel_workers=2)
    assert seen == [0, 1]


def test_speaker_tempo_parsing():
    assert speech_layout.parse_speaker_tempo('narrator=1.03, cress=0.98; bad=x, huge=5, same=1') == {
        'narrator': 1.03, 'cress': 0.98}
    assert speech_layout.parse_speaker_tempo({'narrator': '1.0309'}) == {'narrator': 1.0309}


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg required')
def test_merge_speeds_up_only_the_named_speaker(tmp_path):
    files = write_job(tmp_path, [('narrator', 'One two three.', -20, 2.0), ('cress', 'Four.', -20, 1.0)])
    out = tmp_path / 'tempo.wav'
    AudioMerger(speaker_tempo='narrator=1.25').merge_wav_files(files, str(out), format='wav', cleanup_chunks=False)
    data, sr = sf.read(out)
    assert abs(len(data) / sr - (2.0 / 1.25 + 1.0)) < 0.05
    assert all(Path(f).exists() for f in files)
