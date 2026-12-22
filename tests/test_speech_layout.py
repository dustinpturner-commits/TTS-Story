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
