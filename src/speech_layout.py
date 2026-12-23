"""Natural pauses and even loudness when chunks are stitched together.

Cloud voices (Gemini in particular) return each passage with almost no
silence at either end, and each request comes back at its own loudness. Joined
back to back, sentences run into each other and one character can be several
times louder than the narrator. This module plans, for every chunk:

* the pause after it, from the punctuation at the join: a short breath when
  the sentence continues ("Shiny," -> "said the voice ..."), a sentence pause
  otherwise, and a longer pause when the speaker changes after a full stop;
* a gain that brings its speech level close to a common target, keeping a
  little of the original difference so whispers stay quieter than shouts.

Chunk text and speaker come from the job's ``chunks_metadata.json``. Without
it, pauses fall back to the sentence pause and leveling still works from the
audio alone. Pause-marker chunks (already silence) get no extra pause.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Pause lengths in milliseconds.
CONTINUATION_PAUSE_MS = 200   # sentence continues: "No," -> "Cress said ..."
SENTENCE_PAUSE_MS = 450       # same speaker, next sentence or paragraph
SPEAKER_CHANGE_PAUSE_MS = 550  # full stop, then someone else speaks

# Leveling: speech frames are those above SPEECH_FLOOR_DB; their RMS is moved
# LEVELING_STRENGTH of the way to TARGET_SPEECH_DB, within +/- MAX_GAIN_DB,
# and never so far that peaks pass PEAK_CEILING_DB.
TARGET_SPEECH_DB = -20.0
SPEECH_FLOOR_DB = -45.0
LEVELING_STRENGTH = 0.8
MAX_GAIN_DB = 12.0
PEAK_CEILING_DB = -1.0
FRAME_SECONDS = 0.02

_SENTENCE_END = re.compile(r"[.!?…]['\"’”)\]]*\s*$")
_OPENS_LOWER = re.compile(r"^\s*['\"‘“(\[]*[a-z]")


@dataclass
class ChunkInfo:
    text: str = ""
    speaker: str = ""
    is_pause: bool = False


def pause_after(previous: ChunkInfo, following: ChunkInfo) -> int:
    """Return the pause (ms) to insert between two spoken chunks."""
    if previous.is_pause or following.is_pause:
        return 0
    prev_text = previous.text.strip()
    next_text = following.text.strip()
    if not prev_text or not next_text:
        return SENTENCE_PAUSE_MS
    if not _SENTENCE_END.search(prev_text) or _OPENS_LOWER.match(next_text):
        return CONTINUATION_PAUSE_MS
    if previous.speaker and following.speaker and previous.speaker != following.speaker:
        return SPEAKER_CHANGE_PAUSE_MS
    return SENTENCE_PAUSE_MS


def speech_level_db(samples: np.ndarray, sample_rate: int) -> Optional[float]:
    """RMS level (dBFS) of the frames that contain speech, or None if silent."""
    mono = samples if samples.ndim == 1 else samples.mean(axis=1)
    frame = max(1, int(sample_rate * FRAME_SECONDS))
    usable = len(mono) - len(mono) % frame
    if usable <= 0:
        return None
    frames = mono[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    floor = 10 ** (SPEECH_FLOOR_DB / 20)
    speech = rms[rms > floor]
    if speech.size == 0:
        return None
    level = math.sqrt(float(np.mean(speech ** 2)))
    return 20 * math.log10(max(level, 1e-9))


def leveling_gain_db(samples: np.ndarray, sample_rate: int) -> float:
    """Gain (dB) that brings this chunk's speech toward the common target."""
    level = speech_level_db(samples, sample_rate)
    if level is None:
        return 0.0
    gain = (TARGET_SPEECH_DB - level) * LEVELING_STRENGTH
    gain = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, gain))
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0:
        headroom = PEAK_CEILING_DB - 20 * math.log10(peak)
        gain = min(gain, headroom)
    return gain


def _norm(path: str) -> str:
    return str(path).replace("\\", "/").lower()


def load_chunk_info(files: Iterable[str]) -> Dict[str, ChunkInfo]:
    """Find chunk text and speaker for ``files`` from the job's chunk metadata."""
    files = list(files)
    info: Dict[str, ChunkInfo] = {}
    searched = set()
    for file_path in files:
        for parent in list(Path(file_path).parents)[:4]:
            metadata_path = parent / "chunks_metadata.json"
            key = str(metadata_path)
            if key in searched:
                continue
            searched.add(key)
            if not metadata_path.is_file():
                continue
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Could not read %s for pause planning: %s", metadata_path, exc)
                continue
            for chunk in (data.get("chunks") if isinstance(data, dict) else data) or []:
                if not isinstance(chunk, dict):
                    continue
                entry = ChunkInfo(text=str(chunk.get("text") or ""), speaker=str(chunk.get("speaker") or ""))
                for candidate in (chunk.get("file_path"), chunk.get("relative_file")):
                    if not candidate:
                        continue
                    path = Path(str(candidate).replace("\\", "/"))
                    if not path.is_absolute():
                        path = parent / path
                    info[_norm(path)] = entry
    result: Dict[str, ChunkInfo] = {}
    for file_path in files:
        entry = info.get(_norm(file_path)) or ChunkInfo()
        if Path(file_path).name.startswith("pause_chunk_"):
            entry = ChunkInfo(text=entry.text, speaker=entry.speaker, is_pause=True)
        result[file_path] = entry
    return result


def plan_pauses(files: List[str], natural_pauses: bool) -> List[int]:
    """Pause (ms) after each file; the last is always 0."""
    if not natural_pauses or len(files) < 2:
        return [0] * len(files)
    chunks = load_chunk_info(files)
    pauses = [pause_after(chunks[a], chunks[b]) for a, b in zip(files, files[1:])]
    return pauses + [0]


def parse_speaker_tempo(value) -> Dict[str, float]:
    """Read per-speaker speed changes from a dict or "narrator=1.03, cress=0.98" text."""
    pairs = value.items() if isinstance(value, dict) else (
        item.split("=", 1) for item in str(value or "").replace(";", ",").split(",") if "=" in item)
    result = {}
    for speaker, factor in pairs:
        try:
            factor = float(factor)
        except (TypeError, ValueError):
            continue
        speaker = str(speaker).strip()
        if speaker and 0.5 <= factor <= 2.0 and abs(factor - 1.0) >= 0.005:
            result[speaker] = factor
    return result


_FFMPEG_LOOKUP: List[Optional[str]] = []


def _ffmpeg() -> Optional[str]:
    """ffmpeg's path, looked up once (the lookup prints a line each time it runs)."""
    if not _FFMPEG_LOOKUP:
        from .audio_merger import _find_ffmpeg
        _FFMPEG_LOOKUP.append(_find_ffmpeg())
    return _FFMPEG_LOOKUP[0]


def _change_tempo(source: str, destination: Path, factor: float) -> bool:
    """Speed speech up or down without changing pitch (ffmpeg atempo)."""
    import subprocess

    ffmpeg = _ffmpeg()
    if not ffmpeg:
        logger.warning("ffmpeg not found; speed change skipped for %s", source)
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                             "-filter:a", f"atempo={factor:.4f}", "-c:a", "pcm_s16le", str(destination)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning("Speed change failed for %s: %s", source, result.stderr.strip()[:200])
        return False
    return True


def level_file(source: str, destination: Path, *, leveling: bool = True, tempo: float = 1.0) -> Tuple[str, float]:
    """Write a leveled and/or re-timed copy of a WAV chunk; return (path to use, gain applied)."""
    import soundfile as sf

    if Path(source).name.startswith("pause_chunk_"):
        return source, 0.0
    current, gain = source, 0.0
    if leveling:
        try:
            data, sample_rate = sf.read(source, dtype="float32", always_2d=False)
            info = sf.info(source)
        except Exception as exc:  # Unreadable here: use it unchanged.
            logger.warning("Leveling skipped for %s: %s", source, exc)
            data = None
        if data is not None:
            gain = leveling_gain_db(data, sample_rate)
            if abs(gain) >= 0.1:
                scaled = np.clip(data * (10 ** (gain / 20)), -1.0, 1.0)
                destination.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(destination), scaled, sample_rate, subtype=info.subtype or "PCM_16")
                current = str(destination)
            else:
                gain = 0.0
    if abs(tempo - 1.0) >= 0.005:
        timed = destination.with_name(destination.stem + ".tempo.wav")
        if _change_tempo(current, timed, tempo):
            current = str(timed)
    return current, gain
