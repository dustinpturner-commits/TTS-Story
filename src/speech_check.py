"""Check generated passages against their script with local speech recognition.

Voices sometimes say a different word than the script ("Golf" for "Gold") or
skip or add words. Listening to a whole book to find those is slow. This module
transcribes each generated passage locally with faster-whisper and lists the
passages whose words differ from the script, so only those need a listen.

Nothing is sent anywhere: the model runs on this computer. The model is
downloaded from Hugging Face the first time (about 1.5 GB for distil-large-v3).

Results are saved next to the job as ``speech_check.json``, keyed by chunk id
and the audio file's size and modification time, so a regenerated passage is
checked again and unchanged ones are not.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "distil-large-v3"
RESULTS_FILE = "speech_check.json"

_NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
}
# Spelling variants recognizers often return; compared as equal.
_EQUIVALENT = {
    "ok": "okay", "mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint",
    "colour": "color", "grey": "gray", "towards": "toward",
}


def words(text: str) -> List[str]:
    """Lowercase words without punctuation, with common variants unified."""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = text.replace("’", "'").replace("‘", "'")
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)
    result = []
    for token in tokens:
        token = token.replace("'", "")
        token = _NUMBER_WORDS.get(token, token)
        result.append(_EQUIVALENT.get(token, token))
    return result


def _close(a: str, b: str) -> bool:
    """Same word spelled differently (a name, a hyphenation), not a different word."""
    if a == b:
        return True
    if len(a) >= 6 and len(b) >= 6:
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85
    return False


def compare(script: str, heard: str) -> Dict[str, Any]:
    """Compare script and transcript; list the words that differ."""
    expected, actual = words(script), words(heard)
    matcher = difflib.SequenceMatcher(None, expected, actual, autojunk=False)
    differences = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        said = " ".join(actual[j1:j2])
        wanted = " ".join(expected[i1:i2])
        if tag == "replace" and i2 - i1 == j2 - j1 and all(
                _close(a, b) for a, b in zip(expected[i1:i2], actual[j1:j2])):
            continue
        if "".join(expected[i1:i2]) == "".join(actual[j1:j2]):
            continue  # "hole punch" vs "holepunch"
        differences.append({"expected": wanted, "heard": said, "kind": tag})
    matched = sum(i2 - i1 for tag, i1, i2, _, _ in matcher.get_opcodes() if tag == "equal")
    accuracy = matched / len(expected) if expected else (1.0 if not actual else 0.0)
    return {"status": "mismatch" if differences else "ok", "accuracy": round(accuracy, 3),
            "heard": heard.strip(), "differences": differences}


class Transcriber:
    """Lazy faster-whisper model; one per process and model name."""

    _lock = threading.Lock()
    _models: Dict[str, Any] = {}

    def __init__(self, model_name: str = DEFAULT_MODEL, language: Optional[str] = "en"):
        self.model_name = model_name or DEFAULT_MODEL
        self.language = language or None

    @staticmethod
    def available() -> bool:
        try:
            import faster_whisper  # noqa: F401
        except Exception:
            return False
        return True

    def _model(self):
        with self._lock:
            model = self._models.get(self.model_name)
            if model is None:
                from faster_whisper import WhisperModel
                device, compute = "cpu", "int8"
                try:
                    import ctranslate2
                    if ctranslate2.get_cuda_device_count() > 0:
                        device, compute = "cuda", "float16"
                except Exception:
                    pass
                logger.info("Loading speech check model %s on %s", self.model_name, device)
                model = WhisperModel(self.model_name, device=device, compute_type=compute)
                self._models[self.model_name] = model
            return model

    def transcribe(self, path: str) -> str:
        # No script hint: a hint would make the recognizer "hear" the script
        # and hide the very mistakes this check looks for.
        segments, _ = self._model().transcribe(str(path), language=self.language, beam_size=5,
                                              vad_filter=False, condition_on_previous_text=False)
        return " ".join(segment.text.strip() for segment in segments)


def _fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def load_results(job_dir: Path) -> Dict[str, Any]:
    path = Path(job_dir) / RESULTS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"chunks": {}}
    return data if isinstance(data, dict) and isinstance(data.get("chunks"), dict) else {"chunks": {}}


def current_result(results: Dict[str, Any], chunk: Dict[str, Any], job_dir: Path) -> Optional[Dict[str, Any]]:
    """The saved result for a chunk, if its audio has not changed since."""
    entry = results.get("chunks", {}).get(str(chunk.get("id")))
    rel = chunk.get("relative_file")
    if not entry or not rel:
        return None
    path = Path(job_dir) / str(rel).replace("\\", "/")
    try:
        return entry if entry.get("fingerprint") == _fingerprint(path) else None
    except OSError:
        return None


def check_job(job_dir: Path, transcriber: Transcriber, *,
              progress: Optional[Callable[[int, int], None]] = None,
              should_stop: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Check every spoken chunk of a job that has no current result; save as it goes."""
    from .pause_markers import pause_seconds_for_text

    job_dir = Path(job_dir)
    metadata = json.loads((job_dir / "chunks_metadata.json").read_text(encoding="utf-8"))
    chunks = [c for c in metadata.get("chunks") or [] if isinstance(c, dict)]
    results = load_results(job_dir)
    todo = []
    for chunk in chunks:
        text = str(chunk.get("text") or "").strip()
        rel = chunk.get("relative_file")
        if not text or not rel or pause_seconds_for_text(text) is not None:
            continue
        if current_result(results, chunk, job_dir) is None:
            todo.append(chunk)
    started = time.monotonic()
    if progress:
        progress(0, len(todo))  # total is known before the (slow) model load
    for index, chunk in enumerate(todo, start=1):
        if should_stop and should_stop():
            break
        path = job_dir / str(chunk["relative_file"]).replace("\\", "/")
        if not path.exists():
            continue
        try:
            entry = compare(chunk.get("text") or "", transcriber.transcribe(str(path)))
        except Exception as exc:
            logger.warning("Speech check failed for chunk %s: %s", chunk.get("id"), exc)
            entry = {"status": "error", "error": str(exc)[:200]}
        entry["fingerprint"] = _fingerprint(path)
        results["chunks"][str(chunk.get("id"))] = entry
        if index % 10 == 0 or index == len(todo):
            _save(job_dir, results)
        if progress:
            progress(index, len(todo))
    results["model"] = transcriber.model_name
    results["seconds"] = round(time.monotonic() - started, 1)
    _save(job_dir, results)
    return results


def _save(job_dir: Path, results: Dict[str, Any]) -> None:
    from .json_storage import write_json_atomic
    write_json_atomic(Path(job_dir) / RESULTS_FILE, results)


def summarize(results: Dict[str, Any], chunks: List[Dict[str, Any]], job_dir: Path) -> Dict[str, int]:
    counts = {"checked": 0, "mismatch": 0, "error": 0}
    for chunk in chunks:
        entry = current_result(results, chunk, job_dir)
        if entry:
            counts["checked"] += 1
            if entry.get("status") in ("mismatch", "error"):
                counts[entry["status"]] += 1
    return counts
