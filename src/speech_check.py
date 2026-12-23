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

# Spelling variants recognizers often return; compared as equal.
_EQUIVALENT = {
    "ok": "okay", "mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint",
    "colour": "color", "grey": "gray", "towards": "toward",
}


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
            "nine": "ninth", "twelve": "twelfth"}


def number_words(n: int) -> List[str]:
    """Spoken form of 0..999,999 ("300" -> three hundred)."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + (number_words(n % 10) if n % 10 else [])
    if n < 1000:
        return number_words(n // 100) + ["hundred"] + (number_words(n % 100) if n % 100 else [])
    return number_words(n // 1000) + ["thousand"] + (number_words(n % 1000) if n % 1000 else [])


def _ordinal(spoken: List[str]) -> List[str]:
    last = spoken[-1]
    if last in _ORDINAL:
        last = _ORDINAL[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return spoken[:-1] + [last]


def _expand_number(token: str) -> List[str]:
    match = re.fullmatch(r"(\d{1,6})(st|nd|rd|th)?", token)
    if not match:
        return [token]
    spoken = number_words(int(match.group(1)))
    return _ordinal(spoken) if match.group(2) else spoken


def word_spans(text: str) -> List[tuple]:
    """(word, start, end) for each compared word; start/end index the original text.

    A number such as "300" gives several words (three, hundred) sharing one span.
    """
    original = str(text or "")
    result = []
    for match in re.finditer(r"[^\W_]+(?:['’‘][^\W_]+)?", original):
        token = unicodedata.normalize("NFKC", match.group(0)).lower()
        token = re.sub(r"['’‘]", "", token)
        token = unicodedata.normalize("NFKD", token).encode("ascii", "ignore").decode()
        if not token:
            continue
        for part in _expand_number(token):
            result.append((_EQUIVALENT.get(part, part), match.start(), match.end()))
    return result


def words(text: str) -> List[str]:
    """Lowercase words without punctuation, with numbers spelled out and common variants unified."""
    return [word for word, _, _ in word_spans(text)]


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
        old = results["chunks"].get(str(chunk.get("id")))
        if old and old.get("fingerprint") != entry["fingerprint"]:
            # A new take: remember what the one before it said, for comparison.
            entry["previous"] = {key: old.get(key) for key in ("status", "heard", "fingerprint")}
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


def still_flagged(entry: Dict[str, Any], chunk: Dict[str, Any], results: Dict[str, Any],
                  ignored: Optional[set] = None) -> bool:
    """A saved mismatch that still has differences under today's rules and lists."""
    if entry.get("status") == "error":
        return True
    if entry.get("status") != "mismatch":
        return False
    return bool(review_differences(chunk.get("text") or "", entry.get("heard") or "",
                                   accepted=results.get("accepted_spellings") or {}, ignored=ignored))


def summarize(results: Dict[str, Any], chunks: List[Dict[str, Any]], job_dir: Path,
              ignored: Optional[set] = None) -> Dict[str, int]:
    counts = {"checked": 0, "mismatch": 0, "error": 0}
    for chunk in chunks:
        entry = current_result(results, chunk, job_dir)
        if entry:
            counts["checked"] += 1
            if still_flagged(entry, chunk, results, ignored):
                counts[entry["status"]] += 1
    return counts


# ---------------------------------------------------------------------------
# Reviewing flagged passages
#
# A flag only means the recognizer wrote down different words. Many flags are
# the recognizer's spelling ("Kress" for the name "Cress"), a sound-alike word
# ("whole" for "hole") or a number written as digits. The helpers below sort
# each flag so a person listens to the likely mistakes first and nothing is
# sent back to a paid voice service until that person has ticked it.
# ---------------------------------------------------------------------------

CONTEXT_WORDS = 6
LIKELY, MAYBE, FINE = "likely", "maybe", "fine"

_HOMOPHONE_GROUPS = """
hole whole|hair hare|hairs hares|vale veil|see sea|blond blonde|there their theyre|to too two
its its|your youre|right write rite|know no|knew new|piece peace|weather whether|aloud allowed
brake break|grate great|heard herd|hour our|mail male|plain plane|rain reign rein|sale sail
tail tale|wait weight|way weigh|week weak|wood would|which witch|bear bare|flour flower
knight night|rode road rowed|sun son|through threw|toe tow|morning mourning|past passed
board bored|border boarder|cent scent sent|die dye|fair fare|feat feet|find fined|for four fore
guessed guest|hall haul|heal heel|hear here|lead led|loan lone|made maid|meat meet|mind mined
mist missed|none nun|oar or ore|pain pane|pair pear pare|peak peek|pole poll|pray prey
read red|real reel|role roll|sole soul|some sum|stair stare|steal steel|suite sweet|vain vein
waist waste|wear where ware|whine wine|yoke yolk|mamas mammas|beetles beatles|beetle beatle
shutter shudder|cheque check|tea tee|dear deer|be bee|by buy bye|in inn|seen scene|whose whos
""".split("|")
_HOMOPHONES: Dict[str, str] = {}
for _group in _HOMOPHONE_GROUPS:
    _members = _group.split()
    for _member in _members:
        _HOMOPHONES[_member] = _members[0]

_SMALL_WORDS = {"a", "an", "the", "and", "in", "on", "of", "it", "to", "at", "is", "as", "or", "but",
                "so", "that", "this", "with", "for", "by", "he", "she", "i", "oh"}


def sound_key(word: str) -> str:
    """A rough spelling-independent key: 'Cress' and 'Kress' give the same key."""
    w = re.sub(r"[^a-z]", "", word.lower())
    for pattern, replacement in (("^kn", "n"), ("^wr", "r"), ("^wh(?=o)", "h"), ("ph", "f"),
                                 ("ck", "k"), ("c(?=[eiy])", "s"), ("c", "k"), ("q", "k"),
                                 ("x", "ks"), ("dg", "j")):
        w = re.sub(pattern, replacement, w)
    w = re.sub(r"(.)\1+", r"\1", w)
    if len(w) > 2 and w.endswith("e") and w[-2] not in "aeiou":
        w = w[:-1]
    return w


def _same_sound(a: str, b: str) -> bool:
    if a == b:
        return True
    if _HOMOPHONES.get(a, a) == _HOMOPHONES.get(b, b):
        return True
    return len(a) >= 3 and sound_key(a) == sound_key(b)


def _accepted(expected: str, heard: str, accepted: Dict[str, List[str]]) -> bool:
    return heard in (accepted or {}).get(expected, [])


def difference_reason(expected: List[str], heard: List[str], passage_words: int,
                      accepted: Optional[Dict[str, List[str]]] = None) -> Optional[str]:
    """Why a difference is probably harmless, or None if it may be a real mistake."""
    if expected == heard:
        return "number"
    if "".join(expected) == "".join(heard):
        return "joined"
    if _accepted(" ".join(expected), " ".join(heard), accepted or {}):
        return "accepted"
    if expected and len(expected) == len(heard) and all(_same_sound(a, b) for a, b in zip(expected, heard)):
        return "sound-alike"
    joined_e = "".join(_HOMOPHONES.get(w, w) for w in expected)
    joined_h = "".join(_HOMOPHONES.get(w, w) for w in heard)
    if joined_e and (joined_e == joined_h or sound_key(joined_e) == sound_key(joined_h)):
        return "joined"
    if (passage_words >= 6 and len(expected) <= 1 and len(heard) <= 1
            and set(expected + heard) <= _SMALL_WORDS):
        return "small word"
    return None


def chunk_order_key(chunk: Dict[str, Any]) -> tuple:
    """Book order: chapter first, then position in the chapter."""
    def number(value, default):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    position = chunk.get("order_index")
    if position is None:
        position = chunk.get("chunk_index")
    return (number(chunk.get("chapter_index"), 0.0), number(position, float("inf")))


def marked_segments(text: str, spans: List[tuple], marks: List[tuple]) -> List[Dict[str, Any]]:
    """Split ``text`` into plain and highlighted pieces.

    ``marks`` holds (first_word, end_word, missing_text): words [first, end) are
    highlighted; when the range is empty, ``missing_text`` is shown at that point
    as words the other side has and this side lacks.
    """
    cuts: List[tuple] = []  # (start, end, kind, extra)
    for first, end, missing in marks:
        if end > first:
            cuts.append((spans[first][1], spans[end - 1][2], "mark", None))
        else:
            at = spans[first - 1][2] if first > 0 and spans else (spans[0][1] if spans else len(text))
            cuts.append((at, at, "missing", missing))
    cuts.sort(key=lambda c: (c[0], c[1]))
    segments, position = [], 0
    for start, end, kind, extra in cuts:
        start = max(start, position)
        if start > position:
            segments.append({"text": text[position:start]})
        if kind == "mark":
            if end > start:
                segments.append({"text": text[start:end], "mark": True})
            position = max(position, end)
        else:
            segments.append({"missing": extra})
            position = max(position, start)
    if position < len(text):
        segments.append({"text": text[position:]})
    return segments


def ignore_set(entries) -> set:
    """Normalised words from a "words not to check" list (strings, one or more words each)."""
    result = set()
    for entry in entries or []:
        result.update(words(str(entry)))
    return result


def review_differences(script: str, heard: str, *, before: Optional[List[str]] = None,
                       after: Optional[List[str]] = None,
                       accepted: Optional[Dict[str, List[str]]] = None,
                       marked: Optional[Dict[str, Any]] = None,
                       ignored: Optional[set] = None) -> List[Dict[str, Any]]:
    """Each difference with a few words of context on both sides.

    ``before``/``after`` are the words of the neighbouring passages; they are
    shown (separately) when a difference sits at the start or end of a passage.
    """
    expected, actual = words(script), words(heard)
    spans = word_spans(script)
    n = CONTEXT_WORDS
    items = []
    script_marks: List[tuple] = []
    heard_marks: List[tuple] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, expected, actual, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        e, h = expected[i1:i2], actual[j1:j2]
        if "".join(e) == "".join(h) and e:
            continue
        if tag == "replace" and len(e) == len(h) and all(_close(a, b) for a, b in zip(e, h)):
            continue
        if ignored and e and all(word in ignored for word in e):
            continue  # on the "words not to check" list
        script_marks.append((i1, i2, " ".join(h)))
        heard_marks.append((j1, j2, " ".join(e)))
        script_before = expected[max(0, i1 - n):i1]
        script_after = expected[i2:i2 + n]
        items.append({
            "kind": tag,
            "expected": " ".join(e),
            "heard": " ".join(h),
            "reason": difference_reason(e, h, len(expected), accepted),
            "script_before": " ".join(script_before),
            "script_after": " ".join(script_after),
            "previous_passage": " ".join((before or [])[-(n - len(script_before)):]) if len(script_before) < n and before else "",
            "next_passage": " ".join((after or [])[:n - len(script_after)]) if len(script_after) < n and after else "",
            "heard_before": " ".join(actual[max(0, j1 - n):j1]),
            "heard_after": " ".join(actual[j2:j2 + n]),
            # Where the script words sit in the passage text, for a rewrite.
            "script_start": spans[i1][1] if i2 > i1 else None,
            "script_end": spans[i2 - 1][2] if i2 > i1 else None,
            "script_original": str(script)[spans[i1][1]:spans[i2 - 1][2]] if i2 > i1 else None,
        })
    if marked is not None:
        marked["script"] = marked_segments(str(script or ""), word_spans(script), script_marks)
        marked["heard"] = marked_segments(str(heard or ""), word_spans(heard), heard_marks)
    return items


def verdict(differences: List[Dict[str, Any]], passage_words: int, status: str = "mismatch") -> str:
    """likely (listen first, ticked for redo), maybe (listen) or fine (probably the recognizer)."""
    if status == "error":
        return LIKELY
    real = [d for d in differences if not d.get("reason")]
    if not real:
        return FINE
    if passage_words <= 4:
        return LIKELY
    for d in real:
        if (d["kind"] == "insert" and len(d["heard"].split()) >= 2) or \
                (d["kind"] == "delete" and len(d["expected"].split()) >= 2):
            return LIKELY
    return MAYBE


def review_items(job_dir: Path, chunks: List[Dict[str, Any]],
                 chapter_titles: Optional[Dict[str, str]] = None,
                 ignored: Optional[set] = None) -> List[Dict[str, Any]]:
    """Flagged passages of a job, sorted for listening, with the person's decisions."""
    results = load_results(job_dir)
    accepted = results.get("accepted_spellings") or {}
    decisions = results.get("decisions") or {}
    ordered = sorted((c for c in chunks if isinstance(c, dict)), key=chunk_order_key)
    spoken = [words(c.get("text") or "") for c in ordered]

    def neighbour(index: int, step: int) -> Optional[Dict[str, Any]]:
        i = index + step
        while 0 <= i < len(ordered):
            if spoken[i]:
                other = ordered[i]
                rel_other = str(other.get("relative_file") or "").replace("\\", "/")
                return {"speaker": other.get("speaker") or "", "text": other.get("text") or "",
                        "chapter": (chapter_titles or {}).get(rel_other, "")}
            i += step
        return None
    items = []
    for index, chunk in enumerate(ordered):
        entry = current_result(results, chunk, job_dir)
        if not entry or entry.get("status") not in ("mismatch", "error"):
            continue
        previous_passage, next_passage = neighbour(index, -1), neighbour(index, 1)
        before = words(previous_passage["text"]) if previous_passage else []
        after = words(next_passage["text"]) if next_passage else []
        marked: Dict[str, Any] = {}
        differences = review_differences(chunk.get("text") or "", entry.get("heard") or "",
                                         before=before, after=after, accepted=accepted, marked=marked,
                                         ignored=ignored)
        if entry.get("status") == "mismatch" and not differences:
            continue
        chunk_id = str(chunk.get("id"))
        decision = decisions.get(chunk_id) or {}
        choice = (results.get("selection") or {}).get(chunk_id) or {}
        if choice.get("fingerprint") != entry.get("fingerprint"):
            choice = {}  # a new take resets the choice
        rel = str(chunk.get("relative_file") or "")
        items.append({
            "chunk_id": chunk_id,
            "speaker": chunk.get("speaker") or "",
            "chapter": (chapter_titles or {}).get(rel.replace("\\", "/"), ""),
            "text": chunk.get("text") or "",
            "heard": entry.get("heard") or "",
            "status": entry.get("status"),
            "error": entry.get("error"),
            "differences": differences,
            "verdict": verdict(differences, len(spoken[index]), entry.get("status") or "mismatch"),
            "decision": decision.get("decision") if decision.get("fingerprint") == entry.get("fingerprint") else None,
            "relative_file": rel,
            "redo_choice": choice.get("redo"),
            "previous_heard": (entry.get("previous") or {}).get("heard"),
            "rewrites": choice.get("rewrites") or [],
            "script_marked": marked.get("script") or [{"text": chunk.get("text") or ""}],
            "heard_marked": marked.get("heard") or [{"text": entry.get("heard") or ""}],
            "previous": previous_passage,
            "next": next_passage,
        })
    rank = {LIKELY: 0, MAYBE: 1, FINE: 2}
    items.sort(key=lambda item: rank[item["verdict"]])  # stable: book order within a group
    return items


def _update_results(job_dir: Path, change: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    with _results_lock:
        results = load_results(job_dir)
        change(results)
        _save(job_dir, results)
        return results


_results_lock = threading.Lock()


def set_decision(job_dir: Path, chunk: Dict[str, Any], decision: Optional[str]) -> None:
    """Remember that a person listened and judged a passage ("fine"), or clear it."""
    path = Path(job_dir) / str(chunk.get("relative_file") or "").replace("\\", "/")
    fingerprint = _fingerprint(path)

    def change(results):
        decisions = results.setdefault("decisions", {})
        if decision:
            decisions[str(chunk.get("id"))] = {"decision": decision, "fingerprint": fingerprint}
        else:
            decisions.pop(str(chunk.get("id")), None)
    _update_results(job_dir, change)


def set_selection(job_dir: Path, chunk: Dict[str, Any], redo: Optional[bool],
                  rewrites: Optional[List[Dict[str, Any]]] = None) -> None:
    """Remember whether a person ticked a passage for redo, and any "say it as" words."""
    path = Path(job_dir) / str(chunk.get("relative_file") or "").replace("\\", "/")
    fingerprint = _fingerprint(path)

    def change(results):
        selection = results.setdefault("selection", {})
        if redo is None and not rewrites:
            selection.pop(str(chunk.get("id")), None)
        else:
            selection[str(chunk.get("id"))] = {"redo": redo, "rewrites": list(rewrites or []),
                                               "fingerprint": fingerprint}
    _update_results(job_dir, change)


def set_accepted_spelling(job_dir: Path, expected: str, heard: str, accept: bool = True) -> Dict[str, List[str]]:
    """Treat ``heard`` as a correct reading of ``expected`` everywhere in this book."""
    expected, heard = " ".join(words(expected)), " ".join(words(heard))

    def change(results):
        spellings = results.setdefault("accepted_spellings", {})
        values = [v for v in spellings.get(expected, []) if v != heard]
        if accept:
            values.append(heard)
        if values:
            spellings[expected] = values
        else:
            spellings.pop(expected, None)
    return _update_results(job_dir, change).get("accepted_spellings", {})
