"""History of passage regenerations ("redos") for the Queue tab.

Redos run beside the job queue and their live state is kept in memory on the
job, which is replaced when a book is reopened for review and lost on restart.
This module keeps a small file of finished redos so the Queue tab can still
show what happened, for every book.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .json_storage import write_json_atomic

MAX_PASSAGES = 1000
MAX_RUNS = 200
FINISHED = {"completed", "failed", "cancelled"}

_lock = threading.Lock()


def _load(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"passages": [], "runs": []}
    if not isinstance(data, dict):
        return {"passages": [], "runs": []}
    data.setdefault("passages", [])
    data.setdefault("runs", [])
    return data


def load(path: Path) -> Dict[str, Any]:
    with _lock:
        return _load(path)


def record_passage(path: Path, entry: Dict[str, Any]) -> None:
    """Add or update a finished passage (keyed by book, passage and request time)."""
    key = (entry.get("job_id"), entry.get("chunk_id"), entry.get("requested_at"))
    with _lock:
        data = _load(path)
        passages = [p for p in data["passages"]
                    if (p.get("job_id"), p.get("chunk_id"), p.get("requested_at")) != key]
        passages.append(entry)
        data["passages"] = passages[-MAX_PASSAGES:]
        write_json_atomic(Path(path), data)


def mark_still_flagged(path: Path, job_id: str, flags: Dict[str, bool], since: Optional[str]) -> None:
    """After a re-check, note which of a run's passages still differ from the script."""
    with _lock:
        data = _load(path)
        changed = False
        for passage in data["passages"]:
            if passage.get("job_id") != job_id or passage.get("chunk_id") not in flags:
                continue
            if since and str(passage.get("requested_at") or "") < since:
                continue
            passage["still_flagged"] = flags[passage["chunk_id"]]
            changed = True
        if changed:
            write_json_atomic(Path(path), data)


def record_run(path: Path, run: Dict[str, Any]) -> None:
    """Add or update a redo run's summary (keyed by book and start time)."""
    key = (run.get("job_id"), run.get("started_at"))
    with _lock:
        data = _load(path)
        runs = [r for r in data["runs"] if (r.get("job_id"), r.get("started_at")) != key]
        runs.append(run)
        data["runs"] = runs[-MAX_RUNS:]
        write_json_atomic(Path(path), data)


def clear(path: Path, job_id: Optional[str] = None) -> None:
    with _lock:
        data = _load(path)
        if job_id:
            data["passages"] = [p for p in data["passages"] if p.get("job_id") != job_id]
            data["runs"] = [r for r in data["runs"] if r.get("job_id") != job_id]
        else:
            data = {"passages": [], "runs": []}
        write_json_atomic(Path(path), data)


def books(path: Path, live: List[Dict[str, Any]], per_book: int = 100) -> List[Dict[str, Any]]:
    """Live passages (still working) and the saved history, grouped by book, newest first.

    ``live`` holds passages from memory: dicts with job_id, title and the
    passage fields. A live passage replaces the saved one with the same key.
    """
    data = load(path)
    merged: Dict[tuple, Dict[str, Any]] = {}
    for passage in data["passages"]:
        merged[(passage.get("job_id"), passage.get("chunk_id"), passage.get("requested_at"))] = dict(passage)
    for passage in live:
        key = (passage.get("job_id"), passage.get("chunk_id"), passage.get("requested_at"))
        saved = merged.get(key) or {}
        merged[key] = {**saved, **{k: v for k, v in passage.items() if v is not None or k not in saved}}
    grouped: Dict[str, Dict[str, Any]] = {}
    for passage in merged.values():
        book = grouped.setdefault(passage.get("job_id"), {
            "job_id": passage.get("job_id"), "title": passage.get("title") or "", "passages": []})
        if passage.get("title"):
            book["title"] = passage["title"]
        book["passages"].append(passage)
    latest_runs: Dict[str, Dict[str, Any]] = {}
    for run in data["runs"]:
        current = latest_runs.get(run.get("job_id"))
        if not current or str(run.get("started_at") or "") >= str(current.get("started_at") or ""):
            latest_runs[run.get("job_id")] = run
    order = {"running": 0, "queued": 1, "paused": 2}
    result = []
    for job_id, book in grouped.items():
        passages = book["passages"]
        passages.sort(key=lambda p: str(p.get("completed_at") or p.get("requested_at") or ""), reverse=True)
        passages.sort(key=lambda p: order.get(p.get("status"), 9))
        book["passages"] = passages[:per_book]
        book["active"] = sum(1 for p in passages if p.get("status") in order)
        book["latest"] = max((str(p.get("completed_at") or p.get("requested_at") or "") for p in passages), default="")
        book["run"] = latest_runs.get(job_id)
        result.append(book)
    result.sort(key=lambda b: b["latest"], reverse=True)
    result.sort(key=lambda b: 0 if b["active"] else 1)
    return result
