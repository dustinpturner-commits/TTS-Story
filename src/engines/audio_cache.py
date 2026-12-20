"""Content-addressed cache of provider audio for cloud TTS engines.

A cloud request is paid for, and on small quotas it also uses up part of a
daily allowance. When the same text is rendered again with the same model,
voice and direction (re-running a chapter, re-tagging one passage, resuming a
job whose chunk files were lost), the cached take is reused instead of sending
another request.

Audio is cached before speed/pitch effects, so changing those still reuses it.
Review "Regenerate" always asks the provider for a fresh take and replaces the
cached copy with it.

The cache is a folder of WAV files named by a SHA-256 of the request inputs,
capped in size; the least recently used files are removed first.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CACHE_FORMAT_VERSION = 1


def cache_key(**fields: Any) -> str:
    """Return a stable key for the given request inputs."""
    payload = json.dumps({"v": CACHE_FORMAT_VERSION, **fields}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AudioChunkCache:
    """Thread-safe, size-capped WAV store keyed by request hash."""

    def __init__(self, root: Path, max_bytes: int):
        self.root = Path(root)
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._total: Optional[int] = None

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.wav"

    def get(self, key: str) -> Optional[bytes]:
        path = self._path(key)
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            return None
        try:
            os.utime(path)  # Mark as recently used for eviction.
        except OSError:
            pass
        return data

    def put(self, key: str, wav: bytes) -> None:
        if self.max_bytes <= 0 or not wav or len(wav) > self.max_bytes:
            return
        path = self._path(key)
        with self._lock:
            self._current_total()  # Measure before this write is on disk.
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            previous = path.stat().st_size if path.exists() else 0
            temp = path.with_suffix(f".{threading.get_ident()}.tmp")
            temp.write_bytes(wav)
            os.replace(temp, path)
        except OSError as exc:  # Never fail synthesis over the cache.
            logger.warning("Could not write audio cache entry %s: %s", path, exc)
            return
        with self._lock:
            total = self._current_total() - previous + len(wav)
            self._total = total
            if total > self.max_bytes:
                self._evict(target=int(self.max_bytes * 0.9))

    def _current_total(self) -> int:
        if self._total is None:
            self._total = sum(f.stat().st_size for f in self._files())
        return self._total

    def _files(self):
        if not self.root.exists():
            return []
        return [p for p in self.root.glob("*/*.wav") if p.is_file()]

    def _evict(self, target: int) -> None:
        entries = []
        for path in self._files():
            try:
                stat = path.stat()
            except OSError:
                continue
            entries.append((stat.st_mtime, stat.st_size, path))
        entries.sort()
        total = sum(size for _, size, _ in entries)
        for _, size, path in entries:
            if total <= target:
                break
            try:
                path.unlink()
                total -= size
            except OSError:
                continue
        self._total = total


_registry_lock = threading.Lock()
_caches: Dict[str, AudioChunkCache] = {}


def get_cache(root: Path, max_bytes: int) -> AudioChunkCache:
    """Return the process-wide cache for ``root`` (size cap follows the latest setting)."""
    key = str(Path(root).resolve())
    with _registry_lock:
        cache = _caches.get(key)
        if cache is None:
            cache = _caches[key] = AudioChunkCache(Path(root), max_bytes)
        else:
            cache.max_bytes = max(0, int(max_bytes))
        return cache


def reset_registry_for_tests() -> None:
    with _registry_lock:
        _caches.clear()
