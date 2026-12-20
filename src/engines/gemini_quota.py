"""Client-side request budgeting for the Gemini TTS API.

Google enforces requests-per-minute (RPM) and requests-per-day (RPD) limits per
project and model. Tier 1 projects currently get very small TTS allowances, so
blindly retrying a 429 burns time and, overnight, can loop for hours against a
quota that will not reset until the next Pacific-time day.

This module keeps one shared budget per (API key, model) for the whole process,
so parallel workers and concurrent jobs draw from the same allowance:

* ``rpm_limit`` paces requests inside a rolling 60-second window (0 = off).
* ``rpd_limit`` stops sending once the day's allowance is spent (0 = off).
* A daily-quota 429 from Google marks the budget exhausted until the reset,
  whether or not local limits are configured, so later requests and other jobs
  pause instead of hitting the API again.

Daily counts are written to a small JSON file so a restart does not forget them.
Only a hash of the API key is stored.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Tuple

from ..json_storage import write_json_atomic

logger = logging.getLogger(__name__)

RPM_WINDOW_SECONDS = 60.0
# Extra wait after the computed daily reset, so a slightly early resume does
# not land on a quota that has not rolled over yet.
RESET_MARGIN = timedelta(minutes=2)

try:  # pragma: no cover - exercised implicitly where tzdata exists
    from zoneinfo import ZoneInfo

    _PACIFIC = ZoneInfo("America/Los_Angeles")
except Exception:  # pragma: no cover - Windows without tzdata
    # Fixed UTC-8 is midnight PST; during daylight time it resumes one hour
    # late, which is the safe direction.
    _PACIFIC = timezone(timedelta(hours=-8))


class GeminiQuotaExhausted(RuntimeError):
    """The day's Gemini request allowance is spent; retry after ``resume_at``."""

    def __init__(self, message: str, resume_at: datetime):
        super().__init__(message)
        self.resume_at = resume_at


def next_daily_reset(now: Optional[datetime] = None) -> datetime:
    """Return the next midnight in Pacific time (as an aware UTC datetime)."""
    current = (now or datetime.now(timezone.utc)).astimezone(_PACIFIC)
    tomorrow = (current + timedelta(days=1)).date()
    midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=_PACIFIC)
    return midnight.astimezone(timezone.utc)


def quota_day(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(_PACIFIC).date().isoformat()


_DURATION = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)s\s*$")


def _error_payload(response: Any) -> Dict[str, Any]:
    try:
        data = response.json()
    except Exception:
        return {}
    error = data.get("error") if isinstance(data, dict) else None
    return error if isinstance(error, dict) else {}


def classify_rate_limit(response: Any) -> Tuple[bool, Optional[float]]:
    """Inspect a 429 and return ``(is_daily_quota, retry_delay_seconds)``.

    See :func:`reported_quota_limit` for the limit Google names, if any.

    Google reports the exhausted quota in ``google.rpc.QuotaFailure`` details
    (``quotaId`` / ``quotaMetric``) and a suggested wait in ``RetryInfo``.
    The message text is checked too, because the exact detail format is not
    documented for every model.
    """
    error = _error_payload(response)
    daily = False
    delay: Optional[float] = None
    texts = [str(error.get("message") or "")]
    for detail in error.get("details") or []:
        if not isinstance(detail, dict):
            continue
        kind = str(detail.get("@type") or "")
        if kind.endswith("RetryInfo"):
            match = _DURATION.match(str(detail.get("retryDelay") or ""))
            if match:
                delay = float(match.group(1))
        for violation in detail.get("violations") or []:
            if isinstance(violation, dict):
                texts.append(str(violation.get("quotaId") or ""))
                texts.append(str(violation.get("quotaMetric") or ""))
    joined = " ".join(texts)
    if re.search(r"per\s*day|perday|per_day", joined, re.IGNORECASE):
        daily = True
    if delay is None:
        header = str((getattr(response, "headers", {}) or {}).get("Retry-After") or "")
        try:
            delay = float(header) if header else None
        except ValueError:
            delay = None
    return daily, delay


def reported_quota_limit(response: Any) -> Optional[int]:
    """Return the request limit Google reports in a 429 (``quotaValue``), if any."""
    error = _error_payload(response)
    values = []
    for detail in error.get("details") or []:
        if not isinstance(detail, dict):
            continue
        for violation in detail.get("violations") or []:
            if isinstance(violation, dict):
                try:
                    value = int(str(violation.get("quotaValue") or "").strip())
                except ValueError:
                    continue
                if value > 0:
                    values.append(value)
    return min(values) if values else None


def effective_limit(configured: int, learned: Optional[int]) -> int:
    """The stricter of a configured limit (0 = none) and one learned from Google."""
    options = [value for value in (int(configured or 0), int(learned or 0)) if value > 0]
    return min(options) if options else 0


def _key_id(api_key: str, model: str) -> str:
    digest = hashlib.sha256(str(api_key or "").encode("utf-8")).hexdigest()[:16]
    return f"{digest}:{model}"


class GeminiRequestBudget:
    """Shared RPM/RPD budget for one API key and model."""

    def __init__(
        self,
        budget_id: str,
        *,
        state: "GeminiBudgetStore",
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.budget_id = budget_id
        self._store = state
        self._clock = clock
        self._now = now
        self._sleep = sleep
        # Share the store's lock: records are mutated and serialized together.
        self._lock = state._lock
        self._sent: Deque[float] = deque()

    def acquire(self, rpm_limit: int, rpd_limit: int) -> None:
        """Wait for a free RPM slot and reserve one request from today's budget.

        Raises GeminiQuotaExhausted without sending when the day is spent.
        """
        while True:
            with self._lock:
                now = self._now()
                record = self._store.record(self.budget_id, now)
                # Only Google's own "daily quota used up" is remembered until
                # the reset. The local cap is re-checked against the current
                # limit, so raising the limit takes effect immediately.
                exhausted_until = record.get("exhausted_until")
                if exhausted_until:
                    until = datetime.fromisoformat(exhausted_until)
                    if until > now:
                        raise GeminiQuotaExhausted(self._daily_message(rpd_limit, from_google=True), until)
                    record["exhausted_until"] = None
                if rpd_limit > 0 and record["count"] >= rpd_limit:
                    raise GeminiQuotaExhausted(self._daily_message(rpd_limit), next_daily_reset(now) + RESET_MARGIN)
                wait = 0.0
                if rpm_limit > 0:
                    tick = self._clock()
                    while self._sent and tick - self._sent[0] >= RPM_WINDOW_SECONDS:
                        self._sent.popleft()
                    if len(self._sent) >= rpm_limit:
                        wait = RPM_WINDOW_SECONDS - (tick - self._sent[0]) + 0.25
                if wait <= 0:
                    self._sent.append(self._clock())
                    record["count"] += 1
                    self._store.save()
                    return
            self._sleep(min(max(wait, 0.25), RPM_WINDOW_SECONDS))

    def refund(self) -> None:
        """Return a request Google refused with a 429 (it was not served)."""
        with self._lock:
            record = self._store.record(self.budget_id, self._now())
            record["count"] = max(0, record["count"] - 1)
            self._store.save()

    def mark_daily_exhausted(self, rpd_limit: int = 0) -> GeminiQuotaExhausted:
        """Record a daily-quota 429 from Google and return the exception to raise."""
        with self._lock:
            now = self._now()
            record = self._store.record(self.budget_id, now)
            until = next_daily_reset(now) + RESET_MARGIN
            record["exhausted_until"] = until.isoformat()
            self._store.save()
        return GeminiQuotaExhausted(self._daily_message(rpd_limit, from_google=True), until)

    def learn_limit(self, kind: str, value: Optional[int]) -> None:
        """Remember a per-minute or per-day limit Google reported for this budget."""
        if kind not in {"rpm", "rpd"} or not value or value <= 0:
            return
        with self._lock:
            record = self._store.record(self.budget_id, self._now())
            if record.get(f"learned_{kind}") != int(value):
                record[f"learned_{kind}"] = int(value)
                self._store.save()

    def learned_limits(self) -> Dict[str, Optional[int]]:
        with self._lock:
            record = self._store.record(self.budget_id, self._now())
            return {"rpm": record.get("learned_rpm"), "rpd": record.get("learned_rpd")}

    def usage(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._store.record(self.budget_id, self._now()))

    @staticmethod
    def _daily_message(rpd_limit: int, from_google: bool = False) -> str:
        if from_google:
            text = "Google reported that the daily Gemini TTS request quota is used up."
        else:
            text = f"The configured limit of {rpd_limit} Gemini TTS requests per day was reached."
        return text + " The job will resume automatically after the quota resets (midnight Pacific time)."


class GeminiBudgetStore:
    """Persists per-day request counts; one file shared by every budget."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self._records: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable Gemini quota file %s: %s", self.path, exc)
            return
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, dict) and isinstance(value.get("count"), int):
                    record = {
                        "day": str(value.get("day") or ""),
                        "count": max(0, int(value["count"])),
                        "exhausted_until": value.get("exhausted_until") or None,
                    }
                    for learned in ("learned_rpm", "learned_rpd"):
                        if isinstance(value.get(learned), int) and value[learned] > 0:
                            record[learned] = value[learned]
                    self._records[str(key)] = record

    def record(self, budget_id: str, now: datetime) -> Dict[str, Any]:
        with self._lock:
            today = quota_day(now)
            record = self._records.setdefault(budget_id, {"day": today, "count": 0, "exhausted_until": None})
            if record["day"] != today:
                # Learned limits are relearned daily so a tier upgrade is noticed.
                record.update(day=today, count=0)
                record.pop("learned_rpm", None)
                record.pop("learned_rpd", None)
            return record

    def save(self) -> None:
        if not self.path:
            return
        with self._lock:
            try:
                write_json_atomic(self.path, {key: dict(value) for key, value in self._records.items()})
            except OSError as exc:  # Never fail synthesis over bookkeeping.
                logger.warning("Could not save Gemini quota usage to %s: %s", self.path, exc)


_registry_lock = threading.Lock()
_stores: Dict[str, GeminiBudgetStore] = {}
_budgets: Dict[str, GeminiRequestBudget] = {}


def get_budget(api_key: str, model: str, state_path: Optional[Path] = None) -> GeminiRequestBudget:
    """Return the process-wide budget for this key and model."""
    store_key = str(Path(state_path).resolve()) if state_path else ""
    budget_id = _key_id(api_key, model)
    with _registry_lock:
        store = _stores.get(store_key)
        if store is None:
            store = _stores[store_key] = GeminiBudgetStore(Path(state_path) if state_path else None)
        registry_key = store_key + "|" + budget_id
        budget = _budgets.get(registry_key)
        if budget is None:
            budget = _budgets[registry_key] = GeminiRequestBudget(budget_id, state=store)
        return budget


def reset_registry_for_tests() -> None:
    with _registry_lock:
        _stores.clear()
        _budgets.clear()
