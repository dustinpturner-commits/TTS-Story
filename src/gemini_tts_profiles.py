"""One-click Gemini TTS settings for small Google allowances.

Google sets Gemini TTS limits per project, model and usage tier, and changes
them from time to time; AI Studio -> Rate limit shows a project's current
numbers. The presets below hold the limits observed for the 3.8 TTS models in
December 2026. "Learn limits from Google" (part of every preset) lowers them
automatically if Google reports a smaller quota in a 429 response.

Every preset turns on the measures that cut requests, tokens and waiting:
passage merging, moderate request size (long single requests have been
reported to drift in voice), shared request pacing, pausing on a spent daily
quota, reuse of earlier takes, and larger LLM tagging chunks so the tagging
prompt is resent less often. It also turns on natural pauses and loudness
leveling when passages are joined.
"""
from __future__ import annotations

from typing import Any, Dict

# Limits per model (requests per minute / per day) by tier.
TIER_LIMITS: Dict[str, Dict[str, int]] = {
    "free": {"rpm": 3, "rpd": 10},
    "tier1": {"rpm": 10, "rpd": 100},
    "tier2": {"rpm": 1000, "rpd": 10000},
}

TIER_LABELS = {
    "free": "Free tier",
    "tier1": "Tier 1 (paid)",
    "tier2": "Tier 2 or higher",
}

# About 350 tokens of text: large enough to need few requests, small enough to
# stay clear of the voice changes reported on long single requests.
REQUEST_CHARACTERS = 1400
# Words of story per LLM tagging call. The tagging prompt is sent with every
# call, so larger chunks resend it less often.
TAGGING_WORDS = 1500
AUDIO_CACHE_MB = 2048


def _pace(limit: int) -> int:
    """Stay one request under the published per-minute limit when it is small."""
    return limit - 1 if 5 <= limit <= 100 else limit


def optimized_settings(tier: str) -> Dict[str, Any]:
    """Return the settings applied by the one-click optimizer for ``tier``."""
    if tier not in TIER_LIMITS:
        raise ValueError(f"Unknown Gemini usage tier: {tier}")
    limits = TIER_LIMITS[tier]
    small = tier in {"free", "tier1"}
    return {
        "gemini_tts_merge_passages": True,
        "gemini_tts_chunk_size": REQUEST_CHARACTERS,
        "gemini_tts_rpm_limit": _pace(limits["rpm"]) if small else 0,
        "gemini_tts_rpd_limit": limits["rpd"] if small else 0,
        "gemini_tts_auto_limits": True,
        "gemini_tts_max_parallel": 1 if tier == "free" else (2 if tier == "tier1" else 4),
        "gemini_tts_audio_cache_mb": AUDIO_CACHE_MB,
        "llm_gemini_chunk_size": TAGGING_WORDS,
        # Gemini returns passages with almost no silence and uneven loudness.
        "natural_pauses": True,
        "chunk_leveling": True,
    }


def optimization_notes(tier: str) -> list[str]:
    limits = TIER_LIMITS[tier]
    notes = [
        f"Limits set to Google's published {TIER_LABELS[tier]} numbers for 3.8 TTS "
        f"({limits['rpm']} requests per minute, {limits['rpd']} per day per model) as of December 2026. "
        "Check AI Studio -> Rate limit if your project shows different numbers.",
        "Jobs pause when the daily quota is used up and resume after midnight Pacific time.",
    ]
    if tier == "free":
        notes.append("On the free tier Google may use submitted text and audio to improve its products, "
                     "and people may review it. Don't send private material.")
    return notes
