"""Gemini 3.8 hosted speech: preset identity and separate delivery metadata."""
import base64
from dataclasses import replace
import logging
import re
import requests

from .base import EngineCapabilities
from .openai_tts_engine import OpenAITTSEngine
from .cloud_audio import apply_wav_effects
from ..audio_effects import VoiceFXSettings
from .gemini_quota import (GeminiQuotaExhausted, classify_rate_limit, effective_limit, get_budget,
                           reported_quota_limit)
from .audio_cache import cache_key, get_cache

logger = logging.getLogger(__name__)
GEMINI_TTS_MODELS = {
    "gemini_tts": "gemini-3.8-flash-tts",
    "gemini_tts_lite": "gemini-3.8-flash-lite-tts",
}
GEMINI_TTS_VOICES = (
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede",
    "Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
    "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
)


class GeminiTTSError(RuntimeError):
    pass


class GeminiTemporaryError(GeminiTTSError):
    """A failure likely to clear by itself (overload, rate limit, network).

    Raised only in quota-aware mode, after the engine's own retries; the job
    layer pauses and retries later instead of failing the job.
    """


def is_gemini_voice(value):
    return value in GEMINI_TTS_VOICES or bool(re.fullmatch(r'voice_[A-Za-z0-9_-]+', str(value or '')))


class GeminiVoiceLibrary:
    """Hosted identities only. Never retries a billable create after a timeout."""
    def __init__(self, api_key, request_func=requests.request):
        if not str(api_key or '').strip():
            raise GeminiTTSError('Save the dedicated Gemini TTS API key in Settings first.')
        self.key = api_key
        self.request = request_func

    def call(self, method, path='', **kwargs):
        try:
            response = self.request(method, 'https://generativelanguage.googleapis.com/v1beta/voices' + path,
                                    headers={'x-goog-api-key': self.key}, timeout=(10, 240 if method == 'POST' else 30),
                                    allow_redirects=False, **kwargs)
        except requests.RequestException:
            if method == 'DELETE':
                raise GeminiTTSError('Google voice deletion could not be confirmed. Refresh the voice list before retrying.') from None
            raise GeminiTTSError('Google voice request timed out or disconnected. Refresh the voice list before trying again; the voice may already have been created.') from None
        if method == 'DELETE' and (response.status_code == 404 or 200 <= response.status_code < 300):
            return {}  # Delete may return an empty body; missing means already removed.
        if not 200 <= response.status_code < 300:
            detail = ''
            try:
                error = response.json().get('error', {})
                if isinstance(error, dict) and isinstance(error.get('message'), str):
                    detail = ' '.join(error['message'].replace(self.key, '[redacted]').split())[:500]
            except (ValueError, AttributeError, TypeError):
                pass
            raise GeminiTTSError(f'Google voice request failed (HTTP {response.status_code}). ' +
                                 (detail or 'Check key permissions, quota, and the 200-voice project limit.'))
        return response.json()

    def list(self):
        voices, token, seen = [], '', set()
        while True:
            params = {'type': 'prompted'}
            if token:
                params['pageToken'] = token
            data = self.call('GET', params=params)
            voices.extend(data.get('voices') or [])
            token = data.get('nextPageToken') or data.get('next_page_token') or ''
            if not token or token in seen:
                return voices
            seen.add(token)

    def create(self, name, description, engine_name='gemini_tts'):
        name, description = str(name or '').strip(), str(description or '').strip()
        if not name or not description:
            raise ValueError('A voice name and voice description are required.')
        if engine_name not in GEMINI_TTS_MODELS:
            raise ValueError('Select a supported Gemini TTS model.')
        return self.call('POST', json={'store': True, 'voice': {
            'model': GEMINI_TTS_MODELS[engine_name], 'type': 'prompted',
            'display_name': name, 'prompted': {'input': description}}})

    def get(self, voice_id):
        if not re.fullmatch(r'voice_[A-Za-z0-9_-]+', str(voice_id or '')):
            raise ValueError('Invalid Google voice ID.')
        return self.call('GET', '/' + voice_id)

    def delete(self, voice_id):
        if not re.fullmatch(r'voice_[A-Za-z0-9_-]+', str(voice_id or '')):
            raise ValueError('Invalid Google designed voice ID.')
        return self.call('DELETE', '/' + voice_id)


class GeminiTTSEngine(OpenAITTSEngine):
    name = "gemini_tts"
    capabilities = EngineCapabilities(False, True, None)

    # Google server errors that are usually temporary (overloaded, timeout).
    RETRYABLE_STATUS = frozenset({408, 500, 502, 503, 504})
    # In quota-aware mode a per-minute 429 is waited out this many times
    # before the chunk fails; waiting costs nothing.
    QUOTA_AWARE_RATE_RETRIES = 8

    def __init__(self, api_key="", *, engine_name="gemini_tts", rpm_limit=0, rpd_limit=0,
                 quota_state_path=None, audio_cache_dir=None, audio_cache_max_mb=0,
                 auto_limits=False, **kwargs):
        if not str(api_key or "").strip():
            raise GeminiTTSError("Configure an API key in Settings → Gemini TTS.")
        kwargs.setdefault('default_voice', 'Kore')
        super().__init__(api_key, model_id=GEMINI_TTS_MODELS[engine_name], **kwargs)
        self.name = engine_name
        # 0 disables a limit. The budget is shared process-wide per key and
        # model, so parallel workers and concurrent jobs stay under it together.
        self.rpm_limit = max(0, int(rpm_limit or 0))
        self.rpd_limit = max(0, int(rpd_limit or 0))
        self.budget = get_budget(self.api_key, self.model_id, quota_state_path)
        # Learn limits from Google's 429 responses and never exceed them.
        self.auto_limits = bool(auto_limits)
        # Quota-aware mode (any limit or limit learning on): shared budget,
        # pause on a spent daily quota, server-error retries and patient
        # per-minute retries. Off, requests behave exactly as before.
        self.quota_aware = bool(self.rpm_limit or self.rpd_limit or self.auto_limits)
        max_mb = max(0, int(audio_cache_max_mb or 0))
        self.audio_cache = get_cache(audio_cache_dir, max_mb * 1024 * 1024) if audio_cache_dir and max_mb else None

    @property
    def headers(self):
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _work_items(self, segments, voice_config):
        items = super()._work_items(segments, voice_config)
        for item in items:
            segment = segments[item["segment_index"]]
            direction = segment.get("delivery_instruction", segment.get("emotion"))
            extra = dict(item["assignment"].extra)
            if direction is not None:
                extra["delivery_instruction"] = direction
            # Per-item holders: token usage reported back through chunk
            # callbacks, and "fresh take" for review regeneration.
            item["usage"] = {}
            extra["_usage_sink"] = item["usage"]
            if segment.get("fresh_take"):
                extra["_fresh_take"] = True
            item["assignment"] = replace(item["assignment"], extra=extra)
        return items

    def _synthesize(self, text, assignment, *, fallback_speed):
        text = str(text or "").strip()
        if not text or "[direction]" in text.lower() or "[/direction]" in text.lower():
            raise GeminiTTSError("Empty text or unparsed direction tags reached Gemini TTS.")
        voice = assignment.voice or self.default_voice
        if not is_gemini_voice(voice):
            raise GeminiTTSError("Select a Google preset or designed voice. Local voice samples are not supported by Gemini TTS.")
        extra = assignment.extra or {}
        # Never prepend the permanent speaker profile: Google anchors identity
        # to the selected preset. An explicit empty direction clears the default.
        style = str(extra.get("delivery_instruction", extra.get("instructions", self.instructions)) or "").strip()
        part = {"text": text}
        if style:
            part["speech_metadata"] = {"style": style}
        payload = {"contents": [{"role": "user", "parts": [part]}],
                   "generationConfig": {"responseModalities": ["AUDIO"],
                                        "speechConfig": {"voiceConfig": {"voice": voice}}}}
        sink = extra.get("_usage_sink")
        sink = sink if isinstance(sink, dict) else {}
        key = cache_key(engine="gemini_tts", model=self.model_id, voice=voice, style=style, text=text)
        wav = None
        if self.audio_cache is not None and not extra.get("_fresh_take"):
            wav = self.audio_cache.get(key)
            if wav is not None:
                sink.update(cache_hit=True, requests=0)
        if wav is None:
            wav = self._request_audio(payload, voice, sink)
            if self.audio_cache is not None:
                self.audio_cache.put(key, wav)
        original = VoiceFXSettings.from_payload(assignment.fx_payload)
        speed = self._clamp(assignment.speed_override if assignment.speed_override is not None else fallback_speed, .25, 4, 1)
        fx = VoiceFXSettings(pitch_semitones=original.pitch_semitones if original else 0,
                             tone=original.tone if original else "neutral", speed=speed)
        return apply_wav_effects(wav, None if fx.is_identity() else fx)

    def _limits(self):
        """Configured limits, tightened by any limits Google has reported."""
        if not self.auto_limits:
            return self.rpm_limit, self.rpd_limit
        learned = self.budget.learned_limits()
        return (effective_limit(self.rpm_limit, learned["rpm"]),
                effective_limit(self.rpd_limit, learned["rpd"]))

    def _request_audio(self, payload, voice, sink):
        """Send one request (with retries) and return mono PCM WAV before effects."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent"
        sink["requests"] = 0
        rate_retries = max(self.max_retries, self.QUOTA_AWARE_RATE_RETRIES) if self.quota_aware else self.max_retries
        attempt = 0
        while True:
            if self.quota_aware:
                # Raises GeminiQuotaExhausted, without sending, once the day's
                # budget is spent; the job layer pauses until the reset.
                rpm_limit, rpd_limit = self._limits()
                self.budget.acquire(rpm_limit, rpd_limit)
            sink["requests"] += 1
            try:
                response = self._request("POST", url, headers=self.headers, json=payload, timeout=(10, self.timeout), allow_redirects=False)
            except requests.RequestException as exc:
                error = GeminiTemporaryError if self.quota_aware else GeminiTTSError
                raise error("Gemini TTS connection failed. The request may have been billed; automatic retry was stopped.") from exc
            status = response.status_code
            if status == 429:
                if self.quota_aware:
                    self.budget.refund()  # A refused request was not served.
                    daily, suggested = classify_rate_limit(response)
                    if self.auto_limits:
                        self.budget.learn_limit("rpd" if daily else "rpm", reported_quota_limit(response))
                    if daily:
                        raise self.budget.mark_daily_exhausted(self._limits()[1])
                else:
                    try:
                        suggested = float(response.headers.get("Retry-After"))
                    except (TypeError, ValueError):
                        suggested = None
                if attempt < rate_retries:
                    delay = suggested if suggested is not None else 2 ** attempt
                    self._sleep(max(0, min(delay, 60)))
                    attempt += 1
                    continue
            elif self.quota_aware and status in self.RETRYABLE_STATUS and attempt < self.max_retries:
                self._sleep(min(2 ** (attempt + 1), 60))
                attempt += 1
                continue
            if not 200 <= status < 300:
                try:
                    detail = str(response.json().get("error", {}).get("message", ""))
                except (ValueError, AttributeError):
                    detail = ""
                temporary = self.quota_aware and (status == 429 or status in self.RETRYABLE_STATUS)
                error = GeminiTemporaryError if temporary else GeminiTTSError
                raise error(f"Gemini TTS HTTP {status}: {detail.replace(self.api_key, '[redacted]')[:300]}")
            break
        try:
            data = response.json()
            candidate = (data.get("candidates") or [{}])[0]
            if candidate.get("finishReason") not in (None, "STOP"):
                raise GeminiTTSError(f"Gemini TTS did not finish successfully: {candidate.get('finishReason')}")
            audio_parts = [p["inlineData"] for p in candidate.get("content", {}).get("parts", []) if "inlineData" in p]
            if len(audio_parts) != 1:
                raise GeminiTTSError("Gemini TTS returned no usable single audio result (possibly blocked).")
            audio = audio_parts[0]
            raw = base64.b64decode(audio["data"], validate=True)
            if audio.get("mimeType", "").split(';')[0] not in ("audio/wav", "audio/x-wav") or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
                raise GeminiTTSError("Gemini TTS returned an unexpected audio format; expected WAV.")
            wav = self._audio_converter(raw, input_format="wav", sample_rate=None, channels=1)
        except (KeyError, ValueError, TypeError) as exc:
            raise GeminiTTSError("Gemini TTS returned invalid audio data.") from exc
        usage = data.get("usageMetadata") or {}
        logger.info("Gemini TTS completed model=%s voice=%s usage=%s", self.model_id, voice, usage)
        if isinstance(usage, dict):
            for field, name in (("promptTokenCount", "input_tokens"), ("candidatesTokenCount", "output_tokens"),
                                ("thoughtsTokenCount", "thinking_tokens")):
                value = usage.get(field)
                if isinstance(value, (int, float)):
                    sink[name] = int(value)
        return wav
