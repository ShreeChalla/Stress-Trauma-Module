"""
Live call sessions: phone audio in, telemetry out.

    Phone browser (/phone)  --PCM16 16 kHz-->  /ws/phone-audio   -+
                                                                  |  CallSession
    Counselor dashboard     <--JSON telemetry-- /ws/live-call   <-+  (per call_id)

* The phone streams raw little-endian 16-bit mono PCM at 16 kHz (the browser resamples).
* Audio is cut into 3 s windows with 0.5 s overlap (AudioBufferManager).
* Each window runs the full multimodal pipeline (openSMILE + faster-whisper +
  text classifier + SVI late fusion) in a worker thread so the event loop - and
  therefore every other websocket - never blocks on model inference.
* If inference falls behind real time, the oldest queued windows are dropped so the
  counselor always sees the most recent state (bounded latency, bounded RAM).
* All audio lives only in RAM and is released when the session ends.
"""
from __future__ import annotations

import asyncio
import collections
import gc
import logging
import re
import threading
import time
from typing import Any, Optional

import numpy as np
from fastapi import WebSocket

import audit_log
import svi_engine
from asr_engine import AudioBufferManager, RealtimeASREngine, cuda_available
from audio_features import extract_features_array
from stress_model_inference import combine_acoustic_score, get_stress_predictor

logger = logging.getLogger("rtsam.live")

SAMPLE_RATE = 16000
WINDOW_SEC = 3.0
OVERLAP_SEC = 0.5
MAX_PENDING_WINDOWS = 2

# ---------------------------------------------------------------------------
# Model singletons (loaded once, in the background, at server start)
# ---------------------------------------------------------------------------
_ASR: Optional[RealtimeASREngine] = None
_MODEL_LOCK = threading.Lock()
_MODELS_READY = threading.Event()
_MODEL_ERROR: Optional[str] = None


def get_asr_engine() -> RealtimeASREngine:
    global _ASR
    with _MODEL_LOCK:
        if _ASR is None:
            _ASR = RealtimeASREngine()
        return _ASR


def warmup_models() -> None:
    """Load Whisper + text classifier and run one dummy inference (blocking)."""
    global _MODEL_ERROR
    try:
        t0 = time.time()
        asr = get_asr_engine()
        clf = svi_engine.get_text_classifier()
        get_stress_predictor()
        dummy = (0.05 * np.sin(2 * np.pi * 180 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)
        extract_features_array(dummy, SAMPLE_RATE)
        asr.transcribe_window(dummy)
        clf.analyze_text("hello")
        logger.info("Models ready in %.1fs (whisper=%s on %s)", time.time() - t0, asr.model_size, asr.device)
    except Exception as e:  # pragma: no cover - defensive
        _MODEL_ERROR = str(e)
        logger.exception("Model warm-up failed")
    finally:
        _MODELS_READY.set()


def model_status() -> dict:
    asr = _ASR
    return {
        "models_ready": _MODELS_READY.is_set() and _MODEL_ERROR is None,
        "model_error": _MODEL_ERROR,
        "whisper_model": asr.model_size if asr else None,
        "whisper_device": asr.device if asr else None,
        "asr_available": bool(asr and asr.model is not None),
        "cuda_available": cuda_available(),
        "stress_model_loaded": bool(_stress_status().get("loaded")),
        "stress_model": _stress_status(),
    }


def _stress_status() -> dict:
    try:
        return get_stress_predictor().status()
    except Exception as e:  # pragma: no cover - defensive
        return {"loaded": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Pipeline: one audio window -> telemetry payload (pure, thread-safe)
# ---------------------------------------------------------------------------
def category_to_band(category: str) -> str:
    return {
        "CRITICAL_RISK": "Critical",
        "HIGH_RISK": "High",
        "MODERATE_RISK": "Moderate",
    }.get(category, "Low")


def _norm_words(text: str) -> list[str]:
    return [w.strip(".,!?;:\"'").lower() for w in text.split()]


def dedupe_overlap(previous: str, current: str, max_words: int = 6) -> str:
    """Drop words at the start of `current` that repeat the end of `previous`.

    Consecutive windows share 0.5 s of audio, so Whisper often transcribes the same
    word(s) twice ("...wanted to ask." + "to ask about legal aid").
    """
    if not previous or not current:
        return current
    prev_w, cur_w = _norm_words(previous), _norm_words(current)
    for n in range(min(max_words, len(prev_w), len(cur_w)), 0, -1):
        if prev_w[-n:] == cur_w[:n]:
            return " ".join(current.split()[n:])
    return current


def analyze_audio_window(
    audio: np.ndarray,
    smoother: svi_engine.EmaSmoother,
    window_id: Any,
    sr: int = SAMPLE_RATE,
    silence_seconds: float = 0.0,
    source: str = "phone",
    include_features: bool = False,
    previous_transcript: str = "",
) -> dict:
    """Runs the full multimodal pipeline on one window and returns the telemetry contract."""
    acoustic = extract_features_array(audio, sr=sr)
    ml = get_stress_predictor().predict(audio, sr=sr, features=acoustic)
    a_t = combine_acoustic_score(acoustic["acoustic_score"], ml)

    transcript = ""
    if not acoustic.get("is_dead_air", False):
        transcript = get_asr_engine().transcribe_window(audio, sr=sr)
        transcript = dedupe_overlap(previous_transcript, transcript)

    # Classify with the previous window as context so phrases split across a window
    # boundary ("I want to kill" | "myself") are still recognised.
    context = f"{previous_transcript} {transcript}".strip() if transcript else ""
    p_suicide, p_panic, flags = svi_engine.get_text_classifier().analyze_text(context)

    b_t = svi_engine.score_behavior(silence_seconds=silence_seconds, is_freeze=silence_seconds >= 6.0)
    raw_svi, delta_crit, category, trigger = svi_engine.compute_svi(
        a_t=a_t,
        t_t=max(p_suicide, p_panic),
        b_t=b_t,
        p_suicide=p_suicide,
        p_panic=p_panic,
        has_explicit_marker=flags.get("critical_marker", False),
    )
    smoothed = smoother.force(raw_svi) if delta_crit > 0 else smoother.update(raw_svi)
    # Category must reflect the smoothed score the counselor actually sees.
    category = svi_engine.get_category(smoothed)
    is_critical = category == "CRITICAL_RISK"
    rights_flag = bool(flags.get("civil_rights_violation") or flags.get("sc_st_violation"))

    if flags.get("primary_trigger") and flags["primary_trigger"] != "Baseline Monitored Call":
        primary = flags["primary_trigger"]
    elif acoustic.get("is_dead_air"):
        primary = "Dead Air / Silence on Line"
    else:
        primary = trigger

    payload = {
        "window_id": window_id,
        "source": source,
        "timestamp": time.time(),
        "svi_metrics": {
            "score": round(smoothed),
            "raw_score": round(raw_svi, 1),
            "category": category,
            "primary_trigger": primary,
        },
        "acoustic_telemetry": {
            "pitch_f0_mean": acoustic["pitch_f0_mean"],
            "jitter": acoustic["jitter"],
            "shimmer_db": acoustic["shimmer_db"],
            "hnr_db": acoustic["hnr_db"],
            "speech_rate_wpm": acoustic.get("speech_rate_wpm", 0.0),
            "acoustic_score": acoustic["acoustic_score"],
            "rms": round(float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0, 4),
        },
        "ml_telemetry": ml,
        "nlp_telemetry": {
            "transcript": transcript,
            "p_suicide": round(p_suicide, 2),
            "p_panic": round(p_panic, 2),
        },
        "engine_flags": {
            "bpab": acoustic.get("bpab_status", "Background Acoustic Monitored"),
            "asd_nse": "Acoustic-Semantic Dissonance High"
            if transcript and abs(a_t - p_panic) > 0.4
            else "Nominal",
            "slp_akg": "Civil Rights Violation Flagged" if rights_flag else "None",
            "nc_acsm": "Stealth Mode Standby" if (is_critical or acoustic.get("is_whispering")) else "Standard Audio Mode",
        },
        "system_actions": {
            "supervisor_barge_in": is_critical,
            "atss_timer_active": is_critical,
            "atss_seconds_remaining": 22 if is_critical else 0,
            "witness_protection_prefilled": rights_flag,
            "police_112_dispatch_ready": is_critical,
        },
    }
    if include_features:
        payload["features"] = acoustic
    return payload


# ---------------------------------------------------------------------------
# Session hub
# ---------------------------------------------------------------------------
class CallSession:
    def __init__(self, call_id: str):
        self.call_id = call_id
        self.smoother = svi_engine.EmaSmoother(initial=10.0)
        self.last: Optional[dict] = None
        # Telemetry history (RAM only) so a counselor opening the call later sees the whole transcript.
        self.history: collections.deque = collections.deque(maxlen=400)
        self.dashboards: set[WebSocket] = set()
        self.phone: Optional[WebSocket] = None
        self.phone_info: dict = {}
        self.channel = "Browser device"
        self.caller = "Browser test device"
        self.consent = "pending"          # pending | granted | withheld
        # Only real call activity (phone call, device stream, consent decision) makes a
        # session show up in the call queue - not a dashboard merely viewing an id.
        self.is_call = False
        self.created_at = time.time()
        self.meta_at = self.created_at  # when the call last changed consent state
        self.ended_at: Optional[float] = None
        self.started_at: Optional[float] = None
        self.window_id = 0
        self.silence_seconds = 0.0
        self.last_transcript = ""
        self.bytes_received = 0
        self.windows_dropped = 0
        self._buffer = AudioBufferManager(SAMPLE_RATE, WINDOW_SEC, OVERLAP_SEC)
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._worker: Optional[asyncio.Task] = None
        self._last_level_push = 0.0
        audit_log.append_entry(call_id, "System", "Call session created")

    # -- status ------------------------------------------------------------
    def set_call_meta(self, channel: Optional[str] = None, caller: Optional[str] = None,
                      consent: Optional[str] = None) -> None:
        self.is_call = True
        if channel is not None:
            self.channel = channel
        if caller is not None:
            self.caller = caller
        if consent is not None:
            if consent != self.consent:
                self.meta_at = time.time()
            self.consent = consent

    def summary(self) -> dict:
        sm = (self.last or {}).get("svi_metrics", {})
        if self.phone is not None:
            state = "live"
        elif self.consent == "withheld":
            state = "unassisted"
        elif self.consent == "pending" and self.ended_at is None:
            # The provider never tells us when a caller hangs up during the consent prompt,
            # so a call still "ringing" long after the prompt timed out was abandoned.
            state = "ringing" if time.time() - self.meta_at < RINGING_TIMEOUT_S else "missed"
        elif self.consent == "granted" and self.ended_at is None:
            # Consent given, audio stream about to start; if it never starts, the caller hung up.
            state = "connecting" if time.time() - self.meta_at < CONNECTING_TIMEOUT_S else "ended"
        else:
            state = "ended"
        return {
            "call_id": self.call_id,
            "channel": self.channel,
            "caller": self.caller,
            "consent": self.consent,
            "state": state,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "svi": sm.get("score"),
            "category": sm.get("category"),
            "primary_trigger": sm.get("primary_trigger"),
            "windows_processed": self.window_id,
        }

    def status(self) -> dict:
        return {
            "type": "session",
            "call_id": self.call_id,
            "phone_connected": self.phone is not None,
            "phone_info": self.phone_info,
            "channel": self.channel,
            "caller": self.caller,
            "consent": self.consent,
            "ended_at": self.ended_at,
            "started_at": self.started_at,
            "windows_processed": self.window_id,
            "windows_dropped": self.windows_dropped,
            "dashboards": len(self.dashboards),
            **model_status(),
        }

    async def broadcast(self, message: dict) -> None:
        dead = []
        for ws in list(self.dashboards):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.dashboards.discard(ws)

    async def broadcast_status(self) -> None:
        await self.broadcast(self.status())

    # -- phone side --------------------------------------------------------
    async def attach_phone(self, ws: WebSocket, info: dict) -> None:
        if self.phone is not None:
            try:
                await self.phone.close(code=4000, reason="Replaced by a newer device connection")
            except Exception:
                pass
        self.phone = ws
        self.phone_info = info
        self.is_call = True
        if info.get("channel"):
            self.channel = info["channel"]
            if info.get("caller"):
                self.caller = info["caller"]
        elif self.channel == "Browser device":
            self.caller = info.get("device", self.caller)
        self.consent = "granted"  # a device only attaches after affirmative consent
        self.ended_at = None
        self.started_at = self.started_at or time.time()
        self._buffer.reset()
        self.silence_seconds = 0.0
        self.last_transcript = ""
        loop = asyncio.get_running_loop()
        if self._worker is None or self._worker.done() or self._worker.get_loop() is not loop:
            # (Re)start the inference worker on the current event loop.
            self._queue = asyncio.Queue()
            self._worker = loop.create_task(self._run_worker())
        audit_log.append_entry(
            self.call_id, "Device",
            f"Live audio connected ({info.get('device', 'unknown device')}, DPDP consent=Granted)",
        )
        await self.broadcast_status()
        await notify_lobby()

    async def detach_phone(self, ws: WebSocket) -> None:
        if self.phone is not ws:
            return
        self.phone = None
        # Analyse the final partial window (the caller's last words) if it is >= 1 s.
        tail = self._buffer.buffer
        if len(tail) >= SAMPLE_RATE and self._worker is not None and not self._worker.done():
            self._queue.put_nowait(tail.copy())
        self._buffer.reset()
        self.ended_at = time.time()
        audit_log.append_entry(self.call_id, "Device", "Live audio disconnected (call ended); audio buffers purged from RAM")
        gc.collect()
        await self.broadcast_status()
        await notify_lobby()

    async def push_pcm16(self, raw: bytes) -> None:
        """16 kHz little-endian int16 mono (browser devices)."""
        if len(raw) < 2:
            return
        if len(raw) % 2:
            raw = raw[:-1]
        self.bytes_received += len(raw)
        await self.push_audio(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)

    async def push_audio(self, chunk: np.ndarray) -> None:
        """16 kHz float32 mono in [-1, 1] from any source (browser, Twilio, Exotel)."""
        if chunk.size == 0:
            return
        self._buffer.append(chunk)

        now = time.time()
        if now - self._last_level_push > 0.25:
            self._last_level_push = now
            level = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
            await self.broadcast({"type": "level", "rms": round(level, 4)})

        while self._buffer.has_window():
            if self._queue.qsize() >= MAX_PENDING_WINDOWS:
                try:
                    self._queue.get_nowait()
                    self.windows_dropped += 1
                except asyncio.QueueEmpty:
                    pass
            self._queue.put_nowait(self._buffer.pop_window())

    async def _run_worker(self) -> None:
        step_sec = WINDOW_SEC - OVERLAP_SEC
        while True:
            audio = await self._queue.get()
            self.window_id += 1
            try:
                payload = await asyncio.to_thread(
                    analyze_audio_window, audio, self.smoother, self.window_id,
                    SAMPLE_RATE, self.silence_seconds, "phone", False, self.last_transcript,
                )
                # Only a window with speech replaces the context; silence clears it.
                self.last_transcript = payload["nlp_telemetry"]["transcript"]
            except Exception as e:
                logger.exception("Pipeline failed on window %s", self.window_id)
                await self.broadcast({"type": "error", "message": f"Pipeline error: {e}"})
                continue
            finally:
                del audio

            ac = payload["acoustic_telemetry"]
            dead = ac["rms"] < 0.004
            self.silence_seconds = self.silence_seconds + step_sec if dead else 0.0

            prev_cat = self.last["svi_metrics"]["category"] if self.last and "svi_metrics" in self.last else None
            cat = payload["svi_metrics"]["category"]
            if cat != prev_cat:
                audit_log.append_entry(
                    self.call_id, "AI",
                    f"Risk band -> {cat} (SVI {payload['svi_metrics']['score']}; {payload['svi_metrics']['primary_trigger']})",
                )
            self.last = payload
            self.history.append(payload)
            await self.broadcast(payload)
            await notify_lobby()
            if self.phone is not None:
                try:
                    await self.phone.send_json({"type": "ack", "window_id": payload["window_id"]})
                except Exception:
                    pass

    # -- dashboard side ----------------------------------------------------
    async def add_dashboard(self, ws: WebSocket) -> None:
        self.dashboards.add(ws)
        await ws.send_json(self.status())
        for payload in list(self.history) or ([self.last] if self.last else []):
            await ws.send_json(payload)

    def remove_dashboard(self, ws: WebSocket) -> None:
        self.dashboards.discard(ws)


_SESSIONS: dict[str, CallSession] = {}

# Call ids come from URLs and provider webhooks: keep them short and URL/log safe.
CALL_ID_PATTERN = r"^[A-Za-z0-9._:\-]{1,100}$"
_CALL_ID_RE = re.compile(CALL_ID_PATTERN)
RINGING_TIMEOUT_S = 120.0
CONNECTING_TIMEOUT_S = 60.0
IDLE_SESSION_TTL_S = 30 * 60.0


def valid_call_id(call_id: str) -> bool:
    return bool(call_id) and bool(_CALL_ID_RE.match(call_id))


def get_session(call_id: str) -> CallSession:
    if call_id not in _SESSIONS:
        _SESSIONS[call_id] = CallSession(call_id)
    return _SESSIONS[call_id]


def peek_session(call_id: str) -> Optional[CallSession]:
    return _SESSIONS.get(call_id)


# ---------------------------------------------------------------------------
# Lobby: the counselor dashboard's live list of incoming / active calls
# ---------------------------------------------------------------------------
_LOBBY: set[WebSocket] = set()


def calls_summary(limit: int = 50) -> list[dict]:
    calls = [s.summary() for s in _SESSIONS.values() if s.is_call]
    order = {"live": 0, "connecting": 1, "ringing": 2, "unassisted": 3, "missed": 4, "ended": 5}
    calls.sort(key=lambda c: (order.get(c["state"], 9), -(c["started_at"] or c["created_at"])))
    return calls[:limit]


async def add_lobby(ws: WebSocket) -> None:
    _LOBBY.add(ws)
    await ws.send_json({"type": "calls", "calls": calls_summary()})


def remove_lobby(ws: WebSocket) -> None:
    _LOBBY.discard(ws)


async def notify_lobby() -> None:
    if not _LOBBY:
        return
    message = {"type": "calls", "calls": calls_summary()}
    for ws in list(_LOBBY):
        try:
            await ws.send_json(message)
        except Exception:
            _LOBBY.discard(ws)


def dpdp_notice() -> dict:
    return {
        "status": "UNASSISTED_QUEUE_ROUTED",
        "compliance": "DPDP_ACT_2023_EXCLUSION",
        "message": "AI biometric and transcription processing decoupled per user preference.",
        "system_actions": {
            "supervisor_barge_in": True,
            "atss_timer_active": False,
            "atss_seconds_remaining": 0,
            "witness_protection_prefilled": False,
            "police_112_dispatch_ready": False,
        },
    }


# ---------------------------------------------------------------------------
# Housekeeping: time-based call states reach the dashboard; idle sessions are freed
# ---------------------------------------------------------------------------
def prune_idle_sessions(now: Optional[float] = None) -> int:
    """Drop sessions that never became a call (e.g. someone opened a dashboard URL for an
    arbitrary id) once nobody has looked at them for IDLE_SESSION_TTL_S."""
    now = now or time.time()
    stale = [
        cid for cid, sess in _SESSIONS.items()
        if not sess.is_call and sess.phone is None and not sess.dashboards
        and now - sess.created_at > IDLE_SESSION_TTL_S
    ]
    for cid in stale:
        _SESSIONS.pop(cid, None)
    return len(stale)


async def housekeeping_loop(interval: float = 10.0) -> None:
    last_states: dict[str, str] = {}
    while True:
        await asyncio.sleep(interval)
        try:
            prune_idle_sessions()
            states = {c["call_id"]: c["state"] for c in calls_summary()}
            if states != last_states:
                last_states = states
                await notify_lobby()
        except Exception:  # pragma: no cover - never let housekeeping die
            logger.exception("Housekeeping failed")
