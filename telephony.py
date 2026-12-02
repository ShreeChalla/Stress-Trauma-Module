"""
Telephony ingestion: a caller dials an ordinary phone number and the call audio is
streamed into the RTSAM pipeline automatically - no app, web page or QR code on the
caller's side.

    Caller's phone --PSTN--> Twilio / Exotel number
        |  1. voice webhook   POST /telephony/twilio/voice    -> consent IVR ("press 1")
        |  2. consent         POST /telephony/twilio/consent  -> <Start><Stream> (+ <Dial> counselor)
        |  3. media stream    WSS  /telephony/twilio/stream   (8 kHz mu-law, 20 ms frames)
        v
    CallSession (live_session.py) -> 3 s windows -> ASR + biomarkers + SVI -> counselor dashboard

Exotel (India): configure a Voicebot/Stream applet pointing at
    wss://<public-host>/telephony/exotel/stream?token=<RTSAM_EXOTEL_TOKEN>
(Exotel sends 8 kHz 16-bit PCM; consent is collected by the Exotel IVR flow before the applet.)

Security
* These routes are served on their own port (run_server.py, default 8001) so only they -
  never the dashboard - are exposed through the public tunnel.
* Twilio webhooks are verified with X-Twilio-Signature when TWILIO_AUTH_TOKEN is set.
* Every media stream must present an HMAC token bound to its call id, which the server
  itself put into the TwiML - nobody can inject audio into a call by guessing the URL.
* Caller numbers are masked everywhere (dashboard, audit log).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
from typing import Optional
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import scipy.signal
from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

import audit_log
import live_session

logger = logging.getLogger("rtsam.telephony")

router = APIRouter()

# Per-process secret for stream tokens unless a stable one is configured.
_STREAM_SECRET = (os.environ.get("RTSAM_STREAM_SECRET") or secrets.token_hex(32)).encode()

CONSENT_PROMPT = (
    "Welcome to the helpline. You are safe on this line. "
    "To help our counselor support you faster, this call can be transcribed and analysed by A I. "
    "The audio is not stored. Press 1 to allow this. Press 2 to speak to a counselor without A I."
)


# ---------------------------------------------------------------------------
# Audio codecs
# ---------------------------------------------------------------------------
def _build_ulaw_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int16)
    for i in range(256):
        u = ~i & 0xFF
        sign, exponent, mantissa = u & 0x80, (u >> 4) & 0x07, u & 0x0F
        sample = (((mantissa << 3) + 0x84) << exponent) - 0x84
        table[i] = -sample if sign else sample
    return table


_ULAW_TABLE = _build_ulaw_table()


def ulaw_decode(data: bytes) -> np.ndarray:
    """G.711 mu-law bytes -> int16 samples."""
    return _ULAW_TABLE[np.frombuffer(data, dtype=np.uint8)]


def ulaw_encode(pcm: np.ndarray) -> bytes:
    """int16 samples -> G.711 mu-law bytes (used by the call simulator and tests)."""
    s = pcm.astype(np.int32)
    sign = (s < 0).astype(np.int32)
    s = np.minimum(np.abs(s), 32635) + 0x84
    exponent = np.clip(np.floor(np.log2(s)).astype(np.int32) - 7, 0, 7)
    mantissa = (s >> (exponent + 3)) & 0x0F
    return (~((sign << 7) | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8).tobytes()


class Upsampler8kTo16k:
    """Stateful 2x polyphase upsampler: no clicks at the 20 ms frame boundaries
    (which would otherwise corrupt the jitter/shimmer biomarkers)."""

    def __init__(self):
        self.h = scipy.signal.firwin(48, 3800, fs=16000) * 2.0
        self.zi = np.zeros(len(self.h) - 1)

    def process(self, x: np.ndarray) -> np.ndarray:
        up = np.zeros(len(x) * 2, dtype=np.float64)
        up[::2] = x
        y, self.zi = scipy.signal.lfilter(self.h, 1.0, up, zi=self.zi)
        return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def mask_number(number: Optional[str]) -> str:
    if not number:
        return "Unknown caller"
    digits = [c for c in number if c.isdigit()]
    if len(digits) <= 4:
        return "•" * len(digits)
    prefix = "+" if number.strip().startswith("+") else ""
    return prefix + "•" * (len(digits) - 4) + "".join(digits[-4:])


def stream_token(call_id: str) -> str:
    return hmac.new(_STREAM_SECRET, call_id.encode(), hashlib.sha256).hexdigest()[:32]


def _public_base(request: Request) -> str:
    """Public https base URL the provider used to reach us (tunnel URL)."""
    env = os.environ.get("RTSAM_TELEPHONY_PUBLIC_URL")
    if env:
        return env.rstrip("/")
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    host = request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc))
    return f"{proto}://{host}"


def _ws_base(http_base: str) -> str:
    if http_base.startswith("https://"):
        return "wss://" + http_base[len("https://"):]
    if http_base.startswith("http://"):
        return "ws://" + http_base[len("http://"):]
    return http_base


def twilio_signature(auth_token: str, url: str, params: dict) -> str:
    payload = url + "".join(k + params[k] for k in sorted(params))
    digest = hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


async def _verified_form(request: Request) -> dict:
    form = {k: str(v) for k, v in (await request.form()).items()}
    token = os.environ.get("TWILIO_AUTH_TOKEN")
    if not token:
        return form  # local development / simulator
    url = _public_base(request) + request.url.path + (f"?{request.url.query}" if request.url.query else "")
    expected = twilio_signature(token, url, form)
    if not hmac.compare_digest(expected, request.headers.get("x-twilio-signature", "")):
        logger.warning("Rejected Twilio webhook with bad signature for %s", url)
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")
    return form


def _say(text: str) -> str:
    voice = os.environ.get("RTSAM_TTS_VOICE", "Polly.Aditi")
    lang = os.environ.get("RTSAM_TTS_LANGUAGE", "en-IN")
    return f"<Say voice={quoteattr(voice)} language={quoteattr(lang)}>{escape(text)}</Say>"


def _twiml(body: str) -> Response:
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><Response>{body}</Response>', media_type="application/xml")


def _counselor_leg(caller_id: Optional[str]) -> str:
    """Bridge the caller to a human counselor if one is configured, else hold the line open."""
    counselor = os.environ.get("RTSAM_COUNSELOR_NUMBER")
    if counselor:
        attr = f" callerId={quoteattr(caller_id)}" if caller_id else ""
        return f"<Dial{attr}>{escape(counselor)}</Dial>"
    # AI-assisted intake: keep the line open (up to 1 hour) while the caller speaks.
    return _say("You are connected. Please tell us what is happening. Take your time.") + '<Pause length="600"/>' * 6


def call_id_for(provider_prefix: str, call_sid: str) -> str:
    return f"{provider_prefix}-{call_sid}"


def _call_id_from_form(form) -> str:
    """Twilio always sends a CallSid (CA + 32 hex). Without a valid one the request is not
    a real call: reject it instead of creating a ghost "tw-unknown" entry in the queue."""
    call_sid = str(form.get("CallSid") or "")
    call_id = call_id_for("tw", call_sid)
    if not call_sid or not live_session.valid_call_id(call_id):
        raise HTTPException(status_code=400, detail="Missing or invalid CallSid")
    return call_id


def _parse_event(text: str) -> Optional[dict]:
    """Provider media frames are JSON objects; anything else is ignored (never crashes the call)."""
    try:
        data = json.loads(text)
    except ValueError:
        logger.warning("Ignored non-JSON frame on telephony media stream")
        return None
    return data if isinstance(data, dict) else None


async def _close_quietly(ws: WebSocket) -> None:
    try:
        await ws.close(code=1000)
    except Exception:
        pass  # already closed by the provider


def _b64(payload) -> bytes:
    try:
        return base64.b64decode(payload or "", validate=False)
    except (ValueError, TypeError):
        return b""


# ---------------------------------------------------------------------------
# Twilio voice webhooks
# ---------------------------------------------------------------------------
@router.post("/telephony/twilio/voice")
async def twilio_voice(request: Request):
    form = await _verified_form(request)
    call_id = _call_id_from_form(form)
    session = live_session.get_session(call_id)
    session.set_call_meta(channel="PSTN · Twilio", caller=mask_number(form.get("From")), consent="pending")
    audit_log.append_entry(call_id, "System", f"Incoming phone call from {session.caller} (Twilio); consent prompt played")
    await live_session.notify_lobby()

    base = _public_base(request)
    action = f"{base}/telephony/twilio/consent"
    body = (
        f'<Gather numDigits="1" timeout="8" action={quoteattr(action)} method="POST">{_say(CONSENT_PROMPT)}</Gather>'
        f'<Redirect method="POST">{escape(action)}</Redirect>'
    )
    return _twiml(body)


@router.post("/telephony/twilio/consent")
async def twilio_consent(request: Request):
    form = await _verified_form(request)
    call_id = _call_id_from_form(form)
    session = live_session.get_session(call_id)
    digits = form.get("Digits", "")

    if digits == "1":
        session.set_call_meta(consent="granted")
        audit_log.append_entry(call_id, "Compliance", "DPDP Act 2023: caller pressed 1 - AI processing consent granted")
        await live_session.notify_lobby()
        stream_url = f"{_ws_base(_public_base(request))}/telephony/twilio/stream"
        body = (
            f'<Start><Stream url={quoteattr(stream_url)} track="inbound_track">'
            f'<Parameter name="call_id" value={quoteattr(call_id)}/>'
            f'<Parameter name="token" value={quoteattr(stream_token(call_id))}/>'
            "</Stream></Start>"
            + _say("Thank you.")
            + _counselor_leg(form.get("To"))
        )
        return _twiml(body)

    reason = "pressed 2" if digits == "2" else "gave no input"
    session.set_call_meta(consent="withheld")
    audit_log.append_entry(
        call_id, "Compliance",
        f"DPDP Act 2023: caller {reason} - no AI processing; routed to unassisted human queue",
    )
    notice = {"type": "consent_withheld", **live_session.dpdp_notice()}
    await session.broadcast(notice)
    await live_session.notify_lobby()
    body = _say("Understood. No A I will be used on this call. Connecting you to a counselor.") + _counselor_leg(form.get("To"))
    return _twiml(body)


# ---------------------------------------------------------------------------
# Media streams
# ---------------------------------------------------------------------------
@router.websocket("/telephony/twilio/stream")
async def twilio_stream(ws: WebSocket):
    """Twilio Media Streams protocol: JSON text frames connected/start/media/stop."""
    await ws.accept()
    session: Optional[live_session.CallSession] = None
    upsampler = Upsampler8kTo16k()
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect" or message.get("text") is None:
                if message["type"] == "websocket.disconnect":
                    break
                continue
            data = _parse_event(message["text"])
            if data is None:
                continue
            event = data.get("event")
            if event == "start":
                start = data.get("start") if isinstance(data.get("start"), dict) else {}
                params = start.get("customParameters") if isinstance(start.get("customParameters"), dict) else {}
                call_id = str(params.get("call_id", ""))
                token = str(params.get("token", ""))
                if not live_session.valid_call_id(call_id) or not hmac.compare_digest(token, stream_token(call_id)):
                    logger.warning("Rejected Twilio media stream with invalid token")
                    await ws.close(code=1008, reason="invalid stream token")
                    return
                fmt = start.get("mediaFormat") if isinstance(start.get("mediaFormat"), dict) else {}
                if fmt.get("encoding", "audio/x-mulaw") != "audio/x-mulaw" or str(fmt.get("sampleRate", 8000)) != "8000":
                    await ws.close(code=1003, reason="expected 8 kHz mu-law")
                    return
                session = live_session.get_session(call_id)
                await session.attach_phone(ws, {
                    "device": f"Phone call {session.caller} via Twilio",
                    "channel": "PSTN · Twilio",
                    "sample_rate": 8000,
                })
            elif event == "media" and session is not None:
                media = data.get("media") if isinstance(data.get("media"), dict) else {}
                if media.get("track", "inbound") != "inbound":
                    continue
                pcm8k = ulaw_decode(_b64(media.get("payload"))).astype(np.float32) / 32768.0
                await session.push_audio(upsampler.process(pcm8k))
            elif event == "stop":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            await session.detach_phone(ws)
        await _close_quietly(ws)


@router.websocket("/telephony/exotel/stream")
async def exotel_stream(ws: WebSocket, token: str = ""):
    """Exotel Voicebot/Stream applet: JSON frames with base64 8 kHz 16-bit PCM."""
    expected = os.environ.get("RTSAM_EXOTEL_TOKEN")
    await ws.accept()
    if not expected or not hmac.compare_digest(token, expected):
        await ws.close(code=1008, reason="Exotel stream disabled or invalid token (set RTSAM_EXOTEL_TOKEN)")
        return
    session: Optional[live_session.CallSession] = None
    upsampler = Upsampler8kTo16k()
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is None:
                continue
            data = _parse_event(message["text"])
            if data is None:
                continue
            event = data.get("event")
            if event == "start":
                start = data.get("start") if isinstance(data.get("start"), dict) else {}
                call_sid = str(start.get("call_sid") or data.get("stream_sid") or "")
                call_id = call_id_for("ex", call_sid)
                if not call_sid or not live_session.valid_call_id(call_id):
                    await ws.close(code=1003, reason="missing or invalid call_sid")
                    return
                session = live_session.get_session(call_id)
                # Consent is collected by the Exotel IVR flow before this applet runs.
                session.set_call_meta(channel="PSTN · Exotel", caller=mask_number(start.get("from")), consent="granted")
                audit_log.append_entry(call_id, "System", f"Incoming phone call from {session.caller} (Exotel)")
                await session.attach_phone(ws, {
                    "device": f"Phone call {session.caller} via Exotel",
                    "channel": "PSTN · Exotel",
                    "sample_rate": 8000,
                })
            elif event == "media" and session is not None:
                media = data.get("media") if isinstance(data.get("media"), dict) else {}
                raw = _b64(media.get("payload"))
                if len(raw) % 2:
                    raw = raw[:-1]
                pcm8k = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                await session.push_audio(upsampler.process(pcm8k))
            elif event == "stop":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            await session.detach_phone(ws)
        await _close_quietly(ws)


# ---------------------------------------------------------------------------
# Public-facing app (only telephony routes) for the tunnel port
# ---------------------------------------------------------------------------
telephony_app = FastAPI(title="RTSAM telephony ingress", docs_url=None, redoc_url=None, openapi_url=None)
telephony_app.include_router(router)


@telephony_app.get("/telephony/health")
def telephony_health():
    return {"status": "ok", "twilio_signature_check": bool(os.environ.get("TWILIO_AUTH_TOKEN")),
            "exotel_enabled": bool(os.environ.get("RTSAM_EXOTEL_TOKEN"))}
