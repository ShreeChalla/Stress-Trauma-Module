"""
RTSAM backend - live multimodal helpline triage.

Live audio path (no scripted data):
    phone browser  --(wss) /ws/phone-audio  -->  CallSession  --(ws) /ws/live-call -->  dashboard

Run with `python run_server.py` (HTTP :8000 for this PC + HTTPS :8443 for phones on
the LAN - mobile browsers only grant microphone access over HTTPS).
"""
import asyncio
import gc
import io
import json
import logging
import os
import socket
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, Path as PathParam, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import audit_log
import live_session
import telephony
from audio_features import load_audio_array

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rtsam")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_CALL_ID = "browser-test"
HTTPS_PORT = int(os.environ.get("RTSAM_HTTPS_PORT", "8443"))
HTTP_PORT = int(os.environ.get("RTSAM_HTTP_PORT", "8000"))

VALID_SUPERVISOR_TOKENS = {os.environ.get("RTSAM_SUPERVISOR_TOKEN", "demo-supervisor-token")}
MAX_UPLOAD_BYTES = int(float(os.environ.get("RTSAM_MAX_UPLOAD_MB", "50")) * 1024 * 1024)

# Every call id that arrives in a URL is validated (length + URL/log-safe characters).
CALL_ID = live_session.CALL_ID_PATTERN
_HOUSEKEEPING: Optional[asyncio.Task] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load Whisper + classifier in the background so the first phone call is not stalled
    # and the server starts accepting connections immediately.
    if os.environ.get("RTSAM_SKIP_WARMUP") != "1":
        threading.Thread(target=live_session.warmup_models, name="model-warmup", daemon=True).start()
    global _HOUSEKEEPING
    if _HOUSEKEEPING is None or _HOUSEKEEPING.done():
        _HOUSEKEEPING = asyncio.create_task(live_session.housekeeping_loop())
    yield


app = FastAPI(title="RTSAM Backend - Live Multimodal Helpline Triage", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# Telephony webhooks are NOT mounted here: this app listens on the LAN (8000/8443), and the
# webhooks must only be reachable on the dedicated telephony port (run_server.py, 8001).


# ---------------------------------------------------------------------------
# Pages & info
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/dashboard")


@app.get("/dashboard", include_in_schema=False)
def get_dashboard():
    return FileResponse(BASE_DIR / "dashboard.html")


@app.get("/phone", include_in_schema=False)
def get_phone_page():
    return FileResponse(STATIC_DIR / "phone.html")


@app.get("/health")
def health():
    return {"status": "ok", "engine": "RTSAM Live Pipeline", **live_session.model_status()}


def lan_ip_addresses() -> list[str]:
    ips: list[str] = []
    try:
        # The address the OS would use to reach the internet = the LAN-facing interface.
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.append(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


@app.get("/api/connect-info")
def connect_info(request: Request, call_id: str = Query(default=DEFAULT_CALL_ID, pattern=CALL_ID)):
    """URLs the counselor shows (as a QR code) so the phone can join the call."""
    ips = lan_ip_addresses()
    public = os.environ.get("RTSAM_PUBLIC_URL")  # e.g. an ngrok / cloudflared https URL
    urls = []
    if public:
        urls.append(f"{public.rstrip('/')}/phone?call_id={call_id}")
    urls += [f"https://{ip}:{HTTPS_PORT}/phone?call_id={call_id}" for ip in ips]
    return {
        "call_id": call_id,
        "helpline_number": os.environ.get("RTSAM_HELPLINE_NUMBER"),
        "telephony_configured": bool(os.environ.get("RTSAM_TELEPHONY_PUBLIC_URL")),
        "phone_urls": urls,
        "lan_ips": ips,
        "https_port": HTTPS_PORT,
        "http_port": HTTP_PORT,
        "request_scheme": request.url.scheme,
    }


# ---------------------------------------------------------------------------
# 1. Phone / microphone ingestion: /ws/phone-audio
#    Client sends: one JSON text frame {"type":"hello", ...}, then binary frames of
#    little-endian int16 mono PCM at 16 kHz.
# ---------------------------------------------------------------------------
@app.websocket("/ws/phone-audio")
async def phone_audio(
    ws: WebSocket,
    call_id: str = Query(default=DEFAULT_CALL_ID, pattern=CALL_ID),
    consent: bool = Query(default=True),
    channel: Optional[str] = Query(default=None, max_length=60),
    caller: Optional[str] = Query(default=None, max_length=60),
):
    await ws.accept()
    session = live_session.get_session(call_id)
    # Labels may arrive in the URL too, so a call declined before any hello frame is still
    # shown with its channel and (masked) caller in the queue.
    labels = _device_labels({"channel": channel, "caller": caller})

    if not consent:
        audit_log.append_entry(
            call_id, "Compliance",
            "DPDP Act 2023: Caller withheld AI consent on device. No audio ingested; routed to unassisted human queue.",
        )
        session.set_call_meta(consent="withheld", channel=labels.get("channel"), caller=labels.get("caller"))
        notice = _dpdp_notice()
        await ws.send_json(notice)
        await session.broadcast(notice)
        await live_session.notify_lobby()
        await ws.close(code=1000, reason="Routed to unassisted queue per DPDP consent preference")
        return

    info = {"device": "unknown device", "sample_rate": live_session.SAMPLE_RATE, **labels}
    attached = False
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue  # ignore malformed control frames instead of crashing the call
                if data.get("type") == "hello":
                    info.update({k: v for k, v in data.items() if k in {"device", "user_agent"} and isinstance(v, str)})
                    info.update(_device_labels(data))
                    try:
                        info["sample_rate"] = int(data.get("sample_rate") or live_session.SAMPLE_RATE)
                    except (TypeError, ValueError):
                        info["sample_rate"] = -1
                    if info["sample_rate"] != live_session.SAMPLE_RATE:
                        await ws.send_json({"type": "error", "message": "Audio must be 16 kHz PCM16 mono"})
                        await ws.close(code=1003)
                        return
                    await session.attach_phone(ws, info)
                    attached = True
                    await ws.send_json({"type": "ready", "call_id": call_id, **live_session.model_status()})
                elif data.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
            elif message.get("bytes"):
                if not attached:
                    await session.attach_phone(ws, info)
                    attached = True
                await session.push_pcm16(message["bytes"])
    except WebSocketDisconnect:
        pass
    finally:
        await session.detach_phone(ws)


def _device_labels(data: dict) -> dict:
    """Optional display labels from a bridge (e.g. the Phone Link bridge). Length-capped,
    and a phone number is masked here too, so a full number never reaches the dashboard."""
    labels = {}
    for key in ("channel", "caller"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            value = value.strip()[:60]
            if key == "caller" and sum(c.isdigit() for c in value) >= 5:
                value = telephony.mask_number(value)
            labels[key] = value
    return labels


def _dpdp_notice() -> dict:
    return {"type": "consent_withheld", **live_session.dpdp_notice()}


# ---------------------------------------------------------------------------
# Call queue for the counselor: every incoming phone call appears automatically
# ---------------------------------------------------------------------------
@app.get("/api/calls")
def list_calls():
    return {"calls": live_session.calls_summary()}


@app.websocket("/ws/calls")
async def calls_lobby(ws: WebSocket):
    await ws.accept()
    await live_session.add_lobby(ws)
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        live_session.remove_lobby(ws)


# ---------------------------------------------------------------------------
# 2. Counselor telemetry: /ws/live-call
#    Server pushes: {"type":"session"} status, {"type":"level"} mic level, and the
#    telemetry contract (window_id, svi_metrics, ...) for every processed window.
# ---------------------------------------------------------------------------
@app.websocket("/ws/live-call")
async def live_call_stream(
    ws: WebSocket,
    consent: bool = Query(default=True),
    call_id: str = Query(default=DEFAULT_CALL_ID, pattern=CALL_ID),
):
    await ws.accept()

    if not consent:
        audit_log.append_entry(
            call_id, "Compliance",
            "DPDP Act 2023: Caller withheld AI consent. Decoupling AI pipeline from RAM; routing to unassisted human queue.",
        )
        await ws.send_json(_dpdp_notice())
        await ws.close(code=1000, reason="Decoupled to unassisted queue per DPDP consent preference")
        gc.collect()
        return

    session = live_session.get_session(call_id)
    await session.add_dashboard(ws)
    audit_log.append_entry(call_id, "System", "Counselor dashboard attached to live call")
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            # Dashboards may send {"type":"status"} to request a fresh status frame.
            if message.get("text"):
                await ws.send_json(session.status())
    except WebSocketDisconnect:
        pass
    finally:
        session.remove_dashboard(ws)


# ---------------------------------------------------------------------------
# 3. Recorded audio analysis: POST /calls/{call_id}/analyze-audio
# ---------------------------------------------------------------------------
@app.post("/calls/{call_id}/analyze-audio")
async def analyze_audio(call_id: str = PathParam(pattern=CALL_ID), file: UploadFile = File(...)):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)")
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded file is empty")

    def _run():
        with io.BytesIO(content) as mem_file:
            audio_arr, sr = load_audio_array(mem_file, target_sr=live_session.SAMPLE_RATE)
        if len(audio_arr) == 0:
            raise ValueError("Audio file contains no samples")
        session = live_session.get_session(call_id)
        # A recording is scored on its own: a fresh smoother, so it neither inherits the
        # previous upload's score nor disturbs the live call's EMA.
        payload = live_session.analyze_audio_window(
            audio_arr, live_session.svi_engine.EmaSmoother(), "upload", sr=sr, source="upload", include_features=True
        )
        payload["duration_sec"] = round(len(audio_arr) / sr, 2)
        del audio_arr
        return payload

    try:
        payload = await asyncio.to_thread(_run)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"Audio analysis failed: {e}")
    finally:
        del content
        gc.collect()

    category = payload["svi_metrics"]["category"]
    payload["svi"] = payload["svi_metrics"]["score"]
    payload["category"] = category
    payload["band"] = live_session.category_to_band(category)

    session = live_session.get_session(call_id)
    session.last = payload
    session.history.append(payload)
    audit_log.append_entry(
        call_id, "AI", f"Recording analyzed: '{file.filename}' (SVI {payload['svi']} - {category})"
    )
    await session.broadcast(payload)
    return payload


# ---------------------------------------------------------------------------
# 4. Audit Log & State
# ---------------------------------------------------------------------------
@app.get("/calls/{call_id}/audit")
def get_audit(call_id: str = PathParam(pattern=CALL_ID)):
    return {"entries": audit_log.get_log(call_id), "chain_valid": audit_log.verify_chain(call_id)}


@app.get("/calls/{call_id}/state")
def get_state(call_id: str = PathParam(pattern=CALL_ID)):
    session = live_session.peek_session(call_id)
    return {
        "last": session.last if session else None,
        "session": session.status() if session else None,
        "audit": audit_log.get_log(call_id),
    }


# ---------------------------------------------------------------------------
# 5. Dispatch (human-in-the-loop gate)
# ---------------------------------------------------------------------------
class DispatchRequest(BaseModel):
    coordinates: Optional[str] = None


@app.post("/calls/{call_id}/dispatch/{action}")
async def dispatch(
    call_id: str = PathParam(pattern=CALL_ID),
    action: str = PathParam(),
    body: Optional[DispatchRequest] = None,
    x_supervisor_token: Optional[str] = Header(default=None),
):
    if action not in {"police", "witness-protection"}:
        raise HTTPException(status_code=404, detail="Unknown dispatch action")
    if x_supervisor_token not in VALID_SUPERVISOR_TOKENS:
        raise HTTPException(status_code=401, detail="Supervisor ratification required")

    session = live_session.peek_session(call_id)
    last = session.last if session else None
    is_crit = bool(last and last.get("svi_metrics", {}).get("category") == "CRITICAL_RISK")
    if not is_crit:
        raise HTTPException(status_code=409, detail="Dispatch only permitted while band is CRITICAL_RISK")

    label = "Police Dispatch (112)" if action == "police" else "Witness Protection Docket"
    entry = audit_log.append_entry(
        call_id, "Supervisor", f"{label} ratified" + (f" — {body.coordinates}" if body and body.coordinates else "")
    )
    await session.broadcast({"type": "dispatch", "action": action, "audit_entry": entry})
    return {"status": "dispatched", "action": action, "audit_entry": entry}
