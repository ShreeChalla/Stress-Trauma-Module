"""
Regression tests for the errors found in the post-merge audit (ERRORS_AND_FIXES.md, section B4):
malformed input must never crash a call, telephony webhooks must not be reachable on the LAN
dashboard port, and abandoned calls must not stay "ringing" forever.
"""
import io
import json
import os
import time
import wave

os.environ.setdefault("RTSAM_SKIP_WARMUP", "1")

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import live_session
import main
import telephony
from main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("RTSAM_TELEPHONY_PUBLIC_URL", raising=False)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def tel(monkeypatch):
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("RTSAM_TELEPHONY_PUBLIC_URL", raising=False)
    with TestClient(telephony.telephony_app) as c:
        yield c


def test_telephony_webhooks_not_exposed_on_dashboard_port(client):
    # Anyone on the Wi-Fi could otherwise inject fake calls into the counselor's queue.
    assert client.post("/telephony/twilio/voice", data={"CallSid": "CAlan"}).status_code == 404
    assert client.get("/telephony/health").status_code == 404


def test_webhook_without_callsid_is_rejected(tel):
    assert tel.post("/telephony/twilio/voice", data={}).status_code == 400
    assert tel.post("/telephony/twilio/voice", data={"CallSid": "../../x"}).status_code == 400
    assert tel.post("/telephony/twilio/consent", data={"Digits": "1"}).status_code == 400
    assert all(c["call_id"] != "tw-unknown" for c in live_session.calls_summary())


@pytest.mark.parametrize("frame", ["garbage", "[1,2]", json.dumps({"event": "start", "start": "x"}),
                                   json.dumps({"event": "media", "media": {"payload": "!!notbase64"}})])
def test_twilio_stream_survives_malformed_frames(tel, frame):
    with tel.websocket_connect("/telephony/twilio/stream") as ws:
        ws.send_text(frame)
        ws.send_text(json.dumps({"event": "stop"}))
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_text()
        assert exc.value.code != 1011  # 1011 = server crashed


def test_phone_hello_with_bad_sample_rate_gets_error_not_crash(client):
    with client.websocket_connect("/ws/phone-audio?call_id=hard-sr") as ws:
        ws.send_text(json.dumps({"type": "hello", "sample_rate": "abc"}))
        assert ws.receive_json()["type"] == "error"


def test_phone_non_object_frames_are_ignored(client):
    with client.websocket_connect("/ws/phone-audio?call_id=hard-list") as ws:
        ws.send_text("[1,2]")
        ws.send_text("42")
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json()["type"] == "pong"


@pytest.mark.parametrize("bad", ["a" * 101, "a b", "x%2Fy"])
def test_invalid_call_ids_rejected(client, bad):
    assert client.get(f"/calls/{bad}/state").status_code in (404, 422)


def test_invalid_call_id_on_websocket_rejected(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/live-call?call_id=" + "a" * 101):
            pass


def test_dispatch_without_body_reaches_auth_check(client):
    # Used to fail with 422 "body required" before the supervisor check.
    assert client.post("/calls/hard-dispatch/dispatch/police").status_code == 401
    r = client.post("/calls/hard-dispatch/dispatch/police", headers={"X-Supervisor-Token": "demo-supervisor-token"})
    assert r.status_code == 409  # not CRITICAL -> gate holds


def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype="<i2").tobytes())
    r = client.post("/calls/hard-up/analyze-audio", files={"file": ("big.wav", buf.getvalue(), "audio/wav")})
    assert r.status_code == 413


def test_abandoned_calls_expire(tel, monkeypatch):
    tel.post("/telephony/twilio/voice", data={"CallSid": "CAhangup", "From": "+919800000001"})
    session = live_session.peek_session("tw-CAhangup")
    assert session.summary()["state"] == "ringing"
    session.meta_at -= live_session.RINGING_TIMEOUT_S + 1
    assert session.summary()["state"] == "missed"

    tel.post("/telephony/twilio/consent", data={"CallSid": "CAnostream", "Digits": "1"})
    s2 = live_session.peek_session("tw-CAnostream")
    assert s2.summary()["state"] == "connecting"
    s2.meta_at -= live_session.CONNECTING_TIMEOUT_S + 1
    assert s2.summary()["state"] == "ended"


def test_idle_non_call_sessions_are_pruned(client):
    with client.websocket_connect("/ws/live-call?call_id=hard-idle"):
        pass
    assert live_session.peek_session("hard-idle") is not None
    live_session.prune_idle_sessions(now=time.time() + live_session.IDLE_SESSION_TTL_S + 1)
    assert live_session.peek_session("hard-idle") is None


def test_uploads_are_scored_independently(client, monkeypatch):
    """A calm recording uploaded after a CRITICAL one must not inherit the CRITICAL score."""
    import svi_engine
    calls = iter([(0.95, 0.9, {"critical_marker": True, "primary_trigger": "Explicit Suicidal Distress"}),
                  (0.01, 0.01, {})])
    monkeypatch.setattr(svi_engine.get_text_classifier(), "analyze_text", lambda text: next(calls))
    monkeypatch.setattr(live_session.get_asr_engine(), "transcribe_window", lambda *a, **k: "words")

    def wav(amp):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            t = np.arange(48000) / 16000
            w.writeframes((amp * np.sin(2 * np.pi * 180 * t) * 32767).astype("<i2").tobytes())
        return buf.getvalue()

    first = client.post("/calls/hard-indep/analyze-audio", files={"file": ("a.wav", wav(0.3), "audio/wav")}).json()
    second = client.post("/calls/hard-indep/analyze-audio", files={"file": ("b.wav", wav(0.3), "audio/wav")}).json()
    assert first["category"] == "CRITICAL_RISK"
    assert second["category"] in ("LOW_RISK", "MODERATE_RISK")
