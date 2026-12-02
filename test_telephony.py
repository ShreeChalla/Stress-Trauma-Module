"""
Tests for the phone-number (PSTN) path: a caller dials in, the provider streams the call
audio, and the call shows up on the counselor dashboard by itself.
"""
import base64
import json
import os
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

os.environ.setdefault("RTSAM_SKIP_WARMUP", "1")

import numpy as np
import pytest
from starlette.testclient import TestClient

import telephony
from main import app

SR8 = 8000


class _TwoPorts:
    """Mirrors run_server.py: /telephony/* only exists on the telephony app (port 8001),
    everything else on the dashboard app (port 8000). Both share the same call state."""

    def __init__(self, dashboard, tel):
        self.dashboard, self.tel = dashboard, tel

    def _pick(self, url):
        path = urlparse(url).path if "://" in url else url
        return self.tel if path.startswith("/telephony") else self.dashboard

    def get(self, url, **kw):
        return self._pick(url).get(url, **kw)

    def post(self, url, **kw):
        return self._pick(url).post(url, **kw)

    def websocket_connect(self, url, **kw):
        return self._pick(url).websocket_connect(url, **kw)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("RTSAM_TELEPHONY_PUBLIC_URL", raising=False)
    with TestClient(app) as dash, TestClient(telephony.telephony_app) as tel:
        yield _TwoPorts(dash, tel)


def _voice8k(seconds: float) -> np.ndarray:
    t = np.arange(int(SR8 * seconds)) / SR8
    f0 = 190 + 20 * np.sin(2 * np.pi * 0.5 * t)
    return (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR8) * 32767).astype(np.int16)


def test_ulaw_roundtrip():
    pcm = (np.linspace(-1, 1, 4001) * 32000).astype(np.int16)
    back = telephony.ulaw_decode(telephony.ulaw_encode(pcm)).astype(np.int32)
    err = np.abs(back - pcm.astype(np.int32))
    # G.711 quantisation error grows with amplitude; stays well under 4% of full scale
    assert err.max() < 1100
    assert telephony.ulaw_decode(b"\xff")[0] == 0


def test_upsampler_keeps_pitch_and_length():
    up = telephony.Upsampler8kTo16k()
    x = np.sin(2 * np.pi * 200 * np.arange(8000) / 8000).astype(np.float32)
    y = np.concatenate([up.process(x[i:i + 160]) for i in range(0, 8000, 160)])  # 20 ms frames
    assert len(y) == 16000
    spec = np.abs(np.fft.rfft(y[1000:]))
    peak_hz = np.argmax(spec) * 16000 / len(y[1000:])
    assert 190 < peak_hz < 210


def test_mask_number():
    assert telephony.mask_number("+919812345678") == "+" + "•" * 8 + "5678"
    assert telephony.mask_number(None) == "Unknown caller"


def _start_call(client, sid="CAtest1", frm="+919812345678"):
    r = client.post("/telephony/twilio/voice", data={"CallSid": sid, "From": frm, "To": "+918000000000"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/xml")
    gather = ET.fromstring(r.text).find("Gather")
    assert gather is not None and gather.get("numDigits") == "1"
    return gather.get("action")


def test_twilio_consent_granted_returns_stream_twiml(client):
    action = _start_call(client, "CAgrant")
    r = client.post(action, data={"CallSid": "CAgrant", "Digits": "1"})
    root = ET.fromstring(r.text)
    stream = root.find("Start/Stream")
    assert stream is not None
    assert stream.get("url").endswith("/telephony/twilio/stream")
    assert stream.get("track") == "inbound_track"
    params = {p.get("name"): p.get("value") for p in stream.findall("Parameter")}
    assert params["call_id"] == "tw-CAgrant"
    assert params["token"] == telephony.stream_token("tw-CAgrant")
    # The caller's number is never stored in clear text.
    audit = client.get("/calls/tw-CAgrant/audit").json()
    text = " ".join(e["action"] for e in audit["entries"])
    assert "9812345678" not in text and "5678" in text
    assert "consent granted" in text


def test_twilio_consent_declined_or_timeout(client):
    with client.websocket_connect("/ws/calls") as lobby:
        lobby.receive_json()
        action = _start_call(client, "CAdecline")
        r = client.post(action, data={"CallSid": "CAdecline"})  # Gather timed out, no Digits
        assert ET.fromstring(r.text).find("Start/Stream") is None
        states = {}
        for _ in range(5):
            msg = lobby.receive_json()
            states = {c["call_id"]: c["state"] for c in msg["calls"]}
            if states.get("tw-CAdecline") == "unassisted":
                break
        assert states["tw-CAdecline"] == "unassisted"


def test_twilio_signature_enforced(client, monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret-token")
    monkeypatch.setenv("RTSAM_TELEPHONY_PUBLIC_URL", "https://example.trycloudflare.com")
    form = {"CallSid": "CAsig", "From": "+15550001111", "To": "+15550002222"}
    assert client.post("/telephony/twilio/voice", data=form).status_code == 403
    sig = telephony.twilio_signature("secret-token", "https://example.trycloudflare.com/telephony/twilio/voice", form)
    r = client.post("/telephony/twilio/voice", data=form, headers={"X-Twilio-Signature": sig})
    assert r.status_code == 200
    # Stream URL is built from the public (tunnel) URL, as wss://
    assert "https://example.trycloudflare.com/telephony/twilio/consent" in r.text


def test_twilio_stream_rejects_bad_token(client):
    with client.websocket_connect("/telephony/twilio/stream") as ws:
        ws.send_text(json.dumps({"event": "start", "start": {"customParameters": {"call_id": "tw-x", "token": "nope"}}}))
        with pytest.raises(Exception):
            ws.receive_json()


def test_phone_call_streams_to_dashboard_automatically(client):
    """End to end: dial in -> press 1 -> mu-law media -> telemetry on dashboard + lobby."""
    action = _start_call(client, "CAe2e")
    root = ET.fromstring(client.post(action, data={"CallSid": "CAe2e", "Digits": "1"}).text)
    params = {p.get("name"): p.get("value") for p in root.find("Start/Stream").findall("Parameter")}
    call_id = params["call_id"]
    pcm = _voice8k(3.5)

    with client.websocket_connect("/ws/calls") as lobby, \
         client.websocket_connect(f"/ws/live-call?call_id={call_id}") as dash:
        first = lobby.receive_json()
        assert any(c["call_id"] == call_id and c["state"] == "connecting" for c in first["calls"])
        assert dash.receive_json()["type"] == "session"

        with client.websocket_connect("/telephony/twilio/stream") as tw:
            tw.send_text(json.dumps({"event": "connected", "protocol": "Call"}))
            tw.send_text(json.dumps({"event": "start", "start": {
                "callSid": "CAe2e", "customParameters": params,
                "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}}))
            for off in range(0, len(pcm), 160):
                payload = base64.b64encode(telephony.ulaw_encode(pcm[off:off + 160])).decode()
                tw.send_text(json.dumps({"event": "media", "media": {"track": "inbound", "payload": payload}}))

            telemetry = None
            for _ in range(80):
                m = dash.receive_json()
                if "svi_metrics" in m:
                    telemetry = m
                    break
            assert telemetry is not None
            tw.send_text(json.dumps({"event": "stop"}))

        assert 150 < telemetry["acoustic_telemetry"]["pitch_f0_mean"] < 240
        assert telemetry["source"] == "phone"

        seen_live = False
        for _ in range(20):
            msg = lobby.receive_json()
            c = next((c for c in msg["calls"] if c["call_id"] == call_id), None)
            if c and c["state"] == "live":
                seen_live = True
                assert c["channel"] == "PSTN · Twilio"
                assert c["caller"].endswith("5678") and "9812" not in c["caller"]
            if c and c["state"] == "ended":
                break
        assert seen_live and c["state"] == "ended"

    calls = client.get("/api/calls").json()["calls"]
    assert any(c["call_id"] == call_id for c in calls)


def test_viewing_a_call_id_does_not_create_a_phantom_call(client):
    with client.websocket_connect("/ws/live-call?call_id=nobody-called") as dash:
        dash.receive_json()
    assert all(c["call_id"] != "nobody-called" for c in client.get("/api/calls").json()["calls"])


def test_exotel_stream_requires_token_and_streams(client, monkeypatch):
    with client.websocket_connect("/telephony/exotel/stream?token=x") as ws:
        with pytest.raises(Exception):
            ws.receive_json()  # disabled: RTSAM_EXOTEL_TOKEN not set

    monkeypatch.setenv("RTSAM_EXOTEL_TOKEN", "ex-secret")
    pcm = _voice8k(3.2)
    with client.websocket_connect("/ws/live-call?call_id=ex-EX1") as dash:
        dash.receive_json()
        with client.websocket_connect("/telephony/exotel/stream?token=ex-secret") as ex:
            ex.send_text(json.dumps({"event": "connected"}))
            ex.send_text(json.dumps({"event": "start", "start": {"call_sid": "EX1", "from": "09812345678"}}))
            for off in range(0, len(pcm), 160):
                ex.send_text(json.dumps({"event": "media", "media": {
                    "payload": base64.b64encode(pcm[off:off + 160].astype("<i2").tobytes()).decode()}}))
            got = None
            for _ in range(80):
                m = dash.receive_json()
                if "svi_metrics" in m:
                    got = m
                    break
            ex.send_text(json.dumps({"event": "stop"}))
        assert got is not None and 150 < got["acoustic_telemetry"]["pitch_f0_mean"] < 240
