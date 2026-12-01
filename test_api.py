"""
Tests for FastAPI endpoints: DPDP consent gate, live phone-audio -> dashboard telemetry
contract, recorded-audio analysis, audit ledger and dispatch HITL gate.
"""
import io
import json
import os

os.environ.setdefault("RTSAM_SKIP_WARMUP", "1")  # models load lazily inside the tests

import numpy as np
import pytest
import soundfile as sf
from starlette.testclient import TestClient

from main import app

SR = 16000

REQUIRED_TOP = {"window_id", "svi_metrics", "acoustic_telemetry", "nlp_telemetry", "engine_flags", "system_actions"}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _voice_like(seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    f0 = 190 + 20 * np.sin(2 * np.pi * 0.5 * t)
    return (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR) + 0.01 * np.random.randn(len(t))).astype(np.float32)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "cuda_available" in body and "models_ready" in body


def test_pages_served(client):
    assert client.get("/dashboard").status_code == 200
    phone = client.get("/phone")
    assert phone.status_code == 200 and "MicStreamer" in phone.text
    assert client.get("/static/mic-streamer.js").status_code == 200
    assert client.get("/static/pcm-worklet.js").status_code == 200


def test_connect_info(client):
    info = client.get("/api/connect-info?call_id=abc").json()
    assert info["call_id"] == "abc"
    for url in info["phone_urls"]:
        assert url.startswith("https://") and url.endswith("/phone?call_id=abc")


def test_live_call_dpdp_consent_withheld(client):
    """If caller withholds consent, DPDP gate must decouple AI and route to unassisted queue."""
    with client.websocket_connect("/ws/live-call?consent=false") as ws:
        msg = ws.receive_json()
        assert msg["status"] == "UNASSISTED_QUEUE_ROUTED"
        assert msg["compliance"] == "DPDP_ACT_2023_EXCLUSION"
        assert "decoupled" in msg["message"].lower()


def test_phone_consent_withheld_notifies_dashboard(client):
    with client.websocket_connect("/ws/live-call?call_id=consent-test") as dash:
        assert dash.receive_json()["type"] == "session"
        with client.websocket_connect("/ws/phone-audio?call_id=consent-test&consent=false") as phone:
            assert phone.receive_json()["status"] == "UNASSISTED_QUEUE_ROUTED"
        assert dash.receive_json()["type"] == "consent_withheld"


def test_live_phone_stream_to_dashboard_contract(client):
    """Streaming PCM16 from a 'phone' must produce telemetry on the dashboard socket."""
    call = "live-contract"
    pcm = (_voice_like(3.5) * 32767).astype("<i2").tobytes()
    with client.websocket_connect(f"/ws/live-call?call_id={call}") as dash:
        status = dash.receive_json()
        assert status["type"] == "session" and status["phone_connected"] is False

        with client.websocket_connect(f"/ws/phone-audio?call_id={call}&consent=true") as phone:
            phone.send_text(json.dumps({"type": "hello", "device": "pytest", "sample_rate": SR}))
            assert phone.receive_json()["type"] == "ready"
            for i in range(0, len(pcm), 8000):
                phone.send_bytes(pcm[i:i + 8000])

            msg = None
            for _ in range(50):
                m = dash.receive_json()
                if "svi_metrics" in m:
                    msg = m
                    break
                if m.get("type") == "session":
                    assert m["phone_connected"] is True
            assert msg is not None, "no telemetry received"

        assert REQUIRED_TOP.issubset(msg)
        assert msg["window_id"] == 1
        assert msg["source"] == "phone"
        assert msg["svi_metrics"]["category"] in {"LOW_RISK", "MODERATE_RISK", "HIGH_RISK", "CRITICAL_RISK"}
        assert {"pitch_f0_mean", "jitter", "shimmer_db", "hnr_db"} <= set(msg["acoustic_telemetry"])
        assert {"transcript", "p_suicide", "p_panic"} <= set(msg["nlp_telemetry"])
        assert {"bpab", "asd_nse", "slp_akg", "nc_acsm"} <= set(msg["engine_flags"])
        # A ~190 Hz tone must be reported in Hz (regression: openSMILE semitones were shown as Hz)
        assert 150 < msg["acoustic_telemetry"]["pitch_f0_mean"] < 240

    audit = client.get(f"/calls/{call}/audit").json()
    assert audit["chain_valid"] is True
    actions = " ".join(e["action"] for e in audit["entries"])
    assert "device connected" in actions and "disconnected" in actions


def test_phone_rejects_wrong_sample_rate(client):
    with client.websocket_connect("/ws/phone-audio?call_id=sr-test") as phone:
        phone.send_text(json.dumps({"type": "hello", "sample_rate": 48000}))
        assert phone.receive_json()["type"] == "error"


def test_audio_analysis_endpoint(client):
    """Upload a synthetic 16kHz audio buffer and verify acoustic feature extraction."""
    buf = io.BytesIO()
    sf.write(buf, _voice_like(1.5), SR, format="WAV")
    buf.seek(0)

    response = client.post(
        "/calls/test-audio-call/analyze-audio",
        files={"file": ("test.wav", buf, "audio/wav")},
    )
    assert response.status_code == 200
    data = response.json()
    assert REQUIRED_TOP.issubset(data)
    for key in ("features", "svi", "band", "category"):
        assert key in data
    assert data["features"]["pitch_f0_mean"] > 0


def test_audio_analysis_accepts_phone_formats(client):
    """m4a/AAC (iPhone & Android recorder default) must decode via PyAV."""
    import av
    audio = (_voice_like(1.5) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as out:
        stream = out.add_stream("aac", rate=SR, layout="mono")
        frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = SR
        for pkt in stream.encode(frame):
            out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
    buf.seek(0)
    r = client.post("/calls/m4a-call/analyze-audio", files={"file": ("rec.m4a", buf, "audio/mp4")})
    assert r.status_code == 200, r.text
    assert r.json()["duration_sec"] > 1.0


def test_audio_analysis_rejects_garbage(client):
    r = client.post("/calls/x/analyze-audio", files={"file": ("a.mp3", b"ID3\x03\x00garbage", "audio/mpeg")})
    assert r.status_code == 422
    r = client.post("/calls/x/analyze-audio", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 422


def test_supervisor_dispatch_gate(client):
    """Dispatch requires valid supervisor token and Critical Risk."""
    res1 = client.post("/calls/call-disp/dispatch/police", json={})
    assert res1.status_code == 401

    res2 = client.post(
        "/calls/call-disp/dispatch/police",
        json={},
        headers={"X-Supervisor-Token": "demo-supervisor-token"},
    )
    assert res2.status_code == 409
