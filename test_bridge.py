"""
Tests for the Phone Link bridge (pc_call_bridge.py): the audio conversion it applies to
PC loopback audio, and that a bridged call shows up in the counselor's call queue.
No audio hardware is needed.
"""
import json
import os

os.environ.setdefault("RTSAM_SKIP_WARMUP", "1")

import numpy as np
import pytest
from starlette.testclient import TestClient

import pc_call_bridge as bridge
from main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _peak_hz(y: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(y))
    return np.argmax(spec) * sr / len(y)


@pytest.mark.parametrize("src_rate", [48000, 44100, 16000])
def test_resampler_is_continuous_and_keeps_pitch(src_rate):
    rs = bridge.StreamResampler(src_rate)
    x = 0.5 * np.sin(2 * np.pi * 220 * np.arange(src_rate * 2) / src_rate).astype(np.float32)
    block = int(src_rate * 0.01)  # 10 ms callback buffers, deliberately awkward sizes
    y = np.concatenate([rs.process(x[i:i + block]) for i in range(0, len(x), block)])
    assert abs(len(y) - 2 * bridge.TARGET_SR) <= 2
    steady = y[2000:]
    assert abs(_peak_hz(steady, bridge.TARGET_SR) - 220) < 2
    # No clicks at chunk edges: sample-to-sample steps stay those of a smooth 220 Hz sine.
    max_step = 0.5 * 2 * np.pi * 220 / bridge.TARGET_SR
    assert np.abs(np.diff(steady)).max() < max_step * 1.1


def test_resampler_rejects_ultrasonic_content():
    rs = bridge.StreamResampler(48000)
    x = 0.5 * np.sin(2 * np.pi * 12000 * np.arange(48000) / 48000)  # would alias to 4 kHz
    y = rs.process(x)
    assert np.sqrt(np.mean(y[500:] ** 2)) < 0.02


def test_stereo_int16_downmix():
    left = np.full(4, 16384, dtype="<i2")
    right = np.zeros(4, dtype="<i2")
    raw = np.column_stack([left, right]).ravel().tobytes()
    mono = bridge.to_mono_float(raw, channels=2)
    assert mono.shape == (4,)
    assert np.allclose(mono, 0.25)


def test_pacer_fills_silent_gaps():
    pacer = bridge.RealtimePacer(slack_seconds=0.5)
    assert pacer.pad_needed(0, now=100.0) == 0      # first tick starts the clock
    pacer.account(0)
    # 3 s later and nothing produced (loopback is silent): 2.5 s of silence is owed.
    assert pacer.pad_needed(0, now=103.0) == int(2.5 * bridge.TARGET_SR)
    pacer.account(int(2.5 * bridge.TARGET_SR))
    assert pacer.pad_needed(4000, now=103.25) == 0  # real audio arriving: no padding


def test_caller_number_is_masked_before_sending():
    hello = bridge.hello_message("+91 98123 45678")
    assert hello["caller"] == "+" + "•" * 8 + "5678"
    assert "98123" not in json.dumps(hello)
    assert bridge.hello_message(None)["caller"] == "Phone Link caller"
    assert hello["channel"] == bridge.CHANNEL


def _tone_pcm16(seconds: float) -> bytes:
    t = np.arange(int(bridge.TARGET_SR * seconds)) / bridge.TARGET_SR
    return bridge.float_to_pcm16(0.3 * np.sin(2 * np.pi * 190 * t))


def test_bridged_call_appears_in_call_queue(client):
    call_id = "pl-test-queue"
    with client.websocket_connect(f"/ws/phone-audio?call_id={call_id}&consent=true") as ws:
        ws.send_text(json.dumps(bridge.hello_message("+919812345678")))
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(_tone_pcm16(0.5))
        calls = {c["call_id"]: c for c in client.get("/api/calls").json()["calls"]}
        assert calls[call_id]["state"] == "live"
        assert calls[call_id]["channel"] == bridge.CHANNEL
        assert calls[call_id]["caller"].endswith("5678")
        assert "98123" not in calls[call_id]["caller"]


def test_server_masks_a_raw_number_from_any_device(client):
    call_id = "pl-test-mask"
    with client.websocket_connect(f"/ws/phone-audio?call_id={call_id}&consent=true") as ws:
        ws.send_text(json.dumps({"type": "hello", "sample_rate": 16000,
                                 "channel": "Phone call · Phone Link", "caller": "+919812345678"}))
        assert ws.receive_json()["type"] == "ready"
        calls = {c["call_id"]: c for c in client.get("/api/calls").json()["calls"]}
        assert calls[call_id]["caller"] == "+" + "•" * 8 + "5678"


def test_declined_bridged_call_keeps_its_labels(client):
    from urllib.parse import urlencode
    q = urlencode({"call_id": "pl-test-decline", "consent": "false",
                   "channel": bridge.CHANNEL, "caller": bridge.mask_caller("+919812345678")})
    with client.websocket_connect(f"/ws/phone-audio?{q}") as ws:
        assert ws.receive_json()["type"] == "consent_withheld"
    calls = {c["call_id"]: c for c in client.get("/api/calls").json()["calls"]}
    assert calls["pl-test-decline"]["state"] == "unassisted"
    assert calls["pl-test-decline"]["channel"] == bridge.CHANNEL
    assert calls["pl-test-decline"]["caller"].endswith("5678")
