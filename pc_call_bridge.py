"""
Phone Link call bridge: put an ordinary phone call on the counselor dashboard
without any telephony provider account.

How it works
------------
Windows Phone Link pairs your phone with this PC over Bluetooth. When a call on the
phone is answered in Phone Link, the caller's voice plays through the PC speakers.
This script captures exactly that output (WASAPI loopback), converts it to 16 kHz
mono PCM16 and streams it to the RTSAM server like any other call. The call appears
in the dashboard call queue by itself, with live transcript, SVI and dispatch.

Only the CALLER is captured: the counselor's own voice goes from the PC microphone
to the phone and is never played on the speakers, so it is not analysed.

    python run_server.py                          # window 1
    python pc_call_bridge.py                      # window 2, then answer the call in Phone Link
    python pc_call_bridge.py --caller "+91 98765 43210" --consent yes
    python pc_call_bridge.py --list-devices       # pick a different speaker/headset
    python pc_call_bridge.py --device 12

Mute other sounds on the PC during the call: everything the speakers play is captured.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
import re
import sys
import threading
import time

import numpy as np
from scipy.signal import firwin, lfilter, lfilter_zi

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

TARGET_SR = 16000
FRAME_SECONDS = 0.25          # same framing as the phone page
CHANNEL = "Phone call · Phone Link"
CONSENT_NOTICE = (
    "This call may be analysed by an AI assistant to help the counselor respond faster. "
    "Audio is not stored. Do you agree? You can say no and still speak to the counselor."
)


# ---------------------------------------------------------------------------
# Signal processing (pure functions / classes, unit tested in test_bridge.py)
# ---------------------------------------------------------------------------
def to_mono_float(raw: bytes, channels: int, fmt: str = "int16") -> np.ndarray:
    """Interleaved PCM bytes -> mono float32 in [-1, 1]."""
    if fmt == "float32":
        x = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    else:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        usable = len(x) - len(x) % channels
        x = x[:usable].reshape(-1, channels).mean(axis=1)
    return x


class StreamResampler:
    """Stateful anti-aliased resampler for a continuous stream of chunks.

    Resampling every callback buffer on its own produces clicks at chunk edges,
    which corrupt jitter/shimmer. The low-pass filter state and the fractional
    read position are carried across chunks, so output is continuous.
    """

    def __init__(self, src_rate: int, dst_rate: int = TARGET_SR):
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.step = self.src_rate / self.dst_rate
        if self.src_rate > self.dst_rate:
            cutoff = 0.45 * self.dst_rate  # 7.2 kHz for 16 kHz output
            self.taps = firwin(63, cutoff, fs=self.src_rate)
            self.zi = lfilter_zi(self.taps, 1.0) * 0.0
        else:
            self.taps = None
            self.zi = None
        self.prev = 0.0      # last input sample of the previous chunk
        self.pos = 1.0       # next output position, in indices of [prev] + chunk

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.size == 0:
            return np.zeros(0, dtype=np.float32)
        x = chunk.astype(np.float64)
        if self.taps is not None:
            x, self.zi = lfilter(self.taps, 1.0, x, zi=self.zi)
        buf = np.concatenate(([self.prev], x))
        last = len(buf) - 1
        if self.pos > last:
            self.pos -= last
            self.prev = buf[-1]
            return np.zeros(0, dtype=np.float32)
        positions = np.arange(self.pos, last + 1e-9, self.step)
        out = np.interp(positions, np.arange(len(buf)), buf)
        self.pos = positions[-1] + self.step - last
        self.prev = buf[-1]
        return out.astype(np.float32)


def float_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def mask_caller(number: str | None) -> str:
    """Never send a full phone number to the server: keep the last 4 digits only."""
    if not number:
        return "Phone Link caller"
    digits = re.sub(r"\D", "", number)
    if len(digits) < 5:
        return number.strip()[:40] or "Phone Link caller"
    prefix = "+" if number.strip().startswith("+") else ""
    return prefix + "•" * (len(digits) - 4) + digits[-4:]


def hello_message(caller: str | None) -> dict:
    return {
        "type": "hello",
        "device": "Phone Link bridge (PC loopback)",
        "sample_rate": TARGET_SR,
        "channel": CHANNEL,
        "caller": mask_caller(caller),
    }


class RealtimePacer:
    """WASAPI loopback delivers NO data while the speakers are silent (e.g. the caller
    pauses). Pad with digital silence so the server sees a continuous real-time stream
    and pauses keep their real length."""

    def __init__(self, sr: int = TARGET_SR, slack_seconds: float = 0.5):
        self.sr = sr
        self.slack = slack_seconds
        self.start = None
        self.sent = 0

    def pad_needed(self, produced: int, now: float) -> int:
        if self.start is None:
            self.start = now
        due = int((now - self.start - self.slack) * self.sr)
        missing = due - (self.sent + produced)
        return max(0, missing)

    def account(self, n: int) -> None:
        self.sent += n


# ---------------------------------------------------------------------------
# Audio capture
# ---------------------------------------------------------------------------
def _pyaudio():
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        sys.exit("PyAudioWPatch is required for loopback capture:  pip install PyAudioWPatch")
    return pyaudio


def list_devices() -> None:
    pyaudio = _pyaudio()
    p = pyaudio.PyAudio()
    try:
        default = p.get_default_wasapi_loopback()
        print("Speaker outputs that can be captured (loopback):")
        for d in p.get_loopback_device_info_generator():
            mark = "  <- default" if d["index"] == default["index"] else ""
            print(f"  [{d['index']}] {d['name']}  ({int(d['defaultSampleRate'])} Hz, {d['maxInputChannels']} ch){mark}")
    finally:
        p.terminate()


class LoopbackCapture:
    def __init__(self, device_index: int | None = None):
        self.pyaudio = _pyaudio()
        self.p = self.pyaudio.PyAudio()
        if device_index is None:
            self.device = self.p.get_default_wasapi_loopback()
        else:
            self.device = self.p.get_device_info_by_index(device_index)
            if not self.device.get("isLoopbackDevice"):
                raise SystemExit(f"Device {device_index} is not a loopback device. Use --list-devices.")
        self.rate = int(self.device["defaultSampleRate"])
        self.channels = int(self.device["maxInputChannels"]) or 2
        self.q: "queue.Queue[bytes]" = queue.Queue(maxsize=400)
        self.stream = None

    def _callback(self, in_data, frame_count, time_info, status):
        try:
            self.q.put_nowait(in_data)
        except queue.Full:
            pass
        return (None, self.pyaudio.paContinue)

    def start(self) -> None:
        self.stream = self.p.open(
            format=self.pyaudio.paInt16,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=self.device["index"],
            frames_per_buffer=int(self.rate * 0.05),
            stream_callback=self._callback,
        )
        self.stream.start_stream()

    def drain(self) -> list[bytes]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def close(self) -> None:
        try:
            if self.stream is not None:
                self.stream.stop_stream()
                self.stream.close()
        finally:
            self.p.terminate()


# ---------------------------------------------------------------------------
# Streaming one call
# ---------------------------------------------------------------------------
def _meter(rms: float) -> str:
    level = min(20, int(rms * 200))
    return "█" * level + "·" * (20 - level)


async def stream_call(server: str, call_id: str, caller: str | None, consent: bool,
                      device_index: int | None, stop: threading.Event) -> None:
    import websockets

    from urllib.parse import urlencode

    query = urlencode({"call_id": call_id, "consent": "true" if consent else "false",
                       "channel": CHANNEL, "caller": mask_caller(caller)})
    uri = f"{server}/ws/phone-audio?{query}"
    if not consent:
        async with websockets.connect(uri) as ws:
            try:
                reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                print(f"Caller declined AI analysis. Server: {reply.get('status', reply.get('type'))}")
            except Exception:
                pass
        print("No audio was captured. The dashboard shows this call as NO AI (DPDP).")
        return

    async with websockets.connect(uri, max_size=None) as ws:
        await ws.send(json.dumps(hello_message(caller)))
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        if ready.get("type") != "ready":
            raise SystemExit(f"Server refused the stream: {ready}")
        # Open the audio device only once the server has accepted the call.
        cap = LoopbackCapture(device_index)
        print(f"Capturing: {cap.device['name']} ({cap.rate} Hz, {cap.channels} ch)")
        resampler = StreamResampler(cap.rate)
        pacer = RealtimePacer()
        print(f"LIVE on the dashboard as call '{call_id}'. Press Enter (or Ctrl+C) when the call ends.\n")

        async def read_server():
            windows = 0
            try:
                async for raw in ws:
                    if isinstance(raw, str):
                        msg = json.loads(raw)
                        if msg.get("type") == "ack":
                            windows = msg.get("window_id", windows)
            except Exception:
                pass
            return windows

        reader = asyncio.create_task(read_server())
        cap.start()
        try:
            while not stop.is_set():
                await asyncio.sleep(FRAME_SECONDS)
                chunks = cap.drain()
                audio = resampler.process(
                    np.concatenate([to_mono_float(c, cap.channels) for c in chunks]) if chunks
                    else np.zeros(0, dtype=np.float32)
                )
                pad = pacer.pad_needed(len(audio), time.monotonic())
                if pad:
                    audio = np.concatenate([audio, np.zeros(pad, dtype=np.float32)])
                if audio.size:
                    await ws.send(float_to_pcm16(audio))
                    pacer.account(len(audio))
                rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
                elapsed = time.monotonic() - (pacer.start or time.monotonic())
                print(f"\r  {int(elapsed // 60):02d}:{int(elapsed % 60):02d}  caller level {_meter(rms)}", end="", flush=True)
        finally:
            cap.close()
            print("\nCall ended. Flushing the last words to the server...")
            await asyncio.sleep(1.0)
            await ws.close()
            reader.cancel()


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="ws://127.0.0.1:8000", help="RTSAM server (dashboard port)")
    ap.add_argument("--caller", help="caller's number or label; only the last 4 digits are sent")
    ap.add_argument("--consent", choices=["yes", "no"], help="skip the consent question")
    ap.add_argument("--device", type=int, help="loopback device index (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--max-seconds", type=float, help="end the call automatically after N seconds")
    args = ap.parse_args()

    if args.list_devices:
        list_devices()
        return

    print("=" * 72)
    print(" RTSAM Phone Link bridge")
    print("=" * 72)
    print(" 1. Make sure the phone is connected in Phone Link (Calls enabled).")
    print(" 2. Answer the incoming call in Phone Link on this PC.")
    print(" 3. Read the consent notice to the caller:\n")
    print(f"    \"{CONSENT_NOTICE}\"\n")

    while True:
        consent = args.consent
        while consent not in ("yes", "no"):
            answer = _ask("Did the caller agree to AI analysis? [y/n]: ")
            consent = {"y": "yes", "yes": "yes", "n": "no", "no": "no"}.get(answer)
        call_id = f"pl-{time.strftime('%Y%m%d-%H%M%S')}"
        stop = threading.Event()

        def wait_for_enter():
            try:
                input()
            except EOFError:
                return
            stop.set()

        if consent == "yes":
            threading.Thread(target=wait_for_enter, daemon=True).start()
            if args.max_seconds:
                threading.Timer(args.max_seconds, stop.set).start()
        try:
            asyncio.run(stream_call(args.server, call_id, args.caller, consent == "yes", args.device, stop))
        except KeyboardInterrupt:
            stop.set()
            print("\nStopped.")
            return
        except OSError as exc:
            sys.exit(f"Could not reach the RTSAM server at {args.server}: {exc}. Is run_server.py running?")

        if args.consent is not None:
            return
        if _ask("\nNext call? [y/N]: ") not in ("y", "yes"):
            return


if __name__ == "__main__":
    main()
