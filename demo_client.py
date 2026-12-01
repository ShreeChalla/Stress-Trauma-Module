"""
Phone simulator + terminal monitor for the live pipeline.

Streams an audio file (any format: wav/mp3/m4a/...) to /ws/phone-audio in real time,
exactly as the phone page does (16 kHz mono PCM16, 250 ms frames), and prints the
telemetry the counselor dashboard receives on /ws/live-call.

    python demo_client.py path/to/recording.wav
    python demo_client.py path/to/recording.m4a --server ws://192.168.1.6:8000 --fast

Use this to test without a phone. With no file, a synthetic voice-like tone is sent.
"""
import argparse
import asyncio
import json
import sys

import numpy as np
import websockets

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SR = 16000
FRAME = SR // 4  # 250 ms


def load_pcm16(path: str | None, seconds: float) -> bytes:
    if path:
        from audio_features import load_audio_array
        audio, _ = load_audio_array(path, target_sr=SR)
    else:
        t = np.arange(int(SR * seconds)) / SR
        f0 = 180 + 25 * np.sin(2 * np.pi * 0.7 * t)
        audio = 0.25 * np.sin(2 * np.pi * np.cumsum(f0) / SR) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype("<i2").tobytes()


async def stream_phone(server: str, call_id: str, pcm: bytes, realtime: bool):
    uri = f"{server}/ws/phone-audio?call_id={call_id}&consent=true"
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({"type": "hello", "device": "demo_client.py simulator", "sample_rate": SR}))
        step = FRAME * 2
        for i in range(0, len(pcm), step):
            await ws.send(pcm[i:i + step])
            await asyncio.sleep(0.25 if realtime else 0.02)
        # Give the server time to finish the last windows before hanging up.
        await asyncio.sleep(8)


async def monitor(server: str, call_id: str, stop: asyncio.Event):
    uri = f"{server}/ws/live-call?call_id={call_id}&consent=true"
    async with websockets.connect(uri) as ws:
        while not stop.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            msg = json.loads(raw)
            if msg.get("type") == "session":
                print(f"[session] phone_connected={msg['phone_connected']} models_ready={msg['models_ready']} "
                      f"whisper={msg.get('whisper_model')}@{msg.get('whisper_device')}")
            elif "svi_metrics" in msg:
                svi, ac, nlp = msg["svi_metrics"], msg["acoustic_telemetry"], msg["nlp_telemetry"]
                print("=" * 72)
                print(f"[WINDOW #{msg['window_id']}] SVI {svi['score']} {svi['category']} | {svi['primary_trigger']}")
                print(f"  transcript: \"{nlp['transcript']}\"")
                print(f"  F0={ac['pitch_f0_mean']}Hz jitter={ac['jitter']} shimmer={ac['shimmer_db']}dB "
                      f"HNR={ac['hnr_db']}dB | P(suicide)={nlp['p_suicide']} P(panic)={nlp['p_panic']}")
                print(f"  flags: {msg['engine_flags']['bpab']} | {msg['engine_flags']['slp_akg']}")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="?", help="audio file to stream (default: synthetic tone)")
    ap.add_argument("--server", default="ws://127.0.0.1:8000")
    ap.add_argument("--call-id", default="live-call-01")
    ap.add_argument("--seconds", type=float, default=12.0, help="length of synthetic audio")
    ap.add_argument("--fast", action="store_true", help="send faster than real time")
    args = ap.parse_args()

    pcm = load_pcm16(args.audio, args.seconds)
    print(f">>> Streaming {len(pcm) / 2 / SR:.1f}s of audio to {args.server} as call '{args.call_id}'")
    stop = asyncio.Event()
    mon = asyncio.create_task(monitor(args.server, args.call_id, stop))
    await asyncio.sleep(0.5)
    await stream_phone(args.server, args.call_id, pcm, realtime=not args.fast)
    stop.set()
    await mon


if __name__ == "__main__":
    asyncio.run(main())
