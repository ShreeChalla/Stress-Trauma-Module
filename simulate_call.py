"""
Simulate an incoming phone call exactly as Twilio delivers it - no Twilio account needed.

    python simulate_call.py recording.wav                 # caller presses 1 (consent)
    python simulate_call.py recording.m4a --from +919812345678
    python simulate_call.py --decline                      # caller presses 2 (no AI)

What it does (same wire protocol as Twilio):
  1. POST /telephony/twilio/voice    (CallSid, From, To)        -> reads <Gather action=...>
  2. POST /telephony/twilio/consent  (Digits=1|2)               -> reads <Stream url> + parameters
  3. WS   <stream url>: connected, start, media (20 ms 8 kHz mu-law frames, real time), stop

Open the counselor dashboard while it runs: the call appears in "Incoming Calls" by itself.
"""
import argparse
import asyncio
import base64
import json
import secrets
import sys
import xml.etree.ElementTree as ET

import httpx
import numpy as np
import scipy.signal
import websockets

from telephony import ulaw_encode

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def load_8k_pcm16(path: str | None) -> np.ndarray:
    if path:
        from audio_features import load_audio_array
        audio16k, _ = load_audio_array(path, target_sr=16000)
    else:
        t = np.arange(16000 * 10) / 16000
        audio16k = 0.25 * np.sin(2 * np.pi * np.cumsum(190 + 20 * np.sin(2 * np.pi * 0.6 * t)) / 16000)
    audio8k = scipy.signal.resample_poly(audio16k, 1, 2)  # phone network bandwidth
    return (np.clip(audio8k, -1, 1) * 32767).astype(np.int16)


async def run(args):
    call_sid = "CA" + secrets.token_hex(16)
    form = {"CallSid": call_sid, "From": args.from_number, "To": args.to_number, "AccountSid": "ACsimulated"}
    async with httpx.AsyncClient(timeout=30) as http:
        r = await http.post(f"{args.server}/telephony/twilio/voice", data=form)
        r.raise_for_status()
        gather = ET.fromstring(r.text).find("Gather")
        print(f"[ivr] {gather.find('Say').text}")
        digit = "2" if args.decline else "1"
        print(f"[caller] presses {digit}")
        r = await http.post(gather.get("action"), data={**form, "Digits": digit})
        r.raise_for_status()
        root = ET.fromstring(r.text)

    stream = root.find("Start/Stream")
    if stream is None:
        print("[ivr] no AI stream started (caller declined) - routed to counselor without AI")
        return
    params = {p.get("name"): p.get("value") for p in stream.findall("Parameter")}
    pcm = load_8k_pcm16(args.audio)
    print(f"[call] {call_sid} -> streaming {len(pcm) / 8000:.1f}s of caller audio to {stream.get('url')}")

    async with websockets.connect(stream.get("url")) as ws:
        stream_sid = "MZ" + secrets.token_hex(16)
        await ws.send(json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}))
        await ws.send(json.dumps({
            "event": "start", "sequenceNumber": "1", "streamSid": stream_sid,
            "start": {"accountSid": "ACsimulated", "streamSid": stream_sid, "callSid": call_sid,
                      "tracks": ["inbound"], "customParameters": params,
                      "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}},
        }))
        frame = 160  # 20 ms at 8 kHz
        for i, off in enumerate(range(0, len(pcm), frame)):
            payload = base64.b64encode(ulaw_encode(pcm[off:off + frame])).decode()
            await ws.send(json.dumps({"event": "media", "sequenceNumber": str(i + 2), "streamSid": stream_sid,
                                      "media": {"track": "inbound", "chunk": str(i + 1),
                                                "timestamp": str(i * 20), "payload": payload}}))
            await asyncio.sleep(0.02 if not args.fast else 0.002)
        await asyncio.sleep(args.hold)
        await ws.send(json.dumps({"event": "stop", "streamSid": stream_sid, "stop": {"callSid": call_sid}}))
    print("[call] caller hung up")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="?", help="caller audio (wav/mp3/m4a...); default: synthetic voice tone")
    ap.add_argument("--server", default="http://127.0.0.1:8001", help="telephony ingress base URL")
    ap.add_argument("--from", dest="from_number", default="+919812345678")
    ap.add_argument("--to", dest="to_number", default="+918000000000")
    ap.add_argument("--decline", action="store_true", help="caller presses 2 (withholds AI consent)")
    ap.add_argument("--fast", action="store_true", help="send faster than real time")
    ap.add_argument("--hold", type=float, default=4.0, help="seconds of silence before hanging up")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
