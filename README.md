# RTSAM Backend: Live Phone Audio and Multimodal Helpline Triage

A FastAPI backend and counselor dashboard for crisis-helpline triage. It works on **live audio streamed from a phone**:

- **Live phone link**: the phone opens a web page (scan a QR code on the dashboard), the caller gives consent, and the phone's microphone streams to the server over a secure WebSocket. There is no app to install.
- **Real-time ASR**: `faster-whisper` (CUDA float16, or CPU int8 as a fallback). It uses Silero VAD and a dead-air gate so silence doesn't produce hallucinated text.
- **Acoustic paralinguistics**: openSMILE eGeMAPSv02 gives F0 (in Hz), jitter, shimmer and HNR for every 3-second window.
- **Sigmoid late-fusion SVI**: deterministic hard overrides (δ_critical = 0.50) for weapons and violence, suicidal ideation, or P(panic) > 0.80. A model-only P(suicide) score needs corroborating language before it can force CRITICAL.
- **DPDP Act 2023 consent gate**: if the caller declines on the phone, no audio is ingested and the dashboard is told to route the call to the unassisted queue.
- **Ephemeral RAM isolation**: audio lives only in memory and is purged when the device disconnects.
- **Hash-chained audit ledger**: tamper-evident SHA-256 chain, verified live on the dashboard.

> The scripted demo mode (`call_script.py`, `rstam_counselor_dashboard.jsx`) has been **removed**. Every value on the dashboard now comes from real audio.

---

## 1. Install

```powershell
pip install -r requirements.txt
# Optional, NVIDIA GPU: install the CUDA build of PyTorch
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

The first start downloads the Whisper model (`base` on CPU, `small` on GPU) and `gohjiayi/suicidal-bert` from Hugging Face.

## 2. Run

```powershell
python run_server.py
```

This starts one process with two listeners that share the same live state:

| URL | Who uses it |
|---|---|
| `http://localhost:8000/dashboard` | Counselor dashboard on this PC |
| `https://<PC-LAN-IP>:8443/phone?call_id=live-call-01` | The phone (shown as a QR code on the dashboard) |

On first run, a self-signed certificate for this PC's LAN IP is generated in `certs/`. HTTPS is required because mobile browsers only allow microphone access on secure pages.

## 3. Connect the phone

1. Put the phone and the PC on the **same Wi-Fi** (or connect the PC to the phone's hotspot).
2. Open the dashboard and **scan the QR code** with the phone camera.
3. The phone shows a certificate warning once. Tap **Advanced → Proceed** (Chrome) or **Show Details → visit this website** (Safari).
4. Tick the consent box and tap **Start live audio**. The dashboard shows "Streaming from Android phone / iPhone", a live level meter, and then a transcript and SVI every ~3 seconds.

No phone? Use **"Use this PC's microphone"** on the dashboard, or replay a recording:

```powershell
python demo_client.py path\to\recording.m4a
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| Phone can't open the page | Allow Python through Windows Firewall on **private** networks. Run PowerShell as Administrator: `netsh advfirewall firewall add rule name="RTSAM 8443" dir=in action=allow protocol=TCP localport=8443` |
| "Microphone needs a secure page" | Use the `https://…:8443` address, not `http://…:8000` |
| Phone on mobile data or another network | Run a tunnel (e.g. `cloudflared tunnel --url http://localhost:8000`) and start with `$env:RTSAM_PUBLIC_URL="https://<tunnel-url>"`. The QR code then uses the tunnel URL |
| `OMP: Error #15 … libiomp5md.dll` in your own scripts | Anaconda MKL clash. Set `$env:KMP_DUPLICATE_LIB_OK="TRUE"` for that script (the server itself is not affected) |
| Analysis lags on a slow CPU | `$env:RTSAM_WHISPER_MODEL="tiny"`. If inference falls behind, the oldest windows are dropped so latency stays bounded |

Environment variables: `RTSAM_HTTP_PORT` (8000), `RTSAM_HTTPS_PORT` (8443), `RTSAM_HOST` (0.0.0.0), `RTSAM_WHISPER_MODEL`, `RTSAM_PUBLIC_URL`, `RTSAM_SUPERVISOR_TOKEN`.

---

## 4. Architecture

```
 Phone browser (/phone)                       Counselor dashboard (/dashboard)
  getUserMedia → AudioWorklet                   ▲  session status, mic level,
  (resample to 16 kHz PCM16, 250 ms frames)     │  telemetry every 3 s
        │  wss://…:8443/ws/phone-audio          │  ws://…/ws/live-call
        ▼                                       │
  CallSession (live_session.py) ── 3 s windows, 0.5 s overlap ──┐
        │  worker thread (event loop never blocks)               │
        ▼                                                        │
  openSMILE features → faster-whisper ASR → text classifier → SVI fusion + EMA
        └──────────────── audit ledger (hash chain) ─────────────┘
```

### WebSocket contracts

**`/ws/phone-audio?call_id=…&consent=true`** (phone → server)
1. Text frame: `{"type":"hello","device":"Android phone","sample_rate":16000}`
2. Binary frames: little-endian int16 mono PCM at 16 kHz
3. The server replies `{"type":"ready"}`, then `{"type":"ack","window_id":n}` per analysed window.
4. With `consent=false`, the server returns `UNASSISTED_QUEUE_ROUTED`, ingests nothing, and notifies the dashboard.

**`/ws/live-call?call_id=…&consent=true`** (server → dashboard)
- `{"type":"session", "phone_connected":…, "models_ready":…, …}` when the call state changes
- `{"type":"level","rms":…}` about 4 times a second while audio flows
- the telemetry payload for every window:

```json
{
  "window_id": 3,
  "source": "phone",
  "timestamp": 1764600000.0,
  "svi_metrics": {"score": 99, "raw_score": 99.3, "category": "CRITICAL_RISK", "primary_trigger": "Active Attack & Violence Threat"},
  "acoustic_telemetry": {"pitch_f0_mean": 190.1, "jitter": 0.0075, "shimmer_db": 0.51, "hnr_db": 3.7, "speech_rate_wpm": 142.0, "acoustic_score": 0.21, "rms": 0.08},
  "nlp_telemetry": {"transcript": "They have a knife.", "p_suicide": 0.01, "p_panic": 0.92},
  "engine_flags": {"bpab": "…", "asd_nse": "Nominal", "slp_akg": "Civil Rights Violation Flagged", "nc_acsm": "Stealth Mode Standby"},
  "system_actions": {"supervisor_barge_in": true, "atss_timer_active": true, "atss_seconds_remaining": 22, "witness_protection_prefilled": true, "police_112_dispatch_ready": true}
}
```

### HTTP endpoints
- `GET /health`: model readiness, Whisper model and device, CUDA availability
- `GET /api/connect-info?call_id=…`: phone URLs for the QR code
- `POST /calls/{call_id}/analyze-audio`: upload a recording (wav, mp3, m4a, ogg, flac, webm, opus). The result is also pushed to the dashboard
- `GET /calls/{call_id}/audit`: hash-chained ledger and `chain_valid`
- `GET /calls/{call_id}/state`: last telemetry and session status
- `POST /calls/{call_id}/dispatch/{police|witness-protection}`: human-in-the-loop gate (`X-Supervisor-Token`, CRITICAL_RISK only)

---

## 5. Tests

```powershell
python -m pytest -v
```

23 tests cover:
- SVI fusion maths and the hard overrides
- EMA smoothing and the acoustic score bounds
- 3 s / 0.5 s window slicing
- the phone → dashboard live contract end to end
- the DPDP gate on both sockets
- sample-rate validation
- uploads in wav, m4a and garbage input
- the dispatch gate
- lexicon false-positive regressions
- pitch reported in Hz
- the suicide-model corroboration gate
- overlap de-duplication

See [`ERRORS_AND_FIXES.md`](ERRORS_AND_FIXES.md) for the full error audit of this release.
