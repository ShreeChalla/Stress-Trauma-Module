# RTSAM Backend: Live Phone Call Triage

A FastAPI backend and counselor dashboard for crisis-helpline triage. It works on **live phone calls**:

- **Your own phone, no account (Phone Link bridge)**: answer a normal call on the PC through Windows Phone Link, and `pc_call_bridge.py` streams the caller's voice to the dashboard.
- **Dial-in helpline number**: a caller dials an ordinary phone number from any phone (no app, web page or QR code). Twilio or Exotel answers, plays a consent prompt ("press 1"), and streams the call audio to the server. The call **appears on the counselor dashboard by itself**. Optionally, the call is also bridged to a counselor's phone so a human talks to the caller while the AI listens. Setup: **[TELEPHONY_SETUP.md](TELEPHONY_SETUP.md)**.
- **Counselor-only dashboard**: shows the incoming call queue, live transcript, SVI, voice biomarkers, guidance and the dispatch gate. Callers never see any of it.
- **Real-time ASR**: `faster-whisper` (CUDA float16, or CPU int8 as a fallback). It uses Silero VAD and a dead-air gate so silence doesn't produce hallucinated text.
- **Acoustic paralinguistics**: openSMILE eGeMAPSv02 gives F0 (in Hz), jitter, shimmer and HNR for every 3-second window.
- **Neural stress classifier (PyTorch StressMLP)**: trained by `train_cnn.py` on 10 acoustic features, loaded by `stress_model_inference.py`, and blended 50/50 with the rule-based acoustic score. The app runs without it until a model is trained (see [CNN_Training_Documentation.md](CNN_Training_Documentation.md)).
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

This starts one process with three listeners that share the same live call state:

| URL | Who uses it | Exposure |
|---|---|---|
| `http://localhost:8000/dashboard` | Counselor dashboard | private (this PC / LAN) |
| `http://127.0.0.1:8001/telephony/*` | Twilio / Exotel webhooks and call audio | **the only port you tunnel to the internet** |
| `https://<PC-LAN-IP>:8443/phone` | Optional browser test device | same Wi-Fi only |

## 3. Receive phone calls

Follow **[TELEPHONY_SETUP.md](TELEPHONY_SETUP.md)**: get a number, run `cloudflared tunnel --url http://localhost:8001`, and set the webhook. From then on, anyone who dials the number appears on the dashboard automatically.

**No provider account? Use your own phone with the Phone Link bridge.** Pair your phone with this PC in Windows Phone Link, answer an incoming call on the PC, and run:

```powershell
python pc_call_bridge.py
```

The caller's voice (played on the PC speakers) is captured and the call appears on the dashboard automatically. Setup is in [TELEPHONY_SETUP.md, Option 0](TELEPHONY_SETUP.md#option-0-phone-link-bridge-no-account-no-cost).

**No phone number yet?** Simulate an incoming call. It uses exactly the same protocol as Twilio:

```powershell
python simulate_call.py path\to\caller.wav
python simulate_call.py --decline
```

The first command is a caller who presses 1. The second is a caller who presses 2, which means no AI (DPDP).

**Test inputs (Recordings & Test Input tab):** stream a smartphone's microphone over Wi-Fi (QR code, browser page; accept the self-signed certificate once), use this PC's microphone, or upload a recording.

### Troubleshooting

| Symptom | Fix |
|---|---|
| Calls don't appear | Check that the Twilio webhook URL matches the current tunnel URL plus `/telephony/twilio/voice`, and that `RTSAM_TELEPHONY_PUBLIC_URL` is set to the same tunnel URL |
| Twilio webhook gets 403 | `TWILIO_AUTH_TOKEN` is wrong, or `RTSAM_TELEPHONY_PUBLIC_URL` differs from the URL configured in Twilio |
| Test phone can't open the page | Allow Python through Windows Firewall on **private** networks. Run PowerShell as Administrator: `netsh advfirewall firewall add rule name="RTSAM 8443" dir=in action=allow protocol=TCP localport=8443` |
| "Microphone needs a secure page" | Use the `https://…:8443` address, not `http://…:8000` |
| Phone on mobile data or another network | Run a tunnel (e.g. `cloudflared tunnel --url http://localhost:8000`) and start with `$env:RTSAM_PUBLIC_URL="https://<tunnel-url>"`. The QR code then uses the tunnel URL |
| `OMP: Error #15 … libiomp5md.dll` in your own scripts | Anaconda MKL clash. Set `$env:KMP_DUPLICATE_LIB_OK="TRUE"` for that script (the server itself is not affected) |
| Analysis lags on a slow CPU | `$env:RTSAM_WHISPER_MODEL="tiny"`. If inference falls behind, the oldest windows are dropped so latency stays bounded |

Environment variables:
- **Telephony:** `RTSAM_TELEPHONY_PUBLIC_URL`, `TWILIO_AUTH_TOKEN`, `RTSAM_HELPLINE_NUMBER`, `RTSAM_COUNSELOR_NUMBER`, `RTSAM_EXOTEL_TOKEN`, `RTSAM_TELEPHONY_PORT` (8001), `RTSAM_TTS_VOICE`, `RTSAM_TTS_LANGUAGE`
- **Server and models:** `RTSAM_HTTP_PORT` (8000), `RTSAM_HTTPS_PORT` (8443), `RTSAM_HOST`, `RTSAM_WHISPER_MODEL`, `RTSAM_PUBLIC_URL`, `RTSAM_SUPERVISOR_TOKEN`, `RTSAM_STRESS_MODEL_DIR`, `RTSAM_MAX_UPLOAD_MB` (50)

---

## 4. Architecture

Phone calls: caller → Twilio/Exotel → `/telephony/*/stream` (8 kHz μ-law/PCM → stateful 2× upsampler → 16 kHz) → the same `CallSession` pipeline as below. The dashboard subscribes to `/ws/calls` (call queue) and `/ws/live-call?call_id=…` (the open call).

Browser test device:
```
 Phone browser (/phone)                       Counselor dashboard (/dashboard)
  getUserMedia → AudioWorklet                   ▲  session status, mic level,
  (resample to 16 kHz PCM16, 250 ms frames)     │  telemetry every 3 s
        │  wss://…:8443/ws/phone-audio          │  ws://…/ws/live-call
        ▼                                       │
  CallSession (live_session.py) ── 3 s windows, 0.5 s overlap ──┐
        │  worker thread (event loop never blocks)               │
        ▼                                                        │
  openSMILE features (+ StressMLP) → faster-whisper ASR → text classifier → SVI fusion + EMA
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

67 tests (`test_pipeline.py`, `test_api.py`, `test_telephony.py`, `test_bridge.py`, `test_hardening.py`, `test_stress_model.py`) cover:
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
- telephony: the consent IVR in TwiML, Twilio signature checks, stream-token rejection, μ-law and upsampling accuracy, a dial-in call auto-appearing on the dashboard, Exotel streams, and no phantom calls
- StressMLP: both model file formats written by `train_cnn.py`, fallback without a model, identical feature vectors for training and live inference
- hardening: malformed frames, invalid call ids, webhooks absent from the LAN port, abandoned calls expiring, upload size limit, uploads scored independently
- Phone Link bridge: continuous resampling (48/44.1/16 kHz), anti-aliasing, silence padding, caller masking, and the bridged call appearing in the call queue

See [`ERRORS_AND_FIXES.md`](ERRORS_AND_FIXES.md) for the full error audit of this release.
