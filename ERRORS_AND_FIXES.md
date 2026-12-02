# RTSAM: Error Audit and Fixes

**Date:** 2026-12-01 · **Environment:** Windows 11, Python 3.13 (Anaconda), CPU only (no CUDA GPU)

**Method:**
- ran the original test suite
- launched the original server and probed every endpoint, including real-audio mode and an invalid upload
- opened the dashboard in a browser and read the console
- after the changes, streamed real speech end to end (calm, suicidal-distress and violent-attack recordings)

## A. Errors found in the original prototype

| # | Where | Error / symptom | Severity | Fix |
|---|---|---|---|---|
| 1 | `dashboard.html`, `AuditHistory` | Opening **Audit Ledger** crashed the whole app with a blank page: `TypeError: e.timestamp.split is not a function`. The timestamp is a float, not a string | Crash | Timestamps are formatted with `fmtClock()` |
| 2 | `dashboard.html` | Hardcoded `http://127.0.0.1:8000` / `ws://127.0.0.1:8000`, so the dashboard failed when opened from any other host, the LAN IP or HTTPS | Blocker for phone use | All URLs are same-origin (`location.origin`, `ws`/`wss` chosen by protocol) |
| 3 | `main.py`, `/ws/live-call` `mode=real` | Whisper, BERT and openSMILE ran **on the event loop**: the first connection stalled about 19 s and every other client froze during inference | Major | All inference runs in a worker thread (`asyncio.to_thread`). Models are warmed up in the background at start-up |
| 4 | `main.py`, real mode | `ws.receive()` returns a disconnect *message*, not an exception, so the loop kept calling `receive()` after the client left (RuntimeError, leaked loop) | Major | Disconnect messages are handled explicitly |
| 5 | `main.py`, real mode | Only one window processed per incoming message, so the buffer grew without bound and latency grew. With no audio it processed 3 s of zeros every tick | Major | Bounded window queue with drop-oldest. No synthetic zero windows |
| 6 | `audio_features.py` | openSMILE F0 is in **semitones**, but was reported as Hz (a 200 Hz voice showed "34 Hz") | Wrong data | Converted to Hz: `27.5·2^(st/12)`. Regression test added |
| 7 | `audio_features.py` | openSMILE jitter (a fraction) went into an A(t) formula calibrated on percent, so jitter was under-weighted about 100× | Wrong data | Scaled ×100, consistent with the librosa path |
| 8 | `/calls/{id}/analyze-audio` | m4a, webm, opus and aac uploads failed with `Format not recognised` (libsndfile) | Major (phone recordings are m4a) | PyAV/FFmpeg decoding fallback |
| 9 | `faster_whisper.audio.decode_audio` with PyAV 19 | `open() got an unexpected keyword argument 'metadata_errors'`: a library-version incompatibility in the installed environment | Major | Own PyAV decoder (`_decode_with_pyav`) that works on all PyAV versions |
| 10 | `dashboard.html` vs `svi_engine.py` | Band thresholds disagreed: the dashboard put Critical at 76 or above, the backend at 81 | Inconsistency | The dashboard uses 81 / 51 / 26 |
| 11 | `dashboard.html` | "Chain: Valid ✓" was hardcoded and ignored `chain_valid` from the API | Misleading | Shows the real chain verification result |
| 12 | `dashboard.html` / `/health` | "CUDA GPU Acceleration (RTX 4050)" was hardcoded, and `/health` always returned `cuda_available: false` | Misleading | Both report the real device, Whisper model and model readiness |
| 13 | `dashboard.html` | `flags.asd_nse.includes(...)` crashed if the field was missing. Dispatch failures were silently ignored | Minor | Guarded. Dispatch errors are shown with the server's reason |
| 14 | `dashboard.html` | Unpinned CDN versions (`react@18`, `@babel/standalone`), which can break without warning | Minor | Pinned `react@18.3.1`, `@babel/standalone@7.26.4` |
| 15 | `svi_engine.py` lexicon | `\bwell\b` and `\bfield\b` flagged "I'm doing **well**" as a civil-rights violation. `"help" in text` matched "help**line**" | False alarms on live speech | Contextual patterns and whole-word matching. Regression test added |
| 16 | `asr_engine.py` | The initial prompt contained trigger words ("threats", "harassment"), so Whisper can hallucinate them on noise and cause false CRITICAL overrides | Risk of false alarms | Neutral prompt, RMS dead-air gate, `condition_on_previous_text=False`, no-speech filtering |
| 17 | `audit_log.py` | `Actor` type excluded `"Compliance"`, which `main.py` uses | Minor | Added `Compliance` and `Device` |
| 18 | `requirements.txt` | `pyaudio` listed but unused (it needs a C build on many systems). `cryptography`, `pytest`, `httpx` and `scikit-learn` were missing | Install friction | Cleaned up |
| 19 | Anaconda environment | `OMP: Error #15 libiomp5md.dll already initialized` when importing torch and transformers in standalone scripts | Environment | Documented workaround (`KMP_DUPLICATE_LIB_OK`). The server is unaffected |

## B. Errors found while integrating live audio (and fixed)

| # | Error | Fix |
|---|---|---|
| 20 | `gohjiayi/suicidal-bert` gave **P(suicide)=0.998 for the ASR fragment "legal aid. I am"**, pushing a calm caller to CRITICAL (reproduced with real speech) | Corroboration gate: a model-only score above 0.8 is capped at 0.6 unless suicidal-ideation language is present. Real distress ("I can't take this anymore") still goes CRITICAL. Unit test added |
| 21 | The 0.5 s window overlap made Whisper repeat words ("…to ask." + "to ask about…") | `dedupe_overlap()` strips the repeated leading words. Unit test added |
| 22 | Phrases split across window boundaries ("kill" \| "myself") were missed | The classifier uses the previous window's transcript as context |
| 23 | The caller's last words (final window under 3 s) were dropped on hang-up | The final 1 s or more is flushed and analysed on disconnect |
| 24 | Race: the text-classifier singleton could load twice if a call arrived during warm-up | Lock around the singleton. Model inference is serialised with locks |
| 25 | Mobile browsers block the microphone on `http://LAN-IP` | `run_server.py` serves HTTPS on :8443 with an auto-generated certificate for the LAN IP (same process, shared state) |

## B2. Phone-number (PSTN) integration: issues found and fixed

| # | Error | Fix |
|---|---|---|
| 26 | The live audio path needed a QR code and a web page on the caller's phone. Real callers can't be expected to do that | Callers now dial a number. Twilio or Exotel streams the call (`telephony.py`), and the call appears on the dashboard automatically (`/ws/calls` call queue) |
| 27 | Telephony audio is 8 kHz μ-law, and the pipeline expects 16 kHz PCM. Resampling each 20 ms frame separately causes clicks that corrupt jitter and shimmer | NumPy G.711 decoder (Python 3.13 removed `audioop`) plus a *stateful* 2× FIR upsampler. Tests check pitch accuracy |
| 28 | Exposing the server to Twilio through a tunnel would also expose the dashboard and crisis transcripts to the internet | Separate telephony-only listener on 127.0.0.1:8001. Only that port is tunnelled (`/dashboard` and `/api/calls` return 404 there) |
| 29 | Forged webhooks or audio injected into calls | `X-Twilio-Signature` check, plus per-call HMAC stream tokens issued in the TwiML |
| 30 | Caller phone numbers shown in clear text | Masked on the dashboard and in the audit ledger (`+••••••••5678`) |
| 31 | A call showed as *ended* between "pressed 1" and the start of the audio stream | New `connecting` state |
| 32 | Merely opening the dashboard for an id created a phantom "CONSENT IVR" call, which also stopped real calls from auto-opening | Only real call activity registers a call. Regression test added |
| 33 | Reopening a finished call showed only its last 3-second window | Per-call transcript history (RAM) is replayed to the dashboard |

## B3. Phone Link bridge (own phone, no provider account)

| # | Issue | Fix |
|---|---|---|
| 34 | Connecting a real phone call needed a Twilio or Exotel account | `pc_call_bridge.py` captures the caller's voice from Windows Phone Link (WASAPI loopback) and streams it through the existing live path |
| 35 | WASAPI loopback delivers **no data** while the speakers are silent, so caller pauses vanished and windows went out of real time | `RealtimePacer` pads the gaps with digital silence |
| 36 | PC audio is 44.1 or 48 kHz stereo. Resampling each callback buffer separately would click | Stateful anti-aliased resampler (FIR state and fractional position carried across buffers). Tests check pitch, continuity and alias rejection |
| 37 | A bridged call would show as "Browser test device" with no caller label | The `hello` frame carries `channel` and `caller`. The number is masked by the bridge **and** again by the server |

## C. Scripted prototype removed
- Deleted `call_script.py` (`SCRIPTED_WINDOWS`, `CALL_SCRIPT`) and `rstam_counselor_dashboard.jsx` (a client-side scripted copy).
- Removed `mode=scripted` and the legacy `/ws/calls/{id}/stream` endpoint that replayed `CALL_SCRIPT`.
- `demo_client.py` now simulates a phone by streaming a real recording through the live path.

## D. Verification after fixes
- `python -m pytest`: **42 passed** (incl. 11 telephony and 9 Phone Link bridge tests)
- Phone Link bridge, real loopback capture: a speech clip played on the laptop speakers was captured, appeared as *Phone call · Phone Link* with a masked caller, and was transcribed ("…I wanted to ask about legal aid. I am doing well today, thank you.", LOW risk)
- Live end-to-end (TTS speech streamed in real time through `/ws/phone-audio`):

| Recording | Result |
|---|---|
| Calm ("…ask about legal aid… doing well today") | LOW (SVI 8 → 11 → 14) |
| Distress ("I can't take this anymore… better off without me") | CRITICAL: *Explicit Suicidal Distress* |
| Violent attack ("they broke our gate… they have a knife") | CRITICAL: *Active Attack & Violence Threat*, plus a civil-rights flag |

- Browser: the phone page's real `MicStreamer` and AudioWorklet path (48 kHz source → 16 kHz PCM16) reached the server. A 210 Hz test signal was measured at 208.95 Hz.
- The dashboard updates live: QR code, level meter, transcripts, gauge, dispatch ratification, and the Audit Ledger with the chain valid. Zero console errors.
- Uploads: mp3, m4a and webm are each analysed correctly. Invalid and empty files return 422.

**Not verifiable from this machine:** an actual physical phone joining over Wi-Fi. The built-in test browser blocks microphone access and refuses self-signed certificates. Section 3 of the README covers that step (certificate prompt, firewall).
