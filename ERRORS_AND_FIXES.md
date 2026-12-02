# RTSAM: Error Audit and Fixes

**Date:** 2026-12-01 (updated 2026-12-02 after merging `main`) · **Environment:** Windows 11, Python 3.13 (Anaconda), CPU only (no CUDA GPU)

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

## B4. Audit after merging the teammate's `main` (StressMLP) into `live-phone-audio`

The merged app was run end to end and every endpoint was probed, including malformed input. Errors found and fixed:

| # | Where | Error | Fix |
|---|---|---|---|
| 38 | `main` branch, `main.py:21` | **Server didn't start**: `ModuleNotFoundError: No module named 'stress_model_inference'` (the module was never committed) | Wrote `stress_model_inference.py`: loads the `train_cnn.py` outputs, falls back cleanly without a model, thread-safe |
| 39 | `extract_dataset_features.py` vs live server | Training features and live features came from two copies of the code, so they could drift | One shared `build_feature_vector()`. Test proves they're identical |
| 40 | `CNN_Training_Documentation.md` | Described a ResNet-50/spectrogram model; the code trains a 10-feature MLP. Referred to the deleted `train_models.py` and to a local `file:///c:/miniProj/...` path | Accurate summary added at the top; broken references fixed. Notes that features must be re-extracted (F0 in Hz, jitter ×100 since fix #6/#7) |
| 41 | `main` branch | A Python virtualenv file (`sys_venv/…/npy_os.h`) was committed | Removed from git; `sys_venv/`, `venv/` and `.venv/` added to `.gitignore` |
| 42 | merge | `main.py` and `dashboard.html` conflicted (StressMLP UI vs live-call UI) | Ported the StressMLP into the live pipeline (`ml_telemetry` on every window and upload) and the neural-classifier row into the dashboard (Overview and Diagnostics). The old hardcoded "Low Stress 14%" placeholder was replaced with a real "Awaiting audio / Model not trained" state |
| 43 | `main.py:173` `/ws/phone-audio` | `hello` with `sample_rate:"abc"` crashed the handler (`ValueError`, close 1011) | Validated; the device gets an error message |
| 44 | `main.py:170` `/ws/phone-audio` | A JSON frame that isn't an object (`[1,2]`) crashed the handler (`AttributeError`) | Ignored |
| 45 | `telephony.py:257` Twilio stream | Non-JSON text crashed the media stream (`JSONDecodeError`). Bad base64 or field types could too | `_parse_event()` / `_b64()` skip malformed frames. The stream is closed cleanly on `stop` |
| 46 | `main.py` | **Security**: the Twilio webhook was also mounted on the LAN dashboard ports (8000/8443). Anyone on the Wi-Fi could inject fake calls; one auto-opened on the dashboard during the probe | Telephony routes exist only on the 127.0.0.1:8001 telephony listener |
| 47 | `telephony.py` | A webhook without `CallSid` created a ghost `tw-unknown` call | 400 for a missing or invalid CallSid (also Exotel `call_sid`) |
| 48 | `live_session.py` | A caller who hung up during the "press 1" prompt stayed *ringing* forever. A call that consented but never streamed stayed *connecting* | Expire after 120 s / 60 s (new **HUNG UP IN IVR** state). A housekeeping task pushes time-based changes to the dashboard |
| 49 | all `call_id` inputs | Any string (5,000 characters, spaces) was accepted, and each viewed id created a session that was never freed | Validated `^[A-Za-z0-9._:-]{1,100}$` (422 or rejected handshake). Idle non-call sessions are pruned after 30 min |
| 50 | `POST /calls/{id}/dispatch/{action}` | Without a JSON body it returned 422 before the supervisor check | Body optional: 401 without a token, 409 unless CRITICAL |
| 51 | `POST /calls/{id}/analyze-audio` | No size limit (an entire upload is read into RAM) | 50 MB limit (`RTSAM_MAX_UPLOAD_MB`), 413 above it |
| 52 | `POST /calls/{id}/analyze-audio` | Uploads shared the call's EMA smoother: a calm recording uploaded after a distress one scored **HIGH 75** instead of LOW 13 | Each recording is scored independently |
| 53 | Phone Link bridge | A call the caller declined showed in the queue as "Browser device / Browser test device" | Channel and masked caller are also sent in the connection URL |
| 54 | Phone Link bridge | The audio device was opened before connecting, so it was left open when the server was unreachable | The device opens only after the server accepts the call |
| 55 | `dashboard.html` header | Showed "00:00 live" for a call that had ended | Shows "call ended" or "waiting for audio" unless audio is connected |

Known and accepted (not errors):
- The browser console warns that the Tailwind CDN and in-browser Babel are for development. That's fine for a prototype; precompile for production.
- `/docs` (Swagger UI) is available on the LAN dashboard port, but not on the public telephony port.
- The server checks Hugging Face for model updates at start-up. Cached models are used if offline.
- **StressMLP trained and installed (2026-12-02):** `models/stress_mlp.pt` was trained on 4,142 clips (CREMA-D and SAVEE, 50 speakers, speaker-independent split) using the fixed features. Test accuracy **65.7%**, macro-F1 0.66 (chance is 50%). It's a modest signal, so the SVI blends it 50/50 with the rule-based acoustic score, and the text and lexicon overrides still decide CRITICAL. On synthetic text-to-speech voices it reads about 97% "High Stress" (out of its training domain); on unseen human clips it separates calm from stressed speech. RAVDESS failed to download and was skipped.

## C. Scripted prototype removed
- Deleted `call_script.py` (`SCRIPTED_WINDOWS`, `CALL_SCRIPT`) and `rstam_counselor_dashboard.jsx` (a client-side scripted copy).
- Removed `mode=scripted` and the legacy `/ws/calls/{id}/stream` endpoint that replayed `CALL_SCRIPT`.
- `demo_client.py` now simulates a phone by streaming a real recording through the live path.

## D. Verification after fixes
- `python -m pytest`: **67 passed** (10 telephony, 10 Phone Link bridge, 17 hardening and 7 StressMLP tests, plus the pipeline and API tests)
- After the merge: concurrent simulated Twilio calls (distress → CRITICAL *Explicit Suicidal Distress*, violence → CRITICAL *Active Attack*, decline → NO AI), the demo client (calm → LOW), uploads in mp3, m4a, webm and wav, police dispatch on a CRITICAL call (audit chain valid), and the bridge's decline and server-down paths. The dashboard was checked in a browser: every tab renders, the call auto-opens, and there are no console errors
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
