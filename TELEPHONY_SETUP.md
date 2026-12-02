# Connecting a Real Phone Number

Goal: a caller dials an ordinary phone number from **any phone** (smartphone or basic phone, no app, no web page, no QR code). The call appears on the counselor dashboard by itself, with live transcription, SVI and dispatch actions.

```
 Caller dials +91 … / +1 …
        │  (PSTN)
        ▼
 Twilio phone number ──POST /telephony/twilio/voice──►  consent IVR: "Press 1 to allow AI…"
        │                                                (DPDP Act 2023: no "1" = no AI)
        │◄── TwiML <Start><Stream> + <Dial counselor> ──
        │
        ├──► counselor's phone (optional): a human talks to the caller
        └──► wss://…/telephony/twilio/stream: caller audio, 8 kHz μ-law, real time
                         │
                         ▼
              RTSAM server: ASR + biomarkers + SVI ──► counselor dashboard (auto-opens the call)
```

Only the **telephony port (8001)** is exposed to the internet. The dashboard (8000) stays on your PC.

There are two ways to get real phone calls in:

| | Phone Link bridge (below) | Twilio / Exotel (Options A, B) |
|---|---|---|
| Account or cost | none | provider account and number |
| Caller dials | your own mobile number | a dedicated helpline number |
| Needs | Windows 11 laptop with Bluetooth, a phone paired in Phone Link | internet tunnel to port 8001 |
| Consent | counselor reads the notice and confirms | automatic "press 1" IVR |
| Best for | demos and pilots on one PC | a real helpline |

---

## Option 0: Phone Link bridge (no account, no cost)

Windows **Phone Link** lets you answer your phone's calls on the PC. The caller's voice then plays through the PC speakers. `pc_call_bridge.py` captures that speaker output (WASAPI loopback) and streams it to RTSAM, so the call appears on the dashboard like any other.

```
 Caller's phone ──(normal call)──► YOUR phone ──Bluetooth──► Phone Link on the PC
                                                                │ caller's voice on the speakers
                                                                ▼
                                            pc_call_bridge.py (loopback → 16 kHz PCM)
                                                                │ ws://127.0.0.1:8000/ws/phone-audio
                                                                ▼
                                            RTSAM ──► counselor dashboard (call opens by itself)
```

### One-time setup
1. `pip install PyAudioWPatch` (already in `requirements.txt`).
2. On the PC, open **Phone Link**, pair your phone (Android: the *Link to Windows* app; iPhone: Bluetooth pairing), and turn on **Calls** when asked. Allow the Bluetooth/contacts permissions on the phone.
3. Make a test call from Phone Link and check that you hear the other person through the **PC speakers**.

### Each demo call
1. Window 1: `python run_server.py`. Open `http://localhost:8000/dashboard`.
2. Someone calls **your phone** from a **second phone**. Answer it in Phone Link on the PC.
3. Window 2: `python pc_call_bridge.py --caller "+91 98xxx xxxxx"` (the caller label is optional; only the last 4 digits are sent).
4. Read the consent notice it prints to the caller, then type `y` (or `n`: the call is recorded as **NO AI (DPDP)** and nothing is captured).
5. The call shows as **LIVE** in the call queue and opens automatically. Transcript and SVI update every ~3 s.
6. Press **Enter** in window 2 when the call ends. It offers to start the next one.

Tips:
- **Only the caller is analysed.** Your voice goes from the PC mic to the phone and isn't played on the speakers.
- **Mute everything else** on the PC (music, videos, notification sounds): the bridge captures all speaker output.
- Using a headset? Run `python pc_call_bridge.py --list-devices` and pass `--device <index>` for the headset's loopback.
- The level meter in window 2 stays flat? Phone Link is playing the call on another output device. Check with `--list-devices`, or set the PC's default speaker.
- The bridge must run on the same PC as Phone Link. It connects to the server on `127.0.0.1:8000` by default (`--server ws://<ip>:8000` for another PC).

---

## Option A: Twilio (recommended for the demo)

### 1. Get a number
1. Create an account at twilio.com. New accounts come with trial credit.
2. **Phone Numbers → Buy a number**, and pick one with **Voice** capability.
   - Indian (+91) numbers need Twilio's regulatory documents. For a demo, a US or UK number is the quickest option; callers in India can dial it as an international call.
   - Trial accounts play a short "trial account" message before your app answers, and can have caller restrictions. Check Twilio's trial limits, or upgrade the account for a clean demo.
3. Copy your **Auth Token** from the Twilio Console home page.

### 2. Give the server a public HTTPS address
Twilio has to reach your PC. Install `cloudflared` (free, no account needed for quick tunnels):
```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8001
```
It prints a URL such as `https://random-words.trycloudflare.com`. Keep this window open.
(`ngrok http 8001` works the same way.)

### 3. Start RTSAM with the telephony settings
In a second PowerShell window:
```powershell
$env:RTSAM_TELEPHONY_PUBLIC_URL = "https://random-words.trycloudflare.com"   # from step 2
$env:TWILIO_AUTH_TOKEN          = "<your Twilio auth token>"                 # enables signature checks
$env:RTSAM_HELPLINE_NUMBER      = "+1 415 555 0100"                          # shown on the dashboard
$env:RTSAM_COUNSELOR_NUMBER     = "+919800000000"   # optional: a counselor's phone that the call is bridged to
python run_server.py
```

### 4. Point the Twilio number at RTSAM
Twilio Console → **Phone Numbers → Manage → Active numbers →** your number → **Voice Configuration**:
- *A call comes in*: **Webhook**
- URL: `https://random-words.trycloudflare.com/telephony/twilio/voice`
- Method: **HTTP POST**
- Save.

### 5. Call it
Open `http://localhost:8000/dashboard` on the PC and dial the number from any phone:
1. The caller hears the consent prompt. The dashboard shows the call as **CONSENT IVR**.
2. The caller presses **1**. The call turns **LIVE**, the dashboard opens it automatically, and the transcript and SVI update every ~3 s.
3. If `RTSAM_COUNSELOR_NUMBER` is set, that phone rings and the counselor talks to the caller while the AI listens to the **caller's** audio only.
4. Pressing **2** (or no key) means no AI processing at all. The call is marked **NO AI (DPDP)** and still goes to the counselor.

> A quick tunnel's URL changes every time `cloudflared` restarts. Update both `RTSAM_TELEPHONY_PUBLIC_URL` and the Twilio webhook when that happens, or use a named Cloudflare tunnel or a reserved ngrok domain.

---

## Option B: Exotel (Indian numbers, India-based provider)

1. In the Exotel App Bazaar, build a flow: **Greeting/Gather** (consent prompt, press 1) → **Voicebot / Stream** applet.
2. Voicebot URL: `wss://random-words.trycloudflare.com/telephony/exotel/stream?token=<secret>`
3. Start RTSAM with `$env:RTSAM_EXOTEL_TOKEN = "<secret>"` (the endpoint is disabled without it), plus `RTSAM_TELEPHONY_PUBLIC_URL`.
4. Assign the flow to your ExoPhone.

---

## Demo without a phone number (simulator)

`simulate_call.py` acts exactly like Twilio: the webhook, then the consent digit, then the TwiML, then a real-time 8 kHz μ-law media stream. It exercises the same code a real call does.

```powershell
python run_server.py                                   # window 1
python simulate_call.py path\to\caller.wav             # window 2: caller presses 1
python simulate_call.py --decline                      # caller presses 2 (no AI)
```

---

## Security notes
- **Port 8001** serves only `/telephony/*`. The dashboard, transcripts and audit log are **not** reachable through the tunnel (verified: `/dashboard` and `/api/calls` return 404 on 8001).
- **Twilio requests are checked** with `X-Twilio-Signature` when `TWILIO_AUTH_TOKEN` is set. Always set it when the tunnel is public.
- **Media streams need an HMAC token** that the server issues in its own TwiML, so nobody can inject audio into a call.
- **Caller numbers are masked** (`+••••••••5678`) on the dashboard and in the audit ledger.
- **Audio stays in RAM only.** Buffers are purged when the call ends. Transcripts live in RAM until the server stops.

## What has been verified
- Simulated Twilio calls, end to end. The call appears and opens on its own, the transcript is live, distress and violence go CRITICAL, a caller who declines gets NO AI, and concurrent calls work.
- 67 automated tests, including the webhook being absent from the LAN port, malformed-frame handling, signature validation, stream-token rejection, Exotel framing and the Phone Link bridge (resampling, silence padding, caller masking, call-queue entry).
- **Phone Link bridge, real loopback capture:** a speech clip played through this laptop's speakers was captured by `pc_call_bridge.py` (Realtek, 48 kHz stereo), appeared in the call queue as *Phone call · Phone Link* with a masked caller, and was transcribed correctly (LOW risk, F0 ≈ 180 Hz). A real Bluetooth call through Phone Link wasn't tested: it needs your phone paired.
- **Not verified:** a call through a live Twilio or Exotel account. It needs your account and number. Follow steps 1–5 above.
