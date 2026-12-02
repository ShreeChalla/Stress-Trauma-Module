// MicStreamer: captures the microphone, resamples to 16 kHz Int16 PCM and streams it to
// the RTSAM backend over a WebSocket (/ws/phone-audio). Used by the phone page and by the
// dashboard's "use this computer's microphone" option. Auto-reconnects on network drops.
(function (global) {
  const TARGET_RATE = 16000;

  function wsBase() {
    return (location.protocol === "https:" ? "wss://" : "ws://") + location.host;
  }

  class MicStreamer {
    constructor({ callId, deviceLabel, onStatus, onLevel, onMessage }) {
      this.callId = callId;
      this.deviceLabel = deviceLabel || "browser microphone";
      this.onStatus = onStatus || (() => {});
      this.onLevel = onLevel || (() => {});
      this.onMessage = onMessage || (() => {});
      this.ws = null;
      this.ctx = null;
      this.stream = null;
      this.node = null;
      this.running = false;
      this.retry = 0;
      this.sentBytes = 0;
    }

    static isSupported() {
      return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.isSecureContext);
    }

    async start() {
      if (!window.isSecureContext) {
        throw new Error("Microphone needs a secure page. Open this page using the https:// address (port 8443).");
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("This browser does not support microphone capture.");
      }
      this.running = true;
      this.onStatus("requesting-mic");
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          // Keep the raw voice character: suppression/AGC distort jitter, shimmer and HNR.
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new Ctx();
      if (this.ctx.state === "suspended") await this.ctx.resume();
      const source = this.ctx.createMediaStreamSource(this.stream);

      const onChunk = (buf) => this._send(buf);
      if (this.ctx.audioWorklet) {
        await this.ctx.audioWorklet.addModule("/static/pcm-worklet.js");
        this.node = new AudioWorkletNode(this.ctx, "pcm16-downsampler", {
          processorOptions: { targetRate: TARGET_RATE },
        });
        this.node.port.onmessage = (e) => onChunk(e.data);
        source.connect(this.node);
      } else {
        // Fallback for very old browsers.
        this.node = this._scriptProcessorFallback(source, onChunk);
      }
      // Some browsers only pull audio through nodes connected to the destination.
      const mute = this.ctx.createGain();
      mute.gain.value = 0;
      this.node.connect(mute).connect(this.ctx.destination);
      this._connect();
    }

    _scriptProcessorFallback(source, onChunk) {
      const proc = this.ctx.createScriptProcessor(4096, 1, 1);
      const ratio = this.ctx.sampleRate / TARGET_RATE;
      let pos = 0, acc = 0, n = 0, out = [];
      proc.onaudioprocess = (e) => {
        const d = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < d.length; i++) {
          acc += d[i]; n++; pos += 1;
          if (pos >= ratio) {
            pos -= ratio;
            const v = Math.max(-1, Math.min(1, acc / n));
            out.push(v < 0 ? v * 0x8000 : v * 0x7fff);
            acc = 0; n = 0;
          }
        }
        if (out.length >= 4000) { onChunk(Int16Array.from(out).buffer); out = []; }
      };
      source.connect(proc);
      return proc;
    }

    _connect() {
      if (!this.running) return;
      const url = `${wsBase()}/ws/phone-audio?call_id=${encodeURIComponent(this.callId)}&consent=true`;
      this.onStatus(this.retry ? "reconnecting" : "connecting");
      const ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      this.ws = ws;
      ws.onopen = () => {
        this.retry = 0;
        ws.send(JSON.stringify({
          type: "hello",
          device: this.deviceLabel,
          sample_rate: TARGET_RATE,
          user_agent: navigator.userAgent,
        }));
        this.onStatus("streaming");
      };
      ws.onmessage = (e) => {
        try { this.onMessage(JSON.parse(e.data)); } catch (_) {}
      };
      ws.onclose = (e) => {
        if (!this.running) return;
        if (e.code === 4000) { this.onStatus("replaced"); this.stop(); return; }
        this.retry = Math.min(this.retry + 1, 6);
        this.onStatus("reconnecting");
        setTimeout(() => this._connect(), 500 * this.retry);
      };
      ws.onerror = () => {};
    }

    _send(buf) {
      const pcm = new Int16Array(buf);
      let sum = 0;
      for (let i = 0; i < pcm.length; i++) { const v = pcm[i] / 32768; sum += v * v; }
      this.onLevel(Math.sqrt(sum / Math.max(1, pcm.length)));
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        // Drop audio rather than queueing unboundedly on a slow network.
        if (this.ws.bufferedAmount < 256 * 1024) {
          this.ws.send(buf);
          this.sentBytes += buf.byteLength;
        }
      }
    }

    stop() {
      this.running = false;
      try { this.ws && this.ws.close(1000); } catch (_) {}
      try { this.node && this.node.disconnect(); } catch (_) {}
      try { this.stream && this.stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
      try { this.ctx && this.ctx.close(); } catch (_) {}
      this.ws = this.node = this.stream = this.ctx = null;
      this.onStatus("stopped");
    }
  }

  global.MicStreamer = MicStreamer;
})(window);
