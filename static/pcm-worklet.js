// AudioWorklet: converts the device's native-rate float audio to 16 kHz mono Int16 PCM
// and posts ~250 ms chunks to the main thread.
class PCM16Downsampler extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options && options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.ratio = sampleRate / this.targetRate; // sampleRate is a worklet global
    this.chunkSamples = Math.round(this.targetRate * 0.25);
    this.out = new Int16Array(this.chunkSamples);
    this.outIdx = 0;
    this.acc = 0;     // running sum for box-filter decimation (anti-aliasing)
    this.accN = 0;
    this.pos = 0;     // fractional position toward the next output sample
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch0 = input[0];
    const ch1 = input.length > 1 ? input[1] : null;
    for (let i = 0; i < ch0.length; i++) {
      const s = ch1 ? (ch0[i] + ch1[i]) * 0.5 : ch0[i];
      this.acc += s;
      this.accN++;
      this.pos += 1;
      if (this.pos >= this.ratio) {
        this.pos -= this.ratio;
        let v = this.acc / this.accN;
        this.acc = 0;
        this.accN = 0;
        v = Math.max(-1, Math.min(1, v));
        this.out[this.outIdx++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        if (this.outIdx === this.chunkSamples) {
          this.port.postMessage(this.out.buffer, [this.out.buffer]);
          this.out = new Int16Array(this.chunkSamples);
          this.outIdx = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm16-downsampler", PCM16Downsampler);
