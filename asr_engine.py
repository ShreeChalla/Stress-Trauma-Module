"""
Real-Time Speech Recognition Engine using faster-whisper.

Features:
- faster-whisper on CUDA (float16) when available, otherwise CPU (int8).
- Model size configurable with RTSAM_WHISPER_MODEL (default: "small" on GPU, "base" on CPU
  so that a 3-second window is transcribed faster than real time on a laptop CPU).
- Silero VAD filtering (min_silence_duration_ms=500) to reject static/line noise.
- Dead-air gate: windows below an RMS floor are never sent to Whisper, which prevents
  the well-known Whisper hallucinations ("Thank you.") on silence.
- 3-second sliding audio window with 0.5-second overlapping context buffer.
- Thread-safe: transcription is serialised with a lock so the model can be shared by
  the live phone stream and the upload endpoint, which both run in worker threads.
"""
import logging
import os
import threading

import numpy as np

logger = logging.getLogger(__name__)

# Kept deliberately neutral: a prompt full of trigger words ("threats", "harassment")
# makes Whisper hallucinate those words on noise and causes false CRITICAL overrides.
INITIAL_PROMPT = "Helpline phone call. The caller is describing their situation."

# Windows quieter than this RMS are treated as dead air and not transcribed.
DEAD_AIR_RMS = 0.004


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


class RealtimeASREngine:
    def __init__(self, model_size: str | None = None, device: str = "cuda", compute_type: str = "float16"):
        self.preferred_device = device
        self.compute_type = compute_type
        self.device = "cpu"
        self.model = None
        self.model_size = model_size
        self._lock = threading.Lock()
        self._init_model()

    def _init_model(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as e:
            logger.error(f"faster-whisper not available: {e}")
            return

        use_cuda = self.preferred_device == "cuda" and cuda_available()
        if self.model_size is None:
            self.model_size = os.environ.get("RTSAM_WHISPER_MODEL", "small" if use_cuda else "base")

        if use_cuda:
            try:
                self.model = WhisperModel(self.model_size, device="cuda", compute_type=self.compute_type)
                self.device = "cuda"
                logger.info(f"Initialized faster-whisper '{self.model_size}' on CUDA.")
                return
            except Exception as e:
                logger.warning(f"Could not load faster-whisper on CUDA ({e}); falling back to CPU.")
        else:
            logger.info("CUDA not available; using CPU for faster-whisper.")

        try:
            self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            self.device = "cpu"
            logger.info(f"Initialized faster-whisper '{self.model_size}' on CPU.")
        except Exception as e:
            logger.error(f"faster-whisper failed to load on CPU: {e}")
            self.model = None

    def transcribe_window(
        self,
        audio_window: np.ndarray,
        sr: int = 16000,
        language: str = "en",
    ) -> str:
        """Transcribes an audio window (16 kHz mono float32) with Silero VAD."""
        if self.model is None or audio_window is None or len(audio_window) == 0:
            return ""

        if audio_window.ndim > 1:
            audio_window = np.mean(audio_window, axis=1)

        audio_window = audio_window.astype(np.float32, copy=False)
        peak = float(np.max(np.abs(audio_window)))
        if peak > 1.0:
            audio_window = audio_window / 32768.0

        if len(audio_window) < sr * 0.2:
            return ""

        rms = float(np.sqrt(np.mean(audio_window ** 2)))
        if rms < DEAD_AIR_RMS:
            return ""

        beam = 5 if self.device == "cuda" else 1
        try:
            with self._lock:
                segments, _info = self.model.transcribe(
                    audio_window,
                    language=language,
                    initial_prompt=INITIAL_PROMPT,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500),
                    beam_size=beam,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                )
                text_parts = [
                    seg.text.strip()
                    for seg in segments
                    if getattr(seg, "no_speech_prob", 0.0) < 0.8
                ]
            return " ".join(part for part in text_parts if part)
        except Exception as e:
            logger.error(f"ASR transcription error: {e}")
            return ""


class AudioBufferManager:
    """
    Manages 3-second window buffers with 0.5-second overlapping context.
    16 kHz audio:
    - Window length: 3.0 seconds = 48,000 samples
    - Context overlap: 0.5 seconds = 8,000 samples
    """
    def __init__(self, sr: int = 16000, window_sec: float = 3.0, overlap_sec: float = 0.5):
        self.sr = sr
        self.window_samples = int(sr * window_sec)
        self.overlap_samples = int(sr * overlap_sec)
        self.step_samples = self.window_samples - self.overlap_samples
        self.buffer = np.array([], dtype=np.float32)

    def append(self, chunk: np.ndarray):
        if chunk.size == 0:
            return
        if chunk.ndim > 1:
            chunk = np.mean(chunk, axis=1)
        chunk = chunk.astype(np.float32)
        if np.max(np.abs(chunk)) > 1.0:
            chunk /= 32768.0
        self.buffer = np.concatenate((self.buffer, chunk))

    def has_window(self) -> bool:
        return len(self.buffer) >= self.window_samples

    def pop_window(self) -> np.ndarray:
        """Extracts a full 3-second window, sliding forward by (window - overlap) samples."""
        if len(self.buffer) < self.window_samples:
            return np.array([], dtype=np.float32)

        window = self.buffer[:self.window_samples].copy()
        self.buffer = self.buffer[self.step_samples:]
        return window

    def reset(self):
        self.buffer = np.array([], dtype=np.float32)
