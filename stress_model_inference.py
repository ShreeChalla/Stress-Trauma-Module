"""
Live inference for the PyTorch StressMLP trained by train_cnn.py.

The model classifies a 10-value acoustic feature vector as Stress / No-Stress. This
module builds that vector with exactly the same code the training data was built with
(`build_feature_vector`, also used by extract_dataset_features.py), normalises it with
the training mean/std, and returns a probability.

Model files (whichever is found first):
  1. $RTSAM_STRESS_MODEL_DIR
  2. ./models/                       (inside the repo)
  3. ../data/combined/models/        (where train_cnn.py writes them)

In that directory it loads, in order of preference:
  - stress_mlp.pt + mlp_model_metadata.json   (plain state_dict, loaded with weights_only=True)
  - best_stress_model.pt                      (training checkpoint incl. feature mean/std)

If no model is present the predictor reports model_loaded=False and the live pipeline
keeps using the rule-based acoustic score: nothing breaks.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("rtsam.stress_model")

FEATURE_NAMES = [
    "pitch_f0_mean",
    "f0_var",
    "jitter",
    "shimmer_db",
    "hnr_db",
    "speech_rate_wpm",
    "acoustic_score",
    "spectral_centroid",
    "rms_energy",
    "zero_crossing_rate",
]
NUM_FEATURES = len(FEATURE_NAMES)
MODEL_TYPE = "PyTorch StressMLP"
REPO_DIR = Path(__file__).resolve().parent


def build_feature_vector(signal: np.ndarray, sr: int, features: dict) -> np.ndarray:
    """The 10-feature vector the StressMLP is trained on.

    `features` is the dict returned by audio_features.extract_features_array(signal, sr).
    Shared with extract_dataset_features.py so training and live inference never drift.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return np.zeros(NUM_FEATURES, dtype=np.float32)
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-9
    zcr = float(np.sum(np.abs(np.diff(np.sign(sig)))) / (2 * len(sig)))
    fft_mag = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    centroid = float(np.sum(freqs * fft_mag) / (np.sum(fft_mag) + 1e-9))
    vec = [
        float(features.get("pitch_f0_mean", 0.0)),
        float(features.get("f0_var", 0.0)),
        float(features.get("jitter", 0.0)),
        float(features.get("shimmer_db", 0.0)),
        float(features.get("hnr_db", 0.0)),
        float(features.get("speech_rate_wpm", 0.0)),
        float(features.get("acoustic_score", 0.0)),
        centroid,
        rms,
        zcr,
    ]
    return np.nan_to_num(np.array(vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _build_model():
    import torch.nn as nn

    class StressMLP(nn.Module):
        # Must stay identical to StressMLP in train_cnn.py (state_dict keys network.N.*).
        def __init__(self):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(NUM_FEATURES, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
                nn.Linear(64, 32), nn.ReLU(), nn.BatchNorm1d(32), nn.Dropout(0.2),
                nn.Linear(32, 2),
            )

        def forward(self, x):
            return self.network(x)

    return StressMLP()


def candidate_dirs() -> list[Path]:
    dirs = []
    env = os.environ.get("RTSAM_STRESS_MODEL_DIR")
    if env:
        dirs.append(Path(env))
    dirs += [REPO_DIR / "models", REPO_DIR.parent / "data" / "combined" / "models"]
    return dirs


class StressPredictor:
    def __init__(self, model_dir: Optional[Path] = None):
        self.loaded = False
        self.source: Optional[str] = None
        self.error: Optional[str] = None
        self.metrics: dict = {}
        self._model = None
        self._mean = np.zeros(NUM_FEATURES, dtype=np.float32)
        self._std = np.ones(NUM_FEATURES, dtype=np.float32)
        self._lock = threading.Lock()
        for d in ([Path(model_dir)] if model_dir else candidate_dirs()):
            if self._try_load(d):
                break
        if not self.loaded:
            logger.info("StressMLP not found (searched %s); using rule-based acoustic score only.",
                        ", ".join(str(d) for d in candidate_dirs()))

    def _set_norm(self, mean, std) -> None:
        mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        std = np.asarray(std, dtype=np.float32).reshape(-1)
        if mean.size != NUM_FEATURES or std.size != NUM_FEATURES:
            raise ValueError(f"feature mean/std must have {NUM_FEATURES} values")
        std = np.where(std == 0, 1.0, std).astype(np.float32)
        self._mean, self._std = mean, std

    def _try_load(self, d: Path) -> bool:
        try:
            import torch
        except ImportError as exc:
            self.error = f"PyTorch unavailable: {exc}"
            return False
        state_path, meta_path, ckpt_path = d / "stress_mlp.pt", d / "mlp_model_metadata.json", d / "best_stress_model.pt"
        try:
            model = _build_model()
            if state_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                self._set_norm(meta["feature_mean"], meta["feature_std"])
                model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
                self.metrics = {k: meta[k] for k in ("test_accuracy", "test_f1", "best_val_f1") if k in meta}
                self.source = str(state_path)
            elif ckpt_path.exists():
                # Training checkpoint also stores numpy mean/std, which needs full unpickling.
                # Only load checkpoints you trained yourself.
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                self._set_norm(ckpt["feature_mean"], ckpt["feature_std"])
                model.load_state_dict(ckpt["model_state_dict"])
                if "best_val_f1" in ckpt:
                    self.metrics = {"best_val_f1": float(ckpt["best_val_f1"])}
                self.source = str(ckpt_path)
            else:
                return False
        except Exception as exc:  # corrupt / incompatible file: report it, keep the app running
            self.error = f"{d}: {exc}"
            logger.warning("Could not load StressMLP from %s: %s", d, exc)
            return False
        model.eval()
        self._model = model
        self.loaded = True
        self.error = None
        logger.info("Loaded StressMLP from %s %s", self.source, self.metrics)
        return True

    def probability(self, vector: np.ndarray) -> float:
        import torch

        x = (np.asarray(vector, dtype=np.float32) - self._mean) / self._std
        with self._lock, torch.no_grad():
            logits = self._model(torch.from_numpy(x.reshape(1, -1)))
            return float(torch.softmax(logits, dim=1)[0, 1])

    def predict(self, signal: np.ndarray, sr: int = 16000, features: Optional[dict] = None) -> dict:
        """Telemetry block for the dashboard (`ml_telemetry`)."""
        base = {"model_type": MODEL_TYPE, "model_loaded": self.loaded}
        if not self.loaded:
            return {**base, "stress_probability": None, "stress_prediction": "Model not trained"}
        if features is None:
            from audio_features import extract_features_array
            features = extract_features_array(signal, sr=sr)
        if features.get("is_dead_air"):
            return {**base, "stress_probability": None, "stress_prediction": "No speech"}
        try:
            p = self.probability(build_feature_vector(signal, sr, features))
        except Exception as exc:
            logger.warning("StressMLP inference failed: %s", exc)
            return {**base, "stress_probability": None, "stress_prediction": "Inference error"}
        return {
            **base,
            "stress_probability": round(p, 4),
            "stress_prediction": "High Stress" if p >= 0.5 else "Low Stress",
        }

    def status(self) -> dict:
        return {"loaded": self.loaded, "source": self.source, "error": self.error, **self.metrics}


_predictor: Optional[StressPredictor] = None
_predictor_lock = threading.Lock()


def get_stress_predictor() -> StressPredictor:
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = StressPredictor()
    return _predictor


def combine_acoustic_score(rule_score: float, ml: dict) -> float:
    """50/50 blend of the rule-based acoustic score and the network's stress probability
    (the weighting chosen in the StressMLP integration); rule score alone without a model."""
    p = ml.get("stress_probability")
    if ml.get("model_loaded") and isinstance(p, (int, float)):
        return 0.5 * float(rule_score) + 0.5 * float(p)
    return float(rule_score)
