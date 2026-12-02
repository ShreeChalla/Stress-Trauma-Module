"""
Tests for the StressMLP integration (train_cnn.py -> stress_model_inference.py -> live SVI).
Uses a small randomly initialised model saved in the exact formats train_cnn.py writes.
"""
import json
import os

os.environ.setdefault("RTSAM_SKIP_WARMUP", "1")

import numpy as np
import pytest
import torch

import stress_model_inference as smi


def _features(sig, sr=16000):
    from audio_features import extract_features_array
    return extract_features_array(sig, sr=sr)


def _voice(seconds=3.0, sr=16000):
    t = np.arange(int(sr * seconds)) / sr
    f0 = 190 + 20 * np.sin(2 * np.pi * 0.5 * t)
    return (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / sr)).astype(np.float32)


def _save_state_dict_format(d, mean=None, std=None):
    torch.manual_seed(0)
    model = smi._build_model()
    torch.save(model.state_dict(), d / "stress_mlp.pt")
    (d / "mlp_model_metadata.json").write_text(json.dumps({
        "feature_mean": (mean if mean is not None else np.zeros(10)).tolist(),
        "feature_std": (std if std is not None else np.ones(10)).tolist(),
        "test_accuracy": 0.88, "test_f1": 0.87,
    }))
    return model


def test_no_model_falls_back_to_rule_score(tmp_path):
    p = smi.StressPredictor(model_dir=tmp_path)
    assert not p.loaded
    ml = p.predict(_voice(), 16000, _features(_voice()))
    assert ml["model_loaded"] is False and ml["stress_probability"] is None
    assert smi.combine_acoustic_score(0.42, ml) == pytest.approx(0.42)


def test_loads_train_cnn_final_model_format(tmp_path):
    _save_state_dict_format(tmp_path)
    p = smi.StressPredictor(model_dir=tmp_path)
    assert p.loaded and p.metrics["test_accuracy"] == 0.88
    sig = _voice()
    ml = p.predict(sig, 16000, _features(sig))
    assert 0.0 <= ml["stress_probability"] <= 1.0
    assert ml["stress_prediction"] in ("High Stress", "Low Stress")
    assert smi.combine_acoustic_score(0.2, ml) == pytest.approx(0.5 * 0.2 + 0.5 * ml["stress_probability"])


def test_loads_train_cnn_checkpoint_format(tmp_path):
    model = smi._build_model()
    torch.save({"epoch": 3, "model_state_dict": model.state_dict(), "best_val_f1": 0.8,
                "feature_mean": np.zeros(10, dtype=np.float32), "feature_std": np.ones(10, dtype=np.float32)},
               tmp_path / "best_stress_model.pt")
    p = smi.StressPredictor(model_dir=tmp_path)
    assert p.loaded and p.source.endswith("best_stress_model.pt")


def test_incompatible_model_reports_error_without_crashing(tmp_path):
    (tmp_path / "stress_mlp.pt").write_bytes(b"not a model")
    (tmp_path / "mlp_model_metadata.json").write_text(json.dumps({"feature_mean": [0] * 10, "feature_std": [1] * 10}))
    p = smi.StressPredictor(model_dir=tmp_path)
    assert not p.loaded and p.error


def test_dead_air_is_not_classified(tmp_path):
    _save_state_dict_format(tmp_path)
    p = smi.StressPredictor(model_dir=tmp_path)
    silence = np.zeros(48000, dtype=np.float32)
    ml = p.predict(silence, 16000, _features(silence))
    assert ml["stress_probability"] is None and ml["stress_prediction"] == "No speech"


def test_training_and_live_use_identical_feature_vector(monkeypatch):
    import extract_dataset_features as edf
    import audio_features
    sig = _voice()
    monkeypatch.setattr(audio_features, "load_audio_array", lambda path, target_sr=16000: (sig, 16000))
    assert edf.FEATURE_NAMES == smi.FEATURE_NAMES
    np.testing.assert_allclose(edf.extract_vector("x.wav"), smi.build_feature_vector(sig, 16000, _features(sig)))


def test_live_window_carries_ml_telemetry():
    import live_session
    import svi_engine
    payload = live_session.analyze_audio_window(np.zeros(48000, dtype=np.float32), svi_engine.EmaSmoother(), 1)
    assert payload["ml_telemetry"]["model_type"] == smi.MODEL_TYPE
    assert "model_loaded" in payload["ml_telemetry"]
