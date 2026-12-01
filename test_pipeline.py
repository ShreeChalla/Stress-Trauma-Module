"""
Test suite to verify SVI Sigmoid Late Fusion, deterministic hard overrides,
acoustic subscore normalization, and JSON payload contracts.
"""
import math
import sys
import unittest

# Import modules to test
import numpy as np

import svi_engine
import audio_features
from asr_engine import AudioBufferManager


class TestSVIPipeline(unittest.TestCase):

    def test_sigmoid_late_fusion_math(self):
        """Verify sigmoid function behavior at inflection points."""
        # At x = 0.5, sigmoid should be exactly 0.5
        sig_mid = svi_engine.sigmoid_late_fusion(0.5)
        self.assertAlmostEqual(sig_mid, 0.5, places=5)

        # High x should saturate towards 1.0
        sig_high = svi_engine.sigmoid_late_fusion(1.0)
        self.assertGreater(sig_high, 0.98)

        # Low x should saturate towards 0.0
        sig_low = svi_engine.sigmoid_late_fusion(0.0)
        self.assertLess(sig_low, 0.02)

    def test_svi_weights_and_standard_fusion(self):
        """Check standard fusion without hard overrides."""
        # Baseline mild: A(t)=0.2, T(t)=0.2, B(t)=0.1
        raw_svi, delta_crit, category, trigger = svi_engine.compute_svi(
            a_t=0.2, t_t=0.2, b_t=0.1, p_suicide=0.01, p_panic=0.1
        )
        self.assertEqual(delta_crit, 0.0)
        self.assertLess(raw_svi, 30.0)
        self.assertIn(category, ["LOW_RISK", "MODERATE_RISK"])

    def test_deterministic_hard_override_suicide(self):
        """P_suicide > 0.80 must force delta_critical = 0.50 and CRITICAL_RISK (81-100)."""
        raw_svi, delta_crit, category, trigger = svi_engine.compute_svi(
            a_t=0.1, t_t=0.1, b_t=0.0, p_suicide=0.85, p_panic=0.1
        )
        self.assertEqual(delta_crit, 0.50)
        self.assertGreaterEqual(raw_svi, 81.0)
        self.assertLessEqual(raw_svi, 100.0)
        self.assertEqual(category, "CRITICAL_RISK")

    def test_deterministic_hard_override_panic(self):
        """P_panic > 0.80 must force delta_critical = 0.50 and CRITICAL_RISK (81-100)."""
        raw_svi, delta_crit, category, trigger = svi_engine.compute_svi(
            a_t=0.1, t_t=0.1, b_t=0.0, p_suicide=0.01, p_panic=0.88
        )
        self.assertEqual(delta_crit, 0.50)
        self.assertGreaterEqual(raw_svi, 81.0)
        self.assertEqual(category, "CRITICAL_RISK")

    def test_deterministic_hard_override_explicit_marker(self):
        """Explicit markers (rape, weapon, murder) must force delta_critical = 0.50 and CRITICAL_RISK."""
        raw_svi, delta_crit, category, trigger = svi_engine.compute_svi(
            a_t=0.05, t_t=0.05, b_t=0.0, p_suicide=0.01, p_panic=0.1, has_explicit_marker=True
        )
        self.assertEqual(delta_crit, 0.50)
        self.assertGreaterEqual(raw_svi, 81.0)
        self.assertEqual(category, "CRITICAL_RISK")

    def test_ema_smoother(self):
        """EMA smoother update and instant force bypass."""
        smoother = svi_engine.EmaSmoother(initial=10.0, lam=0.3)
        # Update with higher target
        val = smoother.update(50.0)
        # 10 + 0.3 * (50 - 10) = 22.0
        self.assertAlmostEqual(val, 22.0, places=4)

        # Force must snap immediately
        forced = smoother.force(92.0)
        self.assertEqual(forced, 92.0)
        self.assertEqual(smoother.value, 92.0)

    def test_acoustic_subscore_bounds(self):
        """Normalized acoustic subscore A(t) must be bounded in [0.0, 1.0]."""
        # Minimum inputs
        score_min = audio_features.compute_acoustic_subscore(0.0, 0.0, 30.0, 0.0)
        self.assertGreaterEqual(score_min, 0.0)
        self.assertLessEqual(score_min, 0.1)

        # Extreme distress inputs (high jitter, shimmer, f0 variance, 0 HNR)
        score_max = audio_features.compute_acoustic_subscore(5.0, 10.0, 0.0, 50.0)
        self.assertAlmostEqual(score_max, 1.0, places=4)

    def test_audio_buffer_windows_with_overlap(self):
        """3 s windows (48k samples) slide by 2.5 s, keeping 0.5 s of context."""
        buf = AudioBufferManager(sr=16000, window_sec=3.0, overlap_sec=0.5)
        buf.append((np.arange(16000 * 6) % 1000).astype(np.float32) / 1000.0)
        w1 = buf.pop_window()
        w2 = buf.pop_window()
        self.assertEqual(len(w1), 48000)
        self.assertEqual(len(w2), 48000)
        np.testing.assert_array_equal(w1[40000:], w2[:8000])
        self.assertFalse(buf.has_window())

    def test_lexicon_no_false_positives_on_everyday_speech(self):
        """'well' / 'helpline' in ordinary speech must not trigger rights or panic flags."""
        clf = svi_engine.TextClassifierPipeline.__new__(svi_engine.TextClassifierPipeline)
        clf.suicide_model = None
        clf.suicide_tokenizer = None
        p_s, p_p, flags = clf.analyze_text("I'm doing well, I called the helpline to ask a question.")
        self.assertFalse(flags["civil_rights_violation"])
        self.assertFalse(flags["critical_marker"])
        self.assertLess(p_p, 0.5)

        _, p_p2, flags2 = clf.analyze_text("The landlord will not let us draw water from the village well.")
        self.assertTrue(flags2["civil_rights_violation"])
        self.assertGreaterEqual(p_p2, 0.65)

    def test_suicide_model_needs_corroborating_language(self):
        """A model-only P(suicide) spike on an ASR fragment must not force CRITICAL."""
        class FakeTok:
            def __call__(self, *a, **k):
                import torch
                class B(dict):
                    def to(self, d): return self
                return B(input_ids=torch.zeros((1, 3), dtype=torch.long))
        class FakeModel:
            def __call__(self, **k):
                import torch
                class O: logits = torch.tensor([[-4.0, 4.0]])  # p_suicide ~ 0.9997
                return O()
        clf = svi_engine.TextClassifierPipeline.__new__(svi_engine.TextClassifierPipeline)
        clf.suicide_model, clf.suicide_tokenizer, clf.torch_device = FakeModel(), FakeTok(), "cpu"
        import threading; clf._lock = threading.Lock()

        p_s, _, flags = clf.analyze_text("legal aid. I am")
        self.assertLessEqual(p_s, 0.60)
        self.assertFalse(flags["critical_marker"])
        self.assertTrue(flags.get("suicide_model_uncorroborated"))

        p_s2, _, flags2 = clf.analyze_text("I just want to end my life tonight")
        self.assertGreater(p_s2, 0.80)
        self.assertTrue(flags2["critical_marker"])

    def test_overlap_dedupe(self):
        from live_session import dedupe_overlap
        self.assertEqual(dedupe_overlap("I wanted to ask.", "to ask about legal aid."), "about legal aid.")
        self.assertEqual(dedupe_overlap("", "hello there"), "hello there")
        self.assertEqual(dedupe_overlap("one two", "three four"), "three four")

    def test_pitch_reported_in_hertz(self):
        """A 220 Hz tone must report pitch_f0_mean near 220 Hz (not semitones)."""
        sr = 16000
        t = np.arange(sr * 2) / sr
        tone = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        feats = audio_features.extract_features_array(tone, sr)
        self.assertGreater(feats["pitch_f0_mean"], 190)
        self.assertLess(feats["pitch_f0_mean"], 250)


if __name__ == "__main__":
    unittest.main()
