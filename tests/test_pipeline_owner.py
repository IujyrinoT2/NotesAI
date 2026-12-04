"""Tests for how the owner voiceprint ("you") is seeded from mic audio.

The mic carries remote speech leaking through the headset, so a short or
low-confidence mic turn must never become the voiceprint of "you".
"""

# pyright: reportPrivateUsage=false
import tempfile
import unittest
from pathlib import Path

import numpy as np

from notesai.asr import Segment
from notesai.config import load_config
from notesai.pipeline import _attribute
from notesai.speakers import VoiceprintStore

STAMP = "2026-01-01T10:00:00+00:00"
DIM = 24


def vector(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


def segment(text: str, seconds: float, confidence: float) -> Segment:
    return Segment(
        t0=0.0,
        t1=seconds,
        text=text,
        confidence=confidence,
        language="ro",
        language_probability=0.95,
        no_speech_prob=None,
    )


class OwnerSeedTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.store = VoiceprintStore(Path(self._folder.name) / "voices.db")
        self.cfg = load_config()

    def tearDown(self) -> None:
        self.store.close()
        self._folder.cleanup()

    def names(self) -> list[str]:
        return [info.name for info in self.store.named()]

    def attribute(
        self, embedding: np.ndarray, spoken: Segment, duration: float
    ) -> tuple[str, float, list[str]]:
        return _attribute(self.cfg, self.store, embedding, "mic", spoken, None, duration, STAMP)

    def test_a_leakage_fragment_does_not_seed_you(self) -> None:
        label, similarity, flags = self.attribute(vector(1), segment("da", 0.8, 0.2), 0.8)
        self.assertEqual(label, "you")
        self.assertEqual(similarity, 0.0)
        self.assertIn("voice-mismatch", flags)
        self.assertNotIn("you", self.names())

    def test_a_long_confident_turn_seeds_you(self) -> None:
        spoken = segment("hai să închidem ședința", 3.5, 0.8)
        label, similarity, flags = self.attribute(vector(2), spoken, 3.5)
        self.assertEqual(label, "you")
        self.assertEqual(similarity, 1.0)
        self.assertEqual(flags, [])
        self.assertIn("you", self.names())

    def test_after_seeding_a_matching_turn_scores_high(self) -> None:
        seed = segment("hai să închidem ședința", 3.5, 0.8)
        self.attribute(vector(3), seed, 3.5)
        _label, similarity, flags = self.attribute(
            vector(3) * 0.99, segment("mulțumesc", 2.0, 0.7), 2.0
        )
        self.assertGreater(similarity, 0.9)
        self.assertNotIn("voice-mismatch", flags)

    def test_a_different_voice_is_flagged_after_seeding(self) -> None:
        seed = segment("hai să închidem ședința", 3.5, 0.8)
        self.attribute(vector(4), seed, 3.5)
        _label, similarity, flags = self.attribute(
            vector(9), segment("altcineva vorbește aici", 3.0, 0.8), 3.0
        )
        self.assertLess(similarity, self.cfg.speakers.match_threshold)
        self.assertIn("voice-mismatch", flags)


if __name__ == "__main__":
    unittest.main()
