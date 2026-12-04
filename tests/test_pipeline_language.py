"""Short regions must not invent languages this meeting never speaks."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from notesai.asr import Segment
from notesai.config import Config, load_config
from notesai.diar import Block
from notesai.pipeline import (
    Region,
    language_flags,
    region_language_is_foreign,
    retry_foreign_regions,
    session_languages,
)

RATE = 16000
CFG = load_config()


def seg(
    text: str,
    t0: float,
    t1: float,
    language: str,
    probability: float | None,
    confidence: float = 0.7,
) -> Segment:
    return Segment(
        t0=t0,
        t1=t1,
        text=text,
        confidence=confidence,
        language=language,
        language_probability=probability,
        no_speech_prob=None,
    )


def reg(seconds: float, segments: list[Segment]) -> Region:
    block = Block(
        audio=np.ones(int(seconds * RATE), dtype=np.float32),
        origin=0,
        speech_ratio=1.0,
        rate=RATE,
    )
    return Region(block=block, segments=segments)


class FakeBackend:
    """Transcribes with the confidence the model would have in each forced language."""

    def __init__(self, confidence_by_language: dict[str, float]) -> None:
        self.confidence_by_language = confidence_by_language
        self.languages: list[str | None] = []

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        abort: object | None = None,
        language: str | None = None,
    ) -> list[Segment]:
        self.languages.append(language)
        seconds = float(samples.size) / float(sample_rate)
        confidence = 0.1 if language is None else self.confidence_by_language.get(language, 0.1)
        return [seg("transcribed", 0.0, seconds, language or "es", None, confidence)]

    def backend_info(self) -> str:
        return "fake"


class SessionLanguagesTests(unittest.TestCase):
    def test_probe1_keeps_the_two_languages_it_speaks_and_drops_the_guess(self) -> None:
        romanian = [seg("a", 0.0, 415.0, "ro", 0.86)]
        english = [seg("b", 0.0, 366.0, "en", 0.94)]
        guess = [seg("c", 0.0, 2.0, "es", 0.24)]
        regions = [reg(415.0, romanian), reg(366.0, english), reg(2.0, guess)]
        self.assertEqual(session_languages(CFG, (regions, [])), ["ro", "en"])

    def test_a_session_with_nothing_transcribed_has_no_languages(self) -> None:
        self.assertEqual(session_languages(CFG, ([], [])), [])

    def test_a_language_under_the_share_floor_is_not_a_session_language(self) -> None:
        english = [seg("a", 0.0, 200.0, "en", 0.95)]
        spanish = [seg("b", 0.0, 4.0, "es", 0.99)]
        self.assertEqual(
            session_languages(CFG, ([reg(200.0, english), reg(4.0, spanish)],)), ["en"]
        )


class RetryTests(unittest.TestCase):
    def test_a_short_region_in_a_foreign_language_is_retried_in_the_session_languages(self) -> None:
        backend = FakeBackend({"ro": 0.80, "en": 0.50})
        region = reg(1.8, [seg("estandar de aqui es", 0.0, 1.8, "es", 0.2378)])
        self.assertEqual(
            retry_foreign_regions(CFG, backend, [region], RATE, "mic", ["ro", "en"]), 1
        )
        self.assertEqual(backend.languages, ["ro", "en"])
        self.assertEqual(region.forced_language, "ro")
        self.assertEqual(region.segments[0].language, "ro")

    def test_the_candidate_the_model_was_most_confident_about_wins(self) -> None:
        backend = FakeBackend({"ro": 0.40, "en": 0.90})
        region = reg(1.8, [seg("estandar de aqui es", 0.0, 1.8, "es", 0.2378)])
        retry_foreign_regions(CFG, backend, [region], RATE, "mic", ["ro", "en"])
        self.assertEqual(region.forced_language, "en")

    def test_code_switched_turns_are_left_alone_even_when_the_detection_is_weak(self) -> None:
        # Measured: 59 of probe1's 62 lang-uncertain turns are short Romanian or English
        # turns that mix the two. Rewriting them would replace real speech with guesses.
        backend = FakeBackend({"ro": 0.90, "en": 0.90})
        mixed = [
            reg(3.0, [seg("da, se trimite at some point", 0.0, 3.0, "ro", 0.34)]),
            reg(2.4, [seg("ok hai fa build", 0.0, 2.4, "ro", 0.41)]),
            reg(2.8, [seg("can you see the screen", 0.0, 2.8, "en", 0.30)]),
        ]
        self.assertEqual(
            retry_foreign_regions(CFG, backend, mixed, RATE, "monitor", ["ro", "en"]), 0
        )
        self.assertEqual(backend.languages, [])

    def test_a_long_region_in_a_foreign_language_keeps_its_own_detection(self) -> None:
        backend = FakeBackend({"ro": 0.90, "en": 0.90})
        region = reg(12.0, [seg("una frase completa en espanol", 0.0, 12.0, "es", 0.97)])
        self.assertEqual(
            retry_foreign_regions(CFG, backend, [region], RATE, "monitor", ["ro", "en"]), 0
        )
        self.assertEqual(backend.languages, [])

    def test_retry_is_off_when_the_session_spoke_no_recognizable_language(self) -> None:
        backend = FakeBackend({"ro": 0.9})
        region = reg(1.8, [seg("cu cu", 0.0, 1.8, "es", 0.24)])
        self.assertEqual(retry_foreign_regions(CFG, backend, [region], RATE, "mic", []), 0)
        self.assertEqual(backend.languages, [])

    def test_retry_can_be_switched_off_by_config(self) -> None:
        cfg: Config = replace(CFG, asr=replace(CFG.asr, language_retry_max_s=0.0))
        backend = FakeBackend({"ro": 0.9})
        region = reg(1.8, [seg("cu cu", 0.0, 1.8, "es", 0.24)])
        self.assertEqual(retry_foreign_regions(cfg, backend, [region], RATE, "mic", ["ro"]), 0)

    def test_only_candidates_are_tried(self) -> None:
        backend = FakeBackend({"ro": 0.2, "en": 0.2, "de": 0.2})
        region = reg(1.8, [seg("cu cu", 0.0, 1.8, "hu", 0.4)])
        retry_foreign_regions(CFG, backend, [region], RATE, "mic", ["ro", "en", "de", "fr"])
        self.assertEqual(backend.languages, ["ro", "en", "de"])

    def test_foreign_means_every_segment_left_the_session_languages(self) -> None:
        mixed = reg(1.8, [seg("romana", 0.0, 0.9, "ro", 0.4), seg("english", 0.9, 1.8, "es", 0.4)])
        self.assertFalse(region_language_is_foreign(CFG, mixed, ["ro", "en"]))


class LanguageFlagTests(unittest.TestCase):
    def test_a_forced_region_is_marked_as_chosen_not_detected(self) -> None:
        self.assertEqual(language_flags(CFG, seg("x", 0.0, 1.0, "ro", None), "ro"), ["lang-forced"])

    def test_a_weak_detection_is_marked_uncertain(self) -> None:
        self.assertEqual(
            language_flags(CFG, seg("x", 0.0, 1.0, "es", 0.24), None), ["lang-uncertain"]
        )

    def test_a_clear_detection_carries_no_language_flag(self) -> None:
        self.assertEqual(language_flags(CFG, seg("x", 0.0, 1.0, "en", 0.95), None), [])


if __name__ == "__main__":
    unittest.main()
