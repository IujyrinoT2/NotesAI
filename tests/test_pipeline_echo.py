"""Tests for headset-leakage suppression between the two capture channels."""

# pyright: reportPrivateUsage=false
import unittest
from dataclasses import replace

from notesai.config import Config, load_config
from notesai.output import Turn
from notesai.pipeline import _drop_leakage, _text_key


def echo_cfg(text_similarity: float = 0.82, window_s: float = 2.0, dedupe: bool = True) -> Config:
    base = load_config()
    echo = replace(base.echo, text_similarity=text_similarity, window_s=window_s, dedupe=dedupe)
    return replace(base, echo=echo)


def turn(channel: str, t0: float, t1: float, text: str, speaker: str = "you") -> Turn:
    return Turn(t0=t0, t1=t1, channel=channel, speaker=speaker, text=text, confidence=0.9)


class TextKeyTests(unittest.TestCase):
    def test_case_and_punctuation_are_dropped(self) -> None:
        self.assertEqual(_text_key("  PCC este, prioritatea acum! "), "pcc este prioritatea acum")
        self.assertEqual(_text_key("PCM-ul e mai încolo"), _text_key("pcm-ul   E MAI ÎNCOLO"))

    def test_punctuation_only_text_has_no_key(self) -> None:
        self.assertEqual(_text_key("...  !!"), "")


class LeakageTests(unittest.TestCase):
    def test_mic_turn_repeating_a_monitor_turn_is_dropped(self) -> None:
        turns = [
            turn("monitor", 0.0, 4.0, "PCM-ul e mai încolo, venim înapoi.", "unknown-6"),
            turn("mic", 1.0, 4.5, "PCM-ul e mai încolo, venim înapoi."),
        ]
        kept, dropped = _drop_leakage(echo_cfg(), turns)
        self.assertEqual(dropped, 1)
        self.assertEqual([item.channel for item in kept], ["monitor"])

    def test_punctuation_differences_still_count_as_leakage(self) -> None:
        turns = [
            turn("monitor", 0.0, 3.0, "Salut tuturor.", "unknown-6"),
            turn("mic", 0.5, 3.2, "salut, tuturor!"),
        ]
        self.assertEqual(_drop_leakage(echo_cfg(), turns)[1], 1)

    def test_the_same_words_outside_the_window_are_kept(self) -> None:
        turns = [
            turn("monitor", 0.0, 4.0, "PCM-ul e mai încolo.", "unknown-6"),
            turn("mic", 60.0, 64.0, "PCM-ul e mai încolo."),
        ]
        kept, dropped = _drop_leakage(echo_cfg(), turns)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(kept), 2)

    def test_overlapping_but_different_speech_is_kept(self) -> None:
        turns = [
            turn("monitor", 0.0, 4.0, "salut tuturor", "unknown-6"),
            turn("mic", 0.5, 4.0, "hai să închidem ședința"),
        ]
        self.assertEqual(_drop_leakage(echo_cfg(), turns)[1], 0)

    def test_monitor_turns_are_never_dropped_here(self) -> None:
        turns = [
            turn("monitor", 0.0, 4.0, "hai să închidem", "unknown-6"),
            turn("mic", 0.5, 4.0, "hai să închidem"),
            turn("monitor", 1.0, 3.0, "hai să închidem", "unknown-6"),
        ]
        kept, dropped = _drop_leakage(echo_cfg(), turns)
        self.assertEqual(dropped, 1)
        self.assertEqual(sum(1 for item in kept if item.channel == "monitor"), 2)

    def test_dedupe_can_be_switched_off(self) -> None:
        turns = [
            turn("monitor", 0.0, 4.0, "hai să închidem", "unknown-6"),
            turn("mic", 0.5, 4.0, "hai să închidem"),
        ]
        kept, dropped = _drop_leakage(echo_cfg(dedupe=False), turns)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(kept), 2)

    def test_a_higher_threshold_lets_near_matches_through(self) -> None:
        turns = [
            turn("monitor", 0.0, 4.0, "închideți microfonul te rog", "unknown-6"),
            turn("mic", 0.5, 4.0, "închideți microfonul"),
        ]
        self.assertEqual(_drop_leakage(echo_cfg(text_similarity=0.99), turns)[1], 0)


if __name__ == "__main__":
    unittest.main()
