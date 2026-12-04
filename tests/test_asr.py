"""Tests for whisper output parsing and time-unit handling."""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

from notesai.asr import (
    AsrError,
    capture_stderr,
    detect_language_from_log,
    parse_whisper_json,
    read_log_tail,
)


class ParseWhisperJsonTests(unittest.TestCase):
    def test_command_line_shape_reports_seconds(self) -> None:
        payload = (
            '{"result": {"language": "en", "language probability": 0.91},'
            '"transcription": [{"start_ts": 1.0, "end_ts": 4.0, "text": " hello ",'
            '"avg_logprob": -0.5, "no_speech_prob": 0.12}]}'
        )
        segments = parse_whisper_json(payload, 30.0)
        self.assertEqual(len(segments), 1)
        segment = segments[0]
        self.assertEqual(segment.t0, 1.0)
        self.assertEqual(segment.t1, 4.0)
        self.assertEqual(segment.text, "hello")
        self.assertEqual(segment.language, "en")
        self.assertEqual(segment.language_probability, 0.91)
        self.assertEqual(segment.confidence, round(math.exp(-0.5), 4))
        self.assertEqual(segment.no_speech_prob, 0.12)

    def test_bindings_shape_reports_centiseconds(self) -> None:
        payload = '{"transcription": [{"timestamp0": 100, "timestamp1": 400, "text": "hi"}]}'
        segment = parse_whisper_json(payload, 30.0)[0]
        self.assertEqual(segment.t0, 1.0)

    def test_millisecond_times_are_scaled(self) -> None:
        payload = '{"transcription": [{"timestamp0": 1000, "timestamp1": 2000, "text": "hi"}]}'
        segment = parse_whisper_json(payload, 5.0)[0]
        self.assertAlmostEqual(segment.t0, 1.0, places=6)
        self.assertAlmostEqual(segment.t1, 2.0, places=6)

    def test_times_without_a_duration_are_treated_as_centiseconds(self) -> None:
        payload = '{"transcription": [{"timestamp0": 100, "timestamp1": 400, "text": "hi"}]}'
        segment = parse_whisper_json(payload)[0]
        self.assertAlmostEqual(segment.t0, 1.0, places=6)
        self.assertEqual(segment.t1, 4.0)

    def test_segments_array_is_accepted(self) -> None:
        payload = '{"segments": [{"start_ts": 0.0, "end_ts": 2.0, "text": "ok"}]}'
        segment = parse_whisper_json(payload, 5.0)[0]
        self.assertEqual(segment.text, "ok")

    def test_blank_text_is_dropped(self) -> None:
        payload = '{"transcription": [{"start_ts": 0.0, "end_ts": 2.0, "text": "   "}]}'
        self.assertEqual(parse_whisper_json(payload, 5.0), [])

    def test_document_without_transcription_is_no_speech(self) -> None:
        self.assertEqual(parse_whisper_json('{"result": {"language": "en"}}'), [])

    def test_transcription_that_is_not_an_array_raises(self) -> None:
        with self.assertRaises(AsrError):
            parse_whisper_json('{"transcription": "oops", "segments": 5}')

    def test_non_json_raises(self) -> None:
        with self.assertRaises(AsrError):
            parse_whisper_json("not json at all")


class LanguageDetectionTests(unittest.TestCase):
    """whisper.cpp announces the language per window on its own stderr."""

    def test_strongest_announcement_wins(self) -> None:
        tail = (
            "whisper_full_with_state: auto-detected language: ro (p = 0.984183)\n"
            "whisper_full_with_state: auto-detected language: en (p = 0.789215)\n"
        )
        self.assertEqual(detect_language_from_log(tail, "auto"), ("ro", 0.984183))

    def test_weak_announcement_keeps_its_probability(self) -> None:
        language, probability = detect_language_from_log(
            "auto-detected language: en (p = 0.789215)\n", "auto"
        )
        self.assertEqual(language, "en")
        assert probability is not None
        self.assertLess(probability, 0.8)

    def test_log_without_a_detection_falls_back(self) -> None:
        self.assertEqual(detect_language_from_log("loading model ...\n", "auto"), ("auto", None))


class CaptureStderrTests(unittest.TestCase):
    def test_fd_two_is_captured_and_then_restored(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "whisper.log"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
            try:
                with capture_stderr(fd):
                    os.write(2, b"auto-detected language: ro (p = 0.997962)\n")
                    sys.stderr.write("written through python stderr\n")
                os.write(2, b"written after the block\n")
            finally:
                os.close(fd)
            text = path.read_text(encoding="utf-8")
        self.assertIn("auto-detected language: ro (p = 0.997962)", text)
        self.assertIn("written through python stderr", text)
        self.assertNotIn("written after the block", text)


class ReadLogTailTests(unittest.TestCase):
    """Each transcription call must see only the log its own region wrote."""

    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.path = Path(self._folder.name) / "whisper.log"

    def tearDown(self) -> None:
        self._folder.cleanup()

    def test_the_tail_starts_at_the_offset(self) -> None:
        self.path.write_text("auto-detected language: ro (p = 0.99)\n", encoding="utf-8")
        _, offset = read_log_tail(self.path, 0)
        self.path.write_text(
            self.path.read_text(encoding="utf-8") + "auto-detected language: en (p = 0.91)\n",
            encoding="utf-8",
        )
        tail, next_offset = read_log_tail(self.path, offset)
        self.assertEqual(tail, "auto-detected language: en (p = 0.91)\n")
        self.assertGreater(next_offset, offset)

    def test_a_later_region_keeps_its_own_language(self) -> None:
        self.path.write_text("auto-detected language: ro (p = 0.99)\n", encoding="utf-8")
        _, offset = read_log_tail(self.path, 0)
        self.path.write_text(
            self.path.read_text(encoding="utf-8") + "auto-detected language: en (p = 0.91)\n",
            encoding="utf-8",
        )
        tail, _ = read_log_tail(self.path, offset)
        self.assertEqual(detect_language_from_log(tail, "auto"), ("en", 0.91))

    def test_a_missing_log_keeps_the_offset(self) -> None:
        missing = Path(self._folder.name) / "absent.log"
        tail, offset = read_log_tail(missing, 7)
        self.assertEqual(tail, "")
        self.assertEqual(offset, 7)


if __name__ == "__main__":
    unittest.main()
