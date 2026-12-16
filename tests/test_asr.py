"""Tests for whisper output parsing and time-unit handling."""

# pyright: reportPrivateUsage=false
import math
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from notesai.asr import (
    _FORM_BOUNDARY,
    BYTES_PER_GB,
    AsrError,
    _multipart_form,
    capture_stderr,
    choose_backend,
    detect_language_from_log,
    fill_language_probability,
    make_backend,
    parse_vram_report,
    parse_whisper_json,
    read_log_tail,
    whisper_cli_command,
)
from notesai.config import load_config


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

    def test_server_verbose_json_keeps_segment_times(self) -> None:
        # The shape whisper-server's /inference returns for response_format=verbose_json.
        payload = (
            '{"task": "transcribe", "language": "english", "duration": 15.0,'
            '"detected_language": "english", "detected_language_probability": 0.9956,'
            '"language_probabilities": {"en": 0.9956},'
            '"segments": [{"id": 0, "text": " page that you found out yesterday.",'
            '"start": 0.0, "end": 7.0, "avg_logprob": -0.15, "no_speech_prob": 1e-11},'
            '{"id": 1, "text": " Data on query invalidate.", "start": 7.0, "end": 10.5,'
            '"avg_logprob": -0.2, "no_speech_prob": 0.0}]}'
        )
        segments = parse_whisper_json(payload, 15.0)
        self.assertEqual([(s.t0, s.t1) for s in segments], [(0.0, 7.0), (7.0, 10.5)])
        self.assertEqual(segments[0].language, "en")
        self.assertEqual(segments[0].language_probability, 0.9956)
        self.assertEqual(segments[0].confidence, round(math.exp(-0.15), 4))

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


class VramReportTests(unittest.TestCase):
    """`rocm-smi` changed the field names it prints for VRAM."""

    def test_rocm_7_reports_total_and_used_so_free_is_the_difference(self) -> None:
        report = (
            "GPU[0]\t\t: VRAM Total Memory (B): 25753026560\n"
            "GPU[0]\t\t: VRAM Total Used Memory (B): 24761229312\n"
        )
        self.assertEqual(parse_vram_report(report), 25753026560 - 24761229312)

    def test_an_older_build_reporting_available_directly_still_works(self) -> None:
        report = "GPU[0]\t\t: VRAM Total Available Memory (B): 21474836480\n"
        self.assertEqual(parse_vram_report(report), 21474836480)

    def test_every_gpu_is_counted(self) -> None:
        report = (
            "GPU[0]\t\t: VRAM Total Memory (B): 1000000000\n"
            "GPU[0]\t\t: VRAM Total Used Memory (B): 400000000\n"
            "GPU[1]\t\t: VRAM Total Memory (B): 2000000000\n"
            "GPU[1]\t\t: VRAM Total Used Memory (B): 500000000\n"
        )
        self.assertEqual(parse_vram_report(report), 2100000000)

    def test_a_fully_occupied_card_is_not_free(self) -> None:
        report = (
            "GPU[0]\t\t: VRAM Total Memory (B): 100\nGPU[0]\t\t: VRAM Total Used Memory (B): 100\n"
        )
        self.assertIsNone(parse_vram_report(report))

    def test_a_report_without_memory_lines_is_not_a_measurement(self) -> None:
        self.assertIsNone(parse_vram_report("GPU[0]\t\t: Temperature (C): 41\n"))


class WhisperJsonFileTests(unittest.TestCase):
    """whisper.cpp 1.9 writes a JSON file instead of printing JSON."""

    payload = (
        '{"systeminfo": "x", "model": {}, "params": {}, '
        '"result": {"language": "ro"}, '
        '"transcription": [{"timestamps": {"from": "00:00:00,000", "to": "00:00:03,800"}, '
        '"offsets": {"from": 0, "to": 3800}, "text": " Bună ziua", '
        '"tokens": [{"text": "[_BEG_]", "p": 1}, {"text": " Bună", "p": 0.9}, '
        '{"text": " ziua", "p": 0.7}]}]}'
    )

    def test_offsets_are_read_as_milliseconds(self) -> None:
        segment = parse_whisper_json(self.payload, 20.0)[0]
        self.assertEqual(segment.t0, 0.0)
        self.assertEqual(segment.t1, 3.8)
        self.assertEqual(segment.text, "Bună ziua")
        self.assertEqual(segment.language, "ro")
        self.assertIsNone(segment.language_probability)

    def test_short_offsets_are_not_mistaken_for_centiseconds(self) -> None:
        # 3800 read as centiseconds would land on 38 s inside a 20 s region.
        segment = parse_whisper_json(self.payload, 20.0)[0]
        self.assertLessEqual(segment.t1, 20.0)

    def test_token_probabilities_become_the_confidence(self) -> None:
        segment = parse_whisper_json(self.payload, 20.0)[0]
        self.assertEqual(segment.confidence, 0.8)

    def test_language_probability_is_recovered_from_the_stderr_log(self) -> None:
        segments = parse_whisper_json(self.payload, 20.0)
        filled = fill_language_probability(segments, "auto-detected language: ro (p = 0.94)\n")
        self.assertEqual(filled[0].language_probability, 0.94)

    def test_an_existing_probability_is_not_overwritten(self) -> None:
        segments = parse_whisper_json(self.payload, 20.0)
        known = [replace(segment, language_probability=0.99) for segment in segments]
        filled = fill_language_probability(known, "auto-detected language: en (p = 0.20)\n")
        self.assertEqual(filled[0].language_probability, 0.99)


class ChooseBackendTests(unittest.TestCase):
    """The --gpu / --cpu overrides and the VRAM guard."""

    def setUp(self) -> None:
        base = load_config()
        # Any real binary stands in for a ROCm whisper.cpp in these tests.
        self.cfg = replace(base, asr=replace(base.asr, gpu_command="python"))
        # A guard low enough to be met by the fake 20 GB reading below.

    def test_gpu_is_chosen_when_enough_vram_is_free(self) -> None:
        with patch("notesai.asr.free_vram_bytes", return_value=20 * BYTES_PER_GB):
            choice = choose_backend(self.cfg, "final")
        self.assertEqual(choice.kind, "hip-cli")
        self.assertEqual(choice.model, self.cfg.asr.gpu_final_model)

    def test_cpu_is_chosen_when_the_card_is_busy(self) -> None:
        with patch("notesai.asr.free_vram_bytes", return_value=1 * BYTES_PER_GB):
            choice = choose_backend(self.cfg, "final")
        self.assertEqual(choice.kind, "cpu")
        self.assertIn("VRAM free", choice.reason)

    def test_cpu_override_keeps_the_gpu_free_even_when_it_is_ready(self) -> None:
        with patch("notesai.asr.free_vram_bytes", return_value=20 * BYTES_PER_GB):
            choice = choose_backend(self.cfg, "final", force="cpu")
        self.assertEqual(choice.kind, "cpu")
        self.assertIn("--cpu", choice.reason)

    def test_gpu_override_refuses_instead_of_falling_back(self) -> None:
        with (
            patch("notesai.asr.free_vram_bytes", return_value=1 * BYTES_PER_GB),
            self.assertRaises(AsrError) as caught,
        ):
            choose_backend(self.cfg, "final", force="gpu")

        self.assertIn("--gpu requested but", str(caught.exception))

    def test_the_gpu_server_is_the_live_default(self) -> None:
        with (
            patch("notesai.asr.find_whisper_server", return_value="/usr/bin/whisper-server"),
            patch("notesai.asr.free_vram_bytes", return_value=20 * BYTES_PER_GB),
        ):
            choice = choose_backend(self.cfg, "live")
        self.assertEqual(choice.kind, "server")
        self.assertEqual(choice.model, self.cfg.asr.gpu_live_model)

    def test_live_falls_back_to_cpu_when_the_card_is_busy(self) -> None:
        with (
            patch("notesai.asr.find_whisper_server", return_value="/usr/bin/whisper-server"),
            patch("notesai.asr.free_vram_bytes", return_value=1 * BYTES_PER_GB),
        ):
            choice = choose_backend(self.cfg, "live")
        self.assertEqual(choice.kind, "cpu")
        self.assertEqual(choice.model, self.cfg.asr.live_model)
        self.assertIn("VRAM free", choice.reason)

    def test_live_cpu_override_never_reads_the_card(self) -> None:
        with (
            patch("notesai.asr.find_whisper_server", return_value="/usr/bin/whisper-server"),
            patch("notesai.asr.free_vram_bytes"),
        ):
            choice = choose_backend(self.cfg, "live", force="cpu")
        self.assertEqual(choice.kind, "cpu")
        self.assertIn("--cpu", choice.reason)

    def test_live_gpu_override_refuses_when_no_server_is_installed(self) -> None:
        with (
            patch("notesai.asr.find_whisper_server", return_value=None),
            patch("notesai.asr.free_vram_bytes", return_value=20 * BYTES_PER_GB),
            self.assertRaises(AsrError) as caught,
        ):
            choose_backend(self.cfg, "live", force="gpu")

        self.assertIn("--gpu requested but", str(caught.exception))

    def test_a_server_that_will_not_boot_falls_back_to_cpu(self) -> None:
        with (
            patch("notesai.asr.find_whisper_server", return_value="/usr/bin/whisper-server"),
            patch("notesai.asr.free_vram_bytes", return_value=20 * BYTES_PER_GB),
            patch(
                "notesai.asr.WhisperServerLive",
                side_effect=AsrError("server exited during boot"),
            ) as server,
        ):
            _, choice = make_backend(self.cfg, "live")
        self.assertTrue(server.called)
        self.assertEqual(choice.kind, "cpu")
        self.assertEqual(choice.model, self.cfg.asr.live_model)
        self.assertIn("server boot failed", choice.reason)


class WhisperCliCommandTests(unittest.TestCase):
    """The GPU path shells out, so its arguments are worth pinning down."""

    def build(self, language: str) -> list[str]:
        return whisper_cli_command(
            "whisper-cli",
            "/models/ggml.bin",
            16,
            "/tmp/out",
            "/tmp/a.wav",
            language,
            2.4,
            -1.0,
            0.6,
        )

    def test_an_unset_language_still_asks_for_auto_detect(self) -> None:
        command = self.build("")
        language = command[command.index("-l") + 1]
        self.assertEqual(language, "auto")

    def test_a_forced_language_is_passed_through(self) -> None:
        command = self.build("ro")
        self.assertEqual(command[command.index("-l") + 1], "ro")

    def test_output_is_a_json_file_next_to_the_out_base(self) -> None:
        command = self.build("")
        self.assertIn("-ojf", command)
        self.assertEqual(command[command.index("-of") + 1], "/tmp/out")

    def test_the_configured_hallucination_thresholds_reach_the_gpu(self) -> None:
        # whisper.cpp has its own defaults; the CPU backend reads them from config.toml.
        command = self.build("")
        self.assertEqual(command[command.index("-et") + 1], "2.4")
        self.assertEqual(command[command.index("-lpt") + 1], "-1.0")
        self.assertEqual(command[command.index("-nth") + 1], "0.6")

    def test_non_speech_tokens_are_suppressed_like_the_cpu_backend(self) -> None:
        self.assertIn("-sns", self.build(""))


class ServerFormTests(unittest.TestCase):
    """The inference body must match what server.cpp compares verbatim."""

    def body(self) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
            handle.write(b"RIFFjunk")
            handle.flush()
            return _multipart_form(
                handle.name, {"response_format": "verbose_json", "language": "auto"}
            )

    def parts(self, body: bytes) -> dict[str, str]:
        marker = b"--" + _FORM_BOUNDARY.encode()
        found: dict[str, str] = {}
        for part in body.split(marker)[1:-1]:
            name = part.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
            found[name] = part.split(b"\r\n\r\n", 1)[1][:-2].decode()
        return found

    def test_field_values_carry_no_trailing_crlf(self) -> None:
        fields = self.parts(self.body())
        self.assertEqual(fields["response_format"], "verbose_json")
        self.assertEqual(fields["language"], "auto")

    def test_body_ends_with_the_closing_boundary(self) -> None:
        body = self.body()
        closing = ("--" + _FORM_BOUNDARY + "--\r\n").encode()
        self.assertTrue(body.endswith(closing))
        self.assertIn(b'filename="block.wav"', body)
        self.assertIn(b"RIFFjunk", body)


if __name__ == "__main__":
    unittest.main()
