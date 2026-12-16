"""Tests for the live console view `notesai start` streams."""

# pyright: reportPrivateUsage=false

import contextlib
import io
import time
import unittest

from notesai.cli import LIVE_HEARTBEAT_S, LiveTurnView, _heartbeat_line
from notesai.output import Turn, render_live_turn


def turn(
    text: str,
    channel: str = "monitor",
    speaker: str = "unknown-2",
    confidence: float = 0.61,
    flags: list[str] | None = None,
) -> Turn:
    """A turn with no wall clock, so the expected clock is derived from t0 alone."""
    return Turn(
        t0=12.0,
        t1=18.0,
        channel=channel,
        speaker=speaker,
        text=text,
        confidence=confidence,
        wall="",
        flags=flags or [],
    )


def capture(view: LiveTurnView, *turns: Turn) -> list[str]:
    """Run the view over turns and return the lines it printed."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        for index, item in enumerate(turns, start=13):
            view(item, index)
    return buffer.getvalue().splitlines()


class RenderLiveTurnTests(unittest.TestCase):
    def test_a_monitor_turn_names_its_channel(self) -> None:
        self.assertEqual(
            render_live_turn(turn("Yeah so the deploy went out"), 13),
            'turn 13  00:00:12  monitor unknown-2 (0.61)  "Yeah so the deploy went out"',
        )

    def test_a_mic_turn_does_not_repeat_the_channel(self) -> None:
        line = render_live_turn(turn("I saw it, tests are green", "mic", "you", 0.88), 14)
        self.assertEqual(line, 'turn 14  00:00:12  you (0.88)  "I saw it, tests are green"')

    def test_flags_travel_with_the_turn(self) -> None:
        line = render_live_turn(turn("mumble", confidence=0.34, flags=["low-confidence"]), 15)
        self.assertEqual(
            line,
            'turn 15  00:00:12  monitor unknown-2 (0.34) [low-confidence]  "mumble"',
        )

    def test_a_turn_is_one_line_however_the_model_split_it(self) -> None:
        line = render_live_turn(turn("one\n  two\tthree"), 16)
        self.assertEqual(line, 'turn 16  00:00:12  monitor unknown-2 (0.61)  "one two three"')

    def test_the_wall_clock_is_local_time_of_day(self) -> None:
        item = turn("salut", confidence=0.9)
        item.wall = "2026-12-14T12:22:03+00:00"
        clock = render_live_turn(item, 17).split("  ")[1]
        self.assertRegex(clock, r"^\d{2}:\d{2}:\d{2}$")


class LiveTurnViewTests(unittest.TestCase):
    def test_enabled_view_prints_one_line_per_turn(self) -> None:
        view = LiveTurnView(True)
        lines = capture(view, turn("first"), turn("second", "mic", "you", 0.9))
        self.assertEqual(len(lines), 2)
        self.assertEqual(view.printed, 2)
        self.assertTrue(lines[1].startswith("turn 14 "))

    def test_disabled_view_prints_nothing(self) -> None:
        view = LiveTurnView(False)
        self.assertEqual(capture(view, turn("first"), turn("second")), [])
        self.assertEqual(view.printed, 0)

    def test_printing_a_turn_marks_capture_as_alive(self) -> None:
        view = LiveTurnView(True)
        capture(view, turn("first"))
        self.assertLess(time.monotonic() - view.last_at, LIVE_HEARTBEAT_S)


class HeartbeatTests(unittest.TestCase):
    def test_a_recent_turn_line_replaces_the_heartbeat(self) -> None:
        view = LiveTurnView(True)
        capture(view, turn("first"))
        self.assertIsNone(_heartbeat_line(view, 14, 412.0, 4.0))

    def test_silence_still_reports_that_capture_is_alive(self) -> None:
        view = LiveTurnView(True)
        view.last_at = time.monotonic() - LIVE_HEARTBEAT_S - 1.0
        self.assertEqual(
            _heartbeat_line(view, 14, 412.0, 20.0),
            "... 14 turns, 412 s captured, 20 s with no new speech",
        )

    def test_a_quiet_run_keeps_the_progress_line_as_it_was(self) -> None:
        view = LiveTurnView(False)
        self.assertEqual(_heartbeat_line(view, 14, 412.0, 15.0), "... 14 turns, 412 s captured")


if __name__ == "__main__":
    unittest.main()
