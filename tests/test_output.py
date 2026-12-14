"""Tests for the markdown and JSONL transcript writers."""

import tempfile
import unittest
from pathlib import Path

from notesai.output import (
    Turn,
    read_jsonl,
    relabel_markdown,
    render_review_section,
    write_jsonl,
    write_markdown,
)


class TurnTests(unittest.TestCase):
    def test_clock_falls_back_to_a_relative_time(self) -> None:
        item = Turn(t0=75.0, t1=80.0, channel="monitor", speaker="ana", text="hi", confidence=0.9)
        self.assertEqual(item.clock(), "00:01:15")

    def test_clock_uses_the_wall_clock_when_present(self) -> None:
        item = Turn(
            t0=0.0,
            t1=2.0,
            channel="monitor",
            speaker="ana",
            text="hi",
            confidence=0.9,
            wall="2026-01-01T10:00:00+02:00",
        )
        self.assertRegex(item.clock(), r"^\d{2}:\d{2}:\d{2}$")


class JsonlTests(unittest.TestCase):
    def test_round_trip_keeps_language_and_flags(self) -> None:
        turns = [
            Turn(
                t0=1.25,
                t1=3.5,
                channel="mic",
                speaker="you",
                text="salut",
                confidence=0.71,
                language="ro",
                similarity=0.62,
                wall="2026-01-01T10:00:00+02:00",
                flags=["lang-uncertain"],
            )
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "turns.jsonl"
            write_jsonl(path, turns)
            loaded = read_jsonl(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].text, "salut")
        self.assertEqual(loaded[0].language, "ro")
        self.assertEqual(loaded[0].flags, ["lang-uncertain"])
        self.assertAlmostEqual(loaded[0].t0, 1.25)
        self.assertAlmostEqual(loaded[0].similarity, 0.62)

    def test_missing_file_reads_as_empty(self) -> None:
        self.assertEqual(read_jsonl(Path("/nonexistent/turns.jsonl")), [])


class MarkdownTests(unittest.TestCase):
    def test_review_queue_lists_unknown_clusters_only(self) -> None:
        turns = [
            Turn(t0=0.0, t1=5.0, channel="monitor", speaker="unknown-1", text="a", confidence=0.9),
            Turn(t0=6.0, t1=10.0, channel="monitor", speaker="unknown-1", text="b", confidence=0.9),
            Turn(
                t0=11.0,
                t1=13.0,
                channel="monitor",
                speaker="ana",
                text="c",
                confidence=0.9,
                flags=["low-confidence"],
            ),
        ]
        section = render_review_section(turns)
        self.assertIn("`unknown-1`: 2 turns, 9 s of speech", section)
        self.assertIn("low-confidence", section)
        self.assertNotIn("`ana`", section)

    def test_empty_review_queue_says_so(self) -> None:
        turns = [Turn(t0=0.0, t1=2.0, channel="mic", speaker="you", text="a", confidence=0.9)]
        self.assertIn("No speakers to identify", render_review_section(turns))

    def test_markdown_carries_front_matter_and_transcript(self) -> None:
        meta: dict[str, object] = {
            "title": "Standup",
            "session": "s1",
            "date": "2026-01-01",
            "status": "final",
            "speakers": ["ana"],
            "turns": 1,
        }
        turns = [Turn(t0=0.0, t1=2.0, channel="monitor", speaker="ana", text="hi", confidence=0.9)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "notes.md"
            write_markdown(path, meta, turns)
            text = path.read_text(encoding="utf-8")
        self.assertIn("Standup", text)
        self.assertIn("**ana** (0.90): hi", text)
        self.assertIn("## Review queue", text)

    def test_no_speech_still_produces_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "notes.md"
            write_markdown(path, {"title": "Quiet"}, [])
            text = path.read_text(encoding="utf-8")
        self.assertIn("No speech captured", text)


class RelabelMarkdownTests(unittest.TestCase):
    """A name change must reach the written transcript, not just the database."""

    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.path = Path(self._folder.name) / "note.md"

    def tearDown(self) -> None:
        self._folder.cleanup()

    def test_front_matter_labels_and_review_queue_all_change(self) -> None:
        self.path.write_text(
            "---\n"
            "speakers: [unknown-6, you]\n"
            "---\n\n"
            "[02:49:31] **unknown-6** (0.61): bun\n\n"
            "## Review queue\n\n"
            "- `unknown-6`: 1 turns, 4 s of speech. Name it with "
            '`notesai enroll unknown-6 "<name>"`\n',
            encoding="utf-8",
        )
        hits = relabel_markdown(self.path, "unknown-6", "Cris")
        text = self.path.read_text(encoding="utf-8")
        self.assertEqual(hits, 4)
        self.assertNotIn("unknown-6", text)
        self.assertIn("speakers: [Cris, you]", text)
        self.assertIn("**Cris** (0.61)", text)

    def test_a_short_label_does_not_rewrite_a_longer_one(self) -> None:
        self.path.write_text("**unknown-6** and **unknown-60**\n", encoding="utf-8")
        relabel_markdown(self.path, "unknown-6", "Cris")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "**Cris** and **unknown-60**\n")

    def test_a_name_with_regex_characters_is_written_literally(self) -> None:
        self.path.write_text("**unknown-6**: bun\n", encoding="utf-8")
        relabel_markdown(self.path, "unknown-6", "Cris (lead)")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "**Cris (lead)**: bun\n")

    def test_an_absent_label_leaves_the_file_alone(self) -> None:
        self.path.write_text("**ana**: bun\n", encoding="utf-8")
        before = self.path.stat().st_mtime_ns
        self.assertEqual(relabel_markdown(self.path, "unknown-6", "Cris"), 0)
        self.assertEqual(self.path.stat().st_mtime_ns, before)

    def test_spoken_names_are_left_alone(self) -> None:
        self.path.write_text(
            "---\n"
            "speakers: [Cris, George, you]\n"
            "---\n\n"
            "## Transcript\n\n"
            "[18:31:11] **you** (0.73): okay George can you go next\n"
            "[18:40:00] **Cris** (0.80): Then we have George.\n"
            "[18:40:04] **George** (0.69): Hello, I am also from Iasi.\n",
            encoding="utf-8",
        )
        hits = relabel_markdown(self.path, "George", "Silviu")
        text = self.path.read_text(encoding="utf-8")
        self.assertEqual(hits, 2)
        self.assertIn("speakers: [Cris, Silviu, you]", text)
        self.assertIn("**Silviu** (0.69)", text)
        self.assertIn("okay George can you go next", text)
        self.assertIn("Then we have George.", text)

    def test_flagged_review_lines_change_and_prose_does_not(self) -> None:
        self.path.write_text(
            "## Review queue\n\n"
            "- 2 flagged turns (see markers in the transcript):\n"
            "  - 18:31:23 unknown-6: voice-mismatch\n"
            "  - 18:31:52 Cris: voice-mismatch\n\n"
            "[18:31:23] **unknown-6** (0.77): the unknown-6 cluster is mine\n",
            encoding="utf-8",
        )
        hits = relabel_markdown(self.path, "unknown-6", "George")
        text = self.path.read_text(encoding="utf-8")
        self.assertEqual(hits, 2)
        self.assertIn("  - 18:31:23 George: voice-mismatch", text)
        self.assertIn("**George** (0.77)", text)
        self.assertIn("the unknown-6 cluster is mine", text)


if __name__ == "__main__":
    unittest.main()
