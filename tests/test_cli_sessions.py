"""Tests for resolving session ids, including short titles like `probe1`."""

# pyright: reportPrivateUsage=false
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from notesai.cli import _session_slug, resolve_session
from notesai.config import load_config
from notesai.session import Journal, SessionPaths

IDS = [
    "2026-11-04_0249_probe1",
    "2026-11-04_2256_probe10",
    "2026-11-05_0005_probe12",
]
CREATED = {
    IDS[0]: "2026-11-04T02:49:00+02:00",
    IDS[1]: "2026-11-04T22:56:00+02:00",
    IDS[2]: "2026-11-05T00:05:00+02:00",
}


class SessionLookupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        notes = Path(self._folder.name)
        base = load_config()
        self.cfg = replace(base, paths=replace(base.paths, notes=notes))
        for session_id in IDS:
            journal = Journal(
                session_id=session_id,
                title=session_id.split("_", 2)[2],
                created_at=CREATED[session_id],
                status="finalized",
                sink="sink.monitor",
                source="source",
                live_model="ggml-large-v3-turbo.bin",
                final_model="ggml-large-v3-q5_0.bin",
                language="",
                turns=0,
                chunks=[],
                log=[],
            )
            journal.save(SessionPaths(notes, session_id).journal)

    def tearDown(self) -> None:
        self._folder.cleanup()

    def resolve(self, session_id: str | None) -> str | None:
        with contextlib.redirect_stdout(io.StringIO()):
            found = resolve_session(self.cfg, session_id)
        return None if found is None else found[1].session_id

    def test_the_exact_id_still_works(self) -> None:
        self.assertEqual(self.resolve(IDS[0]), IDS[0])

    def test_a_slug_that_belongs_to_one_session_resolves(self) -> None:
        self.assertEqual(self.resolve("probe1"), IDS[0])
        self.assertEqual(self.resolve("probe10"), IDS[1])

    def test_a_fragment_matching_several_sessions_is_refused(self) -> None:
        self.assertIsNone(self.resolve("probe"))

    def test_an_unknown_id_is_refused(self) -> None:
        self.assertIsNone(self.resolve("nothing-like-this"))

    def test_no_id_picks_the_most_recent_session(self) -> None:
        self.assertEqual(self.resolve(None), IDS[2])

    def test_slug_helper_keeps_underscores_in_titles(self) -> None:
        self.assertEqual(_session_slug("2026-11-04_0249_probe1"), "probe1")
        self.assertEqual(_session_slug("2026-11-04_0249_standup_meeting"), "standup_meeting")

    def test_backend_intent_survives_a_journal_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(
                session_id="2026-11-05_1200_intent",
                title="intent",
                created_at="2026-11-05T12:00:00+02:00",
                status="stopped",
                sink="sink.monitor",
                source="source",
                live_model="ggml-large-v3-turbo.bin",
                final_model="ggml-large-v3-q5_0.bin",
                language="",
                turns=0,
                chunks=[],
                log=[],
                backend_intent="cpu",
                daemon_pid=4242,
            )
            path = SessionPaths(Path(folder), journal.session_id).journal
            journal.save(path)
            self.assertEqual(Journal.load(path).backend_intent, "cpu")
            self.assertEqual(Journal.load(path).daemon_pid, 4242)
            old = json.loads(path.read_text(encoding="utf-8"))
            old.pop("daemon_pid")
            old.pop("backend_intent")
            path.write_text(json.dumps(old), encoding="utf-8")
            legacy = Journal.load(path)
            self.assertIsNone(legacy.daemon_pid)
            self.assertEqual(legacy.backend_intent, "")


if __name__ == "__main__":
    unittest.main()
