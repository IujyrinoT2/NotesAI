"""Tests for the voiceprint and speaker-cluster store."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from notesai.speakers import VoiceprintStore, dominant_group

STAMP = "2026-01-01T10:00:00+00:00"
DIM = 24


def axis(index: int) -> np.ndarray:
    value = np.zeros(DIM, dtype=np.float32)
    value[index] = 1.0
    return value


def tilted(index: int, similarity: float) -> np.ndarray:
    """A vector whose cosine with `axis(0)` is exactly `similarity`."""
    value = np.zeros(DIM, dtype=np.float32)
    value[0] = similarity
    value[index] = (1.0 - similarity * similarity) ** 0.5
    return value


def vector(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)


class VoiceprintStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.store = VoiceprintStore(Path(self._folder.name) / "voices.db")

    def tearDown(self) -> None:
        self.store.close()
        self._folder.cleanup()

    def test_enrolled_voice_is_matched(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        match = self.store.lookup(vector(1) * 1.05, 0.55)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.label, "ana")
        self.assertTrue(match.named)
        self.assertGreater(match.similarity, 0.99)

    def test_unrelated_voice_is_not_matched(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.assertIsNone(self.store.lookup(vector(7), 0.55))

    def test_store_survives_reopening(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.store.close()
        reopened = VoiceprintStore(Path(self._folder.name) / "voices.db")
        try:
            self.assertIsNotNone(reopened.lookup(vector(1), 0.55))
        finally:
            reopened.close()
        self.store = VoiceprintStore(Path(self._folder.name) / "voices.db")

    def test_clusters_absorb_close_embeddings_and_split_far_ones(self) -> None:
        first = self.store.assign_cluster(vector(3), 0.45, "monitor", STAMP, 3.0)
        again = self.store.assign_cluster(vector(3) * 0.98, 0.45, "monitor", STAMP, 2.0)
        self.assertEqual(first.label, again.label)
        self.assertEqual(first.label, "unknown-1")
        other = self.store.assign_cluster(vector(11), 0.45, "monitor", STAMP, 1.5)
        self.assertEqual(other.label, "unknown-2")

    def test_promoted_cluster_looks_up_by_name(self) -> None:
        cluster = self.store.assign_cluster(vector(5), 0.45, "monitor", STAMP, 5.0)
        self.store.promote_cluster(cluster.label, "bogdan", STAMP)
        match = self.store.lookup(vector(5), 0.55)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.label, "bogdan")

    def test_rename_moves_the_voiceprint(self) -> None:
        self.store.enroll("ana", vector(2), 3.0, STAMP)
        self.store.rename("ana", "Ana M", STAMP)
        match = self.store.lookup(vector(2), 0.55)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.label, "Ana M")

    def test_enrolling_twice_averages_the_embedding(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.store.enroll("ana", vector(1) + 0.2, 4.0, STAMP)
        similarity = self.store.similarity_for("ana", vector(1))
        assert similarity is not None
        self.assertGreater(similarity, 0.9)

    def test_removing_a_voiceprint_stops_matching(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.assertTrue(self.store.remove("ana"))
        self.assertIsNone(self.store.lookup(vector(1), 0.55))
        self.assertFalse(self.store.remove("ana"))

    def test_removing_a_voiceprint_keeps_clusters(self) -> None:
        cluster = self.store.assign_cluster(vector(6), 0.45, "monitor", STAMP, 4.0)
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.assertTrue(self.store.remove("ana"))
        self.assertEqual([info.id for info in self.store.clusters()], [cluster.label])

    def test_enroll_refuses_a_voice_that_does_not_match(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.assertFalse(self.store.enroll("ana", tilted(1, 0.2), 4.0, STAMP))
        self.assertEqual(self.store.named()[0].samples, 1)
        self.assertEqual(self.store.enrollment_refusals, 1)

    def test_forced_enroll_overrides_the_floor(self) -> None:
        self.store.enroll("ana", vector(1), 4.0, STAMP)
        self.assertTrue(self.store.enroll("ana", axis(1), 4.0, STAMP, force=True))
        self.assertEqual(self.store.named()[0].samples, 2)

    def test_a_lower_merge_floor_lets_a_distant_voice_in(self) -> None:
        lenient = VoiceprintStore(Path(self._folder.name) / "lenient.db", 0.1)
        try:
            lenient.enroll("ana", axis(0), 4.0, STAMP)
            self.assertTrue(lenient.enroll("ana", tilted(1, 0.2), 4.0, STAMP))
        finally:
            lenient.close()

    def test_dominant_group_keeps_only_the_agreeing_vectors(self) -> None:
        vectors = [vector(1), vector(1) * 1.05, vector(1) * 0.95, vector(7), vector(9)]
        self.assertEqual(dominant_group(vectors, 0.55), [0, 1, 2])
        self.assertEqual(dominant_group([], 0.55), [])


if __name__ == "__main__":
    unittest.main()
