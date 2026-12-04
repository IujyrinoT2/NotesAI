"""Voiceprint store: enrolled names and pending unknown clusters."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS speakers (
    name TEXT PRIMARY KEY,
    embedding BLOB NOT NULL,
    samples INTEGER NOT NULL DEFAULT 0,
    seconds REAL NOT NULL DEFAULT 0,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clusters (
    id TEXT PRIMARY KEY,
    embedding BLOB NOT NULL,
    samples INTEGER NOT NULL DEFAULT 0,
    seconds REAL NOT NULL DEFAULT 0,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    channel TEXT NOT NULL
);
"""


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def normalize(embedding: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(embedding))
    if norm == 0.0:
        return embedding.astype(np.float32)
    return (embedding / norm).astype(np.float32)


@dataclass(frozen=True)
class Match:
    label: str
    similarity: float
    named: bool


@dataclass(frozen=True)
class SpeakerInfo:
    name: str
    samples: int
    seconds: float


@dataclass(frozen=True)
class ClusterInfo:
    id: str
    samples: int
    seconds: float
    first_seen: str
    last_seen: str
    channel: str


DEFAULT_MERGE_FLOOR = 0.35


def dominant_group(vectors: list[np.ndarray], threshold: float) -> list[int]:
    """Indices of the largest mutually-similar group among normalized vectors.

    This is how one voiceprint gets built out of many short turns: the group that
    agrees with itself is treated as the voice, and everything outside it is left out.
    """
    best: list[int] = []
    for seed in range(len(vectors)):
        group = [
            other
            for other in range(len(vectors))
            if other == seed or cosine(vectors[seed], vectors[other]) >= threshold
        ]
        if len(group) > len(best):
            best = group
    return best


class VoiceprintStore:
    def __init__(self, db_path: Path, merge_floor: float = DEFAULT_MERGE_FLOOR) -> None:
        self.db_path = db_path
        self.merge_floor = merge_floor
        self.enrollment_refusals = 0
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def named(self) -> list[SpeakerInfo]:
        rows = self.conn.execute(
            "SELECT name, samples, seconds FROM speakers ORDER BY name"
        ).fetchall()
        return [
            SpeakerInfo(str(name), int(samples), float(seconds)) for name, samples, seconds in rows
        ]

    def clusters(self) -> list[ClusterInfo]:
        rows = self.conn.execute(
            "SELECT id, samples, seconds, first_seen, last_seen, channel FROM clusters ORDER BY id"
        ).fetchall()
        return [
            ClusterInfo(
                id=str(row[0]),
                samples=int(row[1]),
                seconds=float(row[2]),
                first_seen=str(row[3]),
                last_seen=str(row[4]),
                channel=str(row[5]),
            )
            for row in rows
        ]

    def _named_embedding(self, name: str) -> np.ndarray | None:
        row = self.conn.execute("SELECT embedding FROM speakers WHERE name = ?", (name,)).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32)

    def lookup(self, embedding: np.ndarray, threshold: float) -> Match | None:
        best: Match | None = None
        for info in self.named():
            stored = self._named_embedding(info.name)
            if stored is None:
                continue
            similarity = cosine(embedding, stored)
            if best is None or similarity > best.similarity:
                best = Match(label=info.name, similarity=similarity, named=True)
        if best is not None and best.similarity >= threshold:
            return best
        return None

    def similarity_for(self, name: str, embedding: np.ndarray) -> float | None:
        stored = self._named_embedding(name)
        if stored is None:
            return None
        return cosine(embedding, stored)

    def enroll(
        self,
        name: str,
        embedding: np.ndarray,
        seconds: float,
        updated: str,
        force: bool = False,
    ) -> bool:
        """Add one sample to a named voiceprint.

        `force=False` refuses a sample that does not look like the voice already on
        file, which is what kept `you` from ever becoming a usable print: unrelated
        vectors averaged together point in no speaker's direction.
        """
        vector = normalize(embedding)
        existing = self.conn.execute(
            "SELECT embedding, samples, seconds FROM speakers WHERE name = ?", (name,)
        ).fetchone()
        if existing is None:
            self.conn.execute(
                "INSERT INTO speakers (name, embedding, samples, seconds, updated) "
                "VALUES (?, ?, 1, ?, ?)",
                (name, vector.tobytes(), seconds, updated),
            )
        else:
            stored = np.frombuffer(existing[0], dtype=np.float32)
            if not force and cosine(vector, stored) < self.merge_floor:
                self.enrollment_refusals += 1
                return False
            count = int(existing[1])
            total = float(existing[2]) + seconds
            merged = normalize((stored * count + vector) / (count + 1))
            self.conn.execute(
                "UPDATE speakers SET embedding = ?, samples = ?, seconds = ?, "
                "updated = ? WHERE name = ?",
                (merged.tobytes(), count + 1, total, updated, name),
            )
        self.conn.commit()
        return True

    def _next_cluster_id(self) -> str:
        highest = 0
        for info in self.clusters():
            suffix = info.id.rsplit("-", 1)[-1]
            if suffix.isdigit():
                highest = max(highest, int(suffix))
        return f"unknown-{highest + 1}"

    def assign_cluster(
        self,
        embedding: np.ndarray,
        threshold: float,
        channel: str,
        stamp: str,
        seconds: float,
    ) -> Match:
        vector = normalize(embedding)
        best_id = ""
        best_similarity = 0.0
        for info in self.clusters():
            row = self.conn.execute(
                "SELECT embedding FROM clusters WHERE id = ?", (info.id,)
            ).fetchone()
            if row is None:
                continue
            stored = np.frombuffer(row[0], dtype=np.float32)
            similarity = cosine(vector, stored)
            if similarity > best_similarity:
                best_similarity = similarity
                best_id = info.id
        if best_id and best_similarity >= threshold:
            row = self.conn.execute(
                "SELECT embedding, samples FROM clusters WHERE id = ?", (best_id,)
            ).fetchone()
            if row is not None:
                stored = np.frombuffer(row[0], dtype=np.float32)
                count = int(row[1])
                merged = normalize((stored * count + vector) / (count + 1))
                self.conn.execute(
                    "UPDATE clusters SET embedding = ?, samples = samples + 1, "
                    "seconds = seconds + ?, last_seen = ? WHERE id = ?",
                    (merged.tobytes(), seconds, stamp, best_id),
                )
                self.conn.commit()
            return Match(label=best_id, similarity=best_similarity, named=False)

        new_id = self._next_cluster_id()
        self.conn.execute(
            "INSERT INTO clusters (id, embedding, samples, seconds, "
            "first_seen, last_seen, channel) "
            "VALUES (?, ?, 1, ?, ?, ?, ?)",
            (new_id, vector.tobytes(), seconds, stamp, stamp, channel),
        )
        self.conn.commit()
        return Match(label=new_id, similarity=1.0, named=False)

    def promote_cluster(self, cluster_id: str, name: str, stamp: str) -> SpeakerInfo:
        row = self.conn.execute(
            "SELECT embedding, samples, seconds FROM clusters WHERE id = ?", (cluster_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no such cluster: {cluster_id}")
        vector = normalize(np.frombuffer(row[0], dtype=np.float32))
        self.conn.execute("DELETE FROM clusters WHERE id = ?", (cluster_id,))
        self.conn.commit()
        self.enroll(name, vector, float(row[2]), stamp, force=True)
        self.conn.execute("UPDATE speakers SET samples = ? WHERE name = ?", (int(row[1]), name))
        self.conn.commit()
        info = self.conn.execute(
            "SELECT name, samples, seconds FROM speakers WHERE name = ?", (name,)
        ).fetchone()
        return SpeakerInfo(str(info[0]), int(info[1]), float(info[2]))

    def remove(self, name: str) -> bool:
        """Delete an enrolled voiceprint. False when that name was not enrolled."""
        cursor = self.conn.execute("DELETE FROM speakers WHERE name = ?", (name,))
        self.conn.commit()
        return cursor.rowcount > 0

    def drop_cluster(self, cluster_id: str) -> None:
        self.conn.execute("DELETE FROM clusters WHERE id = ?", (cluster_id,))
        self.conn.commit()

    def rename(self, old: str, new: str, stamp: str) -> None:
        row = self.conn.execute(
            "SELECT embedding, samples, seconds FROM speakers WHERE name = ?", (old,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no such speaker: {old}")
        self.conn.execute("DELETE FROM speakers WHERE name = ?", (old,))
        self.conn.execute(
            "INSERT INTO speakers (name, embedding, samples, seconds, updated) "
            "VALUES (?, ?, ?, ?, ?)",
            (new, row[0], int(row[1]), float(row[2]), stamp),
        )
        self.conn.commit()
