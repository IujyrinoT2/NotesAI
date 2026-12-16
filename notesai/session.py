"""Session identity, journal and on-disk layout."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

STATUS_ACTIVE = "active"
STATUS_STOPPED = "stopped"
STATUS_FINALIZED = "finalized"


def _field_int(data: dict[str, object], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"journal field {key!r} must be an integer")
    return int(value)


def _field_float(data: dict[str, object], key: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"journal field {key!r} must be a number")
    return float(value)


def _field_optional_int(data: dict[str, object], key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"journal field {key!r} must be an integer or null")
    return int(value)


def _chunk_list(value: object) -> list[ChunkRecord]:
    if not isinstance(value, list):
        return []
    return [ChunkRecord.from_dict(item) for item in value if isinstance(item, dict)]


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str)]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "meeting"


def new_session_id(title: str, when: datetime) -> str:
    return f"{when.strftime('%Y-%m-%d_%H%M')}_{slugify(title)}"


@dataclass(frozen=True)
class SessionPaths:
    root: Path
    session_id: str

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio" / self.session_id

    @property
    def journal(self) -> Path:
        return self.root / ".state" / f"{self.session_id}.json"

    @property
    def draft_md(self) -> Path:
        return self.root / f"{self.session_id}.draft.md"

    @property
    def draft_jsonl(self) -> Path:
        return self.root / f"{self.session_id}.draft.jsonl"

    @property
    def final_md(self) -> Path:
        return self.root / f"{self.session_id}.md"

    @property
    def final_jsonl(self) -> Path:
        return self.root / f"{self.session_id}.jsonl"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.journal.parent.mkdir(parents=True, exist_ok=True)


@dataclass
class ChunkRecord:
    index: int
    started_at: str
    ended_at: str
    exit_code: int | None
    gap_seconds: float
    seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "exit_code": self.exit_code,
            "gap_seconds": round(self.gap_seconds, 3),
            "seconds": round(self.seconds, 3),
        }

    @staticmethod
    def from_dict(data: dict[str, object]) -> ChunkRecord:
        return ChunkRecord(
            index=_field_int(data, "index", 0),
            started_at=str(data.get("started_at", "")),
            ended_at=str(data.get("ended_at", "")),
            exit_code=_field_optional_int(data, "exit_code"),
            gap_seconds=_field_float(data, "gap_seconds", 0.0),
            seconds=_field_float(data, "seconds", 0.0),
        )


@dataclass
class Journal:
    session_id: str
    title: str
    created_at: str
    status: str
    sink: str
    source: str
    live_model: str
    final_model: str
    language: str
    turns: int
    chunks: list[ChunkRecord]
    log: list[str]
    pid: int | None = None
    backend_intent: str = ""
    daemon_pid: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "created_at": self.created_at,
            "status": self.status,
            "sink": self.sink,
            "source": self.source,
            "live_model": self.live_model,
            "final_model": self.final_model,
            "language": self.language,
            "turns": self.turns,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "log": self.log,
            "pid": self.pid,
            "backend_intent": self.backend_intent,
            "daemon_pid": self.daemon_pid,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path) -> Journal:
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read session journal {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"session journal {path} is not a JSON object")
        data: dict[str, object] = {str(key): value for key, value in loaded.items()}
        chunks = _chunk_list(data.get("chunks", []))
        log_entries = _str_list(data.get("log", []))
        return Journal(
            session_id=str(data["session_id"]),
            title=str(data.get("title", "")),
            created_at=str(data.get("created_at", now_iso())),
            status=str(data.get("status", STATUS_STOPPED)),
            sink=str(data.get("sink", "")),
            source=str(data.get("source", "")),
            live_model=str(data.get("live_model", "")),
            final_model=str(data.get("final_model", "")),
            language=str(data.get("language", "")),
            turns=_field_int(data, "turns", 0),
            chunks=chunks,
            log=log_entries,
            pid=_field_optional_int(data, "pid"),
            backend_intent=str(data.get("backend_intent", "")),
            daemon_pid=_field_optional_int(data, "daemon_pid"),
        )

    def add_log(self, message: str) -> None:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        self.log.append(f"{stamp} {message}")

    def bump_turns(self, count: int = 1) -> None:
        self.turns += count

    @property
    def last_chunk(self) -> ChunkRecord | None:
        return self.chunks[-1] if self.chunks else None

    @property
    def captured_seconds(self) -> float:
        return sum(max(0.0, chunk.gap_seconds) for chunk in self.chunks)


def find_active_session(root: Path) -> Journal | None:
    """Return the most recently created session that is still marked active."""
    if not root.is_dir():
        return None
    candidates: list[tuple[str, Journal]] = []
    for path in sorted(root.glob(".state/*.json")):
        journal = Journal.load(path)
        if journal.status == STATUS_ACTIVE:
            candidates.append((journal.created_at, journal))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def list_sessions(root: Path) -> list[Journal]:
    if not root.is_dir():
        return []
    journals = [Journal.load(path) for path in sorted(root.glob(".state/*.json"))]
    journals.sort(key=lambda journal: journal.created_at, reverse=True)
    return journals
