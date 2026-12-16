"""Transcript writers: markdown for humans, JSONL for machines."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Turn:
    t0: float
    t1: float
    channel: str
    speaker: str
    text: str
    confidence: float
    language: str = "auto"
    similarity: float = 0.0
    wall: str = ""
    flags: list[str] = field(default_factory=list)

    def duration(self) -> float:
        return max(0.0, self.t1 - self.t0)

    def to_json(self) -> dict[str, object]:
        return {
            "t0": round(self.t0, 3),
            "t1": round(self.t1, 3),
            "ch": self.channel,
            "spk": self.speaker,
            "conf": round(self.confidence, 3),
            "lang": self.language,
            "sim": round(self.similarity, 3),
            "wall": self.wall,
            "flags": self.flags,
            "text": self.text,
        }

    @staticmethod
    def from_json(payload: dict[str, object]) -> Turn:
        flags_raw = payload.get("flags", [])
        flags = [str(flag) for flag in flags_raw] if isinstance(flags_raw, list) else []
        return Turn(
            t0=_float(payload.get("t0", 0.0)),
            t1=_float(payload.get("t1", 0.0)),
            channel=str(payload.get("ch", "")),
            speaker=str(payload.get("spk", "")),
            text=str(payload.get("text", "")),
            confidence=_float(payload.get("conf", 0.0)),
            language=str(payload.get("lang", "auto")),
            similarity=_float(payload.get("sim", 0.0)),
            wall=str(payload.get("wall", "")),
            flags=flags,
        )

    def clock(self) -> str:
        if self.wall:
            try:
                return datetime.fromisoformat(self.wall).astimezone().strftime("%H:%M:%S")
            except ValueError:
                pass
        return f"{self.t0 / 3600:02.0f}:{(self.t0 % 3600) / 60:02.0f}:{self.t0 % 60:02.0f}"


def _float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def append_turn(path: Path, turn: Turn) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(turn.to_json(), ensure_ascii=False) + "\n")


def write_jsonl(path: Path, turns: list[Turn]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for turn in turns:
            handle.write(json.dumps(turn.to_json(), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Turn]:
    if not path.exists():
        return []
    turns: list[Turn] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            turns.append(Turn.from_json({str(key): value for key, value in payload.items()}))
    return turns


def _front_matter(meta: dict[str, object]) -> list[str]:
    lines: list[str] = ["---"]
    for key, value in meta.items():
        if isinstance(value, list):
            rendered = "[" + ", ".join(str(item) for item in value) + "]"
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    lines.append("---")
    lines.append("")
    lines.append("## Transcript")
    lines.append("")
    return lines


def render_draft_header(meta: dict[str, object]) -> str:
    """Front matter plus an empty transcript section that live turns append to."""
    return "\n".join(_front_matter(meta)) + "\n"


def render_markdown(meta: dict[str, object], turns: list[Turn]) -> str:
    lines = _front_matter(meta)
    if not turns:
        lines.append("_No speech captured._")
    for turn in turns:
        marker = f" [{','.join(turn.flags)}]" if turn.flags else ""
        lines.append(
            f"[{turn.clock()}] **{turn.speaker}** ({turn.confidence:.2f}{marker}): {turn.text}"
        )
    lines.append("")
    lines.append(render_review_section(turns))
    lines.append("")
    return "\n".join(lines)


def render_review_section(turns: list[Turn]) -> str:
    unknown: dict[str, list[Turn]] = {}
    flagged: list[Turn] = []
    for turn in turns:
        if turn.speaker.startswith("unknown-"):
            unknown.setdefault(turn.speaker, []).append(turn)
        if turn.flags:
            flagged.append(turn)
    if not unknown and not flagged:
        return "## Review queue\n\n_No speakers to identify and no flagged turns._"
    out: list[str] = ["## Review queue", ""]
    for label, items in sorted(unknown.items()):
        seconds = sum(turn.duration() for turn in items)
        out.append(
            f"- `{label}`: {len(items)} turns, {seconds:.0f} s of speech. "
            f'Name it with `notesai enroll {label} "<name>"`'
        )
    if flagged:
        out.append(f"- {len(flagged)} flagged turns (see markers in the transcript):")
        for turn in flagged[:20]:
            out.append(f"  - {turn.clock()} {turn.speaker}: {', '.join(turn.flags)}")
    return "\n".join(out)


def write_markdown(path: Path, meta: dict[str, object], turns: list[Turn]) -> None:
    path.write_text(render_markdown(meta, turns), encoding="utf-8")


def append_markdown_turn(path: Path, turn: Turn) -> None:
    marker = f" [{','.join(turn.flags)}]" if turn.flags else ""
    line = f"[{turn.clock()}] **{turn.speaker}** ({turn.confidence:.2f}{marker}): {turn.text}\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def _live_text(text: str) -> str:
    """Collapse a turn to one console line, whatever whitespace the model emitted."""
    return " ".join(text.split())


def _live_marker(turn: Turn) -> str:
    marker = f" [{','.join(turn.flags)}]" if turn.flags else ""
    return f"({turn.confidence:.2f}){marker}"


def render_live_turn(turn: Turn, index: int) -> str:
    """One live turn as a console line: index, clock, channel, speaker, confidence, text.

    The mic channel is not named on the line: `[channels.mic] owner` already says whose
    microphone it is, so `you (0.88)` is the whole fact. Text is kept on a single line so
    a live transcript scrolls as turns instead of wrapping into paragraphs.
    """
    channel = "" if turn.channel == "mic" else f"{turn.channel} "
    return (
        f"turn {index}  {turn.clock()}  {channel}{turn.speaker} "
        f'{_live_marker(turn)}  "{_live_text(turn.text)}"'
    )


_BOLD_LABEL = re.compile(r"\*\*[^*]+\*\*")
_CODE_SPAN = re.compile(r"`[^`]+`")
_FLAGGED_TURN = re.compile(r"^(\s+- \d{2}:\d{2}:\d{2} )(\S+):")


def relabel_markdown(path: Path, old: str, new: str) -> int:
    """Rename one speaker wherever a transcript *labels* a speaker.

    Labels are the front-matter speaker list, inline `**name**` spans, review-queue
    code spans and `clock speaker: flags` lines. Spoken text is never rewritten - a
    turn that says somebody's name is that name being said, not a label for them.
    `unknown-6` must not reach into `unknown-60`, so each match stops at a word edge.
    """
    if old == new or not path.exists():
        return 0
    word = re.compile(rf"(?<![\w-]){re.escape(old)}(?![\w-])")
    hits = 0

    def relabel(cell: str) -> str:
        nonlocal hits
        updated, count = word.subn(new, cell)
        hits += count
        return updated

    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    front_matter = -1
    if lines and lines[0].strip() == "---":
        front_matter = next(
            (index for index in range(1, len(lines)) if lines[index].strip() == "---"), -1
        )
    for index, line in enumerate(lines):
        if index <= front_matter:
            if line.startswith("speakers:"):
                lines[index] = relabel(line)
            continue
        line = _CODE_SPAN.sub(lambda match: relabel(match.group(0)), line)
        line = _BOLD_LABEL.sub(lambda match: relabel(match.group(0)), line)
        flagged = _FLAGGED_TURN.match(line)
        if flagged is not None:
            line = flagged.group(1) + relabel(flagged.group(2)) + line[flagged.end(2) :]
        lines[index] = line
    if hits:
        path.write_text("".join(lines), encoding="utf-8")
    return hits
