"""PipeWire/PulseAudio capture into 16 kHz mono raw PCM chunks."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2


class CaptureError(RuntimeError):
    """Raised when a capture source cannot be resolved or started."""


@dataclass(frozen=True)
class Targets:
    sink: str
    source: str

    @property
    def monitor(self) -> str:
        return f"{self.sink}.monitor"

    def describe(self) -> str:
        return f"mic={self.source} monitor={self.monitor}"


def _pactl(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["pactl", *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise CaptureError("pactl not found; is pipewire-pulse installed?") from exc
    except subprocess.CalledProcessError as exc:
        raise CaptureError(f"pactl {' '.join(args)} failed: {exc.stderr.strip()}") from exc
    return completed.stdout


def _source_names() -> list[str]:
    names: list[str] = []
    for line in _pactl("list", "sources", "short").splitlines():
        fields = line.split("\t")
        if len(fields) >= 2 and fields[1]:
            names.append(fields[1])
    return names


def discover_targets(sink: str = "", source: str = "") -> Targets:
    """Resolve the sink to monitor and the source to record.

    Empty arguments follow the PulseAudio/PipeWire defaults, so the capture
    follows whichever device is currently selected in the desktop.
    """
    default_sink = ""
    default_source = ""
    for line in _pactl("info").splitlines():
        if line.startswith("Default Sink:"):
            default_sink = line.split(":", 1)[1].strip()
        elif line.startswith("Default Source:"):
            default_source = line.split(":", 1)[1].strip()

    chosen_sink = sink or default_sink
    chosen_source = source or default_source
    if not chosen_sink:
        raise CaptureError("no default PulseAudio sink found; set [capture] sink in config.toml")
    if not chosen_source:
        raise CaptureError(
            "no default PulseAudio source found; set [capture] source in config.toml"
        )

    targets = Targets(sink=chosen_sink, source=chosen_source)
    available = _source_names()
    if targets.monitor not in available:
        raise CaptureError(
            f"monitor source {targets.monitor!r} is not available; sources: {', '.join(available)}"
        )
    if targets.source not in available:
        raise CaptureError(
            f"source {targets.source!r} is not available; sources: {', '.join(available)}"
        )
    return targets


@dataclass
class CaptureHandle:
    index: int
    proc: subprocess.Popen[bytes]
    mic_path: Path
    monitor_path: Path
    started_at: datetime

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    @property
    def exit_code(self) -> int | None:
        return self.proc.poll()


class CaptureManager:
    """Spawn ffmpeg capture processes, one chunk per run.

    Each chunk is a separate file so an interrupted session can be resumed
    without ffmpeg needing to append to an existing file, and so gaps between
    chunks are explicit on disk.
    """

    def __init__(self, audio_dir: Path, targets: Targets, rate: int = SAMPLE_RATE) -> None:
        self.audio_dir = audio_dir
        self.targets = targets
        self.rate = rate
        self.audio_dir.mkdir(parents=True, exist_ok=True)

    def chunk_path(self, channel: str, index: int) -> Path:
        return self.audio_dir / f"{channel}.{index:04d}.pcm"

    def next_chunk_index(self) -> int:
        highest = 0
        for path in self.audio_dir.glob("mic.*.pcm"):
            try:
                highest = max(highest, int(path.stem.split(".")[-1]))
            except ValueError:
                continue
        return highest + 1

    def start_chunk(self, index: int) -> CaptureHandle:
        mic_path = self.chunk_path("mic", index)
        monitor_path = self.chunk_path("monitor", index)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "pulse",
            "-i",
            self.targets.source,
            "-f",
            "pulse",
            "-i",
            self.targets.monitor,
            "-map",
            "0:a",
            "-ac",
            "1",
            "-ar",
            str(self.rate),
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            str(mic_path),
            "-map",
            "1:a",
            "-ac",
            "1",
            "-ar",
            str(self.rate),
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            str(monitor_path),
        ]
        try:
            proc = subprocess.Popen(command)
        except FileNotFoundError as exc:
            raise CaptureError("ffmpeg not found; install it with dnf install ffmpeg") from exc
        return CaptureHandle(
            index=index,
            proc=proc,
            mic_path=mic_path,
            monitor_path=monitor_path,
            started_at=datetime.now(UTC),
        )

    def stop_chunk(self, handle: CaptureHandle, timeout: float = 5.0) -> None:
        if handle.proc.poll() is None:
            handle.proc.terminate()
            try:
                handle.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                handle.proc.kill()
                handle.proc.wait(timeout=timeout)


def read_clip(path: Path, rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Read one clip as mono float32 samples plus its sample rate.

    `.wav` is decoded; anything else is read as the raw signed-16-bit mono PCM the
    capture process writes.
    """
    if not path.exists():
        raise CaptureError(f"no such file: {path}")
    if path.suffix.lower() == ".wav":
        data, file_rate = sf.read(path, dtype="float32", always_2d=True)
        samples: np.ndarray = np.asarray(data, dtype=np.float32).mean(axis=1)
        return samples, int(file_rate)
    return read_pcm(path), rate


def read_pcm(path: Path) -> np.ndarray:
    """Read a raw signed-16-bit mono file as float32 in [-1, 1]."""
    if not path.exists():
        return np.zeros(0, dtype=np.float32)
    data = path.read_bytes()
    count = len(data) // BYTES_PER_SAMPLE
    if count == 0:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(data, dtype="<i2", count=count)
    return samples.astype(np.float32) / 32768.0


def tail_pcm(path: Path, position: int) -> tuple[np.ndarray, int]:
    """Return samples appended to `path` since byte `position`."""
    if not path.exists():
        return np.zeros(0, dtype=np.float32), position
    size = path.stat().st_size
    usable = size - (size % BYTES_PER_SAMPLE)
    if usable <= position:
        return np.zeros(0, dtype=np.float32), position
    with path.open("rb") as handle:
        handle.seek(position)
        data = handle.read(usable - position)
    count = len(data) // BYTES_PER_SAMPLE
    samples = np.frombuffer(data, dtype="<i2", count=count)
    return samples.astype(np.float32) / 32768.0, position + count * BYTES_PER_SAMPLE


def samples_to_seconds(samples: int, rate: int = SAMPLE_RATE) -> float:
    return samples / rate


def pcm_duration(path: Path, rate: int = SAMPLE_RATE) -> float:
    if not path.exists():
        return 0.0
    return (path.stat().st_size // BYTES_PER_SAMPLE) / rate


def load_channels(audio_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate every chunk file for both channels in chunk order."""
    return _concat(audio_dir, "mic"), _concat(audio_dir, "monitor")


def _concat(audio_dir: Path, channel: str) -> np.ndarray:
    parts = [read_pcm(path) for path in sorted(audio_dir.glob(f"{channel}.*.pcm"))]
    parts = [part for part in parts if part.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts)
