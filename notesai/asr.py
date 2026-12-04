"""Whisper backends: pinned CPU wheel, and a ROCm whisper.cpp command when installed."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from pywhispercpp.model import Model

from .config import Config

BYTES_PER_GB = 1024**3
# whisper.cpp reports segment times in hundredths of a second. Measured on a
# 262.679 s file: the last segment t1 was 26230.
CENTISECOND = 0.01


class AsrError(RuntimeError):
    """Raised when no usable Whisper backend is available."""


@dataclass(frozen=True)
class Segment:
    t0: float
    t1: float
    text: str
    confidence: float
    language: str
    language_probability: float | None
    no_speech_prob: float | None


class TranscriptBackend(Protocol):
    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        abort: Callable[[], bool] | None = None,
    ) -> list[Segment]: ...

    def backend_info(self) -> str: ...


@dataclass(frozen=True)
class BackendChoice:
    kind: str
    model: str
    reason: str
    threads: int


def free_vram_bytes() -> int | None:
    """Return free VRAM across GPUs, or None when rocm-smi is unavailable."""
    executable = shutil.which("rocm-smi")
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "--showmeminfo", "vram"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    total = 0
    for line in completed.stdout.splitlines():
        match = re.match(r"\s*VRAM Total Available Memory \(B\):\s*(\d+)", line)
        if match:
            total += int(match.group(1))
    return total if total > 0 else None


GPU_COMMANDS = ("whisper-cli", "whisper", "main", "whisper-cpp")


def find_gpu_command(configured: str) -> str | None:
    """Locate a whisper.cpp command that can carry the ROCm backend.

    An empty `asr.gpu_command` means "use whatever the distro installed", so the
    GPU path lights up on its own once a ROCm whisper-cpp package is present.
    """
    candidates = (configured,) if configured else GPU_COMMANDS
    for name in candidates:
        if not name:
            continue
        found = shutil.which(name)
        if found is not None:
            return found
    return None


def choose_backend(cfg: Config, stage: str) -> BackendChoice:
    """Pick a backend for 'live' or 'final'.

    The GPU path only runs when a ROCm whisper.cpp command is installed and
    enough VRAM is free, because this box usually has other GPU work resident.
    """
    cpu_model = cfg.asr.live_model if stage == "live" else cfg.asr.final_model
    if stage == "final":
        executable = find_gpu_command(cfg.asr.gpu_command)
        available = free_vram_bytes()
        needed = int(cfg.asr.gpu_min_free_vram_gb * BYTES_PER_GB)
        if executable is not None and available is not None and available >= needed:
            return BackendChoice(
                kind="hip-cli",
                model=cfg.asr.gpu_final_model or cfg.asr.final_model,
                reason=f"{executable} present, {available / BYTES_PER_GB:.1f} GB VRAM free",
                threads=cfg.asr.threads,
            )
        if executable is None:
            names = ", ".join(GPU_COMMANDS)
            detail = f"no ROCm whisper.cpp command installed (tried: {names})"
        else:
            free_gb = 0.0 if available is None else available / BYTES_PER_GB
            detail = f"only {free_gb:.1f} GB VRAM free, need {cfg.asr.gpu_min_free_vram_gb:.1f} GB"
        return BackendChoice(
            kind="cpu",
            model=cpu_model,
            reason=f"GPU path skipped: {detail}",
            threads=cfg.asr.threads,
        )
    return BackendChoice(
        kind="cpu",
        model=cpu_model,
        reason="live pass stays on CPU so the GPU stays free for other work",
        threads=cfg.asr.threads,
    )


def make_backend(cfg: Config, stage: str) -> tuple[TranscriptBackend, BackendChoice]:
    choice = choose_backend(cfg, stage)
    if choice.kind == "hip-cli":
        return HipWhisperCli(cfg, choice), choice
    return CpuWhisper(cfg, choice), choice


# whisper.cpp announces on its own log which language it locked onto for each
# window it encodes, and it prints that line to its own stderr. pywhispercpp only
# redirects stderr while loading the model, so `capture_stderr` does it per call.
LANGUAGE_LINE = re.compile(r"auto-detected language: (\w+) \(p = ([0-9.]+)\)")


@contextlib.contextmanager
def capture_stderr(fd: int) -> Generator[None]:
    """Send the process's stderr into the file behind `fd` for the block.

    whisper.cpp announces the language it locked onto while it encodes, and it
    writes that to fd 2. The pywhispercpp bindings only redirect stderr while
    loading the model, so each transcription call needs its own redirection.
    """
    saved = os.dup(2)
    try:
        os.dup2(fd, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def read_log_tail(path: Path, since: int) -> tuple[str, int]:
    """Text written to the log after `since`, plus the offset to use next time.

    Each transcription call gets its own slice: whisper announces one language per
    call, so re-reading the whole log every time would report one language forever.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(since)
            chunk = handle.read()
            return chunk.decode("utf-8", errors="replace"), handle.tell()
    except OSError:
        return "", since


def detect_language_from_log(tail: str, fallback: str) -> tuple[str, float | None]:
    """Read the language whisper.cpp announced for the windows just encoded.

    When one region spans several windows the strongest announcement wins;
    `asr.language_flag_below` decides when a weak result gets flagged instead.
    """
    found = [(match.group(1), float(match.group(2))) for match in LANGUAGE_LINE.finditer(tail)]
    if not found:
        return fallback, None
    language, probability = max(found, key=lambda item: item[1])
    return language, probability


class CpuWhisper:
    """pywhispercpp against the pinned wheel (vendored llama.cpp, CPU SIMD only)."""

    def __init__(self, cfg: Config, choice: BackendChoice) -> None:
        model_path = cfg.model(choice.model)
        if not model_path.exists():
            raise AsrError(f"model not found: {model_path}")
        self.choice = choice

        self.language = cfg.asr.language
        self._log_dir = tempfile.TemporaryDirectory(prefix="notesai-whisper-")
        self.log_path = Path(self._log_dir.name) / "whisper.log"
        self.log_offset = 0
        # A raw fd, kept open: `capture_stderr` points fd 2 at it during transcription
        # so whisper.cpp writes its window log straight into this file.
        self.log_fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        self.model = Model(
            str(model_path),
            n_threads=choice.threads,
            suppress_nst=True,
            suppress_blank=True,
            entropy_thold=cfg.hallucination.entropy_thold,
            logprob_thold=cfg.hallucination.logprob_thold,
            no_speech_thold=cfg.hallucination.no_speech_thold,
            language=cfg.asr.language,
            redirect_whispercpp_logs_to=str(self.log_path),
        )

    def _detected_language(self) -> tuple[str, float | None]:
        """Report the language whisper.cpp picked for the windows just encoded."""
        tail, self.log_offset = read_log_tail(self.log_path, self.log_offset)

        return detect_language_from_log(tail, cfg_language(self.language))

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        abort: Callable[[], bool] | None = None,
    ) -> list[Segment]:
        if samples.size == 0:
            return []
        audio = np.ascontiguousarray(samples, dtype=np.float32)

        with capture_stderr(self.log_fd):
            raw = self.model.transcribe(
                audio,
                print_progress=False,
                extract_probability=True,
                abort_callback=None if abort is None else lambda: bool(abort()),
            )
        language, language_probability = self._detected_language()
        segments: list[Segment] = []
        for item in raw:
            text = str(getattr(item, "text", "")).strip()
            if not text:
                continue
            probability = getattr(item, "probability", None)
            confidence = float(probability) if probability is not None else 0.0
            if confidence != confidence:  # NaN means the backend did not compute it
                confidence = 0.0
            segments.append(
                Segment(
                    t0=float(getattr(item, "t0", 0)) * CENTISECOND,
                    t1=float(getattr(item, "t1", 0)) * CENTISECOND,
                    text=text,
                    confidence=round(confidence, 4),
                    language=language,
                    language_probability=language_probability,
                    no_speech_prob=None,
                )
            )
        return segments

    def backend_info(self) -> str:
        return f"cpu/{self.choice.model}"


class HipWhisperCli:
    """Subprocess wrapper for a whisper.cpp build that carries the HIP backend."""

    def __init__(self, cfg: Config, choice: BackendChoice) -> None:
        executable = find_gpu_command(cfg.asr.gpu_command)
        if executable is None:
            names = ", ".join(GPU_COMMANDS)
            raise AsrError(f"no ROCm whisper.cpp command in PATH (tried: {names})")
        self.cfg = cfg
        self.choice = choice
        self.executable = executable

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        abort: Callable[[], bool] | None = None,
    ) -> list[Segment]:
        # One subprocess per call: the GPU path is only used for the final pass,
        # which runs in the foreground, so a whole-run abort is enough.
        if abort is not None and abort():
            return []
        if samples.size == 0:
            return []
        model_path = self.cfg.model(self.choice.model)
        if not model_path.exists():
            raise AsrError(f"model not found: {model_path}")
        wav_path = _write_temp_wav(samples, sample_rate)
        command = [
            self.executable,
            "-m",
            str(model_path),
            "-t",
            str(self.choice.threads),
            "--pure",
            "-oj",
            "-f",
            wav_path,
        ]
        if self.cfg.asr.language:
            command += ["-l", self.cfg.asr.language]
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                timeout=4 * 3600,
            )
        finally:
            Path(wav_path).unlink(missing_ok=True)
        return parse_whisper_json(
            completed.stdout.decode("utf-8", errors="replace"), samples.size / sample_rate
        )

    def backend_info(self) -> str:
        return f"hip/{self.choice.model}"


def cfg_language(value: str) -> str:
    return value if value else "auto"


def _write_temp_wav(samples: np.ndarray, sample_rate: int) -> str:
    scaled = np.clip(samples, -1.0, 1.0)
    pcm = (scaled * 32767.0).astype("<i2")
    handle, name = tempfile.mkstemp(suffix=".wav")
    with os.fdopen(handle, "wb") as raw, wave.open(raw, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return name


def _number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _time_scale(values: list[float], duration_s: float | None) -> float:
    """Work out the unit a whisper JSON reports its times in.

    The Python bindings report centiseconds; the command line tool reports seconds.
    Comparing the largest reported time against the length of the audio separates
    them without trusting a particular version's field names.
    """
    top = max(values, default=0.0)
    if duration_s is None or duration_s <= 0.0 or top <= 0.0:
        return CENTISECOND
    if top <= duration_s * 1.5:
        return 1.0
    if top <= duration_s * 150.0:
        return CENTISECOND
    return 0.001


def parse_whisper_json(payload: str, duration_s: float | None = None) -> list[Segment]:
    try:
        loaded = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise AsrError(f"whisper output was not JSON: {exc}") from exc
    if not isinstance(loaded, dict):
        raise AsrError("whisper JSON root is not an object")
    document: dict[str, object] = {str(key): value for key, value in loaded.items()}

    language = ""
    prob: float | None = None
    result = document.get("result")
    if isinstance(result, dict):
        language = str(result.get("language", ""))
        prob = _number(result.get("language probability"))

    rows = document.get("transcription")
    if not isinstance(rows, list):
        rows = document.get("segments", [])
    if not isinstance(rows, list):
        raise AsrError("whisper JSON has no transcription array")

    raw_times: list[tuple[float, float]] = []
    payloads: list[tuple[str, float | None, float | None]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        entry: dict[str, object] = {str(key): value for key, value in row.items()}
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        start = _number(entry.get("timestamp0"))
        if start is None:
            start = _number(entry.get("start_ts"))
        end = _number(entry.get("timestamp1"))
        if end is None:
            end = _number(entry.get("end_ts"))
        raw_times.append((start or 0.0, end or 0.0))
        payloads.append(
            (text, _number(entry.get("avg_logprob")), _number(entry.get("no_speech_prob")))
        )

    scale = _time_scale([value for pair in raw_times for value in pair], duration_s)
    segments: list[Segment] = []
    for (start, end), (text, logprob, no_speech) in zip(raw_times, payloads, strict=True):
        segments.append(
            Segment(
                t0=start * scale,
                t1=end * scale,
                text=text,
                confidence=round(float(np.exp(logprob)), 4) if logprob is not None else 0.0,
                language=language,
                language_probability=prob,
                no_speech_prob=no_speech,
            )
        )
    return segments


def timed_transcribe(
    backend: TranscriptBackend, samples: np.ndarray, rate: int
) -> tuple[list[Segment], float]:
    started = time.monotonic()
    segments = backend.transcribe(samples, rate)
    return segments, time.monotonic() - started


def audio_seconds(samples: np.ndarray, rate: int) -> float:
    return samples.size / rate
