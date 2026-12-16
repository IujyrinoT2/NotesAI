"""Whisper backends: pinned CPU wheel, and a ROCm whisper.cpp command when installed."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import wave
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np
from pywhispercpp.model import Model

from .config import Config

BYTES_PER_GB = 1024**3
# whisper.cpp reports segment times in hundredths of a second. Measured on a
# 262.679 s file: the last segment t1 was 26230.
CENTISECOND = 0.01
# whisper.cpp JSON output names its offsets in milliseconds.
MILLISECOND = 0.001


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
    # `language` overrides auto-detect for one call: the refined pass re-runs a short
    # region in the session's dominant language when detection was uncertain.
    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        abort: Callable[[], bool] | None = None,
        language: str | None = None,
    ) -> list[Segment]: ...

    def backend_info(self) -> str: ...


@dataclass(frozen=True)
class BackendChoice:
    kind: str
    model: str
    reason: str
    threads: int


def parse_vram_report(report: str) -> int | None:
    """Free VRAM read out of `rocm-smi --showmeminfo vram` text.

    ROCm 7.2 reports each GPU as `Total Memory` and `Total Used Memory`, so free
    has to be the difference. Older builds reported `Total Available Memory`
    directly. A report naming neither is not a measurement.
    """
    whole: list[int] = []
    in_use: list[int] = []
    available: list[int] = []
    for line in report.splitlines():
        for field, bucket in (
            ("Total Available Memory", available),
            ("Total Used Memory", in_use),
            ("Total Memory", whole),
        ):
            match = re.search(rf"VRAM {field} \(B\):\s*(\d+)", line)
            if match:
                bucket.append(int(match.group(1)))
                break
    free = sum(available) if available else sum(whole) - sum(in_use)

    return free if free > 0 else None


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

    return parse_vram_report(completed.stdout)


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


def gpu_refusal_reason(
    cfg: Config,
    executable: str | None,
    available: int | None,
    needed_gb: float,
    executable_name: str = "whisper-cli",
) -> str:
    """Why the GPU path cannot run right now, for a given model size."""
    if executable is None:
        names = (
            ", ".join(SERVER_EXECUTABLES)
            if executable_name == "whisper-server"
            else ", ".join(GPU_COMMANDS)
        )
        return f"no ROCm {executable_name} installed (tried: {names})"
    if available is None:
        return "free VRAM could not be read (is rocm-smi installed?)"
    return f"only {available / BYTES_PER_GB:.1f} GB VRAM free, need {needed_gb:.1f} GB"


def choose_backend(cfg: Config, stage: str, force: str | None = None) -> BackendChoice:
    """Pick a backend for 'live' or 'final'.

    The GPU is the default for both passes: the live pass through a persistent
    whisper-server daemon, the refined pass through a whisper-cli subprocess.
    Each stage claims the card only when its command is installed and enough
    VRAM is free for the model that pass runs, because this box usually has
    other GPU work resident. `force="cpu"` never touches the card;
    `force="gpu"` refuses loudly instead of falling back.
    """
    cpu_model = cfg.asr.live_model if stage == "live" else cfg.asr.final_model
    if stage == "final":
        executable = find_gpu_command(cfg.asr.gpu_command)
        available = free_vram_bytes()
        needed_gb = cfg.asr.gpu_min_free_vram_gb
        needed = int(needed_gb * BYTES_PER_GB)
        if executable is None or available is None or available < needed or force == "cpu":
            if force == "gpu":
                raise AsrError(
                    f"--gpu requested but "
                    f"{gpu_refusal_reason(cfg, executable, available, needed_gb)}"
                )
            if force == "cpu":
                reason = "--cpu requested: the GPU stays free for other work"
            else:
                reason = (
                    f"GPU path skipped: {gpu_refusal_reason(cfg, executable, available, needed_gb)}"
                )
            return BackendChoice(
                kind="cpu", model=cpu_model, reason=reason, threads=cfg.asr.threads
            )
        return BackendChoice(
            kind="hip-cli",
            model=cfg.asr.gpu_final_model or cfg.asr.final_model,
            reason=f"{executable} present, {available / BYTES_PER_GB:.1f} GB VRAM free",
            threads=cfg.asr.threads,
        )

    executable = find_whisper_server(cfg.asr.gpu_command)
    if force == "cpu":
        reason = "--cpu requested: the GPU stays free for other work"
    else:
        available = free_vram_bytes()
        needed_gb = cfg.asr.gpu_live_min_free_vram_gb
        if (
            executable is not None
            and available is not None
            and available >= int(needed_gb * BYTES_PER_GB)
        ):
            return BackendChoice(
                kind="server",
                model=cfg.asr.gpu_live_model,
                reason=(
                    f"{executable} present, {available / BYTES_PER_GB:.1f} GB VRAM free; "
                    "GPU is the default live path for lower latency"
                ),
                threads=cfg.asr.threads,
            )
        refusal = gpu_refusal_reason(
            cfg, executable, available, needed_gb, executable_name="whisper-server"
        )
        if force == "gpu":
            raise AsrError(f"--gpu requested but {refusal}")
        reason = f"live GPU skipped: {refusal}"
    return BackendChoice(kind="cpu", model=cpu_model, reason=reason, threads=cfg.asr.threads)


def make_backend(
    cfg: Config, stage: str, force: str | None = None
) -> tuple[TranscriptBackend, BackendChoice]:
    choice = choose_backend(cfg, stage, force)
    if choice.kind == "hip-cli":
        return HipWhisperCli(cfg, choice), choice
    if choice.kind == "server":
        try:
            return WhisperServerLive(cfg, choice), choice
        except AsrError as exc:
            # A daemon that will not boot must never cost the meeting: the live
            # pass falls back to the proven CPU path and says why.
            fallback = replace(
                choice, kind="cpu", model=cfg.asr.live_model, reason=f"server boot failed: {exc}"
            )
            return CpuWhisper(cfg, fallback), fallback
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
        language: str | None = None,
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
                language=language or self.language,
            )
        if language is not None:
            # Nothing was auto-detected for this region, so there is no probability to flag.
            language_probability = None
        else:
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


def whisper_cli_command(
    executable: str,
    model_path: str,
    threads: int,
    out_base: str,
    wav_path: str,
    language: str,
    entropy_thold: float,
    logprob_thold: float,
    no_speech_thold: float,
) -> list[str]:
    """Command line for one whisper.cpp run on the GPU path.

    `-l auto` is written out rather than omitted: whisper.cpp defaults to English, so
    a Romanian region would otherwise be decoded as English, or reported as
    "[Speaking in Spanish]". `-ojf` writes `<out_base>.json` including per-token
    probabilities, which is the only confidence this build reports. The hallucination
    thresholds are passed explicitly because their values live in config.toml and
    whisper.cpp would otherwise use its own defaults; `-sns` matches the CPU backend,
    which sets suppress_nst.
    """
    return [
        executable,
        "-m",
        model_path,
        "-t",
        str(threads),
        "-ojf",
        "-of",
        out_base,
        "-l",
        language or "auto",
        "-et",
        str(entropy_thold),
        "-lpt",
        str(logprob_thold),
        "-nth",
        str(no_speech_thold),
        "-sns",
        "-f",
        wav_path,
    ]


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
        language: str | None = None,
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
        out_base = wav_path + ".out"
        command = whisper_cli_command(
            self.executable,
            str(model_path),
            self.choice.threads,
            out_base,
            wav_path,
            language if language is not None else self.cfg.asr.language,
            self.cfg.hallucination.entropy_thold,
            self.cfg.hallucination.logprob_thold,
            self.cfg.hallucination.no_speech_thold,
        )

        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=4 * 3600,
            )
            payload = _read_whisper_output(out_base, completed)
        finally:
            Path(wav_path).unlink(missing_ok=True)
            Path(out_base + ".json").unlink(missing_ok=True)
        segments = parse_whisper_json(payload, samples.size / sample_rate)
        return fill_language_probability(segments, completed.stderr)

    def backend_info(self) -> str:
        return f"hip/{self.choice.model}"


SERVER_EXECUTABLES = ("whisper-server",)
# whisper.cpp moved its endpoint from /infer to /inference; both are probed at
# boot so either build works, and the choice is recorded in backend_info.
SERVER_INFER_PATHS = ("/inference", "/infer")
SERVER_BOOT_TIMEOUT_S = 180.0
SERVER_INFER_TIMEOUT_S = 30 * 60.0


def find_whisper_server(configured: str = "") -> str | None:
    """Locate the whisper.cpp server binary that can hold the live GPU model.

    `asr.gpu_command` may name a custom whisper.cpp build; when it does, the
    command itself and its basename are tried before the distro default.
    """
    candidates = (
        (configured, Path(configured).name, *SERVER_EXECUTABLES)
        if configured
        else SERVER_EXECUTABLES
    )
    for name in candidates:
        found = shutil.which(name)
        if found is not None:
            return found
    return None


class WhisperServerLive:
    """One persistent whisper-server daemon carrying the live GPU model.

    The model is loaded once at boot, so each 12-30 s block costs decode only;
    HipWhisperCli's per-call model reload would stall the live pass. On any
    boot failure `make_backend` falls back to the CPU path: a daemon that
    cannot start must never cost the meeting.
    """

    def __init__(self, cfg: Config, choice: BackendChoice) -> None:
        executable = find_whisper_server(cfg.asr.gpu_command)
        if executable is None:
            raise AsrError(
                "no whisper.cpp server command in PATH (tried: "
                + ", ".join(SERVER_EXECUTABLES)
                + ")"
            )
        model_path = cfg.model(choice.model)
        if not model_path.exists():
            raise AsrError(f"model not found: {model_path}")
        self.cfg = cfg
        self.choice = choice
        self.executable = executable
        self.port = _free_loopback_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.inference_path = SERVER_INFER_PATHS[0]
        command = [
            executable,
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-t",
            str(choice.threads),
            # The server defaults to English; silence here would be decoded as
            # English. A forced session language rides per request instead.
            "-l",
            "auto",
            "-et",
            str(cfg.hallucination.entropy_thold),
            "-lpt",
            str(cfg.hallucination.logprob_thold),
            "-nth",
            str(cfg.hallucination.no_speech_thold),
            "-sns",
        ]
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise AsrError(f"could not spawn {executable}: {exc}") from exc
        deadline = time.monotonic() + SERVER_BOOT_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AsrError(f"{executable} exited during boot (code {self.process.returncode})")
            if self._healthy():
                self.inference_path = self._probe_inference_path()
                return
            time.sleep(0.5)
        self.close()
        raise AsrError(f"{executable} did not answer /health within {SERVER_BOOT_TIMEOUT_S:.0f} s")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as response:
                return bool(response.status == 200)
        except (OSError, urllib.error.URLError):
            return False

    def _probe_inference_path(self) -> str:
        """Pick the endpoint this whisper.cpp build serves.

        server.cpp registers OPTIONS on its inference path only, so an OPTIONS
        probe distinguishes /inference (current builds) from /infer (older ones)
        without sending audio.
        """
        for candidate in SERVER_INFER_PATHS:
            request = urllib.request.Request(f"{self.base_url}{candidate}", method="OPTIONS")
            try:
                with urllib.request.urlopen(request, timeout=2) as response:
                    if response.status == 200:
                        return candidate
            except (OSError, urllib.error.URLError):
                continue
        return SERVER_INFER_PATHS[0]

    def backend_info(self) -> str:
        return f"server/{self.choice.model} at {self.inference_path}"

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        abort: Callable[[], bool] | None = None,
        language: str | None = None,
    ) -> list[Segment]:
        if samples.size == 0:
            return []
        # The daemon cannot be interrupted mid-request, so the abort is only
        # honored before the block is handed over.
        if abort is not None and abort():
            return []
        wav_path = _write_temp_wav(samples, sample_rate)
        fields: dict[str, str] = {"response_format": "verbose_json"}
        if language is not None:
            fields["language"] = language
        request = urllib.request.Request(
            f"{self.base_url}{self.inference_path}",
            data=_multipart_form(wav_path, fields),
            headers={"Content-Type": f"multipart/form-data; boundary={_FORM_BOUNDARY}"},
        )
        try:
            try:
                with urllib.request.urlopen(request, timeout=SERVER_INFER_TIMEOUT_S) as response:
                    payload = response.read().decode("utf-8", errors="replace")
            except (OSError, urllib.error.URLError) as exc:
                raise AsrError(
                    f"whisper-server {self.base_url}{self.inference_path} failed: {exc}"
                ) from exc
        finally:
            Path(wav_path).unlink(missing_ok=True)
        return parse_whisper_json(payload, samples.size / sample_rate)


_FORM_BOUNDARY = "notesai-form-boundary"


def _free_loopback_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _multipart_form(wav_path: str, fields: dict[str, str]) -> bytes:
    """Encode the inference request the way the server's httplib parses it.

    `response_format` and `language` ride as form fields, the audio as the
    `file` part; server.cpp reads them with has_file/get_file_value.
    """
    boundary = _FORM_BOUNDARY.encode()
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            b"--"
            + boundary
            + b'\r\nContent-Disposition: form-data; name="'
            + name.encode()
            + b'"\r\n\r\n'
            + value.encode()
            + b"\r\n"
        )
    with open(wav_path, "rb") as handle:
        audio = handle.read()
    parts.append(
        b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="file"; filename="block.wav"\r\n'
        + b"Content-Type: application/octet-stream\r\n\r\n"
        + audio
        + b"\r\n"
    )
    parts.append(b"--" + boundary + b"--\r\n")
    # Every part already ends with its own CRLF: joining with another one would
    # leave field values with a trailing CRLF, and the server compares those
    # values verbatim (response_format="verbose_json\r\n" silently becomes json).
    return b"".join(parts)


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


def _read_whisper_output(out_base: str, completed: subprocess.CompletedProcess[str]) -> str:
    """Whisper's JSON, wherever this version of the tool decided to put it.

    1.9 writes `-oj` / `-ojf` output into `<-of name>.json`; older builds printed the
    same JSON on stdout. `--pure` suppresses both, so it is not passed at all.
    """
    written = Path(out_base + ".json")
    if written.exists():
        return written.read_text(encoding="utf-8", errors="replace")
    printed = completed.stdout.strip()
    if printed:
        return printed
    lines = completed.stderr.strip().splitlines()
    raise AsrError(
        "whisper command produced no JSON output: " + (lines[-1] if lines else "no output")
    )


def _first_number(entry: dict[str, object], *keys: str) -> float | None:
    for key in keys:
        value = _number(entry.get(key))
        if value is not None:
            return value
    return None


def _row_confidence(entry: dict[str, object]) -> float | None:
    """Confidence for one segment, from whichever field this Whisper build reports.

    Older command-line output carries `avg_logprob`. The 1.9 JSON file has no logprob
    at all, only per-token probabilities, so their mean stands in for it.
    """
    logprob = _number(entry.get("avg_logprob"))
    if logprob is None:
        logprob = _number(entry.get("avglogprob"))
    if logprob is not None:
        return round(float(np.exp(logprob)), 4)
    tokens = entry.get("tokens")
    if not isinstance(tokens, list):
        return None
    probabilities: list[float] = []
    for token in tokens:
        if not isinstance(token, dict):
            continue
        if str(token.get("text", "")).startswith("[_BEG"):
            continue  # the begin token is always reported as certain
        value = _number(token.get("p"))
        if value is not None:
            probabilities.append(value)
    if not probabilities:
        return None
    return round(sum(probabilities) / len(probabilities), 4)


def fill_language_probability(segments: list[Segment], log: str) -> list[Segment]:
    """Put back the language confidence that whisper.cpp leaves out of its JSON.

    The tool prints `auto-detected language: ro (p = 0.94)` on stderr but writes only
    the language name to the output file. Without the probability the `lang-uncertain`
    flag can never fire on the GPU path, so it is read back off the log.
    """
    if not segments or segments[0].language_probability is not None:
        return segments
    _, probability = detect_language_from_log(log, "")
    if probability is None:
        return segments
    return [replace(segment, language_probability=probability) for segment in segments]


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
    elif "detected_language_probability" in document:
        # whisper-server verbose_json: the language sits at the top level, as a full
        # name ("english"); `language_probabilities` carries the code instead.
        prob = _number(document.get("detected_language_probability"))
        codes = document.get("language_probabilities")
        if isinstance(codes, dict) and codes:
            language = str(max(codes, key=lambda code: _number(codes[code]) or 0.0))
        else:
            language = str(document.get("detected_language", document.get("language", "")))

    rows = document.get("transcription")
    if not isinstance(rows, list):
        rows = document.get("segments", [])
    if not isinstance(rows, list):
        raise AsrError("whisper JSON has no transcription array")

    parsed: list[tuple[bool, float, float, str, float | None, float | None]] = []
    reported: list[float] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        entry: dict[str, object] = {str(key): value for key, value in row.items()}
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        no_speech = _number(entry.get("no_speech_prob"))
        if no_speech is None:
            no_speech = _number(entry.get("no_speechprob"))
        confidence = _row_confidence(entry)
        offsets = entry.get("offsets")
        if isinstance(offsets, dict):
            # The JSON file whisper.cpp writes names its offsets in milliseconds.
            parsed.append(
                (
                    True,
                    _number(offsets.get("from")) or 0.0,
                    _number(offsets.get("to")) or 0.0,
                    text,
                    confidence,
                    no_speech,
                )
            )
            continue
        # timestamp0/1: Python bindings; start_ts/end_ts: older CLI; start/end:
        # whisper-server verbose_json (seconds). Without the last pair every server
        # segment parsed as 0-0 s and the live pass dropped it as too short.
        start = _first_number(entry, "timestamp0", "start_ts", "start")
        end = _first_number(entry, "timestamp1", "end_ts", "end")
        reported.append(start or 0.0)
        reported.append(end or 0.0)
        parsed.append((False, start or 0.0, end or 0.0, text, confidence, no_speech))

    scale = _time_scale(reported, duration_s)
    segments: list[Segment] = []
    for offset_based, start, end, text, confidence, no_speech in parsed:
        factor = MILLISECOND if offset_based else scale
        segments.append(
            Segment(
                t0=round(start * factor, 3),
                t1=round(end * factor, 3),
                text=text,
                confidence=confidence if confidence is not None else 0.0,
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
