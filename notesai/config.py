"""Configuration loading."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    models: Path
    notes: Path


@dataclass(frozen=True)
class CaptureCfg:
    rate: int
    sink: str
    source: str
    block_target_s: float
    block_max_s: float
    block_min_silence_s: float
    block_flush_min_s: float
    min_speech_ratio: float
    region_merge_s: float
    region_pad_s: float


@dataclass(frozen=True)
class AsrCfg:
    live_model: str
    final_model: str
    gpu_final_model: str
    gpu_min_free_vram_gb: float
    gpu_live_model: str
    gpu_live_min_free_vram_gb: float
    gpu_command: str
    threads: int
    language: str
    language_flag_below: float
    language_retry_max_s: float
    language_min_share: float
    max_live_rss_gb: float
    min_free_ram_gb: float


@dataclass(frozen=True)
class DiarCfg:
    backend: str
    segmentation_model: str
    embedding_model: str
    cluster_threshold: float
    num_clusters: int
    min_duration_on: float
    min_duration_off: float
    threads: int
    vad_model: str


@dataclass(frozen=True)
class SpeakerCfg:
    match_threshold: float
    cluster_threshold: float
    min_enroll_seconds: float
    merge_floor: float


@dataclass(frozen=True)
class ChannelCfg:
    owner: str
    verify: bool


@dataclass(frozen=True)
class EchoCfg:
    dedupe: bool
    min_sim: float
    window_s: float
    text_similarity: float


@dataclass(frozen=True)
class HallucinationCfg:
    entropy_thold: float
    logprob_thold: float
    no_speech_thold: float
    flag_below: float


@dataclass(frozen=True)
class Config:
    paths: Paths
    capture: CaptureCfg
    asr: AsrCfg
    diar: DiarCfg
    speakers: SpeakerCfg
    mic: ChannelCfg
    monitor: ChannelCfg
    echo: EchoCfg
    hallucination: HallucinationCfg

    def model(self, name: str) -> Path:
        candidate = Path(name)
        return candidate if candidate.is_absolute() else self.paths.models / candidate

    @property
    def voiceprint_db(self) -> Path:
        return self.paths.notes / "voiceprints" / "voiceprints.sqlite3"

    @property
    def state_dir(self) -> Path:
        return self.paths.notes / ".state"

    def ensure_dirs(self) -> None:
        self.paths.notes.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.paths.notes / "voiceprints").mkdir(parents=True, exist_ok=True)


def config_path() -> Path:
    override = os.environ.get("NOTESAI_CONFIG")
    if override:
        return Path(override).expanduser()
    return REPO_ROOT / "config.toml"


def _section(raw: dict[str, object], name: str) -> dict[str, object]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"config section [{name}] must be a table")
    return {str(k): v for k, v in value.items()}


def _int(section: dict[str, object], key: str, default: int) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"config key {key!r} must be an integer")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"config key {key!r} must be an integer, got {value!r}") from exc


def _float(section: dict[str, object], key: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"config key {key!r} must be a number")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"config key {key!r} must be a number, got {value!r}") from exc


def _str(section: dict[str, object], key: str, default: str) -> str:
    value = section.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"config key {key!r} must be a string")
    return value


def _bool(section: dict[str, object], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"config key {key!r} must be a boolean")
    return value


def load_config(path: Path | None = None) -> Config:
    cfg_path = path or config_path()
    raw: dict[str, object] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    paths_raw = _section(raw, "paths")
    models = Path(_str(paths_raw, "models", "")).expanduser()
    notes_raw = Path(_str(paths_raw, "notes", "Notes")).expanduser()
    notes = notes_raw if notes_raw.is_absolute() else REPO_ROOT / notes_raw

    capture_raw = _section(raw, "capture")
    asr_raw = _section(raw, "asr")
    diar_raw = _section(raw, "diarization")
    speakers_raw = _section(raw, "speakers")
    echo_raw = _section(raw, "echo")
    hallu_raw = _section(raw, "hallucination")

    channels_raw = _section(raw, "channels")
    mic_raw = _section(channels_raw, "mic")
    monitor_raw = _section(channels_raw, "monitor")

    return Config(
        paths=Paths(models=models, notes=notes),
        capture=CaptureCfg(
            rate=_int(capture_raw, "rate", 16000),
            sink=_str(capture_raw, "sink", ""),
            source=_str(capture_raw, "source", ""),
            block_target_s=_float(capture_raw, "block_target_s", 12.0),
            block_max_s=_float(capture_raw, "block_max_s", 30.0),
            block_min_silence_s=_float(capture_raw, "block_min_silence_s", 0.6),
            block_flush_min_s=_float(capture_raw, "block_flush_min_s", 1.5),
            min_speech_ratio=_float(capture_raw, "min_speech_ratio", 0.15),
            region_merge_s=_float(capture_raw, "region_merge_s", 1.0),
            region_pad_s=_float(capture_raw, "region_pad_s", 0.25),
        ),
        asr=AsrCfg(
            live_model=_str(asr_raw, "live_model", "ggml-large-v3-turbo.bin"),
            final_model=_str(asr_raw, "final_model", "ggml-large-v3-q5_0.bin"),
            gpu_final_model=_str(asr_raw, "gpu_final_model", ""),
            gpu_min_free_vram_gb=_float(asr_raw, "gpu_min_free_vram_gb", 4.0),
            gpu_live_model=_str(asr_raw, "gpu_live_model", "ggml-large-v3-turbo-q5_0.bin"),
            gpu_live_min_free_vram_gb=_float(asr_raw, "gpu_live_min_free_vram_gb", 4.0),
            gpu_command=_str(asr_raw, "gpu_command", ""),
            threads=_int(asr_raw, "threads", 8),
            language=_str(asr_raw, "language", ""),
            language_flag_below=_float(asr_raw, "language_flag_below", 0.8),
            language_retry_max_s=_float(asr_raw, "language_retry_max_s", 5.0),
            language_min_share=_float(asr_raw, "language_min_share", 0.05),
            max_live_rss_gb=_float(asr_raw, "max_live_rss_gb", 8.0),
            min_free_ram_gb=_float(asr_raw, "min_free_ram_gb", 8.0),
        ),
        diar=DiarCfg(
            backend=_str(diar_raw, "backend", "sherpa"),
            segmentation_model=_str(diar_raw, "segmentation_model", ""),
            embedding_model=_str(diar_raw, "embedding_model", ""),
            cluster_threshold=_float(diar_raw, "cluster_threshold", 0.5),
            num_clusters=_int(diar_raw, "num_clusters", -1),
            min_duration_on=_float(diar_raw, "min_duration_on", 0.3),
            min_duration_off=_float(diar_raw, "min_duration_off", 0.5),
            threads=_int(diar_raw, "threads", 4),
            vad_model=_str(diar_raw, "vad_model", "diar/silero_vad.onnx"),
        ),
        speakers=SpeakerCfg(
            match_threshold=_float(speakers_raw, "match_threshold", 0.55),
            cluster_threshold=_float(speakers_raw, "cluster_threshold", 0.45),
            min_enroll_seconds=_float(speakers_raw, "min_enroll_seconds", 3.0),
            merge_floor=_float(speakers_raw, "merge_floor", 0.35),
        ),
        mic=ChannelCfg(
            owner=_str(mic_raw, "owner", "you"),
            verify=_bool(mic_raw, "verify", True),
        ),
        monitor=ChannelCfg(
            owner=_str(monitor_raw, "owner", ""),
            verify=_bool(monitor_raw, "verify", False),
        ),
        echo=EchoCfg(
            dedupe=_bool(echo_raw, "dedupe", True),
            min_sim=_float(echo_raw, "min_sim", 0.70),
            window_s=_float(echo_raw, "window_s", 2.0),
            text_similarity=_float(echo_raw, "text_similarity", 0.82),
        ),
        hallucination=HallucinationCfg(
            entropy_thold=_float(hallu_raw, "entropy_thold", 2.4),
            logprob_thold=_float(hallu_raw, "logprob_thold", -1.0),
            no_speech_thold=_float(hallu_raw, "no_speech_thold", 0.6),
            flag_below=_float(hallu_raw, "flag_below", 0.45),
        ),
    )
