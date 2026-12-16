"""Live capture with rough transcription, plus the refined final pass.

The live pass works in blocks: capture is cut at speech boundaries by a Silero
VAD, and each block is transcribed once. Whisper charges a fixed cost per call
(a whole 30 s encoder pass no matter how short the clip is), so cutting many
tiny utterances is far slower than cutting a few long ones.
"""

from __future__ import annotations

import difflib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .asr import Segment, TranscriptBackend, WhisperServerLive, make_backend
from .audio import (
    CaptureHandle,
    CaptureManager,
    Targets,
    load_channels,
    pcm_duration,
    tail_pcm,
)
from .config import Config
from .diar import Block, BlockCutter, DiarSegment, SherpaDiarizer, SpeakerEmbedder
from .output import (
    Turn,
    append_markdown_turn,
    append_turn,
    read_jsonl,
    write_jsonl,
    write_markdown,
)
from .session import (
    STATUS_FINALIZED,
    ChunkRecord,
    Journal,
    SessionPaths,
    now_iso,
)
from .speakers import VoiceprintStore, dominant_group, normalize
from .sysinfo import process_rss_mb

MIN_UTTERANCE_S = 0.4
MIN_CLUSTER_S = 1.0
# The mic picks up remote speech leaking through the headset, so the owner
# voiceprint is seeded only from turns that look like real speech on that channel.
OWNER_SEED_MIN_S = 1.5
OWNER_SEED_MIN_CONF = 0.45
FRAGMENT_LABEL = "fragment"
POLL_INTERVAL_S = 0.25
MAX_RESTARTS = 5
JOURNAL_FLUSH_S = 5.0
MIC_MEMORY_S = 300.0
RSS_WARN_S = 60.0
SILENCE_LOG_S = 60.0
CHANNELS = ("mic", "monitor")


@dataclass
class ChannelState:
    name: str
    read_pos: int = 0
    captured: int = 0

    def reset_chunk(self) -> None:
        self.read_pos = 0
        self.captured = 0


class WallClock:
    """Maps gap-collapsed capture seconds back to wall-clock time."""

    def __init__(self, journal: Journal, rate: int) -> None:
        self.rate = rate
        self.segments: list[tuple[float, float, datetime]] = []
        total = 0.0
        for chunk in journal.chunks:
            try:
                started = datetime.fromisoformat(chunk.started_at)
            except ValueError:
                continue
            duration = max(chunk.seconds, 0.0)
            self.segments.append((total, total + duration, started))
            total += duration

    def wall(self, seconds: float) -> str:
        for start, end, started in self.segments:
            if start <= seconds <= end:
                moment = started + timedelta(seconds=seconds - start)
                return moment.astimezone().isoformat(timespec="seconds")
        if self.segments:
            last = self.segments[-1]
            moment = last[2] + timedelta(seconds=seconds - last[1])
            return moment.astimezone().isoformat(timespec="seconds")
        return ""


class LiveRunner:
    """Runs capture + rough transcription until `should_stop()` returns True."""

    def __init__(
        self,
        cfg: Config,
        paths: SessionPaths,
        journal: Journal,
        targets: Targets,
        store: VoiceprintStore,
        on_turn: Callable[[Turn, int], None] | None = None,
        backend_intent: str = "",
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.journal = journal
        self.targets = targets
        self.store = store
        self.on_turn = on_turn
        self.rate = cfg.capture.rate
        self.manager = CaptureManager(paths.audio_dir, targets, self.rate)
        self.backend, self.choice = make_backend(cfg, "live", backend_intent or None)
        if isinstance(self.backend, WhisperServerLive):
            self.journal.daemon_pid = self.backend.process.pid
            self.journal.add_log(
                f"live daemon: whisper-server pid {self.backend.process.pid} "
                f"port {self.backend.port} model {self.choice.model}"
            )
            self.journal.save(paths.journal)
        self.embedder = SpeakerEmbedder(cfg)
        self.cutter = BlockCutter(
            cfg,
            self.rate,
            cfg.capture.block_target_s,
            cfg.capture.block_max_s,
            cfg.capture.block_min_silence_s,
        )
        self.states = {name: ChannelState(name) for name in CHANNELS}
        self.chunk_base_seconds = 0.0
        self.wall_base = datetime.now(UTC)
        self.echo_dropped = 0
        self.mic_turns: list[Turn] = []
        self.errors: list[str] = []
        self._should_stop: Callable[[], bool] = lambda: False
        self._last_flush = 0.0
        self._last_rss_warn = 0.0
        self._rss_warned = False
        self.silence: dict[str, float] = dict.fromkeys(CHANNELS, 0.0)

    def close(self) -> None:
        """Stop the live whisper-server daemon; the CPU path has nothing to stop."""
        close = getattr(self.backend, "close", None)
        if callable(close):
            close()

    def _start_chunk(self, gap_seconds: float) -> CaptureHandle:
        handle = self.manager.start_chunk(self.manager.next_chunk_index())
        self.journal.chunks.append(
            ChunkRecord(
                index=handle.index,
                started_at=handle.started_at.isoformat(timespec="seconds"),
                ended_at="",
                exit_code=None,
                gap_seconds=gap_seconds,
                seconds=0.0,
            )
        )
        self.chunk_base_seconds = sum(max(chunk.seconds, 0.0) for chunk in self.journal.chunks[:-1])
        self.wall_base = handle.started_at
        for state in self.states.values():
            state.reset_chunk()
        for name in CHANNELS:
            self.cutter.reset(name)
        self.journal.add_log(
            f"capture chunk {handle.index} started ({self.targets.describe()}) "
            f"+{self.chunk_base_seconds:.0f} s carried"
        )
        self.journal.save(self.paths.journal)
        return handle

    def _finish_chunk(self, handle: CaptureHandle) -> float:
        for name in CHANNELS:
            block = self.cutter.flush(name, self.cfg.capture.block_flush_min_s)
            if block is not None:
                self._handle_block(name, block)
        self.manager.stop_chunk(handle)
        seconds = pcm_duration(handle.mic_path, self.rate)
        record = self.journal.last_chunk
        if record is not None and record.index == handle.index:
            record.ended_at = datetime.now(UTC).isoformat(timespec="seconds")
            record.exit_code = handle.exit_code
            record.seconds = seconds
        self.journal.add_log(f"capture chunk {handle.index} closed ({seconds:.1f} s)")
        self.journal.save(self.paths.journal)
        return seconds

    def run(self, should_stop: Callable[[], bool]) -> None:
        self._should_stop = should_stop
        gap_seconds = 0.0
        if self.journal.chunks:
            gap_seconds = time.time() - _epoch_of(self.journal.chunks[-1].ended_at)
        restarts = 0
        handle = self._start_chunk(max(gap_seconds, 0.0))
        try:
            while True:
                if should_stop():
                    break
                if not handle.alive:
                    self._finish_chunk(handle)
                    if restarts >= MAX_RESTARTS:
                        self.errors.append("capture kept dying; giving up after restarts")
                        break
                    restarts += 1
                    self.journal.add_log(f"capture exited ({handle.exit_code}); restarting")
                    time.sleep(1.0)
                    handle = self._start_chunk(1.0)
                    continue
                for name in CHANNELS:
                    self._pump(name)
                    if should_stop():
                        break
                self._flush()
                time.sleep(POLL_INTERVAL_S)
        finally:
            self._finish_chunk(handle)
            self.journal.save(self.paths.journal)

    def _pump(self, name: str) -> None:
        state = self.states[name]
        record = self.journal.last_chunk
        if record is None:
            return
        path = self.manager.chunk_path(name, record.index)
        new_samples, state.read_pos = tail_pcm(path, state.read_pos)
        if new_samples.size == 0:
            return
        state.captured += new_samples.size
        for block in self.cutter.push(name, new_samples):
            if self._should_stop():
                return
            self._handle_block(name, block)

    def _handle_block(self, name: str, block: Block) -> None:
        if block.speech_ratio < self.cfg.capture.min_speech_ratio:
            self.silence[name] += block.seconds
            return
        segments = self.backend.transcribe(block.audio, self.rate, abort=self._should_stop)
        if not segments:
            self.journal.add_log(f"{name}: no segments in {block.seconds:.0f} s block")
            self.journal.save(self.paths.journal)
            return
        stamp = now_iso()
        for segment in segments:
            if self._should_stop():
                return
            self._emit(name, block, segment, stamp)
        self.journal.add_log(
            f"{name}: transcribed {block.seconds:.0f} s block "
            f"({block.speech_ratio:.0%} speech, {len(segments)} segments)"
        )
        self.journal.save(self.paths.journal)

    def _emit(self, name: str, block: Block, segment: Segment, stamp: str) -> None:
        start = max(int(segment.t0 * self.rate), 0)
        end = min(int(segment.t1 * self.rate), block.audio.size)
        audio = block.audio[start:end]
        duration = audio.size / self.rate
        if duration < MIN_UTTERANCE_S:
            return
        offset = (block.origin + start) / self.rate
        turn = Turn(
            t0=self.chunk_base_seconds + offset,
            t1=self.chunk_base_seconds + (block.origin + end) / self.rate,
            channel=name,
            speaker=name,
            text=segment.text,
            confidence=segment.confidence,
            language=self.cfg.asr.language or "auto",
            similarity=0.0,
            wall=(self.wall_base + timedelta(seconds=offset)).isoformat(timespec="seconds"),
            flags=[],
        )
        embedding = self.embedder.embed(audio, self.rate)
        label, similarity, flags = _attribute(
            self.cfg, self.store, embedding, name, segment, None, duration, stamp
        )
        turn.speaker = label
        turn.similarity = similarity
        turn.flags = flags
        if segment.confidence < self.cfg.hallucination.flag_below:
            turn.flags.append("low-confidence")
        if (
            segment.language_probability is not None
            and segment.language_probability < self.cfg.asr.language_flag_below
        ):
            turn.flags.append("lang-uncertain")
        if name == "monitor" and self._is_echo(turn, embedding):
            self.echo_dropped += 1
            self.journal.add_log(f"dropped echo-suspect monitor turn at {turn.clock()}")
            return
        append_turn(self.paths.draft_jsonl, turn)
        append_markdown_turn(self.paths.draft_md, turn)
        self.journal.bump_turns()
        if self.on_turn is not None:
            self.on_turn(turn, self.journal.turns)
        if name == "mic":
            self.mic_turns.append(turn)
            cutoff = turn.t0 - MIC_MEMORY_S
            while self.mic_turns and self.mic_turns[0].t0 < cutoff:
                self.mic_turns.pop(0)

    def _is_echo(self, turn: Turn, embedding: np.ndarray | None) -> bool:
        if not self.cfg.echo.dedupe or embedding is None:
            return False
        owner = self.cfg.mic.owner
        if not owner:
            return False
        similarity = self.store.similarity_for(owner, embedding)
        if similarity is None or similarity < self.cfg.echo.min_sim:
            return False
        window = self.cfg.echo.window_s
        for mic in self.mic_turns:
            if turn.t0 - window <= mic.t1 and mic.t0 <= turn.t1 + window:
                return True
        return False

    def _flush(self) -> None:
        now = time.monotonic()
        record = self.journal.last_chunk
        if now - self._last_flush >= JOURNAL_FLUSH_S:
            self._last_flush = now
            if record is not None:
                record.seconds = pcm_duration(
                    self.manager.chunk_path("monitor", record.index), self.rate
                )
            self.journal.save(self.paths.journal)
        if not self._rss_warned and now - self._last_rss_warn >= RSS_WARN_S:
            self._last_rss_warn = now
            rss = process_rss_mb()
            if rss > self.cfg.asr.max_live_rss_gb * 1024.0:
                self._rss_warned = True
                self.journal.add_log(f"live process reached {rss / 1024.0:.1f} GB RSS")
                self.journal.save(self.paths.journal)
        for name in CHANNELS:
            quiet = self.silence[name]
            if quiet >= SILENCE_LOG_S:
                self.silence[name] = 0.0
                self.journal.add_log(f"{name}: {quiet:.0f} s with no speech")
                self.journal.save(self.paths.journal)


def _epoch_of(iso: str) -> float:
    try:
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return time.time()


@dataclass
class FinalReport:
    turns: list[Turn]
    backend: str
    model: str
    reason: str
    seconds: float
    speech_seconds: float
    diar_segments: int
    echo_dropped: int


@dataclass
class ScoredTurn:
    turn: Turn
    embedding: np.ndarray | None


def reconcile_chunks(journal: Journal, audio_dir: Path, rate: int) -> None:
    """Correct journal chunk durations against the audio actually on disk.

    A capture process that was killed never records its chunk duration, and a
    wrong duration shifts every wall-clock timestamp in the final pass.
    """
    for chunk in journal.chunks:
        stored = max(
            pcm_duration(audio_dir / f"mic.{chunk.index:04d}.pcm", rate),
            pcm_duration(audio_dir / f"monitor.{chunk.index:04d}.pcm", rate),
        )
        if stored <= 0.0:
            continue
        if abs(stored - chunk.seconds) > 0.5:
            journal.add_log(
                f"chunk {chunk.index} corrected {chunk.seconds:.1f} s -> {stored:.1f} s"
            )
            chunk.seconds = stored
        if not chunk.ended_at:
            chunk.ended_at = now_iso()
            journal.add_log(f"chunk {chunk.index} closed: capture process is gone")


class PipelineError(RuntimeError):
    """The pipeline cannot do the requested work with what is on disk."""


def mic_voiceprint(cfg: Config, paths: SessionPaths) -> tuple[np.ndarray, float, int, int]:
    """Build one owner vector from the dominant voice among a session's mic turns.

    Returns the vector, the seconds of speech behind it, how many mic turns agreed,
    and how many were left out as different voices. It reads the turn boundaries the
    refined pass already wrote, so `notesai refine` has to have run first.
    """
    source = paths.final_jsonl if paths.final_jsonl.exists() else paths.draft_jsonl
    if not source.exists():
        raise PipelineError(
            f"no transcript for {paths.session_id}; run `notesai refine --session ...` first"
        )
    turns = [turn for turn in read_jsonl(source) if turn.channel == "mic"]
    if not turns:
        raise PipelineError(f"{paths.session_id} has no mic turns to enroll from")
    mic, _monitor = load_channels(paths.audio_dir)
    rate = cfg.capture.rate
    embedder = SpeakerEmbedder(cfg)
    vectors: list[np.ndarray] = []
    durations: list[float] = []
    for turn in turns:
        chunk = mic[int(turn.t0 * rate) : int(turn.t1 * rate)]
        vector = embedder.embed(chunk, rate)
        if vector is None:
            continue
        vectors.append(normalize(vector))
        durations.append(turn.t1 - turn.t0)
    if not vectors:
        raise PipelineError(f"{paths.session_id} mic turns were too short to embed")
    group = dominant_group(vectors, cfg.speakers.match_threshold)
    mean = normalize(np.mean([vectors[index] for index in group], axis=0))
    seconds = sum(durations[index] for index in group)
    return mean, seconds, len(group), len(vectors) - len(group)


def finalize(
    cfg: Config,
    paths: SessionPaths,
    journal: Journal,
    store: VoiceprintStore,
    backend_force: str | None = None,
) -> FinalReport:
    """Re-transcribe and re-attribute the whole session with the final model.

    An explicit `backend_force` (--gpu / --cpu on the command line) wins;
    otherwise the session's own `backend_intent`, set at `notesai start`,
    decides whether the card is claimed.
    """
    mic, monitor = load_channels(paths.audio_dir)
    rate = cfg.capture.rate
    reconcile_chunks(journal, paths.audio_dir, rate)
    clock = WallClock(journal, rate)
    diarizer = SherpaDiarizer(cfg)
    effective_force = backend_force or (journal.backend_intent or None)
    backend, choice = make_backend(cfg, "final", effective_force)

    diar_segments = diarizer.diarize(monitor, rate)
    cluster_labels = _cluster_labels(cfg, diarizer, store, monitor, diar_segments)

    mic_blocks = _speech_blocks(cfg, mic, rate)
    monitor_blocks = _speech_blocks(cfg, monitor, rate)
    captured = max(mic.size, monitor.size) / rate
    speech = sum(block.seconds for block in mic_blocks) + sum(
        block.seconds for block in monitor_blocks
    )
    journal.add_log(
        f"refined pass: {speech:.0f} s of speech in {captured:.0f} s captured "
        f"({len(mic_blocks)} mic blocks, {len(monitor_blocks)} monitor blocks)"
    )
    journal.save(paths.journal)

    mic_regions = _transcribe_regions(cfg, backend, mic_blocks, rate, "mic")
    monitor_regions = _transcribe_regions(cfg, backend, monitor_blocks, rate, "monitor")
    languages = session_languages(cfg, (mic_regions, monitor_regions))
    retried = 0
    if languages:
        retried += retry_foreign_regions(cfg, backend, mic_regions, rate, "mic", languages)
        retried += retry_foreign_regions(cfg, backend, monitor_regions, rate, "monitor", languages)
    if retried:
        journal.add_log(
            f"language retry: {retried} short region(s) answered in a language this session "
            f"does not speak ({', '.join(languages[:MAX_RETRY_LANGUAGES])})"
        )
        journal.save(paths.journal)

    scored: list[ScoredTurn] = []
    scored.extend(
        _channel_turns(cfg, store, diarizer.embedder, mic, mic_regions, rate, "mic", clock, None)
    )
    scored.extend(
        _channel_turns(
            cfg,
            store,
            diarizer.embedder,
            monitor,
            monitor_regions,
            rate,
            "monitor",
            clock,
            diar_segments,
        )
    )

    for item in scored:
        if item.turn.speaker in cluster_labels:
            item.turn.speaker = cluster_labels[item.turn.speaker]
    scored.sort(key=lambda item: (item.turn.t0, item.turn.channel))
    turns, echo_dropped = _drop_echo(cfg, store, scored)
    kept, mic_leaked = _drop_leakage(cfg, turns)
    echo_dropped += mic_leaked
    meta = _final_meta(cfg, journal, choice.kind, choice.model, choice.reason, kept)
    write_jsonl(paths.final_jsonl, kept)
    write_markdown(paths.final_md, meta, kept)
    journal.status = STATUS_FINALIZED
    journal.turns = len(kept)
    journal.add_log(
        f"refined pass: {choice.kind}/{choice.model} produced {len(kept)} turns "
        f"from {speech:.0f} s of speech in {captured:.0f} s"
    )
    journal.save(paths.journal)
    return FinalReport(
        turns=kept,
        backend=choice.kind,
        model=choice.model,
        reason=choice.reason,
        seconds=captured,
        speech_seconds=speech,
        diar_segments=len(diar_segments),
        echo_dropped=echo_dropped,
    )


def _cluster_labels(
    cfg: Config,
    diarizer: SherpaDiarizer,
    store: VoiceprintStore,
    monitor: np.ndarray,
    diar_segments: list[DiarSegment],
) -> dict[str, str]:
    """Give each diarization cluster a stable name or unknown-N label."""
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    seconds: dict[int, float] = {}
    rate = cfg.capture.rate
    for segment in diar_segments:
        chunk = monitor[int(segment.start * rate) : int(segment.end * rate)]
        if chunk.size < int(MIN_UTTERANCE_S * rate):
            continue
        embedding = diarizer.embedder.embed(chunk, rate)
        if embedding is None:
            continue
        sums[segment.label] = (
            embedding if segment.label not in sums else sums[segment.label] + embedding
        )
        counts[segment.label] = counts.get(segment.label, 0) + 1
        seconds[segment.label] = seconds.get(segment.label, 0.0) + (segment.end - segment.start)

    labels: dict[str, str] = {}
    stamp = now_iso()
    for label, total in sums.items():
        mean = total / max(counts.get(label, 1), 1)
        match = store.lookup(mean, cfg.speakers.match_threshold)
        if match is not None:
            labels[str(label)] = match.label
            continue
        cluster = store.assign_cluster(
            mean,
            cfg.speakers.cluster_threshold,
            "monitor",
            stamp,
            seconds.get(label, 0.0),
        )
        labels[str(label)] = cluster.label
    return labels


def _speech_blocks(cfg: Config, audio: np.ndarray, rate: int) -> list[Block]:
    """Cut a finished channel down to the stretches that contain speech.

    Silero classifies every window once, so dead air never reaches Whisper and
    costs neither time nor hallucinations. Regions stay long because Whisper pays
    for a whole 30 s encoder pass whether the clip inside it is 3 s or 30 s.
    """
    if audio.size == 0:
        return []
    cutter = BlockCutter(
        cfg,
        rate,
        cfg.capture.block_max_s,
        cfg.capture.block_max_s,
        cfg.capture.block_min_silence_s,
    )
    cutter.scan("final", audio)
    return [
        Block(audio=audio[start:end], origin=start, speech_ratio=1.0, rate=rate)
        for start, end in cutter.regions("final")
    ]


@dataclass
class Region:
    """One transcribed speech region of one channel, and what the pass decided about it."""

    block: Block
    segments: list[Segment]
    forced_language: str | None = None


def _transcribe_regions(
    cfg: Config, backend: TranscriptBackend, blocks: list[Block], rate: int, channel: str
) -> list[Region]:
    """Transcribe every region of one channel before any of it is attributed.

    Transcription is its own phase because the language retry below re-runs regions,
    and a re-run must not feed the same clip into the voiceprint harvest twice.
    """
    regions: list[Region] = []
    total = len(blocks)
    speech_total = sum(block.seconds for block in blocks)
    speech_done = 0.0
    started = time.monotonic()
    for done, block in enumerate(blocks, start=1):
        regions.append(Region(block=block, segments=backend.transcribe(block.audio, rate)))
        speech_done += block.seconds
        elapsed = time.monotonic() - started
        rate_s_per_s = elapsed / max(speech_done, 1.0)
        left = (speech_total - speech_done) * rate_s_per_s
        print(
            f"progress {channel}: region {done}/{total}, {speech_done:.0f}/"
            f"{speech_total:.0f} s of speech, ~{left:.0f} s left",
            flush=True,
        )
    return regions


def session_languages(cfg: Config, channels: tuple[list[Region], ...]) -> list[str]:
    """The languages this session actually speaks, ranked by transcribed seconds.

    Measured on probe1 (fp16 large-v3): ro 415 s, en 366 s, es 2 s. Short turns that
    mix Romanian and English ("Da, se trimite at some point") auto-detect below
    `asr.language_flag_below` all the time, and 59 of them were right: a code-switch
    is not a misdetection. A language that holds no share of the session at all is the
    mistake worth correcting.
    """
    seconds: dict[str, float] = {}
    for regions in channels:
        for region in regions:
            for segment in region.segments:
                seconds[segment.language] = seconds.get(segment.language, 0.0) + max(
                    segment.t1 - segment.t0, 0.0
                )
    total = sum(seconds.values())
    if total <= 0.0:
        return []
    floor = cfg.asr.language_min_share * total
    return [
        language
        for language, held in sorted(seconds.items(), key=lambda item: item[1], reverse=True)
        if held >= floor
    ]


MAX_RETRY_LANGUAGES = 3


def retry_foreign_regions(
    cfg: Config,
    backend: TranscriptBackend,
    regions: list[Region],
    rate: int,
    channel: str,
    languages: list[str],
) -> int:
    """Re-transcribe short regions that answered in a language this session never speaks.

    Measured on probe1: a 1.8 s mic clip came out as Spanish ("Estándar de aquí es..."
    where the q5_0 CPU pass wrote "standard I guess") while 59 short regions detected as
    Romanian or English were genuine code-switching. Only the foreign one is retried. A
    region that short cannot pick a language by itself, so every language the session
    does speak is tried and the transcription the model was most confident about wins.
    A short region landing in a language the meeting otherwise never uses is far more
    likely a bad guess than a guest speaking it; if the meeting really uses that
    language it clears `asr.language_min_share` and is left alone.
    """
    if cfg.asr.language_retry_max_s <= 0.0 or not languages:
        return 0
    candidates = languages[:MAX_RETRY_LANGUAGES]
    retried = 0
    for region in regions:
        if not region_language_is_foreign(cfg, region, languages):
            continue
        best: list[Segment] = []
        for language in candidates:
            fresh = backend.transcribe(region.block.audio, rate, language=language)
            if fresh and _mean_confidence(fresh) > _mean_confidence(best):
                best = fresh
        if not best:
            continue
        region.segments = best
        region.forced_language = best[0].language
        retried += 1
    if retried:
        print(
            f"progress {channel}: retried {retried} region(s) under "
            f"{cfg.asr.language_retry_max_s:.1f} s that answered in a language this "
            f"session does not speak ({', '.join(candidates)})",
            flush=True,
        )
    return retried


def _mean_confidence(segments: list[Segment]) -> float:
    """Average segment confidence, 0 for nothing transcribed."""
    if not segments:
        return 0.0
    return sum(segment.confidence for segment in segments) / len(segments)


def region_language_is_foreign(cfg: Config, region: Region, languages: list[str]) -> bool:
    """Whether every segment of this region landed outside the languages the session speaks."""
    if region.block.seconds >= cfg.asr.language_retry_max_s:
        return False
    if not region.segments:
        return False
    return all(segment.language not in languages for segment in region.segments)


def language_flags(cfg: Config, segment: Segment, forced_language: str | None) -> list[str]:
    """What the region's language decision is worth as a flag.

    A retried region has no detection probability left to judge, so it carries
    `lang-forced` instead of `lang-uncertain`: the language was chosen for it.
    """
    if forced_language is not None:
        return ["lang-forced"]
    if (
        segment.language_probability is not None
        and segment.language_probability < cfg.asr.language_flag_below
    ):
        return ["lang-uncertain"]
    return []


def _channel_turns(
    cfg: Config,
    store: VoiceprintStore,
    embedder: SpeakerEmbedder,
    audio: np.ndarray,
    regions: list[Region],
    rate: int,
    channel: str,
    clock: WallClock,
    diar_segments: list[DiarSegment] | None,
) -> list[ScoredTurn]:
    scored: list[ScoredTurn] = []
    stamp = now_iso()

    for region in regions:
        base = region.block.origin / rate
        for segment in region.segments:
            start = base + segment.t0
            end = base + segment.t1
            chunk = audio[int(start * rate) : int(end * rate)]
            if chunk.size < int(MIN_UTTERANCE_S * rate):
                chunk = audio[int(start * rate) : int(end * rate) + rate // 4]
            embedding = embedder.embed(chunk, rate) if chunk.size else None
            placed = replace(segment, t0=start, t1=end)
            speaker, similarity, flags = _attribute(
                cfg,
                store,
                embedding,
                channel,
                placed,
                diar_segments,
                max(chunk.size / rate, 0.0),
                stamp,
            )
            confidence = segment.confidence
            if confidence < cfg.hallucination.flag_below:
                flags.append("low-confidence")
            flags.extend(language_flags(cfg, segment, region.forced_language))

            scored.append(
                ScoredTurn(
                    turn=Turn(
                        t0=start,
                        t1=end,
                        channel=channel,
                        speaker=speaker,
                        text=segment.text,
                        confidence=confidence,
                        language=segment.language,
                        similarity=similarity,
                        wall=clock.wall(start),
                        flags=flags,
                    ),
                    embedding=embedding,
                )
            )

    return scored


def _attribute(
    cfg: Config,
    store: VoiceprintStore,
    embedding: np.ndarray | None,
    channel: str,
    segment: Segment,
    diar_segments: list[DiarSegment] | None,
    duration: float,
    stamp: str,
) -> tuple[str, float, list[str]]:
    channel_cfg = cfg.mic if channel == "mic" else cfg.monitor
    flags: list[str] = []
    diar_label = ""
    best_overlap = 0.0
    if diar_segments:
        for item in diar_segments:
            overlap = min(item.end, segment.t1) - max(item.start, segment.t0)
            if overlap > best_overlap:
                best_overlap = overlap
                diar_label = str(item.label)

    if embedding is None:
        label = channel_cfg.owner or (diar_label or "unknown-0")
        return label, 0.0, ["no-embedding"]

    if channel_cfg.owner:
        owner = channel_cfg.owner
        own = store.similarity_for(owner, embedding)
        if own is None:
            # Seed from a turn that is long and confident enough to be the owner;
            # a leakage fragment must never become the voiceprint of "you".
            if duration >= OWNER_SEED_MIN_S and segment.confidence >= OWNER_SEED_MIN_CONF:
                store.enroll(owner, embedding, duration, stamp)
                own = 1.0
            else:
                own = 0.0
        elif own >= cfg.speakers.match_threshold and duration >= 0.6 and segment.confidence >= 0.30:
            store.enroll(owner, embedding, duration, stamp)
        if own < cfg.speakers.match_threshold and channel_cfg.verify:
            flags.append("voice-mismatch")
        return owner, own, flags

    match = store.lookup(embedding, cfg.speakers.match_threshold)
    # A diarization cluster pooled several utterances from one voice, which is a
    # steadier call than a single Whisper segment's embedding.
    if diar_label and best_overlap >= duration * 0.5:
        return diar_label, (match.similarity if match is not None else 0.0), flags
    if match is not None:
        return match.label, match.similarity, flags
    if duration < MIN_CLUSTER_S:
        flags.append("short-fragment")
        return FRAGMENT_LABEL, 0.0, flags
    cluster = store.assign_cluster(
        embedding, cfg.speakers.cluster_threshold, channel, stamp, duration
    )
    return cluster.label, cluster.similarity, flags


def _text_key(text: str) -> str:
    """Case-insensitive, punctuation-free form used to compare text across channels."""
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def _drop_leakage(cfg: Config, turns: list[Turn]) -> tuple[list[Turn], int]:
    """Drop mic turns that only repeat a monitor turn from the same moment.

    Remote speech leaks through the headset into the mic, so a mic turn whose text
    matches a monitor turn overlapping in time is the far end rather than the owner
    speaking. Text and time are used on purpose: the owner voiceprint alone has
    proved too fragile to be the only signal.
    """
    if not cfg.echo.dedupe or not cfg.mic.owner:
        return turns, 0
    window = cfg.echo.window_s
    monitor: list[tuple[str, Turn]] = []
    for turn in turns:
        if turn.channel == "monitor":
            key = _text_key(turn.text)
            if key:
                monitor.append((key, turn))
    kept: list[Turn] = []
    dropped = 0
    for turn in turns:
        key = _text_key(turn.text)
        if turn.channel != "mic" or not key:
            kept.append(turn)
            continue
        leaked = any(
            other.t0 - window <= turn.t1
            and other.t1 + window >= turn.t0
            and difflib.SequenceMatcher(None, key, other_key).ratio() >= cfg.echo.text_similarity
            for other_key, other in monitor
        )
        if leaked:
            dropped += 1
            continue
        kept.append(turn)
    return kept, dropped


def _drop_echo(
    cfg: Config,
    store: VoiceprintStore,
    scored: list[ScoredTurn],
) -> tuple[list[Turn], int]:
    if not cfg.echo.dedupe or not cfg.mic.owner:
        return [item.turn for item in scored], 0
    owner = cfg.mic.owner
    window = cfg.echo.window_s
    mic_turns = [item.turn for item in scored if item.turn.channel == "mic"]
    kept: list[Turn] = []
    dropped = 0
    for item in scored:
        turn = item.turn
        if turn.channel != "monitor" or item.embedding is None:
            kept.append(turn)
            continue
        similarity = store.similarity_for(owner, item.embedding)
        if similarity is None or similarity < cfg.echo.min_sim:
            kept.append(turn)
            continue
        overlaps = any(
            turn.t0 - window <= mic.t1 and mic.t0 <= turn.t1 + window for mic in mic_turns
        )
        if overlaps:
            dropped += 1
            continue
        kept.append(turn)
    return kept, dropped


def _final_meta(
    cfg: Config,
    journal: Journal,
    kind: str,
    model: str,
    reason: str,
    turns: list[Turn],
) -> dict[str, object]:
    speakers: list[str] = []
    for turn in turns:
        if turn.speaker not in speakers:
            speakers.append(turn.speaker)
    return {
        "title": journal.title,
        "session": journal.session_id,
        "date": journal.created_at[:10],
        "status": "final",
        "speakers": speakers,
        "asr": f"{model} ({kind})",
        "asr_note": reason,
        "live_model": journal.live_model,
        "diarization": f"sherpa-onnx {cfg.diar.segmentation_model.split('/')[-1]}",
        "voiceprints": cfg.diar.embedding_model.split("/")[-1],
        "capture": f"monitor={journal.sink} mic={journal.source}",
        "captured_by": "notesai 0.1.0",
        "turns": len(turns),
    }
