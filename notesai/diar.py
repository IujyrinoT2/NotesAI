"""Speaker diarization, embeddings and live block cutting through sherpa-onnx.

ONNX only: no torch, no Hugging Face token.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sherpa_onnx

from .config import Config
from .speakers import normalize


class DiarizerError(RuntimeError):
    """Raised when the diarization models are missing or misconfigured."""


@dataclass(frozen=True)
class DiarSegment:
    start: float
    end: float
    label: int


@dataclass(frozen=True)
class Block:
    """A slice of one channel cut at a speech boundary, ready for transcription."""

    audio: np.ndarray
    origin: int
    speech_ratio: float
    rate: int = 16000

    @property
    def seconds(self) -> float:
        return float(self.audio.size) / float(self.rate)


def _embedding_config(cfg: Config) -> sherpa_onnx.SpeakerEmbeddingExtractorConfig:
    model = cfg.model(cfg.diar.embedding_model)
    if not model.exists():
        raise DiarizerError(f"speaker embedding model not found: {model}")
    return sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model),
        num_threads=cfg.diar.threads,
    )


class SpeakerEmbedder:
    """Turns a speech excerpt into a fixed-size speaker vector."""

    def __init__(self, cfg: Config) -> None:
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(_embedding_config(cfg))
        self.dim = int(self.extractor.dim)

    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray | None:
        if samples.size < int(0.2 * sample_rate):
            return None
        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate, np.ascontiguousarray(samples, dtype=np.float32))
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        return np.asarray(self.extractor.compute(stream), dtype=np.float32)


def embed_clip(
    cfg: Config, samples: np.ndarray, rate: int, max_window_s: float = 30.0
) -> tuple[np.ndarray, float]:
    """Average one speaker vector over a whole clip, window by window.

    This is how a voiceprint gets enrolled from a clip recorded on purpose,
    rather than from whatever the mic happened to pick up during a meeting.
    """
    if samples.size == 0:
        raise DiarizerError("clip is empty")
    embedder = SpeakerEmbedder(cfg)
    window = max(int(max_window_s * rate), 1)
    vectors: list[np.ndarray] = []
    for start in range(0, samples.size, window):
        chunk = samples[start : start + window]
        if chunk.size < int(1.0 * rate):
            continue
        vector = embedder.embed(chunk, rate)
        if vector is not None:
            vectors.append(normalize(vector))
    if not vectors:
        raise DiarizerError("no speech embedding could be taken from the clip")
    return np.mean(vectors, axis=0).astype(np.float32), samples.size / rate


class SherpaDiarizer:
    """Whole-audio diarization: pyannote segmentation plus speaker clustering."""

    def __init__(self, cfg: Config) -> None:
        segmentation = cfg.model(cfg.diar.segmentation_model)
        if not segmentation.exists():
            raise DiarizerError(f"segmentation model not found: {segmentation}")
        diar_cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation),
                    window_shift_ratio=0.1,
                )
            ),
            embedding=_embedding_config(cfg),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=cfg.diar.num_clusters,
                threshold=cfg.diar.cluster_threshold,
            ),
            min_duration_on=cfg.diar.min_duration_on,
            min_duration_off=cfg.diar.min_duration_off,
        )
        if not diar_cfg.validate():
            raise DiarizerError("sherpa-onnx rejected the diarization configuration")
        self.diarizer = sherpa_onnx.OfflineSpeakerDiarization(diar_cfg)
        self.sample_rate = int(self.diarizer.sample_rate)
        self.embedder = SpeakerEmbedder(cfg)

    def diarize(self, samples: np.ndarray, sample_rate: int) -> list[DiarSegment]:
        if samples.size == 0:
            return []
        if sample_rate != self.sample_rate:
            raise DiarizerError(f"diarizer needs {self.sample_rate} Hz, got {sample_rate} Hz")
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        segments: list[DiarSegment] = []
        for row in self.diarizer.process(audio).sort_by_start_time():
            segments.append(
                DiarSegment(
                    start=float(row.start),
                    end=float(row.end),
                    label=int(row.speaker),
                )
            )
        return segments


@dataclass
class _CutterState:
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    origin: int = 0
    classified: int = 0
    speech: int = 0
    last_speech: int = 0
    silence: int = 0
    total: int = 0
    spans: list[tuple[int, int]] = field(default_factory=list)
    span_start: int | None = None
    span_end: int = 0


class BlockCutter:
    """Cut a live channel stream into blocks that end at speech boundaries.

    Silero is exposed per window, so the endpointing lives here: a block is
    emitted once `min_silence_s` of quiet follows at least `target_s` of audio,
    and long speech is force-cut at `max_s`. Every sample is classified exactly
    once, so the cost stays linear in capture time.
    """

    def __init__(
        self,
        cfg: Config,
        sample_rate: int,
        target_s: float,
        max_s: float,
        min_silence_s: float,
    ) -> None:
        model = cfg.model(cfg.diar.vad_model)
        if not model.exists():
            raise DiarizerError(f"VAD model not found: {model}")
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(model)
        vad_cfg.silero_vad.threshold = 0.5
        vad_cfg.silero_vad.min_silence_duration = min_silence_s
        vad_cfg.silero_vad.min_speech_duration = 0.2
        vad_cfg.silero_vad.max_speech_duration = int(max_s)
        vad_cfg.sample_rate = sample_rate
        if not vad_cfg.validate():
            raise DiarizerError("sherpa-onnx rejected the VAD configuration")
        self.vad = sherpa_onnx.VadModel.create(config=vad_cfg)
        self.rate = sample_rate
        self.window = int(self.vad.window_size())
        self.target = int(target_s * sample_rate)
        self.hard_max = int(max_s * sample_rate)
        self.min_silence = int(min_silence_s * sample_rate)
        self.merge_gap = int(cfg.capture.region_merge_s * sample_rate)
        self.span_close = max(self.merge_gap, self.min_silence)
        self.region_cap = int(max_s * sample_rate)
        self.region_pad = int(cfg.capture.region_pad_s * sample_rate)
        self._states: dict[str, _CutterState] = {}

    def reset(self, name: str) -> None:
        self._states.pop(name, None)

    def push(self, name: str, samples: np.ndarray) -> list[Block]:
        """Feed new samples for one channel and return the blocks that are ready."""
        state = self._classify(name, samples)
        blocks: list[Block] = []
        while True:
            cut = self._cut_at(state)
            if cut is None:
                break
            blocks.append(self._take(state, cut))
        return blocks

    def scan(self, name: str, samples: np.ndarray) -> None:
        """Classify a whole channel for region detection, without cutting blocks."""
        self._classify(name, samples)

    def _classify(self, name: str, samples: np.ndarray) -> _CutterState:
        state = self._states.setdefault(name, _CutterState())
        state.audio = np.concatenate((state.audio, samples)) if state.audio.size else samples
        state.total += samples.size
        position = state.classified - state.origin
        while position + self.window <= state.audio.size:
            window = state.audio[position : position + self.window]
            window_start = state.origin + position
            absolute = window_start + self.window
            if self.vad.is_speech(window):
                state.silence = 0
                if state.span_start is None:
                    state.span_start = window_start
                state.span_end = absolute
            else:
                state.silence += self.window
                if state.span_start is not None and state.silence >= self.span_close:
                    state.spans.append((state.span_start, state.span_end))
                    state.span_start = None
            position += self.window
        state.classified = state.origin + position
        return state

    def flush(self, name: str, min_s: float) -> Block | None:
        """Emit whatever is left when a capture chunk ends."""
        state = self._states.get(name)
        if state is None or state.audio.size < int(min_s * self.rate):
            self.reset(name)
            return None
        block = self._take(state, state.origin + state.audio.size)
        self.reset(name)
        return block

    def regions(self, name: str) -> list[tuple[int, int]]:
        """Sample ranges holding speech, packed to fill Whisper's encoder windows.

        Whisper charges for a whole encoder window no matter how little speech is
        inside it, so the goal is few long regions rather than little audio: a gap
        is swallowed when the result still fits one window, and thrown away when
        it would not.
        """
        state = self._states.get(name)
        if state is None:
            return []
        spans = list(state.spans)
        if state.span_start is not None:
            spans.append((state.span_start, state.span_end))
        cap = self.region_cap
        pieces: list[tuple[int, int]] = []
        for start, end in spans:
            start = max(0, start - self.region_pad)
            end = min(state.total, end + self.region_pad)
            while end - start > cap:
                pieces.append((start, start + cap))
                start += cap
            pieces.append((start, end))
        packed: list[tuple[int, int]] = []
        for start, end in pieces:
            if packed and end - packed[-1][0] <= cap:
                packed[-1] = (packed[-1][0], max(packed[-1][1], end))
            else:
                packed.append((start, end))
        shortest = int(0.5 * self.rate)
        return [item for item in packed if item[1] - item[0] >= shortest]

    def _spans_in(self, state: _CutterState) -> list[tuple[int, int]]:
        """Speech spans clipped to the part of the channel not cut yet."""
        left = state.origin
        right = state.origin + state.audio.size
        spans = [
            (max(start, left), min(end, right))
            for start, end in state.spans
            if end > left and start < right
        ]
        if state.span_start is not None and state.span_end > left and state.span_start < right:
            spans.append((max(state.span_start, left), min(state.span_end, right)))
        return [(start, end) for start, end in spans if end > start]

    def _cut_at(self, state: _CutterState) -> int | None:
        """Earliest legal cut: a speech edge with silence behind it, else the hard cap.

        Spans decide the cut rather than the last speech window, so a large batch
        of samples cannot pile up into one oversized block.
        """
        length = state.audio.size
        edges = [end for _, end in self._spans_in(state)]
        if length >= self.hard_max:
            cap = state.origin + self.hard_max
            inside = [edge for edge in edges if edge <= cap and edge - state.origin >= self.target]
            if inside:
                return max(inside)
            return cap
        if length < self.target:
            return None
        behind = [
            edge
            for edge in edges
            if edge - state.origin >= self.target
            and state.origin + length - edge >= self.min_silence
        ]
        if behind:
            return min(behind)
        if not edges:
            # Nothing but quiet buffered: drop the stretch instead of growing forever.
            return state.origin + self.target
        return None

    def _take(self, state: _CutterState, cut: int) -> Block:
        start = state.origin
        audio = state.audio[: cut - start :]
        spans = self._spans_in(state)
        kept = [(begin, end) for begin, end in spans if begin < cut and end > start]
        speech = sum(min(end, cut) - max(start, begin) for begin, end in kept)
        block = Block(
            audio=audio,
            origin=start,
            speech_ratio=speech / max(audio.size, 1),
            rate=self.rate,
        )
        state.audio = state.audio[cut - start :]
        state.origin = cut
        state.classified = max(state.classified, cut)
        state.silence = 0
        state.spans = [(begin, end) for begin, end in state.spans if end > cut]
        if state.span_start is not None and state.span_end <= cut:
            state.span_start = None
        return block
