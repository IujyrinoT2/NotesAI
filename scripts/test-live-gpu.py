#!/usr/bin/env python3
"""Run 60 s of a real meeting through the live backend stack, block by block.

Streams saved meeting audio in block_target_s pieces through exactly the backend
`notesai start` would pick (server / cpu), and prints per-block latency, decode
speed as x-realtime, and segment samples. It does not diarize or write notes —
it measures the live transcription path only.

  ./scripts/test-live-gpu.py                       # latest session, 60 s, 12 s blocks
  ./scripts/test-live-gpu.py --session 2026-12-14_2008_ra-daily-standup
  ./scripts/test-live-gpu.py --backend cpu         # pin the CPU baseline
  ./scripts/test-live-gpu.py --duration 120 --block 30
  ./scripts/test-live-gpu.py --session 2026-12-15_1806_meeting --start 300

The monitor channel (what everyone said on the call) is transcribed by default.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

# Same rule as bench-refine.sh: run on the pinned venv, or hand back to it. The
# script needs pywhispercpp and numpy, which only exist inside .venv.
ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), str(__file__), *sys.argv[1:]])

from notesai.asr import make_backend  # noqa: E402
from notesai.audio import load_channels  # noqa: E402
from notesai.config import Config, load_config  # noqa: E402


def pick_audio_dir(cfg: Config, session: str | None) -> Path:
    dirs = sorted(
        path
        for path in (cfg.paths.notes / "audio").glob("*")
        if path.is_dir() and any(path.glob("monitor.*.pcm"))
    )
    if session is not None:
        wanted = [d for d in dirs if session in d.name]
        if not wanted:
            print(f"no audio dir matches {session!r}; sessions on disk:")
            for d in dirs:
                print(f"  {d.name}")
            sys.exit(1)
        if len(wanted) > 1:
            print(f"{session!r} matches several sessions:")
            for d in wanted:
                print(f"  {d.name}")
            sys.exit(1)
        return Path(wanted[0])
    if not dirs:
        print(f"no sessions under {cfg.paths.notes}; capture one first")
        sys.exit(1)
    return Path(dirs[-1])


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    import wave

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--config", type=Path, default=None, help="path to config.toml")
    parser.add_argument("--session", default=None, help="session folder name or fragment")
    parser.add_argument("--duration", type=float, default=60.0, help="seconds to replay")
    parser.add_argument(
        "--start", type=float, default=0.0, help="skip this many seconds of audio first"
    )
    parser.add_argument(
        "--block",
        type=float,
        default=12.0,
        help="block length s (live default: capture.block_target_s)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="backend intent, same meaning as the notesai flags: auto picks the GPU "
        "server when the VRAM gate passes; gpu refuses if it cannot",
    )
    parser.add_argument(
        "--channel", choices=("monitor", "mic"), default="monitor", help="which channel to replay"
    )
    parser.add_argument(
        "--wav-out",
        type=Path,
        default=None,
        help="also write the clip here as wav for whisper-cli comparisons",
    )
    parser.add_argument(
        "--model",
        default="",
        help="override asr.gpu_live_model for this run, e.g. ggml-large-v3-turbo.bin",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg = replace(cfg, asr=replace(cfg.asr, gpu_live_model=args.model))
    audio_dir = pick_audio_dir(cfg, args.session)
    mic, monitor = load_channels(audio_dir)
    channel = monitor if args.channel == "monitor" else mic
    if channel.size == 0:
        print(f"{audio_dir.name} has no {args.channel} audio")
        return 1

    first = min(int(args.start * cfg.capture.rate), channel.size)
    take = min(channel.size - first, int(args.duration * cfg.capture.rate))
    audio = channel[first : first + take]
    print(f"session: {audio_dir.name}")
    print(
        f"channel: {args.channel}  replaying {take / cfg.capture.rate:.1f} s "
        f"in {args.block:.0f} s blocks"
    )

    force = "cpu" if args.backend == "cpu" else "gpu" if args.backend == "gpu" else None
    backend, choice = make_backend(cfg, "live", force)
    print(f"backend: {choice.kind}/{choice.model}")
    print(f"reason:  {choice.reason}")
    print(f"daemon info: {backend.backend_info()}")

    if args.wav_out is not None:
        write_wav(args.wav_out, audio, cfg.capture.rate)
        print(f"wav: {args.wav_out}")

    rate = cfg.capture.rate
    block = int(args.block * rate)
    total_audio = 0.0
    total_decode = 0.0
    try:
        for index, start in enumerate(range(0, take, block)):
            piece = audio[start : start + block]
            started = time.monotonic()
            segments = backend.transcribe(piece, rate)
            elapsed = time.monotonic() - started
            total_audio += piece.size / rate
            total_decode += elapsed
            texts = " | ".join(seg.text.strip() for seg in segments[:2]) or "(no segments)"
            print(
                f"block {index}: {piece.size / rate:5.1f} s audio -> {elapsed:6.2f} s decode "
                f"({piece.size / rate / max(elapsed, 1e-9):4.1f}x realtime)  {texts[:90]}"
            )
    except Exception as exc:
        print(f"live block failed: {exc}")
        return 1
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    speed = total_audio / max(total_decode, 1e-9)
    print(
        f"total: {total_audio:.1f} s audio in {total_decode:.1f} s decode -> {speed:.2f}x realtime "
        f"{'KEEPS UP for live capture' if speed >= 1.0 else 'TOO SLOW for live capture'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
