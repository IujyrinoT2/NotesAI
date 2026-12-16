"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from . import __version__
from .asr import (
    BYTES_PER_GB,
    GPU_COMMANDS,
    find_gpu_command,
    find_whisper_server,
    free_vram_bytes,
)
from .audio import CaptureError, Targets, discover_targets, read_clip
from .config import Config, config_path, load_config
from .diar import DiarizerError, embed_clip
from .output import (
    Turn,
    read_jsonl,
    relabel_markdown,
    render_draft_header,
    render_live_turn,
    render_review_section,
    write_jsonl,
)
from .pipeline import LiveRunner, PipelineError, finalize, mic_voiceprint
from .session import (
    STATUS_ACTIVE,
    STATUS_STOPPED,
    Journal,
    SessionPaths,
    find_active_session,
    list_sessions,
    new_session_id,
    now_iso,
)
from .speakers import VoiceprintStore
from .sysinfo import (
    available_ram_gb,
    find_capture_pids,
    find_daemon_pids,
    process_is_alive,
    process_rss_mb_of,
    terminate_pids,
)


class StopFlag:
    def __init__(self) -> None:
        self.requested = False
        self.reason = ""

    def request(self, signum: int = 0, *_: object) -> None:
        self.requested = True
        if not self.reason:
            self.reason = signal.Signals(signum).name if signum else "stop requested"

    def mark(self, marker: Path) -> None:
        """Consume the stop file so `notesai stop` knows it was acknowledged."""
        marker.unlink(missing_ok=True)
        self.requested = True
        if not self.reason:
            self.reason = "stop file"

    @property
    def explicit(self) -> bool:
        """True when the user asked for this stop, as opposed to a signal."""
        return self.reason == "stop file"

    def __call__(self) -> bool:
        return self.requested


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="notesai", description="Local meeting notes capture")
    parser.add_argument("--config", type=Path, default=None, help="path to config.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="start capturing a meeting")
    start.add_argument("--title", default="meeting", help="meeting title")
    start.add_argument("--lang", default=None, help="force a language, e.g. en or ro")
    start.add_argument("--mic", default=None, help="override the PulseAudio source")
    start.add_argument("--sink", default=None, help="override the PulseAudio sink to monitor")
    start.add_argument(
        "--ignore-memory",
        action="store_true",
        help="start even when the machine looks short on free RAM",
    )
    start.add_argument(
        "--no-live",
        action="store_true",
        help="keep only the periodic progress line, instead of printing each live turn",
    )
    start_backend = start.add_mutually_exclusive_group()
    start_backend.add_argument(
        "--gpu",
        action="store_true",
        help="require the GPU for this session's refined pass, failing if it is not free",
    )
    start_backend.add_argument(
        "--cpu", action="store_true", help="keep this session's refined pass off the GPU"
    )
    sub.add_parser("status", help="show capture status")
    sub.add_parser("stop", help="stop capture and keep the draft transcript")
    refine = sub.add_parser("refine", help="run the refined pass on a saved session")
    refine.add_argument("--session", default=None, help="session id (default: latest)")
    backend_flag = refine.add_mutually_exclusive_group()
    backend_flag.add_argument(
        "--gpu",
        action="store_true",
        help="force the ROCm whisper.cpp path, failing if the card is not free enough",
    )
    backend_flag.add_argument(
        "--cpu", action="store_true", help="force the CPU path and leave the GPU free"
    )
    refine.add_argument(
        "--ignore-memory",
        action="store_true",
        help="run the pass even when the machine looks short on free RAM",
    )
    sub.add_parser("cancel", help="stop capture and discard the session")

    resume = sub.add_parser("resume", help="resume the interrupted session")
    resume.add_argument("--session", default=None, help="session id (default: active session)")
    resume.add_argument(
        "--no-live",
        action="store_true",
        help="keep only the periodic progress line, instead of printing each live turn",
    )
    resume_backend = resume.add_mutually_exclusive_group()
    resume_backend.add_argument(
        "--gpu",
        action="store_true",
        help="require the GPU for this session's refined pass, failing if it is not free",
    )
    resume_backend.add_argument(
        "--cpu", action="store_true", help="keep this session's refined pass off the GPU"
    )

    review = sub.add_parser("review", help="show unknown clusters and flagged turns")
    review.add_argument("--session", default=None, help="session id (default: latest)")

    enroll = sub.add_parser("enroll", help="name an unknown cluster or drop it")
    enroll.add_argument("cluster", help="cluster id shown by review, e.g. unknown-2")
    enroll.add_argument("name", nargs="?", default=None, help="real name for the cluster")
    enroll.add_argument(
        "--drop", action="store_true", help="discard this cluster, or an enrolled voiceprint"
    )
    enroll.add_argument(
        "--clip", default=None, help="enroll from a wav/pcm clip instead of a cluster"
    )
    enroll.add_argument(
        "--replace", action="store_true", help="discard the existing voiceprint for this name"
    )
    enroll.add_argument(
        "--mic-cluster",
        default=None,
        help="enroll from the dominant mic voice of a session's transcript",
    )

    rename = sub.add_parser("rename", help="rename an enrolled speaker")
    rename.add_argument("old")
    rename.add_argument("new")

    sub.add_parser("speakers", help="list enrolled voiceprints")

    purge = sub.add_parser("purge", help="delete captured audio for a finalized session")
    purge.add_argument("--session", default=None, help="session id (default: latest)")
    purge.add_argument("--yes", action="store_true", help="do not ask for confirmation")

    sub.add_parser("doctor", help="check capture targets, models and disk space")
    sub.add_parser("version", help="print version")
    return parser


def load(cfg_path: Path | None) -> Config:
    return load_config(cfg_path)


def open_store(cfg: Config) -> VoiceprintStore:
    return VoiceprintStore(cfg.voiceprint_db, cfg.speakers.merge_floor)


def _session_slug(session_id: str) -> str:
    """The title part of a session id: `2026-11-04_0249_probe1` -> `probe1`."""
    parts = session_id.split("_", 2)
    return parts[2] if len(parts) == 3 else session_id


def resolve_session(cfg: Config, session_id: str | None) -> tuple[SessionPaths, Journal] | None:
    if session_id is None:
        journals = list_sessions(cfg.paths.notes)
        if not journals:
            print("no sessions yet")
            return None
        return SessionPaths(cfg.paths.notes, journals[0].session_id), journals[0]
    exact = cfg.state_dir / f"{session_id}.json"
    if exact.exists():
        journal = Journal.load(exact)
        return SessionPaths(cfg.paths.notes, journal.session_id), journal
    # A short form is the title part of the id, so `probe1` finds
    # `2026-11-04_0249_probe1`. Substring matching only counts when it is
    # unambiguous: `probe1` is also a substring of `probe10`.
    journals = [Journal.load(path) for path in sorted(cfg.state_dir.glob("*.json"))]
    matched = [journal for journal in journals if _session_slug(journal.session_id) == session_id]
    if not matched:
        matched = [journal for journal in journals if session_id in journal.session_id]
    if len(matched) == 1:
        journal = matched[0]
        print(f"session {session_id!r} resolved to {journal.session_id}")
        return SessionPaths(cfg.paths.notes, journal.session_id), journal
    if len(matched) > 1:
        print(f"{session_id!r} matches several sessions:")
        for journal in matched:
            print(f"  {journal.session_id}")
        return None
    print(f"no session {session_id!r} in {cfg.state_dir}")
    return None


LIVE_HEARTBEAT_S = 15.0


class LiveTurnView:
    """Prints each live turn the moment it is written to the draft transcript."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.printed = 0
        self.last_at = time.monotonic()

    def __call__(self, turn: Turn, index: int) -> None:
        if not self.enabled:
            return
        self.printed += 1
        self.last_at = time.monotonic()
        print(render_live_turn(turn, index), flush=True)


def _heartbeat_line(view: LiveTurnView, turns: int, elapsed: float, quiet: float) -> str | None:
    """The progress line, or None when a turn line already proved capture is alive."""
    if view.enabled and time.monotonic() - view.last_at < LIVE_HEARTBEAT_S:
        return None
    if not view.enabled:
        return f"... {turns} turns, {elapsed:.0f} s captured"
    return f"... {turns} turns, {elapsed:.0f} s captured, {quiet:.0f} s with no new speech"


def _capture_until_stop(
    paths: SessionPaths,
    journal: Journal,
    runner: LiveRunner,
    view: LiveTurnView,
) -> StopFlag:
    """Run the live pass until `notesai stop`, Ctrl+C or a capture failure ends it."""
    flag = StopFlag()
    signal.signal(signal.SIGINT, flag.request)
    signal.signal(signal.SIGTERM, flag.request)
    started = time.monotonic()
    view.last_at = started
    last_report = started
    announced = False

    def stop_when_done() -> bool:
        nonlocal last_report, announced
        if flag.requested:
            if not announced:
                announced = True
                print(f"stopping ({flag.reason}); finishing the block in progress", flush=True)
            return True
        marker = paths.journal.with_suffix(".stop")
        if marker.exists():
            flag.mark(marker)
            print("stop requested; finishing the block in progress", flush=True)
            return True
        now = time.monotonic()
        if now - last_report >= LIVE_HEARTBEAT_S:
            last_report = now
            line = _heartbeat_line(view, journal.turns, now - started, now - view.last_at)
            if line is not None:
                print(line, flush=True)
        return False

    runner.run(stop_when_done)
    return flag


def cmd_start(cfg: Config, args: argparse.Namespace, backend_intent: str = "") -> int:
    active = find_active_session(cfg.paths.notes)
    if active is not None:
        print(f"a session is already active: {active.session_id}")
        if process_is_alive(active.pid):
            print(f"capture process {active.pid} is running; run `notesai stop`")
        else:
            print("no capture process is running for it:")
            print("`notesai stop` finalizes what was captured, `notesai cancel` drops it,")
            print("`notesai resume` keeps capturing into the same session")
        return 1

    if args.lang is not None:
        cfg = _with_language(cfg, args.lang)
    try:
        targets = discover_targets(args.sink or cfg.capture.sink, args.mic or cfg.capture.source)
    except CaptureError as exc:
        print(f"capture setup failed: {exc}")
        return 1
    free_ram = available_ram_gb()
    if free_ram is not None and free_ram < cfg.asr.min_free_ram_gb and not args.ignore_memory:
        print(
            f"only {free_ram:.1f} GB RAM available; "
            f"need {cfg.asr.min_free_ram_gb:.1f} GB for live transcription"
        )
        print("close something down, or pass --ignore-memory to start anyway")
        return 1

    when = datetime.now()
    session_id = new_session_id(args.title, when)
    paths = SessionPaths(cfg.paths.notes, session_id)
    paths.ensure()
    journal = Journal(
        session_id=session_id,
        title=args.title,
        created_at=now_iso(),
        status=STATUS_ACTIVE,
        sink=targets.monitor,
        source=targets.source,
        live_model=cfg.asr.live_model,
        final_model=cfg.asr.final_model,
        language=cfg.asr.language,
        turns=0,
        chunks=[],
        backend_intent=backend_intent,
        log=[],
    )
    journal.add_log("session started")
    journal.pid = os.getpid()
    journal.save(paths.journal)
    _seed_draft(cfg, paths, journal)

    store = open_store(cfg)
    view = LiveTurnView(not args.no_live)
    try:
        runner = LiveRunner(cfg, paths, journal, targets, store, on_turn=view)
    except Exception as exc:
        print(f"live pipeline failed to start: {exc}")
        journal.status = STATUS_STOPPED
        journal.add_log(f"startup failed: {exc}")
        journal.save(paths.journal)
        return 1

    print(f"session: {session_id}")
    print(f"capture: {targets.describe()}")
    print(f"live backend: {runner.choice.kind}/{runner.choice.model} ({runner.choice.reason})")
    journal.live_model = runner.choice.model
    if view.enabled:
        print("live turns below; stop with: notesai stop or Ctrl+C")
    else:
        print("stop with: notesai stop")

    _capture_until_stop(paths, journal, runner, view)
    runner.close()
    journal.pid = None
    journal.save(paths.journal)
    store.close()
    print(
        f"captured {journal.turns} turns; run `notesai stop` to refine, "
        f"or `notesai resume` if this was interrupted"
    )
    return 0


def _seed_draft(cfg: Config, paths: SessionPaths, journal: Journal) -> None:
    meta: dict[str, object] = {
        "title": journal.title,
        "session": journal.session_id,
        "date": journal.created_at[:10],
        "status": "draft",
        "asr": cfg.asr.live_model,
        "captured_by": f"notesai {__version__}",
    }
    paths.draft_md.write_text(render_draft_header(meta), encoding="utf-8")
    if not paths.draft_jsonl.exists():
        paths.draft_jsonl.write_text("", encoding="utf-8")


def cmd_status(cfg: Config) -> int:
    active = find_active_session(cfg.paths.notes)
    if active is None:
        print("no active session")
        for journal in list_sessions(cfg.paths.notes)[:5]:
            print(f"  {journal.session_id}  {journal.status}  {journal.turns} turns")
        return 0
    print(f"active: {active.session_id} ({active.title})")
    live_pid: int | None = None
    if active.pid is not None and process_is_alive(active.pid):
        live_pid = active.pid
    if live_pid is not None:
        print(f"  capture pid {live_pid}: running, rss {process_rss_mb_of(live_pid):.1f} MB")
    else:
        print("  capture process: not running")
    print(f"  started {active.created_at}")
    print(f"  capture {active.sink} + {active.source}")
    captured = sum(chunk.seconds for chunk in active.chunks)
    print(f"  chunks {len(active.chunks)}  captured {captured:.0f} s  turns {active.turns}")
    paths = SessionPaths(cfg.paths.notes, active.session_id)
    counts: dict[str, int] = {}
    for turn in read_jsonl(paths.draft_jsonl):
        counts[turn.channel] = counts.get(turn.channel, 0) + 1
    breakdown = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    print(f"  draft turns by channel: {breakdown or 'none yet'}")
    for chunk in active.chunks[-3:]:
        state = "open" if not chunk.ended_at else f"closed ({chunk.seconds:.0f} s)"
        print(f"    chunk {chunk.index}: {chunk.started_at} {state}")
    for entry in active.log[-4:]:
        print(f"  log: {entry}")
    free_ram = available_ram_gb()
    if free_ram is not None:
        print(f"  ram available now: {free_ram:.1f} GB")
    intent = active.backend_intent or "auto (GPU when the card is free)"
    print(f"  backend intent: {intent}  live backend: {active.live_model}")
    if active.daemon_pid is not None:
        if process_is_alive(active.daemon_pid, marker="whisper-server"):
            print(
                f"  live daemon pid {active.daemon_pid}: running, "
                f"rss {process_rss_mb_of(active.daemon_pid):.1f} MB"
            )
        else:
            print(f"  live daemon pid {active.daemon_pid}: not running")
    marker = cfg.state_dir / f"{active.session_id}.stop"
    print(f"  stop marker: {'present' if marker.exists() else 'absent'} ({marker})")
    return 0


STOP_WAIT_S = 120.0


def cmd_stop(cfg: Config, cancelled: bool = False) -> int:
    active = find_active_session(cfg.paths.notes)
    if active is None:
        print("no active session to stop")
        return 1
    paths = SessionPaths(cfg.paths.notes, active.session_id)
    orphans = find_capture_pids(str(paths.audio_dir))
    if orphans:
        listed = ", ".join(str(pid) for pid in orphans)
        print(f"  orphaned capture pids: {listed} (run `notesai stop`)")
    marker = paths.journal.with_suffix(".stop")
    if process_is_alive(active.pid):
        marker.write_text("stop\n", encoding="utf-8")
        print(f"requested stop for {active.session_id} (capture pid {active.pid})")
        waited = 0.0
        while marker.exists() and waited < STOP_WAIT_S:
            time.sleep(1.0)
            waited += 1.0
        if marker.exists():
            marker.unlink()
            print(f"capture pid {active.pid} did not acknowledge within {STOP_WAIT_S:.0f} s")
            print("journal left as-is; that process still owns the session")
            return 1
    else:
        if marker.exists():
            marker.unlink()
        orphans = find_capture_pids(str(paths.audio_dir))
        if orphans:
            killed = terminate_pids(orphans)
            listed = ", ".join(str(pid) for pid in orphans)
            print(f"stopped {killed} orphaned capture process(es): {listed}")
        print(f"finalizing {active.session_id}: no capture process is running")

    active = Journal.load(paths.journal)
    active.status = STATUS_STOPPED
    active.add_log("capture stopped")
    active.save(paths.journal)
    print(f"stopped {active.session_id}: draft kept at {paths.draft_md}")
    print(f"data:  {paths.draft_jsonl}")
    if cancelled:
        print("refined pass skipped")
    else:
        print(f"run `notesai refine --session {active.session_id}` when the machine is free")
    return 0


def cmd_refine(
    cfg: Config,
    session_id: str | None,
    ignore_memory: bool = False,
    backend_force: str | None = None,
) -> int:
    """Run the expensive pass on a saved session, whenever the machine is free."""
    # This pass is background work, so it runs at a lower scheduling priority
    # than the desktop and whatever else is using the machine.
    os.nice(10)
    resolved = resolve_session(cfg, session_id)
    if resolved is None:
        return 1
    paths, journal = resolved
    # No explicit --gpu/--cpu: the session's own intent from `notesai start` decides.
    effective_force = backend_force or (journal.backend_intent or None)
    if process_is_alive(journal.pid):
        print(f"{journal.session_id} is still capturing (pid {journal.pid}); run `notesai stop`")
        return 1
    orphans = find_capture_pids(str(paths.audio_dir))
    if orphans:
        killed = terminate_pids(orphans)
        listed = ", ".join(str(pid) for pid in orphans)
        print(f"stopped {killed} orphaned capture process(es): {listed}")
    free_ram = available_ram_gb()
    if free_ram is not None and free_ram < cfg.asr.min_free_ram_gb and not ignore_memory:
        print(
            f"only {free_ram:.1f} GB RAM available; "
            f"need {cfg.asr.min_free_ram_gb:.1f} GB for the refined pass"
        )
        print("wait for the machine to free up, or pass --ignore-memory to run anyway")
        return 1
    store = open_store(cfg)
    try:
        report = finalize(cfg, paths, journal, store, effective_force)
    except Exception as exc:
        print(f"refined pass failed: {exc}")
        store.close()
        return 1
    refusals = store.enrollment_refusals
    store.close()
    print(
        f"refined pass: {report.backend}/{report.model} on {report.speech_seconds:.0f} s of speech "
        f"in {report.seconds:.0f} s captured -> {len(report.turns)} turns, "
        f"{report.diar_segments} diar segments, {report.echo_dropped} echo turns dropped"
    )
    if refusals:
        print(f"enrollment refusals: {refusals} samples did not match the voiceprint on file")
    print(f"reason: {report.reason}")
    print(f"notes: {paths.final_md}")
    print(f"data:  {paths.final_jsonl}")
    _notify(f"NotesAI finished: {paths.final_md.name}")
    return 0


def cmd_resume(
    cfg: Config, session_id: str | None, no_live: bool = False, backend_intent: str = ""
) -> int:
    resolved = resolve_session(cfg, session_id)
    if resolved is None:
        return 1
    paths, journal = resolved
    if journal.status == "finalized":
        print(f"{journal.session_id} is already finalized")
        return 1
    try:
        targets = discover_targets(cfg.capture.sink, cfg.capture.source)
    except CaptureError as exc:
        print(f"capture setup failed: {exc}")
        return 1
    journal.status = STATUS_ACTIVE
    journal.sink = targets.monitor
    journal.source = targets.source
    journal.add_log("resumed")
    journal.save(paths.journal)
    print(f"resuming {journal.session_id}: {targets.describe()}")
    orphans = find_capture_pids(str(paths.audio_dir))
    if orphans:
        killed = terminate_pids(orphans)
        print(f"stopped {killed} stale capture process(es) from the interrupted run")
    return _run_live(cfg, paths, journal, targets, no_live, backend_intent)


def _run_live(
    cfg: Config,
    paths: SessionPaths,
    journal: Journal,
    targets: Targets,
    no_live: bool,
    backend_intent: str = "",
) -> int:
    store = open_store(cfg)
    view = LiveTurnView(not no_live)
    try:
        runner = LiveRunner(
            cfg, paths, journal, targets, store, on_turn=view, backend_intent=backend_intent
        )
    except DiarizerError as exc:
        print(f"live pipeline failed to start: {exc}")
        store.close()
        return 1
    flag = _capture_until_stop(paths, journal, runner, view)
    runner.close()
    store.close()
    reason = flag.reason or "stop requested"
    journal.add_log(f"capture ended: {reason}")
    if flag.explicit:
        journal.status = STATUS_STOPPED
    journal.save(paths.journal)
    print(f"captured {journal.turns} turns before stopping ({reason})")
    return 0


def cmd_review(cfg: Config, session_id: str | None) -> int:
    store = open_store(cfg)
    print("enrolled voiceprints:")
    for info in store.named():
        print(f"  {info.name}: {info.samples} samples, {info.seconds:.0f} s")
    print("pending unknown clusters:")
    clusters = store.clusters()
    if not clusters:
        print("  none")
    for cluster in clusters:
        print(
            f"  {cluster.id}: {cluster.samples} samples, {cluster.seconds:.0f} s, "
            f"{cluster.channel}, first seen {cluster.first_seen}"
        )
    resolved = resolve_session(cfg, session_id)
    if resolved is not None:
        paths, journal = resolved
        turns = read_jsonl(paths.final_jsonl) or read_jsonl(paths.draft_jsonl)
        print(f"\n{journal.session_id} ({journal.status}): {len(turns)} turns")
        print(render_review_section(turns))
    store.close()
    return 0


def cmd_enroll(cfg: Config, args: argparse.Namespace) -> int:
    store = open_store(cfg)
    stamp = now_iso()
    if args.drop:
        if store.remove(args.cluster):
            print(f"removed the voiceprint {args.cluster!r}")
        else:
            store.drop_cluster(args.cluster)
            print(f"dropped the cluster {args.cluster}")

        store.close()
        return 0
    if args.mic_cluster:
        status = _enroll_from_mic_cluster(cfg, store, args, stamp)
        store.close()
        return status
    if args.clip:
        status = _enroll_from_clip(cfg, store, args, stamp)
        store.close()
        return status
    if not args.name:
        print("usage: notesai enroll <cluster> <name>  (or --drop, or --clip <file>)")
        store.close()
        return 1
    try:
        info = store.promote_cluster(args.cluster, args.name, stamp)
    except KeyError as exc:
        print(str(exc))
        store.close()
        return 1
    print(
        f"enrolled {info.name} from {args.cluster} ({info.samples} samples, {info.seconds:.0f} s)"
    )
    _relabel_speaker(cfg, args.cluster, args.name)
    store.close()
    return 0


def _enroll_from_mic_cluster(
    cfg: Config, store: VoiceprintStore, args: argparse.Namespace, stamp: str
) -> int:
    """Enroll a voiceprint from the mic voice a session already captured.

    The mic channel is one person's microphone, so the turns it produced usually
    contain one dominant voice. Averaging that group gives a print that actually
    matches the channel, unlike a print grown by merging whatever arrived first.
    """
    name = args.name or args.cluster
    resolved = resolve_session(cfg, args.mic_cluster)
    if resolved is None:
        return 1
    paths, _journal = resolved
    try:
        vector, seconds, agreed, skipped = mic_voiceprint(cfg, paths)
    except (PipelineError, CaptureError, DiarizerError) as exc:
        print(f"could not enroll {name!r}: {exc}")
        return 1
    if args.replace and store.remove(name):
        print(f"cleared the previous voiceprint for {name!r}")
    store.enroll(name, vector, seconds, stamp, force=True)
    print(
        f"enrolled {name!r} from {paths.session_id}: {agreed} mic turns, {seconds:.0f} s "
        f"of speech, {skipped} turns left out as different voices"
    )
    return 0


def _enroll_from_clip(
    cfg: Config, store: VoiceprintStore, args: argparse.Namespace, stamp: str
) -> int:
    """Enroll a voiceprint from a clip recorded on purpose.

    The meeting-derived owner voiceprint is easy to contaminate with remote speech
    leaking through the headset, so `notesai enroll you --clip mic-only.wav` is the
    way to build a trustworthy one.
    """
    name = args.name or args.cluster
    try:
        samples, rate = read_clip(Path(args.clip), cfg.capture.rate)
        vector, seconds = embed_clip(cfg, samples, rate)
    except (CaptureError, DiarizerError) as exc:
        print(f"could not enroll {name!r}: {exc}")
        return 1
    if args.replace and store.remove(name):
        print(f"cleared the previous voiceprint for {name!r}")
    if not store.enroll(name, vector, seconds, stamp, force=args.replace):
        similarity = store.similarity_for(name, vector) or 0.0
        print(
            f"refused to merge {args.clip} into {name!r}: similarity {similarity:.2f} is "
            f"below merge_floor {cfg.speakers.merge_floor:.2f}. Use --replace to start over."
        )
        return 1
    print(f"enrolled {name!r} from {args.clip} ({seconds:.1f} s of audio)")
    return 0


def _relabel_speaker(cfg: Config, old: str, new: str) -> None:
    """Rename a speaker in every transcript that still carries the old label.

    Promoting a cluster is a decision about the past, not only about the next
    meeting: drafts and finalized notes keep showing the old name until this runs.
    """
    for journal in list_sessions(cfg.paths.notes):
        paths = SessionPaths(cfg.paths.notes, journal.session_id)
        for jsonl, markdown in (
            (paths.draft_jsonl, paths.draft_md),
            (paths.final_jsonl, paths.final_md),
        ):
            changed = False
            if jsonl.exists():
                turns = read_jsonl(jsonl)
                if any(turn.speaker == old for turn in turns):
                    for turn in turns:
                        if turn.speaker == old:
                            turn.speaker = new
                    write_jsonl(jsonl, turns)
                    changed = True
            if relabel_markdown(markdown, old, new) or changed:
                print(f"relabeled {old} -> {new} in {markdown.name}")


def cmd_rename(cfg: Config, args: argparse.Namespace) -> int:
    store = open_store(cfg)
    try:
        store.rename(args.old, args.new, now_iso())
    except KeyError as exc:
        print(str(exc))
        store.close()
        return 1
    print(f"renamed {args.old} -> {args.new}")
    _relabel_speaker(cfg, args.old, args.new)
    store.close()
    return 0


def cmd_speakers(cfg: Config) -> int:
    store = open_store(cfg)
    for info in store.named():
        print(f"{info.name}\t{info.samples} samples\t{info.seconds:.0f} s")
    if not store.named():
        print("no enrolled speakers")
    store.close()
    return 0


def cmd_purge(cfg: Config, args: argparse.Namespace) -> int:
    resolved = resolve_session(cfg, args.session)
    if resolved is None:
        return 1
    paths, journal = resolved
    if journal.status != "finalized":
        print(f"{journal.session_id} is {journal.status}; purge is only for finalized sessions")
        print("run `notesai stop` first, or delete the folder by hand")
        return 1
    size = sum(path.stat().st_size for path in paths.audio_dir.glob("*.pcm"))
    if not args.yes:
        try:
            answer = input(f"delete {paths.audio_dir} ({size / 1e9:.2f} GB)? [y/N] ")
        except EOFError:
            # No terminal to answer with: nothing is deleted unless --yes was given.
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print("kept")
            return 0
    shutil.rmtree(paths.audio_dir, ignore_errors=True)
    journal.add_log(f"purged audio ({size / 1e9:.2f} GB)")
    journal.save(paths.journal)
    print(f"deleted {size / 1e9:.2f} GB of audio for {journal.session_id}")
    return 0


def cmd_doctor(cfg: Config) -> int:
    print(f"config: {config_path()}")
    print(f"notes:  {cfg.paths.notes}")
    print(f"models: {cfg.paths.models}")
    try:
        targets = discover_targets(cfg.capture.sink, cfg.capture.source)
        print(f"capture: {targets.describe()}")
    except CaptureError as exc:
        print(f"capture: FAILED - {exc}")
    for name in (cfg.asr.live_model, cfg.asr.final_model, cfg.diar.segmentation_model):
        path = cfg.model(name)
        print(f"model {'ok  ' if path.exists() else 'MISSING'} {path}")
    vad = cfg.model(cfg.diar.vad_model)
    print(f"model {'ok  ' if vad.exists() else 'MISSING'} {vad}")
    free = shutil.disk_usage(cfg.paths.notes).free / 1e9
    print(f"free space on notes volume: {free:.0f} GB")
    free_ram = available_ram_gb()
    need = cfg.asr.min_free_ram_gb
    if free_ram is None:
        print("ram available: unknown (/proc/meminfo unreadable)")
    else:
        flag = "ok  " if free_ram >= need else "LOW "
        print(f"ram {flag} {free_ram:.1f} GB available (needs {need:.1f} GB)")
    resolved_gpu = find_gpu_command(cfg.asr.gpu_command)
    if resolved_gpu is not None:
        print(f"gpu whisper command: {resolved_gpu} present")
    else:
        print("gpu whisper command: none of " + ", ".join(GPU_COMMANDS) + " installed (CPU path)")
    for daemon_pid in find_daemon_pids():
        print(
            f"gpu live daemon pid {daemon_pid}: running, rss {process_rss_mb_of(daemon_pid):.1f} MB"
        )
    server = find_whisper_server(cfg.asr.gpu_command)
    if server is not None:
        print(f"gpu live daemon: {server} present")
    else:
        print("gpu live daemon: whisper-server not installed (live path stays CPU)")
    live_model_path = cfg.model(cfg.asr.gpu_live_model)
    print(f"model {'ok  ' if live_model_path.exists() else 'MISSING'} {live_model_path}")
    vram = free_vram_bytes()
    if vram is None:
        print("gpu vram: free VRAM unknown (rocm-smi missing)")
    else:
        free_gb = vram / BYTES_PER_GB
        live_ok = "ok  " if free_gb >= cfg.asr.gpu_live_min_free_vram_gb else "LOW "
        final_ok = "ok  " if free_gb >= cfg.asr.gpu_min_free_vram_gb else "LOW "
        print(
            f"gpu vram {live_ok}{free_gb:.1f} GB free "
            f"(live model needs {cfg.asr.gpu_live_min_free_vram_gb:.1f} GB)"
        )
        print(
            f"gpu vram {final_ok}{free_gb:.1f} GB free "
            f"(refined model needs {cfg.asr.gpu_min_free_vram_gb:.1f} GB)"
        )
    return 0


def _with_language(cfg: Config, language: str) -> Config:
    return replace(cfg, asr=replace(cfg.asr, language=language))


def _notify(message: str) -> None:
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "NotesAI", message], check=False)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load(args.config)
    cfg.ensure_dirs()
    if args.command == "start":
        return cmd_start(cfg, args, "gpu" if args.gpu else "cpu" if args.cpu else "")
    if args.command == "status":
        return cmd_status(cfg)
    if args.command == "stop":
        return cmd_stop(cfg)
    if args.command == "refine":
        return cmd_refine(
            cfg,
            args.session,
            args.ignore_memory,
            "gpu" if args.gpu else "cpu" if args.cpu else None,
        )
    if args.command == "cancel":
        return cmd_stop(cfg, cancelled=True)
    if args.command == "resume":
        return cmd_resume(
            cfg,
            args.session,
            args.no_live,
            "gpu" if args.gpu else "cpu" if args.cpu else "",
        )
    if args.command == "review":
        return cmd_review(cfg, args.session)
    if args.command == "enroll":
        return cmd_enroll(cfg, args)
    if args.command == "rename":
        return cmd_rename(cfg, args)
    if args.command == "speakers":
        return cmd_speakers(cfg)
    if args.command == "purge":
        return cmd_purge(cfg, args)
    if args.command == "doctor":
        return cmd_doctor(cfg)
    if args.command == "version":
        print(f"notesai {__version__}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
