"""Small system probes used to keep capture inside the machine's limits."""

from __future__ import annotations

import os
import signal
import time
from contextlib import suppress
from pathlib import Path
from typing import TypeGuard


def _rss_from_status(path: Path) -> float:
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def process_rss_mb() -> float:
    """Resident set size of this process in MB, or 0.0 when it cannot be read."""
    return _rss_from_status(Path("/proc/self/status"))


def process_rss_mb_of(pid: int) -> float:
    """Resident set size of another pid in MB, or 0.0 when it cannot be read."""
    return _rss_from_status(Path(f"/proc/{pid}/status"))


def available_ram_gb() -> float | None:
    """MemAvailable in GB, or None when /proc/meminfo cannot be read."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def process_is_alive(pid: int | None, marker: str = "notesai") -> TypeGuard[int]:
    """True when pid is a live process whose command line mentions notesai."""
    if pid is None or pid <= 0:
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return False
    return marker in cmdline.replace("\0", " ")


def find_capture_pids(marker: str) -> list[int]:
    """Pids of ffmpeg capture processes whose command line mentions marker."""
    found: list[int] = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        text = cmdline.replace("\0", " ")
        if marker in text and "ffmpeg" in text:
            found.append(int(entry.name))
    return found


def find_daemon_pids(binary: str = "whisper-server") -> list[int]:
    """Pids of live whisper-server daemons, so `notesai status` can name them."""
    found: list[int] = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        if binary in cmdline.replace("\0", " "):
            found.append(int(entry.name))
    return found


def terminate_pids(pids: list[int], grace_s: float = 3.0) -> int:
    """SIGTERM each pid, then SIGKILL whatever ignores it. Returns how many were handled."""
    signalled: list[int] = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            signalled.append(pid)
        except OSError:
            continue
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if not [pid for pid in signalled if (Path(f"/proc/{pid}") / "cmdline").exists()]:
            return len(signalled)
        time.sleep(0.2)
    for pid in signalled:
        with suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    return len(signalled)
