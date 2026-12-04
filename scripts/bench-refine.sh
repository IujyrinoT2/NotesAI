#!/usr/bin/env bash
# Compare NotesAI's refined passes: ROCm whisper.cpp (GPU) against pywhispercpp (CPU).
#
#   ./scripts/bench-refine.sh probe1                      # both passes, timed
#   ./scripts/bench-refine.sh probe1 --gpu-only
#   ./scripts/bench-refine.sh probe1 --cpu-only
#   ./scripts/bench-refine.sh probe1 --ignore-memory      # skip the 8 GB RAM guard
#   ./scripts/bench-refine.sh probe1 --compare            # only re-read saved passes
#   ./scripts/bench-refine.sh probe1 --save gpu2         # archive the notes on disk as a pass
#   ./scripts/bench-refine.sh probe1 --restore gpu2        # put a saved pass back as the note
#
# What it does: resolves the session, reports the VRAM the guard needs, keeps a copy
# of the current notes as "baseline", runs each pass under /usr/bin/time (wall seconds
# and peak RSS), saves each pass, then compares turn counts, languages, flags,
# confidence, and the transcript words.
#
# What it never does: it does not stop or signal whatever is holding the GPU. It only
# measures free VRAM, and a --gpu pass fails loudly when the card is not free enough.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
NOTEAI="${NOTEAI:-$ROOT/.venv/bin/notesai}"
command -v "$NOTEAI" >/dev/null 2>&1 || { echo "notesai not found ($NOTEAI)" >&2; exit 1; }
[ -x "$PY" ] || { echo "no venv python at $PY" >&2; exit 1; }

SESSION="probe1"
RUN_GPU=1
RUN_CPU=1
COMPARE_ONLY=0
RESTORE=""
SAVE=""
EXTRA=()

for arg in "$@"; do
  case "$arg" in
    --gpu-only) RUN_CPU=0 ;;
    --cpu-only) RUN_GPU=0 ;;
    --compare) COMPARE_ONLY=1 ;;
    --ignore-memory) EXTRA+=("--ignore-memory") ;;
    --restore) RESTORE="__next__" ;;
    --save) SAVE="__next__" ;;
    -h | --help)
      sed -n '2,18p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    --*) echo "unknown option: $arg" >&2; exit 2 ;;
    *)
      if [ "$RESTORE" = "__next__" ]; then
        RESTORE="$arg"
      elif [ "$SAVE" = "__next__" ]; then
        SAVE="$arg"
      else
        SESSION="$arg"
      fi
      ;;
  esac
done

# resolve_session prints what it matched, so keep only the id it printed last.
RESOLVED="$("$PY" - "$SESSION" <<'PY' | tail -1
import sys

from notesai.cli import resolve_session
from notesai.config import load_config

resolved = resolve_session(load_config(), sys.argv[1])
print(resolved[0].session_id if resolved else "")
PY
)"
if [ -z "$RESOLVED" ]; then
  echo "no session matches '$SESSION'" >&2
  exit 1
fi

TAGDIR="$ROOT/Notes/.probe/bench/$RESOLVED"
mkdir -p "$TAGDIR"

if [ -n "$RESTORE" ]; then
  if [ ! -f "$TAGDIR/$RESTORE.jsonl" ]; then
    echo "no saved '$RESTORE' pass for $RESOLVED in $TAGDIR" >&2
    exit 1
  fi
  cp "$TAGDIR/$RESTORE.jsonl" "$ROOT/Notes/$RESOLVED.jsonl"
  [ -f "$TAGDIR/$RESTORE.md" ] && cp "$TAGDIR/$RESTORE.md" "$ROOT/Notes/$RESOLVED.md"
  echo "restored $RESTORE pass as Notes/$RESOLVED.md and .jsonl"
  exit 0
fi

compare() {
  "$PY" - "$TAGDIR" <<'PY'
import json
import re
import statistics
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

tag_dir = Path(sys.argv[1])
# Any pass saved in the directory is compared, whatever it was called: a refine that
# was run straight from the CLI gets archived with --save and still shows up here.
tags = sorted(
    path.stem for path in tag_dir.glob("*.jsonl")
)
tags.sort(key=lambda name: (name != "baseline", name))

PREFIX = re.compile(r"^\[[^\]]+\]\s+\*\*[^*]+\*\*\s+\([0-9.]+\):\s*")


def read_turns(name: str) -> list[dict[str, object]]:
    path = tag_dir / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def transcript_words(name: str) -> list[str]:
    """Words of the transcript body only: no front matter, no review queue, no
    [timestamp] **speaker** (confidence): prefixes, because those differ between
    passes for reasons that have nothing to do with what was heard."""
    path = tag_dir / f"{name}.md"
    if not path.exists():
        return []
    words: list[str] = []
    in_transcript = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("## "):
            in_transcript = line == "## Transcript"
            continue
        if not in_transcript or not line:
            continue
        words.extend(PREFIX.sub("", line).lower().split())
    return words


def describe(name: str, reference: list[str]) -> None:
    turns = read_turns(name)
    if not turns:
        print(f"{name:>9}  (no saved pass)")
        return
    speech = sum(float(t.get("t1", 0.0)) - float(t.get("t0", 0.0)) for t in turns)
    channels = Counter(str(t.get("ch")) for t in turns)
    languages = Counter(str(t.get("lang")) for t in turns)
    flags = Counter(flag for t in turns for flag in t.get("flags", []))
    speakers = Counter(str(t.get("spk")) for t in turns)
    confidences = [float(t.get("conf", 0.0)) for t in turns if t.get("conf") is not None]
    mic_sim = [
        float(t.get("sim", 0.0)) for t in turns if t.get("ch") == "mic" and t.get("sim") is not None
    ]
    words = transcript_words(name)
    similarity = SequenceMatcher(None, reference, words).ratio() if reference and words else 1.0
    print(
        f"{name:>9}  {len(turns)} turns ({dict(channels)}), {speech:.0f} s transcribed, "
        f"{len(speakers)} speakers, conf {statistics.fmean(confidences) if confidences else 0.0:.3f}"
    )
    print(f"{'':>9}  lang {dict(languages.most_common(4))}")
    print(f"{'':>9}  flags {dict(flags.most_common(6))}")
    if mic_sim:
        print(f"{'':>9}  mic voiceprint sim median {statistics.median(mic_sim):.3f}")
    else:
        print(f"{'':>9}  no mic turns")
    print(f"{'':>9}  {len(words)} transcript words, {similarity:.3f} similar to baseline")


for name in tags:
    log = tag_dir / f"{name}.log"
    if not log.exists():
        continue
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith(("refined pass: ", "reason:", "refined pass failed")):
            print(f"{name:>9}  {line}")

reference = transcript_words("baseline")
for name in tags:
    describe(name, reference)

for name in tags:
    metrics = tag_dir / f"{name}.metrics"
    if metrics.exists():
        mode, wall, peak = metrics.read_text(encoding="utf-8").split()
        print(f"{name:>9}  wall {wall} s, peak RSS {int(peak) / 1e6:.2f} GB")
PY
}

echo "session   $RESOLVED"
PASSES="$(ls "$TAGDIR"/*.jsonl 2>/dev/null | xargs -r -n1 basename | sed 's/\.jsonl$//' | paste -sd' ' -)"
echo "artifacts $TAGDIR  passes: $PASSES"

if [ -n "$SAVE" ]; then
  if [ ! -f "$ROOT/Notes/$RESOLVED.jsonl" ]; then
    echo "no notes on disk for $RESOLVED to archive as a pass" >&2
    exit 1
  fi
  cp "$ROOT/Notes/$RESOLVED.jsonl" "$TAGDIR/$SAVE.jsonl"
  [ -f "$ROOT/Notes/$RESOLVED.md" ] && cp "$ROOT/Notes/$RESOLVED.md" "$TAGDIR/$SAVE.md"
  echo "saved     the notes on disk as $SAVE.*"
  echo
  compare
  exit 0
fi

if [ "$COMPARE_ONLY" -eq 0 ]; then
  "$PY" - <<'PY'
from notesai.asr import find_gpu_command, free_vram_bytes, gpu_refusal_reason
from notesai.config import load_config
from notesai.sysinfo import available_ram_gb

cfg = load_config()
executable = find_gpu_command(cfg.asr.gpu_command)
available = free_vram_bytes()
reason = gpu_refusal_reason(cfg, executable, available)
ram = available_ram_gb()
print(f"cpu model {cfg.asr.final_model}")
print(f"gpu model {cfg.asr.gpu_final_model}")
print(f"gpu cli   {executable or 'none in PATH'}")
if available is None:
    print(f"vram      {reason}")
else:
    print(f"vram      {available / 1e9:.1f} GB free, guard needs {cfg.asr.gpu_min_free_vram_gb:.1f} GB free")
    if available < cfg.asr.gpu_min_free_vram_gb * 1e9:
        print("vram      GPU pass will refuse: stop the GPU workload first")
print(f"ram       {ram:.1f} GB free" if ram is not None else "ram       unknown")







PY

  if [ -f "$ROOT/Notes/$RESOLVED.jsonl" ]; then
    cp "$ROOT/Notes/$RESOLVED.jsonl" "$TAGDIR/baseline.jsonl"
    [ -f "$ROOT/Notes/$RESOLVED.md" ] && cp "$ROOT/Notes/$RESOLVED.md" "$TAGDIR/baseline.md"
    echo "baseline  kept current notes as baseline.*"
  fi
fi

FAILED=0
run_pass() {
  local mode="$1"
  local log="$TAGDIR/$mode.log" timef="$TAGDIR/$mode.time"
  local started=$SECONDS status wall peak
  echo
  echo "=== $mode pass: notesai refine --session $RESOLVED --$mode ==="
  /usr/bin/time -v -o "$timef" "$NOTEAI" refine --session "$RESOLVED" "--$mode" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 |
    tee "$log"
  status=${PIPESTATUS[0]}
  wall=$((SECONDS - started))
  peak="$(grep -oE 'Maximum resident set size \(kbytes\): [0-9]+' "$timef" | grep -oE '[0-9]+$')"
  echo "--- $mode pass: exit $status, wall ${wall}s, peak RSS ${peak:-?} kB"
  if [ "$status" -ne 0 ]; then
    FAILED=1
    return 0
  fi
  cp "$ROOT/Notes/$RESOLVED.jsonl" "$TAGDIR/$mode.jsonl"
  [ -f "$ROOT/Notes/$RESOLVED.md" ] && cp "$ROOT/Notes/$RESOLVED.md" "$TAGDIR/$mode.md"
  printf '%s %s %s\n' "$mode" "$wall" "${peak:-0}" >"$TAGDIR/$mode.metrics"
  return 0
}

if [ "$COMPARE_ONLY" -eq 0 ]; then
  [ "$RUN_GPU" -eq 1 ] && run_pass gpu
  [ "$RUN_CPU" -eq 1 ] && run_pass cpu
fi

echo
compare

if [ "$FAILED" -eq 1 ]; then
  echo
  echo "one or more passes failed; logs are in $TAGDIR"
  exit 1
fi
echo
echo "notes on disk are from the last pass that ran. put another back with:"
echo "  ./scripts/bench-refine.sh $SESSION --restore baseline"
