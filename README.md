# NotesAI

Made from meetings for meetings.

Local meeting notes: capture what a meeting actually said, on this machine, and write a
timestamped transcript plus a JSONL sidecar that an LLM can summarize afterwards. No
cloud transcription, no network calls during capture or refinement.

Two channels are captured at once: the **monitor** of your output device (everyone else
on the call) and your **microphone** (you). Live capture writes a rough transcript
continuously; the expensive re-transcription and speaker attribution run later as a
separate pass, so `notesai stop` returns in seconds.

## Environment this is tuned for

- Fedora 45, Wayland, PipeWire 1.6.11 / WirePlumber 0.5.19
- AMD RX 7900 XTX (`gfx1100`) with ROCm 7.2.1 — the GPU path is whisper.cpp built with HIP
- Python 3.15 in `.venv`, models on `/mnt/hashdedeul/notesai/models`
- Logitech G733 headset: its monitor sink carries the meeting, its mic carries you

## Install

```sh
make install                                  # dev deps + editable install into .venv
ln -s "$PWD/.venv/bin/notesai" ~/.local/bin/notesai
notesai doctor                                # capture targets, models, disk space
```

`notesai doctor` names the PipeWire sink/source it will record, which models it found,
and refuses to guess. Empty `capture.sink` / `capture.source` in `config.toml` follow the
 PipeWire defaults; `notesai start --sink ... --mic ...` overrides them for one session.

## A meeting, start to finish

```sh
notesai start --title standup        # streams live turns until you stop it
notesai status                       # blocks captured, live turns, RSS
notesai stop                         # saves the draft, returns immediately
notesai refine --session standup     # GPU by default; --cpu keeps the card free
notesai review --session standup     # unknown clusters and flagged turns
notesai enroll unknown-2 Cris        # name a cluster from its own audio
notesai rename unknown-6 Marta
notesai speakers
notesai purge --session standup --yes   # delete raw audio, keep the notes
```

Session ids are `YYYY-MM-DD_HHMM_<title>`. Every command that takes `--session` accepts a
short slug (`--session standup`); an ambiguous slug prints the candidates instead of
picking one. Capture interrupted by a crash or a killed process is picked up with
`notesai resume`; `notesai cancel` throws the session away.

Artifacts, all under `Notes/`:

| File | What it is |
| --- | --- |
| `<session>.md` | front matter, measured statistics, verbatim transcript, review queue |
| `<session>.jsonl` | one JSON turn per line: `t0 t1 ch spk conf lang sim wall flags text` |
| `<session>.draft.md/.jsonl` | live rough transcript, kept until the refined pass lands |
| `audio/<session>/` | raw captured audio per channel, until `notesai purge` |
| `.state/<session>.json` | journal: capture timeline, backend decisions, dropped turns |
| `voiceprints/voiceprints.sqlite3` | enrolled speakers and their cluster pool |

## Live output

`notesai start` and `notesai resume` print every live turn as soon as it is written to the draft:

```
turn 13  14:22:03  monitor unknown-2 (0.61)  "Yeah so the deploy went out around four"
turn 14  14:22:09  you (0.88)  "I saw it, tests are green"
turn 15  14:22:19  monitor unknown-2 (0.34) [low-confidence,lang-uncertain]  "..."
```

- The index is the journal's turn count, so it matches `notesai status` and continues across `notesai resume`.
- The mic channel is not named on the line: `[channels.mic] owner` already says whose microphone it is.
- Monitor turns dropped as echo are never printed; they stay in the journal log instead.
- During dead air the progress line says so — `... 14 turns, 412 s captured, 15 s with no new
  speech` — while a stream of turns is its own proof that capture is alive.
- `Ctrl+C` ends capture the same way `notesai stop` does, and `--no-live` prints only the
  progress line.
- The console never changes what is written to `<session>.draft.md` / `.jsonl`.

## Backends, and what they cost

| Stage | Model | Measured on this machine |
| --- | --- | --- |
| live, GPU default | `ggml-large-v3-turbo-q5_0.bin` via persistent `whisper-server` (HIP) | model resident; each block costs decode only |
| live, CPU fallback | `ggml-large-v3-turbo.bin` | 2.54x realtime, ~2.5 GB RSS |
| refined, CPU | `ggml-large-v3-q5_0.bin` | 0.87x realtime |
| refined, GPU | `ggml-large-v3.bin` (fp16) via whisper.cpp HIP | 4 min 29 s wall, 1.46 GB peak RSS for a 24 min meeting |

The refined pass only transcribes VAD-detected speech regions, not the whole recording:
a 1440 s meeting with 783 s of speech costs 783 s of transcription, and silence is where
Whisper hallucinates.

`gpu_command = ""` means "whichever whisper.cpp binary is in PATH" (`whisper-cli`,
`whisper`, `main`, `whisper-cpp`), so a ROCm build lights up on its own. The build
recipe is in the `[asr]` block of `config.toml`. Guards:

- Both passes prefer the GPU. Live runs through a persistent `whisper-server` daemon
  (model loaded once, so a 12–30 s block costs decode only); a daemon that cannot boot
  falls back to the CPU live path rather than losing the meeting.
- `asr.gpu_live_min_free_vram_gb = 4.0` — gates the live model
  (`asr.gpu_live_model = "ggml-large-v3-turbo-q5_0.bin"`);
  `asr.gpu_min_free_vram_gb = 12.0` gates the refined model. A pass claims the card
  only when that much VRAM is genuinely free (`strata-host` routinely holds 22 of
  25.75 GB on this box), and prints the measured reason when it falls back.
- `--gpu` on any command fails loudly with the reason (`--gpu requested but only
  1.3 GB VRAM free, need 12.0 GB`) instead of quietly falling back. `--cpu` leaves
  the card alone. `notesai start --cpu` stores that intent in the session journal
  and `notesai refine` honors it until a flag on the refine itself overrides it.
- `asr.min_free_ram_gb = 8.0` refuses to start or refine when RAM is short;
  `--ignore-memory` overrides both.

## Languages

This team code-switches. A colleague mixes English and Romanian mid-sentence
(`"Da, se trimite at some point și eu am făcut push-ul"`), and Romanian appears in whole
meetings. So language is auto-detected per Whisper encoder window and every turn records
what was decided:

- `language_flag_below = 0.8` — a detection below that probability flags the turn
  `lang-uncertain`. For a code-switched meeting this flag is common and usually correct:
  59 of probe1's 62 flagged turns were short Romanian/English turns that genuinely mix
  the two.
- `language_min_share = 0.05` — the languages a session actually speaks, by seconds
  (probe1: `ro` 415 s, `en` 366 s; `es` 2 s).
- `language_retry_max_s = 5.0` — a region shorter than that which auto-detect answered in
  a language the meeting never speaks is re-transcribed in each language it does speak
  and the most confident result is kept, flagged `lang-forced`. This is what fixes the
  measured failure where a 1.8 s mic clip came out as Spanish (`"Estándar de aquí es..."`)
  for `"standard I guess"`. Set it to `0` to keep whatever auto-detect decided.

Transcription is verbatim: a Romanian turn is never translated into English.

## Speakers

- The mic channel is yours by ownership, not by guesswork: `[channels.mic] owner = "you"`.
  Only turns long enough and confident enough seed the voiceprint
  (`OWNER_SEED_MIN_S`, `OWNER_SEED_MIN_CONF`), and a sample below `speakers.merge_floor`
  is refused instead of averaging unrelated voices into one print.
- The monitor channel is diarized with sherpa-onnx (pyannote segmentation + eres2net
  embeddings) and matched against enrolled voiceprints at `speakers.match_threshold = 0.55`.
  Unmatched speech becomes `unknown-<n>` clusters in the voiceprint pool for `review`.
- `notesai enroll unknown-6 Cris` harvests that cluster's own audio into a named print
  **and relabels every transcript that already used the old label**, draft or finalized.
- Cross-channel echo is dropped by time plus text: a mic turn whose text matches a
  monitor turn inside `echo.window_s` at `echo.text_similarity` or higher is headset
  leakage, not you speaking. Surviving mic turns stay labelled `you`.
- `notesai enroll --drop <label>` discards a cluster or a voiceprint;
  `notesai enroll --clip name.wav Name` enrolls from a clip; `--replace` rebuilds a print
  from scratch; `--mic-cluster <session>` re-harvests your print from one session's mic.

## Turn flags, and what to do about them

| Flag | Meaning |
| --- | --- |
| `low-confidence` | segment confidence below `hallucination.flag_below` |
| `lang-uncertain` | auto-detected language below `asr.language_flag_below` |
| `lang-forced` | language was chosen for a short region, not detected |
| `voice-mismatch` | monitor turn did not match the speaker it was assigned |
| `short-fragment` | under 1 s of speech: too short to identify anyone |

`notesai review` lists unknown clusters with their seconds and every flagged turn, so
naming speakers and spot-checking mistranscriptions is one command, not a grep.

## Comparing passes

```sh
./scripts/bench-refine.sh probe1                 # both passes, timed, on saved audio
./scripts/bench-refine.sh probe1 --compare       # re-score saved passes only
./scripts/bench-refine.sh probe1 --save gpuretry # archive a refine you ran by hand
./scripts/bench-refine.sh probe1 --restore gpu   # make a saved pass the live note
make bench-refine SESSION=probe1
```

```sh
./scripts/test-live-gpu.py                            # 60 s of the latest session, live stack
./scripts/test-live-gpu.py --session probe1 --backend cpu
./scripts/test-live-gpu.py --model ggml-large-v3-turbo.bin --wav-out /tmp/clip.wav
```

`test-live-gpu.py` replays saved meeting audio through the backend `notesai start`
would pick, block by block, and prints per-block latency as x-realtime — that is the
number that says whether a live GPU model is fast enough. The daemon it starts is
yours to watch: `notesai status` and `notesai doctor` name the whisper-server pid and
its RSS, and `LiveRunner.close()` stops it when the capture ends, so it never outlives a meeting.

Passes are saved under `Notes/.probe/bench/<session>/` with wall time, peak RSS, turn
count, mean confidence, language counts, flag counts, voiceprint similarity median, and
transcript-word similarity against the baseline. It never signals a running GPU workload:
a `--gpu` pass simply fails when the card is busy.

## Checks

```sh
./check.sh          # ruff check, ruff format --diff, unittest, mypy --strict
make check
```

121 tests, no network, no GPU needed: the tests cover the pipeline plumbing (region
packing, echo and leakage rules, owner gating, voiceprint merge floor, backend selection,
whisper output parsing, language retry, live console lines) rather than model quality.
placeholder — DER scoring against a fixed corpus is not implemented yet.

## Known limits

- Speaker identity is earned, not automatic. A new colleague shows up as `unknown-<n>`
  until you name them, and a print built from many sessions (`Cris`, 654 samples) can
  over-match: a `voice-mismatch` flag on a named speaker means split the cluster.
- Regions under ~2 s are unreliable for both language and speaker identity; they are the
  main source of `lang-uncertain`, `short-fragment`, and any mistranscription you spot.
- The live transcript is rough by design. Trust the refined pass, and re-run it after
  naming speakers.
- Raw audio is kept until you purge it, and a 60 minute meeting is worth GBs.
