# AGENTS.md

Quick orientation for coding agents (and humans) working on saytype.

## What this is

saytype is a background speech-to-text dictation daemon for GNOME. Toggle it
with a hotkey, speak naturally, and the words get typed into whatever window
has keyboard focus. There is no per-app integration: text is injected as
synthesized key events via ydotool. A GNOME Shell extension draws a
focus-free HUD pill (recording state + transcript) while dictating.

Pipeline per dictation session:

    PipeWire mic capture -> Silero VAD -> sherpa-onnx ASR (streaming Zipformer, EN; Moonshine v2 batch fallback) -> ydotool typing

## Processes and IPC

- `saytype` - the daemon. Runs as a systemd **user** service (`saytype.service`).
  Owns the audio pipeline, models, and the D-Bus service. It is the only
  saytype process; the daemon no longer spawns a UI.
- The HUD is a **GNOME Shell extension** (`extension/saytype@saytype.local/`).
  It runs inside gnome-shell (gjs), not in our process: a plain D-Bus client
  with no audio and no models. While recording it draws a dim overlay across
  all monitors plus a pill that follows the mouse pointer (polled every
  120ms, so it is visible on any screen in a multi-monitor setup - this is
  the original MVP1 design, restored after a detour through a fixed
  bottom-anchored redesign that turned out to fix nothing real; see the
  file header) and renders the daemon's authoritative `TranscriptUpdated`
  verbatim. The pill is sized explicitly, both dimensions, on every text
  update (`_resizePill`) rather than trusting Clutter's automatic parent
  relayout, which does not reliably happen for this actor in this build
  (root-caused live with targeted diagnostics - see the file header):
  it starts narrow for a short phrase (or the idle "Listening..." label)
  and grows horizontally up to a cap - half the width of whichever
  monitor it is currently showing on, re-evaluated live from the pointer
  position on every update via `_currentMonitor()`, not fixed to wherever
  it first appeared - before it starts wrapping onto more lines, so a
  full sentence always fits, never truncated; being shell-stage artwork it never steals keyboard
  focus and behaves identically on X11 and Wayland. While recording, the Left and
  Right arrow keys are grabbed as global keybindings (GSettings schema
  `org.gnome.shell.extensions.saytype`, keys `erase-word-keybinding` /
  `undo-erase-keybinding`) for mid-dictation word erase/undo (Left erases,
  Right restores -> `EraseWord`/`UndoErase`); the grab is added on
  `StateChanged("Recording")` and removed on `StateChanged("Idle")`, so the
  arrow keys behave normally (text cursor movement, etc.) the rest of the
  time. No mouse input is used. Start/stop stays the custom hotkey.
  Installed with `scripts/install-extension.sh` (also compiles the
  extension's GSettings schema).
- IPC is the session D-Bus bus:
  - Bus name `io.saytype.Dictate`, path `/io/saytype/Dictate`, interface `io.saytype.Dictate1`
  - Methods: `Toggle()`, `Stop()`, `EraseWord()`, `UndoErase()`, `GetState()`,
    `GetBackend()`, `GetAvailableBackends()`, `SetBackend(String)`,
    `GetEnterAfterPaste()`, `SetEnterAfterPaste(Boolean)`
  - `Toggle()` debounces: a repeat call within 350ms of the last accepted
    one is ignored. GNOME custom shortcuts fire again on X11 key
    auto-repeat if the hotkey is held even slightly too long - each repeat
    spawns a new `saytype-toggle` process/D-Bus call, and without this
    guard a burst of repeats flips Recording/Idle rapidly and can land
    back on the wrong state (looked like "the HUD doesn't close"; also
    corrupted the HUD's transcript, reset on every state flip). A
    deliberate double-toggle by a human is essentially never this fast.
  - Signals: `StateChanged(String)`, `PartialTranscribed(String)`,
    `SegmentTranscribed(String)`, `TranscriptUpdated(String)`,
    `BackendChanged(String)`
  - `PartialTranscribed` is a live hypothesis for the utterance in progress
    (streaming backend only); `SegmentTranscribed` is the committed final.
  - `GetState()` returns "Recording"/"Idle" so a HUD client recovers state
    on connect (a `StateChanged` fired before it connected is gone for
    good; the HUD calls this once after proxy setup). The model-picker
    trio drives the settings UI: `GetAvailableBackends()` is a fresh
    filename-only scan of the models dir ("auto" first, then installed
    backends in preference order - it cannot see corruption),
    `GetBackend()` reports the selection name (an "auto" that resolved to
    Nemotron is still "auto"), and `SetBackend(name)` applies a switch
    live **only while idle** - while recording it fails with "cannot switch
    the ASR model while recording; stop the session first" (reject, never
    queue: the running pipeline holds the current model and its decode
    state, and a mid-utterance swap would corrupt/crash transcription).
    Success is persisted to the config file (see `src/config.rs`) and
    announced via `BackendChanged(String)`; the new model is fully loaded
    before the swap, so a failed load leaves the engine on the old
    backend.
  - `EraseWord()`/`UndoErase()` (mid-dictation, driven by the extension's
    Left/Right arrow-key global keybindings, active only while recording)
    pop/restore the last visible word of the running session (no-op when
    idle). `TranscriptUpdated(String)` carries the full visible transcript
    (committed finals + live partial, erasures applied, casing/punctuation
    restored); the HUD renders it verbatim and the daemon re-sends it after
    every change (partial, final, erase, undo).

## File map

| File | What to find there |
|---|---|
| `src/main.rs` | CLI dispatch (daemon / `--transcribe <wav>` / `--vad-test <wav>` / `--stream-test <wav>` / `--paste-test <text>` / `--record`, all take `--asr`), models-dir resolution (`SAYTYPE_MODELS_DIR` env override > CWD `models/` > exe-dir `models/` > literal `models`), logging; the offline checks validate the WAV input (exists, 16 kHz) *before* loading any model, so a bad input fails in milliseconds; `--asr` also accepts `nemotron` (force the preferred streaming backend by name); the daemon's startup backend resolves CLI flag > persisted config (`src/config.rs`) > `auto` (`resolve_startup_selection`: the configured choice is used only when its backend is actually installed - a missing one warns and falls back to auto, a corrupt one stays a hard load error; the offline `--transcribe`/`--stream-test` checks ignore the config), `--record` (dual-track recorder, see `src/record.rs`) parses `--out`/`--labels "MIC,REMOTE"` (`parse_labels`: exactly two non-empty trimmed parts)/`--mic`/`--desktop`/`--list-devices` (value flags reject `--`-prefixed values so a missing value is a clear "expects ..." error, not a swallowed next flag), resolves `--mic`/`--desktop` to node ids via `audio::list_audio_devices`+`resolve_device` (a bad/ambiguous name exits 2 before any capture), and defaults the output dir to `saytype-record-<timestamp>`; + unit tests for the pure `--asr` value parsing (`parse_asr_value` valid/invalid mapping, repeated-flag last-wins order) + typing-mode flag parsing (including rejecting the mutually-exclusive `--live-typing` + `--no-live-typing` combination rather than silently picking one) + the `resolve_models_dir` precedence chain (cwd-over-exe, non-dir skip, literal fallback) + the startup-selection precedence (CLI beats config, config used when installed, missing-from-models falls back to auto, no-flag-no-config is auto) + `parse_labels` valid/malformed cases |
| `src/config.rs` | Persisted daemon settings: the backend selection and the enter-after-paste option, in `$XDG_CONFIG_HOME/saytype/config` (falling back to `$HOME/.config/saytype/config`; `None` when neither env var is set, so the daemon runs unpersisted). Plain `key = value` text, hand-editable, no parser dep; the HUD prefs write them via `SetBackend`/`SetEnterAfterPaste` (each save is a read-modify-write, so saving one setting never clobbers the other), `resolve_startup_selection` reads them. Lenient by contract: missing/unreadable/garbage/stale content all read as the default (auto backend, Enter off) so a stale config can never brick the daemon; arbitrary spacing around `=` tolerated; unit tests round-trip every backend + the Enter option + the cross-preservation + the garbage cases |
| `src/daemon.rs` | D-Bus service (`Toggle`/`Stop`/`EraseWord`/`UndoErase`/`GetState`/`GetBackend`/`GetAvailableBackends`/`SetBackend`/`GetEnterAfterPaste`/`SetEnterAfterPaste` + signals incl. `BackendChanged`), `SharedState` (selection + recording flag + the shared enter-after-paste `Arc<AtomicBool>` the injector reads at paste time, shared with the D-Bus getters so they never round-trip the engine loop or block behind a long `stop()` drain), `Engine::set_backend` (idle-only model swap; the new model is fully loaded in `spawn_blocking` before the old one is dropped, so a failed load keeps the old backend; success persists via `config::save_backend` and emits `BackendChanged`), `Engine` state machine (Idle/Recording), per-session pipeline: `stream_task` (streaming) or `vad_task`+`asr_task` (batch), `injector_task` (owns the session's `Transcript`, applies erase/undo, emits `TranscriptUpdated`); `EngineEvent`/`AsrOutput`/`InjectorInput`; unit tests for `LiveTyping` stable-target logic (incl. multibyte prefix boundaries), the `Dictate::toggle` auto-repeat debounce, the Deferred-mode `injector_task` end-to-end event sequence (partials -> final -> erases -> the no-op stop paste, and an undo of a partial erase whose restored word still reaches the committed final), the Live-mode `injector_task` typing sequence against a faked `ydotool` (no typing before the stability threshold, capitalized prefix extension, backspace correction on a decoder revision, final convergence to the committed text, no stop paste), the Live-mode `injector_task` under a dead `ydotool` (every typing call fails: the session survives to the end, `typed` never advances so each retry re-types the full target, the final is marked `[type failed]` in its `SegmentTranscribed`, no stop paste), the Live-mode `injector_task` mid-dictation erase/undo (a working `ydotool`: erase backspaces the erased word out of the live-typed buffer, undo retypes the restored word at once, an unchanged stable target costs no ydotool call), and the FinalOnly-mode `injector_task` typing sequence (no partial typing even past the stability threshold, each final typed immediately as one chunk, partial-word erase/undo leaves the finals-only buffer untouched, committed-word erase backspaces exactly that word, no stop paste), and the `stream_task` streaming pipeline end to end on a gated real model + real speech (live partials while the utterance is in progress, all before a single `Final` committed at the utterance's trailing silence; skips when `models/` has no streaming backend or its test WAV), and the batch (Moonshine) pipeline end to end through the production `vad_task` -> `asr_task` wiring (exactly one `Final` per utterance, never a `Partial`; skips when `models/` has no Moonshine backend or a 16 kHz test WAV), and the `Engine` state-machine lifecycle end to end (idle `stop`/`erase`/`undo` are silent no-ops, a double start is rejected, and `stop()` drains the pipeline before `StateChanged("Idle")` so the session's state changes are exactly Recording-then-Idle; gated on `models/`, uses the real PipeWire capture when available, and sandboxes the stop-time paste to faked clipboard/ydotool tools so a live session can never touch the user's desktop), and a failed `start()` leaving no capture thread behind (the VAD model is corrupted on a temp-dir copy after `load`, so the load succeeds but the per-start VAD create fails; because `start()` creates the VAD before the capture thread exists, nothing is stranded, the failure is the clean corrupt-model error, and the engine starts a normal session immediately after the model is recovered; works on temp-dir copies so the shared `models/` and any live daemon are never touched), the settings-UI model-switch contract end to end on a real engine (idle swap works, a swap while recording is rejected with the documented message and the engine keeps its backend, the rejected swap works after the stop; skipped unless `models/` has at least two backends) |
| `src/audio.rs` | PipeWire capture on a dedicated OS thread; S16LE 16 kHz mono in, f32 frames out via mpsc; pure conversion helpers `pcm_to_mono_f32` / `resample_linear` (a non-positive source rate is malformed and yields an empty frame instead of a "capacity overflow" panic - a zero rate would divide by zero and saturate the output length to usize::MAX, killing the capture thread). Also `start_dual_capture` (recording mode): two capture streams on one thread - the mic (default source) and the desktop audio (the default *sink*, targeted via its node id so PipeWire captures the sink's monitor) - plus `discover_default_sink`, which finds the default sink by creating a throwaway named playback probe stream (`keys::NODE_NAME`, because the `pw_stream_new` name arg does *not* set `node.name`) and reading the registry for the link it forms (5 s timeout, clean error when no output is configured). `start_dual_capture` also takes optional `mic_node`/`remote_node` ids to pin each track to a specific device (`None` = default/discovered). Device selection is backed by `list_audio_devices` (enumerates `Audio/Source` + `Audio/Sink` registry nodes that carry a `device.id`, i.e. real hardware, skipping stream nodes) and `resolve_device` (case-insensitive substring match on description/name; exactly one match required - zero is a not-found error, several list the candidates rather than guessing). + unit tests (incl. the malformed-rate guard and `resolve_device` unique/no-match/ambiguous/empty cases) |
| `src/record.rs` | Recording mode (`saytype --record`): dual-track (mic + desktop audio) session recorder - per-track VAD segmentation with the daemon's pre/post padding, per-segment ASR via the shared `Asr`, and a timestamped speaker-labeled transcript. Track identity IS speaker identity (no diarization). Writes `mic.wav`/`remote.wav` via an incremental `WavWriter` (16 kHz mono 16-bit, sizes patched on finish) and `transcript.md`/`transcript.json` (hand-rolled JSON, no serde), rewritten after every segment so a crash still leaves everything so far on disk; entries kept sorted by start time so the two tracks interleave chronologically. Runs until Ctrl+C (or capture death), then flushes trailing speech, drains the transcript, and closes the WAVs. `RecordOptions` carries optional `mic_node`/`remote_node` ids (resolved from `--mic`/`--desktop`) to pin each track to a chosen device. + unit tests (`format_ts`, `WavWriter` round-trip through `sherpa_onnx::Wave::read`, header-size patching, transcript markdown/JSON rendering + escaping) |
| `src/vad.rs` | Silero VAD wrapper (both `check_model_file` and `Vad::new` run the corrupt-model guard first, so a corrupt `silero_vad.onnx` is a clean error at daemon start or session start, never a process abort), `detected()` in-progress probe, `VadParams` defaults, `AudioRing` context-padding buffer (batch path) + unit tests (incl. boundary/degenerate `slice` ranges; `AudioRing::new` clamps capacity to >= 1 so a zero-capacity ring can't panic on the modulo; corrupt-model checks: garbage and truncated-real files rejected with a re-download hint, `Vad::new` on a corrupt model returns a clean Err; gated real-model Silero tests that skip when `models/` is absent: silence never detected, speech detection + absolute segment start, `flush()` finalizing a trailing utterance) |
| `src/asr.rs` | `Asr` tri-backend (Nemotron streaming `OnlineRecognizer` preferred, Zipformer `OnlineRecognizer` fallback, Moonshine `OfflineRecognizer` batch), `BackendSelection`/`AsrKind`, `StreamingSession` (feed/partial/commit), batch `transcribe()` (with the `MIN_TRANSCRIBE_SAMPLES` 100 ms minimum-input guard: shorter input returns empty without running the model, avoiding Moonshine's onnxruntime "Invalid input shape" error noise on truncated WAVs), `polish()` (lowercase + strip sentence punctuation + online punct; intra-word hyphens/apostrophes preserved) output policy, optional `OnlinePunctuation` model auto-detect, + unit tests for the model-dir detection helpers (`find_moonshine`/`find_nemotron`/`resolve_zipformer_paths`/`find_online_punct` + filename matching/preference rules), `polish()` (sentence-punctuation-only strip: intra-word hyphens/apostrophes survive, the six sentence marks are dropped) with and against a real online-punct model (incl. the all-stripped-to-empty edge: a punct-only fragment must not make the model invent text out of an empty input), the Auto/Streaming fallback chain with partial (incomplete) model dirs, the `transcribe()` empty/short-input guard boundary (guarded vs. model path, on both FFI surfaces), the `transcribe()` real-audio batch path through the `OnlineRecognizer` branch (full utterance fed at once: non-empty text, model actually run), and a full `StreamingSession` round trip (feed/partial/commit/reset/reuse) on a real model + shipped test WAV - the real-model tests skip silently when `models/` is not installed and serialize under a shared lock (a Nemotron encoder alone is ~623 MB). Every discovered `.onnx` model file is envelope-checked (via `src/onnx.rs`) before the FFI create, so a corrupt model is a clean `CorruptModel` error that the Auto/Streaming fallback chain treats as a hard error (never a silent downgrade); a corrupt *optional* punct model degrades to a warning + no punct. `BackendSelection` carries the single name vocabulary (`as_str`/`from_name`: `auto`/`streaming`/`nemotron`/`zipformer`/`moonshine`) shared by the CLI flag, the config file, and the D-Bus `SetBackend`, plus an explicit `Nemotron` variant (force the preferred streaming backend by name) and `available_backends()` - a cheap filename-only scan (no model opened) listing the complete model dirs in preference order, which backs the settings UI's picker (`GetAvailableBackends`) and the startup-choice installed-check. Unit tests pin the corrupt/truncated-model clean errors for Nemotron, Moonshine (`.onnx`), and the punct degradation, the name round-trip, and `available_backends` against synthetic model dirs |
| `src/onnx.rs` | ONNX envelope plausibility check (`is_plausible_onnx`: first byte `0x08` = the `ir_version` field, then a streaming top-level protobuf walk that accepts the four real wire types (varint, fixed 64-bit, length-delimited, fixed 32-bit - incl. multi-byte varint tags/values) and rejects reserved wire types, any length running past EOF (truncation), and over-long varints) + `check_onnx_file` (actionable "corrupt or incomplete - re-run scripts/download-models.sh" error) + the `CorruptModel` marker error type (so backend fallback can distinguish *missing* model, a legitimate fallback, from *corrupt* model, a hard error). Exists because a corrupt model file makes the sherpa-onnx C++ loader throw a C++ exception across the FFI boundary, which aborts the whole process (SIGABRT, uncatchable in Rust) - verified for VAD, Nemotron, and Moonshine. `.ort` files (ORT binary format, Moonshine alt) are not checked - no cheap envelope exists for that format; unit tests cover synthetic valid/garbage/truncated/reserved-wire-type/multi-byte-varint/fixed-width(wire 1 & 5, incl. mid-payload truncation)/over-long-varint envelopes plus all real models in `models/` (gated) |
| `src/injector.rs` | ydotool typing (`type_text` - text always passed after the `--` end-of-options marker so a leading-dash word (hyphenated list item, "-20 degrees") is not parsed as a ydotool CLI option and silently dropped, `backspaces`), one-shot `paste_text` (clipboard via wl-copy/xclip + Ctrl+V, no-op on empty text; optional `enter_after` sends Return - keycode 28 - after a 150 ms settle delay so the target app has processed the paste, for flows that end in a submit), 5 s timeout around every subprocess, stdin-write EPIPE tolerance (a tool that exits before reading stdin reports its real exit/stderr error, not "Broken pipe"), `diff` prefix-diff, `capitalize_first` MVP punctuation stand-in + edge-case tests (multibyte/boundary `diff`, multi-char uppercase, no-op empty paste / zero backspaces, leading-dash text after `--`, clipboard tool fallback / xclip backgrounding / fast-fail error reporting, deferred-paste pipeline: session-tool-first clipboard order, exact `ydotool key ctrl+v`, no keystroke when the clipboard fails, the optional Enter-after-paste chord in order + a failing Enter reported not swallowed - faked wl-copy/xclip/ydotool on a sandboxed PATH, via the shared `src/testutil.rs` helpers also used by the daemon's Live-mode test) |
| `src/transcript.rs` | Pure `Transcript` state machine: single source of truth for the visible text (committed finals + live partial) with mid-dictation word erase/undo. Committed text is a token-slot sequence (permanently erased words are gaps, pending erasures hide a slot) so a restored word returns to its original position; partial erasures track token positions across decoder revisions and stay restorable for the whole utterance in progress regardless of how much the live hypothesis grows tick to tick, becoming permanent only at a genuine utterance boundary (this utterance's final showing content no partial ever did, or the next utterance's first partial); first visible word per segment is capitalized at render time; `display()` (HUD) + `buffer_target()` (target buffer) + unit tests (incl. empty-final edge cases: streaming `feed_final("")` drops dangling partial erasures but keeps pending committed ones and adds no segment, while `feed_batch_final("")` permanently finalizes pending erasures), an undo of a word the live decoder has since dropped is a visible no-op that still consumes the undo entry, an erased partial position tracks a final that replaces the word at that position (the erasure follows the position, undo restores the replacement word), a failed erase (fully hidden partial, nothing committed) is a no-op that pushes no undo entry, a committed erasure made within an utterance (after erasing the partial down) survives a shortening-revision final (no new content) still restorable, and the LIFO undo order across the partial-to-committed conversion at a final (a committed erasure made after partial ones restores first, then the partial words in reverse erase order)) |
| `src/testutil.rs` | `#[cfg(test)]` helpers shared by the subprocess-based unit tests (injector, daemon) and the real-model tests (asr, vad): fake `#!/bin/sh` tool writer, the PATH/WAYLAND_DISPLAY sandbox `EnvPatch` (prepends, restores both on drop), the crate-wide `TOOL_SPAWN_LOCK`/`ENV_LOCK` serialization locks (concurrent `#!/bin/sh` execs can ETXTBSY in the kernel's exec write-count bookkeeping, and process-global env must not leak between tests), and `MODEL_TEST_LOCK`/`model_lock()` + `repo_models_dir()` for the gated real-model tests (one model load at a time; skip when `models/` is absent) |
| `tests/cli.rs` | Binary-level contract tests run against the real built binary: a wrong-rate (24 kHz) WAV and a missing WAV are rejected for every offline check *before* any model load (an empty models dir makes the ordering observable: a model error would mean the WAV check no longer runs first), and the CLI exit-code contract (every misuse - missing argument, unknown argument, daemon positional, an `--asr` flag whose value is invalid, missing, or empty, and passing both mutually-exclusive `--live-typing` + `--no-live-typing` flags - exits 2 with a diagnostic before touching WAV/models, repeated `--asr` flags are last-wins and not a usage error (an invalid value on any occurrence still exits 2), `--help`/`-h` exits 0 listing every subcommand, and `--paste-test ""` exits 0 headlessly since empty text early-returns before spawning any tool) |
| `extension/saytype@saytype.local/` | GNOME Shell extension HUD (gjs, ESM-first): D-Bus proxy client, pointer-following word-wrapping pill + dim overlay (inline St styles, symbolic mic icon) rendering the authoritative `TranscriptUpdated` in full (no truncation); while recording, global Left/Right arrow-key keybindings (added/removed with the session) drive erase/undo (`EraseWord`/`UndoErase`). The whole HUD is gated on the `overlay-enabled` GSettings key (toggled live from the prefs window): with it off nothing is drawn and the arrow-key grabs are inactive too (the user can't see a transcript to edit anyway), while state/transcript tracking keeps running so re-enabling mid-session shows the pill immediately; on connect the HUD also calls `GetState()` once so a shell restart (or re-enable) mid-session recovers the visible state instead of waiting for a `StateChanged` that may never come. `prefs.js` is the settings UI (opened via the Extensions app or `gnome-extensions prefs saytype@saytype.local`): the `overlay-enabled` switch + the ASR model picker (Adw `ExtensionPreferences`/`fillPreferencesWindow` + plain Adw/Gtk rows - the surface ding@rastersoft.com/clipboard-indicator use on 46/50, no shell-internal APIs, so a prefs fault can't take the shell down); the picker lists only `GetAvailableBackends()`, applies `SetBackend`, reverts with the daemon's error inline on rejection (e.g. while recording), re-syncs on `BackendChanged`, and shows a start-the-service notice when the daemon is down; plus the "press Enter after pasting" switch (`GetEnterAfterPaste`/`SetEnterAfterPaste` - the daemon's config is the source of truth, no GSettings mirror, so it can't drift). Plus `metadata.json`, `schemas/org.gnome.shell.extensions.saytype.gschema.xml` (keybindings + `overlay-enabled`) |
| `models/` | `silero_vad.onnx` + ASR model dirs (Nemotron streaming preferred - the multilingual Nemotron 3.5 dir wins over the legacy English-only one - plus Zipformer + Moonshine v2 fallbacks) + optional online punct dir; gitignored; default install has only the Nemotron stack |
| `systemd/saytype.service` | Unit template with `@REPO@`/`@BIN@` placeholders |
| `scripts/setup-ydotool.sh` | One-time: apt ydotool, udev rule for `/dev/uinput`, `ydotoold` user service |
| `scripts/download-models.sh` | Downloads VAD + Nemotron streaming + online punct into `models/` (default); `--nemotron-3.5` / `--zipformer` / `--moonshine` / `--all` fetch the other backends |
| `scripts/install-user-service.sh` | Release build, install binary + `saytype-toggle` to `~/.local/bin`, install/enable service |
| `scripts/install-extension.sh` | Copy the HUD extension into `~/.local/share/gnome-shell/extensions/` + enable it (`--uninstall` to reverse) |
| `scripts/saytype-toggle` | `dbus-send` Toggle wrapper; bind this to a GNOME custom shortcut |

## Pipeline data flow (daemon.rs)

One task per stage, chained with tokio mpsc channels, spawned per session.
Two shapes depending on the active backend:

Streaming (Nemotron EN 0.6B 560 ms by default, Zipformer fallback):

    audio thread -> frames -> stream_task (VAD + one continuous OnlineStream)
                 -> AsrOutput (Partial | Final) -> injector_task -> ydotool

The VAD only supplies **commit boundaries**: a finalized segment (0.8 s
pause) finalizes the current utterance (`commit()`), and live partials are
emitted on a 150 ms tick while `vad.detected()`.

**Casing/punctuation** (streaming path): every partial/final is passed
through `polish()` - lowercased, sentence punctuation stripped (intra-word
hyphens/apostrophes kept), then run through the optional online punct model
(`OnlinePunctuation`, auto-detected in `models/`) which restores casing +
punctuation. The Zipformer emits
all-caps and needs this always; Nemotron is natively cased/punctuated and
is only polished when the punct model is present (denser punctuation, and
the strip step prevents double-marking), otherwise its native output is
kept. Moonshine (batch) output is never post-processed.

**Typing mode** (`TypingMode`, default `Deferred`): controls *when* the
injector types the transcript into the target app; the HUD always shows
the live transcript immediately regardless of mode via `TranscriptUpdated`.

- `Deferred` (default, no flag): nothing is typed while the session is
  recording. The injector only tracks the `Transcript` and updates the
  HUD; the whole accumulated transcript (with any mid-dictation erase/undo
  already applied) is typed into the target app exactly **once**, right
  after the session stops. This is what makes erase/undo safe to use: they
  edit the pending HUD-only text, never a live buffer in some other app.
- `Live` (`--live-typing`, the old mvp2 default): the injector types a
  partial's prefix into the target app once it has survived
  `STABILITY_PARTIALS` (2) consecutive partials, corrects the tail with
  `backspaces` + retype as the decoder revises it, and each `Final`
  converges the buffer to the committed text (prefix-diff via
  `injector::diff`) then resets. Erase/undo also edit this live-typed
  buffer immediately (backspaces into whatever real app has focus).
- `FinalOnly` (`--no-live-typing`, the MVP1 behavior): only committed
  finals are typed, immediately, one chunk per utterance; no partial
  typing. Erase/undo still edit the live-typed buffer immediately, same as
  `Live`.

Batch (Moonshine):

    audio thread -> frames -> vad_task -> segs -> asr_task -> AsrOutput -> injector_task -> ydotool

State/partial/segment events flow back over an unbounded channel into
`run()`, which emits the D-Bus signals. The injector is a single consumer,
so ydotool calls are strictly serialized. On stop the daemon drains the
pipeline (final `SegmentTranscribed`) **before** emitting
`StateChanged("Idle")`; consumers may rely on that order. Every stage of
`stop()` is bounded: the join on the capture thread is conditional on its
observed exit (5 s timeout on its exit signal), so a capture thread that
never observes the stop flag (e.g. no capture source was ever scheduled)
cannot hang `stop()` and strand the final `StateChanged("Idle")`.
On the start side, `start()` creates the VAD **before** the capture thread
starts, so a failed `start()` (e.g. the VAD model corrupted after `load`)
cannot strand a live capture thread that no `stop()` could ever reach.

## Gotchas (read before touching code)

1. **zbus methods do not run on tokio.** `#[interface]` methods are dispatched
   on zbus's internal executor; any tokio API (`spawn`, `spawn_blocking`,
   `time::`) panics there. Forward a command to the engine loop task instead
   (see `Dictate::toggle` in daemon.rs).
2. **PipeWire is not thread-safe.** The whole capture stack (mainloop, context,
   core, stream) lives on one dedicated OS thread in `audio.rs`. `pod_bytes`
   from the FFI `pw_stream_connect` must outlive the stream.
3. **VAD trims segments to the detected speech boundaries**, so the first
   word's attack and the last word's tail get clipped. **Batch (Moonshine)
   path only**: segments are re-padded from the `AudioRing` (raw audio,
   absolute sample indexes): 300 ms pre / 800 ms post
   (`PRE_PAD_MS`/`POST_PAD_MS` in vad.rs). Do not "simplify" the ring away
   while the batch path exists. The **streaming path does not use the
   ring**: the `OnlineStream` sees every sample live, and the 0.8 s pause
   that finalizes a VAD segment is exactly the trailing silence the decoder
   needs to commit the last word, so no padding is required.
4. **Streaming ASR is one continuous session per dictation session**
   (`stream_task` in daemon.rs, `StreamingSession` in asr.rs). The
   `OnlineStream` is created once, fed every frame in order, `partial()`
   mid-stream returns the live hypothesis, and at each VAD commit boundary
   `commit()` runs `input_finished()`, a decode loop, `get_result()`, then
   `reset()` for the next utterance. `enable_endpoint = false` - VAD
   finalization is the only commit boundary. `OnlineRecognizer`/`OnlineStream`
   are `Send + Sync` (single-object C library), so the session lives inside
   the tokio task. The **Moonshine path** is still batch-per-segment: fresh
   offline stream, feed the padded segment, single `decode()`,
   `get_result()`. Both: CPU provider, thread count from config.
 5. **Models are auto-detected, not hardcoded.** `asr.rs` scans `models/` and
    (for `auto`) prefers a **Nemotron streaming** dir
    (`sherpa-onnx-nemotron-speech-streaming-en-*`: encoder/decoder/joiner
    `*.onnx` + `tokens.txt`, int8 variants preferred; loaded with
    `model_type = "nemo_transducer"`) over a **streaming Zipformer** dir
    (`sherpa-onnx-streaming-zipformer-*`: encoder/decoder/joiner
    `*epoch*.onnx` + `tokens.txt`, non-int8 variants preferred) over a
    **Moonshine v2** dir (`encoder_model.*` + `decoder_model_merged.*` as
    `.onnx`/`.ort` + `tokens.txt`, 16 kHz input). All can coexist; `--asr
    streaming|nemotron|zipformer|moonshine` forces a backend. Both streaming
    backends produce live partials (mvp2); Moonshine is batch-per-segment.
    The selection is no longer CLI-only: the settings UI (the extension's
    `prefs.js`) switches the backend at runtime via `SetBackend` (idle-only,
    persisted to `~/.config/saytype/config`, see `src/config.rs`), and daemon
    start resolves CLI flag > persisted config > `auto`. A separate
    **online punct** dir (`sherpa-onnx-online-punct-*`:
    `model.int8.onnx`/`model.onnx` + `bpe.vocab`) is auto-detected and, when
    present, restores casing + punctuation on the streaming path (the
    Zipformer emits all-caps and needs it always; Nemotron is only polished
    for denser punctuation). It is optional - without it, Zipformer text is
    lowercased but unpunctuated, and Nemotron text keeps its native
    casing/punctuation.
6. **The HUD is a GNOME Shell extension, not a process.** It runs inside
   gnome-shell (gjs). Keep it small and defensive: a JS fault there can take
   the whole shell down. The shell does **not** hot-load changed user
   extensions - after installing or changing the JS, restart the shell (log
   out/in, or Alt+F2 `r` on X11; the restart is in-process, so the shell PID
   stays the same). Both `extension.js` and `prefs.js` only consume/call the
   D-Bus API; do not add side channels. `prefs.js` (the settings window) is
   built on `ExtensionPreferences`/`fillPreferencesWindow` + plain Adw/Gtk
   rows - the surface ding@rastersoft.com and clipboard-indicator use on 46/50
   - and deliberately uses no shell-internal APIs, so a fault there is
   contained to the prefs window instead of risking the shell.
7. **GNOME 46's ESM GJS bindings expose a reduced, differently-named API
   surface.** Do not copy API calls from generic GJS docs or pre-45
   extensions; verify each against the shell's own code
   (`strings /usr/lib/gnome-shell/libshell-14.so`) or a known-good 46
   extension (gnome-shell-extensions repo, speech2text-extension). Hard-won
   specifics:
   - The St typelib (`/usr/lib/gnome-shell/St-14.typelib`) is **curated**:
     `St.Label` has only `text`/`clutter_text` (no `set_ellipsize` /
     `set_max_width_chars` - use `label.clutter_text.ellipsize = ...` plus CSS
     `max-width`); no `add_actor` (use `add_child`); no `set_visible` /
     `get_visible` (use `hide()` / `show()`); no `new_animation` with
     `autoreverse` / `loop` (use `.ease({...})` + a repeating
     `GLib.timeout_add` returning `true`).
   - GI keeps C snake_case for statics (`Gio.DBusConnection.get_default()`,
     not `getDefault()`).
   - D-Bus: use `Gio.DBusProxy.makeProxyWrapper(XML)` +
     `new Proxy(Gio.DBus.session, busName, objectPath)` +
     `proxy.connectSignal(name, (p, sender, [args]) => ...)` +
     `proxy.MethodAsync()`. Raw `signal_subscribe` takes a different arg
     order than the C API in this build (sender, interface, member, path,
     rule, flags, cb).
   - `Main.panel` is a JS class: its C-base signals can't be connected from
     extensions (use `global.display.connect('workareas-changed', ...)`);
     reading `Main.panel.height` is fine.
   - Chrome registration: `Main.layoutManager.addTopChrome(actor)` /
     `Main.layoutManager.removeChrome(actor)`; source removal via
     `GLib.Source.remove(id)`. Inline `style:` on St actors works.
8. **Build env**: `.cargo/config.toml` sets `LIBCLANG_PATH` and
   `BINDGEN_EXTRA_CLANG_ARGS` (bindgen needs them for the pipewire/sherpa-onnx
   crates). `LIBCLANG_PATH` must match the system LLVM (currently
   `/usr/lib/llvm-21/lib`; check `ls /usr/lib | grep llvm`) - a system
   upgrade that changes the LLVM version otherwise fails every build with
   "Unable to find libclang". Non-interactive shells don't have
   `~/.cargo/bin` on PATH.
 9. **Audio source matters.** The system default input must be the real
    microphone. A wrong default (e.g. a webcam's IEC958 line or a virtual
    device) yields garbage - some mics also only deliver audio on one
    channel, which is fine as long as it is the mic's real channel. Check
    with `wpctl status` / set with `wpctl set-default <node>`.
10. **Corrupt model files abort the process, not just error out.** A
    truncated or garbage `.onnx` model makes the sherpa-onnx C++ loader
    throw a C++ exception across the FFI boundary; Rust cannot catch
    foreign exceptions, so the whole process dies with SIGABRT (verified
    for the VAD, Nemotron, and Moonshine load paths). Every FFI model load
    is therefore preceded by the cheap `src/onnx.rs` envelope check
    (`check_onnx_file`); keep it that way when adding a model type. A
    discovered-but-corrupt model is a hard error in every `--asr` mode
    (the `CorruptModel` marker keeps the Auto/Streaming fallback chain
    from silently downgrading past a broken download). `.ort` files
    (Moonshine's ORT binary format) are the known unguarded case.
11. **The settings UI gates the whole HUD, and model switches are
    idle-only.** `overlay-enabled` (GSettings) turns off the dim overlay,
    the pill, *and* the erase/undo arrow-key grabs together - the grabs
    exist to edit the visible transcript, so with no visible transcript
    they would be invisible magic; keep them coupled. The ASR model picker
    (`SetBackend` over D-Bus) is rejected while a session is recording
    ("stop the session first") rather than queued: the running pipeline
    holds the current model and its decode state, and a mid-utterance swap
    would corrupt or crash transcription. The picker only offers backends
    `GetAvailableBackends()` reports (a filename-only scan), so a missing
    model can't be selected; a corrupt one is still a hard load error at
    swap time, which fails cleanly and keeps the old backend. The
    "press Enter after pasting" toggle (`SetEnterAfterPaste`) is daemon-side
    state persisted in the same config file: unlike the model swap it is
    *not* idle-only - the injector reads the flag when it pastes, so a
    change mid-session applies to that session's stop paste too.
12. **The session bus can be restarted underneath the daemon.**
    `gnome-session-restart-dbus` (and bus crashes) replace the session
    `dbus-daemon`; the daemon's connection dies with the old bus and the
    well-known name vanishes with it, while the process stays perfectly
    healthy - observed twice (2026-12-15 21:00, 2026-12-16 02:28), each
    time leaving every hotkey press failing with ServiceUnknown until a
    manual restart. `serve_dbus` in daemon.rs supervises the connection:
    it probes the bus with `Peer.Ping` every 5 s (2 s timeout), treats a
    failed signal emission as loss too, and on loss rebuilds connection +
    name + object registration after 2 s; events during the outage queue
    in the unbounded channel and flush after re-registration (verified
    live by restarting `dbus.service` under a running daemon). Don't move
    the registration back into `run()` as a one-shot.

## Build, run, test

```sh
cargo build --release        # release binary at target/release/saytype
cargo test                   # unit tests (transcript incl. empty-final edge cases + mixed erase/undo order across the commit boundary + erase-boundary no-ops and shortening-final erase survival + position-tracking across a word-replacing final, injector incl. clipboard fallback + deferred-paste pipeline + leading-dash end-of-options typing, audio format conversion + malformed-rate resampling guard, VAD AudioRing + gated real-model Silero detection, ASR model detection + polish (incl. all-stripped-to-empty never invents text) + backend fallback + empty/short-input guard + real-model streaming round trip + real-audio OnlineRecognizer batch transcribe, BackendSelection name round-trip + available_backends listing only complete dirs in preference order, ONNX envelope validation (all four protobuf wire types incl. fixed 32/64-bit, corrupt/truncated/over-long-varint model = clean re-download error, never a process abort) across VAD/ASR loads, daemon stable-target logic + toggle debounce + all three typing-mode injector sequences (live and final-only against a faked ydotool, incl. a dead-ydotool failure-resilience pass, Live-mode mid-dictation erase/undo editing the live buffer, and Deferred-mode undo of a partial erase before the final) + gated real-model streaming and batch pipeline tasks + engine lifecycle (idle no-ops, double-start guard, drain order, failed start leaves no capture thread and the engine stays usable) + settings-UI surface (GetBackend/GetState getters read shared state, GetAvailableBackends synthetic dirs, SetBackend validates/forwards/maps the engine verdict, the enter-after-paste getter/setter contract incl. the dead-engine-loop error, and the Deferred-mode injector reads the enter flag at paste time so a mid-session toggle still applies, and the real-engine model switch: idle swap works, a swap while recording is rejected and works after the stop) + persisted-config round-trip for every backend and garbage/stale fallback (src/config.rs), CLI --asr value parsing (incl. repeated-flag last-wins) + typing-mode flag parsing (incl. rejecting the mutually-exclusive --live-typing + --no-live-typing combination) + models-dir resolution precedence + startup-selection precedence (CLI flag beats persisted config; a configured backend missing from models/ falls back to auto) + recorder unit tests (WavWriter round-trip through a real WAV reader + incremental writes, RIFF/data header-size patching, format_ts, transcript markdown/JSON rendering + JSON escaping, --record label parsing) + tests/cli.rs binary-level checks (wrong-rate/missing WAV rejected before any model load + CLI exit-code contract: misuse exits 2 incl. a missing/empty --asr value and contradictory typing-mode flags; repeated --asr flags are last-wins, not an error, --help exits 0, empty --paste-test exits 0 headlessly, --record misuse - positional arg / comma-less or empty --labels / value-less --out / invalid --asr - exits 2 before any capture)
cargo fmt --check            # verify rustfmt-clean (run `cargo fmt` to fix)
cargo run                    # run the daemon manually (needs models/ + session bus)

scripts/install-user-service.sh   # build + install + enable the user service
scripts/install-extension.sh      # install + enable the HUD extension
journalctl --user -u saytype -f   # live daemon logs
~/.local/bin/saytype-toggle       # what the GNOME hotkey calls

# HUD extension: syntax-check, redeploy, then restart the shell to reload
node --check extension/saytype@saytype.local/extension.js
node --check extension/saytype@saytype.local/prefs.js
scripts/install-extension.sh      # Alt+F2 -> r (X11) or log out/in afterwards

# settings UI (HUD overlay switch + ASR model picker):
gnome-extensions prefs saytype@saytype.local

# watch the D-Bus signals directly (handy when the journal is noisy)
gdbus monitor --session --dest io.saytype.Dictate --object-path /io/saytype/Dictate

# offline model checks (16 kHz mono WAV, e.g. models/*/test_wavs/)
saytype --transcribe <wav>            # batch check (auto backend)
saytype --vad-test <wav>
saytype --stream-test <wav>           # streaming replay: partials + finals + RTF
saytype --paste-test "<text>"         # injector check: clipboard set + ydotool paste, timed
saytype --record [--out DIR]          # dual-track recorder (mic + desktop audio) -> timestamped transcript; Ctrl+C to stop
saytype --record --list-devices       # list mics/speakers; --mic/--desktop <name> pin each track to a device
```

End-to-end check: toggle, speak a sentence, verify the HUD pill shows the
accumulating transcript **word-by-word while speaking**, wrapped in full
(never cropped to "..."), toggle off, and confirm the whole corrected
sentence lands in the focused app **in one paste** (not typed out
character by character) and the HUD closes promptly. `journalctl` should
show `VAD segment complete` + `streaming commit: ...` while recording and
a fast `dictation session stopping` -> `stopped` gap (well under a second)
on stop.

## Conventions

- Rust 2021, `anyhow` for error handling, `tracing` for logging
  (`RUST_LOG=saytype=info` in the unit).
- Code must be rustfmt-clean: run `cargo fmt` before committing; `cargo fmt --check` must exit 0 (default rustfmt, edition 2021, no repo config).
- Keep the doc comments on non-obvious invariants (several are hard-won; the
  `audio.rs`/`vad.rs`/`daemon.rs` headers explain why things are the way they are).
- The daemon (systemd unit) and the HUD extension (gnome-extensions) deploy
  separately. Keep the D-Bus API in sync between them when changing either
  side.
