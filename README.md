# saytype

Background speech-to-text dictation for GNOME.
Toggle it with a hotkey, speak naturally, and your words get typed into
whatever window has keyboard focus.
A focus-free HUD pill (a GNOME Shell extension) appears near the mouse
pointer while dictating and shows the running transcript.
There is no per-app integration: text is injected as synthesized key events
via ydotool, so it works in any application.

## How it works

Each dictation session runs a pipeline inside the `saytype` daemon:

    PipeWire mic capture -> Silero VAD -> sherpa-onnx ASR -> ydotool typing

- **Daemon** (`saytype`): a Rust binary running as a systemd user service.
  Owns the audio pipeline, the models, and the D-Bus service.
  ASR uses sherpa-onnx with three interchangeable backends, auto-detected
  from `models/`: NVIDIA Nemotron Speech Streaming EN 0.6B (preferred; truly
  streaming, live partials, native casing/punctuation, ~530k h training),
  streaming Zipformer (streaming fallback; all-caps output post-processed by
  an optional online punctuation model), and Moonshine v2 (batch per
  segment). Live partials power the real-time typing: text is typed into the
  target app word-by-word as it is recognized.
- **HUD** (`extension/saytype@saytype.local/`): a GNOME Shell extension that
  lives inside gnome-shell.
  It is a plain D-Bus client - no audio, no models.
  Because it is shell-stage artwork rather than a window, it never steals
  focus and behaves identically on X11 and Wayland.
  While recording it shows a dim overlay plus a pill (mic + accumulated
  transcript) that follows the pointer.
  The whole HUD - overlay, pill, and the mid-dictation erase/undo arrow
  keys - can be turned off from the settings window (see Model selection
  below); dictation keeps working with it off, words still land in the
  focused app.
- **IPC**: the session D-Bus bus.
  Bus name `io.saytype.Dictate`, path `/io/saytype/Dictate`, interface
  `io.saytype.Dictate1`.
  Methods `Toggle()` / `Stop()` / `EraseWord()` / `UndoErase()` /
  `GetState()` / `GetBackend()` / `GetAvailableBackends()` /
  `SetBackend(name)`; signals `StateChanged(String)`,
  `PartialTranscribed(String)` (live hypothesis, streaming backend only),
  `SegmentTranscribed(String)`, `TranscriptUpdated(String)` (the full
  visible transcript the HUD renders verbatim), and `BackendChanged(String)`.
  The daemon always emits the final `SegmentTranscribed` before
  `StateChanged("Idle")`, and every stage of the stop path is bounded, so
  that final signal always arrives (a wedged capture thread cannot hang the
  stop).

## Requirements

- GNOME 46 or 50 (X11 or Wayland)
- A microphone set as the default audio input (check with `wpctl status`)
- `ydotool` + `ydotoold` (installed by `scripts/setup-ydotool.sh`)
- Models in `models/` (downloaded by `scripts/download-models.sh`); the location can be overridden with the `SAYTYPE_MODELS_DIR` environment variable

## Install

```sh
scripts/setup-ydotool.sh          # one-time: apt ydotool, udev rule, ydotoold service
scripts/download-models.sh        # default stack into models/ (VAD + Nemotron streaming + punct)
                                  #   add --zipformer / --moonshine / --all for the other backends
scripts/install-user-service.sh   # release build, install binary + saytype-toggle, enable service
scripts/install-extension.sh      # install + enable the HUD extension
```

After `install-extension.sh`, restart the GNOME shell once so it loads the
extension: Alt+F2, type `r`, press Enter (X11), or log out and back in
(Wayland).

Bind the dictation hotkey in GNOME Settings -> Keyboard -> Custom Shortcuts
with the command `~/.local/bin/saytype-toggle`.

## Usage

- Hit the hotkey (or run `~/.local/bin/saytype-toggle`): the pill appears and
  dictation starts.
  Transcribed segments are typed into the focused app and accumulate in the
  pill.
- Hit the hotkey again - or click the pill - to stop.
- If the daemon is not running, the pill clicks are ignored; check
  `journalctl --user -u saytype`.

Offline model checks (16 kHz mono WAV, e.g. from `models/*/test_wavs/`):

```sh
saytype --transcribe <wav>
saytype --vad-test <wav>
```

## Recording mode (dual-track)

`saytype --record` captures **two audio tracks at once** - your microphone
and the desktop audio (the remote end of a call) - and writes a timestamped,
speaker-labeled transcript plus the raw audio. Nothing is ever typed into any
app; it is the mirror image of dictation. Useful for interviews, meetings, or
anyone-on-a-call where you want a written record of both sides.

```sh
saytype --record [--asr <sel>] [--out DIR] [--labels "MIC,REMOTE"]
                 [--mic NAME] [--desktop NAME] [--list-devices]
```

- Press Ctrl+C to stop. The transcript is rewritten after every utterance, so
  everything transcribed so far is always on disk.
- `--out DIR` (default `saytype-record-<timestamp>/`) receives `mic.wav`,
  `remote.wav` (16 kHz mono), `transcript.md`, and `transcript.json`.
- `--labels` names the two speakers in the transcript (default `You,Other`);
  the mic track is always the first label, the desktop-audio track the second.
- `--mic NAME` / `--desktop NAME` pin each track to a specific device (matched
  case-insensitively as a substring of the device name); `--list-devices`
  prints what's available and exits. Without them the system defaults are used.
- Speaker identity comes from the track, not from a diarization model, so
  labels are reliable; the only ambiguous case is simultaneous speech, which
  shows up as two overlapping timestamps.
- The desktop-audio track needs an audio output to exist (it captures the
  default sink, or the one you pick with `--desktop`); if none is configured,
  recording fails with a clear message.

## Model selection

All three ASR backends can coexist in `models/`; the daemon auto-detects
whatever is present and, with the default `auto` selection, picks Nemotron
streaming, then Zipformer streaming, then Moonshine (batch).
`scripts/download-models.sh` fetches only the default stack (Nemotron) by
default; add `--zipformer`, `--moonshine` or `--all` to fetch the other
backends.

The easiest way to pick the model is the settings window - open it from
the Extensions app, or run:

```sh
gnome-extensions prefs saytype@saytype.local
```

The **ASR model** dropdown lists only the backends actually installed
under `models/`. A switch applies immediately when idle and persists
across daemon restarts (`~/.config/saytype/config`); the daemon refuses
a switch while a dictation session is recording (stop it first). The same
window has a **HUD overlay** switch that turns the overlay, the pill, and
the erase/undo arrow keys off entirely (dictation keeps typing into the
focused app).

To force a backend from the service instead, add `--asr <name>` to
`ExecStart` in `~/.config/systemd/user/saytype.service` and run
`systemctl --user daemon-reload && systemctl --user restart saytype`:

- `auto` (default) - best available, in the order above
- `streaming` - best streaming backend (Nemotron, then Zipformer)
- `nemotron` / `zipformer` / `moonshine` - force that specific backend

Precedence at daemon start: an `--asr` flag beats the persisted settings
choice, which beats `auto`; if the persisted backend is no longer
installed, the daemon warns and falls back to `auto`.

The streaming backends (Nemotron, Zipformer) give live typing: words land
in the target app as they are recognized, and the HUD pill shows a live
partial. The offline backend (Moonshine) transcribes each finished
utterance in one pass - one typed chunk per utterance, no live partials.
Only these three dir layouts are auto-detected (detection lives in
`src/asr.rs`); other sherpa-onnx offline models (Whisper, Parakeet TDT,
Canary, SenseVoice, ...) are not picked up today.

## Development

```sh
cargo build --release        # binary at target/release/saytype
cargo test                   # unit tests (transcript incl. empty-final edge cases + mixed erase/undo order across the commit boundary + erase-boundary no-ops and shortening-final erase survival + position-tracking across a word-replacing final, injector incl. clipboard fallback + deferred-paste pipeline + leading-dash end-of-options typing, audio format conversion + malformed-rate resampling guard, VAD AudioRing + gated real-model Silero detection, ASR model detection + polish (incl. all-stripped-to-empty never invents text) + backend fallback + empty/short-input guard + real-model streaming round trip + real-audio OnlineRecognizer batch transcribe, ONNX envelope validation (all four protobuf wire types incl. fixed 32/64-bit, corrupt/truncated/over-long-varint model = clean re-download error, never a process abort) across VAD/ASR loads, daemon stable-target logic + toggle debounce + all three typing-mode injector sequences (live and final-only against a faked ydotool, incl. a dead-ydotool failure-resilience pass, Live-mode mid-dictation erase/undo editing the live buffer, and Deferred-mode undo of a partial erase before the final) + gated real-model streaming and batch pipeline tasks + engine lifecycle (idle no-ops, double-start guard, drain order, failed start leaves no capture thread and the engine stays usable), CLI --asr value parsing (incl. repeated-flag last-wins) + typing-mode flag parsing (incl. rejecting the mutually-exclusive --live-typing + --no-live-typing combination) + models-dir resolution precedence) + tests/cli.rs binary-level checks (wrong-rate/missing WAV rejected before any model load + CLI exit-code contract: misuse exits 2 incl. a missing/empty --asr value and contradictory typing-mode flags; repeated --asr flags are last-wins, not an error, --help exits 0, empty --paste-test exits 0 headlessly)
cargo fmt --check            # verify rustfmt-clean (run `cargo fmt` to fix)
cargo run                    # run the daemon manually (needs models/ + session bus)
journalctl --user -u saytype -f
gdbus monitor --session --dest io.saytype.Dictate --object-path /io/saytype/Dictate
```

After changing the extension, redeploy and restart the shell:

```sh
node --check extension/saytype@saytype.local/extension.js
node --check extension/saytype@saytype.local/prefs.js
scripts/install-extension.sh
```

Architecture, data flow, and hard-won gotchas live in `AGENTS.md`.
