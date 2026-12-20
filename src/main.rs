mod asr;
mod audio;
mod config;
mod daemon;
mod injector;
mod onnx;
mod record;
mod transcript;
mod vad;

#[cfg(test)]
mod testutil;

use std::path::{Path, PathBuf};

use anyhow::Context;

fn models_dir() -> PathBuf {
    // Documented override: point at a models dir outside the CWD/exe search
    // (e.g. a shared model cache used by several saytype installs).
    if let Ok(env) = std::env::var("SAYTYPE_MODELS_DIR") {
        return PathBuf::from(env);
    }
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.to_path_buf()));
    resolve_models_dir(cwd, exe_dir)
}

/// Decide where to look for models given the current working directory and
/// the directory containing the executable: a `models` dir in the CWD wins
/// over one next to the executable (running from a repo checkout must use
/// the repo's models even if an installed binary sits elsewhere), and with
/// neither present the literal relative path `models` is returned (resolved
/// against the CWD by the callers, erroring naturally if absent). Kept pure
/// (paths passed in, no env access) so the precedence contract is
/// unit-testable without mutating process-global CWD/exe state.
fn resolve_models_dir(cwd: Option<PathBuf>, exe_dir: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = cwd {
        let p = dir.join("models");
        if p.is_dir() {
            return p;
        }
    }
    if let Some(dir) = exe_dir {
        let p = dir.join("models");
        if p.is_dir() {
            return p;
        }
    }
    PathBuf::from("models")
}

fn init_logging() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime")
}

fn run_daemon(args: &[String]) {
    let (rest, cli_selection) = parse_asr_selection(args);
    let typing_mode = match parse_typing_mode(&rest) {
        Some(mode) => mode,
        None => {
            eprintln!("--live-typing and --no-live-typing are mutually exclusive");
            std::process::exit(2);
        }
    };
    let rest: Vec<String> = rest
        .into_iter()
        .filter(|a| a != "--live-typing" && a != "--no-live-typing")
        .collect();
    if !rest.is_empty() {
        eprintln!("daemon takes no positional arguments (got {:?})", rest[0]);
        std::process::exit(2);
    }
    let models = models_dir();
    let rt = runtime();
    rt.block_on(async move {
        init_logging();
        // Startup backend precedence: explicit --asr flag > the choice
        // persisted by the settings UI (~/.config/saytype/config) > auto.
        let config_selection = config::config_path().and_then(|p| config::load_backend(&p));
        let selection = resolve_startup_selection(&models, cli_selection, config_selection);
        // The enter-after-paste option is settings-UI-only (no CLI flag):
        // read the persisted choice, defaulting to off.
        let enter_after_paste = config::config_path()
            .map(|p| config::load_enter_after_paste(&p))
            .unwrap_or(false);
        if let Err(e) = daemon::run(&models, selection, typing_mode, enter_after_paste).await {
            tracing::error!("daemon failed: {e:?}");
            std::process::exit(1);
        }
    });
}

/// Resolve the backend the daemon starts with. An explicit `--asr` CLI
/// flag wins as-is (a missing model there is the documented hard error).
/// Otherwise the persisted config choice is used, with a graceful fallback
/// to Auto when the chosen backend's models are no longer installed - a
/// stale config line must not brick the daemon (and the settings UI can
/// then simply offer the installed backends again). A *corrupt* model is
/// a different matter: the presence scan passes, the load fails hard, and
/// that error is the intended one (never silently downgrade past a broken
/// download). With neither a flag nor a config choice: Auto.
fn resolve_startup_selection(
    models_dir: &Path,
    cli: Option<asr::BackendSelection>,
    config: Option<asr::BackendSelection>,
) -> asr::BackendSelection {
    use asr::BackendSelection as B;
    if let Some(sel) = cli {
        return sel;
    }
    let Some(sel) = config else {
        return B::Auto;
    };
    let installed = asr::available_backends(models_dir);
    let usable = match sel {
        // Auto's chain ends at whatever exists; if nothing does, the load
        // error is the right one (there is no fallback left either).
        B::Auto => true,
        B::Streaming => installed.contains(&B::Nemotron) || installed.contains(&B::Zipformer),
        other => installed.contains(&other),
    };
    if usable {
        sel
    } else {
        tracing::warn!(
            "configured backend {:?} is no longer installed under {:?}; falling back to auto",
            sel,
            models_dir
        );
        B::Auto
    }
}

/// Parse the typing-mode flags out of a daemon subcommand's remaining args
/// (after `--asr` has already been stripped by `parse_asr_selection`),
/// returning the mode and (via `retain`) removing the flags so leftover
/// positional-argument validation still works. Default: `Deferred` -
/// nothing is typed into the target app until the session stops, so
/// mid-dictation erase/undo never touches whatever real app has focus
/// while you are still speaking.
///
/// Returns `None` when both `--live-typing` and `--no-live-typing` are
/// present: they are mutually exclusive (the `--help` usage already shows
/// them as an either/or), and picking one silently would let a typo'd
/// command run in the wrong mode. The caller reports a usage error and
/// exits 2, matching the rest of the CLI's strict-misuse contract.
fn parse_typing_mode(args: &[String]) -> Option<daemon::TypingMode> {
    let live = args.iter().any(|a| a == "--live-typing");
    let final_only = args.iter().any(|a| a == "--no-live-typing");
    if live && final_only {
        None
    } else if live {
        Some(daemon::TypingMode::Live)
    } else if final_only {
        Some(daemon::TypingMode::FinalOnly)
    } else {
        Some(daemon::TypingMode::Deferred)
    }
}

/// Map a `--asr` value to its `BackendSelection`, or `None` for anything
/// not a recognized backend name. Delegates to the shared vocabulary
/// (`BackendSelection::from_name`, the same names the settings UI and the
/// persisted config use). Kept pure (no exit) so the value-mapping contract
/// is unit-testable; the invalid-value error handling (message + exit)
/// lives in `parse_asr_selection`, its only caller.
fn parse_asr_value(value: &str) -> Option<asr::BackendSelection> {
    asr::BackendSelection::from_name(value)
}

/// Parse `--asr <auto|streaming|nemotron|zipformer|moonshine>` out of a
/// subcommand's args, returning the remaining positional args and the
/// selection (`None` when the flag is absent - the daemon resolves that
/// against the persisted config in `resolve_startup_selection`; the offline
/// checks just default to auto).
fn parse_asr_selection(args: &[String]) -> (Vec<String>, Option<asr::BackendSelection>) {
    let mut rest = Vec::new();
    let mut selection = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--asr" {
            i += 1;
            selection = match args.get(i).map(String::as_str).and_then(parse_asr_value) {
                Some(sel) => Some(sel),
                None => {
                    eprintln!("--asr expects auto, streaming, nemotron, zipformer, or moonshine");
                    std::process::exit(2);
                }
            };
        } else {
            rest.push(args[i].clone());
        }
        i += 1;
    }
    (rest, selection)
}

/// Offline ASR check: `saytype --transcribe [--asr <sel>] <file.wav>` (16 kHz
/// mono). The WAV is read and validated (exists, 16 kHz) before the model
/// loads, so a bad input fails in milliseconds instead of after a multi-second
/// model load.
fn run_transcribe(args: &[String]) {
    let (rest, selection) = parse_asr_selection(args);
    // Offline checks are explicit developer commands: no flag means auto
    // (the persisted UI choice belongs to the daemon, see
    // resolve_startup_selection).
    let selection = selection.unwrap_or(asr::BackendSelection::Auto);
    if rest.is_empty() {
        eprintln!(
            "usage: saytype --transcribe [--asr auto|streaming|zipformer|moonshine] <file.wav>"
        );
        std::process::exit(2);
    }
    let path = rest[0].clone();
    let models = models_dir();
    let rt = runtime();
    let res = rt.block_on(async move {
        init_logging();
        let out = tokio::task::spawn_blocking(move || {
            // Fail fast on unreadable/wrong-rate input, before spending
            // seconds loading the model for a WAV that would be rejected.
            let wave = sherpa_onnx::Wave::read(&path)
                .with_context(|| format!("cannot read WAV {path:?}"))?;
            anyhow::ensure!(
                wave.sample_rate() == 16000,
                "expected a 16 kHz WAV, got {} Hz",
                wave.sample_rate()
            );
            let samples = wave.samples().to_vec();
            let asr = asr::Asr::new(&models, 4, selection)?;
            let (text, elapsed) = asr.transcribe(&samples);
            Ok::<_, anyhow::Error>((text, elapsed, samples.len()))
        })
        .await
        .expect("transcribe task panicked")?;
        let (text, elapsed, n) = out;
        println!("samples: {n} ({:.2}s)", n as f32 / 16000.0);
        println!("latency: {elapsed:?}");
        println!("text: {text}");
        Ok::<(), anyhow::Error>(())
    });
    if let Err(e) = res {
        eprintln!("transcribe failed: {e:?}");
        std::process::exit(1);
    }
}

/// Offline VAD check: `saytype --vad-test <file.wav>` (16 kHz mono). The WAV
/// is read and validated (exists, 16 kHz) before the VAD model loads.
fn run_vad_test(args: &[String]) {
    if args.is_empty() {
        eprintln!("usage: saytype --vad-test <file.wav>");
        std::process::exit(2);
    }
    let path = args[0].clone();
    let models = models_dir();
    let rt = runtime();
    let res = rt.block_on(async move {
        init_logging();
        let cfg = vad::VadConfig::from_models_dir(&models);
        let (n_seg, total, n) = tokio::task::spawn_blocking(move || {
            // Fail fast on unreadable/wrong-rate input, before loading the
            // VAD model for a WAV that would be rejected.
            let wave = sherpa_onnx::Wave::read(&path)
                .with_context(|| format!("cannot read WAV {path:?}"))?;
            anyhow::ensure!(
                wave.sample_rate() == 16000,
                "expected a 16 kHz WAV, got {} Hz",
                wave.sample_rate()
            );
            vad::check_model_file(std::path::Path::new(&cfg.model_path))?;
            let vad = vad::Vad::new(&cfg)?;
            let samples = wave.samples();
            let mut n_seg = 0usize;
            let mut total = 0usize;
            for chunk in samples.chunks(512) {
                vad.feed(chunk);
                while let Some((seg, _)) = vad.take_segment() {
                    n_seg += 1;
                    total += seg.len();
                    println!("segment {n_seg}: {:.2}s", seg.len() as f32 / 16000.0);
                }
            }
            vad.flush();
            while let Some((seg, _)) = vad.take_segment() {
                n_seg += 1;
                total += seg.len();
                println!(
                    "segment {n_seg}: {:.2}s (flushed)",
                    seg.len() as f32 / 16000.0
                );
            }
            Ok::<_, anyhow::Error>((n_seg, total, samples.len()))
        })
        .await
        .expect("vad test task panicked")?;
        println!(
            "total: {n_seg} segments, {:.2}s of speech in {:.2}s of audio",
            total as f32 / 16000.0,
            n as f32 / 16000.0
        );
        Ok::<(), anyhow::Error>(())
    });
    if let Err(e) = res {
        eprintln!("vad test failed: {e:?}");
        std::process::exit(1);
    }
}

/// Commit every finalized VAD segment through the streaming session,
/// printing the final text and how it differs from the last partial.
fn drain_commits(
    vad: &vad::Vad,
    session: &asr::StreamingSession,
    last_partial: &mut String,
    n_commits: &mut usize,
) {
    // Same blip filter the daemon uses (~100 ms).
    while let Some((seg, _)) = vad.take_segment() {
        if seg.len() < audio::SAMPLE_RATE as usize / 10 {
            continue;
        }
        let text = session.commit();
        if text.is_empty() {
            continue;
        }
        *n_commits += 1;
        let note = if *last_partial == text {
            "final == last partial".to_string()
        } else {
            format!("last partial was {:?}", last_partial)
        };
        println!("[final] {text}   ({note})");
        last_partial.clear();
    }
}

/// Offline injector check: `saytype --paste-test "<text>"`. Exercises the
/// exact real subprocess chain `injector::paste_text` uses (clipboard set
/// via `xclip`/`wl-copy`, then `ydotool key ctrl+v`) in the real tokio
/// runtime, timed - a direct regression check for a real bug where `xclip`
/// hung under the daemon's actual process context (not reproducible
/// testing `xclip` standalone from an interactive shell) until
/// `run_with_stdin` stopped waiting for it to fully exit.
fn run_paste_test(args: &[String]) {
    // Optional `--enter`: also send Return after the paste, mirroring the
    // daemon's enter-after-paste option (a manual end-to-end check of it).
    let enter = args.iter().any(|a| a == "--enter");
    let args: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| *a != "--enter")
        .collect();
    if args.is_empty() {
        eprintln!("usage: saytype --paste-test \"<text>\" [--enter]");
        std::process::exit(2);
    }
    let text = args.join(" ");
    let rt = runtime();
    rt.block_on(async move {
        init_logging();
        let start = std::time::Instant::now();
        match injector::paste_text(&text, enter).await {
            Ok(()) => println!("paste_text OK in {:?}", start.elapsed()),
            Err(e) => {
                eprintln!("paste_text FAILED in {:?}: {e}", start.elapsed());
                std::process::exit(1);
            }
        }
    });
}

/// Offline streaming check: `saytype --stream-test [--asr streaming] <file.wav>`
/// (16 kHz mono). Replays the file headlessly through the same pieces the
/// live pipeline uses - a VAD for commit boundaries and one continuous
/// streaming session - printing each changed partial and each committed
/// final, plus decode-cost stats. This is the regression harness for the
/// streaming path (what `--transcribe` is for the batch path). The WAV is
/// read and validated (exists, 16 kHz) before the models load.
fn run_stream_test(args: &[String]) {
    let (rest, selection) = parse_asr_selection(args);
    // Same as --transcribe: offline check, no flag means auto.
    let selection = selection.unwrap_or(asr::BackendSelection::Auto);
    if rest.is_empty() {
        eprintln!("usage: saytype --stream-test [--asr streaming] <file.wav>");
        std::process::exit(2);
    }
    let path = rest[0].clone();
    let models = models_dir();
    let rt = runtime();
    let res = rt.block_on(async move {
        init_logging();
        tokio::task::spawn_blocking(move || {
            // Fail fast on unreadable/wrong-rate input, before spending
            // seconds loading the models for a WAV that would be rejected.
            let wave = sherpa_onnx::Wave::read(&path)
                .with_context(|| format!("cannot read WAV {path:?}"))?;
            anyhow::ensure!(
                wave.sample_rate() == 16000,
                "expected a 16 kHz WAV, got {} Hz",
                wave.sample_rate()
            );
            let samples = wave.samples().to_vec();
            let rate = 16000usize;

            let model = asr::Asr::new(&models, 4, selection)?;
            let Some(session) = model.streaming_session() else {
                anyhow::bail!("streaming backend required (pass --asr streaming)");
            };
            let vad = vad::Vad::new(&vad::VadConfig::from_models_dir(&models))?;

            let mut last_partial = String::new();
            let mut n_partials = 0usize;
            let mut n_commits = 0usize;
            let mut decode = std::time::Duration::ZERO;

            // 512 samples = 32 ms, the VAD's window.
            for (idx, chunk) in samples.chunks(512).enumerate() {
                vad.feed(chunk);
                let t = std::time::Instant::now();
                session.feed(chunk);
                decode += t.elapsed();

                drain_commits(&vad, &session, &mut last_partial, &mut n_commits);

                let partial = session.partial();
                if partial != last_partial {
                    n_partials += 1;
                    let t_sec = (idx + 1) as f32 * 512.0 / rate as f32;
                    println!("[partial {t_sec:7.2}s] {partial}");
                    last_partial = partial;
                }
            }
            // Session end: flush trailing speech, like the live pipeline.
            vad.flush();
            drain_commits(&vad, &session, &mut last_partial, &mut n_commits);

            let audio_secs = samples.len() as f32 / rate as f32;
            let rtf = decode.as_secs_f32() / audio_secs.max(f32::EPSILON);
            println!("---");
            println!(
                "audio {:.2}s | commits {n_commits} | partials {n_partials} | decode {decode:?} (RTF {rtf:.3}) | backend {:?}",
                audio_secs,
                model.kind()
            );
            Ok::<(), anyhow::Error>(())
        })
        .await
        .expect("stream test task panicked")?;
        Ok::<(), anyhow::Error>(())
    });
    if let Err(e) = res {
        eprintln!("stream test failed: {e:?}");
        std::process::exit(1);
    }
}

/// Recording mode: `saytype --record [--asr <sel>] [--out DIR] [--labels
/// MIC,REMOTE] [--mic NAME] [--desktop NAME] [--list-devices]`. Captures the
/// mic and the desktop audio as two separate tracks, transcribes both with
/// per-track VAD segmentation, and writes a timestamped, speaker-labeled
/// transcript (plus the raw WAVs) to the output directory. Runs until Ctrl+C.
/// Nothing is ever typed into any app.
///
/// `--mic`/`--desktop` pin each track to a specific device (by name); without
/// them the system defaults are used. `--list-devices` prints the available
/// mics/speakers and exits without recording.
fn run_record(args: &[String]) {
    let (rest, selection) = parse_asr_selection(args);
    // Offline-style command: no flag means auto (the persisted daemon choice
    // belongs to the daemon, like --transcribe/--stream-test).
    let selection = selection.unwrap_or(asr::BackendSelection::Auto);
    let mut out: Option<PathBuf> = None;
    let mut labels: Option<(String, String)> = None;
    let mut list_devices = false;
    let mut mic_query: Option<String> = None;
    let mut desktop_query: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--out" => {
                i += 1;
                match rest.get(i) {
                    Some(v) if !v.is_empty() && !v.starts_with("--") => {
                        out = Some(PathBuf::from(v))
                    }
                    _ => {
                        eprintln!("--out expects a directory");
                        std::process::exit(2);
                    }
                }
            }
            "--labels" => {
                i += 1;
                match rest.get(i) {
                    Some(v) if !v.starts_with("--") => match parse_labels(v) {
                        Some(pair) => labels = Some(pair),
                        None => {
                            eprintln!("--labels expects \"MIC,REMOTE\" (both non-empty)");
                            std::process::exit(2);
                        }
                    },
                    _ => {
                        eprintln!("--labels expects \"MIC,REMOTE\"");
                        std::process::exit(2);
                    }
                }
            }
            "--mic" => {
                i += 1;
                match rest.get(i) {
                    Some(v) if !v.is_empty() && !v.starts_with("--") => mic_query = Some(v.clone()),
                    _ => {
                        eprintln!("--mic expects a device name");
                        std::process::exit(2);
                    }
                }
            }
            "--desktop" => {
                i += 1;
                match rest.get(i) {
                    Some(v) if !v.is_empty() && !v.starts_with("--") => {
                        desktop_query = Some(v.clone())
                    }
                    _ => {
                        eprintln!("--desktop expects a device name");
                        std::process::exit(2);
                    }
                }
            }
            "--list-devices" => list_devices = true,
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    if !positional.is_empty() {
        eprintln!(
            "--record takes no positional arguments (got {:?})",
            positional[0]
        );
        std::process::exit(2);
    }

    // --list-devices: print the available mics/speakers and exit (no recording).
    if list_devices {
        print_device_list();
        return;
    }

    // Resolve any --mic/--desktop selection to PipeWire node ids. A bad or
    // ambiguous name is a usage error (exit 2) before any capture starts.
    let mut mic_node = None;
    let mut remote_node = None;
    if mic_query.is_some() || desktop_query.is_some() {
        match audio::list_audio_devices() {
            Ok((sources, sinks)) => {
                if let Some(q) = &mic_query {
                    mic_node = Some(match audio::resolve_device(q, &sources) {
                        Ok(id) => id,
                        Err(e) => {
                            eprintln!("{e}");
                            std::process::exit(2);
                        }
                    });
                }
                if let Some(q) = &desktop_query {
                    remote_node = Some(match audio::resolve_device(q, &sinks) {
                        Ok(id) => id,
                        Err(e) => {
                            eprintln!("{e}");
                            std::process::exit(2);
                        }
                    });
                }
            }
            Err(e) => {
                eprintln!("cannot list audio devices: {e}");
                std::process::exit(1);
            }
        }
    }

    let out =
        out.unwrap_or_else(|| PathBuf::from(format!("saytype-record-{}", record::dir_timestamp())));
    let (mic_label, remote_label) =
        labels.unwrap_or_else(|| ("You".to_string(), "Other".to_string()));
    let models = models_dir();
    let rt = runtime();
    rt.block_on(async move {
        init_logging();
        let opts = record::RecordOptions {
            out_dir: out,
            mic_label,
            remote_label,
            mic_node,
            remote_node,
        };
        if let Err(e) = record::run(&models, selection, &opts).await {
            eprintln!("record failed: {e:#}");
            std::process::exit(1);
        }
    });
}

/// Print the available microphones and speakers (for `--list-devices`).
fn print_device_list() {
    match audio::list_audio_devices() {
        Ok((sources, sinks)) => {
            println!("Microphones (use with --mic):");
            if sources.is_empty() {
                println!("  (none found)");
            }
            for d in &sources {
                println!("  - {}", d.description);
            }
            println!();
            println!("Speakers / desktop audio (use with --desktop):");
            if sinks.is_empty() {
                println!("  (none found)");
            }
            for d in &sinks {
                println!("  - {}", d.description);
            }
        }
        Err(e) => {
            eprintln!("could not list audio devices: {e}");
            std::process::exit(1);
        }
    }
}

/// Parse a `"MIC,REMOTE"` label pair: exactly two non-empty, trimmed parts.
fn parse_labels(value: &str) -> Option<(String, String)> {
    let (mic, remote) = value.split_once(',')?;
    let mic = mic.trim();
    let remote = remote.trim();
    if mic.is_empty() || remote.is_empty() || remote.contains(',') {
        return None;
    }
    Some((mic.to_string(), remote.to_string()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--transcribe") => run_transcribe(&args[2..]),
        Some("--vad-test") => run_vad_test(&args[2..]),
        Some("--stream-test") => run_stream_test(&args[2..]),
        Some("--paste-test") => run_paste_test(&args[2..]),
        Some("--record") => run_record(&args[2..]),
        Some("--help") | Some("-h") => {
            println!(
                "saytype - background speech-to-text dictation daemon\n\n\
                   usage:\n  \
                   saytype [--asr <sel>] [--live-typing | --no-live-typing]\n  \
                   \t                run the D-Bus daemon (systemd user service)\n  \
                   saytype --transcribe [--asr <sel>] <wav>\n  \
                   \t                  offline ASR check (16 kHz mono WAV)\n  \
                   saytype --vad-test <wav>         offline VAD check (16 kHz mono WAV)\n  \
                    saytype --stream-test [--asr streaming] <wav>\n  \
                    \t                  offline streaming replay: partials + committed finals\n  \
                    saytype --paste-test <text>\n  \
                    \t                  offline injector check: clipboard set + ydotool paste\n  \
                    saytype --record [--asr <sel>] [--out DIR]\n  \
                    \t               [--labels \"MIC,REMOTE\"] [--mic NAME]\n  \
                    \t               [--desktop NAME] [--list-devices]\n  \
                    \t                  record mic + desktop audio as two tracks, transcribe\n  \
                    \t                  both, write a timestamped speaker-labeled transcript\n  \
                    \t                  (Ctrl+C to stop; nothing is typed into any app)\n  \
                    \t                  --mic/--desktop pick the devices (substring of the\n  \
                    \t                  name); --list-devices shows what is available\n\n\
                    <sel> = auto | streaming | nemotron | zipformer | moonshine\n  \
                    \t      auto = best available (nemotron > zipformer > moonshine)\n  \
                    \t      streaming = best streaming backend (nemotron > zipformer)\n  \
                    \t      the daemon without --asr also reads the model chosen in\n  \
                    \t      the HUD preferences (~/.config/saytype/config), else auto\n\n\
                    typing mode (default: deferred - nothing is typed into the target\n  \
                    app until the session stops; erase/undo only affect the HUD while\n  \
                    recording, so they never touch a real app's live buffer):\n  \
                    --live-typing      type partials live as they stabilize (mvp2\n  \
                    \t\t\t   behavior); erase/undo edit the live-typed buffer too\n  \
                    --no-live-typing   type only committed finals, immediately, one\n  \
                    \t\t\t   chunk per utterance (MVP1 behavior); erase/undo edit\n  \
                    \t\t\t   the live-typed buffer too"
            );
        }
        // Daemon with a flag: `saytype --asr <sel>`.
        Some(flag) if flag.starts_with("--") => run_daemon(&args[1..]),
        Some(other) => {
            eprintln!("unknown argument: {other}. See `saytype --help`.");
            std::process::exit(2);
        }
        None => run_daemon(&args[1..]),
    }
}

#[cfg(test)]
mod record_label_tests {
    use super::*;

    #[test]
    fn parses_a_valid_pair_and_trims() {
        assert_eq!(
            parse_labels("You,Interviewer"),
            Some(("You".to_string(), "Interviewer".to_string()))
        );
        assert_eq!(
            parse_labels("  Me ,  Them  "),
            Some(("Me".to_string(), "Them".to_string()))
        );
    }

    #[test]
    fn rejects_malformed_pairs() {
        // No comma, empty parts, and more than two parts are all invalid.
        assert_eq!(parse_labels("onlyone"), None);
        assert_eq!(parse_labels("a,"), None);
        assert_eq!(parse_labels(",b"), None);
        assert_eq!(parse_labels(","), None);
        assert_eq!(parse_labels("a,b,c"), None);
        assert_eq!(parse_labels(""), None);
    }
}

#[cfg(test)]
mod typing_mode_tests {
    use super::*;

    #[test]
    fn defaults_to_deferred() {
        let args: Vec<String> = vec![];
        assert_eq!(parse_typing_mode(&args), Some(daemon::TypingMode::Deferred));
    }

    #[test]
    fn live_typing_flag_selects_live() {
        let args: Vec<String> = vec!["--live-typing".to_string()];
        assert_eq!(parse_typing_mode(&args), Some(daemon::TypingMode::Live));
    }

    #[test]
    fn no_live_typing_flag_selects_final_only() {
        let args: Vec<String> = vec!["--no-live-typing".to_string()];
        assert_eq!(
            parse_typing_mode(&args),
            Some(daemon::TypingMode::FinalOnly)
        );
    }

    #[test]
    fn both_typing_mode_flags_are_a_usage_error() {
        // The two flags are mutually exclusive: passing both is a typo, not
        // an ambiguous-but-valid command, so it must be reported (None) and
        // never silently resolved to one of the modes.
        let both: Vec<String> = vec!["--live-typing".to_string(), "--no-live-typing".to_string()];
        assert_eq!(parse_typing_mode(&both), None);
        let reversed: Vec<String> =
            vec!["--no-live-typing".to_string(), "--live-typing".to_string()];
        assert_eq!(parse_typing_mode(&reversed), None);
        // A duplicated single flag is not contradictory: it still selects.
        let dup: Vec<String> = vec!["--live-typing".to_string(), "--live-typing".to_string()];
        assert_eq!(parse_typing_mode(&dup), Some(daemon::TypingMode::Live));
    }
}

#[cfg(test)]
mod models_dir_tests {
    use super::*;
    use std::fs;

    #[test]
    fn cwd_models_dir_wins_when_present() {
        let tmp = tempfile::tempdir().unwrap();
        fs::create_dir(tmp.path().join("models")).unwrap();
        let got = resolve_models_dir(Some(tmp.path().to_path_buf()), None);
        assert_eq!(got, tmp.path().join("models"));
    }

    #[test]
    fn exe_models_dir_used_when_cwd_has_no_models() {
        let tmp = tempfile::tempdir().unwrap();
        // CWD exists but has no models/ subdir - must fall through to the exe dir.
        let cwd = tmp.path().to_path_buf();
        let exe = tempfile::tempdir().unwrap();
        fs::create_dir(exe.path().join("models")).unwrap();
        let got = resolve_models_dir(Some(cwd), Some(exe.path().to_path_buf()));
        assert_eq!(got, exe.path().join("models"));
    }

    #[test]
    fn cwd_models_dir_takes_precedence_over_exe() {
        let cwd = tempfile::tempdir().unwrap();
        fs::create_dir(cwd.path().join("models")).unwrap();
        let exe = tempfile::tempdir().unwrap();
        fs::create_dir(exe.path().join("models")).unwrap();
        let got = resolve_models_dir(
            Some(cwd.path().to_path_buf()),
            Some(exe.path().to_path_buf()),
        );
        assert_eq!(got, cwd.path().join("models"));
    }

    #[test]
    fn falls_back_to_literal_models_when_neither_exists() {
        let empty = tempfile::tempdir().unwrap();
        // CWD present without models/, exe dir missing entirely.
        let got = resolve_models_dir(Some(empty.path().to_path_buf()), None);
        assert_eq!(got, PathBuf::from("models"));
        // Both inputs missing (env read failures) fall back the same way.
        assert_eq!(resolve_models_dir(None, None), PathBuf::from("models"));
    }
}

#[cfg(test)]
mod asr_selection_tests {
    use super::*;

    #[test]
    fn parse_asr_value_maps_all_valid_backends() {
        assert_eq!(
            parse_asr_value("streaming"),
            Some(asr::BackendSelection::Streaming)
        );
        assert_eq!(
            parse_asr_value("nemotron"),
            Some(asr::BackendSelection::Nemotron)
        );
        assert_eq!(
            parse_asr_value("zipformer"),
            Some(asr::BackendSelection::Zipformer)
        );
        assert_eq!(
            parse_asr_value("moonshine"),
            Some(asr::BackendSelection::Moonshine)
        );
        assert_eq!(parse_asr_value("auto"), Some(asr::BackendSelection::Auto));
    }

    #[test]
    fn parse_asr_value_rejects_unknown_and_malformed_values() {
        for bad in [
            "",
            "STREAMING",
            "auto ",
            " streaming",
            "Nemotron",
            "vad",
            "auto/streaming",
        ] {
            assert_eq!(
                parse_asr_value(bad),
                None,
                "expected {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn parse_asr_selection_extracts_selection_and_keeps_positionals() {
        let args: Vec<String> = vec!["--asr".into(), "streaming".into(), "file.wav".into()];
        let (rest, selection) = parse_asr_selection(&args);
        assert_eq!(selection, Some(asr::BackendSelection::Streaming));
        assert_eq!(rest, vec!["file.wav".to_string()]);
    }

    #[test]
    fn parse_asr_selection_is_none_when_flag_absent() {
        // The daemon resolves None against the persisted config (and then
        // auto); the offline checks default to auto. Parsing itself must
        // not bake in either default.
        let (rest, selection) = parse_asr_selection(&[]);
        assert_eq!(selection, None);
        assert!(rest.is_empty());
    }

    #[test]
    fn parse_asr_selection_repeated_flags_are_last_wins() {
        // A repeated `--asr` flag is accepted, and the last occurrence's value
        // decides (not the first, not "any valid one") - both orders pinned so
        // a future refactor cannot silently flip the precedence.
        let args: Vec<String> = vec![
            "--asr".into(),
            "auto".into(),
            "--asr".into(),
            "moonshine".into(),
            "file.wav".into(),
        ];
        let (rest, selection) = parse_asr_selection(&args);
        assert_eq!(selection, Some(asr::BackendSelection::Moonshine));
        assert_eq!(rest, vec!["file.wav".to_string()]);

        let args: Vec<String> = vec![
            "--asr".into(),
            "moonshine".into(),
            "--asr".into(),
            "auto".into(),
            "file.wav".into(),
        ];
        let (rest, selection) = parse_asr_selection(&args);
        assert_eq!(selection, Some(asr::BackendSelection::Auto));
        assert_eq!(rest, vec!["file.wav".to_string()]);
    }
}

#[cfg(test)]
mod startup_selection_tests {
    use super::*;
    use std::fs;

    /// Create a models dir populated with fake (empty-file) model sets for
    /// the named backends ("nemotron"/"zipformer"/"moonshine"). The
    /// detection helpers only check filenames, so no real models needed.
    fn fake_models(dirs: &[&str]) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        for name in dirs {
            let dir = match *name {
                "nemotron" => tmp
                    .path()
                    .join("sherpa-onnx-nemotron-speech-streaming-en-0.6b"),
                "zipformer" => tmp
                    .path()
                    .join("sherpa-onnx-streaming-zipformer-en-2023-06-26"),
                "moonshine" => tmp.path().join("sherpa-onnx-moonshine-tiny-en"),
                other => panic!("unknown fake backend {other}"),
            };
            fs::create_dir_all(&dir).unwrap();
            let files: &[&str] = match *name {
                "nemotron" => &[
                    "encoder.int8.onnx",
                    "decoder.int8.onnx",
                    "joiner.int8.onnx",
                    "tokens.txt",
                ],
                "zipformer" => &[
                    "encoder-epoch-99-avg-1.onnx",
                    "decoder-epoch-99-avg-1.onnx",
                    "joiner-epoch-99-avg-1.onnx",
                    "tokens.txt",
                ],
                _ => &[
                    "encoder_model.ort",
                    "decoder_model_merged.ort",
                    "tokens.txt",
                ],
            };
            for f in files {
                fs::write(dir.join(f), b"").unwrap();
            }
        }
        tmp
    }

    use asr::BackendSelection as B;

    #[test]
    fn cli_flag_wins_over_config() {
        // The flag is explicit, on-purpose intent: it is honored even when
        // the config disagrees (and even when the flag's model is missing -
        // that is the documented hard error, not a silent fallback).
        let models = fake_models(&["nemotron"]);
        let got = resolve_startup_selection(models.path(), Some(B::Zipformer), Some(B::Moonshine));
        assert_eq!(got, B::Zipformer);
        let got = resolve_startup_selection(models.path(), Some(B::Auto), None);
        assert_eq!(got, B::Auto);
    }

    #[test]
    fn config_choice_is_used_when_installed() {
        let models = fake_models(&["nemotron", "moonshine"]);
        assert_eq!(
            resolve_startup_selection(models.path(), None, Some(B::Nemotron)),
            B::Nemotron
        );
        assert_eq!(
            resolve_startup_selection(models.path(), None, Some(B::Moonshine)),
            B::Moonshine
        );
        // Auto/Streaming pass through (their chains self-resolve at load).
        assert_eq!(
            resolve_startup_selection(models.path(), None, Some(B::Streaming)),
            B::Streaming
        );
        assert_eq!(
            resolve_startup_selection(models.path(), None, Some(B::Auto)),
            B::Auto
        );
    }

    #[test]
    fn config_choice_missing_from_models_falls_back_to_auto() {
        // The chosen backend's dir was removed: the daemon must still
        // start (on auto), not brick on a stale config line.
        let models = fake_models(&["nemotron"]);
        assert_eq!(
            resolve_startup_selection(models.path(), None, Some(B::Moonshine)),
            B::Auto
        );
        // Streaming with no streaming model installed also falls back
        // (its chain would dead-end).
        let only_ms = fake_models(&["moonshine"]);
        assert_eq!(
            resolve_startup_selection(only_ms.path(), None, Some(B::Streaming)),
            B::Auto
        );
    }

    #[test]
    fn no_flag_no_config_is_auto() {
        let models = fake_models(&[]);
        assert_eq!(
            resolve_startup_selection(models.path(), None, None),
            B::Auto
        );
        // Auto survives an empty models dir too: the load error from
        // Engine::load is the right one, not a resolution fallback.
    }
}
