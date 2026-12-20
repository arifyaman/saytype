//! D-Bus service and dictation engine.
//!
//! State machine: Idle <-> Recording.
//!
//! While Recording, one of two pipelines runs depending on the active ASR
//! backend:
//!
//! - **Streaming** (Zipformer, mvp2 default):
//!   PipeWire thread -> frames -> stream task (VAD + one continuous
//!   OnlineStream) -> AsrOutput channel -> injector task (single consumer,
//!   ydotool). The VAD only supplies commit boundaries: a finalized segment
//!   (0.8 s pause) finalizes the current utterance; live partials are
//!   emitted on a fixed tick.
//! - **Batch** (Moonshine):
//!   PipeWire thread -> frames -> VAD task (ring-padded segments) -> ASR
//!   task -> AsrOutput channel -> injector task. No partials.
//!
//! The injector owns the session's `Transcript` (see `transcript.rs`), the
//! single source of truth for what the target buffer holds and what the HUD
//! shows. Mid-dictation word erase/undo arrives as `EraseWord()` / `UndoErase()`
//! D-Bus calls (mouse buttons), is forwarded through the engine to the
//! injector, and both the typed buffer and the `TranscriptUpdated` signal
//! follow the transcript.
//!
//! All state/signal transitions are reported to D-Bus through `EngineEvent`s,
//! pumped by the daemon task that owns the `SignalContext`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::{mpsc, oneshot};
use zbus::{interface, SignalContext};

use crate::asr::{Asr, AsrKind, BackendSelection};
use crate::audio::{self, CaptureHandle};
use crate::config;
use crate::injector;
use crate::transcript::Transcript;
use crate::vad::{AudioRing, Vad, VadConfig, POST_PAD_MS, PRE_PAD_MS};

pub const BUS_NAME: &str = "io.saytype.Dictate";
pub const OBJECT_PATH: &str = "/io/saytype/Dictate";
pub const INTERFACE_NAME: &str = "io.saytype.Dictate1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineEvent {
    StateChanged(String),
    /// Live partial hypothesis for the utterance in progress (streaming
    /// backend only; replaced by the next partial, superseded by the final).
    PartialTranscribed(String),
    /// Final text for a committed utterance.
    SegmentTranscribed(String),
    /// The full visible transcript (committed finals plus the live partial,
    /// mid-dictation erasures applied) that the HUD shows verbatim.
    TranscriptUpdated(String),
    /// The ASR backend selection changed (a `SetBackend` D-Bus call from
    /// the settings UI succeeded). Carries the new selection name.
    BackendChanged(String),
}

/// Text produced by the ASR half of the pipeline, consumed by the injector.
/// `Partial` is a live hypothesis (revised by later partials and superseded
/// by the `Final`); `Final` is the committed text for one utterance.
#[derive(Debug, Clone)]
pub enum AsrOutput {
    Partial(String),
    Final(String),
}

/// What the injector consumes: ASR outputs from the pipeline plus user
/// commands (mouse-button erase/undo) forwarded by the engine. One channel
/// keeps the ordering between typed text and edits strictly serialized.
#[derive(Debug)]
enum InjectorInput {
    Asr(AsrOutput),
    /// Erase the last visible word (left mouse press while recording).
    Erase,
    /// Restore the last erased word (right mouse press while recording).
    Undo,
}

/// Commands sent from the D-Bus methods to the engine loop. Not `Clone`/
/// `Copy` since `SetBackend` carries a single-use reply sender.
#[derive(Debug)]
pub enum EngineCmd {
    Toggle,
    Stop,
    Erase,
    Undo,
    /// Switch the ASR backend (settings UI model picker). The engine loop
    /// answers via `reply` once the swap is done or failed, so the D-Bus
    /// caller gets the outcome synchronously. A switch while recording is
    /// rejected here (never queued): the running pipeline holds the current
    /// model and its decode state.
    SetBackend {
        selection: BackendSelection,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Toggle the "press Enter after the deferred stop paste" option
    /// (settings UI). The engine loop publishes it to [`SharedState`] (so
    /// the D-Bus getter and every session's injector see it) and persists
    /// it. No reply: the only failure mode is a failed persist, which is
    /// logged, never fatal - same contract as the backend persist.
    SetEnterAfterPaste(bool),
}

/// State shared between the D-Bus interface and the engine loop: the
/// current backend selection (what `GetBackend` reports), whether a
/// session is recording (what `GetState` reports), and the enter-after-
/// paste option (what `GetEnterAfterPaste` reports and the injector reads
/// at paste time). The engine loop is the only writer; the D-Bus methods
/// only read, so these getters never need an engine round-trip (and never
/// block behind a long `stop()` drain).
#[derive(Debug)]
pub struct SharedState {
    selection: Mutex<BackendSelection>,
    recording: AtomicBool,
    /// `Arc` so the engine (and thus each session's injector task) shares
    /// the one flag the D-Bus setter writes. The injector reads it when
    /// the session's transcript is pasted, so a change mid-session applies
    /// to that session's stop paste too.
    enter_after_paste: Arc<AtomicBool>,
}

impl SharedState {
    pub fn new(selection: BackendSelection) -> Self {
        Self {
            selection: Mutex::new(selection),
            recording: AtomicBool::new(false),
            enter_after_paste: Arc::new(AtomicBool::new(false)),
        }
    }

    /// A clone of the shared enter-after-paste flag (see the field doc).
    pub fn enter_after_paste(&self) -> Arc<AtomicBool> {
        self.enter_after_paste.clone()
    }
}

/// Minimum gap between two accepted `Toggle()` calls. GNOME custom
/// shortcuts fire again on X11 key auto-repeat if the hotkey is held even
/// slightly past the initial repeat delay - each repeat spawns a whole new
/// `saytype-toggle` process and D-Bus call, which without this guard could
/// flood the engine with a burst of toggles (observed: 8 calls in ~4s from
/// a single physical press) that flip Recording/Idle repeatedly and can
/// land back on the wrong state - looking like "the HUD doesn't close".
/// A human deliberately toggling twice is essentially never this fast; a
/// hardware auto-repeat burst is always this fast. Debouncing here (at the
/// D-Bus method, closest to the input source) rejects repeats before they
/// ever reach the engine queue, regardless of what is bound to the hotkey.
const TOGGLE_DEBOUNCE: Duration = Duration::from_millis(350);

pub struct Dictate {
    cmd_tx: mpsc::UnboundedSender<EngineCmd>,
    last_toggle: Mutex<Option<std::time::Instant>>,
    /// Shared with the engine loop (see [`SharedState`]).
    state: Arc<SharedState>,
    /// The models dir the engine loaded from, for the
    /// `GetAvailableBackends` scan.
    models_dir: PathBuf,
}

/// D-Bus interface. The methods must not do real work here: zbus dispatches
/// them on its own internal executor, which is not a tokio runtime, so any
/// tokio API (spawn, spawn_blocking, time) would panic. Instead we just
/// forward a command to the engine loop task, which runs on the tokio runtime.
#[interface(name = "io.saytype.Dictate1")]
impl Dictate {
    async fn toggle(&mut self) {
        let now = std::time::Instant::now();
        let mut last = self.last_toggle.lock().expect("last_toggle mutex poisoned");
        if let Some(prev) = *last {
            if now.duration_since(prev) < TOGGLE_DEBOUNCE {
                tracing::debug!("ignoring Toggle(): debounced (hotkey auto-repeat?)");
                return;
            }
        }
        *last = Some(now);
        drop(last);
        let _ = self.cmd_tx.send(EngineCmd::Toggle);
    }

    async fn stop(&mut self) {
        let _ = self.cmd_tx.send(EngineCmd::Stop);
    }

    /// Erase the last visible word of the running dictation session
    /// (left mouse press). No-op when idle.
    async fn erase_word(&mut self) {
        let _ = self.cmd_tx.send(EngineCmd::Erase);
    }

    /// Restore the last erased word of the running dictation session
    /// (right mouse press). No-op when idle or when nothing is pending.
    async fn undo_erase(&mut self) {
        let _ = self.cmd_tx.send(EngineCmd::Undo);
    }

    /// Whether a dictation session is currently running ("Recording" /
    /// "Idle"). The HUD queries this on connect, so a shell restart (or a
    /// HUD re-enable after the overlay was turned off) mid-session
    /// recovers the visible state instead of waiting for the next
    /// StateChanged transition.
    async fn get_state(&self) -> String {
        if self.state.recording.load(Ordering::Relaxed) {
            "Recording".to_string()
        } else {
            "Idle".to_string()
        }
    }

    /// The backend selection in effect: what `SetBackend` last set, or the
    /// startup default. Reported as the selection name ("auto",
    /// "nemotron", ...), not the resolved concrete backend - an "auto"
    /// that resolved to Nemotron is still "auto".
    async fn get_backend(&self) -> String {
        self.state
            .selection
            .lock()
            .expect("selection mutex poisoned")
            .as_str()
            .to_string()
    }

    /// The backends the settings UI may offer: "auto" first, then the
    /// concrete backends with models installed under the models dir, in
    /// preference order. A fresh existence scan per call (cheap, no model
    /// is opened): models installed while the daemon runs show up at once.
    async fn get_available_backends(&self) -> Vec<String> {
        let mut out = vec![BackendSelection::Auto.as_str().to_string()];
        out.extend(
            crate::asr::available_backends(&self.models_dir)
                .into_iter()
                .map(|sel| sel.as_str().to_string()),
        );
        out
    }

    /// Switch the ASR backend (settings UI model picker). Fails when the
    /// name is unknown, when a session is recording (stop it first - the
    /// switch is rejected, never queued), or when the chosen model cannot
    /// be loaded (missing or corrupt); on any failure the engine keeps the
    /// old backend. Success is persisted for the next daemon start and
    /// announced via `BackendChanged`.
    async fn set_backend(&self, name: String) -> std::result::Result<(), zbus::fdo::Error> {
        let selection = BackendSelection::from_name(&name).ok_or_else(|| {
            zbus::fdo::Error::InvalidArgs(format!(
                "unknown backend {name:?}; expected auto, streaming, nemotron, zipformer, or moonshine"
            ))
        })?;
        let (reply_tx, reply_rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCmd::SetBackend {
                selection,
                reply: reply_tx,
            })
            .map_err(|_| zbus::fdo::Error::Failed("the engine loop is gone".into()))?;
        // The engine loop answers once the swap is done (the model load
        // itself is bounded: it runs in spawn_blocking). Awaiting the
        // oneshot here is safe off the tokio runtime - a channel poll
        // needs no runtime context (unlike spawn/time, gotcha #1).
        match reply_rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(msg)) => Err(zbus::fdo::Error::Failed(msg)),
            Err(_) => Err(zbus::fdo::Error::Failed(
                "the engine loop dropped the reply".into(),
            )),
        }
    }

    /// Whether the Deferred-mode stop paste is followed by an Enter
    /// keystroke (the settings UI's "press Enter after pasting" option).
    async fn get_enter_after_paste(&self) -> bool {
        self.state
            .enter_after_paste
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Set the enter-after-paste option (settings UI). Takes effect
    /// immediately - the injector reads the flag when the session's
    /// transcript is pasted - and is persisted for the next daemon start.
    /// Fire-and-forget: the only failure mode (a failed persist) is logged
    /// by the engine loop, never an error to the caller.
    async fn set_enter_after_paste(
        &self,
        value: bool,
    ) -> std::result::Result<(), zbus::fdo::Error> {
        self.cmd_tx
            .send(EngineCmd::SetEnterAfterPaste(value))
            .map_err(|_| zbus::fdo::Error::Failed("the engine loop is gone".into()))
    }

    #[zbus(signal)]
    async fn state_changed(ctxt: &SignalContext<'_>, state: String) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn partial_transcribed(ctxt: &SignalContext<'_>, text: String) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn segment_transcribed(ctxt: &SignalContext<'_>, text: String) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn transcript_updated(ctxt: &SignalContext<'_>, text: String) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn backend_changed(ctxt: &SignalContext<'_>, backend: String) -> zbus::Result<()>;
}

impl Dictate {
    pub fn new(
        cmd_tx: mpsc::UnboundedSender<EngineCmd>,
        state: Arc<SharedState>,
        models_dir: PathBuf,
    ) -> Self {
        Self {
            cmd_tx,
            last_toggle: Mutex::new(None),
            state,
            models_dir,
        }
    }
}

/// Sequentially process engine commands on the tokio runtime.
async fn engine_loop(
    mut engine: Engine,
    mut cmd_rx: mpsc::UnboundedReceiver<EngineCmd>,
    state: Arc<SharedState>,
) {
    while let Some(cmd) = cmd_rx.recv().await {
        match cmd {
            EngineCmd::Toggle => {
                if engine.is_recording() {
                    engine.stop().await;
                } else if let Err(e) = engine.start().await {
                    tracing::error!("failed to start dictation: {e:?}");
                }
                state
                    .recording
                    .store(engine.is_recording(), Ordering::Relaxed);
            }
            EngineCmd::Stop => {
                engine.stop().await;
                state.recording.store(false, Ordering::Relaxed);
            }
            EngineCmd::Erase => engine.erase_last().await,
            EngineCmd::Undo => engine.undo_last().await,
            EngineCmd::SetBackend { selection, reply } => {
                let result = engine.set_backend(selection).await;
                if let Err(e) = &result {
                    tracing::warn!("backend switch to {} failed: {e:#}", selection.as_str());
                } else {
                    // Publish where GetBackend reads, persist for the next
                    // daemon start, and announce to any listener (prefs
                    // windows keep in sync via BackendChanged).
                    *state.selection.lock().expect("selection mutex poisoned") = selection;
                    match config::config_path() {
                        Some(path) => {
                            if let Err(e) = config::save_backend(&path, selection) {
                                tracing::warn!("could not persist the backend selection to {path:?}: {e}");
                            }
                        }
                        None => tracing::warn!(
                            "no config path (HOME/XDG_CONFIG_HOME unset?); the backend selection was not persisted"
                        ),
                    }
                    let _ = engine
                        .events
                        .send(EngineEvent::BackendChanged(selection.as_str().to_string()));
                }
                let _ = reply.send(result.map(|()| ()).map_err(|e| format!("{e:#}")));
            }
            EngineCmd::SetEnterAfterPaste(value) => {
                state.enter_after_paste.store(value, Ordering::Relaxed);
                match config::config_path() {
                    Some(path) => {
                        if let Err(e) = config::save_enter_after_paste(&path, value) {
                            tracing::warn!("could not persist enter_after_paste to {path:?}: {e}");
                        }
                    }
                    None => tracing::warn!(
                        "no config path (HOME/XDG_CONFIG_HOME unset?); enter_after_paste was not persisted"
                    ),
                }
            }
        }
    }
}

pub struct Engine {
    vad_config: VadConfig,
    /// The models dir the ASR was loaded from, and [`Engine::set_backend`]
    /// reloads from.
    models_dir: PathBuf,
    asr: Arc<Asr>,
    events: mpsc::UnboundedSender<EngineEvent>,
    /// How/when transcribed text reaches the target app (default
    /// `Deferred`; see [`TypingMode`]).
    typing_mode: TypingMode,
    /// The shared enter-after-paste flag (see [`SharedState`]): read by
    /// each session's injector task when it pastes the transcript.
    enter_after_paste: Arc<AtomicBool>,
    session: Option<Session>,
}

/// How/when transcribed text is injected into the target app during a
/// session. Independent of what the HUD shows: `TranscriptUpdated` always
/// carries the live transcript (partials, finals, erase/undo applied)
/// regardless of mode, since the HUD has its own focus-free overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypingMode {
    /// Type partials into the target app as soon as they are stable (see
    /// `STABILITY_PARTIALS`), corrected with backspaces as the decoder
    /// revises the tail; each `Final` converges the buffer to the
    /// committed text. Mid-dictation erase/undo edit the already-typed
    /// buffer live, via backspaces, in the target app - so an erase/undo
    /// touches whatever real app currently has focus while you dictate.
    Live,
    /// Type only committed finals, immediately, one chunk per utterance
    /// (no partial typing; the MVP1 behavior). Erase/undo still edit the
    /// already-typed buffer live, same as `Live`.
    FinalOnly,
    /// Type nothing into the target app while the session is recording:
    /// only the HUD overlay shows the live transcript, so speaking and
    /// correcting with erase/undo never touches whatever real app has
    /// focus. The whole accumulated (post-erase/undo) transcript is typed
    /// into the target app exactly once, when the session stops. This is
    /// the default: it is what makes erase/undo safe to use without
    /// racing a live buffer in some other application.
    Deferred,
}

struct Session {
    capture: CaptureHandle,
    exited_rx: oneshot::Receiver<()>,
    // The ASR half of the pipeline. Streaming mode is one task (VAD +
    // continuous stream); batch mode keeps the two-task VAD/ASR split.
    pipeline: PipelineTasks,
    inj_task: tokio::task::JoinHandle<()>,
    /// Into the injector, for mid-session user commands (erase/undo).
    inj_tx: mpsc::Sender<InjectorInput>,
}

enum PipelineTasks {
    Streaming {
        stream: tokio::task::JoinHandle<()>,
    },
    Batch {
        vad: tokio::task::JoinHandle<()>,
        asr: tokio::task::JoinHandle<()>,
    },
}

impl PipelineTasks {
    /// Wait for the pipeline to finish draining (bounded, like stop() did
    /// per-task before the split).
    async fn wait(self) {
        match self {
            PipelineTasks::Streaming { stream } => {
                let _ = tokio::time::timeout(Duration::from_secs(60), stream).await;
            }
            PipelineTasks::Batch { vad, asr } => {
                let _ = tokio::time::timeout(Duration::from_secs(5), vad).await;
                let _ = tokio::time::timeout(Duration::from_secs(60), asr).await;
            }
        }
    }
}

impl Engine {
    pub async fn load(
        models_dir: &Path,
        events: mpsc::UnboundedSender<EngineEvent>,
        selection: BackendSelection,
        typing_mode: TypingMode,
        enter_after_paste: Arc<AtomicBool>,
    ) -> Result<Self> {
        crate::vad::check_model_file(&models_dir.join("silero_vad.onnx"))?;
        crate::asr::check_models_dir(models_dir)?;

        let asr = tokio::task::spawn_blocking({
            let dir = models_dir.to_path_buf();
            move || -> Result<Asr> {
                let start = std::time::Instant::now();
                let asr = Asr::new(&dir, 4, selection)
                    .with_context(|| format!("loading ASR model from {:?}", dir))?;
                tracing::info!("ASR model loaded in {:?}", start.elapsed());
                Ok(asr)
            }
        })
        .await
        .context("ASR load task panicked")?
        .context("loading ASR model")?;

        Ok(Self {
            vad_config: VadConfig::from_models_dir(models_dir),
            models_dir: models_dir.to_path_buf(),
            asr: Arc::new(asr),
            events,
            typing_mode,
            enter_after_paste,
            session: None,
        })
    }

    pub fn is_recording(&self) -> bool {
        self.session.is_some()
    }

    /// Switch the ASR backend (the settings UI's model picker). Only
    /// allowed while idle: a running session's pipeline holds the current
    /// model and its decode state, so a mid-session swap is rejected - the
    /// caller (the prefs UI) shows the error and the user stops the
    /// session first (Option A: reject, never queue). The new model is
    /// fully loaded before the swap, so a failed load (missing/corrupt
    /// model) leaves the engine on the old backend.
    pub async fn set_backend(&mut self, selection: BackendSelection) -> Result<()> {
        anyhow::ensure!(
            !self.is_recording(),
            "cannot switch the ASR model while recording; stop the session first"
        );
        let dir = self.models_dir.clone();
        let asr = tokio::task::spawn_blocking(move || -> Result<Asr> {
            let start = std::time::Instant::now();
            let asr = Asr::new(&dir, 4, selection)
                .with_context(|| format!("loading ASR model from {dir:?}"))?;
            tracing::info!("ASR model reloaded in {:?}", start.elapsed());
            Ok(asr)
        })
        .await
        .context("ASR load task panicked")?
        .context("loading ASR model")?;
        self.asr = Arc::new(asr);
        Ok(())
    }

    /// Erase the last visible word of the running session (left mouse
    /// press). No-op when idle; the injector applies it and relays the
    /// updated transcript.
    pub async fn erase_last(&self) {
        if let Some(session) = &self.session {
            let _ = session.inj_tx.send(InjectorInput::Erase).await;
        }
    }

    /// Restore the last erased word of the running session (right mouse
    /// press). No-op when idle or when nothing is pending.
    pub async fn undo_last(&self) {
        if let Some(session) = &self.session {
            let _ = session.inj_tx.send(InjectorInput::Undo).await;
        }
    }

    pub async fn start(&mut self) -> Result<()> {
        anyhow::ensure!(!self.is_recording(), "already recording");

        // The VAD is created before the capture thread starts, so a failed
        // start (e.g. the VAD model file was corrupted after Engine::load)
        // cannot strand a live capture thread: with self.session still None,
        // no stop() could ever reach it, and if its process callback never
        // fires (no capture source was ever scheduled) it would hold the mic
        // and its PipeWire connection indefinitely. Everything fallible in
        // start() now happens before the capture exists.
        let vad = Vad::new(&self.vad_config)?;

        let (frames_tx, frames_rx) = mpsc::channel(128);
        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(16);
        let (exited_tx, exited_rx) = oneshot::channel::<()>();
        // A second handle for the engine, to forward user commands to the
        // injector while the session runs.
        let inj_tx = out_tx.clone();

        let capture = audio::start_capture(frames_tx, exited_tx);

        let pipeline = match self.asr.kind() {
            AsrKind::Nemotron | AsrKind::Zipformer => {
                let asr = self.asr.clone();
                let handle = tokio::spawn(stream_task(vad, asr, frames_rx, out_tx));
                PipelineTasks::Streaming { stream: handle }
            }
            AsrKind::Moonshine => {
                let (segs_tx, segs_rx) = mpsc::channel(16);
                // 30s of lookback: covers max segment (20s) + padding comfortably.
                let ring = AudioRing::new(30 * audio::SAMPLE_RATE as usize);
                let vad_handle = tokio::spawn(vad_task(vad, ring, frames_rx, segs_tx));
                let asr = self.asr.clone();
                let asr_handle = tokio::spawn(asr_task(asr, segs_rx, out_tx));
                PipelineTasks::Batch {
                    vad: vad_handle,
                    asr: asr_handle,
                }
            }
        };

        let events = self.events.clone();
        let streaming = self.asr.is_streaming();
        let inj_task = tokio::spawn(injector_task(
            out_rx,
            events,
            self.typing_mode,
            streaming,
            self.enter_after_paste.clone(),
        ));

        self.session = Some(Session {
            capture,
            exited_rx,
            pipeline,
            inj_task,
            inj_tx,
        });

        let _ = self
            .events
            .send(EngineEvent::StateChanged("Recording".into()));
        tracing::info!("dictation session started (backend: {:?})", self.asr.kind());
        Ok(())
    }

    pub async fn stop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };

        tracing::info!("dictation session stopping");
        session.capture.request_stop();

        // Wait for the capture thread to exit; it drops its frames sender.
        // Remember whether it actually did: the join at the end of this
        // method must not block forever on a thread that never observed
        // the stop flag (the one unbounded stage of stop(); every other
        // stage above is timed out).
        let capture_exited = tokio::time::timeout(Duration::from_secs(5), session.exited_rx)
            .await
            .is_ok();

        // Audio gone: the pipeline flushes its trailing utterance and exits.
        session.pipeline.wait().await;
        // Drop our own sender clone before awaiting the injector: it also
        // holds a clone (for mid-session erase/undo commands), so the
        // injector's receive loop only sees the channel close once both
        // the pipeline's sender (dropped above) and this one are gone.
        // Keeping it alive across the join would deadlock the drain until
        // the timeout, delaying the Idle StateChanged (and the HUD hiding)
        // by the full duration on every stop.
        drop(session.inj_tx);
        // Injector drains the remaining outputs. Every subprocess call inside
        // it (ydotool, xclip/wl-copy) is now individually bounded (see
        // `injector::SUBPROCESS_TIMEOUT`, 5s), so this is a safety net for
        // something unforeseen, not the primary bound - it used to be 30s,
        // and a hang anywhere in the injector (observed live: the one-shot
        // deferred paste) meant the HUD stayed visibly stuck on screen for
        // the whole 30s before `StateChanged("Idle")` could be sent.
        let _ = tokio::time::timeout(Duration::from_secs(12), session.inj_task).await;
        if capture_exited {
            session.capture.join();
        } else {
            // The capture thread ignored the stop flag (e.g. no capture
            // source was ever scheduled, so its callback never runs to
            // observe it): skip the join instead of hanging the stop. The
            // pipeline and injector have already drained, and the thread
            // is flagged-stopped and inert for everything else; it exits
            // on its own the next time its callback runs.
            tracing::error!("capture thread did not exit within 5s; not joining it");
        }

        let _ = self.events.send(EngineEvent::StateChanged("Idle".into()));
        tracing::info!("dictation session stopped");
    }
}

/// VAD consumer: feed frames, emit finalized (context-padded) segments.
async fn vad_task(
    vad: Vad,
    mut ring: AudioRing,
    mut frames_rx: mpsc::Receiver<Vec<f32>>,
    seg_tx: mpsc::Sender<Vec<f32>>,
) {
    while let Some(frame) = frames_rx.recv().await {
        ring.push(&frame);
        vad.feed(&frame);
        drain_vad(&vad, &ring, &seg_tx).await;
    }
    // Audio source ended: flush any trailing speech.
    vad.flush();
    drain_vad(&vad, &ring, &seg_tx).await;
}

async fn drain_vad(vad: &Vad, ring: &AudioRing, seg_tx: &mpsc::Sender<Vec<f32>>) {
    let pre = (PRE_PAD_MS * audio::SAMPLE_RATE / 1000) as i64;
    let post = (POST_PAD_MS * audio::SAMPLE_RATE / 1000) as i64;
    while let Some((samples, start)) = vad.take_segment() {
        // Skip trivially short blips (~100ms).
        if samples.len() < audio::SAMPLE_RATE as usize / 10 {
            continue;
        }
        let secs = samples.len() as f32 / audio::SAMPLE_RATE as f32;
        // The VAD trims segments to the detected speech boundaries, which
        // clips the first word's attack and leaves the last word no trailing
        // context. The ring holds the raw audio, so slice real context on
        // both ends: [start - pre, start + len + post).
        let begin = start - pre;
        let end = start + samples.len() as i64 + post;
        let padded = ring.slice(begin, end);
        tracing::info!(
            "VAD segment complete: {:.2}s speech, {:.2}s sent to ASR (+{PRE_PAD_MS}ms pre, +{POST_PAD_MS}ms post)",
            secs,
            padded.len() as f32 / audio::SAMPLE_RATE as f32
        );
        if seg_tx.send(padded).await.is_err() {
            return;
        }
    }
}

/// ASR consumer (batch backend): transcribe each finalized segment.
async fn asr_task(
    asr: std::sync::Arc<Asr>,
    mut seg_rx: mpsc::Receiver<Vec<f32>>,
    out_tx: mpsc::Sender<InjectorInput>,
) {
    while let Some(samples) = seg_rx.recv().await {
        let audio_secs = samples.len() as f32 / audio::SAMPLE_RATE as f32;
        let asr = asr.clone();
        let (text, elapsed) = tokio::task::spawn_blocking(move || asr.transcribe(&samples))
            .await
            .expect("ASR task panicked");
        tracing::info!(
            "transcribed {:.2}s of audio in {:?}: {:?}",
            audio_secs,
            elapsed,
            text
        );
        if text.trim().is_empty() {
            continue;
        }
        if out_tx
            .send(InjectorInput::Asr(AsrOutput::Final(text)))
            .await
            .is_err()
        {
            return;
        }
    }
}

/// Cadence for emitting live partials while an utterance is in progress.
const PARTIAL_TICK_MS: u64 = 150;

/// Streaming pipeline (mvp2): one continuous ASR stream for the whole
/// session. Every frame is fed to both the VAD and the stream, in order.
/// The VAD no longer supplies audio - only commit boundaries: when a segment
/// finalizes (0.8 s of trailing silence), the stream finalizes the current
/// utterance, emits its text, and resets for the next one. Live partials are
/// emitted on a fixed tick while speech is in progress.
async fn stream_task(
    vad: Vad,
    asr: std::sync::Arc<Asr>,
    mut frames_rx: mpsc::Receiver<Vec<f32>>,
    out_tx: mpsc::Sender<InjectorInput>,
) {
    let Some(session) = asr.streaming_session() else {
        tracing::error!("stream_task started without the streaming backend");
        return;
    };
    let mut last_partial = String::new();
    let mut last_tick = Instant::now();

    while let Some(frame) = frames_rx.recv().await {
        vad.feed(&frame);
        session.feed(&frame);

        // A finalized segment means the utterance is done: finalize the
        // stream (the 0.8 s pause was already fed live, which is exactly
        // the trailing silence the decoder needs for the last word), emit,
        // and reset for the next utterance.
        while let Some((seg, _)) = vad.take_segment() {
            let secs = seg.len() as f32 / audio::SAMPLE_RATE as f32;
            let text = session.commit();
            tracing::info!(
                "VAD segment complete: {:.2}s, streaming commit: {:?}",
                secs,
                text
            );
            last_partial.clear();
            // Same blip guard as the batch path (~100 ms): the stream was
            // still committed (reset), but no text is emitted.
            if seg.len() < audio::SAMPLE_RATE as usize / 10 || text.is_empty() {
                continue;
            }
            if out_tx
                .send(InjectorInput::Asr(AsrOutput::Final(text)))
                .await
                .is_err()
            {
                return;
            }
        }

        let now = Instant::now();
        if now.duration_since(last_tick) >= Duration::from_millis(PARTIAL_TICK_MS) {
            last_tick = now;
            if vad.detected() {
                let partial = session.partial();
                if !partial.is_empty() && partial != last_partial {
                    last_partial = partial.clone();
                    if out_tx
                        .send(InjectorInput::Asr(AsrOutput::Partial(partial)))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }
        }
    }

    // Audio source ended: flush any trailing speech, like the batch path.
    vad.flush();
    while let Some((seg, _)) = vad.take_segment() {
        let text = session.commit();
        last_partial.clear();
        if seg.len() < audio::SAMPLE_RATE as usize / 10 || text.is_empty() {
            continue;
        }
        tracing::info!("flushed trailing utterance: {:?}", text);
        if out_tx
            .send(InjectorInput::Asr(AsrOutput::Final(text)))
            .await
            .is_err()
        {
            return;
        }
    }
}

/// How many consecutive partials a prefix must survive before it is typed
/// into the target app. The anti-churn buffer for live typing: decoder tails
/// are revised often, so only text stable for ~N * PARTIAL_TICK_MS is typed;
/// the unstable tail waits (and is corrected with backspaces if it was).
const STABILITY_PARTIALS: usize = 2;

/// Live-typing state: what has actually been put in the target buffer and
/// the recent partial history that decides when a prefix is stable enough
/// to type. The text itself (casing, spaces, erasures) is owned by the
/// session's [`Transcript`]; `typed` always equals the full buffer content.
struct LiveTyping {
    /// Exactly what has been put in the target buffer (transformed):
    /// the committed text plus the current utterance's stable prefix.
    typed: String,
    /// The most recent `STABILITY_PARTIALS` raw partials of the utterance
    /// in progress.
    history: std::collections::VecDeque<String>,
}

impl LiveTyping {
    fn new() -> Self {
        Self {
            typed: String::new(),
            history: std::collections::VecDeque::new(),
        }
    }

    fn push_partial(&mut self, text: &str) {
        self.history.push_back(text.to_string());
        if self.history.len() > STABILITY_PARTIALS {
            self.history.pop_front();
        }
    }

    /// The full text the target buffer should hold while the utterance is
    /// in progress: the committed text plus the longest prefix that (a) is
    /// stable across all recent partials and (b) is still visible after
    /// mid-dictation erasures, transformed by the transcript. `None` until
    /// there are enough partials for a non-empty stable prefix (the caller
    /// then skips typing rather than churn the buffer).
    fn stable_target(&self, transcript: &Transcript) -> Option<String> {
        if self.history.len() < STABILITY_PARTIALS {
            return None;
        }
        let mut it = self.history.iter();
        let mut stable = it.next()?.clone();
        for h in it {
            let c = stable
                .chars()
                .zip(h.chars())
                .take_while(|(a, b)| a == b)
                .count();
            let byte_off: usize = stable.chars().take(c).map(|ch| ch.len_utf8()).sum();
            stable.truncate(byte_off);
            if stable.is_empty() {
                return None;
            }
        }
        // An erase may have removed a word from the visible partial, so a
        // raw stable prefix can reach past the visible text: truncate to a
        // prefix of the visible partial (and drop any dangling space).
        let visible = transcript.visible_partial();
        let c = stable
            .chars()
            .zip(visible.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let byte_off: usize = stable.chars().take(c).map(|ch| ch.len_utf8()).sum();
        stable.truncate(byte_off);
        let stable = stable.trim_end();
        if stable.is_empty() {
            return None;
        }
        Some(transcript.buffer_target(stable))
    }

    /// Bring the target buffer from `typed` to `target` with the minimal
    /// edit (trailing backspaces + append), and record it as typed.
    async fn apply(&mut self, target: &str) -> std::io::Result<()> {
        let (backspaces, to_type) = injector::diff(&self.typed, target);
        if backspaces > 0 {
            injector::backspaces(backspaces as u32).await?;
        }
        if !to_type.is_empty() {
            injector::type_text(to_type).await?;
        }
        self.typed = target.to_string();
        Ok(())
    }

    /// A segment committed: the stability buffer starts fresh for the next
    /// utterance. `typed` is kept: it now holds the whole committed text,
    /// the baseline the next segment's prefix extends.
    fn commit_segment(&mut self) {
        self.history.clear();
    }
}

/// Injector: single consumer, strictly serialized ydotool calls.
///
/// Owns the session's [`Transcript`], the single source of truth for what
/// the target buffer holds and what the HUD shows. `typing_mode` (see
/// [`TypingMode`]) controls *when* that text reaches the target app; the
/// HUD, via `TranscriptUpdated`, always reflects it immediately regardless
/// of mode. In `Deferred` mode (the default) nothing is typed while the
/// loop runs; the whole final transcript is typed once, after the loop
/// ends (`out_rx` closed: the session is stopping and every sender,
/// including mid-session erase/undo commands, has been dropped).
async fn injector_task(
    mut out_rx: mpsc::Receiver<InjectorInput>,
    events: mpsc::UnboundedSender<EngineEvent>,
    typing_mode: TypingMode,
    streaming: bool,
    enter_after_paste: Arc<AtomicBool>,
) {
    let mut live = LiveTyping::new();
    let mut transcript = Transcript::new();
    let deferred = typing_mode == TypingMode::Deferred;
    while let Some(input) = out_rx.recv().await {
        match input {
            InjectorInput::Asr(AsrOutput::Partial(text)) => {
                let _ = events.send(EngineEvent::PartialTranscribed(text.clone()));
                transcript.feed_partial(&text);
                if typing_mode == TypingMode::Live {
                    live.push_partial(&text);
                    if let Some(target) = live.stable_target(&transcript) {
                        if let Err(e) = live.apply(&target).await {
                            // A transient ydotool failure must not kill the
                            // session; the final will (re)converge the buffer.
                            tracing::error!("live typing failed: {e}");
                        }
                    }
                }
                let _ = events.send(EngineEvent::TranscriptUpdated(transcript.display()));
            }
            InjectorInput::Asr(AsrOutput::Final(text)) => {
                if streaming {
                    transcript.feed_final(&text);
                } else {
                    transcript.feed_batch_final(&text);
                }
                let event = if deferred {
                    // Nothing is typed yet; the segment is only committed
                    // to the transcript. The whole thing is typed once, at
                    // session stop.
                    text
                } else {
                    // Convergence: type whatever makes the buffer exactly
                    // the committed text (an extension in the common case;
                    // backspaces + retype when the final differs from the
                    // last partial), then reset for the next segment.
                    let target = transcript.buffer_target("");
                    let ok = live.apply(&target).await.is_ok();
                    if !ok {
                        tracing::error!("ydotool failed to type final: {text:?}");
                    }
                    if ok {
                        text
                    } else {
                        format!("[type failed] {text}")
                    }
                };
                live.commit_segment();
                let _ = events.send(EngineEvent::SegmentTranscribed(event));
                let _ = events.send(EngineEvent::TranscriptUpdated(transcript.display()));
            }
            InjectorInput::Erase => {
                if transcript.erase_last() {
                    apply_transcript_change(&mut live, &transcript, &events, typing_mode, "erased")
                        .await;
                }
            }
            InjectorInput::Undo => {
                if transcript.undo_last() {
                    apply_transcript_change(
                        &mut live,
                        &transcript,
                        &events,
                        typing_mode,
                        "restored",
                    )
                    .await;
                }
            }
        }
    }
    if deferred {
        // Session stopping: paste the whole accumulated (post-erase/undo)
        // transcript exactly once (clipboard + Ctrl+V, not a simulated
        // keystroke-per-character type: it lands instantly instead of
        // visibly "typing itself out", and never fires the target app's
        // per-keystroke handlers for text the user never watched arrive).
        // By now every utterance has committed (the pipeline flushes its
        // trailing speech before this task's senders are dropped), so
        // `display()` is pure committed text.
        let target = transcript.display();
        if let Err(e) =
            injector::paste_text(&target, enter_after_paste.load(Ordering::Relaxed)).await
        {
            tracing::error!("deferred paste failed: {e}");
        }
    }
}

/// After a mid-dictation erase/undo: converge the target buffer to the
/// transcript's current visible state (the stable prefix of the live
/// partial when there is one, else the committed text) and relay the
/// display to the HUD. In `Deferred` mode nothing is typed yet, so only
/// the HUD is updated.
async fn apply_transcript_change(
    live: &mut LiveTyping,
    transcript: &Transcript,
    events: &mpsc::UnboundedSender<EngineEvent>,
    typing_mode: TypingMode,
    what: &str,
) {
    if typing_mode != TypingMode::Deferred {
        let target = live
            .stable_target(transcript)
            .unwrap_or_else(|| transcript.buffer_target(""));
        if let Err(e) = live.apply(&target).await {
            tracing::error!("buffer convergence after {what} word failed: {e}");
        }
    }
    tracing::info!("{what} word, transcript: {:?}", transcript.display());
    let _ = events.send(EngineEvent::TranscriptUpdated(transcript.display()));
}

/// Start the daemon: load models, register the D-Bus service, pump events.
pub async fn run(
    models_dir: &Path,
    selection: BackendSelection,
    typing_mode: TypingMode,
    enter_after_paste: bool,
) -> Result<()> {
    let (events_tx, mut events_rx) = mpsc::unbounded_channel::<EngineEvent>();
    // Shared with the engine loop: the current selection + the recording
    // flag the D-Bus getters (GetBackend/GetState) read without a
    // round-trip, plus the enter-after-paste option (seeded from the
    // persisted config; the settings UI changes it live via
    // SetEnterAfterPaste).
    let state = Arc::new(SharedState::new(selection));
    state
        .enter_after_paste()
        .store(enter_after_paste, Ordering::Relaxed);
    let engine = Engine::load(
        models_dir,
        events_tx,
        selection,
        typing_mode,
        state.enter_after_paste(),
    )
    .await?;
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<EngineCmd>();

    // The engine loop owns the Engine and runs on this tokio runtime.
    tokio::spawn(engine_loop(engine, cmd_rx, state.clone()));

    // Serve D-Bus under supervision. The session bus can be restarted
    // underneath a running daemon (gnome-session-restart-dbus does exactly
    // that when the GNOME session restarts the bus); when it is, this
    // process's connection dies with the old bus and the well-known name
    // vanishes with it - while the daemon itself stays perfectly healthy,
    // so nothing external would ever bring the name back and every hotkey
    // press fails with ServiceUnknown. So supervise the connection: probe
    // the bus periodically and treat a failed signal emission as loss too.
    // On loss, tear everything D-Bus down and re-establish: fresh
    // connection, re-acquire the name, re-register the object. Events that
    // arrive while the bus is down queue up in the unbounded channel and
    // flush once the daemon is back on the bus.
    loop {
        match serve_dbus(&cmd_tx, &state, models_dir, &mut events_rx).await {
            ServeOutcome::BusLost => {
                tracing::warn!("session bus connection lost; re-registering in 2s");
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            ServeOutcome::EngineGone => break,
        }
    }
    Ok(())
}

/// What ended a [`serve_dbus`] registration: the bus went away (retry) or
/// the engine is gone (shut down).
enum ServeOutcome {
    BusLost,
    EngineGone,
}

/// One registration of the D-Bus service on the session bus: connect,
/// acquire the name, register the object, and pump engine events onto the
/// bus until the connection dies. Returns [`ServeOutcome::BusLost`] when
/// the connection is gone (the periodic probe failed, or emitting a signal
/// failed) and [`ServeOutcome::EngineGone`] when every event sender has
/// been dropped.
async fn serve_dbus(
    cmd_tx: &mpsc::UnboundedSender<EngineCmd>,
    state: &Arc<SharedState>,
    models_dir: &Path,
    events_rx: &mut mpsc::UnboundedReceiver<EngineEvent>,
) -> ServeOutcome {
    let conn = match zbus::Connection::session().await {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("connecting to session bus failed: {e}");
            return ServeOutcome::BusLost;
        }
    };
    if let Err(e) = conn.request_name(BUS_NAME).await {
        tracing::warn!("requesting bus name failed: {e}");
        return ServeOutcome::BusLost;
    }
    if let Err(e) = conn
        .object_server()
        .at(
            OBJECT_PATH,
            Dictate::new(cmd_tx.clone(), state.clone(), models_dir.to_path_buf()),
        )
        .await
    {
        tracing::warn!("registering D-Bus interface failed: {e}");
        return ServeOutcome::BusLost;
    }
    let iface_ref = match conn
        .object_server()
        .interface::<_, Dictate>(OBJECT_PATH)
        .await
    {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("getting interface ref for signal emission failed: {e}");
            return ServeOutcome::BusLost;
        }
    };
    let signal_ctx = iface_ref.signal_context().clone();

    tracing::info!("daemon ready, serving {BUS_NAME} at {OBJECT_PATH} ({INTERFACE_NAME})");

    // Probe the bus every few seconds: a round-trip to the bus daemon
    // itself. On a restarted bus the old connection is dead, so the call
    // errors - or hangs, which the timeout turns into loss as well.
    let mut probe = tokio::time::interval(Duration::from_secs(5));
    probe.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            event = events_rx.recv() => {
                let Some(event) = event else {
                    return ServeOutcome::EngineGone;
                };
                if let Err(e) = emit_event(&signal_ctx, event).await {
                    tracing::error!("emitting bus event failed: {e}");
                    return ServeOutcome::BusLost;
                }
            }
            _ = probe.tick() => {
                let ping = tokio::time::timeout(
                    Duration::from_secs(2),
                    conn.call_method(
                        Some("org.freedesktop.DBus"),
                        "/org/freedesktop/DBus",
                        Some("org.freedesktop.DBus.Peer"),
                        "Ping",
                        &(),
                    ),
                );
                match ping.await {
                    Ok(Ok(_)) => {}
                    other => {
                        tracing::warn!(
                            "bus probe failed ({other:?}); treating the session bus as lost"
                        );
                        return ServeOutcome::BusLost;
                    }
                }
            }
        }
    }
}

/// Emit one engine event as its D-Bus signal.
async fn emit_event(signal_ctx: &SignalContext<'_>, event: EngineEvent) -> zbus::Result<()> {
    match event {
        EngineEvent::StateChanged(state) => Dictate::state_changed(signal_ctx, state).await,
        EngineEvent::PartialTranscribed(text) => {
            Dictate::partial_transcribed(signal_ctx, text).await
        }
        EngineEvent::SegmentTranscribed(text) => {
            Dictate::segment_transcribed(signal_ctx, text).await
        }
        EngineEvent::TranscriptUpdated(text) => Dictate::transcript_updated(signal_ctx, text).await,
        EngineEvent::BackendChanged(backend) => Dictate::backend_changed(signal_ctx, backend).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{make_fake_tool, model_lock, repo_models_dir, EnvPatch};

    /// Push the same partial into both the transcript and the stability
    /// buffer, as the injector does on each tick.
    fn tick(live: &mut LiveTyping, t: &mut Transcript, text: &str) {
        t.feed_partial(text);
        live.push_partial(text);
    }

    #[test]
    fn first_segment_target_capitalized_without_leading_space() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "hello world");
        tick(&mut live, &mut t, "hello world");
        assert_eq!(live.stable_target(&t), Some("Hello world".to_string()));
    }

    #[test]
    fn later_segments_get_a_space_prefix() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        t.feed_final("hello world");
        tick(&mut live, &mut t, "next");
        tick(&mut live, &mut t, "next");
        assert_eq!(live.stable_target(&t), Some("Hello world Next".to_string()));
    }

    #[test]
    fn stable_target_needs_enough_partials() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the");
        assert_eq!(live.stable_target(&t), None);
        tick(&mut live, &mut t, "the");
        assert_eq!(live.stable_target(&t), Some("The".to_string()));
    }

    #[test]
    fn stable_target_is_common_prefix() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "their");
        tick(&mut live, &mut t, "there");
        // Common prefix "the", capitalized, no space (first segment).
        assert_eq!(live.stable_target(&t), Some("The".to_string()));
    }

    #[test]
    fn stable_target_rolls_forward() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "their");
        tick(&mut live, &mut t, "there");
        assert_eq!(live.stable_target(&t), Some("The".to_string()));
        // Next partial: "there" + "them" -> common prefix "the".
        tick(&mut live, &mut t, "them");
        assert_eq!(live.stable_target(&t), Some("The".to_string()));
        // "them" + "them" -> "them".
        tick(&mut live, &mut t, "them");
        assert_eq!(live.stable_target(&t), Some("Them".to_string()));
    }

    #[test]
    fn stable_target_none_when_prefix_diverges_immediately() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the");
        tick(&mut live, &mut t, "you");
        // No common prefix -> nothing stable to type yet.
        assert_eq!(live.stable_target(&t), None);
    }

    #[test]
    fn stable_prefix_truncated_to_visible_after_erase() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the quick brown");
        tick(&mut live, &mut t, "the quick brown");
        assert_eq!(live.stable_target(&t), Some("The quick brown".to_string()));
        // Left mouse press erases the last word; the stability buffer still
        // holds pre-erase partials, so the target must be truncated to the
        // visible partial ("the quick").
        assert!(t.erase_last());
        assert_eq!(live.stable_target(&t), Some("The quick".to_string()));
    }

    #[test]
    fn stable_prefix_never_retires_a_permanently_erased_word() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the quick brown");
        tick(&mut live, &mut t, "the quick brown");
        assert!(t.erase_last()); // "brown" pending
                                 // A new word arrives: "brown" is gone for good.
        tick(&mut live, &mut t, "the quick brown fox");
        tick(&mut live, &mut t, "the quick brown fox");
        // The raw stable prefix "the quick brown fox" must not retype
        // "brown"; only what is visible may be typed.
        assert_eq!(live.stable_target(&t), Some("The quick".to_string()));
    }

    #[test]
    fn fully_erased_partial_types_nothing() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "one");
        tick(&mut live, &mut t, "one");
        assert!(t.erase_last());
        assert_eq!(live.stable_target(&t), None);
        assert_eq!(t.buffer_target(""), "");
    }

    #[test]
    fn final_converges_buffer_to_committed_text() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the quick");
        tick(&mut live, &mut t, "the quick");
        assert_eq!(live.stable_target(&t), Some("The quick".to_string()));
        // The final extends the committed text; the typed buffer must end
        // up exactly at it.
        t.feed_final("the quick brown");
        assert_eq!(t.buffer_target(""), "The quick brown");
    }

    /// The documented X11 hotkey auto-repeat guard: a burst of Toggle() calls
    /// (one per physical key repeat) must produce exactly one engine command,
    /// and repeats must not extend the window past the last *accepted* toggle.
    #[tokio::test]
    async fn toggle_debounces_auto_repeat_bursts() {
        let (tx, mut rx) = mpsc::unbounded_channel::<EngineCmd>();
        let mut d = Dictate::new(
            tx,
            Arc::new(SharedState::new(BackendSelection::Auto)),
            PathBuf::from("models"),
        );
        // First press: accepted.
        d.toggle().await;
        // Key auto-repeat: the same physical press re-fires the shortcut
        // well inside the debounce window - both must be dropped.
        d.toggle().await;
        d.toggle().await;
        assert!(matches!(rx.try_recv(), Ok(EngineCmd::Toggle)));
        assert!(rx.try_recv().is_err());
        // Past the window (anchored to the accepted toggle, not the dropped
        // repeats) a deliberate toggle is accepted again.
        tokio::time::sleep(TOGGLE_DEBOUNCE + Duration::from_millis(10)).await;
        d.toggle().await;
        assert!(matches!(rx.try_recv(), Ok(EngineCmd::Toggle)));
        assert!(rx.try_recv().is_err());
    }

    /// A models dir with fake (empty-file) model sets for the named
    /// backends ("nemotron"/"zipformer"/"moonshine"). The detection
    /// helpers only check filenames, so no real models are needed.
    fn fake_models_dir(with: &[&str]) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        for name in with {
            let (dir, files): (PathBuf, Vec<&str>) = match *name {
                "nemotron" => (
                    tmp.path()
                        .join("sherpa-onnx-nemotron-speech-streaming-en-0.6b"),
                    vec![
                        "encoder.int8.onnx",
                        "decoder.int8.onnx",
                        "joiner.int8.onnx",
                        "tokens.txt",
                    ],
                ),
                "zipformer" => (
                    tmp.path()
                        .join("sherpa-onnx-streaming-zipformer-en-2023-06-26"),
                    vec![
                        "encoder-epoch-99-avg-1.onnx",
                        "decoder-epoch-99-avg-1.onnx",
                        "joiner-epoch-99-avg-1.onnx",
                        "tokens.txt",
                    ],
                ),
                "moonshine" => (
                    tmp.path().join("sherpa-onnx-moonshine-tiny-en"),
                    vec![
                        "encoder_model.ort",
                        "decoder_model_merged.ort",
                        "tokens.txt",
                    ],
                ),
                other => panic!("unknown fake backend {other}"),
            };
            std::fs::create_dir_all(&dir).unwrap();
            for f in files {
                std::fs::write(dir.join(f), b"").unwrap();
            }
        }
        tmp
    }

    #[tokio::test]
    async fn get_backend_and_get_state_reflect_shared_state() {
        // The getters read the shared state without an engine round-trip:
        // whatever the engine loop last published is what they report.
        let state = Arc::new(SharedState::new(BackendSelection::Nemotron));
        let d = Dictate::new(
            mpsc::unbounded_channel().0,
            state.clone(),
            PathBuf::from("models"),
        );
        assert_eq!(d.get_backend().await, "nemotron");
        assert_eq!(d.get_state().await, "Idle");
        state.recording.store(true, Ordering::Relaxed);
        assert_eq!(d.get_state().await, "Recording");
        *state.selection.lock().unwrap() = BackendSelection::Moonshine;
        assert_eq!(d.get_backend().await, "moonshine");
    }

    #[tokio::test]
    async fn get_available_backends_lists_auto_plus_installed() {
        // "auto" first, then the installed concrete backends in preference
        // order (here: nemotron + moonshine; zipformer absent).
        let models = fake_models_dir(&["nemotron", "moonshine"]);
        let d = Dictate::new(
            mpsc::unbounded_channel().0,
            Arc::new(SharedState::new(BackendSelection::Auto)),
            models.path().to_path_buf(),
        );
        assert_eq!(
            d.get_available_backends().await,
            vec!["auto", "nemotron", "moonshine"]
        );
        // An empty models dir still offers "auto" (the load then errors -
        // nothing better is possible), never a bogus concrete entry.
        let empty = tempfile::tempdir().unwrap();
        let d = Dictate::new(
            mpsc::unbounded_channel().0,
            Arc::new(SharedState::new(BackendSelection::Auto)),
            empty.path().to_path_buf(),
        );
        assert_eq!(d.get_available_backends().await, vec!["auto"]);
    }

    /// The settings UI's SetBackend contract at the D-Bus surface: an
    /// unknown name is rejected immediately (no engine command at all); a
    /// known name is forwarded to the engine loop and the caller gets the
    /// engine's verdict back - Ok, or the engine's error message (e.g. the
    /// while-recording rejection, Option A).
    #[tokio::test]
    async fn set_backend_validates_forwards_and_reports_the_engine_verdict() {
        let (tx, mut rx) = mpsc::unbounded_channel::<EngineCmd>();
        let d = Dictate::new(
            tx,
            Arc::new(SharedState::new(BackendSelection::Auto)),
            PathBuf::from("models"),
        );

        // Unknown name: immediate InvalidArgs, nothing queued.
        let err = d.set_backend("whisper".to_string()).await.unwrap_err();
        assert!(
            matches!(err, zbus::fdo::Error::InvalidArgs(_)),
            "unexpected error: {err:?}"
        );
        assert!(
            rx.try_recv().is_err(),
            "an invalid name must not reach the engine"
        );

        // Known name: forwarded with the parsed selection, and the Ok
        // verdict passes back through to the caller.
        let caller = tokio::spawn(async move { d.set_backend("nemotron".to_string()).await });
        let cmd = rx.recv().await.expect("a command");
        match cmd {
            EngineCmd::SetBackend { selection, reply } => {
                assert_eq!(selection, BackendSelection::Nemotron);
                reply.send(Ok(())).expect("the caller awaits the reply");
            }
            other => panic!("unexpected command {other:?}"),
        }
        caller
            .await
            .expect("task")
            .expect("Ok verdict passes through");

        // A failed verdict (the engine's error message) reaches the caller
        // as a D-Bus error carrying it.
        let (tx, mut rx) = mpsc::unbounded_channel::<EngineCmd>();
        let d = Dictate::new(
            tx,
            Arc::new(SharedState::new(BackendSelection::Auto)),
            PathBuf::from("models"),
        );
        let caller = tokio::spawn(async move { d.set_backend("moonshine".to_string()).await });
        let cmd = rx.recv().await.expect("a command");
        match cmd {
            EngineCmd::SetBackend { selection, reply } => {
                assert_eq!(selection, BackendSelection::Moonshine);
                reply
                    .send(Err(
                        "cannot switch the ASR model while recording".to_string()
                    ))
                    .expect("the caller awaits the reply");
            }
            other => panic!("unexpected command {other:?}"),
        }
        let err = caller.await.expect("task").unwrap_err();
        match err {
            zbus::fdo::Error::Failed(msg) => assert!(
                msg.contains("while recording"),
                "the engine's message must reach the caller, got: {msg}"
            ),
            other => panic!("unexpected error {other:?}"),
        }
    }

    /// The enter-after-paste option at the D-Bus surface: the getter
    /// reads the shared flag, the setter forwards a `SetEnterAfterPaste`
    /// command to the engine loop (which publishes it to the same flag and
    /// persists it), and a dead engine loop is reported instead of
    /// silently dropped.
    #[tokio::test]
    async fn enter_after_paste_getter_setter_contract() {
        let (tx, mut rx) = mpsc::unbounded_channel::<EngineCmd>();
        let state = Arc::new(SharedState::new(BackendSelection::Auto));
        let d = Dictate::new(tx, state.clone(), PathBuf::from("models"));

        // Default is off, and the getter tracks whatever the engine loop
        // publishes to the shared flag.
        assert!(!d.get_enter_after_paste().await);
        state.enter_after_paste().store(true, Ordering::Relaxed);
        assert!(d.get_enter_after_paste().await);
        state.enter_after_paste().store(false, Ordering::Relaxed);

        // The setter forwards the value as a command...
        d.set_enter_after_paste(true).await.expect("live engine");
        match rx.recv().await.expect("a command") {
            EngineCmd::SetEnterAfterPaste(true) => {}
            other => panic!("unexpected command {other:?}"),
        }
        d.set_enter_after_paste(false).await.expect("live engine");
        match rx.recv().await.expect("a command") {
            EngineCmd::SetEnterAfterPaste(false) => {}
            other => panic!("unexpected command {other:?}"),
        }

        // ...and a dead engine loop surfaces as a D-Bus error, not a
        // silent drop.
        let (tx, rx) = mpsc::unbounded_channel::<EngineCmd>();
        drop(rx);
        let d = Dictate::new(tx, state, PathBuf::from("models"));
        let err = d.set_enter_after_paste(true).await.unwrap_err();
        match err {
            zbus::fdo::Error::Failed(msg) => {
                assert!(msg.contains("engine loop"), "unexpected message: {msg}")
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn stable_target_multibyte_prefix_lands_on_char_boundary() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "café");
        tick(&mut live, &mut t, "caffè");
        // The common prefix "caf" ends just before the two-byte \u{e}: the
        // char count must be converted to a byte offset on a char boundary
        // (a wrong offset would panic on the truncate), and the result is
        // capitalized as the first segment's text.
        assert_eq!(live.stable_target(&t), Some("Caf".to_string()));
    }

    /// The default (Deferred) injector task, end to end: partials, a final,
    /// and mid-dictation erasures drive exactly the D-Bus event sequence the
    /// daemon emits. Because the user erases every word before stopping, the
    /// one-shot stop paste is a no-op (no subprocess), so this runs in any
    /// environment, including headless CI.
    #[tokio::test]
    async fn deferred_injector_task_emits_the_documented_event_sequence() {
        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::Deferred,
            true,
            Arc::new(AtomicBool::new(false)),
        ));

        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world".into())))
            .await
            .unwrap();
        out_tx.send(InjectorInput::Erase).await.unwrap();
        out_tx.send(InjectorInput::Erase).await.unwrap();
        // Close the input: the session is stopping, so the (now empty)
        // transcript is pasted once - a no-op here.
        drop(out_tx);
        handle.await.unwrap();

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::SegmentTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("Hello world".into()),
                EngineEvent::TranscriptUpdated("Hello".into()),
                EngineEvent::TranscriptUpdated(String::new()),
            ]
        );
    }

    /// Deferred mode with a mid-dictation undo: the previously untested
    /// `InjectorInput::Undo` branch in the default typing mode. Erase hides
    /// the last partial word, undo restores it (HUD only - Deferred types
    /// nothing until stop), and the restored word still reaches the
    /// committed final. The session ends fully erased again, so the one-shot
    /// stop paste stays a no-op and the test is headless-safe.
    #[tokio::test]
    async fn deferred_injector_task_undoes_a_partial_erase_before_the_final() {
        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::Deferred,
            true,
            Arc::new(AtomicBool::new(false)),
        ));

        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        out_tx.send(InjectorInput::Erase).await.unwrap();
        // The restored word must be visible again before the final.
        out_tx.send(InjectorInput::Undo).await.unwrap();
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world".into())))
            .await
            .unwrap();
        // Fully erase the committed text so the stop paste is a no-op.
        out_tx.send(InjectorInput::Erase).await.unwrap();
        out_tx.send(InjectorInput::Erase).await.unwrap();
        drop(out_tx);
        handle.await.unwrap();

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::TranscriptUpdated("hello".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::SegmentTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("Hello world".into()),
                EngineEvent::TranscriptUpdated("Hello".into()),
                EngineEvent::TranscriptUpdated(String::new()),
            ]
        );
    }

    /// The enter-after-paste flag is read at paste time, not captured at
    /// session start: flipping it after the session is running still
    /// changes what the stop paste does (the settings UI can be toggled
    /// mid-session). The paste itself runs against faked clipboard/ydotool
    /// tools on a sandboxed PATH, so nothing real is touched.
    #[tokio::test]
    async fn deferred_injector_task_reads_the_enter_flag_at_paste_time() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        let log = d.join("ydotool.log");
        make_fake_tool(d, "wl-copy", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "xclip", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(
            d,
            "ydotool",
            &format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n", log.display()),
        );
        let _env = EnvPatch::new(d, true).await;

        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, _ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let enter = Arc::new(AtomicBool::new(false));
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::Deferred,
            true,
            enter.clone(),
        ));

        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world".into())))
            .await
            .unwrap();
        // Flip the option while the session is still running: the paste
        // (which happens when out_tx drops) must see the new value.
        enter.store(true, Ordering::Relaxed);
        drop(out_tx);
        handle.await.unwrap();

        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "key 29:1 47:1 47:0 29:0\nkey 28:1 28:0\n"
        );
    }

    /// The Live-mode (old mvp2 default) injector task, end to end, against a
    /// faked `ydotool` on a sandboxed PATH: pins the documented typing
    /// behavior - nothing is typed until a partial has survived
    /// `STABILITY_PARTIALS` consecutive ticks, the stable prefix is typed
    /// (capitalized, first segment) and extended as it grows, a decoder
    /// revision that shortens the stable prefix is corrected with exactly
    /// that many backspaces, the final converges the buffer to the
    /// committed text, and - unlike Deferred mode - no one-shot paste
    /// happens at session stop.
    #[tokio::test]
    async fn live_injector_task_types_stable_prefix_corrects_tail_and_converges_on_final() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        let log = d.join("ydotool.log");
        // The fake ydotool records each invocation (space-joined args) as
        // one line; the injector task serializes its calls and awaits each
        // one, so the lines appear in exactly the order they were sent.
        make_fake_tool(
            d,
            "ydotool",
            &format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n", log.display()),
        );
        let _env = EnvPatch::new(d, true).await;

        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::Live,
            true,
            Arc::new(AtomicBool::new(false)),
        ));

        // 1: single partial - below the stability threshold, nothing typed.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello wo".into())))
            .await
            .unwrap();
        // 2: stable prefix "hello wo" across the last two partials -> type it.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 3: stable prefix grows to "hello world" -> extend, no backspaces.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 4: decoder revises the tail ("world" -> "worx"): the stable prefix
        //    shrinks to "hello wor" -> exactly two backspaces, nothing typed.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello worx".into())))
            .await
            .unwrap();
        // 5: the final converges the buffer to the committed text.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world.".into())))
            .await
            .unwrap();
        drop(out_tx);
        handle.await.unwrap();

        // Exactly four ydotool invocations: no pre-stability typing, one
        // extension, one backspace correction, one final convergence - and
        // no `key ctrl+v` paste at stop (Live mode never pastes).
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "type -- Hello wo\ntype -- rld\nkey --key-delay 0 14:1 14:0 14:1 14:0\ntype -- ld.\n"
        );

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                EngineEvent::PartialTranscribed("hello wo".into()),
                EngineEvent::TranscriptUpdated("hello wo".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::PartialTranscribed("hello worx".into()),
                EngineEvent::TranscriptUpdated("hello worx".into()),
                EngineEvent::SegmentTranscribed("hello world.".into()),
                EngineEvent::TranscriptUpdated("Hello world.".into()),
            ]
        );
    }

    /// Resilience under a dead `ydotool` (every call exits 1): the session
    /// must survive to the end - the HUD transcript keeps tracking every
    /// partial/erase/final, the final that cannot converge the buffer is
    /// marked `[type failed]` in its `SegmentTranscribed`, and the task
    /// exits cleanly with no stop paste (Live mode never pastes). Also pins
    /// `LiveTyping`'s failure semantics: a failed `apply` does not advance
    /// `typed`, so every retry re-types the full target from scratch
    /// (no incremental diff against text that was never actually typed).
    #[tokio::test]
    async fn live_injector_task_survives_a_failing_ydotool_and_marks_the_final() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        let log = d.join("ydotool.log");
        make_fake_tool(
            d,
            "ydotool",
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\nexit 1\n",
                log.display()
            ),
        );
        let _env = EnvPatch::new(d, true).await;

        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::Live,
            true,
            Arc::new(AtomicBool::new(false)),
        ));

        // 1: single partial - below the stability threshold, nothing typed.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello wo".into())))
            .await
            .unwrap();
        // 2: stable prefix "hello wo" -> first ydotool call, which fails.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 3: the failure must not kill the session: the next tick retries,
        //    re-typing the full target (the typed state never advanced).
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 4: erase while typing is broken: only the HUD updates.
        out_tx.send(InjectorInput::Erase).await.unwrap();
        // 5: the final cannot converge the buffer -> marked event.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world.".into())))
            .await
            .unwrap();
        drop(out_tx);
        handle.await.unwrap();

        // Exactly four failed calls: the stable prefix, the full retype on
        // the next tick, the (failed) erase convergence, and the (failed)
        // final convergence - all from the unchanged (empty) typed state.
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "type -- Hello wo\ntype -- Hello world\ntype -- Hello\ntype -- Hello\n"
        );

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                EngineEvent::PartialTranscribed("hello wo".into()),
                EngineEvent::TranscriptUpdated("hello wo".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::TranscriptUpdated("hello".into()),
                EngineEvent::SegmentTranscribed("[type failed] hello world.".into()),
                EngineEvent::TranscriptUpdated("Hello".into()),
            ]
        );
    }

    /// Mid-dictation erase/undo in `Live` mode against a working `ydotool`
    /// (the other two Live tests cover no-erase and every-call-fails):
    /// `Erase` backspaces the erased word out of the live-typed buffer in
    /// the focused app, `Undo` retypes the restored word immediately, and a
    /// stable target that did not change costs no ydotool call at all.
    #[tokio::test]
    async fn live_injector_task_mid_dictation_erase_and_undo_edit_the_live_buffer() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        let log = d.join("ydotool.log");
        make_fake_tool(
            d,
            "ydotool",
            &format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n", log.display()),
        );
        let _env = EnvPatch::new(d, true).await;

        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::Live,
            true,
            Arc::new(AtomicBool::new(false)),
        ));

        // 1: single partial - below the stability threshold, nothing typed.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello wo".into())))
            .await
            .unwrap();
        // 2: stable prefix "hello wo" across the last two partials -> type it.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 3: stable prefix grows to "hello world" -> extend, no backspaces.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 4: mid-dictation erase (Left arrow): "world" leaves the visible
        //    partial; the live buffer backspaces " world" (6 chars) out.
        out_tx.send(InjectorInput::Erase).await.unwrap();
        // 5: undo (Right arrow): "world" is restored and retyped at once,
        //    so the buffer again equals the visible text.
        out_tx.send(InjectorInput::Undo).await.unwrap();
        // 6: the same partial again: the stable target is unchanged, so no
        //    redundant ydotool call is emitted.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // 7: the final converges the buffer to the committed text.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world.".into())))
            .await
            .unwrap();
        drop(out_tx);
        handle.await.unwrap();

        // Exactly five invocations: two prefix extensions, the erase
        // backspace, the undo retype (leading space -> double space in the
        // $* log), the final convergence (".") - and no `key ctrl+v` paste
        // at stop (Live mode never pastes).
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "type -- Hello wo\ntype -- rld\nkey --key-delay 0 14:1 14:0 14:1 14:0 14:1 14:0 14:1 14:0 14:1 14:0 14:1 14:0\ntype --  world\ntype -- .\n"
        );

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                EngineEvent::PartialTranscribed("hello wo".into()),
                EngineEvent::TranscriptUpdated("hello wo".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                // Erase: no PartialTranscribed, HUD drops the word.
                EngineEvent::TranscriptUpdated("hello".into()),
                // Undo: HUD restores the word.
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::SegmentTranscribed("hello world.".into()),
                EngineEvent::TranscriptUpdated("Hello world.".into()),
            ]
        );
    }

    /// The FinalOnly-mode (MVP1 behavior) injector task, end to end, against
    /// a faked `ydotool` on a sandboxed PATH: pins the documented typing
    /// behavior - partials are *never* typed, even at the exact moment Live
    /// mode would type them (a partial seen `STABILITY_PARTIALS` times in a
    /// row), each `Final` is typed immediately as one chunk that extends the
    /// committed text, a mid-utterance erase/undo leaves the (finals-only)
    /// buffer untouched while the HUD transcript follows, a committed-word
    /// erase backspaces exactly that word from the buffer (undo retypes it),
    /// and - unlike Deferred mode - no one-shot paste happens at session stop.
    #[tokio::test]
    async fn final_only_injector_task_types_each_final_immediately_and_never_partials() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        let log = d.join("ydotool.log");
        make_fake_tool(
            d,
            "ydotool",
            &format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n", log.display()),
        );
        let _env = EnvPatch::new(d, true).await;

        let (out_tx, out_rx) = mpsc::channel::<InjectorInput>(8);
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let handle = tokio::spawn(injector_task(
            out_rx,
            ev_tx,
            TypingMode::FinalOnly,
            true,
            Arc::new(AtomicBool::new(false)),
        ));

        // Two identical partials: in Live mode the second one crosses the
        // stability threshold and gets typed; FinalOnly must not type.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello".into())))
            .await
            .unwrap();
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("hello world".into())))
            .await
            .unwrap();
        // The final is typed immediately, one chunk, capitalized.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("hello world".into())))
            .await
            .unwrap();
        // Two more identical partials: still nothing typed.
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("next thing".into())))
            .await
            .unwrap();
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Partial("next thing".into())))
            .await
            .unwrap();
        // Erasing the live partial word leaves the (finals-only) buffer
        // unchanged; the HUD transcript follows both the erase and the undo.
        out_tx.send(InjectorInput::Erase).await.unwrap();
        out_tx.send(InjectorInput::Undo).await.unwrap();
        // The second final extends the buffer by exactly the new chunk
        // (leading space and all, since the new segment is capitalized).
        out_tx
            .send(InjectorInput::Asr(AsrOutput::Final("next thing".into())))
            .await
            .unwrap();
        // A committed-word erase backspaces exactly that word; undo retypes it.
        out_tx.send(InjectorInput::Erase).await.unwrap();
        out_tx.send(InjectorInput::Undo).await.unwrap();
        drop(out_tx);
        handle.await.unwrap();

        // Exactly four invocations: two final chunks, one backspace
        // correction, one retype - no partial typing anywhere, and no
        // `key ctrl+v` paste at stop (FinalOnly never pastes).
        assert_eq!(
            std::fs::read_to_string(&log).unwrap(),
            "type -- Hello world\ntype --  Next thing\nkey --key-delay 0 14:1 14:0 14:1 14:0 14:1 14:0 14:1 14:0 14:1 14:0 14:1 14:0\ntype --  thing\n"
        );

        let mut events = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                EngineEvent::PartialTranscribed("hello".into()),
                EngineEvent::TranscriptUpdated("hello".into()),
                EngineEvent::PartialTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("hello world".into()),
                EngineEvent::SegmentTranscribed("hello world".into()),
                EngineEvent::TranscriptUpdated("Hello world".into()),
                EngineEvent::PartialTranscribed("next thing".into()),
                EngineEvent::TranscriptUpdated("Hello world next thing".into()),
                EngineEvent::PartialTranscribed("next thing".into()),
                EngineEvent::TranscriptUpdated("Hello world next thing".into()),
                EngineEvent::TranscriptUpdated("Hello world next".into()),
                EngineEvent::TranscriptUpdated("Hello world next thing".into()),
                EngineEvent::SegmentTranscribed("next thing".into()),
                EngineEvent::TranscriptUpdated("Hello world Next thing".into()),
                EngineEvent::TranscriptUpdated("Hello world Next".into()),
                EngineEvent::TranscriptUpdated("Hello world Next thing".into()),
            ]
        );
    }

    /// The streaming pipeline task, end to end, on the real model + real
    /// speech (silently skipped when the repo's `models/` dir has no
    /// streaming backend or its test WAV): feed a 16 kHz utterance in
    /// 512-sample frames slightly slower than real time, so the 150 ms
    /// wall-clock partial tick actually fires while the VAD detects speech
    /// (a burst feed would finish before the first tick), and pin the
    /// documented contract: live `Partial`s are emitted while the utterance
    /// is in progress, all of them before a single `Final` that the VAD
    /// commits at the utterance's trailing silence.
    // The model-serialization lock is a bare unit flag whose whole purpose
    // is to span the test's model load *and* decode phase, so holding it
    // across the awaits is intentional (the sync real-model tests in asr/
    // vad hold it the same way; a tokio mutex would not work there).
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn stream_task_emits_live_partials_then_one_final_for_real_utterance() {
        let _lock = model_lock();
        let Some(models) = repo_models_dir() else {
            return;
        };
        let asr = match Asr::new(&models, 2, BackendSelection::Streaming) {
            Ok(a) => a,
            Err(_) => return,
        };
        // Use the test WAV shipped with whichever streaming model dir is
        // installed (both carry the same "After early nightfall..." file).
        let wav = if let Some(p) = Asr::find_nemotron(&models) {
            // The 3.5 model ships per-language wavs (en.wav, ...); older
            // dirs ship 0.wav.
            let en = p.dir.join("test_wavs/en.wav");
            if en.is_file() {
                en
            } else {
                p.dir.join("test_wavs/0.wav")
            }
        } else if let Ok(p) = Asr::resolve_zipformer_paths(&models) {
            p.dir.join("test_wavs/0.wav")
        } else {
            return;
        };
        if !wav.is_file() {
            return;
        }
        let vad = match Vad::new(&VadConfig::from_models_dir(&models)) {
            Ok(v) => v,
            Err(_) => return,
        };
        let wave =
            sherpa_onnx::Wave::read(wav.to_str().expect("utf-8 path")).expect("read test wav");
        assert_eq!(wave.sample_rate(), 16000, "fixture must be 16 kHz");
        let frames: Vec<Vec<f32>> = wave.samples().chunks(512).map(|c| c.to_vec()).collect();

        let (frames_tx, frames_rx) = mpsc::channel::<Vec<f32>>(128);
        let (out_tx, mut out_rx) = mpsc::channel::<InjectorInput>(16);
        let handle = tokio::spawn(stream_task(
            vad,
            std::sync::Arc::new(asr),
            frames_rx,
            out_tx,
        ));

        // Pace the first frames (20 ms per 32 ms frame, ~1.6x real time)
        // until the first live partial arrives, then burst the rest: the
        // trailing silence inside the WAV is what finalizes the utterance.
        let mut fed = 0;
        for frame in &frames {
            frames_tx.send(frame.clone()).await.unwrap();
            fed += 1;
            tokio::time::sleep(Duration::from_millis(20)).await;
            if matches!(
                out_rx.try_recv(),
                Ok(InjectorInput::Asr(AsrOutput::Partial(_)))
            ) {
                break;
            }
        }
        for frame in &frames[fed..] {
            frames_tx.send(frame.clone()).await.unwrap();
        }
        // Audio source ended: the task flushes (nothing left, the trailing
        // silence already finalized the utterance) and exits.
        drop(frames_tx);
        handle.await.unwrap();

        let mut outputs = Vec::new();
        while let Ok(input) = out_rx.try_recv() {
            outputs.push(input);
        }
        let final_idx = outputs
            .iter()
            .position(|o| matches!(o, InjectorInput::Asr(AsrOutput::Final(_))));
        let mut partials = 0;
        let mut finals = Vec::new();
        for (idx, input) in outputs.iter().enumerate() {
            match input {
                InjectorInput::Asr(AsrOutput::Partial(_)) => {
                    partials += 1;
                    assert!(
                        final_idx.is_none_or(|f| idx < f),
                        "a partial arrived after the final"
                    );
                }
                InjectorInput::Asr(AsrOutput::Final(f)) => finals.push(f.clone()),
                other => panic!("unexpected input: {other:?}"),
            }
        }
        assert!(
            partials >= 1,
            "no live partials were emitted ({:?} outputs)",
            outputs.len()
        );
        assert_eq!(finals.len(), 1, "exactly one final expected: {finals:?}");
        crate::asr::assert_test_wav_content(&wav, &finals[0], "unexpected final");
    }

    /// The batch pipeline (Moonshine path), end to end, on the real VAD +
    /// real Moonshine model + real speech (silently skipped when `models/`
    /// lacks the Moonshine backend, its VAD, or a 16 kHz test WAV): feed a
    /// 16 kHz utterance in 512-sample frames in one burst (the batch path
    /// has no wall-clock cadence, unlike `stream_task`) through the exact
    /// production wiring - `vad_task` (ring-padded segments) -> `asr_task`
    /// - and pin the documented contract: exactly one `Final` per
    /// utterance, and - unlike the streaming path - never a `Partial`.
    // The model-serialization lock is a bare unit flag whose whole purpose
    // is to span the test's model load *and* decode phase, so holding it
    // across the awaits is intentional (the sync real-model tests in asr/
    // vad hold it the same way; a tokio mutex would not work there).
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn batch_pipeline_emits_one_final_per_utterance_and_no_partials() {
        let _lock = model_lock();
        let Some(models) = repo_models_dir() else {
            return;
        };
        let asr = match Asr::new(&models, 2, BackendSelection::Moonshine) {
            Ok(a) => a,
            Err(_) => return,
        };
        let vad = match Vad::new(&VadConfig::from_models_dir(&models)) {
            Ok(v) => v,
            Err(_) => return,
        };
        // The 16 kHz fixture ships with the streaming model dirs (the
        // Moonshine dir's own test WAV is 24 kHz and would garble the
        // 16 kHz-only VAD), same selection as the streaming pipeline test.
        let wav = if let Some(p) = Asr::find_nemotron(&models) {
            // The 3.5 model ships per-language wavs (en.wav, ...); older
            // dirs ship 0.wav.
            let en = p.dir.join("test_wavs/en.wav");
            if en.is_file() {
                en
            } else {
                p.dir.join("test_wavs/0.wav")
            }
        } else if let Ok(p) = Asr::resolve_zipformer_paths(&models) {
            p.dir.join("test_wavs/0.wav")
        } else {
            return;
        };
        if !wav.is_file() {
            return;
        }
        let wave =
            sherpa_onnx::Wave::read(wav.to_str().expect("utf-8 path")).expect("read test wav");
        assert_eq!(wave.sample_rate(), 16000, "fixture must be 16 kHz");
        let frames: Vec<Vec<f32>> = wave.samples().chunks(512).map(|c| c.to_vec()).collect();

        // The exact wiring `Engine::start` uses for the batch backend,
        // including the 30 s lookback ring the VAD task slices padding
        // from (max segment 20 s + padding).
        let (frames_tx, frames_rx) = mpsc::channel::<Vec<f32>>(128);
        let (segs_tx, segs_rx) = mpsc::channel::<Vec<f32>>(16);
        let (out_tx, mut out_rx) = mpsc::channel::<InjectorInput>(16);
        let vad_handle = tokio::spawn(vad_task(
            vad,
            AudioRing::new(30 * audio::SAMPLE_RATE as usize),
            frames_rx,
            segs_tx,
        ));
        let asr_handle = tokio::spawn(asr_task(std::sync::Arc::new(asr), segs_rx, out_tx));

        // One burst: the VAD finalizes the utterance on the trailing
        // silence inside the WAV; when the source ends, `vad_task` flushes
        // (nothing left) and exits, closing the segment channel, which
        // ends `asr_task` after it drains.
        for frame in &frames {
            frames_tx.send(frame.clone()).await.unwrap();
        }
        drop(frames_tx);
        vad_handle.await.unwrap();
        asr_handle.await.unwrap();

        let mut finals = Vec::new();
        while let Ok(input) = out_rx.try_recv() {
            match input {
                // The batch path has no live hypotheses: only finals.
                InjectorInput::Asr(AsrOutput::Final(text)) => finals.push(text),
                other => panic!("the batch path never emits partials: {other:?}"),
            }
        }
        assert_eq!(finals.len(), 1, "the WAV holds one utterance: {finals:?}");
        crate::asr::assert_test_wav_content(&wav, &finals[0], "unexpected final");
    }

    /// Engine state-machine lifecycle, end to end: the documented
    /// Idle <-> Recording contract. While idle every command (stop, erase,
    /// undo) is a silent no-op; a second start while recording is
    /// rejected; and `stop()` drains the pipeline *before* emitting the
    /// final `StateChanged("Idle")` (the ordering the HUD relies on), so
    /// over the whole session the state changes are exactly Recording,
    /// then Idle. Skipped when the models are not installed; Moonshine
    /// keeps the load fast because the lifecycle is backend-independent.
    /// The real PipeWire capture runs when available (a failed capture
    /// just exits its thread early and the lifecycle still completes); the
    /// one-shot Deferred-mode stop paste is sandboxed to faked
    /// clipboard/ydotool tools so that even a real session - and any
    /// ambient speech it might transcribe - can never touch the user's
    /// clipboard or focused window.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn engine_lifecycle_idle_noops_double_start_guard_and_drain_order() {
        let _lock = model_lock();
        let Some(models) = repo_models_dir() else {
            return;
        };
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        // No-op stand-ins for every tool the session could invoke (the
        // stop-time deferred paste and any Live-mode typing, if this
        // selection ever changes).
        make_fake_tool(d, "wl-copy", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "xclip", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "ydotool", "#!/bin/sh\nexit 0\n");
        let _env = EnvPatch::new(d, true).await;

        let (events_tx, mut events_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let mut engine = match Engine::load(
            &models,
            events_tx,
            BackendSelection::Moonshine,
            TypingMode::Deferred,
            Arc::new(AtomicBool::new(false)),
        )
        .await
        {
            Ok(e) => e,
            Err(_) => return,
        };

        // Idle: no session, and every command is a silent no-op.
        assert!(!engine.is_recording());
        engine.stop().await;
        engine.erase_last().await;
        engine.undo_last().await;
        assert!(
            events_rx.try_recv().is_err(),
            "commands while idle must not emit events"
        );

        // Start: the session runs and a second start is rejected.
        engine.start().await.expect("start with loaded models");
        assert!(engine.is_recording());
        let err = engine.start().await.unwrap_err().to_string();
        assert!(err.contains("already recording"), "unexpected error: {err}");

        // Stop: the pipeline drains before the final Idle, so over the
        // whole session the state changes are exactly Recording, then Idle
        // (transcript/partial/segment events may sit between them).
        engine.stop().await;
        assert!(!engine.is_recording());
        let states: Vec<String> = {
            let mut evs = Vec::new();
            while let Ok(ev) = events_rx.try_recv() {
                evs.push(ev)
            }
            evs.into_iter()
                .filter_map(|ev| match ev {
                    EngineEvent::StateChanged(s) => Some(s),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            states,
            vec!["Recording".to_string(), "Idle".to_string()],
            "state changes must be exactly Recording, then Idle"
        );

        // Idle again: stop is a silent no-op.
        engine.stop().await;
        assert!(
            events_rx.try_recv().is_err(),
            "stopping while idle must not emit events"
        );
    }

    /// The settings UI's model-switch contract on a real engine: a switch
    /// while recording is rejected (the running pipeline holds the current
    /// model and its decode state) and the engine keeps the backend it
    /// has; once idle, the swap loads the new backend and the engine stays
    /// usable on it. Skipped unless at least two backends are installed
    /// under `models/` (a swap needs a second model to load); the stop-time
    /// Deferred paste is sandboxed to faked tools, like the lifecycle test.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn set_backend_rejected_while_recording_and_swaps_when_idle() {
        let _lock = model_lock();
        let Some(models) = repo_models_dir() else {
            return;
        };
        let available = crate::asr::available_backends(&models);
        if available.len() < 2 {
            return; // need two backends to prove a swap
        }
        // Prefer Moonshine as the initial backend (fastest to load); the
        // swap target is any other installed backend.
        let first = if available.contains(&BackendSelection::Moonshine) {
            BackendSelection::Moonshine
        } else {
            available[0]
        };
        let second = available
            .iter()
            .copied()
            .find(|b| *b != first)
            .expect("at least two backends available");
        let kind_of = |sel: BackendSelection| match sel {
            BackendSelection::Nemotron => AsrKind::Nemotron,
            BackendSelection::Zipformer => AsrKind::Zipformer,
            _ => AsrKind::Moonshine,
        };

        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        make_fake_tool(d, "wl-copy", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "xclip", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "ydotool", "#!/bin/sh\nexit 0\n");
        let _env = EnvPatch::new(d, true).await;

        let (events_tx, _events_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let mut engine = match Engine::load(
            &models,
            events_tx,
            first,
            TypingMode::Deferred,
            Arc::new(AtomicBool::new(false)),
        )
        .await
        {
            Ok(e) => e,
            Err(_) => return, // models corrupt or unloadable in this env
        };
        assert_eq!(engine.asr.kind(), kind_of(first));

        // Idle: the swap works and the engine reports the new backend.
        engine.set_backend(second).await.expect("idle swap");
        assert_eq!(engine.asr.kind(), kind_of(second));

        // Recording: the swap is rejected with the documented message and
        // the engine keeps the backend it has.
        engine.start().await.expect("start with loaded models");
        let err = engine.set_backend(first).await.unwrap_err().to_string();
        assert!(err.contains("while recording"), "unexpected error: {err}");
        assert_eq!(engine.asr.kind(), kind_of(second));
        engine.stop().await;

        // After the stop, the rejected swap works.
        engine.set_backend(first).await.expect("swap after stop");
        assert_eq!(engine.asr.kind(), kind_of(first));
    }

    /// A `start()` that fails after `Engine::load` must leave no capture
    /// thread behind and leave the engine fully usable: here the VAD model
    /// is corrupted on disk *after* the load, so the load succeeds but the
    /// per-start `Vad::new` fails. Because `start()` creates the VAD before
    /// it starts the capture, the failed start strands nothing - with
    /// `self.session` still None no `stop()` could ever have reached an
    /// abandoned capture thread, and one whose process callback never fires
    /// (no capture source) would hold the mic and its PipeWire connection
    /// forever. The capture thread is observable as the OS thread named
    /// "saytype-audio"; all real-model tests serialize under
    /// `model_lock()`, so the count is deterministic. Model files are
    /// copied to a temp dir first, so the shared `models/` (and any live
    /// daemon reading it) is never touched.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn failed_start_leaves_no_capture_thread_and_engine_stays_usable() {
        let _lock = model_lock();
        let Some(models) = repo_models_dir() else {
            return;
        };

        // Copy the files Engine::load + start() need (VAD + Moonshine dir)
        // into a temp models dir; the corruption below must never touch the
        // shared models/ (a live daemon loads the VAD per start()).
        let tmp = tempfile::tempdir().unwrap();
        let m = tmp.path();
        let vad_src = models.join("silero_vad.onnx");
        if !vad_src.is_file() {
            return;
        }
        std::fs::copy(&vad_src, m.join("silero_vad.onnx")).unwrap();
        let mut copied_moonshine = false;
        for entry in std::fs::read_dir(&models).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir()
                && p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("sherpa-onnx-moonshine")
            {
                let dst = m.join(p.file_name().unwrap());
                std::fs::create_dir_all(&dst).unwrap();
                for f in [
                    "encoder_model.ort",
                    "decoder_model_merged.ort",
                    "tokens.txt",
                ] {
                    let src = p.join(f);
                    if src.is_file() {
                        std::fs::copy(&src, dst.join(f)).unwrap();
                    }
                }
                copied_moonshine = true;
            }
        }
        if !copied_moonshine {
            return;
        }

        // No-op stand-ins for every tool the successful session below
        // could invoke (the stop-time deferred paste).
        let tools = tempfile::tempdir().unwrap();
        let d = tools.path();
        make_fake_tool(d, "wl-copy", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "xclip", "#!/bin/sh\ncat > /dev/null\n");
        make_fake_tool(d, "ydotool", "#!/bin/sh\nexit 0\n");
        let _env = EnvPatch::new(d, true).await;

        let (events_tx, mut events_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let mut engine = match Engine::load(
            m,
            events_tx,
            BackendSelection::Moonshine,
            TypingMode::Deferred,
            Arc::new(AtomicBool::new(false)),
        )
        .await
        {
            Ok(e) => e,
            Err(_) => return,
        };

        assert_eq!(capture_thread_count(), 0, "no capture thread before start");

        // Corrupt the VAD after the load: start() must fail cleanly, and
        // because the capture starts only after the VAD is created, a
        // failed start strands no thread.
        let vad_copy = m.join("silero_vad.onnx");
        std::fs::write(&vad_copy, b"not a model").unwrap();
        let err = engine.start().await.unwrap_err().to_string();
        assert!(
            err.contains("corrupt or incomplete"),
            "expected the corrupt-model error, got: {err}"
        );
        assert!(!engine.is_recording());

        // A failed start must not have started the capture thread at all.
        // Sample for a while rather than counting once: a thread spawned
        // just before the count may not be registered in /proc/self/task
        // yet, and a (bug) leaked thread self-heals within ~100 ms once
        // its next frame send fails - on a system whose capture callback
        // never fires it would live forever. Sampling the whole window
        // catches every case the single count could miss.
        let mut observed = 0;
        for _ in 0..20 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            observed = observed.max(capture_thread_count());
        }
        assert_eq!(
            observed, 0,
            "a failed start must not leave a capture thread behind"
        );

        // The engine stays usable: recover the model, and a normal
        // session runs and stops cleanly.
        std::fs::copy(&vad_src, &vad_copy).unwrap();
        engine.start().await.expect("start after a failed start");
        assert!(engine.is_recording());
        engine.stop().await;
        assert_eq!(
            capture_thread_count(),
            0,
            "stop must have ended the session's capture thread"
        );
        let states: Vec<String> = {
            let mut evs = Vec::new();
            while let Ok(ev) = events_rx.try_recv() {
                evs.push(ev)
            }
            evs.into_iter()
                .filter_map(|ev| match ev {
                    EngineEvent::StateChanged(s) => Some(s),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            states,
            vec!["Recording".to_string(), "Idle".to_string()],
            "the post-failure session's state changes must be exactly Recording, then Idle"
        );
    }

    /// Count live OS threads named "saytype-audio" (the capture thread);
    /// 0 on non-Linux (the helper's assertions then trivially hold and the
    /// test degrades to the error/state checks).
    fn capture_thread_count() -> usize {
        let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
            return 0;
        };
        let mut n = 0;
        for entry in entries.flatten() {
            let comm = format!(
                "/proc/self/task/{}/comm",
                entry.file_name().to_string_lossy()
            );
            if std::fs::read_to_string(&comm)
                .map(|s| s.trim() == "saytype-audio")
                .unwrap_or(false)
            {
                n += 1;
            }
        }
        n
    }
}

#[cfg(test)]
mod double_erase_regression {
    //! Regression coverage for a real bug: two Left-arrow presses in quick
    //! succession during live dictation could silently erase the wrong
    //! word (or none at all) and desync the undo stack from what was
    //! visibly typed. Root cause: `Transcript::feed_partial` used to treat
    //! any growth in the decoder's live hypothesis as "the user kept
    //! talking" and permanently retired pending erasures on the spot -
    //! but `saytype --stream-test` on a real recording shows the streaming
    //! decoder grows its partial roughly every 500-600ms *continuously*
    //! while speaking, which is well within human key-press cadence. A
    //! press, then one ordinary decoder tick, then a second press would
    //! make the first erasure permanent and retarget the second press at
    //! whatever word just streamed in, not the word the user meant.

    use super::*;

    fn tick(live: &mut LiveTyping, t: &mut Transcript, text: &str) {
        t.feed_partial(text);
        live.push_partial(text);
    }

    #[test]
    fn double_erase_without_intervening_tick() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the quick brown fox");
        tick(&mut live, &mut t, "the quick brown fox");
        assert_eq!(
            live.stable_target(&t),
            Some("The quick brown fox".to_string())
        );
        assert!(t.erase_last());
        assert!(t.erase_last());
        assert_eq!(t.display(), "the quick");
        assert_eq!(live.stable_target(&t), Some("The quick".to_string()));
    }

    // A VAD auto-commit (0.8s pause) lands between the user's two presses:
    // press 1 erases "fox" (pending, mid-partial), the pause auto-commits
    // the utterance, then press 2 arrives. It must still target "brown".
    #[test]
    fn erase_commit_erase_targets_the_right_word() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the quick brown fox");
        tick(&mut live, &mut t, "the quick brown fox");
        assert!(t.erase_last()); // "fox" pending-erased
        t.feed_final("the quick brown fox"); // same tokens: no growth
        live.commit_segment();
        assert_eq!(t.display(), "The quick brown");
        assert!(t.erase_last()); // press 2: must erase "brown", not "fox"
        assert_eq!(t.display(), "The quick");
    }

    // The regression itself: a new word streams in between the user's two
    // presses purely from ordinary decoder cadence (not a deliberate new
    // utterance). Whichever word each press actually lands on (that is
    // inherently racy against a live decoder), neither erasure may be
    // silently made permanent, and both must stay undoable, LIFO.
    #[test]
    fn erase_twice_survives_a_decoder_tick_in_between() {
        let mut live = LiveTyping::new();
        let mut t = Transcript::new();
        tick(&mut live, &mut t, "the quick brown fox");
        tick(&mut live, &mut t, "the quick brown fox");
        assert!(t.erase_last()); // press 1: "fox" pending-erased
        assert_eq!(t.display(), "the quick brown");
        // One ordinary decoder tick with a new word, before press 2 lands.
        tick(&mut live, &mut t, "the quick brown fox jumps");
        // "fox" must still be pending (not silently made permanent), still
        // hidden from the now-longer partial.
        assert_eq!(t.display(), "the quick brown jumps");
        assert!(t.erase_last()); // press 2: erases the new tail, "jumps"
        assert_eq!(t.display(), "the quick brown");
        // Both erasures are still restorable, LIFO.
        assert!(t.undo_last());
        assert_eq!(t.display(), "the quick brown jumps");
        assert!(t.undo_last());
        assert_eq!(t.display(), "the quick brown fox jumps");
    }
}
