//! Recording mode: dual-track interview/session recorder.
//!
//! Unlike the dictation daemon (which injects text into the focused app),
//! recording mode never types anything anywhere: it captures TWO audio
//! tracks at once - the microphone (the user) and the desktop audio (the
//! remote end of a call, via the default sink's monitor) - runs each track
//! through VAD + ASR independently, and writes a timestamped, speaker-labeled
//! transcript plus the raw audio as WAV.
//!
//! Track identity IS speaker identity: the mic track is always the user, the
//! remote track is always the other side. No speaker diarization is needed
//! (and none is attempted) - the only ambiguous case is simultaneous speech,
//! which shows up as two segments at overlapping timestamps.
//!
//! Output layout (inside the output directory):
//!
//! - `mic.wav` / `remote.wav` - 16 kHz mono 16-bit PCM, everything captured,
//!   written incrementally (a recording can run for hours).
//! - `transcript.md` / `transcript.json` - rewritten after every transcribed
//!   segment: `- **[m:ss] Speaker:** text` lines (md) or a JSON array.
//!
//! Timestamps come from the VAD's absolute sample index on each track's ring
//! (both rings start at zero when capture starts), so they are drift-free and
//! directly comparable across the two tracks.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::sync::{mpsc, oneshot};

use crate::asr::{Asr, BackendSelection};
use crate::audio;
use crate::vad::{self, AudioRing, Vad, POST_PAD_MS, PRE_PAD_MS};

/// Which physical track a segment came from. The track is the speaker: the
/// mic track is the person wearing the headset, the remote track is whatever
/// the computer is playing (the other side of the call).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Track {
    Mic,
    Remote,
}

/// One finalized utterance: padded audio plus where it sits on its track's
/// timeline (the absolute 16 kHz sample index of the segment's first sample,
/// as reported by the VAD).
struct RawSegment {
    track: Track,
    start_sample: i64,
    samples: Vec<f32>,
}

/// A transcribed utterance, ready for the transcript files.
#[derive(Debug, Clone)]
struct Entry {
    start_s: f32,
    speaker: String,
    text: String,
}

/// Everything the recording run needs beyond the model selection.
pub struct RecordOptions {
    /// Output directory (created if missing): WAVs + transcript files.
    pub out_dir: PathBuf,
    /// Label for the microphone track in the transcript.
    pub mic_label: String,
    /// Label for the desktop-audio track in the transcript.
    pub remote_label: String,
    /// Optional node id pinning the mic track to a specific device
    /// (`None` = system default input).
    pub mic_node: Option<u32>,
    /// Optional node id pinning the desktop-audio track to a specific sink
    /// (`None` = discovered default sink).
    pub remote_node: Option<u32>,
}

/// Run one recording session: load the model, capture both tracks until
/// Ctrl+C (or until capture dies on its own), transcribe every utterance,
/// and finalize the transcript files.
pub async fn run(
    models_dir: &Path,
    selection: BackendSelection,
    opts: &RecordOptions,
) -> Result<()> {
    // Load the ASR model first: a bad model dir must fail before any file
    // is created or any audio is captured.
    let asr = {
        let dir = models_dir.to_path_buf();
        tokio::task::spawn_blocking(move || Asr::new(&dir, 4, selection))
            .await
            .context("ASR load task panicked")??
    };

    std::fs::create_dir_all(&opts.out_dir)
        .with_context(|| format!("cannot create output dir {:?}", opts.out_dir))?;
    let started = local_time_string();

    let (mic_tx, mic_rx) = mpsc::channel::<Vec<f32>>(256);
    let (remote_tx, remote_rx) = mpsc::channel::<Vec<f32>>(256);
    let (exited_tx, mut exited_rx) = oneshot::channel::<()>();
    let capture = audio::start_dual_capture(
        mic_tx,
        remote_tx,
        exited_tx,
        opts.mic_node,
        opts.remote_node,
    )
    .map_err(|e| anyhow::anyhow!("cannot start dual capture: {e}"))?;
    tracing::info!(
        "recording to {:?} (mic='{}', remote='{}')",
        opts.out_dir,
        opts.mic_label,
        opts.remote_label
    );

    let (seg_tx, seg_rx) = mpsc::channel::<RawSegment>(32);
    let mic_wav =
        WavWriter::create(&opts.out_dir.join("mic.wav")).context("cannot create mic.wav")?;
    let remote_wav =
        WavWriter::create(&opts.out_dir.join("remote.wav")).context("cannot create remote.wav")?;
    let mic_task = tokio::spawn(track_task(
        Track::Mic,
        models_dir.to_path_buf(),
        mic_rx,
        seg_tx.clone(),
        mic_wav,
    ));
    let remote_task = tokio::spawn(track_task(
        Track::Remote,
        models_dir.to_path_buf(),
        remote_rx,
        seg_tx.clone(),
        remote_wav,
    ));
    drop(seg_tx);
    let worker = tokio::spawn(transcribe_worker(
        asr,
        seg_rx,
        opts.out_dir.clone(),
        started.clone(),
        opts.mic_label.clone(),
        opts.remote_label.clone(),
    ));

    // Stop on Ctrl+C; also stop if the capture thread dies on its own (a
    // capture error is fatal for the recording), so the pipeline always
    // finalizes the same way: flush trailing speech, drain the transcript,
    // close the WAVs.
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("interrupt received; finishing recording");
            capture.request_stop();
        }
        _ = &mut exited_rx => {
            tracing::info!("capture thread exited; finishing recording");
        }
    }
    // The capture thread may still be tearing down its PipeWire session;
    // join it off the runtime so a slow shutdown cannot block a worker.
    tokio::task::spawn_blocking(move || capture.join())
        .await
        .context("capture join task panicked")?;

    let (mic_res, remote_res) = tokio::join!(mic_task, remote_task);
    mic_res.context("mic track task panicked")??;
    remote_res.context("remote track task panicked")??;
    let segments = worker.await.context("transcribe task panicked")??;
    println!("recorded {segments} segment(s) -> {:?}", opts.out_dir);
    Ok(())
}

/// One track's pipeline: write every frame to its WAV, run the track's VAD,
/// and emit padded segments. Runs until the capture channel closes (capture
/// stopped or died), then flushes the trailing speech and finishes the WAV.
async fn track_task(
    track: Track,
    models_dir: PathBuf,
    mut frames_rx: mpsc::Receiver<Vec<f32>>,
    seg_tx: mpsc::Sender<RawSegment>,
    mut wav: WavWriter,
) -> Result<()> {
    let cfg = vad::VadConfig::from_models_dir(&models_dir);
    let vad = Vad::new(&cfg).context("VAD model load failed")?;
    let mut ring = AudioRing::new(30 * audio::SAMPLE_RATE as usize);
    while let Some(frame) = frames_rx.recv().await {
        wav.write_samples(&frame).context("WAV write failed")?;
        ring.push(&frame);
        vad.feed(&frame);
        drain_segments(&vad, &ring, track, &seg_tx).await;
    }
    // Source ended: flush any trailing utterance the VAD was still holding,
    // then close the WAV with its real size.
    vad.flush();
    drain_segments(&vad, &ring, track, &seg_tx).await;
    wav.finish().context("WAV finish failed")?;
    Ok(())
}

/// Drain finalized VAD segments into padded utterances (same pre/post padding
/// policy as the daemon's batch path, so the first word's attack and the last
/// word's tail are not clipped). Skips sub-100 ms blips.
async fn drain_segments(
    vad: &Vad,
    ring: &AudioRing,
    track: Track,
    seg_tx: &mpsc::Sender<RawSegment>,
) {
    let pre = (PRE_PAD_MS * audio::SAMPLE_RATE / 1000) as i64;
    let post = (POST_PAD_MS * audio::SAMPLE_RATE / 1000) as i64;
    while let Some((samples, start)) = vad.take_segment() {
        if samples.len() < audio::SAMPLE_RATE as usize / 10 {
            continue;
        }
        let begin = start - pre;
        let end = start + samples.len() as i64 + post;
        let padded = ring.slice(begin, end);
        if seg_tx
            .send(RawSegment {
                track,
                start_sample: start,
                samples: padded,
            })
            .await
            .is_err()
        {
            return; // worker gone
        }
    }
}

/// Transcription worker: owns the ASR engine, consumes segments in finalize
/// order, decodes each one, and rewrites the transcript files after every
/// segment (so a crash or Ctrl+C mid-recording still leaves everything
/// transcribed so far on disk). Entries are kept sorted by start time, so
/// the two tracks interleave chronologically in the output.
async fn transcribe_worker(
    asr: Asr,
    mut seg_rx: mpsc::Receiver<RawSegment>,
    out_dir: PathBuf,
    started: String,
    mic_label: String,
    remote_label: String,
) -> Result<usize> {
    let asr = Arc::new(asr);
    let mut entries: Vec<Entry> = Vec::new();
    let mut count = 0usize;
    // Create the transcript files up front (empty) so the user can see the
    // output directory is live.
    write_transcript_files(&out_dir, &started, &entries)?;
    while let Some(seg) = seg_rx.recv().await {
        count += 1;
        let samples = seg.samples;
        let asr = asr.clone();
        let (text, elapsed) = tokio::task::spawn_blocking(move || asr.transcribe(&samples))
            .await
            .context("transcribe task panicked")?;
        let start_s = seg.start_sample.max(0) as f32 / audio::SAMPLE_RATE as f32;
        let speaker = if seg.track == Track::Mic {
            mic_label.clone()
        } else {
            remote_label.clone()
        };
        let text = text.trim().to_string();
        tracing::info!("[{}] {speaker}: {text} ({elapsed:?})", format_ts(start_s));
        if text.is_empty() {
            // Decoded to nothing (noise blip that passed the VAD): keep the
            // audio, skip the transcript line.
            continue;
        }
        println!("[{}] {speaker}: {text}", format_ts(start_s));
        entries.push(Entry {
            start_s,
            speaker,
            text,
        });
        entries.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
        write_transcript_files(&out_dir, &started, &entries).context("transcript write failed")?;
    }
    Ok(count)
}

fn write_transcript_files(out_dir: &Path, started: &str, entries: &[Entry]) -> std::io::Result<()> {
    std::fs::write(
        out_dir.join("transcript.md"),
        render_markdown(started, entries),
    )?;
    std::fs::write(
        out_dir.join("transcript.json"),
        render_json(started, entries),
    )
}

/// `- **[m:ss] Speaker:** text` lines under a small header.
fn render_markdown(started: &str, entries: &[Entry]) -> String {
    let mut s = format!(
        "# saytype recording\n\n- Started: {started}\n- Segments: {}\n\n",
        entries.len()
    );
    for e in entries {
        s.push_str(&format!(
            "- **[{ts}] {speaker}:** {text}\n",
            ts = format_ts(e.start_s),
            speaker = e.speaker,
            text = e.text
        ));
    }
    s
}

/// Machine-readable counterpart of [`render_markdown`]. Hand-rolled (no
/// serde dependency): the format is tiny and fixed.
fn render_json(started: &str, entries: &[Entry]) -> String {
    let mut s = String::from("{\"started\":");
    s.push_str(&json_string(started));
    s.push_str(",\"segments\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"t\":");
        s.push_str(&format!("{:.3}", e.start_s));
        s.push_str(",\"speaker\":");
        s.push_str(&json_string(&e.speaker));
        s.push_str(",\"text\":");
        s.push_str(&json_string(&e.text));
        s.push('}');
    }
    s.push_str("]}\n");
    s
}

/// Minimal JSON string escaping (quotes, backslash, control characters).
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `"m:ss"` (or `"h:mm:ss"` past an hour) from a seconds count.
pub fn format_ts(secs: f32) -> String {
    let total = secs.max(0.0) as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// Local wall-clock time as `YYYY-MM-DD HH:MM:SS` (for the transcript
/// header). Falls back to a placeholder if the system clock is unusable.
pub fn local_time_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    // SAFETY: `tm` is a valid out parameter; `localtime_r` is thread-safe
    // (unlike `localtime`) and writes only into it.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return "unknown time".to_string();
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// Local wall-clock time as `YYYYMMDD-HHMMSS` (for the default output
/// directory name).
pub fn dir_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    // SAFETY: see `local_time_string`.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return "unknown-time".to_string();
    }
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// Incremental 16 kHz mono 16-bit PCM WAV writer. Samples are written as
/// they arrive (a recording can run for hours; buffering them all in memory
/// would be wasteful); the RIFF/data sizes are patched into the header on
/// [`finish`].
pub struct WavWriter {
    file: std::fs::File,
    samples: u64,
}

impl WavWriter {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(&wav_header(0))?;
        Ok(Self { file, samples: 0 })
    }

    /// Append samples (clamped to [-1, 1], scaled to 16-bit PCM).
    pub fn write_samples(&mut self, samples: &[f32]) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.file.write_all(&buf)?;
        self.samples += samples.len() as u64;
        Ok(())
    }

    /// Patch the real sizes into the header and flush.
    pub fn finish(mut self) -> std::io::Result<()> {
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&wav_header(self.samples))?;
        self.file.flush()
    }
}

/// The 44-byte canonical RIFF/WAVE header for `n` 16-bit mono samples at
/// 16 kHz. Size fields saturate at u32::MAX (~37 h of audio) rather than
/// wrapping.
fn wav_header(samples: u64) -> [u8; 44] {
    let data_len = u32::try_from(samples.saturating_mul(2)).unwrap_or(u32::MAX);
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&data_len.wrapping_add(36).to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    h[24..28].copy_from_slice(&16000u32.to_le_bytes()); // sample rate
    h[28..32].copy_from_slice(&32000u32.to_le_bytes()); // byte rate
    h[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
    h[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_len.to_le_bytes());
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_ts_under_and_over_an_hour() {
        assert_eq!(format_ts(0.0), "0:00");
        assert_eq!(format_ts(65.0), "1:05");
        assert_eq!(format_ts(599.4), "9:59");
        assert_eq!(format_ts(3661.0), "1:01:01");
        assert_eq!(format_ts(-5.0), "0:00"); // negative clamps
    }

    #[test]
    fn wav_writer_round_trips_through_a_real_wav_reader() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("t.wav");
        let mut w = WavWriter::create(&path).unwrap();
        let input: Vec<f32> = vec![0.0, 0.5, -0.5, 1.0, -1.0, 0.25, 0.0];
        // Two writes (the writer must accumulate across calls), one reader.
        w.write_samples(&input[..4]).unwrap();
        w.write_samples(&input[4..]).unwrap();
        w.finish().unwrap();

        // Read it back with the same WAV reader the app uses for input.
        let wave = sherpa_onnx::Wave::read(path.to_str().expect("utf-8 path")).expect("valid wav");
        assert_eq!(wave.sample_rate(), 16000);
        let out = wave.samples();
        assert_eq!(out.len(), input.len());
        for (got, want) in out.iter().zip(input.iter()) {
            // i16 quantization: at most half an LSB of error.
            assert!(
                (got - want).abs() <= 1.0 / i16::MAX as f32 + 1e-6,
                "got {got}, want {want}"
            );
        }
        // File size = header + samples * 2 bytes.
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len(), 44 + input.len() as u64 * 2);
    }

    #[test]
    fn wav_header_sizes_are_patched_on_finish() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("h.wav");
        let mut w = WavWriter::create(&path).unwrap();
        w.write_samples(&[0.0; 100]).unwrap();
        w.finish().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[36..40], b"data");
        // RIFF size = 36 + payload; data size = payload.
        let riff = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let data = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(data, 200);
        assert_eq!(riff, 236);
    }

    #[test]
    fn transcript_rendering_contains_every_entry_in_order() {
        let entries = vec![
            Entry {
                start_s: 65.0,
                speaker: "You".into(),
                text: "hello there".into(),
            },
            Entry {
                start_s: 2.5,
                speaker: "Other".into(),
                text: "hi \"again\"".into(),
            },
        ];
        let md = render_markdown("2026-01-01 00:00:00", &entries);
        assert!(md.contains("Started: 2026-01-01 00:00:00"));
        assert!(md.contains("- Segments: 2"));
        // Order is the caller's (the worker keeps it sorted by start time).
        let you = md.find("[1:05] You:").expect("you line");
        let other = md.find("[0:02] Other:").expect("other line");
        assert!(you < other);
        assert!(md.contains("hello there"));

        let js = render_json("2026-01-01 00:00:00", &entries);
        assert!(js.starts_with("{\"started\":\"2026-01-01 00:00:00\",\"segments\":["));
        assert!(js.contains("{\"t\":65.000,\"speaker\":\"You\",\"text\":\"hello there\"}"));
        // Quotes in the text are escaped, not emitted raw.
        assert!(js.contains("hi \\\"again\\\""));
        assert!(js.ends_with("]}\n"));
    }

    #[test]
    fn json_string_escapes_control_chars() {
        assert_eq!(json_string("a\"b\\c\nd\te"), "\"a\\\"b\\\\c\\nd\\te\"");
        assert_eq!(json_string("\u{1}"), "\"\\u0001\"");
        assert_eq!(json_string(""), "\"\"");
    }
}
