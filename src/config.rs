//! Persistent daemon settings, currently just the ASR backend selection.
//!
//! The settings UI (the HUD extension's preferences window) changes the
//! model over D-Bus; the daemon applies it live and writes it here so the
//! choice survives daemon restarts. A plain `key = value` text file - no
//! parser dependency, hand-editable, trivially extensible for future
//! settings.
//!
//! Precedence at daemon start (see `resolve_startup_selection` in
//! `main.rs`): an explicit `--asr` CLI flag wins; otherwise this file;
//! otherwise `auto`. A stale/corrupt file never bricks the daemon: it is
//! treated as "no choice" (auto), and a *missing* chosen backend falls
//! back to auto with a warning (a corrupt one stays a hard error, per the
//! corrupt-model contract - the presence scan here only sees filenames).

use std::path::{Path, PathBuf};

use crate::asr::BackendSelection;

const APP_DIR: &str = "saytype";
const CONFIG_FILE: &str = "config";

/// The config file path: `$XDG_CONFIG_HOME/saytype/config`, falling back
/// to `$HOME/.config/saytype/config`. `None` when neither env var is set
/// (the daemon then runs unpersisted; the UI still works for the current
/// session).
pub fn config_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join(APP_DIR).join(CONFIG_FILE));
        }
    }
    let home = std::env::var("HOME").ok()?;
    Some(
        Path::new(&home)
            .join(".config")
            .join(APP_DIR)
            .join(CONFIG_FILE),
    )
}

/// Read the persisted backend selection. A missing file, an unreadable
/// file, or one without a valid `backend = <name>` line all yield `None`
/// (the caller falls back to auto): a stale config line must never keep
/// the daemon from starting. Kept pure (path in) so the parsing contract
/// is unit-testable without touching the real config dir.
pub fn load_backend(path: &Path) -> Option<BackendSelection> {
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("backend") {
            // Tolerate arbitrary spacing around the '=' ("backend=x",
            // "backend = x", "backend   =   x").
            if let Some(value) = rest.trim_start().strip_prefix('=') {
                return BackendSelection::from_name(value.trim());
            }
        }
    }
    None
}

/// Write the backend selection (creating the parent dir if needed), in
/// the same `key = value` format [`load_backend`] reads. Returns the io
/// error if the file cannot be written (the caller logs a warning; a
/// failed persist must not kill a session or the daemon).
pub fn save_backend(path: &Path, selection: BackendSelection) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        format!(
            "# saytype daemon settings (written by the HUD preferences' model picker)\nbackend = {}\n",
            selection.as_str()
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_round_trip_for_every_backend() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("saytype").join("config");
        for selection in [
            BackendSelection::Auto,
            BackendSelection::Streaming,
            BackendSelection::Nemotron,
            BackendSelection::Zipformer,
            BackendSelection::Moonshine,
        ] {
            save_backend(&path, selection).expect("save");
            assert_eq!(load_backend(&path), Some(selection));
        }
    }

    #[test]
    fn missing_or_unreadable_file_is_none() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(load_backend(&tmp.path().join("nope")), None);
    }

    #[test]
    fn garbage_or_stale_content_is_none_not_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config");
        // Empty file, wrong key, unknown backend name, malformed syntax:
        // all must read as "no choice" so the daemon falls back to auto.
        for content in [
            "",
            "# just a comment\n",
            "backend = ",
            "backend = whisper",
            "backend Whisper\n",
            "model = nemotron\n",
        ] {
            std::fs::write(&path, content).unwrap();
            assert_eq!(
                load_backend(&path),
                None,
                "content {content:?} must read as None"
            );
        }
    }

    #[test]
    fn hand_edited_file_with_comments_and_spaces_parses() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config");
        std::fs::write(
            &path,
            "# comment\n\n  backend   =   moonshine  \nother = thing\n",
        )
        .unwrap();
        assert_eq!(load_backend(&path), Some(BackendSelection::Moonshine));
    }
}
