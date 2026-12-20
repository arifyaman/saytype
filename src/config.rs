//! Persistent daemon settings: the ASR backend selection and the
//! enter-after-paste option.
//!
//! The settings UI (the HUD extension's preferences window) changes these
//! over D-Bus; the daemon applies them live and writes them here so the
//! choices survive daemon restarts. A plain `key = value` text file - no
//! parser dependency, hand-editable, trivially extensible for future
//! settings.
//!
//! Precedence at daemon start (see `resolve_startup_selection` in
//! `main.rs`): an explicit `--asr` CLI flag wins; otherwise this file;
//! otherwise `auto`. A stale/corrupt file never bricks the daemon: every
//! key reads as its default ("no choice" -> auto; enter-after-paste ->
//! off), and a *missing* chosen backend falls back to auto with a warning
//! (a corrupt one stays a hard error, per the corrupt-model contract - the
//! presence scan here only sees filenames).
//!
//! Every writer is a read-modify-write ([`save_backend`],
//! [`save_enter_after_paste`]), so saving one setting never clobbers the
//! other - and in the daemon all writes funnel through the single engine
//! loop task, so there is no read-modify-write race either.

use std::path::{Path, PathBuf};

use crate::asr::BackendSelection;

const APP_DIR: &str = "saytype";
const CONFIG_FILE: &str = "config";

/// All persisted settings, with defaults for anything absent or unreadable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// The backend selection; `None` = "no choice" (the daemon starts on
    /// auto).
    pub backend: Option<BackendSelection>,
    /// Whether the Deferred-mode stop paste is followed by an Enter
    /// keystroke (settings UI toggle).
    pub enter_after_paste: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            backend: None,
            enter_after_paste: false,
        }
    }
}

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

/// Read all persisted settings. A missing file, an unreadable file, or a
/// line with garbage content all yield the default for that key (the
/// caller falls back): a stale config line must never keep the daemon from
/// starting. Kept pure (path in) so the parsing contract is unit-testable
/// without touching the real config dir.
pub fn load_settings(path: &Path) -> Settings {
    let mut settings = Settings::default();
    let Ok(text) = std::fs::read_to_string(path) else {
        return settings;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Tolerate arbitrary spacing around the '=' ("key=x", "key = x",
        // "key   =   x"); a line without '=' is skipped, not an error.
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "backend" => settings.backend = BackendSelection::from_name(value),
            "enter_after_paste" => settings.enter_after_paste = value.eq_ignore_ascii_case("true"),
            // Unknown keys are ignored (forward compatibility).
            _ => {}
        }
    }
    settings
}

/// Read the persisted backend selection; `None` when absent or invalid
/// (the caller falls back to auto).
pub fn load_backend(path: &Path) -> Option<BackendSelection> {
    load_settings(path).backend
}

/// Read the persisted enter-after-paste option; `false` when absent or
/// invalid.
pub fn load_enter_after_paste(path: &Path) -> bool {
    load_settings(path).enter_after_paste
}

/// Write all settings (creating the parent dir if needed), in the same
/// `key = value` format [`load_settings`] reads. Returns the io error if
/// the file cannot be written (the caller logs a warning; a failed persist
/// must not kill a session or the daemon).
pub fn save_settings(path: &Path, settings: &Settings) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut text = String::from("# saytype daemon settings (written by the HUD preferences)\n");
    if let Some(backend) = settings.backend {
        text.push_str(&format!("backend = {}\n", backend.as_str()));
    }
    text.push_str(&format!(
        "enter_after_paste = {}\n",
        settings.enter_after_paste
    ));
    std::fs::write(path, text)
}

/// Write the backend selection, preserving the other settings (read first,
/// then rewrite). See [`save_settings`] for the error contract.
pub fn save_backend(path: &Path, selection: BackendSelection) -> std::io::Result<()> {
    let mut settings = load_settings(path);
    settings.backend = Some(selection);
    save_settings(path, &settings)
}

/// Write the enter-after-paste option, preserving the other settings. See
/// [`save_settings`] for the error contract.
pub fn save_enter_after_paste(path: &Path, value: bool) -> std::io::Result<()> {
    let mut settings = load_settings(path);
    settings.enter_after_paste = value;
    save_settings(path, &settings)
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
    fn enter_after_paste_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("saytype").join("config");
        assert!(!load_enter_after_paste(&path), "missing file reads false");
        save_enter_after_paste(&path, true).expect("save");
        assert!(load_enter_after_paste(&path));
        save_enter_after_paste(&path, false).expect("save");
        assert!(!load_enter_after_paste(&path));
    }

    #[test]
    fn saving_one_setting_preserves_the_other() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("saytype").join("config");
        save_backend(&path, BackendSelection::Nemotron).expect("save");
        save_enter_after_paste(&path, true).expect("save");
        // Both survived the other's read-modify-write save:
        assert_eq!(load_backend(&path), Some(BackendSelection::Nemotron));
        assert!(load_enter_after_paste(&path));
        save_backend(&path, BackendSelection::Moonshine).expect("save");
        assert_eq!(load_backend(&path), Some(BackendSelection::Moonshine));
        assert!(load_enter_after_paste(&path));
    }

    #[test]
    fn missing_or_unreadable_file_is_defaults() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = load_settings(&tmp.path().join("nope"));
        assert_eq!(settings.backend, None);
        assert!(!settings.enter_after_paste);
    }

    #[test]
    fn garbage_or_stale_content_is_defaults_not_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config");
        // Empty file, wrong key, unknown backend name, malformed syntax,
        // unknown enter_after_paste value: all must read as the default so
        // the daemon falls back safely.
        for content in [
            "",
            "# just a comment\n",
            "backend = ",
            "backend = whisper",
            "backend Whisper\n",
            "model = nemotron\n",
            "enter_after_paste = maybe\n",
            "enter_after_paste\n",
            "= true\n",
        ] {
            std::fs::write(&path, content).unwrap();
            let settings = load_settings(&path);
            assert_eq!(
                settings.backend, None,
                "content {content:?} must read as no backend choice"
            );
            assert!(
                !settings.enter_after_paste,
                "content {content:?} must read as enter_after_paste off"
            );
        }
    }

    #[test]
    fn hand_edited_file_with_comments_and_spaces_parses() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config");
        std::fs::write(
            &path,
            "# comment\n\n  backend   =   moonshine  \nenter_after_paste = TRUE \nother = thing\n",
        )
        .unwrap();
        let settings = load_settings(&path);
        assert_eq!(settings.backend, Some(BackendSelection::Moonshine));
        assert!(settings.enter_after_paste);
    }
}
