// SayType preferences - opened from the Extensions app, or:
//   gnome-extensions prefs saytype@saytype.local
//
// Deliberately minimal, three controls:
//   - HUD overlay: a GSettings switch (`overlay-enabled`), applied live by
//     extension.js. Purely extension-side; no daemon involved.
//   - ASR model: the daemon's backend picker. Talks to the daemon over the
//     session bus (GetAvailableBackends/GetBackend/SetBackend + the
//     BackendChanged signal); the daemon applies the swap while idle,
//     persists it for the next start, and rejects a switch while recording
//     (the error is shown inline, the picker reverts to the real backend).
//   - Press Enter after pasting: a daemon-side option (GetEnterAfterPaste/
//     SetEnterAfterPaste). The daemon's config file is the source of truth
//     (like the backend picker - no GSettings mirror to drift out of sync);
//     it applies from the next stop-paste on and persists across restarts.
//
// GNOME 46 + 50 compatible: ExtensionPreferences/fillPreferencesWindow -
// the same surface ding@rastersoft.com and clipboard-indicator use on
// these shells - and plain Adw/Gtk rows (no shell-internal APIs), so a
// fault here cannot take the shell down the way an extension.js fault can.

import Adw from 'gi://Adw';
import Gio from 'gi://Gio';
import Gtk from 'gi://Gtk';

import {ExtensionPreferences} from 'resource:///org/gnome/Shell/Extensions/js/extensions/prefs.js';

const BUS_NAME = 'io.saytype.Dictate';
const OBJECT_PATH = '/io/saytype/Dictate';
const INTERFACE_NAME = 'io.saytype.Dictate1';

const SayTypeInterface = `
<node>
  <interface name="${INTERFACE_NAME}">
    <method name="GetBackend">
      <arg type="s" name="backend" direction="out" />
    </method>
    <method name="GetAvailableBackends">
      <arg type="as" name="backends" direction="out" />
    </method>
    <method name="SetBackend">
      <arg type="s" name="backend" direction="in" />
    </method>
    <method name="GetEnterAfterPaste">
      <arg type="b" name="value" direction="out" />
    </method>
    <method name="SetEnterAfterPaste">
      <arg type="b" name="value" direction="in" />
    </method>
    <signal name="BackendChanged">
      <arg type="s" name="backend" />
    </signal>
  </interface>
</node>`;
const SayTypeProxy = Gio.DBusProxy.makeProxyWrapper(SayTypeInterface);

// Friendly labels for the daemon's backend names; anything unknown (a
// future backend) falls back to the raw name.
const BACKEND_LABELS = {
  auto: 'Auto - best installed model',
  nemotron: 'Nemotron streaming EN 0.6B',
  zipformer: 'Zipformer streaming EN',
  moonshine: 'Moonshine v2 EN (batch)',
  streaming: 'Streaming - Nemotron preferred',
};

function backendLabel(name) {
  return BACKEND_LABELS[name] || name;
}

export default class SayTypePreferences extends ExtensionPreferences {
  fillPreferencesWindow(window) {
    const settings = this.getSettings();

    const page = new Adw.PreferencesPage({
      title: 'Dictation',
      icon_name: 'audio-input-microphone-symbolic',
    });
    window.add(page);

    // --- HUD overlay (GSettings, applied live by extension.js) ---
    const hudGroup = new Adw.PreferencesGroup({
      title: 'HUD overlay',
      description: 'The dim overlay and transcript pill shown while dictating. ' +
        'When off, dictation keeps typing into the focused app but nothing is ' +
        'drawn, and the erase/undo arrow keys are not grabbed.',
    });
    const overlayRow = new Adw.SwitchRow({
      title: 'Show the dictation HUD',
    });
    settings.bind('overlay-enabled', overlayRow, 'active',
      Gio.SettingsBindFlags.DEFAULT);
    hudGroup.add(overlayRow);
    page.add(hudGroup);

    // --- ASR model (daemon over D-Bus) ---
    const modelGroup = new Adw.PreferencesGroup({
      title: 'ASR model',
      description: 'The speech-recognition backend the daemon uses. Only models ' +
        'installed under models/ are offered. Switching applies immediately when ' +
        'idle and persists across daemon restarts; the daemon refuses a switch ' +
        'while a dictation session is recording.',
    });
    this._modelNames = [];       // backend name per picker item, in order
    this._currentBackend = null; // the daemon's actual selection
    this._suppressSelect = false; // guard: programmatic set_selected must not re-apply
    this._modelGroup = modelGroup;

    // --- Paste behavior (daemon over D-Bus) ---
    const pasteGroup = new Adw.PreferencesGroup({
      title: 'Pasting',
      description: 'What the daemon does when it injects the transcript into the '
        + 'focused app at the end of a dictation session (the default, deferred '
        + 'typing mode pastes the whole transcript at once).',
    });
    this._enterRow = new Adw.SwitchRow({
      title: 'Press Enter after pasting',
      subtitle: 'Sends Return right after the transcript is pasted - for flows '
        + 'that end in a submit, like a chat message or a command line.',
      sensitive: false,
    });
    this._enterRow.connect('notify::active', () => this._onEnterToggled());
    pasteGroup.add(this._enterRow);

    this._pasteErrorLabel = new Gtk.Label({
      visible: false,
      wrap: true,
      xalign: 0,
      margin_top: 6,
      margin_bottom: 6,
      margin_start: 12,
      margin_end: 12,
    });
    pasteGroup.add(this._pasteErrorLabel);

    page.add(pasteGroup);
    this._suppressEnter = false; // guard: programmatic set_active must not re-apply

    this._combo = new Adw.ComboRow({
      title: 'Backend',
      sensitive: false,
    });
    this._combo.connect('notify::selected', () => this._onComboSelected());
    modelGroup.add(this._combo);

    this._errorLabel = new Gtk.Label({
      visible: false,
      wrap: true,
      xalign: 0,
      margin_top: 6,
      margin_bottom: 6,
      margin_start: 12,
      margin_end: 12,
    });
    modelGroup.add(this._errorLabel);

    page.add(modelGroup);

    // Tear the proxy down when the window goes away (the prefs process may
    // outlive the window); signals on a stale proxy would poke dead widgets.
    window.connect('destroy', () => this._cleanup());

    this._initDBus();
  }

  async _initDBus() {
    try {
      this._proxy = new SayTypeProxy(Gio.DBus.session, BUS_NAME, OBJECT_PATH);
    } catch (e) {
      this._showDaemonDown('cannot reach the session bus');
      return;
    }

    // Keep in sync when the daemon starts/stops/restarts while prefs is open.
    this._ownerConn = this._proxy.connect('notify::g-name-owner', () => {
      if (this._proxy.g_name_owner) {
        this._loadBackends();
        this._loadEnterAfterPaste();
      } else {
        this._showDaemonDown('the saytype daemon is not running');
      }
    });

    // Any backend change (e.g. made elsewhere, or by our own SetBackend)
    // re-syncs the picker.
    this._backendConn = this._proxy.connectSignal('BackendChanged',
      (p, sender, [backend]) => {
        this._currentBackend = backend;
        this._suppressSelect = true;
        const idx = this._modelNames.indexOf(backend);
        if (idx >= 0)
          this._combo.set_selected(idx);
        this._suppressSelect = false;
        this._setError(null);
      });

    this._loadBackends();
    this._loadEnterAfterPaste();
  }

  async _loadBackends() {
    let backends;
    try {
      [backends] = await this._proxy.GetAvailableBackendsAsync();
    } catch (e) {
      this._showDaemonDown(e.message || String(e));
      return;
    }
    this._combo.set_sensitive(true);
    this._setError(null);
    this._modelNames = backends;
    const list = new Gtk.StringList();
    for (const name of backends)
      list.append(backendLabel(name));
    // `set_model` resets `selected` to 0 and fires notify::selected
    // synchronously - suppress it, or the picker would "apply" item 0
    // ('auto') the moment the list lands, clobbering the daemon's real
    // selection (observed live: a spurious SetBackend('auto') + model
    // reload on every prefs open).
    this._suppressSelect = true;
    this._combo.set_model(list);
    this._suppressSelect = false;
    try {
      const [current] = await this._proxy.GetBackendAsync();
      this._currentBackend = current;
      const idx = this._modelNames.indexOf(current);
      this._suppressSelect = true;
      this._combo.set_selected(idx >= 0 ? idx : 0);
      this._suppressSelect = false;
    } catch (e) {
      this._showDaemonDown(e.message || String(e));
    }
  }

  _onComboSelected() {
    if (this._suppressSelect)
      return;
    const name = this._modelNames[this._combo.get_selected()];
    if (!name || name === this._currentBackend)
      return;
    this._applyBackend(name);
  }

  async _applyBackend(name) {
    try {
      await this._proxy.SetBackendAsync(name);
      // Success: the daemon announces it via BackendChanged (which also
      // covers this window); just clear any stale error here.
      this._currentBackend = name;
      this._setError(null);
    } catch (e) {
      // Rejected (e.g. "while recording") or failed to load: show the
      // daemon's message and revert the picker to the real selection.
      this._setError(e.message || String(e));
      try {
        const [current] = await this._proxy.GetBackendAsync();
        this._currentBackend = current;
        this._suppressSelect = true;
        const idx = this._modelNames.indexOf(current);
        this._combo.set_selected(idx >= 0 ? idx : 0);
        this._suppressSelect = false;
      } catch (e2) {
        this._showDaemonDown(e2.message || String(e2));
      }
    }
  }

  _setError(message) {
    if (message) {
      this._errorLabel.set_text(message);
      this._errorLabel.set_visible(true);
    } else {
      this._errorLabel.set_visible(false);
    }
  }

  async _loadEnterAfterPaste() {
    try {
      const [value] = await this._proxy.GetEnterAfterPasteAsync();
      this._enterRow.set_sensitive(true);
      this._suppressEnter = true;
      this._enterRow.set_active(value);
      this._suppressEnter = false;
      this._setPasteError(null);
    } catch (e) {
      this._enterRow.set_sensitive(false);
      this._setPasteError(e.message || String(e));
    }
  }

  _onEnterToggled() {
    if (this._suppressEnter)
      return;
    this._applyEnterAfterPaste(this._enterRow.get_active());
  }

  async _applyEnterAfterPaste(value) {
    try {
      await this._proxy.SetEnterAfterPasteAsync(value);
      this._setPasteError(null);
    } catch (e) {
      // Rejected or the daemon went away: show the error and revert the
      // switch to the daemon's actual value.
      this._setPasteError(e.message || String(e));
      try {
        const [current] = await this._proxy.GetEnterAfterPasteAsync();
        this._suppressEnter = true;
        this._enterRow.set_active(current);
        this._suppressEnter = false;
      } catch (e2) {
        this._enterRow.set_sensitive(false);
        this._setPasteError(e2.message || String(e2));
      }
    }
  }

  _setPasteError(message) {
    if (message) {
      this._pasteErrorLabel.set_text(message);
      this._pasteErrorLabel.set_visible(true);
    } else {
      this._pasteErrorLabel.set_visible(false);
    }
  }

  _showDaemonDown(message) {
    this._combo.set_sensitive(false);
    this._enterRow.set_sensitive(false);
    // Same set_model -> notify::selected trap as in `_loadBackends`.
    this._suppressSelect = true;
    this._combo.set_model(new Gtk.StringList());
    this._suppressSelect = false;
    this._modelNames = [];
    this._currentBackend = null;
    this._errorLabel.set_text(`${message}. Start it with: systemctl --user start saytype`);
    this._errorLabel.set_visible(true);
  }

  _cleanup() {
    if (this._proxy) {
      if (this._backendConn) {
        try {
          this._proxy.disconnectSignal(this._backendConn);
        } catch (e) {
          /* already gone */
        }
      }
      if (this._ownerConn) {
        try {
          this._proxy.disconnect(this._ownerConn);
        } catch (e) {
          /* already gone */
        }
      }
    }
    this._proxy = null;
  }
}