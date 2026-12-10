//! Browser remote view/control (upstream issue #1707): serve this window
//! to browsers over websocket so it can be watched (view) or driven
//! (control) from anywhere a browser runs, with the access gate placed
//! in front (reverse proxy / tunnel sign-in), never in the app itself.
//!
//! Modes are off by default and bind loopback by default. Listener and
//! connection threads never read `settings::get()` (thread-local): they
//! work from an owned [`ModeConfig`] snapshot taken on the UI thread at
//! mode start (see design D2 in the change that introduced this module).

use crate::settings::RemoteMode;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

/// One remote mode: watch-only (`View`) or watch-and-drive (`Control`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    View,
    Control,
}

impl Mode {
    /// Parses a command/settings mode name (`"view"` or `"control"`).
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "view" => Some(Mode::View),
            "control" => Some(Mode::Control),
            _ => None,
        }
    }

    /// The wire/settings name of this mode.
    pub fn name(self) -> &'static str {
        match self {
            Mode::View => "view",
            Mode::Control => "control",
        }
    }

    /// The settings section a mode reads its defaults from.
    pub fn default_port(self) -> u16 {
        match self {
            Mode::View => 8790,
            Mode::Control => 8791,
        }
    }
}

/// Owned, validated configuration of one running (or startable) mode.
/// Taken on the UI thread; cloned into listener/connection threads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeConfig {
    pub mode: Mode,
    pub bind: IpAddr,
    pub port: u16,
    /// Normalized extra Host values allowed besides localhost.
    pub allowed_hosts: Vec<String>,
    /// Header shown as the viewer's identity (display only, never access).
    pub identity_header: Option<String>,
}

impl ModeConfig {
    /// Builds a snapshot from settings, validating bind and allowed_hosts.
    ///
    /// # Errors
    /// Returns an error when `bind` is not an IP literal, `port` is 0, or
    /// an `allowed_hosts` entry is not a bare hostname. Callers must fail
    /// closed: an invalid snapshot never starts a listener.
    pub fn from_settings(mode: Mode, settings: &RemoteMode) -> Result<Self, String> {
        let bind: IpAddr = settings.bind.parse().map_err(|_| {
            format!(
                "remote {}: bind {:?} is not an IP address",
                mode.name(),
                settings.bind
            )
        })?;
        if settings.port == 0 {
            return Err(format!("remote {}: port must be 1..=65535", mode.name()));
        }
        let mut allowed_hosts = Vec::with_capacity(settings.allowed_hosts.len());
        for host in &settings.allowed_hosts {
            allowed_hosts.push(normalize_allowed_host(host).ok_or_else(|| {
                format!(
                    "remote {}: allowed_hosts entry {host:?} is not a bare hostname",
                    mode.name()
                )
            })?);
        }
        Ok(ModeConfig {
            mode,
            bind,
            port: settings.port,
            allowed_hosts,
            identity_header: settings.identity_header.clone(),
        })
    }

    /// Whether an HTTP `Host` header value is allowed for this mode.
    pub fn host_allowed(&self, host: &str) -> bool {
        let host = normalize_host(host);
        host == "localhost" || self.allowed_hosts.iter().any(|h| h == &host)
    }

    /// Whether a websocket `Origin` header value is allowed for this mode.
    /// A missing Origin is never allowed (non-browser clients must send one).
    pub fn origin_allowed(&self, origin: Option<&str>) -> bool {
        let Some(origin) = origin else { return false };
        let Some(host) = origin_host(origin) else {
            return false;
        };
        self.host_allowed(&host)
    }
}

/// Normalizes a `Host` header value for comparison: lowercase, port
/// stripped, single trailing dot stripped.
pub fn normalize_host(host: &str) -> String {
    let host = host.trim().to_lowercase();
    let host = match host.rsplit_once(':') {
        // `host:port` — but not an IPv6 literal (contains more colons inside brackets).
        Some((name, port))
            if name.contains(']')
                || (!name.contains(':') && port.chars().all(|c| c.is_ascii_digit())) =>
        {
            name
        }
        _ => &host,
    };
    host.strip_suffix('.').unwrap_or(host).to_string()
}

/// Extracts the host from an `Origin` header (`scheme://host[:port]`).
pub fn origin_host(origin: &str) -> Option<String> {
    let after_scheme = origin.split("://").nth(1)?;
    let authority = after_scheme.split('/').next()?;
    if authority.is_empty() {
        return None;
    }
    Some(normalize_host(authority))
}

/// Validates and normalizes one `allowed_hosts` entry: a bare hostname
/// (no scheme, no port, no path), lowercased, trailing dot stripped.
fn normalize_allowed_host(entry: &str) -> Option<String> {
    let entry = entry.trim();
    if entry.is_empty()
        || entry.contains("://")
        || entry.contains('/')
        || entry.contains(':')
        || entry.contains('@')
        || entry.chars().any(|c| c.is_whitespace())
    {
        return None;
    }
    let normalized = normalize_host(entry);
    if normalized.is_empty() || normalized.contains(':') {
        return None;
    }
    Some(normalized)
}

/// A connected browser. `id` is unique per mode and increasing; it is
/// what `remote.disconnect` addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewerId(pub u64);

static MODES: LazyLock<Mutex<HashMap<Mode, Arc<Mutex<ModeState>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn modes() -> &'static Mutex<HashMap<Mode, Arc<Mutex<ModeState>>>> {
    &MODES
}

/// What the app knows about one connected browser (for status/displays).
#[derive(Clone, Debug)]
pub struct Viewer {
    pub id: ViewerId,
    pub mode: Mode,
    pub connected_at: Instant,
    /// Host the browser came in on (after normalization).
    pub host: String,
    /// Identity header value, when configured and sent (display only).
    pub identity: Option<String>,
    /// Last input received from this viewer, if any.
    pub last_input_at: Option<Instant>,
}

impl Viewer {
    /// A JSON-ready summary (`remoteStatus`, the settings UI, replies).
    pub fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "viewer": self.id.0,
            "mode": self.mode.name(),
            "host": self.host,
            "identity": self.identity,
            "connected_secs_ago": self.connected_at.elapsed().as_secs(),
            "last_input_secs_ago": self.last_input_at.map(|t| t.elapsed().as_secs()),
        })
    }
}

/// Per-mode server state shared between listener threads and the
/// foreground loop (design D2): the viewer registry lives here.
#[derive(Default)]
pub struct ModeState {
    viewers: HashMap<ViewerId, Viewer>,
    next_viewer: u64,
}

/// The shared state of one mode, created on first use.
pub fn state(mode: Mode) -> Arc<Mutex<ModeState>> {
    let mut modes = modes().lock().unwrap_or_else(|e| e.into_inner());
    modes.entry(mode).or_default().clone()
}

impl ModeState {
    /// Registers a newly connected browser and returns its entry.
    pub fn add(&mut self, mode: Mode, host: String, identity: Option<String>) -> Viewer {
        self.next_viewer += 1;
        let viewer = Viewer {
            id: ViewerId(self.next_viewer),
            mode,
            connected_at: Instant::now(),
            host,
            identity,
            last_input_at: None,
        };
        self.viewers.insert(viewer.id, viewer.clone());
        viewer
    }

    /// Drops a disconnected browser.
    pub fn remove(&mut self, id: ViewerId) {
        self.viewers.remove(&id);
    }

    /// Marks input received from a viewer (status displays only).
    pub fn note_input(&mut self, id: ViewerId) {
        if let Some(viewer) = self.viewers.get_mut(&id) {
            viewer.last_input_at = Some(Instant::now());
        }
    }

    /// Snapshots of every connected viewer (any order).
    pub fn viewers(&self) -> Vec<Viewer> {
        self.viewers.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(allowed: &[&str]) -> ModeConfig {
        ModeConfig {
            mode: Mode::Control,
            bind: "127.0.0.1".parse().unwrap(),
            port: 8791,
            allowed_hosts: allowed.iter().map(|h| normalize_host(h)).collect(),
            identity_header: None,
        }
    }

    #[test]
    fn invalid_bind_fails_closed() {
        let mut settings = RemoteMode::new(8791);
        settings.bind = "not-an-ip".into();
        assert!(ModeConfig::from_settings(Mode::Control, &settings).is_err());
        settings.bind = "127.0.0.1".into();
        assert!(ModeConfig::from_settings(Mode::Control, &settings).is_ok());
        settings.port = 0;
        assert!(ModeConfig::from_settings(Mode::Control, &settings).is_err());
    }

    #[test]
    fn allowed_hosts_must_be_bare_hostnames() {
        let mut settings = RemoteMode::new(8791);
        settings.allowed_hosts = vec!["https://herdr.lomba.dev".into()];
        assert!(ModeConfig::from_settings(Mode::Control, &settings).is_err());
        settings.allowed_hosts = vec!["herdr.lomba.dev:8791".into()];
        assert!(ModeConfig::from_settings(Mode::Control, &settings).is_err());
        settings.allowed_hosts = vec!["HERDR.Lomba.Dev.".into()];
        let cfg = ModeConfig::from_settings(Mode::Control, &settings).unwrap();
        assert_eq!(cfg.allowed_hosts, ["herdr.lomba.dev"]);
    }

    #[test]
    fn host_and_origin_normalization() {
        let cfg = config(&["herdr.lomba.dev"]);
        assert!(cfg.host_allowed("herdr.lomba.dev"));
        assert!(cfg.host_allowed("HERDR.Lomba.Dev.:8791"));
        assert!(cfg.host_allowed("localhost:8791"));
        assert!(!cfg.host_allowed("evil.example"));
        assert!(cfg.origin_allowed(Some("https://herdr.lomba.dev")));
        assert!(cfg.origin_allowed(Some("https://herdr.lomba.dev:443")));
        assert!(!cfg.origin_allowed(Some("https://evil.example")));
        assert!(!cfg.origin_allowed(None));
        assert!(!cfg.origin_allowed(Some("null")));
    }
}
