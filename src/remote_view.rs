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
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::IpAddr;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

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
    /// Per-viewer outbound queue (design D2): the foreground loop and the
    /// clipboard/link hooks enqueue here; the connection thread drains it.
    writers: HashMap<ViewerId, std::sync::mpsc::SyncSender<OutMessage>>,
    /// Viewers that still need a full first frame (set at connect).
    needs_full: HashSet<ViewerId>,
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
        self.needs_full.insert(viewer.id);
        viewer
    }

    /// Drops a disconnected browser.
    pub fn remove(&mut self, id: ViewerId) {
        self.viewers.remove(&id);
        self.writers.remove(&id);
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

/// One outbound message for a viewer's connection thread.
pub enum OutMessage {
    /// Frame header JSON, followed by one binary message with the PNGs.
    Frame { header: String, pngs: Vec<Vec<u8>> },
    /// JSON text message (clipboard, open).
    Text(String),
    /// Close the socket and end the connection.
    Close,
}

/// Input received from a browser. Mode is kept on Key/Paste (paste-drop
/// and mode gates); view-mode input never becomes a ClientEvent.
#[derive(Clone, Debug)]
pub enum ClientEvent {
    Key {
        mode: Mode,
        key: String,
        ctrl: bool,
        meta: bool,
        alt: bool,
        shift: bool,
    },
    Mouse {
        kind: MouseKind,
        x: f32,
        y: f32,
        button: u8,
        buttons: u8,
        ctrl: bool,
        meta: bool,
        alt: bool,
        shift: bool,
    },
    Wheel {
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        line_mode: bool,
    },
    Paste {
        mode: Mode,
        text: String,
    },
    Resize {
        w: f32,
        h: f32,
    },
    Fps {
        ms: u32,
    },
    Comp {
        level: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseKind {
    Down,
    Up,
    Move,
}

struct RunningMode {
    config: ModeConfig,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

static SERVERS: LazyLock<Mutex<HashMap<Mode, RunningMode>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
type InputChannels = (
    async_channel::Sender<ClientEvent>,
    Mutex<Option<async_channel::Receiver<ClientEvent>>>,
);

static INPUT: LazyLock<InputChannels> = LazyLock::new(|| {
    let (tx, rx) = async_channel::unbounded();
    (tx, Mutex::new(Some(rx)))
});

/// Sender for browser input events; the foreground loop owns the receiver.
pub fn input_sender() -> async_channel::Sender<ClientEvent> {
    INPUT.0.clone()
}

/// Takes the input receiver (once, from the foreground loop owner).
pub fn take_input_receiver() -> Option<async_channel::Receiver<ClientEvent>> {
    INPUT.1.lock().unwrap_or_else(|e| e.into_inner()).take()
}

fn running_config(mode: Mode) -> Option<ModeConfig> {
    SERVERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&mode)
        .map(|r| r.config.clone())
}

/// Status JSON for one mode (command replies, mods API, Settings UI).
pub fn status(mode: Mode) -> serde_json::Value {
    match running_config(mode) {
        Some(config) => {
            let viewers: Vec<serde_json::Value> = state(mode)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .viewers()
                .iter()
                .map(|v| v.summary())
                .collect();
            serde_json::json!({
                "mode": mode.name(),
                "running": true,
                "bind": config.bind.to_string(),
                "port": config.port,
                "viewers": viewers,
            })
        }
        None => serde_json::json!({ "mode": mode.name(), "running": false, "viewers": [] }),
    }
}

/// Starts a mode's listener (replacing a running one with a different
/// config), synchronously binding first so errors reach the caller.
///
/// # Errors
/// Returns an error when the bind fails or the listener thread cannot spawn.
pub fn start(mode: Mode, config: ModeConfig) -> Result<serde_json::Value, String> {
    if running_config(mode).as_ref() == Some(&config) {
        return Ok(status(mode));
    }
    stop(mode);
    let listener = TcpListener::bind((config.bind, config.port)).map_err(|e| {
        format!(
            "remote {}: cannot bind {}:{}: {e}",
            mode.name(),
            config.bind,
            config.port
        )
    })?;
    listener.set_nonblocking(true).ok();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let thread = std::thread::Builder::new()
        .name(format!("herdr-remote-{}", mode.name()))
        .spawn({
            let cfg = config.clone();
            let stop = stop_flag.clone();
            move || serve_listener(listener, cfg, stop)
        })
        .map_err(|e| format!("remote {}: cannot spawn listener thread: {e}", mode.name()))?;
    SERVERS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        mode,
        RunningMode {
            config,
            stop: stop_flag,
            thread: Some(thread),
        },
    );
    Ok(status(mode))
}

/// Stops a mode's listener and closes its viewers. Idempotent.
pub fn stop(mode: Mode) -> serde_json::Value {
    let running = SERVERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&mode);
    if let Some(mut running) = running {
        running.stop.store(true, Ordering::Relaxed);
        close_all_viewers(mode);
        if let Some(thread) = running.thread.take() {
            let _ = thread.join();
        }
    }
    status(mode)
}

/// Starts or restarts (config changed) or stops each mode to match the
/// person's settings. Call from the UI thread (snapshot source); invalid
/// configs are logged and skipped, never widened silently.
pub fn sync_from_person(person: &crate::settings::Person) {
    for (mode, settings) in [
        (Mode::View, &person.remote_view),
        (Mode::Control, &person.remote_control),
    ] {
        let desired = if settings.enabled {
            match ModeConfig::from_settings(mode, settings) {
                Ok(cfg) => Some(cfg),
                Err(e) => {
                    tracing::warn!("{e}");
                    None
                }
            }
        } else {
            None
        };
        match (running_config(mode), desired) {
            (None, Some(cfg)) => {
                if let Err(e) = start(mode, cfg) {
                    tracing::warn!("{e}");
                }
            }
            (Some(current), Some(cfg)) if current != cfg => {
                if let Err(e) = start(mode, cfg) {
                    tracing::warn!("{e}");
                }
            }
            (Some(_), None) => {
                stop(mode);
            }
            _ => {}
        }
    }
}

/// Enqueues one frame for one viewer; drops it when the queue is full
/// (coalescing: the next capture supersedes it).
pub fn send_frame(mode: Mode, viewer: ViewerId, header: String, pngs: Vec<Vec<u8>>) -> bool {
    let shared = state(mode);
    let tx = {
        let st = shared.lock().unwrap_or_else(|e| e.into_inner());
        st.writers.get(&viewer).cloned()
    };
    match tx {
        Some(tx) => tx.try_send(OutMessage::Frame { header, pngs }).is_ok(),
        None => false,
    }
}

/// Marks a viewer as needing a full frame (its last diff was dropped).
pub fn mark_full(mode: Mode, viewer: ViewerId) {
    state(mode)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .needs_full
        .insert(viewer);
}

/// Closes one viewer of a mode (the `remote.disconnect` command).
pub fn close_viewer(mode: Mode, viewer: ViewerId) -> bool {
    let shared = state(mode);
    let tx = {
        let st = shared.lock().unwrap_or_else(|e| e.into_inner());
        st.writers.get(&viewer).cloned()
    };
    match tx {
        Some(tx) => tx.try_send(OutMessage::Close).is_ok(),
        None => false,
    }
}

fn close_all_viewers(mode: Mode) {
    let shared = state(mode);
    let writers: Vec<_> = {
        let st = shared.lock().unwrap_or_else(|e| e.into_inner());
        st.writers.values().cloned().collect()
    };
    for tx in writers {
        let _ = tx.try_send(OutMessage::Close);
    }
}

/// Whether any browser is currently driving in control mode.
pub fn control_connected() -> bool {
    !state(Mode::Control)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .viewers()
        .is_empty()
}

/// Sends text to every control viewer's browser (clipboard redirects).
pub fn broadcast_clipboard(text: &str) {
    let msg = serde_json::json!({ "t": "clipboard", "text": text }).to_string();
    broadcast_text(Mode::Control, msg);
}

/// Sends a URL to every control viewer's browser (link redirects).
pub fn broadcast_open(url: &str) {
    let msg = serde_json::json!({ "t": "open", "url": url }).to_string();
    broadcast_text(Mode::Control, msg);
}

/// Tells every control viewer's browser which CSS cursor to show
/// (sent when it changes, so hover feedback needs no repainted frame).
pub fn broadcast_cursor(css: &str) {
    let msg = serde_json::json!({ "t": "cursor", "cursor": css }).to_string();
    broadcast_text(Mode::Control, msg);
}

fn broadcast_text(mode: Mode, msg: String) {
    let shared = state(mode);
    let writers: Vec<_> = {
        let st = shared.lock().unwrap_or_else(|e| e.into_inner());
        st.writers.values().cloned().collect()
    };
    for tx in writers {
        let _ = tx.try_send(OutMessage::Text(msg.clone()));
    }
}

fn serve_listener(listener: TcpListener, config: ModeConfig, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _)) => {
                let cfg = config.clone();
                let stop = stop.clone();
                let _ = std::thread::Builder::new()
                    .name(format!("herdr-remote-conn-{}", cfg.mode.name()))
                    .spawn(move || handle_conn(stream, cfg, stop));
            }
            Err(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

const PAGE: &str = include_str!("remote_page.html");

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn respond(stream: &mut TcpStream, code: u16, reason: &str) {
    let body = format!("{code} {reason}\n");
    respond_bytes(
        stream,
        code,
        reason,
        b"text/plain; charset=utf-8",
        body.as_bytes(),
    );
}

fn respond_bytes(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &[u8],
    body: &[u8],
) {
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\ncontent-type: {}\r\ncontent-length: {}\r\ncache-control: no-store\r\nconnection: close\r\n\r\n",
        String::from_utf8_lossy(content_type),
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_conn(mut stream: TcpStream, config: ModeConfig, stop: Arc<AtomicBool>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_nodelay(true);
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 64 * 1024 {
            respond(&mut stream, 431, "headers too large");
            return;
        }
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let mut headers: HashMap<String, String> = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_lowercase(), v.trim().to_string());
        }
    }
    let host = headers.get("host").map(String::as_str).unwrap_or("");
    if !config.host_allowed(host) {
        respond(&mut stream, 403, "forbidden host");
        return;
    }
    if method == "GET" && path == "/" {
        let page = PAGE.replace("__MODE__", config.mode.name());
        respond_bytes(
            &mut stream,
            200,
            "OK",
            b"text/html; charset=utf-8",
            page.as_bytes(),
        );
        return;
    }
    if path != format!("/ws-{}", config.mode.name()) {
        respond(&mut stream, 404, "not found");
        return;
    }
    if !config.origin_allowed(headers.get("origin").map(String::as_str)) {
        respond(&mut stream, 403, "forbidden origin");
        return;
    }
    let identity = config
        .identity_header
        .as_ref()
        .and_then(|h| headers.get(&h.to_lowercase()).cloned());
    let ws = match server_handshake(stream, &headers) {
        Ok(ws) => ws,
        Err(_) => return,
    };
    serve_viewer(ws, config, stop, normalize_host(host), identity);
}

/// Completes the websocket handshake from the already-read HTTP headers
/// (the request bytes are consumed; tungstenite would find nothing left).
/// Returns the socket ready as a server-role websocket.
fn server_handshake(
    mut stream: TcpStream,
    headers: &HashMap<String, String>,
) -> Result<tungstenite::WebSocket<TcpStream>, std::io::Error> {
    use sha1::Digest;
    let key = headers.get("sec-websocket-key").ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing Sec-WebSocket-Key",
        )
    })?;
    let mut hasher = sha1::Sha1::new();
    hasher.update(key.as_bytes());
    hasher.update(b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    let accept = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(hasher.finalize())
    };
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()?;
    Ok(tungstenite::WebSocket::from_raw_socket(
        stream,
        tungstenite::protocol::Role::Server,
        None,
    ))
}

/// Sends one message on a non-blocking socket. When the kernel send
/// buffer is full tungstenite keeps the frame queued and reports
/// WouldBlock; drive flush() until it drains (bounded) instead of
/// tearing the viewer down on the first busy moment.
fn send_flushed(
    ws: &mut tungstenite::WebSocket<std::net::TcpStream>,
    msg: tungstenite::Message,
) -> Result<(), tungstenite::Error> {
    match ws.send(msg) {
        Ok(()) => Ok(()),
        Err(tungstenite::Error::Io(e))
            if matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) =>
        {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                match ws.flush() {
                    Ok(()) => return Ok(()),
                    Err(tungstenite::Error::Io(e))
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                        ) && Instant::now() < deadline =>
                    {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Err(e) => Err(e),
    }
}

fn serve_viewer(
    mut ws: tungstenite::WebSocket<TcpStream>,
    config: ModeConfig,
    stop: Arc<AtomicBool>,
    host: String,
    identity: Option<String>,
) {
    let _ = ws.get_ref().set_nonblocking(true);
    // One queued message: a slow viewer drops frames instead of
    // building a stale backlog; dropped diffs retry as full frames.
    let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<OutMessage>(1);
    let viewer = {
        let shared = state(config.mode);
        let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
        let viewer = st.add(config.mode, host, identity.clone());
        st.writers.insert(viewer.id, out_tx);
        viewer
    };
    let hello = serde_json::json!({
        "t": "hello",
        "mode": config.mode.name(),
        "identity": identity,
    })
    .to_string();
    if send_flushed(&mut ws, tungstenite::Message::Text(hello.into())).is_err() {
        state(config.mode)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(viewer.id);
        return;
    }
    let mut last_ping = Instant::now();
    let mut disconnect: Option<String> = None;
    'outer: loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        loop {
            match out_rx.try_recv() {
                Ok(OutMessage::Frame { header, pngs }) => {
                    if let Err(e) = send_flushed(&mut ws, tungstenite::Message::Text(header.into()))
                    {
                        disconnect = Some(format!("send frame header: {e}"));
                        break 'outer;
                    }
                    let mut blob = Vec::new();
                    for png in &pngs {
                        blob.extend_from_slice(png);
                    }
                    if let Err(e) = send_flushed(&mut ws, tungstenite::Message::Binary(blob.into()))
                    {
                        disconnect = Some(format!("send frame binary: {e}"));
                        break 'outer;
                    }
                }
                Ok(OutMessage::Text(text)) => {
                    if let Err(e) = send_flushed(&mut ws, tungstenite::Message::Text(text.into())) {
                        disconnect = Some(format!("send text: {e}"));
                        break 'outer;
                    }
                }
                Ok(OutMessage::Close) => {
                    let _ = ws.send(tungstenite::Message::Close(None));
                    disconnect = Some("close requested by server state".to_string());
                    break 'outer;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnect = Some("writer channel disconnected".to_string());
                    break 'outer;
                }
            }
        }
        match ws.read() {
            Ok(msg) => match msg {
                tungstenite::Message::Text(t) => {
                    if config.mode == Mode::Control
                        && let Some(event) = client_event(&t, config.mode)
                    {
                        state(config.mode)
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .note_input(viewer.id);
                        let _ = input_sender().try_send(event);
                    }
                }
                tungstenite::Message::Close(_) => break,
                tungstenite::Message::Ping(data) => {
                    let _ = ws.send(tungstenite::Message::Pong(data));
                }
                _ => {}
            },
            Err(tungstenite::Error::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if last_ping.elapsed() >= Duration::from_secs(15) {
                    let _ = ws.send(tungstenite::Message::Ping(Vec::new().into()));
                    last_ping = Instant::now();
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => {
                disconnect = Some(format!("read error: {e}"));
                break;
            }
        }
    }
    if let Some(reason) = &disconnect {
        tracing::warn!(mode = config.mode.name(), "{reason}");
    }
    state(config.mode)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(viewer.id);
}

fn client_event(text: &str, mode: Mode) -> Option<ClientEvent> {
    let v: serde_json::Value = serde_json::from_str(text).ok()?;
    let flag = |k: &str| {
        v.get(k)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    };
    let num = |k: &str| v.get(k).and_then(serde_json::Value::as_f64).unwrap_or(0.0) as f32;
    match v.get("t")?.as_str()? {
        "key" => Some(ClientEvent::Key {
            mode,
            key: v.get("key")?.as_str()?.to_string(),
            ctrl: flag("ctrl"),
            meta: flag("meta"),
            alt: flag("alt"),
            shift: flag("shift"),
        }),
        "mouse" => {
            let kind = match v.get("kind")?.as_str()? {
                "down" => MouseKind::Down,
                "up" => MouseKind::Up,
                "move" => MouseKind::Move,
                _ => return None,
            };
            Some(ClientEvent::Mouse {
                kind,
                x: num("x"),
                y: num("y"),
                button: v
                    .get("button")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0) as u8,
                buttons: v
                    .get("buttons")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0) as u8,
                ctrl: flag("ctrl"),
                meta: flag("meta"),
                alt: flag("alt"),
                shift: flag("shift"),
            })
        }
        // The DOM reports wheel motion in page coordinates (positive =
        // content moves up, the usual desktop convention); the app's
        // scroll delta uses the opposite sign, so invert here.
        "wheel" => Some(ClientEvent::Wheel {
            x: num("x"),
            y: num("y"),
            dx: -num("dx"),
            dy: -num("dy"),
            line_mode: v.get("mode").and_then(serde_json::Value::as_str) == Some("line"),
        }),
        "paste" => Some(ClientEvent::Paste {
            mode,
            text: v.get("text")?.as_str()?.to_string(),
        }),
        "resize" => Some(ClientEvent::Resize {
            w: num("w"),
            h: num("h"),
        }),
        "fps" => Some(ClientEvent::Fps {
            ms: num("ms") as u32,
        }),
        "comp" => Some(ClientEvent::Comp {
            level: num("level") as u32,
        }),
        _ => None,
    }
}

/// Scale factor of the most recently captured frame, recorded by the
/// capture loop (window/remote.rs) for input coordinate mapping.
static FRAME_SCALE: LazyLock<Mutex<f32>> = LazyLock::new(|| Mutex::new(1.0));

/// Set when browser input arrives, so the capture loop renders at once
/// instead of waiting for the animation throttle.
static INPUT_PENDING: AtomicBool = AtomicBool::new(false);

/// Notes that a viewer sent input.
pub fn note_input_pending() {
    INPUT_PENDING.store(true, Ordering::Relaxed);
}

/// Clears and returns the pending-input flag.
pub fn take_input_pending() -> bool {
    INPUT_PENDING.swap(false, Ordering::Relaxed)
}

/// Manual frame interval (ms) chosen in the browser, 0 = automatic
/// tiers. Clamped so a stray value cannot stall or spin the loop.
static FRAME_INTERVAL_MS: AtomicU32 = AtomicU32::new(0);

pub fn set_frame_interval_ms(ms: u32) {
    let v = if ms == 0 { 0 } else { ms.clamp(8, 250) };
    FRAME_INTERVAL_MS.store(v, Ordering::Relaxed);
}

pub fn frame_interval_ms() -> u32 {
    FRAME_INTERVAL_MS.load(Ordering::Relaxed)
}

/// Browser-chosen PNG compression level for remote frames:
/// 0 fast (default), 1 default, 2 best.
static FRAME_COMPRESSION: AtomicU32 = AtomicU32::new(0);

pub fn set_frame_compression(level: u32) {
    FRAME_COMPRESSION.store(level.min(2), Ordering::Relaxed);
}

pub fn frame_compression() -> u32 {
    FRAME_COMPRESSION.load(Ordering::Relaxed)
}

/// Records the scale factor of the most recent captured frame.
pub fn set_frame_geometry(scale: f32) {
    *FRAME_SCALE.lock().unwrap_or_else(|e| e.into_inner()) = if scale > 0.0 { scale } else { 1.0 };
}

/// Scale factor of the most recent captured frame (1.0 before the first).
pub fn frame_scale() -> f32 {
    *FRAME_SCALE.lock().unwrap_or_else(|e| e.into_inner())
}

impl ModeState {
    /// Drains the viewers that still need a full first frame.
    pub fn take_full(&mut self) -> Vec<ViewerId> {
        self.needs_full.drain().collect()
    }

    /// Whether some viewer still waits for its full first frame.
    pub fn full_pending(&self) -> bool {
        !self.needs_full.is_empty()
    }
}

/// Whether some viewer of this mode still waits for its full first frame.
pub fn full_pending(mode: Mode) -> bool {
    state(mode)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .full_pending()
}

/// Both modes' status for the mods API (`remoteStatus`) and the Settings UI.
pub fn statuses() -> serde_json::Value {
    serde_json::json!({ "view": status(Mode::View), "control": status(Mode::Control) })
}

/// CSS cursor name for a gpui cursor style, so the browser pointer
/// mirrors what the app itself would show (hand over links, beam over
/// text, grab/grabbing while dragging, resize arrows on splitters).
pub fn cursor_css(style: gpui::CursorStyle) -> &'static str {
    use gpui::CursorStyle as C;
    match style {
        C::Arrow => "default",
        C::IBeam => "text",
        C::Crosshair => "crosshair",
        C::ClosedHand => "grabbing",
        C::OpenHand => "grab",
        C::PointingHand => "pointer",
        C::ResizeLeft => "w-resize",
        C::ResizeRight => "e-resize",
        C::ResizeLeftRight => "ew-resize",
        C::ResizeUp => "n-resize",
        C::ResizeDown => "s-resize",
        C::ResizeUpDown => "ns-resize",
        C::ResizeUpLeftDownRight => "nesw-resize",
        C::ResizeUpRightDownLeft => "nwse-resize",
        C::ResizeColumn => "col-resize",
        C::ResizeRow => "row-resize",
        C::IBeamCursorForVerticalLayout => "vertical-text",
        C::OperationNotAllowed => "not-allowed",
        C::DragLink => "alias",
        C::DragCopy => "copy",
        C::ContextualMenu => "context-menu",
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
    fn http_get(port: u16, path: &str, host: &str, origin: Option<&str>) -> String {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).ok();
        let mut req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
        if let Some(o) = origin {
            req += &format!("Origin: {o}\r\n");
        }
        req += "\r\n";
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn server_serves_page_and_enforces_host_and_origin() {
        let mut settings = RemoteMode::new(18791);
        settings.enabled = true;
        settings.allowed_hosts = vec!["herdr.lomba.dev".into()];
        let cfg = ModeConfig::from_settings(Mode::Control, &settings).unwrap();
        let started = start(Mode::Control, cfg).unwrap();
        assert_eq!(started["running"], true);
        let page = http_get(18791, "/", "localhost:18791", None);
        assert!(page.starts_with("HTTP/1.1 200"), "{page}");
        assert!(page.contains("control"), "page names its mode");
        let bad_host = http_get(18791, "/", "evil.example", None);
        assert!(bad_host.starts_with("HTTP/1.1 403"), "{bad_host}");
        let bad_origin = http_get(
            18791,
            "/ws-control",
            "localhost:18791",
            Some("https://evil.example"),
        );
        assert!(bad_origin.starts_with("HTTP/1.1 403"), "{bad_origin}");
        {
            // A well-formed upgrade with an allowed Origin gets 101.
            use std::io::{BufRead, BufReader, Write};
            let mut s = std::net::TcpStream::connect(("127.0.0.1", 18791)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).ok();
            s.write_all(
                b"GET /ws-control HTTP/1.1\r\nHost: localhost:18791\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: http://localhost:18791\r\n\r\n",
            )
            .unwrap();
            let mut status = String::new();
            BufReader::new(s.try_clone().unwrap())
                .read_line(&mut status)
                .unwrap();
            assert!(status.starts_with("HTTP/1.1 101"), "{status}");
        }
        let stopped = stop(Mode::Control);
        assert_eq!(stopped["running"], false);
        // The port is released: starting again on the same config works.
        let mut settings2 = RemoteMode::new(18791);
        settings2.allowed_hosts = vec!["herdr.lomba.dev".into()];
        let cfg2 = ModeConfig::from_settings(Mode::Control, &settings2).unwrap();
        assert_eq!(start(Mode::Control, cfg2).unwrap()["running"], true);
        stop(Mode::Control);
    }

    #[test]
    fn browser_events_parse_resize_and_reject_unknown() {
        match client_event(r#"{"t":"resize","w":1280,"h":820}"#, Mode::Control) {
            Some(ClientEvent::Resize { w, h }) => {
                assert_eq!((w, h), (1280.0, 820.0));
            }
            other => panic!("resize not parsed: {other:?}"),
        }
        match client_event(r#"{"t":"fps","ms":33}"#, Mode::Control) {
            Some(ClientEvent::Fps { ms }) => assert_eq!(ms, 33),
            other => panic!("fps not parsed: {other:?}"),
        }
        match client_event(r#"{"t":"comp","level":2}"#, Mode::Control) {
            Some(ClientEvent::Comp { level }) => assert_eq!(level, 2),
            other => panic!("comp not parsed: {other:?}"),
        }
        assert!(client_event(r#"{"t":"nope"}"#, Mode::Control).is_none());
    }

    #[test]
    fn wheel_inverts_browser_sign_and_cursor_maps_to_css() {
        match client_event(
            r#"{"t":"wheel","x":1,"y":2,"dx":0,"dy":120}"#,
            Mode::Control,
        ) {
            Some(ClientEvent::Wheel { dy, dx, .. }) => assert_eq!((dx, dy), (0.0, -120.0)),
            other => panic!("wheel not parsed: {other:?}"),
        }
        use gpui::CursorStyle as C;
        assert_eq!(cursor_css(C::Arrow), "default");
        assert_eq!(cursor_css(C::PointingHand), "pointer");
        assert_eq!(cursor_css(C::IBeam), "text");
        assert_eq!(cursor_css(C::ClosedHand), "grabbing");
        assert_eq!(cursor_css(C::OpenHand), "grab");
        assert_eq!(cursor_css(C::ResizeLeftRight), "ew-resize");
    }
}
