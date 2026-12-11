//! Foreground glue for browser remote view/control (remote_view.rs):
//! the capture loop that streams frames to viewers and the input loop
//! that injects browser input into this window. Both run as `spawn_in`
//! tasks owned by AppWindow; server threads only exchange channel
//! messages with this loop (design D2/D7).

use super::AppWindow;
use crate::remote_view::{ClientEvent, Mode, MouseKind, ViewerId};
use gpui::{
    Context, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    PlatformInput, ScrollDelta, ScrollEvent, ScrollSource, Task, TouchPhase, Window, point, px,
    size,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

/// Smallest window the browser may shrink the app to: below this the
/// terminal layout has no usable columns.
const MIN_REMOTE_WINDOW_WIDTH: f32 = 480.0;
const MIN_REMOTE_WINDOW_HEIGHT: f32 = 320.0;

/// Fastest animation frame while the viewer is actively interacting.
const MIN_FRAME_INTERVAL: Duration = Duration::from_millis(33);
/// Animation rate while only watching (no recent input): a heartbeat
/// for spinners, at a third of the cost. Input renders at once.
const IDLE_FRAME_INTERVAL: Duration = Duration::from_millis(200);
/// Rate when nothing was touched for a while: output still lands
/// within half a second, at a tenth of the active cost.
const STILL_FRAME_INTERVAL: Duration = Duration::from_millis(500);
/// How long after the last input the faster rates apply.
const ACTIVE_WINDOW: Duration = Duration::from_secs(2);
const WATCH_WINDOW: Duration = Duration::from_secs(30);

/// Last frame sent per mode, for row-diff computation.
struct FrameState {
    rows: Vec<u64>,
    w: u32,
    h: u32,
}

/// Per-row hashes of a captured RGBA frame (row stride = width * 4).
fn row_hashes(image: &image::RgbaImage) -> Vec<u64> {
    let stride = image.width() as usize * 4;
    image
        .as_raw()
        .chunks(stride)
        .map(|row| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            row.hash(&mut hasher);
            hasher.finish()
        })
        .collect()
}

/// Contiguous changed-row groups as full-width rects `[x, y, w, h]`.
fn changed_rects(prev: &[u64], now: &[u64], w: u32) -> Vec<(u32, u32, u32, u32)> {
    let mut rects = Vec::new();
    let mut start: Option<u32> = None;
    for (i, (a, b)) in prev.iter().zip(now.iter()).enumerate() {
        let y = i as u32;
        match (a != b, start) {
            (true, None) => start = Some(y),
            (false, Some(s)) => {
                rects.push((0, s, w, y - s));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        rects.push((0, s, w, now.len() as u32 - s));
    }
    rects
}

fn encode_rect(image: &image::RgbaImage, rect: (u32, u32, u32, u32)) -> Option<Vec<u8>> {
    let (x, y, w, h) = rect;
    if w == 0 || h == 0 {
        return None;
    }
    let level = crate::remote_view::frame_compression();
    // Full-frame rects (first frame, resize) encode in place instead
    // of copying the whole image first.
    if x == 0 && y == 0 && w == image.width() && h == image.height() {
        return crate::control::encode_png_level(image, level).ok();
    }
    let cropped = image::imageops::crop_imm(image, x, y, w, h).to_image();
    crate::control::encode_png_level(&cropped, level).ok()
}

/// Spawns the capture and input loops; the caller keeps the tasks in
/// `AppWindow::_tasks`. Each loop ends when AppWindow drops.
pub fn spawn_loops(window: &mut Window, cx: &mut Context<AppWindow>) -> Vec<Task<()>> {
    let mut tasks = Vec::new();

    if let Some(rx) = crate::remote_view::take_input_receiver() {
        tasks.push(cx.spawn_in(window, async move |this, cx| {
            let handle = cx.window_handle();
            while let Ok(event) = rx.recv().await {
                crate::remote_view::note_input_pending();
                match &event {
                    ClientEvent::Paste { mode, text } => {
                        if *mode == Mode::Control {
                            let _ = this.update_in(cx, |this, window, cx| {
                                this.remote_paste(text, window, cx)
                            });
                        }
                    }
                    _ => {
                        let _ =
                            handle.update(cx, |_, window, cx| remote_dispatch(event, window, cx));
                    }
                }
            }
        }));
    }

    tasks.push(cx.spawn_in(window, async move |_this, cx| {
        let mut last: HashMap<Mode, FrameState> = HashMap::new();
        let mut last_cursor: Option<&'static str> = None;
        let mut last_capture: Option<Instant> = None;
        let mut last_input: Option<Instant> = None;
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(16))
                .await;
            let any_view = !crate::remote_view::state(Mode::View)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .viewers()
                .is_empty();
            let any_control = !crate::remote_view::state(Mode::Control)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .viewers()
                .is_empty();
            if !any_view && !any_control {
                last.clear();
                continue;
            }
            let handle = cx.window_handle();
            // Nothing to render and no viewer waiting for its first
            // frame: skip the whole capture (the expensive part) so an
            // idle session costs almost nothing.
            let pending_full = crate::remote_view::full_pending(Mode::View)
                || crate::remote_view::full_pending(Mode::Control);
            let needs_redraw = handle
                .update(cx, |_, window, _cx| window.needs_redraw())
                .unwrap_or(true);
            // Animated UI repaints continuously: cap animation frames,
            // but render at once when input just arrived.
            let input = crate::remote_view::take_input_pending();
            if input {
                last_input = Some(Instant::now());
            }
            let manual_ms = crate::remote_view::frame_interval_ms();
            let interval = if manual_ms != 0 {
                Duration::from_millis(manual_ms as u64)
            } else {
                match last_input {
                    Some(t) if t.elapsed() < ACTIVE_WINDOW => MIN_FRAME_INTERVAL,
                    Some(t) if t.elapsed() < WATCH_WINDOW => IDLE_FRAME_INTERVAL,
                    _ => STILL_FRAME_INTERVAL,
                }
            };
            let due = last_capture
                .map(|t: Instant| t.elapsed() >= interval)
                .unwrap_or(true);
            if !pending_full && !(needs_redraw && (input || due)) {
                continue;
            }
            last_capture = Some(Instant::now());
            (**cx).update(crate::terminal::flush_output_clock);
            let scale = handle
                .update(cx, |_, window, _cx| window.scale_factor())
                .unwrap_or(1.0);
            let cap_t0 = Instant::now();
            let Some(image) = crate::control::capture_rgba(handle, cx).ok() else {
                continue;
            };
            let draw_ms = cap_t0.elapsed().as_millis();
            let cursor = handle
                .update(cx, |_, window, cx| {
                    crate::remote_view::cursor_css(window.app_cursor_style(cx))
                })
                .unwrap_or("default");
            if last_cursor != Some(cursor) {
                crate::remote_view::broadcast_cursor(cursor);
                last_cursor = Some(cursor);
            }
            crate::remote_view::set_frame_geometry(scale);
            let (w, h) = (image.width(), image.height());
            let hash_t0 = Instant::now();
            let rows = row_hashes(&image);
            let hash_ms = hash_t0.elapsed().as_millis();
            let enc_t0 = Instant::now();
            // One encode per changed rect per tick, shared by every
            // viewer that needs the same rects.
            let mut encoded: HashMap<(u32, u32, u32, u32), Option<Vec<u8>>> = HashMap::new();
            for mode in [Mode::View, Mode::Control] {
                let viewers = crate::remote_view::state(mode)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .viewers();
                if viewers.is_empty() {
                    continue;
                }
                let full_ids: Vec<ViewerId> = {
                    let shared = crate::remote_view::state(mode);
                    let mut st = shared.lock().unwrap_or_else(|e| e.into_inner());
                    st.take_full()
                };
                let prev = last.get(&mode);
                let dims_changed = prev.map(|p| p.w != w || p.h != h).unwrap_or(true);
                let diff_rects = if dims_changed {
                    Vec::new()
                } else {
                    changed_rects(&prev.unwrap().rows, &rows, w)
                };
                for viewer in &viewers {
                    let rects: Vec<(u32, u32, u32, u32)> =
                        if dims_changed || full_ids.contains(&viewer.id) {
                            vec![(0, 0, w, h)]
                        } else {
                            diff_rects.clone()
                        };
                    if rects.is_empty() {
                        continue;
                    }
                    let pngs: Vec<Vec<u8>> = rects
                        .iter()
                        .filter_map(|r| {
                            encoded
                                .entry(*r)
                                .or_insert_with(|| encode_rect(&image, *r))
                                .clone()
                        })
                        .collect();
                    if pngs.len() != rects.len() {
                        continue;
                    }
                    let header = serde_json::json!({
                        "t": "frame",
                        "w": w,
                        "h": h,
                        "scale": scale,
                        "lw": w as f32 / scale,
                        "lh": h as f32 / scale,
                        "rects": rects,
                        "cursor": cursor,
                    })
                    .to_string();
                    if !crate::remote_view::send_frame(mode, viewer.id, header, pngs) {
                        crate::remote_view::mark_full(mode, viewer.id);
                    }
                }
                last.insert(
                    mode,
                    FrameState {
                        rows: rows.clone(),
                        w,
                        h,
                    },
                );
            }
            let enc_ms = enc_t0.elapsed().as_millis();
            if draw_ms + hash_ms + enc_ms > 80 {
                tracing::warn!(draw_ms, hash_ms, enc_ms, "slow remote capture tick");
            }
        }
    }));

    tasks
}

fn modifiers(ctrl: bool, meta: bool, alt: bool, shift: bool) -> Modifiers {
    Modifiers {
        control: ctrl,
        alt,
        shift,
        platform: meta,
        function: false,
    }
}

fn mouse_button(button: u8) -> MouseButton {
    match button {
        1 => MouseButton::Middle,
        2 => MouseButton::Right,
        _ => MouseButton::Left,
    }
}

fn pressed_button(buttons: u8) -> Option<MouseButton> {
    // Browser `buttons` bitmask: 1 primary, 2 secondary, 4 auxiliary.
    if buttons & 1 != 0 {
        Some(MouseButton::Left)
    } else if buttons & 2 != 0 {
        Some(MouseButton::Right)
    } else if buttons & 4 != 0 {
        Some(MouseButton::Middle)
    } else {
        None
    }
}

/// Maps a browser key event to a gpui keystroke. Returns None for pure
/// modifier presses and unidentified keys.
fn browser_keystroke(
    key: &str,
    ctrl: bool,
    meta: bool,
    alt: bool,
    shift: bool,
) -> Option<Keystroke> {
    if matches!(
        key,
        "Control" | "Shift" | "Alt" | "Meta" | "Dead" | "Unidentified"
    ) {
        return None;
    }
    let (name, key_char) = match key {
        "Enter" => ("enter".to_string(), None),
        "Backspace" => ("backspace".to_string(), None),
        "Tab" => ("tab".to_string(), None),
        "Escape" => ("escape".to_string(), None),
        " " => ("space".to_string(), Some(" ".to_string())),
        "ArrowLeft" => ("left".to_string(), None),
        "ArrowRight" => ("right".to_string(), None),
        "ArrowUp" => ("up".to_string(), None),
        "ArrowDown" => ("down".to_string(), None),
        "Delete" => ("delete".to_string(), None),
        "Home" => ("home".to_string(), None),
        "End" => ("end".to_string(), None),
        "PageUp" => ("pageup".to_string(), None),
        "PageDown" => ("pagedown".to_string(), None),
        _ if key.chars().count() == 1 => {
            let ch = key.chars().next().unwrap();
            (ch.to_lowercase().to_string(), Some(key.to_string()))
        }
        _ if key.starts_with('F') && key[1..].chars().all(|c| c.is_ascii_digit()) => {
            (key.to_lowercase(), None)
        }
        _ => return None,
    };
    Some(Keystroke {
        modifiers: modifiers(ctrl, meta, alt, shift),
        key: name,
        key_char,
        ..Default::default()
    })
}

/// Applies one browser input event to a window (control mode only;
/// view-mode events never reach here). Runs through the window handle
/// like platform input: dispatching from inside AppWindow's own update
/// re-enters AppWindow during draw and panics (entity_map double lease).
fn remote_dispatch(event: ClientEvent, window: &mut Window, cx: &mut gpui::App) {
    match event {
        ClientEvent::Key {
            mode,
            key,
            ctrl,
            meta,
            alt,
            shift,
            ..
        } => {
            // Paste arrives as its own message; a forwarded Ctrl/Cmd+V
            // would also paste from the local clipboard (double paste).
            if mode == Mode::Control && (ctrl || meta) && key.eq_ignore_ascii_case("v") {
                return;
            }
            if let Some(keystroke) = browser_keystroke(&key, ctrl, meta, alt, shift) {
                window.dispatch_keystroke(keystroke, cx);
            }
        }
        ClientEvent::Mouse {
            kind,
            x,
            y,
            button,
            buttons,
            ctrl,
            meta,
            alt,
            shift,
            ..
        } => {
            let scale = crate::remote_view::frame_scale();
            let position = point(px(x / scale), px(y / scale));
            let mods = modifiers(ctrl, meta, alt, shift);
            let input = match kind {
                MouseKind::Down => PlatformInput::MouseDown(MouseDownEvent {
                    button: mouse_button(button),
                    position,
                    modifiers: mods,
                    click_count: 1,
                    first_mouse: true,
                }),
                MouseKind::Up => PlatformInput::MouseUp(MouseUpEvent {
                    button: mouse_button(button),
                    position,
                    modifiers: mods,
                    click_count: 1,
                }),
                MouseKind::Move => PlatformInput::MouseMove(MouseMoveEvent {
                    position,
                    pressed_button: pressed_button(buttons),
                    modifiers: mods,
                }),
            };
            window.dispatch_event(input, cx);
        }
        ClientEvent::Wheel {
            x,
            y,
            dx,
            dy,
            line_mode,
            ..
        } => {
            let scale = crate::remote_view::frame_scale();
            let position = point(px(x / scale), px(y / scale));
            let delta = if line_mode {
                ScrollDelta::Lines(point(dx, dy))
            } else {
                ScrollDelta::Pixels(point(px(dx / scale), px(dy / scale)))
            };
            window.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position,
                    delta,
                    modifiers: Modifiers::default(),
                    touch_phase: TouchPhase::default(),
                    source: ScrollSource::default(),
                }),
                cx,
            );
        }
        ClientEvent::Paste { .. } => {}
        ClientEvent::Resize { w, h } => {
            // The browser viewport decides the window size (remote
            // resizing: the terminal reflows at the right column count),
            // clamped to the display and to a usable minimum.
            let display = cx
                .displays()
                .first()
                .map(|d| d.bounds().size)
                .map(|s| (f32::from(s.width), f32::from(s.height)));
            let (max_w, max_h) = display.unwrap_or((w, h));
            window.resize(size(
                px(w.clamp(MIN_REMOTE_WINDOW_WIDTH, max_w)),
                px(h.clamp(MIN_REMOTE_WINDOW_HEIGHT, max_h)),
            ));
        }
        ClientEvent::Fps { ms } => crate::remote_view::set_frame_interval_ms(ms),
        ClientEvent::Comp { level } => crate::remote_view::set_frame_compression(level),
    }
}

impl AppWindow {
    /// Pastes browser-supplied text into the focused terminal (control mode).
    pub(super) fn remote_paste(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(term) = self.focused_terminal(window, cx) {
            let view = term.view.clone();
            view.update(cx, |view, _cx| view.paste_text(text));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_rows_group_into_rects() {
        let prev = [1, 1, 2, 2, 1, 3];
        let now = [1, 9, 2, 8, 8, 3];
        assert_eq!(
            changed_rects(&prev, &now, 80),
            [(0, 1, 80, 1), (0, 3, 80, 2)]
        );
        assert!(changed_rects(&prev, &prev, 80).is_empty());
    }

    #[test]
    fn browser_keys_map_to_gpui_names() {
        let plain = browser_keystroke("a", false, false, false, false).unwrap();
        assert_eq!(plain.key, "a");
        assert_eq!(plain.key_char.as_deref(), Some("a"));
        let shifted = browser_keystroke("A", false, false, false, true).unwrap();
        assert_eq!(shifted.key, "a");
        assert_eq!(shifted.key_char.as_deref(), Some("A"));
        assert!(shifted.modifiers.shift);
        let enter = browser_keystroke("Enter", false, false, false, false).unwrap();
        assert_eq!(enter.key, "enter");
        let ctrl = browser_keystroke("c", true, false, false, false).unwrap();
        assert!(ctrl.modifiers.control);
        assert!(browser_keystroke("Shift", false, false, false, true).is_none());
        assert!(browser_keystroke("Unidentified", false, false, false, false).is_none());
    }

    #[test]
    fn mouse_buttons_map_from_browser_codes() {
        assert_eq!(mouse_button(0), MouseButton::Left);
        assert_eq!(mouse_button(1), MouseButton::Middle);
        assert_eq!(mouse_button(2), MouseButton::Right);
        assert_eq!(pressed_button(0), None);
        assert_eq!(pressed_button(1), Some(MouseButton::Left));
        assert_eq!(pressed_button(2), Some(MouseButton::Right));
        assert_eq!(pressed_button(4), Some(MouseButton::Middle));
    }
}
