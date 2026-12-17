//! Per-controller Steam Controller (2026) state, input/battery report decoding, motion pacing,
//! trackpad contact cancellation, and host arrival announcement.

use std::time::{Duration, Instant};

use nightjar_core::input::InputQueue;
use nightjar_policy::sc26_hid::{self, AttributesBuilder, InputReport, TrackpadTracker};
use rubylight_protocol::steam_controller::LI_CTYPE_STEAM;
use sdl3_sys::everything::*;

use crate::gamepad_types::{BUTTON_MAP, MAX_PADS, invert};
use crate::usb_arbitration::PadIdentity;

use super::hid::{HidDevice, HidDeviceInfo};
use super::mapping::{
    init_and_probe, restore_lizard_mode, synth_axis_event, synth_button_event,
    trigger_u8_to_sdl_i16,
};
use super::{
    Sc26ChordState, moonlight_buttons_to_sdl_mask, sc26_arrival_spec, sc26_joystick_id,
};

pub(crate) struct Sc26Controller {
    pub(super) info: HidDeviceInfo,
    /// Owned directly in synchronous test mode (`Sc26Manager::with_backend`); `None` in worker
    /// mode where the `nightjar-sc26` thread exclusively owns all HID handles and I/O.
    pub(super) device: Option<Box<dyn HidDevice>>,
    pub(crate) index: u8,
    pub(crate) sent_as: u8,
    /// `true` for wired USB (`0x1302`), BLE (`0x1303`), and wireless pucks (`0x1304`) with an
    /// active linked Steam Controller; `false` for an idle wireless puck receiver.
    pub(crate) linked: bool,
    pub(crate) refused: bool,
    pub(crate) announced: bool,
    pub(super) needs_probe: bool,
    pub(super) seen_generation: u64,
    pub(super) attributes: AttributesBuilder,
    pub(super) trackpads: TrackpadTracker,
    pub(crate) last_input: InputReport,
    pub(super) last_battery: Option<sc26_hid::BatteryReport>,
    pub(super) accel_rate_hz: u16,
    pub(super) gyro_rate_hz: u16,
    pub(super) last_accel_at: Option<Instant>,
    pub(super) last_gyro_at: Option<Instant>,
    pub(super) last_keepalive_at: Instant,
    pub(super) imu_enabled: bool,
    pub(super) prev_local_buttons: u32,
    pub(super) prev_local_axes: [i16; 4],
    pub(crate) chord: Sc26ChordState,
}

impl Drop for Sc26Controller {
    fn drop(&mut self) {
        if self.linked
            && let Some(device) = self.device.as_deref_mut()
        {
            restore_lizard_mode(device);
        }
    }
}

/// Decoded SC26 host event captured off-lock during non-blocking HID draining.
pub enum Sc26QueuedEvent {
    Input {
        index: u8,
        slot: u8,
        decoded: InputReport,
        touches: [Option<sc26_hid::TrackpadEvent>; 2],
        send_accel: bool,
        send_gyro: bool,
    },
    Battery {
        slot: u8,
        state: u8,
        percentage: u8,
    },
}

/// Result of draining SC26 HID handles outside the `InputQueue` mutex.
#[derive(Default)]
pub struct Sc26Drained {
    pub removed_slots: Vec<u8>,
    pub cancelled_touches: Vec<(u8, sc26_hid::TrackpadEvent)>,
    pub events: Vec<Sc26QueuedEvent>,
    pub local_events: Vec<SDL_Event>,
    /// True when an idle wireless puck transitioned to linked during this drain.
    pub linked_any: bool,
}

impl Sc26Drained {
    pub fn is_empty(&self) -> bool {
        self.removed_slots.is_empty() && self.cancelled_touches.is_empty() && self.events.is_empty()
    }

    /// True when flushing to `InputQueue` has work given whether live stream input is active.
    pub fn has_host_work(&self, send_live: bool) -> bool {
        !self.removed_slots.is_empty()
            || !self.cancelled_touches.is_empty()
            || (send_live && !self.events.is_empty())
    }
}

fn motion_due(last: &mut Option<Instant>, rate_hz: u16, now: Instant) -> bool {
    if rate_hz == 0 {
        return false;
    }
    let interval = Duration::from_nanos(1_000_000_000 / u64::from(rate_hz));
    match *last {
        None => {
            *last = Some(now);
            true
        }
        Some(prev) if now.saturating_duration_since(prev) >= interval => {
            *last = if now.saturating_duration_since(prev) < interval.saturating_mul(2) {
                Some(prev + interval)
            } else {
                Some(now)
            };
            true
        }
        Some(_) => false,
    }
}

impl Sc26Controller {
    pub(super) fn is_ble(&self) -> bool {
        sc26_hid::is_sc26_ble(self.info.vid, self.info.pid)
    }

    pub(super) fn is_puck(&self) -> bool {
        sc26_hid::is_sc26_puck(self.info.vid, self.info.pid)
    }

    pub(super) fn pad_identity(&self) -> PadIdentity {
        PadIdentity {
            vid: self.info.vid,
            pid: self.info.pid,
            busid: self.info.busid.clone(),
            seen: self.seen_generation,
        }
    }

    pub(super) fn key(&self) -> String {
        if self.is_ble() {
            format!("ble:{:04x}:{:04x}", self.info.vid, self.info.pid)
        } else {
            format!("usb:{:04x}:{:04x}", self.info.vid, self.info.pid)
        }
    }

    pub(super) fn name(&self) -> String {
        sc26_hid::product_name(self.info.pid).to_owned()
    }

    pub(super) fn sync_imu(&mut self, want: bool) -> bool {
        if self.imu_enabled == want {
            return false;
        }
        if let Some(device) = self.device.as_deref_mut() {
            let _ = device.send_feature_report(&sc26_hid::build_set_imu_mode_request(want));
        }
        self.imu_enabled = want;
        true
    }

    /// Runs hardware lizard-disable + attribute feature queries outside `InputQueue` locks
    /// when a controller needs a fresh probe (e.g. after reconnect `reset()`).
    pub(super) fn probe_if_needed(&mut self) {
        if !self.linked || !self.needs_probe || self.refused {
            return;
        }
        let Some(device) = self.device.as_deref_mut() else {
            return;
        };
        let fresh = init_and_probe(device, self.info.pid);
        if fresh.build().valid_mask != 0 {
            self.attributes = fresh;
        }
        self.needs_probe = false;
    }

    /// Sends `ControllerIdentity`, `0x5500_0008` (`SteamAttributes`, when announcing as Steam and
    /// probe succeeded), and controller arrival in order with zero HID I/O under the `InputQueue`
    /// mutex.
    pub(super) fn announce(&mut self, active_mask: u16, motion: bool, forced_ctype: u8, queue: &mut InputQueue) {
        if !self.linked || self.refused || usize::from(self.sent_as) >= MAX_PADS {
            return;
        }
        let slot = self.sent_as;
        let (kind, caps, supported_buttons) = sc26_arrival_spec(forced_ctype, motion);
        let _ = queue.send_controller_identity(slot, self.info.vid, self.info.pid);
        if kind == LI_CTYPE_STEAM {
            let attrs = self.attributes.build_for_slot(slot);
            if attrs.valid_mask != 0 {
                let _ = queue.send_steam_attributes(attrs);
            }
        }
        let _ = queue.send_controller_arrival(slot, active_mask, kind, supported_buttons, caps);
        self.announced = true;
        if let Some(battery) = self.last_battery {
            let _ = queue.send_controller_battery(slot, battery.state, battery.percentage);
        }
    }

    pub(super) fn apply_input_report(
        &mut self,
        decoded: InputReport,
        motion: bool,
        now: Instant,
        out: &mut Vec<Sc26QueuedEvent>,
        local_events: &mut Vec<SDL_Event>,
    ) {
        if !self.linked {
            return;
        }
        let has_local_id = usize::from(self.index) < MAX_PADS;
        let which = sc26_joystick_id(self.index);
        self.last_input = decoded;
        let sdl_buttons = moonlight_buttons_to_sdl_mask(decoded.buttons);
        let changed = sdl_buttons ^ self.prev_local_buttons;
        if changed != 0 {
            if has_local_id {
                for bit in 0..BUTTON_MAP.len() {
                    if changed & (1u32 << bit) != 0 {
                        let down = sdl_buttons & (1u32 << bit) != 0;
                        local_events.push(synth_button_event(which, bit as u8, down));
                    }
                }
            }
            self.prev_local_buttons = sdl_buttons;
        }
        let axes = [
            decoded.left_stick.0,
            invert(decoded.left_stick.1),
            trigger_u8_to_sdl_i16(decoded.left_trigger),
            trigger_u8_to_sdl_i16(decoded.right_trigger),
        ];
        const LOCAL_AXES: [SDL_GamepadAxis; 4] = [
            SDL_GAMEPAD_AXIS_LEFTX,
            SDL_GAMEPAD_AXIS_LEFTY,
            SDL_GAMEPAD_AXIS_LEFT_TRIGGER,
            SDL_GAMEPAD_AXIS_RIGHT_TRIGGER,
        ];
        for (idx, axis) in LOCAL_AXES.into_iter().enumerate() {
            if axes[idx] != self.prev_local_axes[idx] {
                if has_local_id {
                    local_events.push(synth_axis_event(which, axis, axes[idx]));
                }
                self.prev_local_axes[idx] = axes[idx];
            }
        }
        if !self.refused && self.announced {
            let touches = self.trackpads.update(decoded.left_pad, decoded.right_pad);
            let send_accel = motion && motion_due(&mut self.last_accel_at, self.accel_rate_hz, now);
            let send_gyro = motion && motion_due(&mut self.last_gyro_at, self.gyro_rate_hz, now);
            out.push(Sc26QueuedEvent::Input {
                index: self.index,
                slot: self.sent_as,
                decoded,
                touches,
                send_accel,
                send_gyro,
            });
        }
    }

    pub(super) fn apply_battery_report(
        &mut self,
        battery: sc26_hid::BatteryReport,
        out: &mut Vec<Sc26QueuedEvent>,
    ) {
        if !self.linked {
            return;
        }
        let changed = self.last_battery != Some(battery);
        self.last_battery = Some(battery);
        if changed && !self.refused && self.announced {
            out.push(Sc26QueuedEvent::Battery {
                slot: self.sent_as,
                state: battery.state,
                percentage: battery.percentage,
            });
        }
    }

    pub(crate) fn take_cancelled_contacts(&mut self) -> Vec<(u8, sc26_hid::TrackpadEvent)> {
        self.trackpads
            .cancel_all()
            .into_iter()
            .flatten()
            .map(|ev| (self.sent_as, ev))
            .collect()
    }

    pub(super) fn cancel_contacts(&mut self, queue: &mut InputQueue) {
        for (slot, ev) in self.take_cancelled_contacts() {
            let _ = queue.send_controller_touch(
                slot,
                ev.event,
                ev.touchpad,
                ev.pointer_id,
                0.0,
                0.0,
                0.0,
            );
        }
    }

    pub(super) fn preview_raw(&self) -> (u32, [i16; 6]) {
        let r = self.last_input;
        let trig = |v: u8| ((i32::from(v) * 32767) / 255) as i16;
        (
            r.buttons,
            [
                r.left_stick.0,
                r.left_stick.1,
                r.right_stick.0,
                r.right_stick.1,
                trig(r.left_trigger),
                trig(r.right_trigger),
            ],
        )
    }
}
