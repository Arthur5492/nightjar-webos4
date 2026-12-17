//! DualSense's USB audio endpoint: speaker on channels 1/2, actuators on 3/4.

use std::collections::VecDeque;
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::time::{Duration, Instant};

use nightjar_core::control::haptics::Pcm;
use sdl3_sys::everything::*;

use crate::stream::pipeline::{lock, Notice, Shared};

/// Bounded backlog per stream (80 ms at 48 kHz); oldest chunks are evicted on overflow.
const MAX_FRAMES: usize = 3840;
/// Drop chunks older than 80 ms so a 3-packet burst drained at +11/+21 ms stays intact.
const MAX_AGE: Duration = Duration::from_millis(80);
/// Stream becomes inactive after 100 ms without non-zero audio.
const IDLE: Duration = Duration::from_millis(100);
/// Hold idle -> playing until 2 packets (10 ms) are buffered so the first 10 ms callback
/// does not zero-pad half a buffer; short single-packet tails flush after `START_FLUSH_AGE`.
const START_WATERMARK_FRAMES: usize = 480;
const START_FLUSH_AGE: Duration = Duration::from_millis(15);
/// Short linear ramp (~2 ms at 48 kHz) on start and underrun/tail to prevent step clicks.
const FADE_FRAMES: usize = 96;
/// Maximum sequence delta that preserves queued audio (`delta == 2` is a 1-packet loss).
const MAX_SEQ_GAP_KEEP: u32 = 2;

struct Chunk {
    pcm: Vec<u8>,
    offset: usize,
    at: Instant,
}

#[derive(Default)]
struct Queue {
    chunks: VecDeque<Chunk>,
    sequence: Option<u32>,
    frames: usize,
    nonzero: Option<Instant>,
    playing: bool,
    last_sample: [i16; 2],
    fade_in_start: [i16; 2],
    fade_in_remaining: usize,
    fade_out_start: [i16; 2],
    fade_out_remaining: usize,
}

impl Queue {
    fn offer(&mut self, pcm: Pcm, now: Instant) {
        if let Some(last) = self.sequence {
            let delta = pcm.sequence.wrapping_sub(last);
            if delta as i32 <= 0 {
                return;
            }
            if delta > MAX_SEQ_GAP_KEEP {
                self.chunks.clear();
                self.frames = 0;
                if self.playing {
                    self.playing = false;
                    if self.last_sample != [0, 0] {
                        self.fade_out_start = self.last_sample;
                        self.fade_out_remaining = FADE_FRAMES;
                    }
                }
            }
        }
        self.sequence = Some(pcm.sequence);
        if pcm.samples.iter().any(|s| *s != 0) {
            self.nonzero = Some(now);
        }
        if !self.active(now) {
            return;
        }
        self.frames += pcm.frames();
        self.chunks.push_back(Chunk {
            pcm: pcm.samples,
            offset: 0,
            at: now,
        });
        while self.frames > MAX_FRAMES {
            if let Some(evicted) = self.chunks.pop_front() {
                self.frames -= (evicted.pcm.len() - evicted.offset) / 4;
            } else {
                self.frames = 0;
                break;
            }
        }
    }

    fn active(&self, now: Instant) -> bool {
        self.nonzero
            .is_some_and(|at| now.saturating_duration_since(at) < IDLE)
    }

    fn render(&mut self, out: &mut [i16], offset: usize, now: Instant) {
        while let Some(chunk) = self.chunks.front() {
            if now.saturating_duration_since(chunk.at) >= MAX_AGE {
                self.frames -= (chunk.pcm.len() - chunk.offset) / 4;
                self.chunks.pop_front();
            } else {
                break;
            }
        }
        let total_frames = out.len() / 4;
        if !self.playing {
            let ready = self.frames >= START_WATERMARK_FRAMES
                || self
                    .chunks
                    .front()
                    .is_some_and(|c| now.saturating_duration_since(c.at) >= START_FLUSH_AGE);
            if ready && !self.chunks.is_empty() {
                self.playing = true;
                self.fade_in_start = self.last_sample;
                self.fade_in_remaining = FADE_FRAMES;
                self.fade_out_remaining = 0;
            }
        }
        let mut frame = 0;
        if self.playing {
            while frame < total_frames {
                let Some(chunk) = self.chunks.front_mut() else {
                    self.playing = false;
                    if self.last_sample != [0, 0] {
                        self.fade_out_start = self.last_sample;
                        self.fade_out_remaining = FADE_FRAMES;
                    }
                    break;
                };
                let count = ((chunk.pcm.len() - chunk.offset) / 4).min(total_frames - frame);
                for _ in 0..count {
                    let mut rendered = [0i16; 2];
                    let fade_step = if self.fade_in_remaining > 0 {
                        let step = (FADE_FRAMES - self.fade_in_remaining + 1) as i32;
                        self.fade_in_remaining -= 1;
                        Some(step)
                    } else {
                        None
                    };
                    for (channel, slot) in rendered.iter_mut().enumerate() {
                        let at = chunk.offset + channel * 2;
                        let raw = i16::from_le_bytes([chunk.pcm[at], chunk.pcm[at + 1]]);
                        let value = if let Some(step) = fade_step {
                            let from = i32::from(self.fade_in_start[channel]);
                            let to = i32::from(raw);
                            ((from * (FADE_FRAMES as i32 - step) + to * step)
                                / FADE_FRAMES as i32) as i16
                        } else {
                            raw
                        };
                        *slot = value;
                        let sample = &mut out[frame * 4 + offset + channel];
                        *sample = sample.saturating_add(value);
                    }
                    self.last_sample = rendered;
                    chunk.offset += 4;
                    frame += 1;
                }
                self.frames -= count;
                if chunk.offset == chunk.pcm.len() {
                    self.chunks.pop_front();
                }
            }
        }
        while frame < total_frames && self.fade_out_remaining > 0 {
            let weight = (self.fade_out_remaining - 1) as i32;
            self.fade_out_remaining -= 1;
            let mut rendered = [0i16; 2];
            for (channel, slot) in rendered.iter_mut().enumerate() {
                let value =
                    (i32::from(self.fade_out_start[channel]) * weight / FADE_FRAMES as i32) as i16;
                *slot = value;
                let sample = &mut out[frame * 4 + offset + channel];
                *sample = sample.saturating_add(value);
            }
            self.last_sample = rendered;
            frame += 1;
        }
    }
}

#[derive(Default)]
pub struct Playback {
    haptics: Queue,
    speaker: Queue,
    headphones: Queue,
    headphone_sequence: u32,
    routed: bool,
}

impl Playback {
    pub fn headphones(&mut self, samples: &[f32], channels: usize) -> bool {
        if !self.routed { return false; }
        let now = Instant::now();
        for chunk in samples.chunks(240 * channels) {
            let samples = chunk.chunks_exact(channels).flat_map(downmix).flat_map(i16::to_le_bytes).collect();
            self.headphones.offer(Pcm { controller: 0, sequence: self.headphone_sequence, samples }, now);
            self.headphone_sequence = self.headphone_sequence.wrapping_add(1);
        }
        true
    }
}

fn downmix(frame: &[f32]) -> [i16; 2] {
    std::array::from_fn(|channel| {
        let mut value = frame[channel.min(frame.len() - 1)];
        if frame.len() >= 6 {
            value += std::f32::consts::FRAC_1_SQRT_2 * (frame[2] + frame[4 + channel]);
            if frame.len() >= 8 { value += std::f32::consts::FRAC_1_SQRT_2 * frame[6 + channel]; }
            // 7.1.4's heights, front and back.
            if frame.len() >= 12 { value += std::f32::consts::FRAC_1_SQRT_2 * (frame[8 + channel] + frame[10 + channel]); }
        }
        (value * 32768.0).clamp(-32768.0, 32767.0) as i16
    })
}

unsafe extern "C" fn play(userdata: *mut c_void, stream: *mut SDL_AudioStream, additional: i32, _: i32) {
    // SAFETY: `userdata` points to the live `Mutex<Playback>` passed to `SDL_OpenAudioDeviceStream`.
    let state = unsafe { &*userdata.cast::<Mutex<Playback>>() };
    // SDL calls only when it needs samples. Supply at most 20 ms, never an unbounded backlog.
    let frames = (additional.max(0) as usize / 8).min(960);
    if frames == 0 { return; }
    let mut samples = [0i16; 960 * 4];
    let output = &mut samples[..frames * 4];
    let mut state = lock(state);
    let now = Instant::now();
    state.speaker.render(output, 0, now);
    state.headphones.render(output, 0, now);
    state.haptics.render(output, 2, now);
    // SAFETY: `stream` is the live SDL audio stream passed to this callback.
    unsafe { SDL_PutAudioStreamData(stream, output.as_ptr().cast(), std::mem::size_of_val(output) as i32) };
}

pub fn outputs() -> Vec<(SDL_AudioDeviceID, String)> {
    devices(false)
}

pub fn inputs() -> Vec<(SDL_AudioDeviceID, String)> {
    devices(true)
}

fn devices(recording: bool) -> Vec<(SDL_AudioDeviceID, String)> {
    let mut result = Vec::new();
    // SAFETY: SDL returns null or a heap array of `count` device IDs freed via `SDL_free` below;
    // non-null device names are valid NUL-terminated strings borrowed from SDL during the call.
    unsafe {
        let mut count = 0;
        let devices = if recording { SDL_GetAudioRecordingDevices(&mut count) } else { SDL_GetAudioPlaybackDevices(&mut count) };
        if devices.is_null() { return result; }
        for &id in std::slice::from_raw_parts(devices, count.max(0) as usize) {
            let name = SDL_GetAudioDeviceName(id);
            if name.is_null() { continue; }
            let name = CStr::from_ptr(name).to_string_lossy().into_owned();
            let normalized = name.to_lowercase();
            if !normalized.contains("dualsense") && !normalized.contains("wireless controller") { continue; }
            let mut spec = SDL_AudioSpec::default();
            if SDL_GetAudioDeviceFormat(id, &mut spec, std::ptr::null_mut()) && (recording || spec.channels == 4) {
                result.push((id, name));
            }
        }
        SDL_free(devices.cast());
    }
    result
}

pub struct Audio {
    stream: *mut SDL_AudioStream,
    pub playback: Arc<Mutex<Playback>>,
    pub device: SDL_AudioDeviceID,
    pub input: Option<SDL_AudioDeviceID>,
    pub headphone_override: Option<bool>,
    pub detected_headphones: Option<bool>,
    hid: *mut SDL_hid_device,
    microphone: Option<Microphone>,
    microphone_sequence: u32,
    negotiated: bool,
    microphone_accepted: bool,
    pub host_muted: bool,
    muted: bool,
    dirty: bool,
    waveform: bool,
    effect: [u8; 47],
    last_hid_poll: Option<Instant>,
}

const HID_POLL_INTERVAL: Duration = Duration::from_millis(250);

impl Audio {
    pub fn open(device: SDL_AudioDeviceID, pad: *mut SDL_Gamepad) -> Result<Self, String> {
        let playback = Arc::new(Mutex::new(Playback::default()));
        let spec = SDL_AudioSpec { format: SDL_AUDIO_S16, channels: 4, freq: 48000 };
        // SAFETY: `spec` is valid for the call; `playback` is owned by `Audio` and stays alive
        // until `Drop` destroys `stream` (draining any active `play` callbacks first).
        let stream = unsafe { SDL_OpenAudioDeviceStream(device, &spec, Some(play), Arc::as_ptr(&playback).cast_mut().cast()) };
        if stream.is_null() { return Err(crate::sdl::error()); }
        // SAFETY: `pad` is either null (SDL returns null) or a live `SDL_Gamepad`;
        // `SDL_hid_open_path` is only invoked when `path` is non-null.
        let hid = unsafe {
            let path = SDL_GetGamepadPath(pad);
            if path.is_null() { std::ptr::null_mut() } else { SDL_hid_open_path(path) }
        };
        let mut audio = Self { stream, playback, device, input: None, headphone_override: None,
            detected_headphones: None, hid, microphone: None, microphone_sequence: 0,
            negotiated: false, microphone_accepted: false, host_muted: false, muted: true,
            dirty: true, waveform: false, effect: [0; 47], last_hid_poll: None };
        audio.effect[4..8].copy_from_slice(&[80, 61, 64, 0x30]);
        // SAFETY: `stream` is non-null and was just opened by `SDL_OpenAudioDeviceStream`.
        if !unsafe { SDL_ResumeAudioStreamDevice(stream) } { return Err(crate::sdl::error()); }
        Ok(audio)
    }

    pub fn offer(&self, pcm: Pcm, speaker: bool) {
        let mut playback = lock(&self.playback);
        let queue = if speaker { &mut playback.speaker } else { &mut playback.haptics };
        queue.offer(pcm, Instant::now());
    }

    pub fn active(&self) -> bool { lock(&self.playback).haptics.active(Instant::now()) }

    pub fn headphones(&self) -> bool { self.headphone_override.or(self.detected_headphones).unwrap_or(false) }

    pub fn status(&self, permitted: bool, muted: bool) -> u8 {
        1 | if permitted && self.input.is_some() { 2 } else { 0 }
            | if self.headphones() { 4 } else { 0 } | if muted || self.host_muted || !permitted { 8 } else { 0 }
    }

    pub fn set_input(&mut self, input: Option<SDL_AudioDeviceID>) {
        self.microphone = None;
        self.input = input;
    }

    pub fn capture(&mut self, permitted: bool, muted: bool, shared: &Arc<Shared>) -> Result<bool, String> {
        let muted = !permitted || muted || self.host_muted;
        if self.muted != muted { self.muted = muted; self.dirty = true; }
        if let Some(input) = self.input.filter(|_| !muted && self.microphone_accepted) {
            if self.microphone.is_none() { self.microphone = Some(Microphone::open(input, shared.clone())?); }
        } else { self.microphone = None; }
        Ok(self.microphone.is_some())
    }

    pub fn microphone_packet(&mut self, controller: u16) -> Option<Vec<u8>> {
        let microphone = self.microphone.as_ref()?;
        while let Ok((at, samples)) = microphone.packets.try_recv() {
            let sequence = self.microphone_sequence;
            self.microphone_sequence = sequence.wrapping_add(1);
            if at.elapsed() < Duration::from_millis(20) {
                return nightjar_core::control::haptics::encode(controller, sequence, &samples);
            }
        }
        None
    }

    pub fn removed(&mut self, device: SDL_AudioDeviceID) -> bool {
        if self.input == Some(device)
            || self.microphone.as_ref().is_some_and(|m| {
                // SAFETY: `m.stream` is a live `SDL_AudioStream` owned by `Microphone`.
                unsafe { SDL_GetAudioStreamDevice(m.stream) == device }
            })
        {
            self.set_input(None);
        }
        self.device == device
            || {
                // SAFETY: `self.stream` is a live `SDL_AudioStream` owned by `self`.
                unsafe { SDL_GetAudioStreamDevice(self.stream) == device }
            }
    }

    pub fn update(&mut self, pad: *mut SDL_Gamepad) {
        let now = Instant::now();
        if !self.hid.is_null()
            && self
                .last_hid_poll
                .is_none_or(|last| now.saturating_duration_since(last) >= HID_POLL_INTERVAL)
        {
            self.last_hid_poll = Some(now);
            let mut report = [0u8; 64];
            for _ in 0..64 {
                // SAFETY: `self.hid` was checked non-null above and `report` is a writable 64-byte buffer.
                let bytes = unsafe { SDL_hid_read_timeout(self.hid, report.as_mut_ptr(), report.len(), 0) };
                if bytes < 0 {
                    // SAFETY: `self.hid` is an open HID handle owned by `self` and cleared to null below.
                    unsafe { SDL_hid_close(self.hid) };
                    self.hid = std::ptr::null_mut();
                    self.detected_headphones = None;
                    break;
                }
                if bytes == 0 { break; }
                if bytes == 64 && report[0] == 1 { self.detected_headphones = Some(report[54] & 1 != 0); }
            }
        }
        let route = self.negotiated && self.headphones();
        let active = {
            let mut playback = lock(&self.playback);
            if playback.routed != route {
                playback.routed = route;
                playback.headphones = Queue::default();
                self.dirty = true;
            }
            playback.haptics.active(now)
        };
        if active != self.waveform {
            if active {
                // SAFETY: `pad` is either null (no-op in SDL) or a live `SDL_Gamepad` on the main thread.
                unsafe { SDL_RumbleGamepad(pad, 0, 0, 0) };
            }
            self.waveform = active;
            self.dirty = true;
        }
        if self.dirty { self.send(pad); self.dirty = false; }
    }

    pub fn send(&self, pad: *mut SDL_Gamepad) {
        let mut effect = self.effect;
        effect[0] = 0xF0 | if self.waveform { 0 } else { 0x03 };
        effect[1] = 3;
        effect[7] = (effect[7] & 0xcf) | if self.headphones() { 0 } else { 0x30 };
        if self.muted || self.host_muted { effect[8] = 1; effect[9] |= 0x10; }
        else { effect[8] = 0; effect[9] &= !0x10; }
        // SAFETY: `pad` is either null (no-op in SDL) or a live `SDL_Gamepad`; `effect` is valid for its length.
        unsafe { SDL_SendGamepadEffect(pad, effect.as_ptr().cast(), effect.len() as i32) };
    }

    pub fn control(&mut self, payload: &[u8], pad: *mut SDL_Gamepad) {
        if !valid_control(payload) { return; }
        if payload[1] == 3 {
            self.negotiated = payload[4] & 1 != 0;
            self.microphone_accepted = payload[4] & 2 != 0;
            return;
        }
        for i in 0..4 {
            if payload[4] & (0x10 << i) != 0 { self.effect[4 + i] = payload[6 + i]; }
        }
        if payload[5] & 1 != 0 { self.effect[8] = payload[10]; }
        if payload[5] & 2 != 0 { self.effect[9] = payload[11]; self.host_muted = payload[11] & 0x10 != 0; }
        self.send(pad);
    }

    pub fn reset(&self, pad: *mut SDL_Gamepad) {
        let mut effect = [0u8; 47];
        effect[0] = 3;
        // SAFETY: `pad` is either null (no-op in SDL) or a live `SDL_Gamepad`; `effect` is valid for its length.
        unsafe { SDL_SendGamepadEffect(pad, effect.as_ptr().cast(), effect.len() as i32) };
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        lock(&self.playback).routed = false;
        self.microphone = None;
        // SAFETY: `self.stream` is owned by `self`; `SDL_DestroyAudioStream` waits for active
        // callbacks to finish before `self.playback` is dropped.
        unsafe { SDL_DestroyAudioStream(self.stream) };
        if !self.hid.is_null() {
            // SAFETY: `self.hid` is an open HID handle owned by `self` and closed once on drop.
            unsafe { SDL_hid_close(self.hid) };
        }
    }
}

struct Capture {
    sender: SyncSender<(Instant, Vec<u8>)>,
    shared: Arc<Shared>,
    failed: bool,
}

unsafe extern "C" fn record(userdata: *mut c_void, stream: *mut SDL_AudioStream, _: i32, _: i32) {
    // SAFETY: `userdata` points to the live `Capture` passed to `SDL_OpenAudioDeviceStream`.
    let capture = unsafe { &mut *userdata.cast::<Capture>() };
    if capture.failed { return; }
    let mut samples = [0i16; 480];
    let bytes = std::mem::size_of_val(&samples) as i32;
    // SAFETY: `stream` is the live SDL audio stream passed to this callback.
    while unsafe { SDL_GetAudioStreamAvailable(stream) } >= bytes {
        // SAFETY: `stream` is live and `samples` is a writable buffer of `bytes` bytes.
        if unsafe { SDL_GetAudioStreamData(stream, samples.as_mut_ptr().cast(), bytes) } != bytes {
            capture.failed = true;
            capture.shared.notify(Notice::MicrophoneFailed(format!("Controller microphone failed: {}", crate::sdl::error())));
            break;
        }
        if capture.sender.try_send((Instant::now(), samples.into_iter().flat_map(i16::to_le_bytes).collect())).is_ok() {
            capture.shared.wake();
        }
    }
}

struct Microphone {
    stream: *mut SDL_AudioStream,
    _capture: Box<Capture>,
    packets: Receiver<(Instant, Vec<u8>)>,
}

impl Microphone {
    fn open(device: SDL_AudioDeviceID, shared: Arc<Shared>) -> Result<Self, String> {
        let (sender, packets) = sync_channel(4);
        let mut capture = Box::new(Capture { sender, shared, failed: false });
        let spec = SDL_AudioSpec { format: SDL_AUDIO_S16, channels: 2, freq: 48000 };
        // SAFETY: `spec` is valid for the call; `capture` is heap-pinned in a `Box` owned by
        // `Microphone` and kept alive until `Drop` destroys `stream` (which drains callbacks).
        let stream = unsafe { SDL_OpenAudioDeviceStream(device, &spec, Some(record), (&mut *capture as *mut Capture).cast()) };
        if stream.is_null() { return Err(format!("Could not open the controller microphone: {}", crate::sdl::error())); }
        let microphone = Self { stream, _capture: capture, packets };
        // SAFETY: `stream` is non-null and was just opened by `SDL_OpenAudioDeviceStream`.
        if !unsafe { SDL_ResumeAudioStreamDevice(stream) } { return Err(format!("Could not start the controller microphone: {}", crate::sdl::error())); }
        Ok(microphone)
    }
}

impl Drop for Microphone {
    fn drop(&mut self) {
        // SAFETY: `self.stream` is owned by `self`; destroying it waits for any active `record`
        // callback to finish before `_capture` is dropped.
        unsafe { SDL_DestroyAudioStream(self.stream) };
    }
}

pub fn valid_control(p: &[u8]) -> bool {
    p.len() >= 8 && p[0] == 1 && u16::from_le_bytes([p[2], p[3]]) < 16
        && ((p[1] == 2 && p.len() == 12 && p[4] & 15 == 0 && p[5] & !3 == 0)
            || (p[1] == 3 && p.len() == 8 && p[4] & !15 == 0 && p[5..8] == [0, 0, 0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm(sequence: u32) -> Pcm {
        pcm_frames(sequence, 240, [32767, -32768])
    }

    fn pcm_frames(sequence: u32, frames: usize, sample: [i16; 2]) -> Pcm {
        let bytes = [sample[0].to_le_bytes(), sample[1].to_le_bytes()].concat();
        Pcm { controller: 0, sequence, samples: bytes.repeat(frames) }
    }

    #[test]
    fn waveform_preserves_channels_rejects_old_packets_and_drops_stale_audio() {
        let now = Instant::now();
        let mut q = Queue::default();
        q.offer(pcm(u32::MAX), now);
        q.offer(pcm(0), now);
        q.offer(pcm(u32::MAX), now);
        assert_eq!(q.frames, 480);
        let mut out = [0i16; 480 * 4];
        q.render(&mut out, 2, now);
        // Channels 0/1 stay silent; actuator channels 2/3 reach full scale after fade-in.
        assert!(out.as_chunks::<4>().0.iter().all(|f| f[0] == 0 && f[1] == 0));
        assert_eq!(&out[FADE_FRAMES * 4..(FADE_FRAMES + 1) * 4], &[0, 0, 32767, -32768]);
        assert_eq!(&out[479 * 4..480 * 4], &[0, 0, 32767, -32768]);
        // Wait for stale expiration (80 ms): queued packet is dropped instead of replayed.
        let mut fresh = Queue::default();
        fresh.offer(pcm(1), now);
        fresh.offer(pcm(2), now);
        let mut stale_out = [0i16; 480 * 4];
        fresh.render(&mut stale_out, 2, now + MAX_AGE);
        assert!(stale_out.iter().all(|&s| s == 0));
        assert!(!fresh.active(now + IDLE));
    }

    #[test]
    fn discontinuity_and_single_packet_gap_handling_and_control_is_bounded() {
        let mut q = Queue::default();
        let now = Instant::now();
        // A 1-packet sequence gap (1 -> 3) preserves already-queued audio.
        q.offer(pcm_frames(1, 240, [1000, -1000]), now);
        q.offer(pcm_frames(3, 240, [2000, -2000]), now);
        assert_eq!(q.frames, 480, "1-packet gap must not wipe queued audio");
        // A larger gap (3 -> 6) discards stale queued audio.
        q.offer(pcm_frames(6, 240, [3000, -3000]), now);
        assert_eq!(q.frames, 240);
        assert!(valid_control(&[1, 2, 0, 0, 0x10, 0, 42, 0, 0, 0, 0, 0]));
        assert!(!valid_control(&[1, 2, 0, 0, 1, 0, 42, 0, 0, 0, 0, 0]));
        assert!(!valid_control(&[1, 3, 16, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn three_packet_burst_drains_cleanly_at_11ms_and_21ms() {
        let t0 = Instant::now();
        let mut q = Queue::default();
        q.offer(pcm_frames(0, 240, [4000, -4000]), t0);
        q.offer(pcm_frames(1, 240, [6000, -6000]), t0);
        q.offer(pcm_frames(2, 240, [8000, -8000]), t0);

        // Callback #1 at +11 ms drains packets 0 & 1 (480 frames), leaving packet 2 buffered.
        let mut cb1 = [0i16; 480 * 4];
        q.render(&mut cb1, 0, t0 + Duration::from_millis(11));
        assert_eq!(q.frames, 240);
        assert_eq!(&cb1[239 * 4..239 * 4 + 2], &[4000, -4000]);
        assert_eq!(&cb1[479 * 4..479 * 4 + 2], &[6000, -6000]);

        // Callback #2 at +21 ms must NOT drop packet #3 as stale; it renders all 240 frames
        // and smoothly fades to silence over FADE_FRAMES instead of hard-truncating.
        let mut cb2 = [0i16; 480 * 4];
        q.render(&mut cb2, 0, t0 + Duration::from_millis(21));
        assert_eq!(q.frames, 0);
        assert_eq!(&cb2[0..2], &[8000, -8000]);
        assert_eq!(&cb2[239 * 4..239 * 4 + 2], &[8000, -8000]);
        let max_step = 8000 / FADE_FRAMES as i32 + 2;
        for f in 240..(240 + FADE_FRAMES) {
            let prev = i32::from(cb2[(f - 1) * 4]);
            let cur = i32::from(cb2[f * 4]);
            assert!((prev - cur).abs() <= max_step, "click at frame {f}: {prev} -> {cur}");
            assert!(cur <= prev);
        }
        assert_eq!(&cb2[(240 + FADE_FRAMES - 1) * 4..(240 + FADE_FRAMES - 1) * 4 + 2], &[0, 0]);
        assert!(cb2[(240 + FADE_FRAMES) * 4..].iter().all(|&s| s == 0));
    }

    #[test]
    fn start_watermark_and_underrun_fade_keep_sample_steps_bounded() {
        let t0 = Instant::now();
        let mut q = Queue::default();
        // Single packet while idle is held until the 480-frame watermark or idle flush.
        q.offer(pcm_frames(0, 240, [20_000, -20_000]), t0);
        let mut held = [0i16; 480 * 4];
        q.render(&mut held, 0, t0 + Duration::from_millis(5));
        assert!(held.iter().all(|&s| s == 0), "single packet must wait for watermark");
        assert_eq!(q.frames, 240);

        // Once START_FLUSH_AGE elapses, a lone short SFX flushes with smooth fade-in and fade-out.
        let mut flushed = [0i16; 480 * 4];
        q.render(&mut flushed, 0, t0 + START_FLUSH_AGE);
        assert_eq!(q.frames, 0);
        let max_step = 20_000 / FADE_FRAMES as i32 + 2;
        let mut prev_l = 0i32;
        let mut prev_r = 0i32;
        for (i, frame) in flushed.as_chunks::<4>().0.iter().enumerate() {
            let (l, r) = (i32::from(frame[0]), i32::from(frame[1]));
            assert!((l - prev_l).abs() <= max_step, "L step at {i}: {prev_l} -> {l}");
            assert!((r - prev_r).abs() <= max_step, "R step at {i}: {prev_r} -> {r}");
            prev_l = l;
            prev_r = r;
        }
        assert_eq!(&flushed[FADE_FRAMES * 4..FADE_FRAMES * 4 + 2], &[20_000, -20_000]);
        assert_eq!(&flushed[(240 + FADE_FRAMES) * 4..(240 + FADE_FRAMES) * 4 + 2], &[0, 0]);
    }

    #[test]
    fn headphones_mix_surround_and_speaker_without_touching_haptics() {
        assert_eq!(downmix(&[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]), [23170; 2]);
        assert_eq!(downmix(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), [0; 2]);
        assert_eq!(downmix(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.5]), [11585, -11585]);
        let mut heights = [0.0; 12];
        heights[6] = 0.25;
        heights[8] = 0.25;
        heights[11] = -0.5;
        assert_eq!(downmix(&heights), [11585, -11585], "7.1.4's sides and heights");
        let mut playback = Playback::default();
        assert!(!playback.headphones(&[1.0, -1.0], 2));
        playback.routed = true;
        assert!(playback.headphones(&[1.0, -1.0].repeat(480), 2));
        let now = Instant::now();
        playback.speaker.offer(pcm(0), now);
        playback.speaker.offer(pcm(1), now);
        playback.haptics.offer(pcm(0), now);
        playback.haptics.offer(pcm(1), now);
        let mut out = [0i16; 120 * 4];
        playback.speaker.render(&mut out, 0, now);
        playback.headphones.render(&mut out, 0, now);
        playback.haptics.render(&mut out, 2, now);
        assert_eq!(&out[FADE_FRAMES * 4..(FADE_FRAMES + 1) * 4], &[32767, -32768, 32767, -32768]);
        assert!(playback.headphones(&vec![1.0; 5760 * 2], 2));
        assert_eq!(playback.headphones.frames, MAX_FRAMES, "overflow evicts only oldest chunks");
    }

    #[test]
    fn microphone_requires_permission_and_host_acceptance_and_stops_on_mute_or_removal() {
        let _sdl = crate::sdl::TEST_LOCK.lock().unwrap();
        unsafe {
            SDL_SetHint(SDL_HINT_AUDIO_DRIVER, c"dummy".as_ptr());
            assert!(SDL_InitSubSystem(SDL_INIT_AUDIO), "{}", crate::sdl::error());
        }
        {
            let shared = Shared::new(Arc::new(|| {}), 2);
            let mut audio = Audio::open(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, std::ptr::null_mut()).unwrap();
            audio.set_input(Some(SDL_AUDIO_DEVICE_DEFAULT_RECORDING));
            assert_eq!(audio.status(true, false), 3);
            assert!(!audio.capture(true, false, &shared).unwrap());
            audio.control(&[1, 3, 0, 0, 3, 0, 0, 0], std::ptr::null_mut());
            assert!(!audio.capture(false, false, &shared).unwrap());
            assert!(!audio.capture(true, true, &shared).unwrap());
            assert!(audio.capture(true, false, &shared).unwrap());
            let deadline = Instant::now() + Duration::from_secs(1);
            let packet = loop {
                if let Some(packet) = audio.microphone_packet(5) { break packet; }
                assert!(Instant::now() < deadline, "dummy capture did not produce audio");
                std::thread::sleep(Duration::from_millis(5));
            };
            let pcm = nightjar_core::control::haptics::decode(&packet).unwrap();
            assert_eq!((pcm.controller, pcm.frames()), (5, 240));
            audio.headphone_override = Some(true);
            audio.update(std::ptr::null_mut());
            assert!(lock(&audio.playback).routed);
            assert_eq!(audio.status(true, false), 7);
            audio.control(&[1, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0x10], std::ptr::null_mut());
            assert!(audio.host_muted);
            assert_eq!(audio.status(true, false), 15);
            assert!(!audio.capture(true, false, &shared).unwrap());
            assert!(audio.microphone_packet(0).is_none());
            audio.host_muted = false;
            assert!(audio.capture(true, false, &shared).unwrap());
            assert!(!audio.removed(SDL_AUDIO_DEVICE_DEFAULT_RECORDING));
            assert!(!audio.capture(true, false, &shared).unwrap());
            assert_eq!(audio.status(true, false), 5);
            audio.control(&[1, 3, 0, 0, 0, 0, 0, 0], std::ptr::null_mut());
            audio.update(std::ptr::null_mut());
            assert!(!lock(&audio.playback).routed);
        }
        unsafe { SDL_Quit() };
    }
}
